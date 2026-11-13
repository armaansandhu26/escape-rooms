"""Local Qwen 3.5 generation with LoRA and token log-probabilities."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import re
from threading import Lock
from uuid import uuid4

from motiverooms.rl.traces import GenerationTrace
from motiverooms.tool_calls import ToolResponse

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


class TrainExtraError(ImportError):
    """Raised when the optional training extra is missing."""


def _require_train():
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        import peft  # noqa: F401
    except ImportError as error:
        raise TrainExtraError("Install training support: pip install -e '.[train]'") from error


def azure_items_to_messages(instructions: str, input_items: list[dict]) -> list[dict]:
    messages = [{"role": "system", "content": instructions}]
    pending: list[dict] = []

    def flush():
        if pending:
            messages.append({"role": "assistant", "tool_calls": list(pending)})
            pending.clear()

    for item in input_items:
        if item.get("role") == "user":
            flush()
            messages.append({"role": "user", "content": item.get("content", "")})
        elif item.get("type") == "function_call":
            pending.append({
                "id": item.get("call_id") or f"call_{uuid4().hex[:8]}",
                "type": "function",
                "function": {
                    "name": item.get("name", ""),
                    "arguments": item.get("arguments", "{}"),
                },
            })
        elif item.get("type") == "function_call_output":
            flush()
            messages.append({
                "role": "tool",
                "tool_call_id": item.get("call_id", "call"),
                "content": item.get("output", ""),
            })
        elif item.get("type") == "message" or item.get("role") == "assistant":
            flush()
            content = item.get("content", "")
            if isinstance(content, list):
                content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
            messages.append({"role": "assistant", "content": content or ""})
    flush()
    return messages


def huggingface_tools(tools: list[dict]) -> list[dict]:
    converted = []
    for tool in tools:
        if tool.get("type") == "function" and "function" in tool:
            converted.append(tool)
            continue
        converted.append({
            "type": "function",
            "function": {
                "name": tool.get("name", ""),
                "description": tool.get("description", ""),
                "parameters": tool.get("parameters", {"type": "object", "properties": {}}),
            },
        })
    return converted


def parse_tool_calls(text: str) -> list[dict]:
    calls = []
    for match in TOOL_CALL_RE.finditer(text or ""):
        try:
            payload = json.loads(match.group(1))
        except ValueError:
            continue
        if not isinstance(payload, dict) or not isinstance(payload.get("name"), str):
            continue
        arguments = payload.get("arguments", {})
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments)
        calls.append(dict(
            type="function_call",
            name=payload["name"],
            arguments=arguments,
            call_id=f"call_{uuid4().hex[:12]}",
        ))
    return calls


@dataclass
class QwenLoRASettings:
    model_id: str = "Qwen/Qwen3.5-9B"
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    max_new_tokens: int = 256
    temperature: float = 0.8
    load_in_4bit: bool = False
    device_map: str = "auto"

    def __post_init__(self):
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("GRPO requires a finite positive sampling temperature")
        if self.lora_dropout != 0.0:
            raise ValueError("GRPO requires lora_dropout=0 so old and new policies can be compared")


class QwenLoRAModel:
    """Shared LoRA policy for the orchestrator and every worker."""

    def __init__(self, settings: QwenLoRASettings | None = None):
        _require_train()
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.settings = settings or QwenLoRASettings()
        self.lock = Lock()
        self.tokenizer = AutoTokenizer.from_pretrained(self.settings.model_id, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        kwargs = dict(trust_remote_code=True, device_map=self.settings.device_map)
        if self.settings.load_in_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            )
        else:
            kwargs["torch_dtype"] = torch.bfloat16
        model = AutoModelForCausalLM.from_pretrained(self.settings.model_id, **kwargs)
        if self.settings.load_in_4bit:
            model = prepare_model_for_kbit_training(model)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        lora = dict(
            r=self.settings.lora_rank, lora_alpha=self.settings.lora_alpha,
            lora_dropout=self.settings.lora_dropout, target_modules="all-linear",
            task_type="CAUSAL_LM", bias="none",
        )
        vision_roots = [name for name, _ in model.named_modules()
                        if name.split(".")[-1] in {"visual", "vision_tower", "vision"}]
        if vision_roots:
            lora["exclude_modules"] = "(?:" + "|".join(
                re.escape(name) + r"(?:\..*)?" for name in vision_roots
            ) + ")"
        lora_config = LoraConfig(**lora)
        model = get_peft_model(model, lora_config)
        model.train()
        # Keep checkpointing active but make likelihood evaluations deterministic.
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
        self.model = model
        self.torch = torch
        self.device = next(model.parameters()).device

    def trainable_parameters(self):
        return [parameter for parameter in self.model.parameters() if parameter.requires_grad]

    def _generation_config(self):
        from transformers import GenerationConfig

        # Start fresh: pretrained top-k/top-p, repetition penalties, and forced
        # tokens would change the sampling distribution without changing scoring.
        special = self.model.generation_config
        return GenerationConfig(
            bos_token_id=special.bos_token_id, eos_token_id=special.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
            max_new_tokens=self.settings.max_new_tokens,
            do_sample=True, temperature=self.settings.temperature,
            top_k=0, top_p=1.0, repetition_penalty=1.0,
            use_cache=True,
        )

    def complete(self, *, role: str, instructions: str, input_items: list[dict],
                 tools: list[dict], required: bool) -> tuple[ToolResponse, GenerationTrace, dict]:
        messages = azure_items_to_messages(instructions, input_items)
        hf_tools = huggingface_tools(tools)
        with self.lock:
            template_kwargs = dict(tools=hf_tools, add_generation_prompt=True, tokenize=False)
            try:
                prompt = self.tokenizer.apply_chat_template(
                    messages, enable_thinking=False, **template_kwargs,
                )
            except TypeError:
                prompt = self.tokenizer.apply_chat_template(messages, **template_kwargs)
            encoded = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            prompt_ids = encoded["input_ids"][0]
            was_training = self.model.training
            self.model.eval()
            try:
                with self.torch.no_grad():
                    generated = self.model.generate(
                        **encoded, generation_config=self._generation_config(),
                    )[0]
                    completion_ids = generated[prompt_ids.shape[0]:]
                    old_logprobs = self._token_logprobs(
                        prompt_ids, completion_ids, temperature=self.settings.temperature,
                    ).cpu().tolist()
            finally:
                self.model.train(was_training)
            text = self.tokenizer.decode(completion_ids, skip_special_tokens=True)
        calls = parse_tool_calls(text)
        if required and not calls:
            output = ()
        elif calls:
            output = tuple(calls[:1])
        else:
            output = (dict(type="message", role="assistant",
                           content=[dict(type="output_text", text=text)]),)
        response = ToolResponse(output, text, "completed")
        trace = GenerationTrace(
            role=role,
            prompt_token_ids=prompt_ids.detach().cpu().tolist(),
            completion_token_ids=completion_ids.detach().cpu().tolist(),
            old_logprobs=old_logprobs,
            text=text,
            temperature=self.settings.temperature,
        )
        record = dict(
            model=self.settings.model_id, output=text, status="completed",
            usage=dict(input_tokens=len(trace.prompt_token_ids),
                       output_tokens=len(trace.completion_token_ids),
                       total_tokens=len(trace.prompt_token_ids) + len(trace.completion_token_ids)),
            output_items=list(output),
        )
        return response, trace, record

    def completion_logprobs(self, trace: GenerationTrace, *, reference: bool = False) -> list[float]:
        prompt = self.torch.tensor(trace.prompt_token_ids, device=self.device, dtype=self.torch.long)
        completion = self.torch.tensor(trace.completion_token_ids, device=self.device, dtype=self.torch.long)
        if reference:
            with self.model.disable_adapter():
                with self.torch.no_grad():
                    return self._token_logprobs(prompt, completion, temperature=trace.temperature)
        values = self._token_logprobs(prompt, completion, temperature=trace.temperature)
        if values.requires_grad:
            return values
        return values.detach().cpu().tolist()

    def _token_logprobs(self, prompt_ids, completion_ids, *, temperature=1.0):
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Log-probability scoring requires a finite positive temperature")
        if completion_ids.numel() == 0:
            return prompt_ids.new_zeros((0,), dtype=self.torch.float32)
        tokens = self.torch.cat([prompt_ids, completion_ids]).unsqueeze(0)
        # Only project the final prompt position and completion positions into
        # Qwen's large vocabulary. Earlier prompt logits are never supervised.
        logits = self.model(tokens, use_cache=False,
                            logits_to_keep=completion_ids.numel() + 1).logits[0]
        step_logits = logits[:-1]
        logp = self.torch.nn.functional.log_softmax(step_logits.float() / temperature, dim=-1)
        return logp.gather(-1, completion_ids.unsqueeze(-1)).squeeze(-1)
