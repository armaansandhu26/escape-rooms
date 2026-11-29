"""Provider-shaped clients that record GRPO traces. Torch is optional."""

from __future__ import annotations

from dataclasses import dataclass, field
from copy import deepcopy
from threading import Lock
from time import perf_counter
from typing import Protocol

from motiverooms.rl.traces import GenerationTrace
from motiverooms.tool_calls import ToolResponse
from motiverooms.telemetry import BudgetExceeded


@dataclass
class ModelCallBudget:
    """One thread-safe generation limit shared by every seat in an episode."""

    limit: int
    calls: int = 0
    lock: Lock = field(default_factory=Lock, repr=False)

    def reserve(self):
        with self.lock:
            if self.calls >= self.limit:
                raise BudgetExceeded("Shared model-call budget reached")
            self.calls += 1


class LanguageModel(Protocol):
    def complete(
        self,
        *,
        role: str,
        instructions: str,
        input_items: list[dict],
        tools: list[dict],
        required: bool,
    ) -> tuple[ToolResponse, GenerationTrace, dict]:
        ...

    def completion_logprobs(self, trace: GenerationTrace, *, reference: bool = False) -> list[float]:
        ...


@dataclass
class RoleClient:
    """One Azure-shaped client per seat; generation uses a shared language model."""

    backend: LanguageModel
    role: str
    calls: list[dict] = field(default_factory=list)
    traces: list[GenerationTrace] = field(default_factory=list)
    budget: ModelCallBudget | None = None
    record_requests: bool = False

    def complete_tools(self, *, instructions: str, input_items: list[dict],
                       tools: list[dict]) -> ToolResponse:
        return self._complete(instructions, input_items, tools, required=True)

    def complete_agent(self, *, instructions: str, input_items: list[dict],
                       tools: list[dict]) -> ToolResponse:
        return self._complete(instructions, input_items, tools, required=False)

    def _complete(self, instructions, input_items, tools, required) -> ToolResponse:
        started = perf_counter()
        if self.budget is not None:
            self.budget.reserve()
        response, trace, record = self.backend.complete(
            role=self.role, instructions=instructions, input_items=input_items,
            tools=tools, required=required,
        )
        record.setdefault("latency_seconds", perf_counter() - started)
        record["policy_role"] = self.role
        if self.record_requests:
            record["request"] = deepcopy(dict(instructions=instructions, input_items=input_items,
                                               tools=tools, required=required))
        self.calls.append(record)
        self.traces.append(trace)
        return response


def _fallback_response(role: str, call_id: str) -> ToolResponse:
    if role == "/root":
        return ToolResponse((dict(type="function_call", name="wait_agent", call_id=call_id,
                                  arguments='{"timeout_ms": 1}'),))
    return ToolResponse((dict(type="function_call", name="wait", call_id=call_id,
                              arguments="{}"),))


class ScriptedLanguageModel:
    """Queued ToolResponses with dummy token traces for CPU GRPO tests."""

    def __init__(self, responses: list[ToolResponse] | None = None):
        self.responses = list(responses or [])
        self.lock = Lock()
        self.requests: list[dict] = []
        self.index = 0
        self._calls = 0

    def reset(self):
        self.index = 0
        self.requests.clear()

    def complete(self, *, role: str, instructions: str, input_items: list[dict],
                 tools: list[dict], required: bool) -> tuple[ToolResponse, GenerationTrace, dict]:
        with self.lock:
            self.requests.append(dict(role=role, instructions=instructions,
                                      input_items=input_items, tools=tools, required=required))
            self._calls += 1
            if self.index < len(self.responses):
                response = self.responses[self.index]
                self.index += 1
            else:
                response = _fallback_response(role, f"call_{self._calls}")
        completion = [ord(ch) % 17 + 1 for ch in (response.text or role)[:8]] or [1]
        trace = GenerationTrace(
            role=role,
            prompt_token_ids=[7, 8, 9],
            completion_token_ids=completion,
            old_logprobs=[-0.2] * len(completion),
            text=response.text,
        )
        record = dict(
            model="scripted", output=response.text, status=response.status or "completed",
            usage=dict(input_tokens=len(trace.prompt_token_ids),
                       output_tokens=len(trace.completion_token_ids),
                       total_tokens=len(trace.prompt_token_ids) + len(trace.completion_token_ids)),
            output_items=list(response.output),
        )
        return response, trace, record

    def completion_logprobs(self, trace: GenerationTrace, *, reference: bool = False) -> list[float]:
        shift = 0.05 if reference else 0.0
        return [value - shift for value in trace.old_logprobs]
