"""Real autograd regressions; no downloaded model or GPU required."""

from contextlib import contextmanager
from types import SimpleNamespace
import json
import random

import pytest

torch = pytest.importorskip("torch")

from motiverooms.rl.qwen import QwenLoRAModel, QwenLoRASettings
from motiverooms.rl.traces import EpisodeRollout, GenerationTrace
from motiverooms.rl.trainer import GRPOConfig, GRPOTrainer, _torch_grpo_loss
from motiverooms.rl.algorithm import token_grpo_loss


class TinyPolicy(torch.nn.Module):
    def __init__(self, value=0.0):
        super().__init__()
        self.logit = torch.nn.Parameter(torch.tensor(value))
        self.reference = False
        self.live_graphs = 0

    def forward(self, tokens, **kwargs):
        # A two-token policy shared by all seats, with a frozen uniform reference.
        value = self.logit.detach() * 0 if self.reference else self.logit
        logits = torch.stack([value * 0, value]).expand(*tokens.shape, 2)
        if kwargs.get("logits_to_keep"):
            logits = logits[:, -kwargs["logits_to_keep"]:]
        if logits.requires_grad:
            self.live_graphs += 1
            assert self.live_graphs == 1, "Previous completion graph was retained"
            logits.register_hook(self._backward)
        return SimpleNamespace(logits=logits)

    def _backward(self, gradient):
        self.live_graphs -= 1
        return gradient

    @contextmanager
    def disable_adapter(self):
        self.reference = True
        try:
            yield
        finally:
            self.reference = False


def backend(value=0.0, temperature=0.8):
    result = object.__new__(QwenLoRAModel)
    result.torch = torch
    result.device = torch.device("cpu")
    result.model = TinyPolicy(value)
    result.settings = QwenLoRASettings(temperature=temperature)
    return result


def trace(model, token, count=1):
    result = GenerationTrace("/root/scout", [0], [token] * count, [],
                             temperature=model.settings.temperature)
    with torch.no_grad():
        result.old_logprobs = model.completion_logprobs(result)
    return result


def episode(traces, reward):
    return EpisodeRollout(traces, reward, reward > 0, 1, "test")


def trainer_for(model, rollouts, *, kl_coef=0.0):
    optimizer = torch.optim.SGD(model.trainable_parameters(), lr=0.1)
    trainer = GRPOTrainer(model, GRPOConfig(group_size=2, kl_coef=kl_coef), optimizer)
    trainer.group_rollouts = lambda room: rollouts
    return trainer


def test_real_gradient_increases_probability_of_successful_actions():
    model = backend()
    # Multiple completions test that each graph is freed before the next forward.
    good = episode([trace(model, 1), trace(model, 1, 2)], 1)
    bad = episode([trace(model, 0), trace(model, 0, 3)], 0)
    trainer = trainer_for(model, [good, bad])
    metrics = trainer.train_step(None)
    assert metrics["optimizer_step"]
    assert model.model.logit.item() > 0
    assert metrics["completion_tokens"] == 7
    assert model.model.live_graphs == 0


def test_tied_rewards_still_apply_kl_gradient_toward_reference():
    model = backend(value=1.0)
    rollouts = [episode([trace(model, 1)], 0) for _ in range(2)]
    metrics = trainer_for(model, rollouts, kl_coef=0.04).train_step(None)
    assert metrics["advantages"] == [0.0, 0.0]
    assert metrics["loss"] > 0
    assert metrics["optimizer_step"]
    assert 0 < model.model.logit.item() < 1.0


def test_episode_weight_does_not_grow_with_number_of_completions():
    def update(repeats):
        model = backend()
        rollouts = [episode([trace(model, 1)] * repeats, 1), episode([trace(model, 0)], 0)]
        trainer_for(model, rollouts).train_step(None)
        return model.model.logit.item()
    assert update(1) == pytest.approx(update(5))


def test_empty_completions_do_not_produce_nan_or_update():
    model = backend()
    empty = GenerationTrace("/root", [0], [], [])
    metrics = trainer_for(model, [episode([empty], 1), episode([empty], 0)]).train_step(None)
    assert metrics["loss"] == 0
    assert not metrics["optimizer_step"]


def test_no_reward_signal_and_no_kl_does_not_apply_weight_decay():
    model = backend(value=1.0)
    rollouts = [episode([trace(model, 1)], 0) for _ in range(2)]
    trainer = trainer_for(model, rollouts)
    trainer.optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=0.1, weight_decay=0.1)
    metrics = trainer.train_step(None)
    assert not metrics["optimizer_step"]
    assert model.model.logit.item() == 1.0


def test_nonfinite_gradients_cancel_optimizer_step():
    model = backend()
    rollouts = [episode([trace(model, 1)], 1), episode([trace(model, 0)], 0)]
    trainer = trainer_for(model, rollouts)
    model.model.logit.register_hook(lambda gradient: gradient * float("nan"))
    with pytest.raises(RuntimeError, match="non-finite"):
        trainer.train_step(None)
    assert model.model.logit.item() == 0


def test_gradient_clipping_bounds_actual_update():
    model = backend(temperature=0.001)
    rollouts = [episode([trace(model, 1)], 1), episode([trace(model, 0)], 0)]
    trainer = trainer_for(model, rollouts)
    trainer.config.max_grad_norm = 0.1
    metrics = trainer.train_step(None)
    assert metrics["grad_norm"] > 0.1
    assert 0 < model.model.logit.item() <= 0.010001


def test_tempered_scoring_matches_sampling_distribution():
    model = backend(value=1.0, temperature=0.5)
    item = trace(model, 1)
    expected = torch.log_softmax(torch.tensor([0.0, 2.0]), -1)[1].item()
    assert item.old_logprobs == pytest.approx([expected])
    # The trace records its temperature even if the backend settings change.
    model.settings.temperature = 2.0
    with torch.no_grad():
        assert model.completion_logprobs(item) == pytest.approx([expected])


def test_torch_loss_and_gradient_match_scalar_objective():
    new = torch.tensor([-0.2, -0.4], requires_grad=True)
    old = torch.tensor([-0.3, -0.2])
    ref = torch.tensor([-0.4, -0.1])
    loss = _torch_grpo_loss(new, old, ref, -0.7, clip_eps=0.2, kl_coef=0.04)
    expected = token_grpo_loss(new.tolist(), old.tolist(), ref.tolist(), -0.7)
    assert loss.item() == pytest.approx(expected)
    loss.backward()
    for index in range(2):
        plus, minus = new.detach().tolist(), new.detach().tolist()
        plus[index] += 1e-4
        minus[index] -= 1e-4
        finite_difference = (token_grpo_loss(plus, old.tolist(), ref.tolist(), -0.7)
                             - token_grpo_loss(minus, old.tolist(), ref.tolist(), -0.7)) / 2e-4
        assert new.grad[index].item() == pytest.approx(finite_difference, abs=1e-4)


def test_generation_clears_pretrained_sampling_filters():
    pytest.importorskip("transformers")
    from transformers import GenerationConfig
    model = backend()
    model.model.generation_config = GenerationConfig(top_k=20, top_p=0.7, repetition_penalty=1.2,
                                                   eos_token_id=1)
    model.tokenizer = SimpleNamespace(pad_token_id=0)
    settings = model._generation_config()
    assert settings.top_k == 0
    assert settings.top_p == 1.0
    assert settings.repetition_penalty == 1.0
    assert settings.temperature == 0.8
    assert settings.eos_token_id == 1


def test_real_qwen_lora_generation_and_scoring_agree(monkeypatch):
    pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen3_5TextConfig"):
        pytest.skip("Installed Transformers lacks Qwen 3.5")
    config = transformers.Qwen3_5TextConfig(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        layer_types=["full_attention"], max_position_embeddings=128,
        bos_token_id=1, eos_token_id=2, pad_token_id=0,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                         "partial_rotary_factor": 1.0},
    )
    base = transformers.Qwen3_5ForCausalLM(config)

    class Tokenizer:
        pad_token = "pad"
        pad_token_id = 0
        def apply_chat_template(self, *args, **kwargs):
            return "prompt"
        def __call__(self, text, **kwargs):
            assert kwargs["add_special_tokens"] is False
            return {"input_ids": torch.tensor([[1, 3]])}
        def decode(self, *args, **kwargs):
            return "test completion"

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: Tokenizer())
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: base)
    model = QwenLoRAModel(QwenLoRASettings(lora_rank=2, lora_alpha=4, max_new_tokens=3))
    scores = []
    generate = model.model.generate

    def capture_generation(**kwargs):
        assert not model.model.training
        result = generate(**kwargs, return_dict_in_generate=True, output_scores=True)
        scores.extend(result.scores)
        return result.sequences

    monkeypatch.setattr(model.model, "generate", capture_generation)
    _, item, _ = model.complete(role="/root", instructions="test", input_items=[],
                                tools=[], required=False)
    sampled = [torch.log_softmax(score[0], -1)[token].item()
               for score, token in zip(scores, item.completion_token_ids)]
    assert item.old_logprobs == pytest.approx(sampled, abs=1e-5)
    assert model.model.training
    values = model.completion_logprobs(item)
    assert values.detach().tolist() == pytest.approx(item.old_logprobs, abs=1e-5)
    reference = model.completion_logprobs(item, reference=True)
    assert not reference.requires_grad
    (-values.mean()).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.trainable_parameters())


def test_cli_evaluation_preserves_training_random_stream_and_saves_records(monkeypatch, tmp_path):
    import motiverooms.rl.qwen as qwen
    from scripts import train_grpo
    parameter = torch.nn.Parameter(torch.tensor(0.0))
    saver = SimpleNamespace(save_pretrained=lambda path: None)
    monkeypatch.setattr(qwen, "QwenLoRAModel", lambda settings: SimpleNamespace(
        trainable_parameters=lambda: [parameter], model=saver, tokenizer=saver,
    ))
    draws = []

    class Trainer:
        def __init__(self, *args, **kwargs):
            pass
        def load_room(self, seed):
            return seed
        def train_step(self, room):
            draws.append((random.random(), torch.rand(()).item()))
            return dict(loss=0, success_rate=0, rewards=[0, 0], reward_std=0,
                        optimizer_step=False)
        def evaluate(self):
            random.random()
            torch.rand(10)
            return dict(mean_reward=0, success_rate=0)

    monkeypatch.setattr(train_grpo, "GRPOTrainer", Trainer)
    path = tmp_path / "train.yaml"
    path.write_text(json.dumps(dict(seeds=[1, 2], eval_seeds=[3], eval_interval=1,
                                    sampling_seed=42, steps=2, output=str(tmp_path / "run"))))
    assert train_grpo.main(["--config", str(path)]) == 0
    python_rng = random.Random(42)
    torch_rng = torch.Generator().manual_seed(42)
    expected = [(python_rng.random(), torch.rand((), generator=torch_rng).item()) for _ in range(2)]
    assert draws == expected
    evaluations = [json.loads(line) for line in (tmp_path / "run/evaluation.jsonl").read_text().splitlines()]
    assert [item["step"] for item in evaluations] == [-1, 0, 1]
    assert (tmp_path / "run/config.json").is_file()
    assert len((tmp_path / "run/history.jsonl").read_text().splitlines()) == 2
