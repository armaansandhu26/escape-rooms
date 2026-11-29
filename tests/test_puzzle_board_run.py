"""Exercise the diagnostic CLI without GPU dependencies or downloaded weights."""
from contextlib import nullcontext
from dataclasses import asdict
import json
import sys
from types import SimpleNamespace

import pytest

from motiverooms.rl.trainer import GRPOConfig, GRPOTrainer, load_train_config
from scripts import train_grpo


def test_eval_only_exits_after_evaluation_without_optimizer_training_or_adapter_saves(monkeypatch, tmp_path):
    from motiverooms.rl import qwen
    fake_torch = SimpleNamespace(
        manual_seed=lambda seed: None, random=SimpleNamespace(fork_rng=nullcontext),
        version=SimpleNamespace(cuda=None))
    # No optimizer or model.save_pretrained exists: either would fail the test.
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(qwen, "QwenLoRAModel", lambda settings: object())
    calls = []

    class Trainer:
        def __init__(self, model, config, optimizer):
            assert optimizer is None
            assert config.structured_puzzle_state

        def evaluate(self):
            calls.append("evaluate")
            return dict(success_rate=0, mean_reward=0, reasons=["budget_exceeded"])

    monkeypatch.setattr(train_grpo, "GRPOTrainer", Trainer)
    output = tmp_path / "eval"
    assert train_grpo.main(["--config", "config/eval_grpo_puzzle_board.yaml", "--eval-only",
                            "--output", str(output)]) == 0
    assert calls == ["evaluate"]
    assert {p.name for p in output.iterdir()} == {"config.json", "runtime.json", "evaluation.jsonl"}
    assert json.loads((output / "runtime.json").read_text())["eval_only"] is True
    assert json.loads((output / "evaluation.jsonl").read_text())["step"] == -1


def test_control_config_changes_only_board_and_output(capsys):
    config = load_train_config("config/eval_grpo_puzzle_board.yaml")
    config.validate()
    assert config.max_model_calls == 80 and config.eval_repeats == 1
    assert list(config.eval_seeds) == [2000100]
    assert config.save_episode_logs and config.structured_puzzle_state
    assert train_grpo.main(["--config", "config/eval_grpo_puzzle_board.yaml", "--eval-only",
                            "--no-puzzle-board", "--dry-run"]) == 0
    output = capsys.readouterr().out
    resolved = json.loads(output[output.index("{"):])
    expected = json.loads(json.dumps(asdict(config)))
    expected["structured_puzzle_state"] = False
    assert resolved == expected


@pytest.mark.parametrize("flags", [["--smoke"], ["--resume", "absent.pt"]])
def test_eval_only_rejects_incompatible_modes(flags):
    with pytest.raises(ValueError, match="eval-only"):
        train_grpo.main(["--eval-only", *flags])


def test_old_checkpoint_defaults_board_off_and_cannot_resume_with_changed_protocol(monkeypatch):
    from motiverooms.rl.checkpoint import read_checkpoint
    config = GRPOConfig()
    saved = asdict(config)
    del saved["structured_puzzle_state"]
    checkpoint = dict(format_version=1, config=saved, next_step=5, parameters={}, optimizer={},
                      python_rng=None, torch_rng=None, cuda_rng=[])
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(load=lambda *a, **kw: checkpoint))
    assert read_checkpoint("old.pt", config)["next_step"] == 5
    config.structured_puzzle_state = True
    with pytest.raises(ValueError, match="structured_puzzle_state"):
        read_checkpoint("old.pt", config)


def test_board_enabled_real_rollout_logs_are_replayable_and_do_not_change_worker_tools(tmp_path):
    from motiverooms.experiment import replay
    config = load_train_config("config/eval_grpo_puzzle_board.yaml")
    config.output = str(tmp_path)
    config.max_steps = 2
    backend = train_grpo.smoke_backend()
    run = GRPOTrainer(backend, config)
    result = run.evaluate()["episodes"][0]
    assert result["reason"] not in {"policy_error", "api_error"}
    assert result["puzzle_board"]["sections"] == dict(clues=[], locks=[], dependencies=[], exit=[])
    for request in backend.requests:
        has_updates = any("board_updates" in t["parameters"]["properties"] for t in request["tools"])
        assert has_updates == (request["role"] == "/root")
    assert replay(tmp_path / result["episode_log"])["termination_reason"] == result["reason"]
