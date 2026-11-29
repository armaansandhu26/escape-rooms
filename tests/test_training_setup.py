"""Catch configuration mistakes before starting an expensive training job."""

import json
import pytest

from motiverooms.rl.trainer import GRPOConfig, load_train_config
from scripts.train_grpo import main


@pytest.mark.parametrize("options, field", [
    ({"group_size": 1}, "group_size"),
    ({"steps": 0}, "steps"),
    ({"learning_rate": "1e-5"}, "learning_rate"),
    ({"temperature": float("nan")}, "temperature"),
    ({"max_grad_norm": -1}, "max_grad_norm"),
    ({"max_steps": 0}, "max_steps"),
    ({"max_model_calls": 0}, "max_model_calls"),
    ({"max_model_calls": True}, "max_model_calls"),
    ({"eval_repeats": 0}, "eval_repeats"),
    ({"writing_station": "true"}, "writing_station"),
    ({"save_episode_logs": "true"}, "save_episode_logs"),
    ({"writing_station": True, "room": "fixed.yaml"}, "writing_station"),
    ({"max_subagents": None}, "max_subagents"),
    ({"writing_station": True, "num_rooms": 2}, "writing_station"),
    ({"writing_station": True, "exploration_version": 6}, "writing_station"),
    ({"lora_dropout": 0.1}, "lora_dropout"),
    ({"load_in_4bit": "false"}, "load_in_4bit"),
    ({"seeds": []}, "seeds"),
    ({"eval_interval": 1, "eval_seeds": [42]}, "Held-out"),
    ({"initial_workers": 3}, "initial_workers"),
    ({"mode": "competitive"}, "mode"),
])
def test_invalid_run_settings(options, field):
    with pytest.raises(ValueError, match=field):
        GRPOConfig(**options).validate()


def test_default_yaml_is_supported_and_dry_run_prints_resolved_config(capsys):
    load_train_config("config/train_grpo_qwen.yaml").validate()
    assert main(["--dry-run", "--steps", "1"]) == 0
    output = capsys.readouterr().out
    config = json.loads(output[output.index("{"):])
    assert config["steps"] == 1
    assert config["group_size"] == 4


def test_medium_config_generates_disjoint_training_and_development_rooms():
    from motiverooms.rl.client import ScriptedLanguageModel
    from motiverooms.rl.trainer import GRPOTrainer
    config = load_train_config("config/train_grpo_medium.yaml")
    config.validate()
    assert config.num_rooms == 4
    assert config.writing_station is True
    assert config.worker_lifecycle == "dynamic"
    assert config.initial_workers is None
    assert config.min_subagents == 1
    assert config.max_subagents is None
    assert config.group_size == 8
    assert config.save_episode_logs is True
    trainer = GRPOTrainer(ScriptedLanguageModel(), config)
    training_seeds = {config.training_seed(step) for step in range(config.steps)}
    assert not training_seeds & set(config.eval_seeds)
    assert not (training_seeds | set(config.eval_seeds)) & {1000000, 1000001}
    for seed in sorted(training_seeds | set(config.eval_seeds)):
        room = trainer.load_room(seed)
        assert trainer.room_budget(room) > 0
        assert len(room.locations) == 4
        assert {"notebook", "notepad", "shipping_receipt", "calendar_annotation"} <= {
            n.id for n in room.nodes if n.writing_capacity}
        assert any(item.writing_tool for item in room.items.values())
        assert room.node("shipping_receipt").code
        assert room.node("notepad").code
        assert room.node("calendar_annotation").code
        assert room.node("notebook").text


def test_medium_writing_is_exposed_to_workers_through_training_harness():
    from scripts.train_grpo import smoke_backend
    from motiverooms.rl.trainer import GRPOTrainer
    config = load_train_config("config/train_grpo_medium.yaml")
    config.max_steps = 2
    backend = smoke_backend()
    trainer = GRPOTrainer(backend, config)
    item = trainer.rollout(trainer.load_room(config.train_seed_start))
    assert item.reason not in {"policy_error", "api_error"}
    workers = [request for request in backend.requests if request["role"] != "/root"]
    assert workers
    for request in workers:
        names = {tool["name"] for tool in request["tools"]}
        assert "write_on" in names
        assert not {"write_note", "read_notes"} & names
    assert "physical_objects" in item.metadata
    assert "object_events" in item.metadata


@pytest.mark.parametrize("count", [1, 3])
def test_medium_orchestrator_can_choose_different_team_sizes(count):
    from motiverooms.rl.client import ScriptedLanguageModel
    from motiverooms.rl.trainer import GRPOTrainer
    from motiverooms.tool_calls import ToolResponse
    responses = [ToolResponse((dict(
        type="function_call", name="spawn_agent", call_id=f"spawn_{i}",
        arguments=json.dumps(dict(task_name=f"worker_{i}", message="Explore.", fork_turns="none")),
    ),)) for i in range(count)]
    responses.append(ToolResponse((dict(type="function_call", name="wait_agent", call_id="wait",
                                        arguments='{"timeout_ms": 1}'),)))
    backend = ScriptedLanguageModel(responses)
    config = load_train_config("config/train_grpo_medium.yaml")
    config.validate()
    config.max_steps = 2
    trainer = GRPOTrainer(backend, config)
    item = trainer.rollout(trainer.load_room(config.train_seed_start))
    assert item.reason not in {"policy_error", "api_error"}
    assert item.metadata["workers_created"] == count
    assert len({r["role"] for r in backend.requests if r["role"] != "/root"}) == count
    root = next(r for r in backend.requests if r["role"] == "/root")
    assert "Choose the count yourself" in root["instructions"]
    assert "kill_agent" in {t["name"] for t in root["tools"]}
    assert "exactly 2" not in root["instructions"]


def test_unknown_config_key_is_not_silently_ignored(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("learning_ratte: 0.001\n")
    with pytest.raises(ValueError, match="learning_ratte"):
        load_train_config(path)


@pytest.mark.parametrize("text", ["[]", "", "null"])
def test_non_mapping_yaml_is_rejected(tmp_path, text):
    path = tmp_path / "bad.yaml"
    path.write_text(text)
    with pytest.raises(ValueError, match="mapping"):
        load_train_config(path)


def test_preflight_reports_failure_without_loading_weights(monkeypatch):
    import motiverooms.rl.preflight as preflight
    monkeypatch.setattr(preflight, "training_preflight",
                        lambda **kwargs: {"ok": False, "errors": ["CUDA is unavailable"]})
    assert main(["--preflight"]) == 1


def test_existing_run_is_preserved_before_loading_weights(tmp_path):
    marker = tmp_path / "config.json"
    marker.write_text("original")
    with pytest.raises(ValueError, match="not empty"):
        main(["--output", str(tmp_path)])
    assert marker.read_text() == "original"


@pytest.mark.parametrize("bf16, ok", [(True, True), (False, False)])
def test_preflight_checks_visible_gpu_without_model_download(monkeypatch, bf16, ok):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import motiverooms.rl.preflight as preflight

    torch = SimpleNamespace(version=SimpleNamespace(cuda="test"), cuda=SimpleNamespace(
        is_available=lambda: True, device_count=lambda: 1,
        get_device_properties=lambda index: SimpleNamespace(name="test GPU", total_memory=24 * 2**30),
        device=lambda index: nullcontext(), is_bf16_supported=lambda: bf16,
    ))
    modules = dict(torch=torch, transformers=SimpleNamespace(Qwen3_5ForCausalLM=object),
                   peft=object(), accelerate=object())
    monkeypatch.setattr(preflight, "import_module", modules.__getitem__)
    monkeypatch.setattr(preflight.metadata, "version", lambda name: "test")
    report = preflight.training_preflight()
    assert report["ok"] is ok
    assert report["gpus"][0]["memory_gib"] == 24
    assert report["gpus"][0]["bf16"] is bf16


def test_preflight_missing_dependencies_are_actionable(monkeypatch):
    import motiverooms.rl.preflight as preflight

    def missing(name):
        raise preflight.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(preflight.metadata, "version", missing)
    report = preflight.training_preflight(load_in_4bit=True)
    assert not report["ok"]
    assert len(report["errors"]) == 5
    assert "bitsandbytes" in report["errors"][-1]
