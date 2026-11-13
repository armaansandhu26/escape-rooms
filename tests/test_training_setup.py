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
