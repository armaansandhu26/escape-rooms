"""Persist the real orchestration event stream for every RL/eval episode."""
import json
from pathlib import Path

import pytest

from motiverooms.experiment import replay
from motiverooms.rl.trainer import GRPOTrainer, load_train_config
from scripts.train_grpo import smoke_backend


def trainer(tmp_path):
    config = load_train_config("config/train_grpo_medium.yaml")
    config.output = str(tmp_path)
    config.max_steps = 2
    config.group_size = 2
    config.eval_seeds = (2000100, 2000101)
    config.eval_repeats = 1
    return GRPOTrainer(smoke_backend(), config)


def test_training_and_eval_logs_are_separate_linked_complete_and_replayable(tmp_path):
    run = trainer(tmp_path)
    baseline = run.evaluate()
    metrics = run.train_step(run.load_room(run.config.train_seed_start))
    evaluated = run.evaluate()
    episodes = baseline["episodes"] + metrics["episodes"] + evaluated["episodes"]
    paths = [Path(item["episode_log"]) for item in episodes]
    assert len(set(paths)) == len(episodes) == 6
    assert all(not path.is_absolute() for path in paths)
    assert sum("train" in path.parts for path in paths) == 2
    assert sum("eval" in path.parts for path in paths) == 4
    assert any("step_00001" in path.parts for path in paths)
    for item, relative in zip(episodes, paths):
        path = tmp_path / relative
        events = [json.loads(line) for line in path.read_text().splitlines()]
        assert events[0]["type"] == "start"
        assert events[-2]["type"] == "end"
        assert events[-1]["type"] == "metrics"
        calls = [event for event in events if event["type"] == "model_call"]
        assert len(calls) == item["model_calls"]
        assert any(call["policy_role"] == "/root" for call in calls)
        assert any(call["policy_role"] != "/root" for call in calls)
        assert all({"instructions", "input_items", "tools", "required"} <= call["request"].keys()
                   for call in calls)
        assert any(event["type"] == "tool_result" for event in events)
        assert any(event["type"] == "joint_step" for event in events)
        assert any(event["type"] == "collaboration_call" and event["action"] == "spawn_agent"
                   for event in events)
        replayed = replay(path)
        assert replayed["termination_reason"] == item["reason"]
        assert replayed["physical_objects"] == item["physical_objects"]


@pytest.mark.parametrize("limit", [1, 8])
def test_capped_episodes_keep_logs_including_setup_failures(tmp_path, limit):
    run = trainer(tmp_path)
    run.config.max_model_calls = limit
    items = run.group_rollouts(run.load_room(run.config.train_seed_start))
    for item in items:
        assert item.reason == "budget_exceeded"
        path = tmp_path / item.metadata["episode_log"]
        events = [json.loads(line) for line in path.read_text().splitlines()]
        assert events[-2]["type"] == "end"
        assert replay(path)["termination_reason"] == "budget_exceeded"


def test_resumed_step_number_and_repeated_evaluations_get_unique_logs(tmp_path):
    run = trainer(tmp_path)
    run.completed_groups = 10
    room = run.load_room(run.config.training_seed(10))
    items = run.group_rollouts(room)
    assert all("step_00011" in item.metadata["episode_log"] for item in items)
    first, second = run.evaluate(), run.evaluate()
    assert {item["episode_log"] for item in first["episodes"]}.isdisjoint(
        item["episode_log"] for item in second["episodes"])
