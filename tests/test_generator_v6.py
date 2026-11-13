"""V6 closes the semantic weaknesses while keeping old experiments reproducible."""
from dataclasses import replace
import random

import pytest

from motiverooms.connected_generator import ConnectedRoomsConfig
from motiverooms.env import MotiveRoomsEnv
from motiverooms.exploration_generator import generate_exploration_episode
from motiverooms.intertwined_exploration import generate_intertwined_episode, verify_intertwined_episode
from motiverooms.intertwined_templates import FAMILIES, make_mechanism
from motiverooms.object_affordances import with_object_affordances
from motiverooms.rl.client import ScriptedLanguageModel
from motiverooms.rl.trainer import GRPOConfig, GRPOTrainer, load_train_config
from scripts.audit_generator_quality import candidates


@pytest.mark.parametrize("family", FAMILIES)
def test_every_v6_record_removes_real_ambiguity(family):
    for seed in range(100):
        puzzle = make_mechanism(family, random.Random(seed), revision=2)
        assert candidates(puzzle) == {puzzle.answer}
        for dropped in (0, 1):
            remaining = candidates(puzzle, dropped)
            assert puzzle.answer in remaining
            assert len(remaining) > 1, (family, seed, dropped)


def test_v5_seed_is_unchanged_from_original_audit():
    case = generate_exploration_episode(0, ConnectedRoomsConfig(1), version=5)
    assert case.metadata["solvability_certificate"]["room_sha256"] == "f80be84c09f95811f764d38d3f421e5add9785b58af9a0872531010c4cb68649"


def test_bootstrap_families_and_circuit_shape_vary():
    cases = [generate_exploration_episode(seed, ConnectedRoomsConfig(3)) for seed in range(30)]
    assert all(c.metadata["generator_version"] == 6 for c in cases)
    assert len({c.metadata["modules"][0]["family"] for c in cases}) == 5
    assert len({tuple(m["family"] for m in c.metadata["modules"][:2]) for c in cases}) > 10
    circuits = [make_mechanism("circuit", random.Random(seed), revision=2) for seed in range(100)]
    assert {len(p.answer.split("; ")) for p in circuits} == {2, 3, 4}
    assert len({len(p.task.splitlines()) for p in circuits}) >= 4


@pytest.mark.parametrize("size", [1, 3, 8, 16, 20])
def test_v6_replays_and_final_code_cannot_bypass_stations(size):
    case = generate_intertwined_episode(42, ConnectedRoomsConfig(size), version=6)
    env = MotiveRoomsEnv(case.room, turn_budget=case.metadata["recommended_turn_budget"])
    assert not env.engine.step("A", f"enter({case.room.codes['exit_code']}, final_exit)").valid
    env.reset()
    for tick in case.metadata["reference"]:
        assert all(o.valid and o.result != "wrong" for o in env.step_joint(tick).values())
    assert all(a.escaped for a in env.engine.agents.values())


@pytest.mark.parametrize("condition", ["baseline", "writing", "writing_dials"])
def test_v6_overlays_reverify(condition):
    case = generate_intertwined_episode(42, ConnectedRoomsConfig(3), version=6)
    case = with_object_affordances(case, condition)
    assert verify_intertwined_episode(case) == case.metadata["solvability_certificate"]


def test_fresh_training_seeds_skip_heldout_values_without_repetition():
    config = GRPOConfig(seed_strategy="fresh", train_seed_start=10,
                        eval_seeds=(9, 10, 11, 15, 15, 30), eval_interval=1)
    config.validate()
    seeds = [config.training_seed(step) for step in range(100)]
    assert seeds[:4] == [12, 13, 14, 16]
    assert len(set(seeds)) == 100
    assert not set(seeds) & set(config.eval_seeds)
    assert seeds == [config.training_seed(step) for step in range(100)]
    assert replace(config, seed_strategy="cycle", seeds=(1, 2)).training_seed(2) == 1


def test_training_budget_and_reward_cover_witness():
    config = load_train_config("config/train_grpo_qwen.yaml")
    config.validate()
    trainer = GRPOTrainer(ScriptedLanguageModel(), config)
    seed = config.training_seed(0)
    room = trainer.load_room(seed)
    case = generate_exploration_episode(seed, ConnectedRoomsConfig(config.num_rooms), version=config.exploration_version)
    assert trainer.room_budget(room) == case.metadata["recommended_turn_budget"]
    assert config.max_steps is None
    env = MotiveRoomsEnv(room, turn_budget=trainer.room_budget(room), mode="binary",
                        binary_step_penalty=config.binary_step_penalty)
    for tick in case.metadata["reference"]:
        assert all(o.valid and o.result != "wrong" for o in env.step_joint(tick).values())
    assert all(a.escaped for a in env.engine.agents.values())
    from motiverooms.rewards import binary_episode_reward
    assert binary_episode_reward(env.engine, turn_budget=env.turn_budget,
                                 step_penalty=config.binary_step_penalty) > 0
    trainer.config.turn_budget = 17
    assert trainer.room_budget(room) == 17


def test_fresh_seed_mode_rejects_fixed_room():
    with pytest.raises(ValueError, match="generated rooms"):
        GRPOConfig(seed_strategy="fresh", room="fixed.yaml").validate()
