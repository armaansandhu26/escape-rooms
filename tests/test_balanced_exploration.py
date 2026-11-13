"""Constructive solvability, balanced load and actual pen dependencies."""
import random

import pytest

from motiverooms.connected_generator import ConnectedRoomsConfig
from motiverooms.env import MotiveRoomsEnv
from motiverooms.exploration_generator import generate_exploration_episode
from motiverooms.object_affordances import with_object_affordances
from motiverooms.schema import Room


@pytest.mark.parametrize('count', [1, 2, 3, 4, 8, 16, 20])
def test_balanced_reference_and_workload(count):
    for seed in range(20):
        case = generate_exploration_episode(seed, ConnectedRoomsConfig(count), version=3)
        assert case.metadata['generator_version'] == 3
        assert Room.from_dict(case.room.to_dict()) == case.room
        modules = case.metadata['modules']
        assert {m['required_actions'] for m in modules} == {8}
        assert {m['dependency_depth'] for m in modules} == {3}
        for location in case.room.locations:
            assert sum(m['location'] == location for m in modules) == 1
            assert sum(m['destination'] == location for m in modules) == 1
        if count > 1:
            assert all(m['location'] != m['destination'] for m in modules)
        env = MotiveRoomsEnv(case.room, turn_budget=case.metadata['recommended_turn_budget'])
        for tick in case.metadata['reference']:
            outcomes = env.step_joint(tick)
            assert all(o.valid and o.result != 'wrong' for o in outcomes.values()), (seed, count, tick, outcomes)
        assert env.round_over and all(a.escaped for a in env.engine.agents.values())
        assert env.env_step == case.metadata['reference_joint_steps']
        assert env.env_step <= 12 * count + 4


def test_pen_is_required_and_can_also_write():
    case = generate_exploration_episode(42, ConnectedRoomsConfig(1), version=3)
    module = case.metadata['modules'][0]
    pen = module['tool']
    assert case.room.items[pen].writing_tool
    env = MotiveRoomsEnv(case.room, turn_budget=100)
    assert not env.engine.step('A', f"inspect({module['clue']})").valid
    assert not env.engine.step('A', f"use({pen}, {module['challenge']})").valid
    for action in case.metadata['reference_actions'][:4]:
        assert env.engine.step('A', action).valid
    assert not env.engine.step('A', f"inspect({module['clue']})").valid
    assert env.engine.step('A', f'write_on(notebook, {pen}, "remember the symbols")').valid
    assert env.engine.step('A', f"use({pen}, {module['challenge']})").valid
    assert env.engine.step('A', f"inspect({module['clue']})").valid


def test_seed_reproducibility_variation_and_implicit_sequence():
    before = random.getstate()
    cases = [generate_exploration_episode(seed, ConnectedRoomsConfig(16), version=3) for seed in range(12)]
    assert random.getstate() == before
    assert cases[0] == generate_exploration_episode(0, ConnectedRoomsConfig(16), version=3)
    assert len({c.room.node('wall_plaque').text for c in cases}) == len(cases)
    for case in cases:
        plaque = case.room.node('wall_plaque')
        assert len(plaque.text.split(' → ')) == 16
        assert not any(word in (plaque.desc + plaque.text).lower() for word in ['exit', 'concatenate', 'digit', 'order'])
        assert 'plaque' not in case.room.node('final_exit').desc
        assert {m['template'] for m in case.metadata['modules']} == {0, 1, 2, 3}


@pytest.mark.parametrize('condition', ['baseline', 'writing', 'writing_dials'])
def test_object_conditions_preserve_solution(condition):
    case = with_object_affordances(generate_exploration_episode(42, ConnectedRoomsConfig(16), version=3), condition)
    env = MotiveRoomsEnv(case.room, turn_budget=case.metadata['recommended_turn_budget'])
    for tick in case.metadata['reference']:
        assert all(o.valid and o.result != 'wrong' for o in env.step_joint(tick).values())
    assert env.round_over


def test_v3_rejects_inapplicable_torch_overrides():
    with pytest.raises(ValueError, match='versions 1 and 2'):
        generate_exploration_episode(42, version=3, torch_affordance='portable')
