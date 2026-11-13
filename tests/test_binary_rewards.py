from motiverooms.env import MotiveRoomsEnv
from motiverooms.rewards import (
    DEFAULT_BINARY_STEP_PENALTY,
    binary_episode_reward,
    exit_opened,
    terminal_rewards,
)


SHARED = "rooms/examples/shared_mat.yaml"


def test_binary_success_is_one_when_no_turns_were_used():
    env = MotiveRoomsEnv.from_yaml(SHARED, turn_budget=8, mode="binary", binary_step_penalty=0.0)
    env.engine.agents["A"].bag.add("brass_key")
    env.step_joint({"A": "use(brass_key, exit)", "B": "wait()"})
    assert env.round_over
    assert exit_opened(env.engine)
    assert env.rewards() == {"A": 1.0, "B": 1.0}


def test_binary_failure_is_zero_for_every_agent():
    env = MotiveRoomsEnv.from_yaml(SHARED, turn_budget=1, mode="binary")
    env.step_joint({"A": "wait()", "B": "wait()"})
    assert env.round_over
    assert not exit_opened(env.engine)
    assert env.rewards() == {"A": 0.0, "B": 0.0}


def test_binary_step_penalty_reduces_reward_for_extra_turns():
    fast = MotiveRoomsEnv.from_yaml(SHARED, turn_budget=8, mode="binary", binary_step_penalty=0.1)
    slow = MotiveRoomsEnv.from_yaml(SHARED, turn_budget=8, mode="binary", binary_step_penalty=0.1)
    fast.engine.agents["A"].bag.add("brass_key")
    slow.engine.agents["A"].bag.add("brass_key")
    slow.step_joint({"A": "wait()", "B": "wait()"})
    slow.step_joint({"A": "use(brass_key, exit)", "B": "wait()"})
    fast.step_joint({"A": "use(brass_key, exit)", "B": "wait()"})
    assert fast.rewards()["A"] == 0.9
    assert slow.rewards()["A"] == 0.8
    assert fast.rewards()["A"] > slow.rewards()["A"]
    assert binary_episode_reward(
        slow.engine, turn_budget=slow.turn_budget, step_penalty=0.1,
    ) == 0.8


def test_binary_step_penalty_defaults_to_small_value():
    env = MotiveRoomsEnv.from_yaml(SHARED, turn_budget=8, mode="binary")
    assert env.binary_step_penalty == DEFAULT_BINARY_STEP_PENALTY
