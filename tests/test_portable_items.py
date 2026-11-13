"""Portable devices and components preserve access, ownership and puzzle dependencies."""
from copy import deepcopy
from dataclasses import replace

import pytest

from motiverooms.actions import parse_action
from motiverooms.engine import RoomEngine
from motiverooms.env import MotiveRoomsEnv
from motiverooms.experiment import replay, run_episode
from motiverooms.exploration_generator import generate_exploration_episode
from motiverooms.schema import Item, Node, Passage, Requirement, Room, RoomValidationError
from motiverooms.solver import solve_room


def room(hidden_batteries=False):
    return Room(id="portable_test", layout="shared", space="building", wings={"A": "building", "B": "building"},
                items={"unpowered_torch": Item("unpowered_torch", "unpowered UV torch",
                                                activation_requires="batteries", activation_result="uv_torch"),
                       "batteries": Item("batteries", "torch batteries"), "uv_torch": Item("uv_torch", "working UV torch")},
                codes={"exit_code": "0012"},
                nodes=(Node("bench", "shared", "spot", "A bench.", items=("unpowered_torch",), location="lab"),
                       Node("shelf", "shared", "search" if hidden_batteries else "spot", "A shelf.",
                            contents=("batteries",) if hidden_batteries else (),
                            items=() if hidden_batteries else ("batteries",), location="lab"),
                       Node("painting", "shared", "container", "Fluorescent markings.", requires=Requirement(items=("uv_torch",)),
                            contents=("inscription",), location="lab"),
                       Node("inscription", "shared", "clue", "Exit code.", hidden=True, code="exit_code", location="lab"),
                       Node("exit", "shared", "door", "An exit.", requires=Requirement(code="exit_code"), location="lab")),
                locations={"lab": "Lab", "archive": "Archive"},
                passages=(Passage("doorway", ("lab", "archive"), "An open doorway."),),
                start_locations={"A": "lab", "B": "lab"})


def tick(env, a="wait()", b="wait()"):
    return env.step_joint(dict(A=a, B=b))


def test_torch_and_batteries_can_be_carried_and_assembled_in_another_room():
    env = MotiveRoomsEnv(room(), turn_budget=20)
    assert tick(env, "take(unpowered_torch)")["A"].valid
    assert tick(env, "take(batteries)")["A"].valid
    assert "compartment accepts torch batteries" in tick(env, "inspect(unpowered_torch)")["A"].result
    tick(env, "move(archive)")
    assert "0012" not in env.observe("A")
    result = tick(env, "use(batteries, unpowered_torch)")["A"]
    assert result.valid
    assert env.engine.agents["A"].bag == {"uv_torch"}
    assert env.engine.consumed_items == {"batteries", "unpowered_torch"}
    assert not tick(env, "take(batteries)")["A"].valid
    assert not tick(env, "take(unpowered_torch)")["A"].valid
    assert not tick(env, "use(batteries, unpowered_torch)")["A"].valid
    assert tick(env, "inspect(uv_torch)")["A"].valid
    tick(env, "move(lab)")
    assert tick(env, "use(uv_torch, painting)")["A"].valid
    assert "0012" in tick(env, "inspect(inscription)")["A"].result


def test_ground_assembly_leaves_output_at_the_device_location_for_pickup():
    env = MotiveRoomsEnv(room(), turn_budget=10)
    tick(env, "take(batteries)")
    result = tick(env, "use(batteries, unpowered_torch)")["A"]
    assert result.valid
    assert env.engine.agents["A"].bag == set()
    assert "uv_torch" in env.engine.ground_items
    assert "uv_torch (item; source=bench)" in env.observe("B")
    assert "unpowered_torch (item; source=bench)" not in env.observe("B")
    assert tick(env, b="take(uv_torch)")["B"].valid
    assert not env.engine.ground_items
    assert not tick(env, "take(uv_torch)")["A"].valid
    assert env.engine.agents["B"].bag == {"uv_torch"}


def test_reverse_item_order_combines_held_torch_with_accessible_batteries():
    env = MotiveRoomsEnv(room(), turn_budget=10)
    assert not tick(env, "use(unpowered_torch, batteries)")["A"].valid
    tick(env, "take(unpowered_torch)")
    assert tick(env, "use(unpowered_torch, batteries)")["A"].valid
    assert env.engine.agents["A"].bag == {"uv_torch"}
    assert not tick(env, b="take(batteries)")["B"].valid


def test_other_workers_inventory_cannot_be_used_without_transfer():
    env = MotiveRoomsEnv(room(), turn_budget=15)
    tick(env, "take(batteries)", "take(unpowered_torch)")
    result = tick(env, "use(batteries, unpowered_torch)")["A"]
    assert not result.valid
    assert env.engine.agents["A"].bag == {"batteries"}
    assert env.engine.agents["B"].bag == {"unpowered_torch"}
    tick(env, "give(batteries)")
    assert tick(env, b="use(batteries, unpowered_torch)")["B"].valid
    assert env.engine.agents["B"].bag == {"uv_torch"}
    tick(env, b="give(uv_torch)")
    assert env.engine.agents["A"].bag == {"uv_torch"}


def test_hidden_batteries_and_unpowered_torch_cannot_bypass_dependencies():
    env = MotiveRoomsEnv(room(hidden_batteries=True), turn_budget=15)
    assert not tick(env, "take(batteries)")["A"].valid
    assert not tick(env, "take(uv_torch)")["A"].valid
    tick(env, "take(unpowered_torch)")
    assert tick(env, "use(unpowered_torch, painting)")["A"].result == "wrong"
    assert not tick(env, "inspect(inscription)")["A"].valid
    assert not tick(env, "use(unpowered_torch, batteries)")["A"].valid
    tick(env, "inspect(shelf)")
    tick(env, "take(batteries)")
    tick(env, "use(batteries, unpowered_torch)")
    assert tick(env, "use(uv_torch, painting)")["A"].valid


def test_remote_items_cannot_be_taken_inspected_or_combined():
    env = MotiveRoomsEnv(room(), turn_budget=10)
    tick(env, "take(batteries)")
    tick(env, "move(archive)")
    for raw in ("take(unpowered_torch)", "inspect(unpowered_torch)", "use(batteries, unpowered_torch)"):
        assert not tick(env, raw)["A"].valid
    assert env.engine.agents["A"].bag == {"batteries"}
    assert not env.engine.item_transformations


def test_same_tick_pickup_prevents_another_worker_modifying_held_device():
    env = MotiveRoomsEnv(room(), turn_budget=10)
    tick(env, "take(batteries)")
    result = tick(env, "use(batteries, unpowered_torch)", "take(unpowered_torch)")
    assert result["B"].valid and not result["A"].valid
    assert env.engine.agents["B"].bag == {"unpowered_torch"}
    assert not env.engine.item_transformations
    assert env.engine.agents["A"].bag == {"batteries"}


def test_two_workers_cannot_duplicate_a_portable_torch():
    env = MotiveRoomsEnv(room(), turn_budget=10)
    result = tick(env, "take(unpowered_torch)", "take(unpowered_torch)")
    assert result["A"].valid and not result["B"].valid
    assert env.engine.agents["A"].bag == {"unpowered_torch"}
    assert not env.engine.agents["B"].bag


def test_activation_preflight_does_not_mutate_state_and_schema_roundtrips():
    original = room()
    assert Room.from_dict(original.to_dict()) == original
    engine = RoomEngine(original, turn_budget=10)
    engine.step("A", "take(batteries)")
    before = deepcopy(engine.__dict__)
    assert engine.action_rejection_reason("A", parse_action("use(batteries, unpowered_torch)")) is None
    assert engine.__dict__ == before
    for kwargs in (dict(activation_result="missing"), dict(activation_requires="missing"),
                   dict(activation_result="unpowered_torch"), dict(activation_requires="uv_torch")):
        item = replace(original.items["unpowered_torch"], **kwargs)
        with pytest.raises(RoomValidationError):
            replace(original, items=dict(original.items, unpowered_torch=item))
    with pytest.raises(ValueError, match="item activation"):
        solve_room(original)


def test_portable_activation_replays_and_reset_restores_original_items(tmp_path):
    env = MotiveRoomsEnv(room(), turn_budget=10)
    class Policy:
        def __init__(self, actions):
            self.actions = iter(actions)
        def choose_action(self, observation):
            action = next(self.actions)
            return action, action
    path = tmp_path / "portable.jsonl"
    result = run_episode(env, dict(A=Policy(["take(unpowered_torch)", "take(batteries)", "use(batteries, unpowered_torch)"]),
                                   B=Policy(["wait()"] * 3)), path=path, max_steps=3)
    assert any(e["type"] == "physical_item_event" for e in result["events"])
    assert replay(path) == result["metrics"]
    env.reset()
    assert not env.engine.consumed_items and not env.engine.item_transformations
    assert tick(env, "take(unpowered_torch)")["A"].valid


@pytest.mark.parametrize("seed", [0, 42, 57, 91])
def test_default_portable_generated_puzzle_preserves_reference_and_station_comparison(seed):
    case = generate_exploration_episode(seed, version=2)
    station = generate_exploration_episode(seed, version=2, torch_affordance="explicit_station")
    assert case.metadata["torch_affordance"] == "portable"
    assert case.room.codes == station.room.codes
    assert case.metadata["reference"] == station.metadata["reference"]
    env = MotiveRoomsEnv(case.room, turn_budget=case.metadata["recommended_turn_budget"])
    for actions in case.metadata["reference"]:
        results = env.step_joint(actions)
        assert all(o.valid and o.result != "wrong" for o in results.values())
    assert env.round_over and all(s.escaped for s in env.engine.agents.values())
