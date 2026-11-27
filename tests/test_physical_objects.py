"""Physical annotations and dial state: local reads, costs, conflicts and replay."""
from copy import deepcopy
from dataclasses import replace
import json

import pytest
import yaml

from motiverooms.actions import ActionParseError, parse_action
from motiverooms.connected_generator import ConnectedRoomsConfig
from motiverooms.engine import RoomEngine
from motiverooms.env import MotiveRoomsEnv
from motiverooms.experiment import physical_object_metrics, replay, run_episode
from motiverooms.exploration_generator import generate_exploration_episode
from motiverooms.object_affordances import with_object_affordances
from motiverooms.object_affordances import with_writing_station
from motiverooms.schema import Item, Node, Passage, Requirement, Room, RoomValidationError
from motiverooms.tool_calls import ToolCall, tool_definitions
from scripts.evaluate import execute_plan, load_cases, make_plan


def room():
    return Room(id="physical_objects", layout="shared", space="building", wings={"A": "building", "B": "building"},
                codes={"exit": "9999", "letters": "A1B2C"},
                items={"pen": Item("pen", "ink pen", writing_tool=True),
                       "pencil": Item("pencil", "pencil", writing_tool=True)},
                nodes=(Node("desk", "shared", "search", "A desk.", contents=("receipt",), location="office"),
                       Node("receipt", "shared", "clue", "A printed receipt.", hidden=True, code="exit",
                            location="office", writing_capacity=32),
                       Node("notepad", "shared", "scenery", "Blank paper.", location="office", writing_capacity=32),
                       Node("tray", "shared", "spot", "A tray.", items=("pen", "pencil"), location="office"),
                       Node("letter_box", "shared", "container", "A small lockbox.", location="office",
                            requires=Requirement(code="letters"), dial_alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
                            dial_initial="00000"),
                       Node("exit", "shared", "door", "Exit.", location="office", requires=Requirement(code="exit"))),
                locations={"office": "Office", "archive": "Archive"},
                passages=(Passage("doorway", ("office", "archive"), "An open doorway."),),
                start_locations={"A": "office", "B": "office"})


def step(env, a="wait()", b="wait()"):
    return env.step_joint(dict(A=a, B=b))


def test_room_roundtrip_and_invalid_affordance_definitions():
    original = room()
    assert Room.from_dict(original.to_dict()).to_dict() == original.to_dict()
    for updates in [dict(writing_capacity=True), dict(writing_capacity=-1), dict(writing_capacity=2001),
                    dict(dial_alphabet="AA", dial_initial="00000"), dict(dial_initial="0"),
                    dict(dial_alphabet="ABC", dial_initial="AAAAA")]:
        node = original.node("letter_box") if "dial_alphabet" in updates or "dial_initial" in updates else original.node("notepad")
        with pytest.raises(RoomValidationError):
            replace(original, nodes=tuple(replace(n, **updates) if n.id == node.id else n for n in original.nodes))
    with pytest.raises(RoomValidationError):
        replace(original, items=dict(original.items, pen=Item("pen", "pen", writing_tool="yes")))


def test_four_room_writing_station_preserves_puzzle_and_supports_local_scribbling():
    original = generate_exploration_episode(1000100, ConnectedRoomsConfig(4), version=3)
    case = with_writing_station(original)
    assert case.room.codes == original.room.codes
    assert case.room.passages == original.room.passages
    assert case.room.items == original.room.items
    assert case.room.node("notebook").text == original.room.node("wall_plaque").text
    for index, surface in enumerate(("shipping_receipt", "notepad", "calendar_annotation"), 1):
        paper = case.room.node(surface)
        assert paper.code == original.room.node(f"evidence_{index}").code
        assert paper.hidden
        assert surface in case.room.node(f"mechanism_{index}").contents
    assert "station_pen" not in case.room.items
    env = MotiveRoomsEnv(case.room, turn_budget=100)
    # Solve the ordinary tool mechanisms and reveal the real clue papers first.
    for tick in case.metadata["reference"][:-1]:
        assert all(o.valid for o in env.step_joint(tick).values())
    pen = next(item for item in env.engine.agents["A"].bag if case.room.items[item].writing_tool)
    adjacency = {location: [] for location in case.room.locations}
    for passage in case.room.passages:
        a, b = passage.locations
        adjacency[a].append(b)
        adjacency[b].append(a)
    def visit(agent, destination):
        from collections import deque
        pending = deque([(env.engine.agents[agent].location, [])])
        seen = set()
        while pending:
            at, path = pending.popleft()
            if at == destination:
                for location in path:
                    assert env.engine.step(agent, f"move({location})").valid
                return
            if at not in seen:
                seen.add(at)
                pending.extend((neighbor, path + [neighbor]) for neighbor in adjacency[at])
    for surface in ("notebook", "notepad", "shipping_receipt", "calendar_annotation"):
        node = case.room.node(surface)
        printed = (node.text, node.code)
        marking = f"remember {surface} 00123"
        visit("A", node.location)
        visit("B", adjacency[node.location][0])
        assert env.engine.step("A", f"write_on({surface}, {pen}, {marking})").valid
        assert marking not in env.observe("B")
        assert not env.engine.step("B", f"inspect({surface})").valid
        assert (case.room.node(surface).text, case.room.node(surface).code) == printed
        visit("B", node.location)
        result = env.engine.step("B", f"inspect({surface})")
        assert result.valid and marking in result.result
    # Reframed papers leave the generator's constructive solution valid.
    fresh = MotiveRoomsEnv(case.room, turn_budget=case.metadata["recommended_turn_budget"])
    for tick in case.metadata["reference"]:
        assert all(o.valid for o in fresh.step_joint(tick).values())
    assert fresh.round_over


def test_native_and_text_calls_preserve_text_and_values():
    call = ToolCall("write", "write_on", json.dumps(dict(surface_id="notepad", tool_id="pen", text="A: 007, B: 012 (checked).\nDone.")))
    action = call.action(object_affordances=("write_on",))
    assert parse_action(str(action)) == action
    assert action.args[2] == "A: 007, B: 012 (checked). Done."
    assert parse_action("set_dials(letter_box, 00Ab9)").args[1] == "00Ab9"
    with pytest.raises(ActionParseError):
        call.action()
    with pytest.raises(ActionParseError):
        parse_action("set_dials(letter_box, A B)")
    assert not {"write_on", "set_dials"} & {t["name"] for t in tool_definitions()}
    assert {"write_on", "set_dials"} <= {t["name"] for t in tool_definitions(object_affordances=("write_on", "set_dials"))}


def test_writing_requires_carried_tool_local_visible_surface_and_space():
    env = MotiveRoomsEnv(room(), turn_budget=20)
    assert not step(env, "write_on(notepad, pen, abc)")["A"].valid
    step(env, "take(pen)")
    assert not step(env, "write_on(receipt, pen, abc)")["A"].valid  # concealed
    assert not step(env, "write_on(desk, pen, abc)")["A"].valid
    step(env, "inspect(desk)")
    assert step(env, "write_on(receipt, pen, abc)")["A"].valid
    assert step(env, "write_on(receipt, pen, xyz)")["A"].valid
    assert not step(env, "write_on(receipt, pen, " + "x" * 27 + ")")["A"].valid
    assert len(env.engine.annotations["receipt"]) == 2
    step(env, "move(archive)")
    assert not step(env, "write_on(notepad, pen, remote)")["A"].valid
    assert env.engine.agents["A"].turns_left == 10  # rejected physical actions also cost turns


def test_markings_are_persistent_read_locally_and_do_not_replace_printed_clues():
    env = MotiveRoomsEnv(room(), turn_budget=20)
    step(env, "take(pen)", "move(archive)")
    step(env, "inspect(desk)")
    step(env, "write_on(receipt, pen, Hidden marking)")
    assert "Hidden marking" not in env.observe("B")
    assert not step(env, b="inspect(receipt)")["B"].valid
    step(env, b="move(office)")
    assert "Hidden marking" not in env.observe("B")
    result = step(env, b="inspect(receipt)")["B"].result
    assert "9999" in result and "Hidden marking" in result
    assert env.engine.agents["B"].read_codes["receipt"] == "9999"
    assert env.room.codes["exit"] == "9999"
    assert "A" not in result.split("Handwritten markings:", 1)[1]  # no automatic author labels
    stats = physical_object_metrics(env.engine.object_events)
    assert stats["surface_writes"] == 1 and stats["cross_agent_exposures"] == 1
    step(env, b="inspect(receipt)")
    assert physical_object_metrics(env.engine.object_events)["cross_agent_exposures"] == 1


def test_inspection_in_same_tick_reads_old_version_and_edits_conflict_deterministically():
    env = MotiveRoomsEnv(room(), turn_budget=20)
    step(env, "take(pen)", "take(pencil)")
    same = step(env, "write_on(notepad, pen, new text)", "inspect(notepad)")
    assert "new text" not in same["B"].result
    assert "new text" in step(env, b="inspect(notepad)")["B"].result
    edits = step(env, "write_on(notepad, pen, A)", "write_on(notepad, pencil, B)")
    assert edits["A"].valid and not edits["B"].valid
    assert [m["text"] for m in env.engine.annotations["notepad"]] == ["new text", "A"]
    assert env.engine.agents["A"].turns_left == env.engine.agents["B"].turns_left == 16


def test_dials_unlock_then_remain_adjustable_without_changing_combination():
    env = MotiveRoomsEnv(room(), turn_budget=20)
    assert not step(env, "set_dials(letter_box, short)")["A"].valid
    assert step(env, "set_dials(letter_box, WRONG)")["A"].valid
    assert "letter_box" not in env.engine.opened_nodes
    assert step(env, "set_dials(letter_box, A1B2C)")["A"].valid
    assert "letter_box" in env.engine.opened_nodes
    assert step(env, "set_dials(letter_box, HELLO)")["A"].valid
    assert "letter_box" in env.engine.opened_nodes
    assert env.room.codes["letters"] == "A1B2C"
    assert "HELLO" not in env.observe("B")
    result = step(env, b="inspect(letter_box)")["B"].result
    assert "HELLO" in result and "A1B2C" not in result
    assert physical_object_metrics(env.engine.object_events)["cross_agent_exposures"] == 1
    step(env, b="move(archive)")
    assert not step(env, b="set_dials(letter_box, REMOT)")["B"].valid


def test_dial_edit_conflicts_and_no_same_tick_read_of_new_setting():
    env = MotiveRoomsEnv(room(), turn_budget=10)
    result = step(env, "set_dials(letter_box, HELLO)", "inspect(letter_box)")
    assert "00000" in result["B"].result and "HELLO" not in result["B"].result
    result = step(env, "set_dials(letter_box, FIRST)", "set_dials(letter_box, OTHER)")
    assert result["A"].valid and not result["B"].valid
    assert env.engine.dial_states["letter_box"]["value"] == "FIRST"


def test_action_rejection_is_readonly_and_matches_execution():
    engine = RoomEngine(room(), turn_budget=10)
    for raw in ["write_on(notepad, pen, text)", "set_dials(letter_box, BAD)", "write_on(receipt, pen, text)"]:
        action = parse_action(raw)
        before = deepcopy(engine.__dict__)
        rejection = engine.action_rejection_reason("A", action)
        assert rejection and engine.__dict__ == before
        assert engine.step("A", action).result == rejection


def test_object_state_and_read_exposures_survive_replay(tmp_path):
    env = MotiveRoomsEnv(room(), turn_budget=10)
    class Policy:
        def __init__(self, actions):
            self.actions = iter(actions)
        def choose_action(self, observation):
            action = next(self.actions)
            return action, action
    path = tmp_path / "objects.jsonl"
    result = run_episode(env, dict(
        A=Policy(["take(pen)", "write_on(notepad, pen, 00123)", "set_dials(letter_box, HELLO)", "wait()"]),
        B=Policy(["wait()", "wait()", "inspect(notepad)", "inspect(letter_box)"])), path=path, max_steps=4)
    assert result["metrics"]["physical_objects"]["cross_agent_exposures"] == 2
    assert any(e["type"] == "physical_object_event" for e in result["events"])
    assert replay(path) == result["metrics"]


def test_overlays_keep_original_puzzle_and_reference_unchanged():
    case = generate_exploration_episode(42, ConnectedRoomsConfig(3), version=2)
    baseline, writing, both = [with_object_affordances(case, c) for c in ("baseline", "writing", "writing_dials")]
    assert baseline.room.to_dict() == case.room.to_dict()
    assert baseline.room.codes == writing.room.codes == both.room.codes
    assert baseline.metadata["reference"] == writing.metadata["reference"] == both.metadata["reference"]
    for variant in (writing, both):
        assert variant.room.items["pen"].writing_tool
        assert variant.room.node("shipping_receipt").writing_capacity
        assert variant.room.node("calendar_annotation").writing_capacity
        assert variant.room.node("notepad").writing_capacity
    assert not writing.room.node("document_safe").dial_alphabet
    assert both.room.node("document_safe").dial_alphabet
    assert MotiveRoomsEnv(writing.room).object_affordances == ("write_on",)
    assert MotiveRoomsEnv(both.room).object_affordances == ("write_on", "set_dials")
    for hint in ("teammate", "communicat", "leave a message"):
        assert hint not in json.dumps([t for t in tool_definitions(object_affordances=("write_on", "set_dials"))
                                     if t["name"] in {"write_on", "set_dials"}]).lower()


def test_matched_batch_offline_groups_conditions_and_replays(tmp_path):
    with open("config/eval_physical_objects_v6.yaml") as source:
        config = yaml.safe_load(source)
    config.update(seeds=[42], progress=False)
    cases = load_cases(config, "unused")
    assert len(cases) == 3
    records = execute_plan(config, make_plan(config, cases, offline=True), tmp_path / "batch", offline=True)
    assert len(records) == 3
    assert all(r["metrics"]["joint_escape"] for r in records)
    rows = json.loads((tmp_path / "batch/summary.json").read_text())
    assert {r["object_condition"] for r in rows} == {"baseline", "writing", "writing_dials"}


def test_v6_executes_object_tools_and_does_not_deliver_physical_edits_to_root(tmp_path):
    from motiverooms.llm_policy import LLMAgentPolicy
    from motiverooms.orchestration import OrchestratorLimits, ScriptedOrchestrator, run_orchestrated_episode
    from motiverooms.tool_calls import ToolResponse
    class Client:
        def __init__(self, actions):
            self.actions = iter(actions)
            self.requests = []
        def complete_agent(self, **request):
            self.requests.append(deepcopy(request))
            action = parse_action(next(self.actions))
            schema = next(t for t in request["tools"] if t["name"] == action.verb)
            return ToolResponse((dict(type="function_call", name=action.verb, call_id=f"call_{len(self.requests)}",
                                      arguments=json.dumps(dict(zip(schema["parameters"]["required"], action.args)))),))
    sequences = dict(worker_1=["take(pen)", "write_on(notepad, pen, code 00123, checked)",
                               "set_dials(letter_box, HELLO)", "wait()"],
                     worker_2=["wait()", "wait()", "inspect(notepad)", "inspect(letter_box)"])
    clients = {}
    def factory(agent, env, assignment):
        clients[agent] = Client(sequences[agent])
        return LLMAgentPolicy(agent, clients[agent], coordination=True, navigation=True,
                              shared_room=True, teammates=env.agent_ids, assignment=assignment)
    controller = ScriptedOrchestrator(OrchestratorLimits(min_subagents=2), context_version="v6")
    path = tmp_path / "v6-objects.jsonl"
    result = run_orchestrated_episode(room(), controller, factory, path=path, turn_budget=10, max_steps=4)
    assert result["end"]["reason"] == "max_steps"
    assert result["metrics"]["physical_objects"]["cross_agent_exposures"] == 2
    assert "HELLO" not in json.dumps(controller.conversations["/root"].history)
    assert "code 00123, checked" not in json.dumps(controller.conversations["/root"].history)
    assert "code 00123, checked" in json.dumps(clients["worker_2"].requests[-1])
    assert replay(path) == result["metrics"]


def test_narration_supports_new_physical_actions():
    from motiverooms.narrative import narrate_turn
    engine = RoomEngine(room(), turn_budget=5)
    for action in ("take(pen)", "write_on(notepad, pen, words)", "set_dials(letter_box, HELLO)"):
        outcome = engine.step("A", action)
        tag, text = narrate_turn(engine.room, "A", action, outcome, engine=engine)
        assert text and tag
