"""Puzzle claims preserve report provenance, isolation and bounded history."""
import json

import pytest

from motiverooms.collaboration import ROOT, collaboration_tools
from motiverooms.collaboration_runner import CollaborationOrchestrator
from motiverooms.puzzle_board import PuzzleBoard, board_help, board_tools
from motiverooms.report_memory import ReportMemory
from motiverooms.tool_calls import ToolResponse


def call(name, **arguments):
    return ToolResponse((dict(type="function_call", name=name, call_id="call",
                              arguments=json.dumps(arguments)),))


def claim(note="receipt: crest 1 code 0051", **overrides):
    return dict(dict(section="clues", note=note, basis="reported", report_id="r1"), **overrides)


def memory():
    reports = ReportMemory()
    reports.record([dict(id="m1", author="/root/scout", kind="MESSAGE",
                         content="receipt: crest 1 code 0051; safe_2 has crest 3")], 2)
    return reports


def test_citations_preserve_zeroes_conflicts_hypotheses_and_snapshot_isolation():
    board = PuzzleBoard()
    reports = memory()
    assert board.update([claim()], reports.view(include_ids=True), 3) == {"accepted": 1}
    # Root's extraction can be wrong despite an authentic citation: never mark it verified.
    board.update([claim("receipt: crest 1 code 0052")], reports.view(include_ids=True), 4)
    hypothesis = claim("Maybe this opens safe_2", basis="hypothesis")
    board.update([hypothesis], reports.view(include_ids=True), 4)
    view = board.view()
    assert view["sections"]["clues"][0]["note"] == "receipt: crest 1 code 0051"
    assert all(e["unverified"] and e["author"] == "/root/scout" for e in view["sections"]["clues"])
    assert [e["basis"] for e in view["sections"]["clues"]] == ["reported", "reported", "hypothesis"]
    entry = view["sections"]["clues"][0]
    assert entry["quote"] == reports.view()["entries"][0]["text"]
    assert entry["first_message_id"] == entry["last_message_id"] == "m1"
    view["sections"]["clues"].clear()
    assert len(board.view()["sections"]["clues"]) == 3


@pytest.mark.parametrize("bad", [dict(report_id="private_tool_result"), dict(report_id="message_pending"),
                                  dict(note=51), dict(section="invented"), dict(basis="verified")])
def test_invalid_batch_is_atomic(bad):
    board = PuzzleBoard()
    invalid = dict(claim(), **bad)
    assert "error" in board.update([claim(), invalid], memory().view(include_ids=True), 3)
    assert not board.view()["sections"]["clues"]


def test_deduplication_eviction_and_citations_survive_report_eviction():
    board = PuzzleBoard(max_entries=2)
    reports = memory()
    board.update([claim()], reports.view(include_ids=True), 3)
    board.update([claim()], reports.view(include_ids=True), 4)
    assert len(board.entries) == 1
    board.update([claim("0052"), claim("0053")], reports.view(include_ids=True), 5)
    assert board.view()["evicted_claims"] == 1
    assert len(board.entries) == 2
    reports = ReportMemory(max_entries=1)
    assert all(e["quote"].startswith("receipt: crest 1 code 0051") for e in board.view()["sections"]["clues"])
    assert "error" in board.update([claim()], reports.view(include_ids=True), 6)
    tiny = PuzzleBoard(max_characters=1)
    tiny.update([claim()], memory().view(include_ids=True), 1)
    assert not tiny.entries and tiny.evicted == 1


class Client:
    def __init__(self):
        self.requests = []
        self.updates = []

    def complete_agent(self, **request):
        self.requests.append(request)
        return call("list_agents", board_updates=self.updates)


def test_board_updates_piggyback_existing_calls_only_and_survive_history_trimming():
    client = Client()
    controller = CollaborationOrchestrator(client, structured_puzzle_state=True)
    worker = controller.runtime.execute(ROOT, "spawn_agent", dict(
        task_name="scout", message="Explore", fork_turns="none"))["task_name"]
    controller.runtime.execute(worker, "send_message", dict(target=ROOT, message="crest 1 code 0051"))
    client.updates = [claim()]
    controller._root_turn(2)
    assert controller.puzzle_board.view()["sections"]["clues"][0]["note"] == claim()["note"]
    client.updates = []
    for step in range(3, 10):
        controller._root_turn(step)
    views = [json.loads(i["content"]) for i in client.requests[-1]["input_items"] if i.get("role") == "user"]
    assert sum("puzzle_board" in v for v in views) == 1
    assert sum("board_help" in v for v in views) == 1
    assert views[-1]["puzzle_board"]["sections"]["clues"][0]["quote"] == "crest 1 code 0051"
    assert len(client.requests) == 8
    assert not any(e["type"] == "collaboration_rejected" for e in controller.runtime.events)
    assert not any("board_updates" in e.get("arguments", {}) for e in controller.runtime.events)
    assert "puzzle_board" not in controller.runtime.drain(worker)[0]["content"]
    client.updates = [claim(report_id="private")]
    controller._root_turn(10)
    assert "error" in controller.board_update_feedback
    assert controller.board_update_feedback["available_report_ids"] == ["r1"]
    assert controller.runtime.events[-1]["action"] == "list_agents"


def test_board_schema_is_root_only_and_legacy_behavior_stays_available():
    original = collaboration_tools()
    augmented = board_tools(original)
    assert all("board_updates" not in t["parameters"]["properties"] for t in original)
    assert all("board_updates" in t["parameters"]["required"] for t in augmented)
    assert {t["name"] for t in augmented} == {t["name"] for t in original}
    controller = CollaborationOrchestrator(Client())
    assert controller.puzzle_board is None


def test_report_line_ids_are_stable_private_and_not_reused_after_eviction():
    reports = ReportMemory(max_entries=2)
    def record(mid, text, author="/root/scout"):
        reports.record([dict(id=mid, author=author, kind="MESSAGE", content=text)], 2)
    record("m1", "crest 1\ncode 0051")
    assert [e["report_id"] for e in reports.view(include_ids=True)["entries"]] == ["r1", "r2"]
    record("m2", "crest 1")
    assert reports.view(include_ids=True)["entries"][-1]["report_id"] == "r1"
    record("m3", "crest 1", author="/root/other")
    assert [e["report_id"] for e in reports.view(include_ids=True)["entries"]] == ["r1", "r3"]
    record("m4", "code 0051")
    assert [e["report_id"] for e in reports.view(include_ids=True)["entries"]] == ["r3", "r4"]
    assert all("report_id" not in e for e in reports.view()["entries"])


def test_worked_example_is_grounded_but_does_not_write_the_board():
    reports = memory().view(include_ids=True)
    board = PuzzleBoard()
    help_view = board_help(reports)
    example = help_view["example_update"]
    assert set(example) == {"section", "note", "basis", "report_id"}
    assert example["report_id"] == reports["entries"][0]["report_id"]
    assert example["note"] == reports["entries"][0]["text"]
    assert not board.entries
    assert board.update([example], reports, 3) == {"accepted": 1}
    assert board_help(ReportMemory().view(include_ids=True))["example_update"] is None


def test_worker_reports_alone_do_not_populate_board_or_change_worker_messages():
    client = Client()
    controller = CollaborationOrchestrator(client, structured_puzzle_state=True)
    worker = controller.runtime.execute(ROOT, "spawn_agent", dict(
        task_name="scout", message="Explore", fork_turns="none"))["task_name"]
    controller.runtime.execute(worker, "send_message", dict(target=ROOT, message="crest 1 code 0051"))
    controller._root_turn(1)
    assert not controller.puzzle_board.entries
    view = json.loads(client.requests[-1]["input_items"][-1]["content"])
    assert view["board_help"]["example_update"]["report_id"] == "r1"
    assert view["mailbox"][0]["content"] == "crest 1 code 0051"
