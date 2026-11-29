"""Puzzle claims preserve report provenance, isolation and bounded history."""
import json

import pytest

from motiverooms.collaboration import ROOT, collaboration_tools
from motiverooms.collaboration_runner import CollaborationOrchestrator
from motiverooms.puzzle_board import PuzzleBoard, board_tools
from motiverooms.report_memory import ReportMemory
from motiverooms.tool_calls import ToolResponse


def call(name, **arguments):
    return ToolResponse((dict(type="function_call", name=name, call_id="call",
                              arguments=json.dumps(arguments)),))


def claim(value="0051", **overrides):
    return dict(section="clues", subject="receipt", attribute="code", value=value,
                basis="reported", message_id="m1", quote="crest 1 code 0051", **overrides)


def memory():
    reports = ReportMemory()
    reports.record([dict(id="m1", author="/root/scout", kind="MESSAGE",
                         content="receipt: crest 1 code 0051; safe_2 has crest 3")], 2)
    return reports


def test_citations_preserve_zeroes_conflicts_hypotheses_and_snapshot_isolation():
    board = PuzzleBoard()
    reports = memory()
    assert board.update([claim()], reports.view(), 3) == {"accepted": 1}
    # Root's extraction can be wrong despite an authentic citation: never mark it verified.
    board.update([claim("0052")], reports.view(), 4)
    hypothesis = dict(claim(), basis="hypothesis", attribute="target", value="safe_2")
    board.update([hypothesis], reports.view(), 4)
    view = board.view()
    assert view["sections"]["clues"][0]["value"] == "0051"
    assert all(e["unverified"] and e["author"] == "/root/scout" for e in view["sections"]["clues"])
    assert view["differing_claims"][0]["values"] == ["0051", "0052"]
    view["sections"]["clues"].clear()
    assert len(board.view()["sections"]["clues"]) == 3


@pytest.mark.parametrize("bad", [dict(message_id="private_tool_result"), dict(quote="not delivered"),
                                  dict(value=51), dict(section="invented"), dict(basis="verified")])
def test_invalid_batch_is_atomic(bad):
    board = PuzzleBoard()
    invalid = dict(claim(), **bad)
    assert "error" in board.update([claim(), invalid], memory().view(), 3)
    assert not board.view()["sections"]["clues"]


def test_deduplication_eviction_and_citations_survive_report_eviction():
    board = PuzzleBoard(max_entries=2)
    reports = memory()
    board.update([claim()], reports.view(), 3)
    board.update([claim()], reports.view(), 4)
    assert len(board.entries) == 1
    board.update([claim("0052"), claim("0053")], reports.view(), 5)
    assert board.view()["evicted_claims"] == 1
    assert len(board.entries) == 2
    reports = ReportMemory(max_entries=1)
    assert all(e["quote"] == "crest 1 code 0051" for e in board.view()["sections"]["clues"])
    assert "error" in board.update([claim()], reports.view(), 6)
    tiny = PuzzleBoard(max_characters=1)
    tiny.update([claim()], memory().view(), 1)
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
    sent = controller.runtime.execute(worker, "send_message", dict(target=ROOT, message="crest 1 code 0051"))
    client.updates = [dict(claim(), message_id=sent["message_id"])]
    controller._root_turn(2)
    assert controller.puzzle_board.view()["sections"]["clues"][0]["value"] == "0051"
    client.updates = []
    for step in range(3, 10):
        controller._root_turn(step)
    views = [json.loads(i["content"]) for i in client.requests[-1]["input_items"] if i.get("role") == "user"]
    assert sum("puzzle_board" in v for v in views) == 1
    assert views[-1]["puzzle_board"]["sections"]["clues"][0]["quote"] == "crest 1 code 0051"
    assert len(client.requests) == 8
    assert not any(e["type"] == "collaboration_rejected" for e in controller.runtime.events)
    assert not any("board_updates" in e.get("arguments", {}) for e in controller.runtime.events)
    assert "puzzle_board" not in controller.runtime.drain(worker)[0]["content"]
    client.updates = [dict(claim(), message_id="private")]
    controller._root_turn(10)
    assert "error" in controller.board_update_feedback
    assert controller.runtime.events[-1]["action"] == "list_agents"


def test_board_schema_is_root_only_and_legacy_behavior_stays_available():
    original = collaboration_tools()
    augmented = board_tools(original)
    assert all("board_updates" not in t["parameters"]["properties"] for t in original)
    assert all("board_updates" in t["parameters"]["required"] for t in augmented)
    assert {t["name"] for t in augmented} == {t["name"] for t in original}
    controller = CollaborationOrchestrator(Client())
    assert controller.puzzle_board is None
