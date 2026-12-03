import json

from motiverooms.collaboration import ROOT
from motiverooms.collaboration_runner import CollaborationOrchestrator
from motiverooms.report_memory import ReportMemory
from motiverooms.report_summary import summarize_reports
from motiverooms.tool_calls import ToolResponse


def test_summary_keeps_code_purpose_and_waits_for_unambiguous_fragments():
    memory = ReportMemory()

    def report(message_id, content):
        memory.record([dict(author="/root/worker_1", id=message_id,
                            kind="MESSAGE", content=content)], step=0)
        return summarize_reports(memory.view())

    summary = report("m1", "final_exit is locked. wall_plaque: sun → moon. "
                     "evidence_1 (crest 1) reads code 9239. safe_2 (locked, code 9239 failed). "
                     "I opened safe_1. Inside was fragment_1, a tile reading 'sun: 05'.")
    assert summary["exit_objective"]["unresolved_labels"] == ["moon"]
    assert summary["crest_codes"][0]["code"] == "9239"
    assert summary["reported_open_safes"][0]["lock"] == "safe_1"
    assert summary["rejected_codes"] == [
        dict(lock="safe_2", code="9239", author="/root/worker_1", message_id="m1", step=0),
    ]

    summary = report("m2", "safe_2 is now open. Inside is fragment_2 (moon: 38).")
    assert summary["exit_objective"]["candidate_code"] == "0538"
    assert summary["exit_objective"]["status"] == "ready_to_attempt"
    assert summary["rejected_codes"][0]["message_id"] == "m1"

    summary = report("m3", "Correction: fragment_2 (moon: 39).")
    assert "candidate_code" not in summary["exit_objective"]
    assert summary["exit_objective"]["unresolved_labels"] == ["moon"]
    assert {item["digits"] for item in summary["exit_fragments"] if item["label"] == "moon"} == {"38", "39"}


def test_summary_is_opt_in_and_only_in_the_latest_root_view():
    class Client:
        def __init__(self):
            self.inputs = []

        def complete_agent(self, *, input_items, **_):
            self.inputs = input_items
            return ToolResponse((
                dict(type="function_call", name="list_agents", call_id="list", arguments="{}"),
            ))

    for enabled in (False, True):
        client = Client()
        controller = CollaborationOrchestrator(client, structured_summary=enabled)
        worker = controller.runtime.execute(ROOT, "spawn_agent", dict(
            task_name="worker", message="Explore.", fork_turns="none",
        ))["task_name"]
        controller.runtime.execute(worker, "send_message", dict(
            target=ROOT, message="safe_2 (locked, code 9239 failed).",
        ))
        controller._root_turn(0)
        controller._root_turn(1)
        views = [json.loads(item["content"]) for item in client.inputs if item.get("role") == "user"]
        assert len(views) == 2
        assert "report_summary" not in views[0]
        assert ("report_summary" in views[1]) is enabled
        if enabled:
            assert views[1]["report_summary"]["rejected_codes"][0]["author"] == worker
