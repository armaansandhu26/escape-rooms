"""The native-call validation trajectory remains executable without network access."""
import json

from scripts.check_end_to_end import run_check


def test_combined_native_call_check_completes_and_retains_reviewable_artifacts(tmp_path):
    output = tmp_path / "e2e"
    result = run_check(output)
    assert result["result"] == "PASS"
    assert result["provider_requests"] == 0
    assert result["expected_ownership_rejections"] == 1
    assert result["cross_agent_exposures"] == 2
    assert {"take", "give", "use", "write_on", "set_dials", "inspect", "move", "enter"} <= set(result["physical_actions"])
    assert len(result["collaboration_actions"]) == 6
    assert (output / "report.md").is_file() and (output / "episode.jsonl").is_file()
    projection = json.loads((output / "replay_projection.json").read_text())
    assert projection["outcome"] == "success"
