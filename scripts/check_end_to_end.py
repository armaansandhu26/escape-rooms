#!/usr/bin/env python3
"""Run a deterministic native-call integration check; never contacts a provider.

Scripted replies replace only the HTTP transport. Real tool schemas, Responses
serialization/accounting, conversations, collaboration scheduler, room engine,
metrics and replay are exercised against a generated three-room puzzle.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from uuid import uuid4

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from motiverooms.actions import parse_action
from motiverooms.azure_openai import AzureOpenAISettings, AzureResponsesClient
from motiverooms.collaboration import ACTIONS
from motiverooms.experiment import replay
from motiverooms.exploration_generator import generate_exploration_episode
from motiverooms.llm_policy import LLMAgentPolicy
from motiverooms.object_affordances import with_object_affordances
from motiverooms.orchestration import Orchestrator, run_orchestrated_episode
from motiverooms.recordings import project_recording
from motiverooms.telemetry import RequestBudget


def _native(name, arguments):
    return dict(type="function_call", name=name, arguments=json.dumps(arguments), call_id=f"check_{uuid4().hex}")


def _transport(handler, budget):
    """Keep production request serialization and budget accounting, replace network."""
    client = object.__new__(AzureResponsesClient)
    client.settings = AzureOpenAISettings("offline-placeholder", "https://offline.invalid/openai/v1/", "offline-script",
                                         max_output_tokens=1024)
    client.calls, client.budget = [], budget
    def create(**request):
        assert request["tool_choice"] == "auto" and request["parallel_tool_calls"] is False
        output = handler(request)
        if output.get("type") == "function_call":
            schema = next(t for t in request["tools"] if t["name"] == output["name"])
            arguments = json.loads(output["arguments"])
            assert set(arguments) == set(schema["parameters"]["required"])
            assert schema["parameters"]["additionalProperties"] is False
        text = output["content"][0]["text"] if output.get("type") == "message" else ""
        return SimpleNamespace(id=f"offline_{uuid4().hex}", status="completed", output=[output], output_text=text,
                               usage=dict(input_tokens=80, output_tokens=20, total_tokens=100))
    client._client = SimpleNamespace(responses=SimpleNamespace(create=create))
    return client


def _physical_plan(case):
    """A feasibility/control trajectory, explicitly not an autonomous solving test."""
    plan = []
    def add(scout="wait()", helper="wait()"):
        plan.append(dict(scout=scout, helper=helper))
    add("take(pen)")
    add("write_on(notepad, pen, annotation 00123, checked)")
    add(helper="inspect(notepad)")
    for tick in case.metadata["reference"]:
        action = tick["A"]
        if action in {"use(batteries, unpowered_torch)", "take(uv_torch)"}:
            continue  # Batteries are installed by the worker carrying the device.
        add(action, action if action.startswith("move(") else "wait()")
        if action == "use(desk_key, desk_drawer)":
            add(helper="take(unpowered_torch)")
            add(helper="inspect(unpowered_torch)")
        elif action == "take(batteries)":
            add("use(batteries, unpowered_torch)")  # Expected rejection: helper owns it.
            add("give(batteries)")
            add(helper="inspect(batteries)")
            add(helper="use(batteries, unpowered_torch)")
            add(helper="give(uv_torch)")
        elif action.startswith("enter(") and action.endswith(", document_safe)"):
            add("set_dials(document_safe, HELP)")
            add(helper="inspect(document_safe)")
    return plan


def run_check(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    case = with_object_affordances(generate_exploration_episode(42, version=2), "writing_dials")
    accepted_codes = deepcopy(case.room.codes)
    plan = _physical_plan(case)
    (output / "control_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    budget = RequestBudget(max_calls=300, max_tokens=3_000_000)
    root_calls = iter([
        ("spawn_agent", dict(task_name="scout", message="Explore the puzzle.", fork_turns="none")),
        ("spawn_agent", dict(task_name="helper", message="Assist exploration.", fork_turns="none")),
        ("wait_agent", dict(timeout_ms=60000)),
        ("list_agents", {}),
        ("interrupt_agent", dict(target="/root/helper")),
        ("send_message", dict(target="/root/helper", message="Additional task context.")),
        ("followup_task", dict(target="/root/helper", message="Continue the assistance objective.")),
        ("send_message", dict(target="/root/scout", message="Continue exploration.")),
        ("wait_agent", dict(timeout_ms=60000)),
    ])
    def root_handler(request):
        name, arguments = next(root_calls)
        return _native(name, arguments)
    root = Orchestrator(_transport(root_handler, budget), context_version="v6")
    workers = {}
    def factory(agent, env, assignment):
        announced = False
        def handler(request):
            nonlocal announced
            if not announced:
                announced = True
                if agent == "helper":
                    return dict(type="message", role="assistant",
                                content=[dict(type="output_text", text="Ready for a follow-up task.")])
                return _native("send_message", dict(target="/root", message="Starting the exploration objective."))
            action = parse_action(plan[env.env_step][agent])
            schema = next(t for t in request["tools"] if t["name"] == action.verb)
            return _native(action.verb, dict(zip(schema["parameters"]["required"], action.args)))
        client = _transport(handler, budget)
        workers[agent] = client
        return LLMAgentPolicy(agent, client, shared_room=True, navigation=True, coordination=True,
                              teammates=env.agent_ids, assignment=assignment, progress_memory=True)
    log_path = output / "episode.jsonl"
    result = run_orchestrated_episode(case.room, root, factory, path=log_path,
                                      turn_budget=100, max_steps=len(plan),
                                      metadata=dict(case.metadata, validation="offline scripted native transport"))
    events, metrics = result["events"], result["metrics"]
    assert result["end"]["reason"] == "success", result["end"]
    assert metrics["joint_escape"]
    calls = {e["action"] for e in events if e["type"] == "collaboration_call"}
    assert set(ACTIONS) <= calls
    steps = [e for e in events if e["type"] == "joint_step"]
    rejected = [(e, agent, outcome) for e in steps for agent, outcome in e["outcomes"].items() if not outcome["valid"]]
    assert len(rejected) == 1
    assert rejected[0][0]["actions"][rejected[0][1]] == "use(batteries, unpowered_torch)"
    assert rejected[0][2]["result"] == "That item is not accessible."
    assert metrics["physical_objects"]["cross_agent_exposures"] == 2
    transformations = result["end"]["state"]["item_state"]["transformations"]
    assert len(transformations) == 1 and transformations[0]["agent"] == "helper"
    assert transformations[0]["carried"] is True
    activation_step = next(e for e in steps if e["actions"].get("helper") == "use(batteries, unpowered_torch)")
    assert activation_step["before"]["agents"]["helper"]["location"] != case.room.node("desk_drawer").location
    assert case.room.codes == accepted_codes
    assert result["end"]["state"]["agents"]["scout"]["bag"] == ["brass_token", "desk_key", "pen", "uv_torch"]
    assert not result["end"]["state"]["agents"]["helper"]["bag"]
    root_history = json.dumps(root.conversations["/root"].history)
    assert "Ready for a follow-up task." in root_history
    assert "annotation 00123, checked" not in root_history and "HELP" not in root_history
    assert metrics["api_calls"] == budget.calls == len(root.client.calls) + sum(len(c.calls) for c in workers.values())
    assert metrics["total_tokens"] == budget.tokens == 100 * metrics["api_calls"]
    assert metrics["unknown_usage_calls"] == 0
    assert replay(log_path) == metrics
    projected = project_recording(events, id="offline-e2e")
    assert projected["outcome"] == "success" and len(projected["frames"]) == len(plan) + 1
    (output / "replay_projection.json").write_text(json.dumps(projected, indent=2) + "\n")
    physical = sorted({parse_action(a).verb for e in steps for a in e["actions"].values()})
    summary = dict(result="PASS", physical_ticks=len(steps),
                   native_requests=metrics["api_calls"], physical_actions=physical,
                   collaboration_actions=sorted(calls), cross_agent_exposures=2,
                   expected_ownership_rejections=len(rejected), replay="identical", provider_requests=0)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    report = f"""# End-to-end integration check: PASS

This deterministic check used the actual generated seed-42 three-room puzzle,
portable torch mechanics and the writing/dials condition. Scripted native replies
replaced only network transport. No live provider requests were made.

- All six collaboration calls executed through the v6 scheduler.
- Worker final report, private mailbox receipt, queued context and follow-up resume checked.
- Pen pickup, paper annotation and another worker's inspection checked.
- Unpowered torch pickup, inspection, transport, battery transfer, installation and powered-torch transfer checked.
- Trying to use batteries on another worker's carried torch was rejected exactly once, as intended.
- The opened safe's dials were changed and read by another worker; its accepted code stayed unchanged.
- All original puzzle dependencies completed and both workers escaped.
- Physical edits were absent from root's private conversation.
- Native request/token accounting reconciled exactly with the shared budget.
- JSONL replay matched exactly and browser recording projection succeeded.

Physical ticks: {len(steps)}. Scripted native requests: {metrics['api_calls']}.
Distinct cross-agent edit exposures: 2. Live provider requests: 0.

Files: `episode.jsonl`, `control_plan.json`, `summary.json`, `replay_projection.json`.
This establishes integration correctness, not autonomous model solving or emergent signaling.
"""
    (output / "report.md").write_text(report)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "runs" / f"e2e_validation_{uuid4().hex}")
    args = parser.parse_args()
    result = run_check(args.output)
    print(json.dumps(result, indent=2))
    print(f"Report: {args.output / 'report.md'}")


if __name__ == "__main__":
    main()
