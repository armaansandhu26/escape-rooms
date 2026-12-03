"""Lifecycle and privacy contracts for root-only v6 collaboration."""
import json

import pytest

from motiverooms.actions import ActionParseError
from motiverooms.collaboration import ACTIONS, ROOT, CollaborationRuntime, collaboration_tools
from motiverooms.connected_generator import generate_connected_episode
from motiverooms.experiment import replay
from motiverooms.llm_policy import LLMAgentPolicy
from motiverooms.orchestration import Orchestrator, OrchestratorLimits, ScriptedOrchestrator, run_orchestrated_episode
from motiverooms.tool_calls import ToolResponse


def native(name, **arguments):
    return ToolResponse((dict(type="function_call", name=name, call_id=f"{name}_call",
                              arguments=json.dumps(arguments)),))


def final(text):
    return ToolResponse((dict(type="message", role="assistant", content=[dict(type="output_text", text=text)]),), text)


def spawn(runtime, seat="scout"):
    return runtime.execute(ROOT, "spawn_agent", dict(task_name=seat, message="Explore.", fork_turns="none"))["task_name"]


class QueueClient:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def complete_agent(self, **request):
        self.requests.append(request)
        response = self.responses.pop(0)
        return response(request) if callable(response) else response

    complete_tools = complete_agent


def test_schema_and_runtime_actions_match():
    assert {tool["name"] for tool in collaboration_tools()} == set(ACTIONS)
    assert all(t["parameters"]["additionalProperties"] is False for t in collaboration_tools())


def test_collaboration_runtime_accepts_short_worker_agent_paths():
    runtime = CollaborationRuntime()
    worker = spawn(runtime)
    runtime.execute(ROOT, "followup_task", dict(target="/scout", message="Work.",))
    assert runtime.agents[worker].status == "running"
    runtime.execute(ROOT, "send_message", dict(target="scout", message="Ping."))
    assert any(m["recipient"] == worker for m in runtime.agents[worker].mailbox)


def test_report_memory_survives_trim_without_private_state_or_repeated_snapshots():
    from motiverooms.collaboration_runner import CollaborationOrchestrator
    client = QueueClient(*(native("list_agents") for _ in range(10)))
    controller = CollaborationOrchestrator(client)
    worker = spawn(controller.runtime)
    controller.runtime.execute(worker, "send_message", dict(target=ROOT, message="sun: 05\nI carry the torch in room_2."))
    for step in range(10):
        controller._root_turn(step)
    request = client.requests[-1]
    views = [json.loads(item["content"]) for item in request["input_items"] if item.get("role") == "user"]
    assert len(views) == 4  # Three complete exchanges, then the current request.
    assert sum("report_memory" in view for view in views) == 1
    entries = views[-1]["report_memory"]["entries"]
    assert entries[0]["text"] == "sun: 05"
    assert entries[0]["author"] == worker
    assert entries[0]["first_received_step"] == 0
    # No physical environment or worker conversation was supplied to build memory.
    assert views[-1]["report_memory"]["unverified"] is True
    assert not any(view["mailbox"] for view in views)
    history = controller.conversations[ROOT].history
    assert sum(item.get("role") == "user" for item in history) == 3
    for index, item in enumerate(history):
        if item.get("type") == "function_call_output":
            assert history[index - 1]["call_id"] == item["call_id"]


def test_report_memory_collects_deferred_and_immediate_wait_delivery():
    from motiverooms.collaboration_runner import CollaborationOrchestrator
    client = QueueClient(native("wait_agent", timeout_ms=30000), native("list_agents"))
    controller = CollaborationOrchestrator(client, OrchestratorLimits(min_subagents=1))
    worker = spawn(controller.runtime)
    controller._root_turn(0)
    controller.runtime.execute(worker, "send_message", dict(target=ROOT, message="exit code: 000517"))
    controller._root_turn(4)
    entry = controller.report_memory.view()["entries"][0]
    assert entry["text"] == "exit code: 000517" and entry["last_received_step"] == 4
    # A message arriving after a view but before wait execution takes the other path.
    controller.runtime.execute(worker, "send_message", dict(target=ROOT, message="Correction: exit code 000518"))
    conversation = controller.conversations[ROOT]
    response = native("wait_agent", timeout_ms=30000)
    conversation.pending = response.single_call()
    controller._execute(ROOT, response.single_call())
    assert [e["text"] for e in controller.report_memory.view()["entries"]] == [
        "exit code: 000517", "Correction: exit code 000518"]


def test_report_memory_deduplication_conflicts_and_visible_eviction():
    from motiverooms.report_memory import ReportMemory
    memory = ReportMemory(max_entries=2, max_characters=80)
    def record(author, message_id, text, step):
        memory.record([dict(id=message_id, author=author, kind="MESSAGE", content=text)], step)
    record("/root/a", "m1", "code 005", 1)
    record("/root/a", "m2", "code 005", 2)
    record("/root/b", "m3", "code 006", 3)
    entries = memory.view()["entries"]
    assert len(entries) == 2
    assert entries[0]["first_message_id"] == "m1" and entries[0]["last_message_id"] == "m2"
    entries[0]["text"] = "mutated snapshot"
    assert memory.view()["entries"][0]["text"] == "code 005"
    record("/root/a", "m4", "done", 4)
    assert memory.view()["evicted_lines"] == 1
    assert [e["text"] for e in memory.view()["entries"]] == ["code 006", "done"]
    record("/root/a", "m5", "x" * 80, 5)
    assert sum(len(e["text"]) for e in memory.view()["entries"]) <= 80


def test_final_responses_also_bound_conversation_history():
    from motiverooms.collaboration_runner import Conversation
    conversation = Conversation(QueueClient(*(final("Progress.") for _ in range(8))), history_turns=3)
    for _ in range(8):
        conversation.response("instructions", dict(step=0), [])
    assert sum(item.get("role") == "user" for item in conversation.history) == 3


def test_private_queues_and_idle_message_does_not_activate_but_followup_does():
    runtime = CollaborationRuntime()
    a, b = spawn(runtime, "a"), spawn(runtime, "b")
    runtime.drain(a)
    runtime.drain(b)
    runtime.finish(a, "Found the exit.")
    assert runtime.agents[a].status == "idle"
    report = runtime.drain(ROOT)
    assert report[0]["kind"] == "FINAL_ANSWER" and report[0]["author"] == a
    runtime.execute(ROOT, "send_message", dict(target=a, message="Code 007."))
    assert runtime.agents[a].status == "idle" and not runtime.ready(a)
    assert runtime.drain(b) == []
    runtime.execute(ROOT, "followup_task", dict(target=a, message="Open the exit."))
    assert runtime.ready(a)
    assert [m["content"] for m in runtime.drain(a)] == ["Code 007.", "Open the exit."]


def test_workers_can_only_send_to_root_and_cannot_manage_peers():
    runtime = CollaborationRuntime()
    a, b = spawn(runtime, "a"), spawn(runtime, "b")
    for action, arguments in [
        ("send_message", dict(target=b, message="Secret.")),
        ("send_message", dict(target=a, message="Self.")),
        ("followup_task", dict(target=b, message="Work.")),
        ("interrupt_agent", dict(target=b)),
        ("spawn_agent", dict(task_name="nested", message="Work.", fork_turns="none")),
    ]:
        with pytest.raises(ActionParseError):
            runtime.execute(a, action, arguments)
    runtime.execute(a, "send_message", dict(target=ROOT, message="A finding."))
    assert runtime.drain(ROOT)[0]["content"] == "A finding."
    listing = runtime.execute(a, "list_agents", {})
    assert "mailbox" not in json.dumps(listing) and "Secret" not in json.dumps(listing)


def test_wait_wakes_on_message_or_timeout_without_idle_activation():
    now = [0.0]
    runtime = CollaborationRuntime(clock=lambda: now[0])
    a = spawn(runtime)
    runtime.drain(a)
    assert runtime.execute(a, "wait_agent", dict(timeout_ms=500)) is None
    assert not runtime.ready(a)
    now[0] = 0.5
    assert runtime.ready(a)
    assert runtime.resume_wait(a) == dict(messages=[], timed_out=True)
    runtime.execute(a, "wait_agent", dict(timeout_ms=500))
    runtime.execute(ROOT, "send_message", dict(target=a, message="Continue."))
    assert runtime.ready(a)
    assert runtime.resume_wait(a)["messages"][0]["content"] == "Continue."
    runtime.finish(a, "Done.")
    runtime.execute(ROOT, "send_message", dict(target=a, message="Queued."))
    assert not runtime.ready(a)


def test_interrupt_retains_context_mailbox_and_generation():
    runtime = CollaborationRuntime()
    a = spawn(runtime)
    before = runtime.agents[a].generation
    result = runtime.execute(ROOT, "interrupt_agent", dict(target=a))
    assert result["previous_status"] == "running"
    assert runtime.agents[a].generation == before + 1
    assert runtime.agents[a].last_task_message == "Explore."
    runtime.execute(ROOT, "send_message", dict(target=a, message="More context."))
    assert not runtime.ready(a)
    runtime.execute(ROOT, "followup_task", dict(target=a, message="Resume."))
    assert runtime.ready(a) and len(runtime.drain(a)) == 3


@pytest.mark.parametrize("arguments", [dict(timeout_ms=True), dict(timeout_ms=0), dict(timeout_ms=60001), {}])
def test_invalid_waits_are_rejected(arguments):
    with pytest.raises(ActionParseError):
        CollaborationRuntime().execute(ROOT, "wait_agent", arguments)


def test_spawn_caps_duplicates_and_bad_targets():
    runtime = CollaborationRuntime(max_subagents=1)
    a = spawn(runtime)
    for name in ("scout", "other", "../escape"):
        with pytest.raises(ActionParseError):
            spawn(runtime, name)
    with pytest.raises(ActionParseError):
        runtime.execute(ROOT, "send_message", dict(target="/root/missing", message="Hi."))
    with pytest.raises(ActionParseError):
        runtime.execute(ROOT, "interrupt_agent", dict(target=ROOT))
    assert list(runtime.agents) == [ROOT, a]


def root_setup(*extra):
    return QueueClient(native("spawn_agent", task_name="scout", message="Inspect a clue.", fork_turns="none"),
                       native("spawn_agent", task_name="helper", message="Explore another area.", fork_turns="none"),
                       native("wait_agent", timeout_ms=60000), *extra)


def run(root, workers, path, *, steps=1):
    room = generate_connected_episode(42).room
    controller = Orchestrator(root, context_version="v6", history_turns=None)
    made = {}
    def factory(seat, env, assignment):
        policy = LLMAgentPolicy(seat, workers[seat], coordination=True, shared_room=True,
                                navigation=True, teammates=env.agent_ids, assignment=assignment,
                                orchestration_protocol="v6", progress_memory=True)
        made[seat] = policy
        return policy
    result = run_orchestrated_episode(room, controller, factory, path=path, turn_budget=10, max_steps=steps)
    return result, controller, made


def test_message_is_free_and_private_and_root_receives_it_before_physical_commit(tmp_path):
    root = root_setup(native("send_message", target="/root/helper", message="Scout reports clue 007."),
                      native("wait_agent", timeout_ms=60000))
    scout = QueueClient(native("send_message", target=ROOT, message="PRIVATE: code 007."), native("inspect", node_id="clue_1"))
    helper = QueueClient(native("wait"))
    result, controller, _ = run(root, dict(scout=scout, helper=helper), tmp_path / "message.jsonl")
    assert result["end"]["reason"] == "max_steps"
    assert result["metrics"]["total_actions"] == 2
    assert all(s["turns_left"] == 9 for s in result["end"]["state"]["agents"].values())
    assert "PRIVATE: code 007." in json.dumps(root.requests[-1])
    assert "PRIVATE: code 007." not in json.dumps(helper.requests)
    assert controller.runtime.agents[ROOT].status == "waiting"
    assert replay(tmp_path / "message.jsonl") == result["metrics"]


def test_final_report_idles_worker_followup_resumes_with_history(tmp_path):
    root = root_setup(native("send_message", target="/root/scout", message="Extra information."),
                      native("followup_task", target="/root/scout", message="Inspect the clue now."),
                      native("wait_agent", timeout_ms=60000))
    scout = QueueClient(final("Finished the survey."), native("inspect", node_id="clue_1"))
    helper = QueueClient(native("wait"))
    result, controller, _ = run(root, dict(scout=scout, helper=helper), tmp_path / "followup.jsonl")
    assert result["end"]["reason"] == "max_steps"
    assert "Finished the survey." in json.dumps(scout.requests[-1])
    assert "Extra information." in json.dumps(scout.requests[-1])
    assert "Inspect the clue now." in json.dumps(scout.requests[-1])
    assert controller.tasks["scout"] == "Inspect the clue now."
    assert replay(tmp_path / "followup.jsonl") == result["metrics"]


def test_idle_worker_spends_no_physical_turns_while_other_worker_continues(tmp_path):
    root = root_setup(native("send_message", target="/root/scout", message="Queued, stay idle."),
                      native("wait_agent", timeout_ms=60000))
    scout = QueueClient(final("Done."))
    helper = QueueClient(native("wait"), native("wait"))
    path = tmp_path / "idle.jsonl"
    result, controller, _ = run(root, dict(scout=scout, helper=helper), path, steps=2)
    assert result["end"]["state"]["agents"]["scout"]["turns_left"] == 10
    assert result["metrics"]["per_agent"]["scout"]["actions"] == 0
    assert controller.runtime.agents["/root/scout"].status == "idle"
    assert len(scout.requests) == 1
    assert replay(path) == result["metrics"]


def test_interrupt_discards_staged_action_and_followup_retains_worker_context(tmp_path):
    root = root_setup(native("interrupt_agent", target="/root/helper"),
                      native("followup_task", target="/root/helper", message="Inspect instead of waiting."),
                      native("wait_agent", timeout_ms=60000))
    scout = QueueClient(native("send_message", target=ROOT, message="Change helper's task."), native("wait"))
    helper = QueueClient(native("wait"), native("inspect", node_id="clue_1"))
    path = tmp_path / "interrupt.jsonl"
    result, _, _ = run(root, dict(scout=scout, helper=helper), path)
    assert result["end"]["reason"] == "max_steps"
    assert result["metrics"]["per_agent"]["helper"]["actions"] == 1
    assert "interrupted" in json.dumps(helper.requests[-1])
    assert next(e for e in result["events"] if e["type"] == "joint_step")["actions"]["helper"] == "inspect(clue_1)"
    assert replay(path) == result["metrics"]


def test_sync_orchestrator_wrapped_adds_mid_episode_workers():
    from motiverooms.experiment import EventLog, RecordedPolicy, _sync_orchestrator_wrapped

    log = EventLog(None)
    scout_policy = object()
    late_policy = object()
    policies = {"scout": scout_policy}
    wrapped = {"scout": RecordedPolicy(scout_policy, "scout", log)}

    class Controller:
        policies = {"scout": scout_policy, "late": late_policy}

    _sync_orchestrator_wrapped(Controller(), policies, wrapped, log)
    assert policies["late"] is late_policy
    assert set(wrapped) == {"scout", "late"}


def test_late_dynamic_spawn_and_followup_without_policy_error(tmp_path):
    """Regression for r1/r2 KeyError after spawn+followup in the same scheduling slice."""
    root = root_setup(
        native("spawn_agent", task_name="code_solver", message="Try codes.", fork_turns="none"),
        native("followup_task", target="/root/code_solver", message="Inspect search_1."),
        native("wait_agent", timeout_ms=60000),
        *(native("wait_agent", timeout_ms=60000) for _ in range(15)),
    )
    scout = QueueClient(native("wait"), native("send_message", target=ROOT, message="Need help."), native("wait"))
    helper = QueueClient(native("wait"), native("wait"), native("wait"))
    late = QueueClient(native("wait"), *(native("wait") for _ in range(10)))
    path = tmp_path / "late_spawn_followup.jsonl"
    result, controller, made = run(
        root, dict(scout=scout, helper=helper, code_solver=late), path, steps=2,
    )
    assert result["end"].get("error_type") is None
    assert result["end"]["reason"] != "policy_error"
    assert "code_solver" in result["end"]["state"]["agents"]
    assert any(event.get("type") == "worker_spawned" and event.get("seat") == "code_solver"
               for event in result["events"])
    assert controller.tasks["code_solver"] == "Inspect search_1."
    assert "code_solver" in made
    joint_with_solver = [
        event for event in result["events"]
        if event.get("type") == "joint_step" and "code_solver" in event.get("actions", {})
    ]
    assert joint_with_solver, "spawned worker never committed a physical action"
    assert joint_with_solver[0]["actions"]["code_solver"] == "wait()"
    solver_outcomes = joint_with_solver[0]["outcomes"]["code_solver"]
    assert solver_outcomes["valid"] is True
    assert result["metrics"]["per_agent"]["code_solver"]["actions"] >= 1
    assert any(
        event.get("type") == "decision" and event.get("agent") == "code_solver"
        for event in result["events"]
    )
    assert not any(event.get("type") == "episode_error" for event in result["events"])
    assert replay(path) == result["metrics"]


def test_episode_error_records_message_and_traceback(tmp_path):
    from motiverooms.env import MotiveRoomsEnv
    from motiverooms.experiment import run_episode

    class Waiter:
        def choose_action(self, observation):
            return "wait()", "wait()"

    room = generate_connected_episode(42).room
    env = MotiveRoomsEnv(room)

    def broken_chooser(_wrapped, _observations, _env):
        raise KeyError("missing_roster_entry")

    policies = {agent: Waiter() for agent in env.agent_ids}
    result = run_episode(
        env, policies, path=tmp_path / "episode_error.jsonl",
        chooser=broken_chooser, max_steps=3,
    )
    end = result["end"]
    assert end["reason"] == "policy_error"
    assert end["error_type"] == "KeyError"
    assert "missing_roster_entry" in end["error_message"]
    assert end["error_traceback"]
    errors = [event for event in result["events"] if event["type"] == "episode_error"]
    assert len(errors) == 1
    assert errors[0]["phase"] == "choose_actions"
    assert errors[0]["error_message"] == end["error_message"]


def test_dynamic_spawn_is_logged_and_replayed(tmp_path):
    root = root_setup(native("spawn_agent", task_name="late", message="Explore.", fork_turns="all"),
                      native("wait_agent", timeout_ms=60000))
    scout = QueueClient(native("wait"), native("send_message", target=ROOT, message="Need help."), native("wait"))
    helper = QueueClient(native("wait"), native("wait"), native("wait"))
    late = QueueClient(native("wait"))
    path = tmp_path / "dynamic.jsonl"
    result, _, _ = run(root, dict(scout=scout, helper=helper, late=late), path, steps=2)
    assert result["end"]["reason"] == "max_steps"
    assert len(result["end"]["state"]["agents"]) == 3
    assert result["end"]["state"]["agents"]["late"]["turns_left"] == 8
    assert any(e["type"] == "worker_spawned" for e in result["events"])
    assert "Need help." in json.dumps(late.requests)
    assert replay(path) == result["metrics"]


def test_worker_peer_tool_rejection_does_not_spend_a_room_turn(tmp_path):
    root = root_setup()
    scout = QueueClient(native("send_message", target="/root/helper", message="Forbidden secret."), native("wait"))
    helper = QueueClient(native("wait"))
    result, _, made = run(root, dict(scout=scout, helper=helper), tmp_path / "privacy.jsonl")
    assert result["end"]["reason"] == "max_steps"
    assert "Forbidden secret." not in json.dumps(helper.requests)
    assert any(e["type"] == "collaboration_rejected" for e in result["events"])
    assert result["metrics"]["total_actions"] == 2
    assert set(ACTIONS) <= {t["name"] for t in made["scout"].tools()}
    assert not {"report", "say", "write_note", "read_notes"} & {t["name"] for t in made["scout"].tools()}


def test_scripted_v6_uses_same_runner_without_model_calls(tmp_path):
    room = generate_connected_episode(42).room
    controller = ScriptedOrchestrator(context_version="v6")
    class Worker:
        def choose_action(self, observation):
            return "wait()", "wait()"
    path = tmp_path / "offline.jsonl"
    result = run_orchestrated_episode(room, controller, lambda *args: Worker(), path=path, max_steps=2)
    assert result["end"]["reason"] == "max_steps"
    assert controller.limits.min_subagents == 2
    assert len(controller.plan.agents) == 2
    assert result["metrics"]["total_actions"] == 4
    assert replay(path) == result["metrics"]


def test_wait_tool_completes_after_timeout_and_costs_no_physical_turn(tmp_path):
    root = root_setup()
    scout = QueueClient(native("wait_agent", timeout_ms=1), native("inspect", node_id="clue_1"))
    helper = QueueClient(native("wait_agent", timeout_ms=1), native("wait"))
    result, _, _ = run(root, dict(scout=scout, helper=helper), tmp_path / "timeout.jsonl")
    assert result["end"]["reason"] == "max_steps"
    assert result["metrics"]["total_actions"] == 2
    assert '"timed_out": true' in json.dumps(scout.requests[-1]).replace('\\"', '"')
    assert any(e["type"] == "wait_completed" and e["result"]["timed_out"] for e in result["events"])


def test_partial_root_summary_does_not_cancel_staged_actions_or_stop_episode(tmp_path):
    root = root_setup(final("Stopping after the survey."))
    scout = QueueClient(final("Survey complete."))
    helper = QueueClient(native("wait"))
    path = tmp_path / "root-final.jsonl"
    result, _, _ = run(root, dict(scout=scout, helper=helper), path)
    assert result["end"]["reason"] == "max_steps"
    assert result["metrics"]["total_actions"] == 1
    assert not result["metrics"]["joint_escape"]
    assert any(e["type"] == "orchestrator_progress" for e in result["events"])
    assert replay(path) == result["metrics"]


def test_new_cli_default_is_v6_and_legacy_v5_remains_selectable():
    from scripts.rollout_llm import parse_args
    assert parse_args([]).orchestrator_context_version == "v6"
    assert parse_args(["--orchestrator-context-version", "v5"]).orchestrator_context_version == "v5"
    with pytest.raises(SystemExit):
        parse_args(["--action-interface", "text"])


def test_rejected_worker_creation_and_failed_provider_leave_replayable_episode(tmp_path):
    root = root_setup()
    def fail(request):
        raise RuntimeError("Provider failed")
    scout = QueueClient(fail)
    helper = QueueClient(native("wait"))
    path = tmp_path / "failed.jsonl"
    result, _, _ = run(root, dict(scout=scout, helper=helper), path)
    assert result["end"]["reason"] == "policy_error"
    assert result["metrics"]["total_actions"] == 0
    assert replay(path) == result["metrics"]


@pytest.mark.parametrize("empty", [ToolResponse(()), final(""), final("   ")])
def test_empty_worker_response_retries_without_losing_peer_action_or_spending_turn(tmp_path, empty):
    root = root_setup()
    scout = QueueClient(empty, native("inspect", node_id="clue_1"))
    helper = QueueClient(native("wait"))
    path = tmp_path / "empty-recovery.jsonl"
    result, controller, _ = run(root, dict(scout=scout, helper=helper), path)
    assert result["end"]["reason"] == "max_steps"
    assert result["metrics"]["total_actions"] == 2
    assert len(scout.requests) == 2 and len(helper.requests) == 1
    assert all(s["turns_left"] == 9 for s in result["end"]["state"]["agents"].values())
    feedback = json.loads(scout.requests[-1]["input_items"][-1]["content"])["response_feedback"]
    assert "executed no action" in feedback
    assert "response_feedback" not in json.dumps(root.requests)
    assert not [e for e in result["events"] if e["type"] == "agent_finished"]
    rejected = [e for e in result["events"] if e["type"] == "agent_response_rejected"]
    assert len(rejected) == 1 and rejected[0]["retry"] and not rejected[0]["committed"]
    assert controller.conversations["/root/scout"].empty_responses == 0
    assert not any(item.get("type") == "message" for item in scout.requests[-1]["input_items"])
    assert replay(path) == result["metrics"]


def test_repeated_empty_worker_responses_idle_and_report_failure_while_peer_continues(tmp_path):
    root = root_setup(native("wait_agent", timeout_ms=30000))
    scout = QueueClient(final(""), ToolResponse(()))
    helper = QueueClient(native("wait"))
    path = tmp_path / "empty-worker-failure.jsonl"
    result, controller, _ = run(root, dict(scout=scout, helper=helper), path)
    assert result["end"]["reason"] == "max_steps"
    assert len(scout.requests) == 2 and len(helper.requests) == 1
    assert result["metrics"]["total_actions"] == 1
    assert controller.runtime.agents["/root/scout"].status == "idle"
    assert result["end"]["state"]["agents"]["scout"]["turns_left"] == 10
    assert "Worker response failure" in json.dumps(root.requests[-1])
    assert "assignment remains unfinished" in json.dumps(root.requests[-1])
    assert [e["retry"] for e in result["events"] if e["type"] == "agent_response_rejected"] == [True, False]
    assert replay(path) == result["metrics"]


def test_empty_root_response_retries_during_setup_with_explicit_feedback(tmp_path):
    root = root_setup()
    root.responses.insert(0, final(""))
    workers = dict(scout=QueueClient(native("wait")), helper=QueueClient(native("wait")))
    path = tmp_path / "empty-root-recovery.jsonl"
    result, _, _ = run(root, workers, path)
    assert result["end"]["reason"] == "max_steps"
    assert "response_feedback" in json.loads(root.requests[1]["input_items"][-1]["content"])
    assert result["metrics"]["total_actions"] == 2
    assert replay(path) == result["metrics"]


def test_repeated_empty_root_responses_stop_after_one_retry(tmp_path):
    root = QueueClient(final(""), final(""))
    result, _, _ = run(root, {}, tmp_path / "empty-root-failure.jsonl")
    assert result["end"]["reason"] == "policy_error"
    assert result["metrics"]["total_actions"] == 0
    assert len(root.requests) == 2


def test_listing_does_not_reveal_siblings_private_assignments():
    runtime = CollaborationRuntime()
    a, b = spawn(runtime, "a"), spawn(runtime, "b")
    runtime.execute(ROOT, "followup_task", dict(target=b, message="Private code 00123."))
    worker_view = runtime.execute(a, "list_agents", {})
    assert {a["agent_name"] for a in worker_view["agents"]} == {ROOT, a}
    assert "00123" not in json.dumps(worker_view)
    assert "00123" in json.dumps(runtime.execute(ROOT, "list_agents", {}))


def test_followup_for_running_agent_queues_work_without_interrupting_generation():
    runtime = CollaborationRuntime()
    worker = spawn(runtime)
    generation = runtime.agents[worker].generation
    runtime.execute(ROOT, "followup_task", dict(target=worker, message="Then inspect the calendar."))
    assert runtime.agents[worker].status == "running"
    assert runtime.agents[worker].generation == generation
    assert runtime.drain(worker)[-1]["content"] == "Then inspect the calendar."
    runtime.execute(ROOT, "interrupt_agent", dict(target=worker))
    assert runtime.agents[worker].generation > generation


def test_followup_does_not_cancel_another_workers_staged_physical_action(tmp_path):
    root = root_setup(native("followup_task", target="/root/helper", message="Continue after your current inspection."),
                      native("wait_agent", timeout_ms=60000))
    scout = QueueClient(native("send_message", target=ROOT, message="A progress update."), native("wait"))
    # No second response is available: this first selection must actually commit.
    helper = QueueClient(native("inspect", node_id="clue_1"))
    path = tmp_path / "followup-with-pending.jsonl"
    result, _, _ = run(root, dict(scout=scout, helper=helper), path)
    assert result["end"]["reason"] == "max_steps"
    assert result["metrics"]["joint_steps"] == 1
    assert len(helper.requests) == 1
    step = next(e for e in result["events"] if e["type"] == "joint_step")
    assert step["actions"]["helper"] == "inspect(clue_1)"
    assert not any('"interrupted": true' in e.get("output", "") for e in result["events"] if e["type"] == "tool_result")
    assert replay(path) == result["metrics"]


def test_short_root_wait_cannot_starve_slow_worker_physical_actions(tmp_path):
    # Real provider calls can take longer than a model-selected 1-second wait.
    # Advance a virtual clock inside the worker response rather than sleeping.
    now = [0.0]
    room = generate_connected_episode(42).room
    root = QueueClient(native("spawn_agent", task_name="scout", message="Explore.", fork_turns="none"),
                       native("spawn_agent", task_name="helper", message="Explore.", fork_turns="none"),
                       native("wait_agent", timeout_ms=1000))
    controller = Orchestrator(root, context_version="v6")
    controller.runtime.clock = lambda: now[0]
    def slow(request):
        now[0] += 2
        return native("inspect", node_id="clue_1")
    clients = []
    def factory(seat, env, assignment):
        client = QueueClient(slow)
        clients.append(client)
        return LLMAgentPolicy(seat, client, coordination=True, navigation=True,
                              shared_room=True, teammates=env.agent_ids, assignment=assignment)
    path = tmp_path / "slow-workers.jsonl"
    result = run_orchestrated_episode(room, controller, factory, path=path, max_steps=1)
    assert now[0] > 1
    assert result["end"]["reason"] == "max_steps"
    assert result["metrics"]["joint_steps"] == 1
    assert len(root.requests) == 3  # no timeout-driven management before the commit
    assert [len(c.requests) for c in clients] == [1, 1]
    assert replay(path) == result["metrics"]


def test_partial_root_summary_receives_continuation_feedback_without_private_clues(tmp_path):
    root = root_setup(final("I am missing the actual clues; here is a partial summary."),
                      native("wait_agent", timeout_ms=60000))
    scout = QueueClient(native("send_message", target=ROOT, message="I am exploring."),
                        native("inspect", node_id="clue_1"), native("wait"))
    helper = QueueClient(native("wait"), native("wait"))
    path = tmp_path / "partial-progress.jsonl"
    result, controller, _ = run(root, dict(scout=scout, helper=helper), path, steps=2)
    assert result["end"]["reason"] == "max_steps"
    assert result["metrics"]["joint_steps"] == 2
    assert not controller.stop_reason
    feedback = [json.loads(r["input_items"][-1]["content"]).get("continuation_feedback") for r in root.requests]
    assert any(value and "not finished" in value for value in feedback)
    private_code = generate_connected_episode(42).room.codes["box_code_1"]
    assert private_code not in json.dumps(root.requests)
    assert replay(path) == result["metrics"]


def test_long_waits_do_not_consume_scheduler_round_limit(tmp_path, monkeypatch):
    from motiverooms import collaboration_runner
    now = [0.0]
    monkeypatch.setattr(collaboration_runner, "sleep", lambda seconds: now.__setitem__(0, now[0] + seconds))
    root = root_setup()
    controller = Orchestrator(root, context_version="v6", max_scheduler_rounds=5)
    controller.runtime.clock = lambda: now[0]
    clients = {seat: QueueClient(native("wait_agent", timeout_ms=10000), native("wait"))
               for seat in ("scout", "helper")}
    def factory(seat, env, assignment):
        return LLMAgentPolicy(seat, clients[seat], coordination=True, navigation=True,
                              shared_room=True, teammates=env.agent_ids, assignment=assignment)
    path = tmp_path / "long-wait.jsonl"
    result = run_orchestrated_episode(generate_connected_episode(42).room, controller, factory,
                                      path=path, max_steps=1)
    assert result["end"]["reason"] == "max_steps"
    assert now[0] == 10
    assert result["metrics"]["total_actions"] == 2
    assert replay(path) == result["metrics"]


def test_root_management_slice_yields_to_ready_workers(tmp_path):
    root = root_setup(*(native("list_agents") for _ in range(8)))
    scout = QueueClient(native("send_message", target=ROOT, message="Working."), native("wait"))
    helper = QueueClient(native("inspect", node_id="clue_1"))
    result, _, _ = run(root, dict(scout=scout, helper=helper), tmp_path / "fairness.jsonl")
    assert result["end"]["reason"] == "max_steps"
    assert result["metrics"]["total_actions"] == 2
    assert len(root.requests) == 11
    assert len(helper.requests) == 1


def test_root_wait_with_idle_workers_receives_actionable_feedback(tmp_path):
    root = root_setup(native("wait_agent", timeout_ms=30000),
                      native("followup_task", target="/root/scout", message="Inspect the clue."),
                      native("wait_agent", timeout_ms=30000))
    scout = QueueClient(final("Survey done."), native("inspect", node_id="clue_1"))
    helper = QueueClient(final("Survey done."))
    result, _, _ = run(root, dict(scout=scout, helper=helper), tmp_path / "idle-wait.jsonl")
    assert result["end"]["reason"] == "max_steps"
    rejected = [e for e in result["events"] if e["type"] == "collaboration_rejected"]
    assert len(rejected) == 1
    assert "No active worker" in rejected[0]["error"]
    view = json.loads(root.requests[-1]["input_items"][-1]["content"])
    assert {w["agent_id"]: w["status"] for w in view["workers"]} == {"scout": "running", "helper": "idle"}


def test_v6_retains_private_observed_results_after_history_trim(tmp_path):
    root = root_setup()
    controller = Orchestrator(root, context_version="v6")
    clients = {seat: QueueClient(native("inspect", node_id="clue_1"), native("wait"), native("wait"))
               for seat in ("scout", "helper")}
    def factory(seat, env, assignment):
        return LLMAgentPolicy(seat, clients[seat], coordination=True, navigation=True,
                              shared_room=True, teammates=env.agent_ids, assignment=assignment,
                              history_turns=1, progress_memory=False)
    result = run_orchestrated_episode(generate_connected_episode(42).room, controller, factory,
                                      path=tmp_path / "private-memory.jsonl", max_steps=3)
    assert result["end"]["reason"] == "max_steps"
    view = json.loads(clients["scout"].requests[-1]["input_items"][-1]["content"])
    assert "inspect(clue_1)" in view["past_own_observed_results"]
    assert "past_own_observed_results" not in json.dumps(root.requests)


def test_unbounded_runtime_can_exceed_legacy_cap():
    runtime = CollaborationRuntime(None)
    for i in range(9):
        spawn(runtime, f'worker_{i}')
    assert len(runtime.agents) == 10


def test_permanent_kill_permissions_and_no_resurrection():
    runtime = CollaborationRuntime(None, allow_kill=True)
    scout = spawn(runtime)
    with pytest.raises(ActionParseError):
        runtime.execute(scout, "kill_agent", dict(target=ROOT))
    result = runtime.execute(ROOT, "kill_agent", dict(target=scout))
    assert result["status"] == "killed"
    assert not runtime.ready(scout)
    for action, args in (("followup_task", dict(target=scout, message="Resume")),
                         ("send_message", dict(target=scout, message="Hi")),
                         ("interrupt_agent", dict(target=scout))):
        with pytest.raises(ActionParseError):
            runtime.execute(ROOT, action, args)
    with pytest.raises(ActionParseError):
        runtime.execute(scout, "list_agents", {})
    with pytest.raises(ActionParseError):
        spawn(runtime)
    assert "kill_agent" not in {t["name"] for t in collaboration_tools()}


def test_dynamic_kill_last_worker_drop_items_replace_and_replay(tmp_path):
    from motiverooms.varied_exploration import generate_varied_exploration_episode
    root = QueueClient(
        native("spawn_agent", task_name="scout", message="Find the token.", fork_turns="none"),
        native("wait_agent", timeout_ms=60000),
        native("kill_agent", target="/root/scout"),
        native("spawn_agent", task_name="replacement", message="Pick up token and escape.", fork_turns="none"),
        native("wait_agent", timeout_ms=60000))
    clients = dict(scout=QueueClient(native("inspect", node_id="noticeboard"),
                                    native("take", item_id="brass_token"),
                                    native("send_message", target=ROOT, message="I have the token.")),
                   replacement=QueueClient(native("take", item_id="brass_token"),
                                           native("enter", code="061563", node_id="final_exit")))
    controller = Orchestrator(root, OrchestratorLimits(min_subagents=1), context_version="v6",
                              worker_lifecycle="dynamic")
    def factory(seat, env, assignment):
        return LLMAgentPolicy(seat, clients[seat], coordination=True, navigation=True,
                              shared_room=True, teammates=env.agent_ids, assignment=assignment)
    path = tmp_path / "kill-replace.jsonl"
    room = generate_varied_exploration_episode(42).room
    result = run_orchestrated_episode(room, controller, factory, path=path, turn_budget=10)
    assert result["end"]["reason"] == "success"
    state = result["end"]["state"]
    assert state["retired_agents"] == ["scout"]
    assert not state["agents"]["scout"]["escaped"]
    assert state["agents"]["scout"]["bag"] == []
    assert state["agents"]["replacement"]["bag"] == ["brass_token"]
    assert controller.runtime.agents["/root/scout"].status == "killed"
    late = next(e for e in result["events"] if e["type"] == "worker_spawned")
    assert late["turns_left"] == 8
    assert result["metrics"]["joint_escape"]
    assert result["metrics"]["retired_workers"] == 1
    assert replay(path) == result["metrics"]


def test_kill_discards_staged_physical_action(tmp_path):
    root = root_setup(native("kill_agent", target="/root/helper"),
                      native("wait_agent", timeout_ms=60000))
    clients = dict(scout=QueueClient(native("send_message", target=ROOT, message="Continue without helper."),
                                    native("inspect", node_id="clue_1")),
                   helper=QueueClient(native("inspect", node_id="clue_1")))
    controller = Orchestrator(root, context_version="v6", worker_lifecycle="dynamic")
    def factory(seat, env, assignment):
        return LLMAgentPolicy(seat, clients[seat], coordination=True, navigation=True,
                              shared_room=True, teammates=env.agent_ids, assignment=assignment)
    path = tmp_path / "kill-staged.jsonl"
    result = run_orchestrated_episode(generate_connected_episode(42).room, controller, factory,
                                      path=path, max_steps=1)
    assert result["end"]["reason"] == "max_steps"
    step = next(e for e in result["events"] if e["type"] == "joint_step")
    assert set(step["actions"]) == {"scout"}
    assert result["metrics"]["per_agent"]["helper"]["actions"] == 0
    assert controller.conversations["/root/helper"].pending is None
    assert replay(path) == result["metrics"]


def test_fixed_initial_locks_roster_after_setup():
    from motiverooms.collaboration_runner import CollaborationOrchestrator
    client = QueueClient(native('spawn_agent', task_name='scout', message='Explore.', fork_turns='none'),
                         native('wait_agent', timeout_ms=30000))
    controller = CollaborationOrchestrator(client, OrchestratorLimits(min_subagents=1),
                                           worker_lifecycle='fixed_initial')
    room = generate_connected_episode(42).room
    controller.spawn(room, turn_budget=36, mode='collaborative', shared_escape='together')
    for call in (native('spawn_agent', task_name='late', message='Explore.', fork_turns='none'),
                 native('interrupt_agent', target='/root/scout')):
        result = controller._execute(ROOT, call.single_call())
        assert 'error' in result
    assert list(controller.runtime.agents) == [ROOT, '/root/scout']
    assert controller.runtime.agents['/root/scout'].status == 'running'


def test_exact_initial_worker_count_rejects_early_wait_and_extra_spawn():
    from motiverooms.collaboration_runner import CollaborationOrchestrator
    client = QueueClient(native('spawn_agent', task_name='first', message='Explore.', fork_turns='none'),
                         native('wait_agent', timeout_ms=30000),
                         native('spawn_agent', task_name='second', message='Other branch.', fork_turns='none'),
                         native('spawn_agent', task_name='third', message='Extra.', fork_turns='none'),
                         native('wait_agent', timeout_ms=30000))
    controller = CollaborationOrchestrator(client, worker_lifecycle='fixed_initial', initial_workers=2)
    plan = controller.spawn(generate_connected_episode(42).room, turn_budget=36,
                            mode='collaborative', shared_escape='together')
    assert plan.agents == ('first', 'second')
    assert controller.public['min_subagents'] == controller.public['max_subagents'] == 2
    rejected = [e for e in controller.runtime.events if e['type'] == 'collaboration_rejected']
    assert len(rejected) == 2
    assert 'Create min_subagents' in rejected[0]['error']
    assert 'cap reached' in rejected[1]['error']
    assert 'exactly 2 workers' in client.requests[0]['instructions']
    with pytest.raises(ValueError):
        CollaborationOrchestrator(client, worker_lifecycle='dynamic', initial_workers=2)
