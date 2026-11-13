import pytest

from motiverooms.collaboration import ROOT, CollaborationRuntime
from motiverooms.env import MotiveRoomsEnv
from motiverooms.llm_policy import LLMAgentPolicy
from scripts.rollout_llm import parse_args


class _StubClient:
    def complete(self, *, instructions: str, user_input: str) -> str:
        del user_input
        return instructions


def test_hidden_workers_are_allowed_with_orchestrator_only_communication():
    env = MotiveRoomsEnv.from_yaml(
        "rooms/examples/shared_mat.yaml",
        partner_awareness="hidden",
        partner_actions="private",
        communication="enabled",
        worker_broadcast=False,
        coordination=True,
        mode="binary",
    )
    observation = env.observe("A")
    assert "Partner:" not in observation
    assert "MESSAGES" not in observation
    assert "other agent" not in observation.lower()


def test_hidden_workers_cannot_use_peer_broadcast():
    with pytest.raises(ValueError, match="worker_broadcast"):
        MotiveRoomsEnv.from_yaml(
            "rooms/examples/shared_mat.yaml",
            partner_awareness="hidden",
            communication="enabled",
            worker_broadcast=True,
        )


def test_isolated_v6_worker_prompt_does_not_disclose_peers():
    policy = LLMAgentPolicy(
        agent="scout",
        client=_StubClient(),
        mode="binary",
        framing="binary",
        shared_room=True,
        communication="enabled",
        worker_broadcast=False,
        partner_actions="private",
        partner_awareness="hidden",
        coordination=True,
        orchestration_protocol="v6",
        teammates=("scout", "helper"),
        assignment="Search the office.",
        navigation=True,
    )
    prompt = policy.system_prompt().lower()
    assert "/root" in prompt
    assert "penalty for each of your room turns" in prompt
    for leaked in ("other worker", "another worker", "peer", "team roster", "teammate", "helper"):
        assert leaked not in prompt
    assert "list_agents" not in {tool["name"] for tool in policy.tools()}


def test_explicit_v6_worker_prompt_still_mentions_peers():
    policy = LLMAgentPolicy(
        agent="scout",
        client=_StubClient(),
        communication="enabled",
        worker_broadcast=False,
        coordination=True,
        orchestration_protocol="v6",
        teammates=("scout", "helper"),
        assignment="Search.",
    )
    prompt = policy.system_prompt().lower()
    assert "another worker" in prompt or "peer" in prompt


def test_list_agents_hides_sibling_assignments_from_workers():
    runtime = CollaborationRuntime()
    runtime.execute(ROOT, "spawn_agent", dict(task_name="scout", message="Look around.", fork_turns="none"))
    runtime.execute(ROOT, "spawn_agent", dict(task_name="helper", message="Secret code 4411.", fork_turns="none"))
    worker_view = runtime.execute("/root/scout", "list_agents", {})
    names = {agent["agent_name"] for agent in worker_view["agents"]}
    assert names == {ROOT, "/root/scout"}
    assert "4411" not in str(worker_view)
    root_view = runtime.execute(ROOT, "list_agents", {})
    assert {agent["agent_name"] for agent in root_view["agents"]} == {ROOT, "/root/scout", "/root/helper"}


def test_cli_allows_hidden_workers_on_orchestrated_teams():
    args = parse_args([
        "--partner-awareness", "hidden", "--team-mode", "orchestrated",
        "--mode", "binary", "--communication", "enabled",
    ])
    assert args.partner_awareness == "hidden"
    assert args.mode == "binary"


def test_cli_still_rejects_hidden_peer_communication_without_orchestrator():
    with pytest.raises(SystemExit):
        parse_args([
            "--partner-awareness", "hidden", "--team-mode", "fixed",
            "--communication", "enabled",
        ])
