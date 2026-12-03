import json
import math

from motiverooms.rl.algorithm import group_advantages, token_grpo_loss
from motiverooms.rl.client import ScriptedLanguageModel
from motiverooms.rl.qwen import (
    azure_items_to_messages,
    extract_tool_calls,
    parse_qwen35_parameter_tools,
    parse_tool_calls,
)
from motiverooms.rl.trainer import GRPOConfig, GRPOTrainer, episode_success
from motiverooms.tool_calls import ToolResponse
import pytest


def test_group_advantages_are_zero_when_every_episode_fails():
    assert group_advantages([0.0, 0.0, 0.0, 0.0]) == [0.0, 0.0, 0.0, 0.0]


def test_group_advantages_standardize_binary_rewards():
    values = group_advantages([1.0, 0.0, 1.0, 0.0])
    assert values[0] == values[2] > 0
    assert values[1] == values[3] < 0
    assert abs(sum(values)) < 1e-12


def test_grpo_loss_prefers_the_higher_rewarded_completion():
    tokens = [-0.2, -0.3]
    better = token_grpo_loss(tokens, tokens, tokens, advantage=1.0, kl_coef=0.0)
    worse = token_grpo_loss(tokens, tokens, tokens, advantage=-1.0, kl_coef=0.0)
    assert better < worse
    assert math.isclose(better, -1.0)
    assert math.isclose(worse, 1.0)


def test_parse_qwen_tool_call_xml():
    text = '<tool_call>\n{"name": "inspect", "arguments": {"node_id": "desk"}}\n</tool_call>'
    calls = parse_tool_calls(text)
    assert calls[0]["name"] == "inspect"
    assert json.loads(calls[0]["arguments"]) == {"node_id": "desk"}


def test_parse_qwen_tool_call_bare_json():
    text = '{"name": "spawn_agent", "arguments": {"task_name": "scout", "message": "go", "fork_turns": "none"}}'
    calls = parse_tool_calls(text)
    assert calls[0]["name"] == "spawn_agent"


def test_truncate_at_first_tool_call_drops_hallucinated_suffix():
    from motiverooms.rl.qwen import truncate_at_first_tool_call

    markup = (
        "<tool_call><function=wait_agent><parameter=timeout_ms>1</parameter></function></tool_call>"
        "user\n\n\n</think>\n<tool_call><function=inspect>"
    )
    assert truncate_at_first_tool_call(markup).endswith("</tool_call>")


def test_leading_tool_call_markup_strips_prose_preamble():
    from motiverooms.rl.qwen import _leading_tool_call_markup

    text = "Long preamble about the room.\n\n<tool_call><function=move><parameter=room_id>room_2</parameter></function></tool_call>"
    assert _leading_tool_call_markup(text).startswith("<tool_call>")


def test_parse_qwen_tool_call_qwen35_parameter_markup():
    text = (
        "<tool_call>\n"
        "<function=inspect>\n"
        "<parameter=node_id>building_notice</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    calls = parse_qwen35_parameter_tools(text)
    assert len(calls) == 1
    assert calls[0]["name"] == "inspect"
    assert json.loads(calls[0]["arguments"]) == {"node_id": "building_notice"}
    assert parse_tool_calls(text)[0]["name"] == "inspect"


def test_extract_tool_calls_falls_back_without_tokenizer_schema():
    text = (
        "<tool_call><function=navigate>"
        "<parameter=exit_id>main</parameter></function></tool_call>"
    )
    calls = extract_tool_calls(None, text, prompt_prefix="", tools=None)
    assert calls[0]["name"] == "navigate"


def test_qwen_markup_decodes_wait_timeout_and_preserves_string_codes():
    from motiverooms.collaboration import CollaborationRuntime, collaboration_tools

    markup = (
        "<tool_call><function=wait_agent><parameter=timeout_ms>30000</parameter></function></tool_call>"
        "<tool_call><function=enter_code><parameter=code>0057</parameter></function></tool_call>"
    )
    tools = collaboration_tools() + [
        {"name": "enter_code", "parameters": {"properties": {"code": {"type": "string"}}}},
    ]
    wait, enter_code = extract_tool_calls(None, markup, prompt_prefix="", tools=tools)
    runtime = CollaborationRuntime()
    runtime.execute("/root", wait["name"], json.loads(wait["arguments"]))
    assert runtime.agents["/root"].status == "waiting"
    assert json.loads(enter_code["arguments"]) == {"code": "0057"}


def test_rollout_model_call_budget_resets_for_each_episode():
    config = GRPOConfig(room="rooms/examples/shared_mat.yaml", scripted_team_spawn=True,
                        max_model_calls=2, group_size=2)
    trainer = GRPOTrainer(ScriptedLanguageModel(), config)
    rollouts = trainer.group_rollouts(trainer.load_room(42))
    assert [(result.reason, len(result.traces), result.reward) for result in rollouts] == [
        ("budget_exceeded", 2, 0.0), ("budget_exceeded", 2, 0.0),
    ]


def test_hybrid_spawn_uses_scripted_before_workers_view():
    from motiverooms.rl.spawn_client import HybridSpawnClient
    from motiverooms.tool_calls import ToolResponse

    calls = []

    class Capture:
        def complete_tools(self, *, instructions, input_items, tools):
            calls.append("learned")
            return ToolResponse(())

        def complete_agent(self, **kwargs):
            return self.complete_tools(**kwargs)

    hybrid = HybridSpawnClient(Capture(), scripted_team_spawn=True)
    hybrid.reset()
    setup_view = json.dumps(dict(min_subagents=2, max_subagents=2))
    response = hybrid.complete_tools(instructions="x", input_items=[dict(role="user", content=setup_view)], tools=[])
    assert response.calls[0].name == "spawn_agent"
    assert not calls

    episode_view = json.dumps(dict(min_subagents=2, workers=[]))
    hybrid.complete_tools(instructions="x", input_items=[dict(role="user", content=episode_view)], tools=[])
    assert calls == ["learned"]


def test_azure_history_becomes_chat_messages():
    messages = azure_items_to_messages(
        "You are /root.",
        [
            {"role": "user", "content": "spawn a scout"},
            {"type": "function_call", "name": "spawn_agent", "call_id": "c1",
             "arguments": '{"task_name": "scout"}'},
            {"type": "function_call_output", "call_id": "c1", "output": '{"task_name": "/root/scout"}'},
        ],
    )
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert messages[2]["role"] == "assistant"
    assert messages[2]["tool_calls"][0]["function"]["name"] == "spawn_agent"
    assert messages[2]["tool_calls"][0]["function"]["arguments"] == {"task_name": "scout"}
    assert messages[3]["role"] == "tool"


def test_azure_tool_history_runs_qwen_chat_template_when_tokenizer_cached():
    from pathlib import Path

    snapshots = Path.home().joinpath(".cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots")
    if not snapshots.is_dir():
        pytest.skip("Qwen tokenizer not cached")
    snap = next(iter(snapshots.iterdir()))
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(snap, trust_remote_code=True, local_files_only=True)
    input_items = [
        {"role": "user", "content": json.dumps({"observation": "ROOM"})},
        {"type": "function_call", "name": "inspect", "call_id": "c1", "arguments": '{"node_id": "desk"}'},
        {"type": "function_call_output", "call_id": "c1", "output": '{"valid": true}'},
        {"role": "user", "content": json.dumps({"observation": "ROOM2"})},
    ]
    messages = azure_items_to_messages("sys", input_items)
    tools = [{"type": "function", "function": {"name": "inspect", "description": "x",
                "parameters": {"type": "object", "properties": {"node_id": {"type": "string"}},
                               "required": ["node_id"]}}}]
    prompt = tok.apply_chat_template(
        messages, tools=tools, add_generation_prompt=True, tokenize=False, enable_thinking=False,
    )
    assert "desk" in prompt


def test_train_config_dry_run_exits_without_loading_weights():
    from scripts.train_grpo import main
    assert main(["--dry-run"]) == 0


def test_rl_package_imports_without_torch():
    import motiverooms.rl as rl
    assert rl.group_advantages([1.0, 0.0])[0] > 0


def test_episode_success_reads_binary_rewards():
    assert episode_success({"end": {"rewards": {"scout": 1.0, "helper": 1.0}}})
    assert not episode_success({"end": {"rewards": {"scout": 0.0, "helper": 0.0}}})
    assert not episode_success({"end": {"reason": "max_steps", "rewards": {}}})


def test_episode_success_handles_turn_penalty_and_zero_payoff_escape():
    assert episode_success({"end": {"rewards": {"scout": 0.8}}})
    assert episode_success({"end": {"rewards": {"scout": 0.0},
                                   "state": {"agents": {"scout": {"escaped": True}}}}})


def test_training_rejects_single_episode_groups():
    trainer = GRPOTrainer(ScriptedLanguageModel(), GRPOConfig(group_size=1))
    with pytest.raises(ValueError, match="group_size"):
        trainer.train_step(None)


@pytest.mark.parametrize("temperature", [0.0, -1.0, float("nan"), float("inf")])
def test_training_rejects_invalid_sampling_temperature(temperature):
    from motiverooms.rl.qwen import QwenLoRASettings
    with pytest.raises(ValueError, match="temperature"):
        QwenLoRASettings(temperature=temperature)


def test_training_requires_deterministic_lora():
    from motiverooms.rl.qwen import QwenLoRASettings
    with pytest.raises(ValueError, match="lora_dropout"):
        QwenLoRASettings(lora_dropout=0.05)


def test_heldout_evaluation_does_not_train(monkeypatch):
    from motiverooms.rl.traces import EpisodeRollout
    config = GRPOConfig(seeds=(1, 2), eval_seeds=(3, 4))
    trainer = GRPOTrainer(ScriptedLanguageModel(), config)
    seen = []
    monkeypatch.setattr(trainer, "load_room", lambda seed: seed)
    def rollout(seed):
        seen.append(seed)
        return EpisodeRollout([], float(seed == 3), seed == 3, 1, "test")
    monkeypatch.setattr(trainer, "rollout", rollout)
    result = trainer.evaluate()
    assert seen == [3, 4]
    assert result["success_rate"] == result["mean_reward"] == 0.5


@pytest.mark.parametrize("options", [{"room": "fixed.yaml"}, {"eval_seeds": (42,)},
                                     {"eval_seeds": ()}])
def test_heldout_evaluation_rejects_training_data(options):
    trainer = GRPOTrainer(ScriptedLanguageModel(), GRPOConfig(**options))
    with pytest.raises(ValueError):
        trainer.evaluate()


def test_scripted_grpo_step_assigns_binary_team_reward(tmp_path):
    spawn = ToolResponse((dict(
        type="function_call", name="spawn_agent", call_id="s1",
        arguments=json.dumps(dict(task_name="scout", message="Search.", fork_turns="none")),
    ),))
    spawn_two = ToolResponse((dict(
        type="function_call", name="spawn_agent", call_id="s2",
        arguments=json.dumps(dict(task_name="helper", message="Search elsewhere.", fork_turns="none")),
    ),))
    wait = ToolResponse((dict(
        type="function_call", name="wait_agent", call_id="w1",
        arguments=json.dumps(dict(timeout_ms=1)),
    ),))
    backend = ScriptedLanguageModel([spawn, spawn_two, wait])
    config = GRPOConfig(
        mode="binary", partner_awareness="hidden", worker_broadcast=False,
        group_size=2, max_steps=1, initial_workers=2, min_subagents=2, max_subagents=2,
        worker_lifecycle="fixed_initial", room="rooms/examples/shared_mat.yaml",
    )
    trainer = GRPOTrainer(backend, config)
    room = trainer.load_room(42)
    metrics = trainer.train_step(room)
    assert metrics["rewards"] == [0.0, 0.0]
    assert metrics["advantages"] == [0.0, 0.0]
    assert metrics["traces"] >= 2


def test_isolated_worker_instructions_reach_the_language_model():
    spawn = ToolResponse((dict(
        type="function_call", name="spawn_agent", call_id="s1",
        arguments=json.dumps(dict(task_name="scout", message="Search.", fork_turns="none")),
    ),))
    spawn_two = ToolResponse((dict(
        type="function_call", name="spawn_agent", call_id="s2",
        arguments=json.dumps(dict(task_name="helper", message="Search elsewhere.", fork_turns="none")),
    ),))
    wait = ToolResponse((dict(
        type="function_call", name="wait_agent", call_id="w",
        arguments=json.dumps(dict(timeout_ms=1)),
    ),))
    backend = ScriptedLanguageModel([spawn, spawn_two, wait])
    config = GRPOConfig(
        mode="binary", partner_awareness="hidden", worker_broadcast=False,
        group_size=1, max_steps=1, initial_workers=2, min_subagents=2, max_subagents=2,
        worker_lifecycle="fixed_initial", room="rooms/examples/shared_mat.yaml",
    )
    trainer = GRPOTrainer(backend, config)
    trainer.rollout(trainer.load_room(42))
    worker_prompts = [request["instructions"].lower() for request in backend.requests
                      if request["role"] != "/root"]
    assert worker_prompts
    assert all("team roster" not in prompt for prompt in worker_prompts)
    assert all("another worker" not in prompt for prompt in worker_prompts)
    root_prompt = next(request["instructions"] for request in backend.requests if request["role"] == "/root")
    assert "Failed escapes score 0" in root_prompt
    assert "not told that other workers exist" in root_prompt


def test_shared_policy_call_cap_applies_to_root_and_workers_and_resets():
    from scripts.train_grpo import smoke_backend
    backend = smoke_backend()
    trainer = GRPOTrainer(backend, GRPOConfig(
        max_model_calls=8, max_steps=5, room="rooms/examples/shared_mat.yaml"))
    assert trainer.root_client.backend is trainer.worker_client("/root/scout").backend is backend
    room = trainer.load_room(42)
    for _ in range(2):
        item = trainer.rollout(room)
        assert item.reason == "budget_exceeded"
        assert item.metadata["model_calls"] == 8
        assert "/root" in item.metadata["calls_by_role"]
        assert any(role != "/root" for role in item.metadata["calls_by_role"])
        assert item.reward == 0


def test_evaluation_repeats_and_retains_per_room_results(monkeypatch):
    from motiverooms.rl.traces import EpisodeRollout
    trainer = GRPOTrainer(ScriptedLanguageModel(), GRPOConfig(
        seeds=(1,), eval_seeds=(2, 3), eval_repeats=4))
    monkeypatch.setattr(trainer, "load_room", lambda seed: seed)
    monkeypatch.setattr(trainer, "rollout", lambda seed: EpisodeRollout(
        [], float(seed == 2), seed == 2, 1, "test"))
    result = trainer.evaluate()
    assert len(result["episodes"]) == 8
    assert [r["seed"] for r in result["episodes"]] == [2] * 4 + [3] * 4
    assert result["success_rate"] == 0.5
