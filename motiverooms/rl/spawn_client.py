"""Scripted v6 team setup so cold Qwen models can skip the spawn loop during GRPO."""

from __future__ import annotations

import json
from uuid import uuid4

from motiverooms.tool_calls import ToolResponse


class ScriptedSpawnClient:
    """Mimics ScriptedCollaborationClient: spawn until min_subagents, then wait."""

    def __init__(self):
        self.created = 0

    def reset(self):
        self.created = 0

    def complete_tools(self, *, instructions: str, input_items: list[dict], tools: list[dict]) -> ToolResponse:
        view = json.loads(input_items[-1]["content"])
        minimum = int(view.get("min_subagents", 1))
        if self.created < minimum:
            self.created += 1
            name = "spawn_agent"
            arguments = dict(
                task_name=f"worker_{self.created}",
                message="Explore your assigned area, inspect objects, and report findings to /root.",
                fork_turns="none",
            )
        else:
            name, arguments = "wait_agent", dict(timeout_ms=30_000)
        call_id = f"spawn_{uuid4().hex[:10]}"
        return ToolResponse((
            dict(type="function_call", name=name, arguments=json.dumps(arguments), call_id=call_id),
        ))

    def complete_agent(self, *, instructions: str, input_items: list[dict], tools: list[dict]) -> ToolResponse:
        return self.complete_tools(instructions=instructions, input_items=input_items, tools=tools)


class HybridSpawnClient:
    """Use scripted spawn/setup; delegate to the learned client once the physical episode is bound."""

    def __init__(self, learned, *, scripted_team_spawn: bool = True):
        self.learned = learned
        self.scripted_team_spawn = scripted_team_spawn
        self._scripted = ScriptedSpawnClient()

    def reset(self):
        self._scripted.reset()
        reset = getattr(self.learned, "reset", None)
        if callable(reset):
            reset()

    @staticmethod
    def _in_physical_episode(input_items: list[dict]) -> bool:
        if not input_items:
            return False
        try:
            view = json.loads(input_items[-1]["content"])
        except (json.JSONDecodeError, KeyError, TypeError):
            return False
        return "workers" in view

    def complete_tools(self, *, instructions: str, input_items: list[dict], tools: list[dict]) -> ToolResponse:
        if self.scripted_team_spawn and not self._in_physical_episode(input_items):
            return self._scripted.complete_tools(
                instructions=instructions, input_items=input_items, tools=tools,
            )
        return self.learned.complete_tools(instructions=instructions, input_items=input_items, tools=tools)

    def complete_agent(self, *, instructions: str, input_items: list[dict], tools: list[dict]) -> ToolResponse:
        if self.scripted_team_spawn and not self._in_physical_episode(input_items):
            return self._scripted.complete_agent(
                instructions=instructions, input_items=input_items, tools=tools,
            )
        complete = getattr(self.learned, "complete_agent", None)
        if callable(complete):
            return complete(instructions=instructions, input_items=input_items, tools=tools)
        return self.learned.complete_tools(instructions=instructions, input_items=input_items, tools=tools)