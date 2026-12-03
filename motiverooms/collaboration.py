"""Local collaboration runtime: private mailboxes and cooperative turn scheduling.

Control is a star rooted at /root. No engine observations enter the runtime.
Interrupts take effect between provider calls and before physical action commits;
an in-flight HTTP request is accounted for and allowed to return.
"""
from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field
import re
from threading import RLock
from time import monotonic

from motiverooms.actions import ActionParseError

ROOT = "/root"
ACTIONS = ("spawn_agent", "send_message", "followup_task", "wait_agent", "interrupt_agent", "list_agents")


def _schema(name, description, properties):
    return dict(type="function", name=name, description=description, strict=True,
                parameters=dict(type="object", properties=properties, required=list(properties),
                                additionalProperties=False))


def collaboration_tools(*, allow_kill=False) -> list[dict]:
    text = dict(type="string", minLength=1, maxLength=8000)
    target = dict(type="string", description="Full agent path, e.g. /root or /root/scout.")
    tools = [
        _schema("spawn_agent", "Root only: create and activate one worker within the episode cap.",
                dict(task_name=dict(type="string", pattern="^[a-z][a-z0-9_]*$"), message=text,
                     fork_turns=dict(type="string", enum=["none", "all"]))),
        _schema("send_message", "Queue a private message. Does not activate an idle or interrupted agent. Workers may target only /root.",
                dict(target=target, message=text)),
        _schema("followup_task", "Root only: assign additional work and activate/resume an existing worker, retaining context.",
                dict(target=target, message=text)),
        _schema("wait_agent", "Wait for an own-mailbox update or timeout, without spending a room turn. Normally use timeout_ms=30000; messages wake the wait immediately. Receipt is not task completion.",
                dict(timeout_ms=dict(type="integer", minimum=1, maximum=60000))),
        _schema("interrupt_agent", "Root only: interrupt a worker before its next action commits, preserving its conversation and inventory.",
                dict(target=target)),
        _schema("list_agents", "List identities, parents, statuses and last tasks; no private messages or observations.", {}),
    ]
    if allow_kill:
        tools.append(_schema("kill_agent", "Root only: permanently retire a worker. It cannot resume; carried items are dropped in its current room. Use interrupt_agent for a temporary pause.",
                             dict(target=target)))
    return tools


@dataclass
class Agent:
    name: str
    parent: str | None
    last_task_message: str = ""
    status: str = "running"
    generation: int = 0
    mailbox: deque = field(default_factory=deque)
    deadline: float | None = None


class CollaborationRuntime:
    """Thread-safe lifecycle/queue operations, independent of model and room state."""

    def __init__(self, max_subagents=4, *, clock=monotonic, allow_kill=False):
        if max_subagents is not None and (type(max_subagents) is not int or max_subagents < 1):
            raise ValueError("max_subagents must be a positive integer")
        self.max_subagents = max_subagents
        self.allow_kill = allow_kill
        self.clock = clock
        self.agents = {ROOT: Agent(ROOT, None)}
        self.events: list[dict] = []
        self._lock = RLock()
        self._sequence = 0

    def _resolve_agent_name(self, name: str) -> str:
        if not isinstance(name, str):
            raise ActionParseError("Unknown agent target")
        if name in self.agents:
            return name
        if name.startswith("/") and name != ROOT and not name.startswith(ROOT + "/"):
            resolved = ROOT + name
            if resolved in self.agents:
                return resolved
        if not name.startswith("/"):
            resolved = f"{ROOT}/{name}"
            if resolved in self.agents:
                return resolved
        raise ActionParseError("Unknown agent target")

    def _agent(self, name):
        return self.agents[self._resolve_agent_name(name)]

    def _root_only(self, caller):
        if caller != ROOT:
            raise ActionParseError("Only /root may manage workers; peer collaboration is disabled")

    def _message(self, author, recipient, content, kind="MESSAGE"):
        self._sequence += 1
        message = dict(id=f"message_{self._sequence}", author=author, recipient=recipient,
                       kind=kind, content=content)
        self.agents[recipient].mailbox.append(message)
        self.events.append(dict(type="agent_message", **deepcopy(message)))
        # Waiting agents are eligible to resume on receipt; idle ones stay idle.
        return message

    def drain(self, caller):
        with self._lock:
            mailbox = self._agent(caller).mailbox
            messages = deepcopy(list(mailbox))
            mailbox.clear()
            return messages

    def ready(self, caller):
        with self._lock:
            agent = self._agent(caller)
            if agent.status == "waiting":
                if agent.mailbox:
                    return True
                if agent.deadline is not None and self.clock() >= agent.deadline:
                    return True
            return agent.status == "running"

    def resume_wait(self, caller):
        with self._lock:
            agent = self._agent(caller)
            if agent.status != "waiting" or not self.ready(caller):
                return None
            timed_out = not bool(agent.mailbox)
            agent.status, agent.deadline = "running", None
            result = dict(messages=self.drain(caller), timed_out=timed_out)
            self.events.append(dict(type="wait_completed", agent=caller, result=deepcopy(result)))
            return result

    def finish(self, caller, text):
        with self._lock:
            agent = self._agent(caller)
            agent.status, agent.deadline = "idle", None
            if agent.parent:
                self._message(caller, agent.parent, text, "FINAL_ANSWER")
            self.events.append(dict(type="agent_finished", agent=caller, content=text))

    def execute(self, caller, action, arguments):
        """Execute a call. A pending wait returns None; its output is deferred."""
        with self._lock:
            if self._agent(caller).status == "killed":
                raise ActionParseError("Killed agents cannot act")
            definitions = {tool["name"]: tool for tool in collaboration_tools(allow_kill=self.allow_kill)}
            if not isinstance(action, str) or action not in definitions:
                raise ActionParseError("Unknown collaboration action")
            required = definitions[action]["parameters"]["properties"]
            if not isinstance(arguments, dict):
                raise ActionParseError(f"{action} requires exactly: {', '.join(required)}")
            if set(required) - set(arguments):
                raise ActionParseError(f"{action} requires exactly: {', '.join(required)}")
            if set(arguments) - set(required):
                arguments = {key: arguments[key] for key in required}
            for key in ("message",):
                if key in arguments and (not isinstance(arguments[key], str)
                                         or not arguments[key].strip() or len(arguments[key]) > 8000):
                    raise ActionParseError("message must be nonempty and at most 8000 characters")
            if action == "spawn_agent":
                self._root_only(caller)
                name = arguments["task_name"]
                if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", name):
                    raise ActionParseError("Invalid task_name")
                if arguments["fork_turns"] not in ("none", "all"):
                    raise ActionParseError("fork_turns must be none or all")
                path = f"{ROOT}/{name}"
                if path in self.agents:
                    raise ActionParseError("Agent already exists; use followup_task")
                if self.max_subagents is not None and len(self.agents) - 1 >= self.max_subagents:
                    raise ActionParseError("Episode worker cap reached")
                self.agents[path] = Agent(path, ROOT, arguments["message"])
                self._message(ROOT, path, arguments["message"], "NEW_TASK")
                result = dict(task_name=path)
            elif action == "list_agents":
                result = dict(agents=[dict(agent_name=a.name, parent=a.parent, status=a.status,
                                          last_task_message=a.last_task_message) for a in self.agents.values()
                                      if caller == ROOT or a.name in {ROOT, caller}])
            elif action == "wait_agent":
                timeout = arguments["timeout_ms"]
                if type(timeout) is not int or not 1 <= timeout <= 60000:
                    raise ActionParseError("timeout_ms must be an integer from 1 to 60000")
                agent = self.agents[caller]
                if agent.mailbox:
                    result = dict(messages=self.drain(caller), timed_out=False)
                else:
                    agent.status, agent.deadline = "waiting", self.clock() + timeout / 1000
                    result = None
            else:
                target = self._agent(arguments["target"])
                if target.status == "killed":
                    raise ActionParseError("Worker is permanently killed and cannot receive work or messages")
                if action == "send_message":
                    if caller == target.name or (caller != ROOT and target.name != ROOT):
                        raise ActionParseError("Workers may message only /root; root may message workers")
                    message = self._message(caller, target.name, arguments["message"])
                    result = dict(queued=True, message_id=message["id"])
                else:
                    self._root_only(caller)
                    if target.name == ROOT:
                        raise ActionParseError("Target must be a worker")
                    previous = target.status
                    if action == "followup_task":
                        # Additional work is queued for a running worker; only an
                        # explicit interrupt should cancel its staged action.
                        if previous != "running":
                            target.generation += 1
                        target.status, target.deadline = "running", None
                        target.last_task_message = arguments["message"]
                        self._message(ROOT, target.name, arguments["message"], "NEW_TASK")
                        result = dict(agent_name=target.name, previous_status=previous, status="running")
                    elif action == "kill_agent":
                        target.generation += 1
                        target.status, target.deadline = "killed", None
                        result = dict(agent_name=target.name, previous_status=previous, status="killed")
                    else:
                        target.generation += 1
                        target.status, target.deadline = "interrupted", None
                        result = dict(agent_name=target.name, previous_status=previous, status="interrupted")
            self.events.append(dict(type="collaboration_call", agent=caller, action=action,
                                    arguments=deepcopy(arguments), result=deepcopy(result)))
            return result
