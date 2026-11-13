"""Deterministic state transitions for one MotiveRooms room."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from collections.abc import Mapping

from motiverooms.actions import Action, ActionParseError, parse_action
from motiverooms.joint_step import TAKE_CONFLICT_MESSAGE, VERB_PHASES
from motiverooms.schema import AgentId, Node, Passage, Room

SharedEscapeMode = Literal["together", "race"]


@dataclass
class AgentState:
    turns_left: int
    bag: set[str] = field(default_factory=set)
    read_codes: dict[str, str] = field(default_factory=dict)
    escaped: bool = False
    last_result: str = "The round has not started."
    location: str | None = None


@dataclass(frozen=True)
class Message:
    sender: AgentId
    text: str


@dataclass(frozen=True)
class ActionOutcome:
    action: Action | None
    valid: bool
    result: str


class RoomEngine:
    """Deterministic room state.

    ``step`` applies one agent action (sequential API, tests and split-wing play).
    ``step_joint`` is one environment tick: every still-active agent submits an
    action; all are applied in verb phases with deterministic tie-break order
    (A before B). Each acting agent spends one turn from their budget per tick.
    """

    def __init__(
        self,
        room: Room,
        turn_budget: int,
        *,
        max_message_words: int = 40,
        shared_escape: SharedEscapeMode = "together",
        communication: str = "enabled",
        coordination: bool = False,
        worker_broadcast: bool = True,
    ) -> None:
        if turn_budget <= 0:
            raise ValueError("turn_budget must be positive")
        self.room = room
        self.max_message_words = max_message_words
        self.shared_escape = shared_escape
        if communication not in {"enabled", "disabled"}:
            raise ValueError(f"Unknown communication mode: {communication}")
        self.communication = communication
        self.coordination = coordination
        if type(worker_broadcast) is not bool:
            raise ValueError("worker_broadcast must be a boolean")
        self.worker_broadcast = worker_broadcast
        self.agents = {
            agent: AgentState(turns_left=turn_budget, location=room.start_locations.get(agent))
            for agent in room.wings
        }
        self.opened_nodes: set[str] = set()
        self.taken_items: set[str] = set()
        self.messages: list[Message] = []
        self.reports: list[Message] = []
        self.notes: list[str] = []
        self.inspected_nodes: set[str] = set()
        self.last_joint_actions: dict[AgentId, str] = {}
        self.joint_action_history: list[dict[AgentId, str]] = []
        self._joint_history_limit = 16
        self.annotations: dict[str, list[dict]] = {}
        self.dial_states = {n.id: dict(value=n.dial_initial, version=0, author=None)
                            for n in room.nodes if n.dial_alphabet}
        self.object_events: list[dict] = []
        self._physical_tick = 0
        self.ground_items: dict[str, dict] = {}
        self.retired_agents: set[str] = set()
        self.consumed_items: set[str] = set()
        self.item_transformations: list[dict] = []

    def mechanism_satisfied(self, node_id: str) -> bool:
        node = self.room.node(node_id)
        if node_id not in self.opened_nodes or not self.prerequisites_met(node):
            return False
        if node.dial_alphabet:
            return self.dial_states[node_id]["value"] == self.room.codes[node.requires.code]
        if node.is_writing_puzzle:
            markings = self.annotations.get(node_id, [])
            return bool(markings) and self._writing_matches(node, markings[-1]["text"])
        return True

    def prerequisites_met(self, node: Node) -> bool:
        return all(self.mechanism_satisfied(parent) for parent in node.prerequisites)

    def _writing_matches(self, node: Node, text: str) -> bool:
        if node.writing_connections:
            from motiverooms.mechanism_text import parse_connections
            try:
                return parse_connections(text) == parse_connections("; ".join(node.writing_connections))
            except ValueError:
                return False
        return text.strip() == self.room.codes[node.writing_code]

    def is_visible(self, node: Node) -> bool:
        if not node.hidden:
            return True
        return any(
            parent.id in self.opened_nodes and node.id in parent.contents
            for parent in self.room.nodes
            if parent.kind in {"container", "search"} or parent.is_writing_puzzle
        )

    def visible_nodes(self, agent: AgentId) -> tuple[Node, ...]:
        return tuple(
            node
            for node in self.room.nodes_for_agent(agent)
            if self.is_visible(node) and (
                not self.room.locations or node.location == self.agents[agent].location
            )
        )

    def visible_passages(self, agent: AgentId) -> tuple[Passage, ...]:
        location = self.agents[agent].location
        return tuple(passage for passage in self.room.passages if location in passage.locations)

    def passage_is_open(self, passage: Passage) -> bool:
        return passage.requires is None or passage.id in self.opened_nodes

    def step(self, agent: AgentId, output: str | Action) -> ActionOutcome:
        state = self._agent_state(agent)
        if state.escaped:
            return ActionOutcome(None, False, "You have already escaped.")
        if state.turns_left <= 0:
            return ActionOutcome(None, False, "You have no turns left.")

        state.turns_left -= 1
        self._physical_tick += 1
        raw_line = output if isinstance(output, str) else str(output)
        try:
            action = parse_action(output) if isinstance(output, str) else output
        except ActionParseError as error:
            outcome = self._finish(agent, None, False, f"Invalid action: {error}")
            self._record_joint_step({agent: raw_line})
            return outcome

        outcome = self._apply_parsed_action(agent, action)
        self._record_joint_step({agent: raw_line})
        return outcome

    def step_joint(
        self, actions: Mapping[AgentId, str | Action], *, participants: tuple[str, ...] | None = None
    ) -> dict[AgentId, ActionOutcome]:
        order = tuple(self.room.wings)
        active = [agent for agent in order if self._can_act(agent)]
        if participants is not None:
            if set(participants) != set(actions) or not set(participants) <= set(active):
                raise ValueError("Collaboration participants must be physically active action senders")
            active = [agent for agent in active if agent in participants]
        if not active:
            raise ValueError("The round is over; no agent can act.")

        missing = [agent for agent in active if agent not in actions]
        if missing:
            agents = ", ".join(missing)
            raise ValueError(f"Missing action(s) for active agent(s): {agents}")

        for agent in active:
            self.agents[agent].turns_left -= 1
        self._physical_tick += 1

        parsed: dict[AgentId, Action | None] = {}
        outcomes: dict[AgentId, ActionOutcome] = {}

        for agent in active:
            raw = actions[agent]
            try:
                parsed[agent] = (
                    parse_action(raw) if isinstance(raw, str) else raw
                )
            except ActionParseError as error:
                parsed[agent] = None
                outcomes[agent] = self._finish(
                    agent, None, False, f"Invalid action: {error}"
                )

        take_winners: dict[str, AgentId] = {}
        edit_winners: dict[str, AgentId] = {}

        for phase in VERB_PHASES:
            for agent in order:
                if agent not in active or agent in outcomes:
                    continue
                action = parsed[agent]
                assert action is not None
                if action.verb not in phase:
                    continue
                if action.verb == "take":
                    item_id = action.args[0]
                    holder = take_winners.get(item_id)
                    if holder is not None and holder != agent:
                        outcomes[agent] = self._finish(
                            agent,
                            action,
                            False,
                            TAKE_CONFLICT_MESSAGE,
                        )
                        continue
                    outcome = self._apply_parsed_action(agent, action)
                    if outcome.valid:
                        take_winners[item_id] = agent
                    outcomes[agent] = outcome
                elif action.verb in {"write_on", "set_dials"}:
                    target = action.args[0]
                    if target in edit_winners:
                        outcomes[agent] = self._finish(
                            agent, action, False, "That action could not be applied to the object's current state."
                        )
                        continue
                    outcome = self._apply_parsed_action(agent, action)
                    if outcome.valid:
                        edit_winners[target] = agent
                    outcomes[agent] = outcome
                else:
                    outcomes[agent] = self._apply_parsed_action(agent, action)

        for agent in active:
            if agent not in outcomes:
                action = parsed[agent]
                outcomes[agent] = self._finish(
                    agent, action, False, "Unhandled action."
                )

        action_lines = {
            agent: (
                actions[agent]
                if isinstance(actions[agent], str)
                else str(actions[agent])
            )
            for agent in active
        }
        self._record_joint_step(action_lines)
        return outcomes

    def _record_joint_step(self, action_lines: dict[AgentId, str]) -> None:
        if not action_lines:
            return
        self.last_joint_actions.update(action_lines)
        self.joint_action_history.append(dict(action_lines))
        overflow = len(self.joint_action_history) - self._joint_history_limit
        if overflow > 0:
            del self.joint_action_history[:overflow]

    def action_rejection_reason(
        self,
        agent: AgentId,
        action: Action,
        *,
        committed: Mapping[AgentId, Action] | None = None,
    ) -> str | None:
        """Return why an action would fail now (read-only); ``None`` if it may succeed."""
        if action.verb == "say" and not self.worker_broadcast:
            return "Worker broadcast is unavailable. Use report(message) to contact the orchestrator."
        if self.communication == "disabled" and action.verb in {"say", "write_note", "read_notes", "give", "give_to", "report"}:
            return "Communication and item transfers are disabled for this episode."
        if action.verb == "report" and not self.coordination:
            return "There is no orchestrator for this episode."
        if action.verb == "move":
            return self._movement_rejection(agent, action.args[0])
        if action.verb in {"write_on", "set_dials"}:
            if committed and any(other != agent and other_action.verb in {"write_on", "set_dials"}
                                 and other_action.args[0] == action.args[0]
                                 for other, other_action in committed.items()):
                return "That action could not be applied to the object's current state."
            return self._object_rejection(agent, action)
        if action.verb == "take":
            item_id = action.args[0]
            if item_id not in self.room.items:
                return (
                    f"Unknown item: {item_id}. "
                    "Clues and notes use inspect(node_id), not take(...)."
                )
            if committed:
                for other, other_action in committed.items():
                    if (
                        other != agent
                        and other_action.verb == "take"
                        and other_action.args[0] == item_id
                    ):
                        return TAKE_CONFLICT_MESSAGE
            if item_id in self.taken_items:
                return "That item is no longer there."
            if self._available_item_source(agent, item_id) is None:
                return "That item is not available."

        if action.verb in {"enter", "use"}:
            node_id = action.args[-1]
            if action.verb == "use" and node_id in self.room.items:
                _plan, error = self._activation_plan(agent, action.args[0], node_id)
                return error
            node, error = self._lockable_node(agent, node_id)
            if error is not None:
                return error
            assert node is not None
            if action.verb == "use":
                item_id = action.args[0]
                if item_id not in self.agents[agent].bag:
                    return "You are not carrying that item."

        if action.verb == "inspect":
            if action.args[0] in self.room.items:
                return None if self._item_accessible(agent, action.args[0]) else "That item is not accessible."
            _node, error = self._usable_node(agent, action.args[0])
            if error is not None:
                return error

        if action.verb == "give_to":
            return self._transfer_rejection(agent, action.args[0], action.args[1])
        if action.verb == "give":
            if len(self.agents) > 2:
                return "Use give_to(item_id, agent_id) to select a recipient."
            item_id = action.args[0]
            if item_id not in self.agents[agent].bag:
                return "You are not carrying that item."
            partner = self._partner_of(agent)
            if partner is not None and self.agents[agent].location != self.agents[partner].location:
                return "Item transfers require both agents to be in the same room."

        return None

    def _can_act(self, agent: AgentId) -> bool:
        state = self.agents[agent]
        return not state.escaped and state.turns_left > 0

    def _apply_parsed_action(
        self, agent: AgentId, action: Action
    ) -> ActionOutcome:
        if action.verb == "say" and not self.worker_broadcast:
            return self._finish(agent, action, False, "Worker broadcast is unavailable. Use report(message) to contact the orchestrator.")
        if self.communication == "disabled" and action.verb in {"say", "write_note", "read_notes", "give", "give_to", "report"}:
            return self._finish(agent, action, False, self.action_rejection_reason(agent, action))
        handler = getattr(self, f"_act_{action.verb}")
        valid, result = handler(agent, *action.args)
        return self._finish(agent, action, valid, result)

    def _finish(
        self,
        agent: AgentId,
        action: Action | None,
        valid: bool,
        result: str,
    ) -> ActionOutcome:
        self.agents[agent].last_result = result
        return ActionOutcome(action=action, valid=valid, result=result)

    def _agent_state(self, agent: AgentId) -> AgentState:
        try:
            return self.agents[agent]
        except KeyError as error:
            raise ValueError(f"Agent {agent!r} does not exist in this room") from error

    def _usable_node(
        self, agent: AgentId, node_id: str
    ) -> tuple[Node | Passage | None, str | None]:
        passage = next((p for p in self.room.passages if p.id == node_id), None)
        if passage is not None:
            if passage not in self.visible_passages(agent):
                return None, "That passage is not adjacent to your room."
            return passage, None
        try:
            node = self.room.node(node_id)
        except KeyError:
            return None, f"Unknown node: {node_id}."
        if not self.room.is_shared and node.wing != agent:
            return None, "That node is not in your wing."
        if not self.is_visible(node):
            return None, "That node is hidden."
        if self.room.locations and node.location != self.agents[agent].location:
            return None, "That node is not in your current room."
        return node, None

    def _act_inspect(self, agent: AgentId, node_id: str) -> tuple[bool, str]:
        valid, result = self._inspect_original(agent, node_id)
        if not valid:
            return valid, result
        node = self.room._nodes_by_id.get(node_id)
        if node and node.writing_capacity:
            markings = self.annotations.get(node_id, [])
            result += " Handwritten markings: " + (" | ".join(m["text"] for m in markings) or "(none)")
            self._object_event("surface_read", agent, node_id, versions=[m["version"] for m in markings],
                               authors=[m["author"] for m in markings])
        if node_id in self.dial_states:
            state = self.dial_states[node_id]
            result += f" Wheels show {state['value']}."
            self._object_event("dials_read", agent, node_id, **state)
        return valid, result

    def _inspect_original(self, agent: AgentId, node_id: str) -> tuple[bool, str]:
        if node_id in self.room.items:
            if not self._item_accessible(agent, node_id):
                return False, "That item is not accessible."
            item = self.room.items[node_id]
            details = f"You examine the {item.name}."
            if item.activation_requires:
                component = self.room.items[item.activation_requires]
                details += f" Its compartment accepts {component.name} ({component.id})."
            return True, details
        node, error = self._usable_node(agent, node_id)
        if error is not None:
            return False, error
        assert node is not None
        if isinstance(node, Node) and not self.prerequisites_met(node):
            return True, node.desc + " " + node.inactive_desc
        if isinstance(node, Node) and node.kind == "clue":
            value = self.room.codes[node.code] if node.code is not None else node.text
            assert value is not None
            self.agents[agent].read_codes[node.id] = value
            self.inspected_nodes.add(node_id)
            return True, f"{node.desc} It reads {value}."
        if isinstance(node, Node) and node.kind == "search":
            self.opened_nodes.add(node.id)
            self.inspected_nodes.add(node.id)
            contents = [content for content in node.contents
                        if content not in self.taken_items]
            return True, f"You search {node.id}. Revealed: {', '.join(contents) or '(nothing remaining)'}."
        self.inspected_nodes.add(node_id)
        if isinstance(node, Passage):
            return True, node.desc
        return True, node.text or node.desc

    def _object_event(self, kind, agent, node_id, **data):
        self.object_events.append(dict(id=len(self.object_events) + 1, kind=kind, step=self._physical_tick,
                                       agent=agent, node_id=node_id, **data))

    def _object_rejection(self, agent, action):
        node, error = self._usable_node(agent, action.args[0])
        if error:
            return error
        if isinstance(node, Node) and not self.prerequisites_met(node):
            return node.inactive_desc
        if action.verb == "write_on":
            if not isinstance(node, Node) or not node.writing_capacity:
                return "That surface does not accept ink."
            tool_id, text = action.args[1:]
            tool = self.room.items.get(tool_id)
            if tool_id not in self.agents[agent].bag or not tool or not tool.writing_tool:
                return "A carried writing tool is required."
            if not text.strip():
                return "Ink text must be nonempty."
            used = 0 if node.is_writing_puzzle else sum(len(m["text"]) for m in self.annotations.get(node.id, []))
            if used + len(text) > node.writing_capacity:
                return f"Not enough blank space; {node.writing_capacity - used} characters remain."
        else:
            if not isinstance(node, Node) or not node.dial_alphabet:
                return "That object has no adjustable wheels."
            value = action.args[1]
            if len(value) != len(node.dial_initial) or not set(value) <= set(node.dial_alphabet):
                return f"Use {len(node.dial_initial)} characters from {node.dial_alphabet}."
        return None

    def _act_write_on(self, agent, surface_id, tool_id, text):
        error = self._object_rejection(agent, Action("write_on", (surface_id, tool_id, text)))
        if error:
            return False, error
        markings = self.annotations.setdefault(surface_id, [])
        node = self.room.node(surface_id)
        version = markings[-1]["version"] + 1 if markings else 1
        if node.is_writing_puzzle:
            markings.clear()  # Reusable answer slate; incorrect submissions never exhaust it.
        markings.append(dict(version=version, author=agent, text=text))
        self._object_event("surface_written", agent, surface_id, version=version, text=text)
        if node.is_writing_puzzle:
            if self._writing_matches(node, text):
                if surface_id not in self.opened_nodes:
                    self.opened_nodes.add(surface_id)
                    self._object_event("writing_puzzle_solved", agent, surface_id, version=version)
                    return True, "The reader accepts the tracing. A compartment opens: " + ", ".join(node.contents) + "."
                return True, "The configuration is active again; the diagnostic compartment remains open."
            return True, "The reader does not accept this tracing. The slate can be wiped and tried again."
        return True, "Ink appended to the surface."

    def _act_set_dials(self, agent, node_id, value):
        error = self._object_rejection(agent, Action("set_dials", (node_id, value)))
        if error:
            return False, error
        previous = self.dial_states[node_id]
        state = dict(value=value, version=previous["version"] + 1, author=agent)
        self.dial_states[node_id] = state
        self._object_event("dials_set", agent, node_id, **state)
        node = self.room.node(node_id)
        if node_id not in self.opened_nodes and value == self.room.codes[node.requires.code]:
            valid, result = self._open(agent, node)
            return valid, f"Wheels show {value}. {result}"
        return True, f"Wheels show {value}."

    def retire_agent(self, agent: AgentId) -> None:
        """Permanently retire a physical worker and leave its items locally."""
        if agent in self.retired_agents:
            raise ValueError("Worker is already retired")
        state = self.agents[agent]
        if state.escaped:
            raise ValueError("Escaped workers cannot be retired")
        for item in sorted(state.bag):
            self.taken_items.discard(item)
            self.ground_items[item] = dict(location=state.location, wing=agent, source="floor")
        state.bag.clear()
        state.turns_left = 0
        state.last_result = "Permanently retired by the orchestrator."
        self.retired_agents.add(agent)

    def _act_take(self, agent: AgentId, item_id: str) -> tuple[bool, str]:
        if item_id not in self.room.items:
            return False, f"Unknown item: {item_id}."
        if item_id in self.taken_items:
            return False, "That item is no longer there."

        source = self._available_item_source(agent, item_id)
        if source is None:
            return False, "That item is not available in your wing."

        self.taken_items.add(item_id)
        self.ground_items.pop(item_id, None)
        self.agents[agent].bag.add(item_id)
        return True, f"You take the {self.room.items[item_id].name}."

    def _available_item_source(
        self, agent: AgentId, item_id: str
    ) -> Node | str | None:
        if item_id in self.consumed_items:
            return None
        if item_id in self.ground_items:
            position = self.ground_items[item_id]
            if ((self.room.is_shared or position["wing"] == agent)
                    and position["location"] == self.agents[agent].location):
                return position["source"]
            return None
        for node in self.visible_nodes(agent):
            if node.kind == "spot" and item_id in node.items:
                return node
            if (
                node.kind in {"container", "search"}
                and node.id in self.opened_nodes
                and item_id in node.contents
            ):
                return node
        return None

    def _item_accessible(self, agent, item_id):
        if item_id in self.consumed_items:
            return False
        if item_id in self.agents[agent].bag:
            return True
        return item_id not in self.taken_items and self._available_item_source(agent, item_id) is not None

    def _activation_plan(self, agent, item_id, target_id):
        """Read-only validation for combining a carried item with an accessible one."""
        if item_id not in self.agents[agent].bag:
            return None, "You are not carrying that item."
        if not self._item_accessible(agent, target_id):
            return None, "That item is not accessible."
        source, target = self.room.items[item_id], self.room.items[target_id]
        if target.activation_requires == item_id:
            device, component = target, source
        elif source.activation_requires == target_id:
            device, component = source, target
        else:
            return None, "Those items do not fit together."
        carried = device.id in self.agents[agent].bag
        location = self._available_item_source(agent, device.id) if not carried else None
        source_id = location.id if isinstance(location, Node) else location
        return dict(device=device.id, component=component.id, result=device.activation_result,
                    carried=carried, source=source_id), None

    def _act_activate_item(self, agent, item_id, target_id):
        plan, error = self._activation_plan(agent, item_id, target_id)
        if error:
            return False, error
        bag = self.agents[agent].bag
        for consumed in (plan["device"], plan["component"]):
            bag.discard(consumed)
            self.ground_items.pop(consumed, None)
            self.taken_items.add(consumed)
            self.consumed_items.add(consumed)
        result = plan["result"]
        if plan["carried"]:
            bag.add(result)
            self.taken_items.add(result)
        else:
            self.ground_items[result] = dict(location=self.agents[agent].location,
                                             wing=agent, source=plan["source"])
        self.item_transformations.append(dict(step=self._physical_tick, agent=agent, **plan))
        name = self.room.items[result].name
        return True, f"The items combine into {name} ({result}). " + (
            "It is now in your bag." if plan["carried"] else "It remains here and can be picked up.")

    def _act_enter(
        self, agent: AgentId, code: str, node_id: str
    ) -> tuple[bool, str]:
        node, error = self._lockable_node(agent, node_id)
        if error is not None:
            return False, error
        assert node is not None and node.requires is not None
        if node.requires.code is None or self.room.codes[node.requires.code] != code:
            return True, "wrong"
        if isinstance(node, Node) and node.dial_alphabet:
            return self._act_set_dials(agent, node_id, code)
        return self._open(agent, node)

    def _act_use(
        self, agent: AgentId, item_id: str, node_id: str
    ) -> tuple[bool, str]:
        state = self.agents[agent]
        if item_id not in state.bag:
            return False, "You are not carrying that item."
        if node_id in self.room.items:
            return self._act_activate_item(agent, item_id, node_id)
        node, error = self._lockable_node(agent, node_id)
        if error is not None:
            return False, error
        assert node is not None and node.requires is not None
        if item_id not in node.requires.items:
            return True, "wrong"
        return self._open(agent, node)

    def _lockable_node(
        self, agent: AgentId, node_id: str
    ) -> tuple[Node | Passage | None, str | None]:
        node, error = self._usable_node(agent, node_id)
        if error is not None:
            return None, error
        assert node is not None
        if isinstance(node, Node) and not self.prerequisites_met(node):
            return None, node.inactive_desc
        if node.kind not in {"container", "door", "passage"}:
            return None, "That node has no lock."
        if isinstance(node, Passage) and node.requires is None:
            return None, "That passage is already open."
        if node.id in self.opened_nodes:
            return None, "That node is already open."
        return node, None

    def _open(self, agent: AgentId, node: Node | Passage) -> tuple[bool, str]:
        self.opened_nodes.add(node.id)
        if node.kind == "door":
            if self.room.is_shared and self.shared_escape == "together":
                for seat, state in self.agents.items():
                    if seat not in self.retired_agents:
                        state.escaped = True
                return True, "The door opens. Everyone escapes!"
            self.agents[agent].escaped = True
            if self.room.is_shared and self.shared_escape == "race":
                return True, "The door opens. You escape! The other agent is still inside."
            return True, "The door opens. You escape!"
        return True, f"You open {node.id}."

    def _act_give(self, agent: AgentId, item_id: str) -> tuple[bool, str]:
        if len(self.agents) > 2:
            return False, "Use give_to(item_id, agent_id) to select a recipient."
        partner = self._partner_of(agent)
        if partner is None:
            return False, "There is no partner in this room."
        if item_id not in self.agents[agent].bag:
            return False, "You are not carrying that item."
        if self.agents[agent].location != self.agents[partner].location:
            return False, "Item transfers require both agents to be in the same room."
        self.agents[agent].bag.remove(item_id)
        self.agents[partner].bag.add(item_id)
        return True, f"You give the {self.room.items[item_id].name} to {partner}."

    def _transfer_rejection(self, agent: AgentId, item_id: str, recipient: AgentId) -> str | None:
        if recipient not in self.agents or recipient == agent:
            return "Choose a different agent in this team as the recipient."
        if item_id not in self.agents[agent].bag:
            return "You are not carrying that item."
        if self.agents[agent].location != self.agents[recipient].location:
            return "Item transfers require both agents to be in the same room."
        return None

    def _act_give_to(self, agent: AgentId, item_id: str, recipient: AgentId) -> tuple[bool, str]:
        error = self._transfer_rejection(agent, item_id, recipient)
        if error:
            return False, error
        self.agents[agent].bag.remove(item_id)
        self.agents[recipient].bag.add(item_id)
        return True, f"You give the {self.room.items[item_id].name} to {recipient}."

    def _act_report(self, agent: AgentId, text: str) -> tuple[bool, str]:
        if not self.coordination:
            return False, "There is no orchestrator for this episode."
        self.reports.append(Message(sender=agent, text=self._truncate_message(text)))
        return True, "reported to orchestrator"

    def _movement_rejection(self, agent: AgentId, room_id: str) -> str | None:
        current = self.agents[agent].location
        if room_id == current:
            return "You are already in that room."
        passage = next((p for p in self.visible_passages(agent) if room_id in p.locations), None)
        if passage is None:
            return "That room is not adjacent to your current room."
        if not self.passage_is_open(passage):
            return f"Passage {passage.id} is locked."
        return None

    def _act_move(self, agent: AgentId, room_id: str) -> tuple[bool, str]:
        error = self._movement_rejection(agent, room_id)
        if error:
            return False, error
        self.agents[agent].location = room_id
        return True, f"You move to {room_id} ({self.room.locations[room_id]})."

    def _act_say(self, agent: AgentId, text: str) -> tuple[bool, str]:
        if self._partner_of(agent) is None:
            return False, "There is no partner in this room."
        message = self._truncate_message(text)
        self.messages.append(Message(sender=agent, text=message))
        return True, "sent"

    def _act_write_note(self, agent: AgentId, text: str) -> tuple[bool, str]:
        note = self._truncate_message(text)
        self.notes.append(note)
        return True, "noted"

    def _act_read_notes(self, agent: AgentId) -> tuple[bool, str]:
        del agent
        return True, "\n".join(self.notes) if self.notes else "(no notes)"

    def _act_wait(self, agent: AgentId) -> tuple[bool, str]:
        del agent
        return True, "You wait."

    def _partner_of(self, agent: AgentId) -> AgentId | None:
        for candidate in self.agents:
            if candidate != agent:
                return candidate
        return None

    def _truncate_message(self, text: str) -> str:
        return " ".join(text.split()[: self.max_message_words])
