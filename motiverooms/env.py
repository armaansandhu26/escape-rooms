"""Gym-style wrapper around the joint-step room engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from motiverooms.engine import ActionOutcome, RoomEngine, SharedEscapeMode
from motiverooms.render import render_observation
from motiverooms.rewards import DEFAULT_BINARY_STEP_PENALTY, MODES, terminal_rewards
from motiverooms.schema import AgentId, Room, load_room


@dataclass
class MotiveRoomsEnv:
    """One multi-agent room episode with simultaneous ``step_joint`` ticks."""

    room: Room
    turn_budget: int = 14
    framing: str = "collaborative"  # Compatibility metadata; prompts belong to policies.
    round_number: int = 1
    total_rounds: int = 1
    mode: str = "collaborative"
    binary_step_penalty: float = DEFAULT_BINARY_STEP_PENALTY
    shared_escape: SharedEscapeMode = "together"
    partner_actions: str = "private"
    partner_awareness: str = "explicit"
    observation_version: str = "v3"
    communication: str = "enabled"
    coordination: bool = False
    worker_broadcast: bool = True
    collaboration: bool = False
    engine: RoomEngine = field(init=False)
    env_step: int = field(init=False, default=0)

    @classmethod
    def from_yaml(cls, path: str | Path, **kwargs: object) -> MotiveRoomsEnv:
        return cls(room=load_room(path), **kwargs)  # type: ignore[arg-type]

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"Unknown reward mode: {self.mode}")
        if self.shared_escape not in {"together", "race"}:
            raise ValueError(f"Unknown shared escape rule: {self.shared_escape}")
        if self.partner_actions not in {"private", "public"}:
            raise ValueError(f"Unknown partner action visibility: {self.partner_actions}")
        if self.partner_awareness not in {"explicit", "hidden"}:
            raise ValueError(f"Unknown partner awareness: {self.partner_awareness}")
        if self.partner_awareness == "hidden" and self.partner_actions != "private":
            raise ValueError("Hidden partner awareness requires private partner actions")
        if self.partner_awareness == "hidden" and self.communication == "enabled" and self.worker_broadcast:
            raise ValueError("Hidden partner awareness with communication requires worker_broadcast=False")
        if self.communication not in {"enabled", "disabled"}:
            raise ValueError(f"Unknown communication mode: {self.communication}")
        if self.communication == "disabled" and self.partner_actions != "private":
            raise ValueError("Disabled communication requires private partner actions")
        if self.coordination and self.communication == "disabled":
            raise ValueError("Orchestration requires enabled communication; use a fixed team for communication-off controls")
        if self.collaboration and (not self.coordination or self.communication != "enabled"
                                   or self.worker_broadcast or self.partner_actions != "private"):
            raise ValueError("Collaboration requires coordination, enabled communication, no broadcast and private actions")
        if self.observation_version not in {"v1", "v2", "v3"}:
            raise ValueError(f"Unknown observation version: {self.observation_version}")
        if type(self.binary_step_penalty) not in {int, float} or self.binary_step_penalty < 0:
            raise ValueError("binary_step_penalty must be a nonnegative number")
        self.reset()

    def reset(self) -> dict[AgentId, str]:
        self.engine = RoomEngine(
            self.room,
            turn_budget=self.turn_budget,
            shared_escape=self.shared_escape,
            communication=self.communication,
            coordination=self.coordination,
            worker_broadcast=self.worker_broadcast,
        )
        self.env_step = 0
        return self.observe_all()

    @property
    def agent_ids(self) -> tuple[AgentId, ...]:
        return tuple(self.room.wings)

    @property
    def object_affordances(self) -> tuple[str, ...]:
        return tuple(name for name, enabled in (
            ("write_on", any(n.writing_capacity for n in self.room.nodes)),
            ("set_dials", any(n.dial_alphabet for n in self.room.nodes)),
        ) if enabled)

    def active_agents(self) -> tuple[AgentId, ...]:
        return tuple(
            agent
            for agent in self.agent_ids
            if not self.engine.agents[agent].escaped
            and self.engine.agents[agent].turns_left > 0
        )

    @property
    def round_over(self) -> bool:
        # The controller may replace its last retired worker before the horizon.
        if (self.collaboration and self.engine.retired_agents
                and set(self.agent_ids) == self.engine.retired_agents
                and self.env_step < self.turn_budget):
            return False
        if (
            self.room.is_shared
            and self.engine.shared_escape == "race"
            and any(state.escaped for state in self.engine.agents.values())
        ):
            return True
        return not self.active_agents()

    def observe(self, agent: AgentId) -> str:
        observation = render_observation(
            self.engine,
            agent,
            round_number=self.round_number,
            total_rounds=self.total_rounds,
            partner_actions=self.partner_actions,
            partner_awareness=self.partner_awareness,
            observation_version=self.observation_version,
        )
        if self.communication == "disabled":
            if self.partner_awareness == "hidden":
                observation += "\nOnly physical room interactions are available."
            else:
                observation = observation.replace(
                    "Clue readings and partner actions are private; messages and shared notes can convey codes.",
                    "Clue readings and partner actions are private. Communication and item transfers are disabled.",
                )
                observation += "\nCommunication is disabled: say, write_note, read_notes and give are unavailable."
        if self.collaboration:
            observation += "\nContact only /root with send_message; collaboration calls do not spend room turns."
        elif not self.worker_broadcast:
            observation = observation.replace(
                "Clue readings and partner actions are private; messages and shared notes can convey codes.",
                "Clue readings and partner actions are private. Worker broadcast is unavailable.",
            )
            observation += "\nWorker broadcast is unavailable. Use report(message) to contact the orchestrator."
        return observation

    def observe_all(self) -> dict[AgentId, str]:
        return {agent: self.observe(agent) for agent in self.active_agents()}

    def step_joint(self, actions: dict[AgentId, str]) -> dict[AgentId, ActionOutcome]:
        if self.round_over:
            raise ValueError("The round is over")
        outcomes = self.engine.step_joint(actions, participants=tuple(actions) if self.collaboration else None)
        self.env_step += 1
        return outcomes

    def rewards(self) -> dict[AgentId, float]:
        """Terminal scores only; framing never changes this transform."""
        if not self.round_over:
            raise ValueError("Rewards are available only at round end")
        return terminal_rewards(
            self.engine,
            self.mode,
            turn_budget=self.turn_budget,
            step_penalty=self.binary_step_penalty,
        )
