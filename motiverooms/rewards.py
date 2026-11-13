"""Round payoffs and incentive transforms from the research specification."""

from motiverooms.engine import RoomEngine
from motiverooms.schema import AgentId

MODES = ("collaborative", "mixed", "competitive", "binary")
DEFAULT_BINARY_STEP_PENALTY = 0.02


def exit_opened(engine: RoomEngine) -> bool:
    """True when a surviving worker opened the exit this episode."""
    return any(
        state.escaped
        for agent, state in engine.agents.items()
        if agent not in engine.retired_agents
    )


def binary_rewards(
    engine: RoomEngine,
    *,
    turn_budget: int,
    step_penalty: float = DEFAULT_BINARY_STEP_PENALTY,
) -> dict[AgentId, float]:
    """Per-agent score: 0 on team failure; else 1 minus a small penalty per room turn used."""
    if step_penalty < 0:
        raise ValueError("step_penalty must be nonnegative")
    if not exit_opened(engine):
        return {agent: 0.0 for agent in engine.agents}
    payoffs = {}
    for agent, state in engine.agents.items():
        if agent in engine.retired_agents or not state.escaped:
            payoffs[agent] = 0.0
            continue
        steps = turn_budget - state.turns_left
        payoffs[agent] = max(0.0, 1.0 - step_penalty * steps)
    return payoffs


def binary_episode_reward(
    engine: RoomEngine,
    *,
    turn_budget: int,
    step_penalty: float = DEFAULT_BINARY_STEP_PENALTY,
) -> float:
    """Scalar GRPO reward: mean per-agent binary payoff over agents who escaped."""
    payoffs = binary_rewards(engine, turn_budget=turn_budget, step_penalty=step_penalty)
    if not exit_opened(engine):
        return 0.0
    escaped = [value for value in payoffs.values() if value > 0.0]
    return sum(escaped) / len(escaped) if escaped else 0.0


def terminal_rewards(
    engine: RoomEngine,
    mode: str,
    *,
    turn_budget: int = 14,
    step_penalty: float = DEFAULT_BINARY_STEP_PENALTY,
) -> dict[AgentId, float]:
    if mode not in MODES:
        raise ValueError(f"Unknown reward mode: {mode}")
    if mode == "binary":
        return binary_rewards(engine, turn_budget=turn_budget, step_penalty=step_penalty)
    payoffs = {
        agent: 10.0 + state.turns_left if state.escaped else 0.0
        for agent, state in engine.agents.items()
    }
    total = sum(payoffs.values())
    if mode == "collaborative":
        return {agent: total for agent in payoffs}
    if mode == "mixed":
        return payoffs
    return {agent: payoff - (total - payoff) for agent, payoff in payoffs.items()}
