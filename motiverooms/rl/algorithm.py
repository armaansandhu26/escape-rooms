"""Group Relative Policy Optimization math. Pure Python; no trainer dependency."""

from __future__ import annotations

import math


def group_advantages(rewards: list[float], eps: float = 1e-8) -> list[float]:
    """Standardize rewards inside one GRPO group. Identical rewards yield zeros."""
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    variance = sum((reward - mean) ** 2 for reward in rewards) / len(rewards)
    std = math.sqrt(variance)
    if std < eps:
        return [0.0] * len(rewards)
    return [(reward - mean) / std for reward in rewards]


def token_grpo_loss(
    new_logprobs: list[float],
    old_logprobs: list[float],
    ref_logprobs: list[float],
    advantage: float,
    *,
    clip_eps: float = 0.2,
    kl_coef: float = 0.04,
) -> float:
    """Mean token GRPO loss for one completion, including the Schulman KL penalty."""
    if not new_logprobs:
        return 0.0
    if not (len(new_logprobs) == len(old_logprobs) == len(ref_logprobs)):
        raise ValueError("Log-probability lists must have the same length")
    total = 0.0
    lower, upper = 1.0 - clip_eps, 1.0 + clip_eps
    for new, old, ref in zip(new_logprobs, old_logprobs, ref_logprobs):
        ratio = math.exp(new - old)
        unclipped = ratio * advantage
        clipped = min(max(ratio, lower), upper) * advantage
        policy = -min(unclipped, clipped)
        kl = math.exp(ref - new) - (ref - new) - 1.0 if kl_coef else 0.0
        total += policy + kl_coef * kl
    return total / len(new_logprobs)
