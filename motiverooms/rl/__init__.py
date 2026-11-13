"""Optional GRPO training helpers. Importing this package does not require torch."""

from motiverooms.rl.algorithm import group_advantages, token_grpo_loss
from motiverooms.rl.traces import EpisodeRollout, GenerationTrace

__all__ = [
    "EpisodeRollout",
    "GenerationTrace",
    "group_advantages",
    "token_grpo_loss",
]
