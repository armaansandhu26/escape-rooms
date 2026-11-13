"""Token-level records collected during a GRPO episode."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class GenerationTrace:
    role: str
    prompt_token_ids: list[int]
    completion_token_ids: list[int]
    old_logprobs: list[float]
    text: str = ""
    temperature: float = 1.0


@dataclass
class EpisodeRollout:
    traces: list[GenerationTrace]
    reward: float
    success: bool
    steps: int
    reason: str
    metadata: dict = field(default_factory=dict)
