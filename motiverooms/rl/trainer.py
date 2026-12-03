"""Episode-level GRPO trainer for orchestrated MotiveRooms teams."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import Lock
import math

from motiverooms.exploration_generator import generate_exploration_episode
from motiverooms.llm_policy import LLMAgentPolicy
from motiverooms.orchestration import OrchestratorLimits, run_orchestrated_episode
from motiverooms.rewards import DEFAULT_BINARY_STEP_PENALTY, binary_episode_reward, exit_opened
from motiverooms.rl.algorithm import group_advantages, token_grpo_loss
from motiverooms.rl.client import LanguageModel, ModelCallBudget, RoleClient
from motiverooms.rl.traces import EpisodeRollout, GenerationTrace
from motiverooms.schema import load_room
from motiverooms.telemetry import BudgetExceeded


def log_progress(message: str) -> None:
    """Line-buffered status for long-running GPU rollouts."""
    print(message, flush=True)


@dataclass
class GRPOConfig:
    model_id: str = "Qwen/Qwen3.5-9B"
    mode: str = "binary"
    partner_awareness: str = "hidden"
    shared_escape: str = "together"
    communication: str = "enabled"
    worker_broadcast: bool = False
    observation_version: str = "v3"
    room_source: str = "exploration"
    exploration_version: int = 6
    num_rooms: int = 3
    writing_station: bool = False
    turn_budget: int | None = None
    max_steps: int | None = None
    max_model_calls: int | None = None
    min_subagents: int = 2
    max_subagents: int | None = 2
    worker_lifecycle: str = "fixed_initial"
    initial_workers: int | None = 2
    group_size: int = 4
    learning_rate: float = 1e-5
    kl_coef: float = 0.04
    clip_eps: float = 0.2
    max_grad_norm: float = 1.0
    max_new_tokens: int = 256
    temperature: float = 0.8
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    load_in_4bit: bool = False
    seeds: tuple[int, ...] = (42, 57, 91)
    seed_strategy: str = "cycle"
    train_seed_start: int = 1000000
    eval_seeds: tuple[int, ...] = (1042, 1057, 1091)
    eval_interval: int = 0
    eval_repeats: int = 1
    sampling_seed: int = 42
    rollout_sampling_seeds: tuple[int, ...] = ()
    steps: int = 20
    output: str = "runs/grpo_qwen"
    save_episode_logs: bool = False
    structured_puzzle_state: bool = False
    room: str | None = None
    binary_step_penalty: float = DEFAULT_BINARY_STEP_PENALTY
    log_completion_chars: int = 0
    save_episode_transcripts: bool = False
    scripted_team_spawn: bool = False
    structured_summary: bool = False

    def validate(self) -> None:
        """Check run settings before any model weights are downloaded."""
        for name in ("steps", "num_rooms", "max_new_tokens", "lora_rank", "lora_alpha", "eval_repeats"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.group_size) is not int or self.group_size < 2:
            raise ValueError("group_size must be an integer >= 2")
        for name in ("max_steps", "turn_budget", "max_model_calls"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{name} must be a positive integer or null")
        for name in ("learning_rate", "temperature", "max_grad_norm"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("kl_coef", "binary_step_penalty"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not isinstance(self.clip_eps, (int, float)) or isinstance(self.clip_eps, bool) or not 0 <= self.clip_eps < 1:
            raise ValueError("clip_eps must be in [0, 1)")
        if self.lora_dropout != 0:
            raise ValueError("lora_dropout must be zero for consistent policy scoring")
        for name in ("load_in_4bit", "worker_broadcast", "writing_station", "save_episode_logs",
                     "structured_puzzle_state", "save_episode_transcripts", "scripted_team_spawn",
                     "structured_summary"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        if type(self.log_completion_chars) is not int or self.log_completion_chars < 0:
            raise ValueError("log_completion_chars must be a nonnegative integer")
        if self.mode != "binary" or self.room_source != "exploration":
            raise ValueError("This trainer supports mode=binary and room_source=exploration")
        if type(self.exploration_version) is not int or self.exploration_version not in (1, 2, 3, 4, 5, 6):
            raise ValueError("exploration_version must be one of 1, 2, 3, 4, 5, 6")
        if self.max_subagents is None and self.worker_lifecycle != "dynamic":
            raise ValueError("max_subagents=null requires worker_lifecycle=dynamic")
        self.orchestrator_limits()
        if self.worker_lifecycle not in {"bounded", "fixed_initial", "dynamic"}:
            raise ValueError("Unknown worker_lifecycle")
        if self.initial_workers is not None:
            if self.worker_lifecycle != "fixed_initial":
                raise ValueError("initial_workers requires worker_lifecycle=fixed_initial")
            if type(self.initial_workers) is not int or not self.min_subagents <= self.initial_workers <= self.max_subagents:
                raise ValueError("initial_workers must be between min_subagents and max_subagents")
        for name, choices in (("partner_awareness", {"hidden", "explicit"}),
                              ("shared_escape", {"together", "race"}),
                              ("communication", {"enabled", "disabled"}),
                              ("observation_version", {"v1", "v2", "v3"})):
            if getattr(self, name) not in choices:
                raise ValueError(f"{name} must be one of {sorted(choices)}")
        if type(self.sampling_seed) is not int or not 0 <= self.sampling_seed < 2**63 - 1:
            raise ValueError("sampling_seed must be a nonnegative integer below 2**63 - 1")
        if not isinstance(self.rollout_sampling_seeds, (list, tuple)) or any(
            type(seed) is not int or not 0 <= seed < 2**63 - 1 for seed in self.rollout_sampling_seeds
        ):
            raise ValueError("rollout_sampling_seeds must be a sequence of nonnegative integers below 2**63 - 1")
        if self.rollout_sampling_seeds and len(self.rollout_sampling_seeds) != self.group_size:
            raise ValueError("rollout_sampling_seeds must have one seed per rollout in a group")
        for name in ("seeds", "eval_seeds"):
            values = getattr(self, name)
            if not isinstance(values, (list, tuple)) or any(type(v) is not int for v in values):
                raise ValueError(f"{name} must be a sequence of integers")
        if not self.seeds:
            raise ValueError("Training seeds must be nonempty")
        if self.seed_strategy not in {"cycle", "fresh"}:
            raise ValueError("seed_strategy must be cycle or fresh")
        if type(self.train_seed_start) is not int or self.train_seed_start < 0:
            raise ValueError("train_seed_start must be a nonnegative integer")
        if self.room and self.seed_strategy == "fresh":
            raise ValueError("Fresh seeds require generated rooms; unset room or use seed_strategy=cycle")
        if self.room and self.writing_station:
            raise ValueError("writing_station requires generated rooms; unset room")
        if self.writing_station and (self.exploration_version != 3 or self.num_rooms < 3):
            raise ValueError("writing_station requires exploration_version=3 and num_rooms>=3")
        if type(self.eval_interval) is not int or self.eval_interval < 0:
            raise ValueError("eval_interval must be nonnegative")
        if self.eval_interval and (self.room or not self.eval_seeds or
                                   (self.seed_strategy == "cycle" and set(self.seeds) & set(self.eval_seeds))):
            raise ValueError("Held-out evaluation needs generated rooms and separate nonempty eval_seeds")
        for name in ("model_id", "output"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} must be a nonempty string")

    def orchestrator_limits(self) -> OrchestratorLimits:
        # Dynamic runtime removes the numeric cap; the legacy limits object
        # still needs a finite placeholder for its shared validation contract.
        maximum = self.min_subagents if self.max_subagents is None else self.max_subagents
        return OrchestratorLimits(min_subagents=self.min_subagents, max_subagents=maximum)

    def training_seed(self, step: int) -> int:
        """Deterministic fresh seeds, excluding every reserved evaluation seed."""
        if type(step) is not int or step < 0:
            raise ValueError("step must be a nonnegative integer")
        if self.seed_strategy == "cycle":
            return self.seeds[step % len(self.seeds)]
        seed = self.train_seed_start + step
        for heldout in sorted(set(self.eval_seeds)):
            if self.train_seed_start <= heldout <= seed:
                seed += 1
        return seed


def load_train_config(path: str | Path) -> GRPOConfig:
    import yaml
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ValueError("Training config must be a YAML mapping")
    known = {field.name for field in GRPOConfig.__dataclass_fields__.values()}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"Unknown training config keys: {', '.join(sorted(map(str, unknown)))}")
    return GRPOConfig(**raw)


def episode_success(result: dict) -> bool:
    end = result.get("end") or {}
    agents = (end.get("state") or {}).get("agents") or {}
    if agents:
        return any(state.get("escaped") for state in agents.values())
    return any(value > 0.0 for value in (end.get("rewards") or {}).values())


class GRPOTrainer:
    """Shared-LoRA GRPO: one binary team reward applied to every generated turn."""

    def __init__(self, backend: LanguageModel, config: GRPOConfig | None = None, optimizer=None):
        self.backend = backend
        self.config = config or GRPOConfig()
        self.optimizer = optimizer
        chars = self.config.log_completion_chars
        record = self.config.save_episode_logs
        self.root_client = RoleClient(
            backend, "/root", log_completion_chars=chars, require_tools=True,
            record_requests=record,
        )
        self._room_budgets = {}
        self.completed_groups = 0
        self._evaluation_round = 0
        self._episode_serial = 0

    def worker_client(self, agent: str) -> RoleClient:
        return RoleClient(
            self.backend, agent,
            log_completion_chars=self.config.log_completion_chars,
            require_tools=True,
            budget=self.root_client.budget,
            record_requests=self.config.save_episode_logs,
        )

    def load_room(self, seed: int):
        if self.config.room:
            return load_room(self.config.room)
        from motiverooms.connected_generator import ConnectedRoomsConfig
        episode = generate_exploration_episode(
            seed, ConnectedRoomsConfig(self.config.num_rooms),
            version=self.config.exploration_version,
        )
        if self.config.writing_station:
            from motiverooms.object_affordances import with_writing_station
            episode = with_writing_station(episode)
        self._room_budgets[episode.room.id] = episode.metadata["recommended_turn_budget"]
        return episode.room

    def room_budget(self, room) -> int:
        return self.config.turn_budget or self._room_budgets.get(room.id, 36)

    def rollout(self, room, *, path=None) -> EpisodeRollout:
        from motiverooms.collaboration_runner import CollaborationOrchestrator
        from motiverooms.rl.spawn_client import HybridSpawnClient

        reset = getattr(self.backend, "reset", None)
        if callable(reset):
            reset()
        self.root_client.calls.clear()
        self.root_client.traces.clear()
        config = self.config
        self.root_client.budget = (ModelCallBudget(config.max_model_calls)
                                   if config.max_model_calls is not None else None)
        clients = {}
        remaining_calls = config.max_model_calls
        call_lock = Lock()

        def reserve_completion():
            nonlocal remaining_calls
            with call_lock:
                if remaining_calls == 0:
                    raise BudgetExceeded("Episode model call budget reached")
                remaining_calls -= 1

        before_completion = reserve_completion if remaining_calls is not None else None
        self.root_client.before_completion = before_completion
        root_for_orchestrator = (
            HybridSpawnClient(self.root_client, scripted_team_spawn=config.scripted_team_spawn)
            if config.scripted_team_spawn
            else self.root_client
        )
        if config.scripted_team_spawn:
            root_for_orchestrator.reset()

        def worker_factory(agent, env, assignment=""):
            client = self.worker_client(agent)
            client.before_completion = before_completion
            clients[agent] = client
            return LLMAgentPolicy(
                agent=agent, client=client, framing=config.mode, mode=config.mode,
                shared_room=env.room.is_shared, shared_escape=config.shared_escape,
                partner_actions="private", partner_awareness=config.partner_awareness,
                communication=config.communication, worker_broadcast=config.worker_broadcast,
                action_interface="tools", navigation=bool(room.locations),
                coordination=True, teammates=env.agent_ids, assignment=assignment,
                object_affordances=env.object_affordances, orchestration_protocol="v6",
                history_turns=3, progress_memory=True,
            )

        controller = CollaborationOrchestrator(
            root_for_orchestrator,
            config.orchestrator_limits(),
            worker_lifecycle=config.worker_lifecycle, initial_workers=config.initial_workers,
            structured_puzzle_state=config.structured_puzzle_state,
            structured_summary=config.structured_summary,
        )
        budget = self.room_budget(room)
        log_progress(f"    episode start room={room.id} turn_budget={budget}")
        if path is None and self.config.save_episode_transcripts:
            episode_dir = Path(self.config.output) / "episodes"
            episode_dir.mkdir(parents=True, exist_ok=True)
            path = episode_dir / f"ep_{self._episode_serial:05d}.jsonl"
            self._episode_serial += 1
            log_progress(f"    episode transcript: {path}")
        result = run_orchestrated_episode(
            room, controller, worker_factory, path=path,
            turn_budget=budget, max_steps=config.max_steps,
            mode=config.mode, shared_escape=config.shared_escape,
            partner_actions="private", partner_awareness=config.partner_awareness,
            observation_version=config.observation_version,
            communication=config.communication,
            binary_step_penalty=config.binary_step_penalty,
        )
        traces = list(self.root_client.traces)
        for client in clients.values():
            traces.extend(client.traces)
        self.root_client.traces.clear()
        bound_env = getattr(controller, "env", None)
        engine = getattr(bound_env, "engine", None)
        success = exit_opened(engine) if engine is not None else episode_success(result)
        if engine is not None and bound_env is not None and config.mode == "binary":
            reward = binary_episode_reward(
                engine,
                turn_budget=bound_env.turn_budget,
                step_penalty=config.binary_step_penalty,
            )
        else:
            reward = 1.0 if success else 0.0
        return EpisodeRollout(
            traces=traces, reward=reward, success=success,
            steps=(result.get("end") or {}).get("state", {}).get("env_step", 0),
            reason=(result.get("end") or {}).get("reason", "unknown"),
            metadata=dict(
                          error_type=(result.get("end") or {}).get("error_type"),
                          error_message=(result.get("end") or {}).get("error_message"),
                          rewards=(result.get("end") or {}).get("rewards", {}),
                          physical_objects=(result.get("metrics") or {}).get("physical_objects", {}),
                          object_events=list(engine.object_events) if engine is not None else [],
                          workers_created=len(clients),
                          model_calls=len(traces),
                          calls_by_role={role: sum(t.role == role for t in traces)
                                         for role in sorted({t.role for t in traces})},
                          **({"puzzle_board": controller.puzzle_board.view()}
                             if controller.puzzle_board is not None else {})),
        )

    def group_rollouts(self, room) -> list[EpisodeRollout]:
        rollouts: list[EpisodeRollout] = []
        total = self.config.group_size
        step_index = self.completed_groups + 1
        for index in range(total):
            log_progress(f"  rollout {index + 1}/{total}: collecting episode")
            item = self._logged_rollout(
                room,
                Path("episodes") / "train" / f"step_{step_index:05d}" / f"rollout_{index:03d}.jsonl",
            )
            log_progress(
                f"  rollout {index + 1}/{total}: done reward={item.reward:.3f} "
                f"success={item.success} env_steps={item.steps} traces={len(item.traces)} "
                f"reason={item.reason}"
            )
            rollouts.append(item)
        self.completed_groups += 1
        return rollouts

    def _logged_rollout(self, room, relative_path):
        if not self.config.save_episode_logs:
            return self.rollout(room)
        item = self.rollout(room, path=Path(self.config.output) / relative_path)
        item.metadata["episode_log"] = relative_path.as_posix()
        return item

    def evaluate(self) -> dict:
        """Evaluate fresh episodes on separate puzzle seeds without an update."""
        if self.config.room:
            raise ValueError("Held-out seed evaluation requires generated rooms (room must be unset)")
        if not self.config.eval_seeds or (self.config.seed_strategy == "cycle" and
                                          set(self.config.eval_seeds) & set(self.config.seeds)):
            raise ValueError("eval_seeds must be nonempty and disjoint from training seeds")
        records = []
        rollouts = []
        evaluation_round = self._evaluation_round
        self._evaluation_round += 1
        for seed in self.config.eval_seeds:
            for repeat in range(self.config.eval_repeats):
                log_progress(
                    f"  eval seed={seed} repeat={repeat + 1}/{self.config.eval_repeats}"
                )
                item = self._logged_rollout(
                    self.load_room(seed), Path("episodes") / "eval" /
                    f"round_{evaluation_round:03d}_step_{self.completed_groups:05d}" /
                    f"room_{seed}" / f"rollout_{repeat:03d}.jsonl",
                )
                rollouts.append(item)
                records.append(dict(seed=seed, repeat=repeat, reward=item.reward,
                                    success=item.success, steps=item.steps, reason=item.reason,
                                    **item.metadata))
        return dict(
            seeds=list(self.config.eval_seeds),
            mean_reward=sum(item.reward for item in rollouts) / len(rollouts),
            success_rate=sum(item.success for item in rollouts) / len(rollouts),
            reasons=[item.reason for item in rollouts],
            episodes=records,
        )

    def train_step(self, room) -> dict:
        if self.config.group_size < 2:
            raise ValueError("GRPO training requires group_size >= 2")
        if not math.isfinite(self.config.max_grad_norm) or self.config.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be finite and positive")
        if not math.isfinite(self.config.kl_coef) or self.config.kl_coef < 0:
            raise ValueError("kl_coef must be finite and nonnegative")
        if not 0 <= self.config.clip_eps < 1:
            raise ValueError("clip_eps must be in [0, 1)")
        log_progress(f"  train: group rollouts (size={self.config.group_size})")
        rollouts = self.group_rollouts(room)
        if not rollouts:
            raise ValueError("GRPO requires a nonempty rollout group")
        errored = [
            dict(
                index=i,
                reason=item.reason,
                error_type=item.metadata.get("error_type"),
                error_message=item.metadata.get("error_message"),
                episode_log=item.metadata.get("episode_log"),
            )
            for i, item in enumerate(rollouts)
            if item.reason in {"policy_error", "api_error"}
        ]
        if errored:
            detail = errored[0].get("error_message") or errored[0].get("error_type")
            raise RuntimeError(
                f"Training group rejected before optimization: {len(errored)} errored rollout(s): {errored}"
                + (f"; first error: {detail}" if detail else "")
            )
        if not all(math.isfinite(item.reward) for item in rollouts):
            raise ValueError("Episode rewards must be finite")
        advantages = group_advantages([item.reward for item in rollouts])
        reward_mean = sum(item.reward for item in rollouts) / len(rollouts)
        trace_count = sum(len(item.traces) for item in rollouts)
        log_progress(f"  train: backprop {trace_count} completions")
        mean_loss = 0.0
        did_backward = False
        grad_norm = None
        if self.optimizer is not None:
            self.optimizer.zero_grad(set_to_none=True)
        for rollout, advantage in zip(rollouts, advantages):
            # Give each episode equal weight, then average its generated tokens.
            # Backward immediately so only one completion's graph is live.
            tokens = sum(len(trace.completion_token_ids) for trace in rollout.traces)
            for trace in rollout.traces:
                if not trace.completion_token_ids:
                    continue
                if advantage == 0 and self.config.kl_coef == 0:
                    continue
                weight = len(trace.completion_token_ids) / (max(tokens, 1) * len(rollouts))
                piece = self._trace_loss(trace, advantage)
                value = float(piece.detach().cpu()) if _is_tensor(piece) else float(piece)
                if not math.isfinite(value):
                    raise FloatingPointError("Nonfinite GRPO loss; optimizer step cancelled")
                mean_loss += value * weight
                if self.optimizer is not None and (advantage != 0 or self.config.kl_coef > 0):
                    if not _is_tensor(piece) or not piece.requires_grad:
                        raise RuntimeError("Training requires differentiable policy log-probabilities")
                    (piece * weight).backward()
                    did_backward = True
                del piece
        if did_backward:
            import torch
            parameters = [p for group in self.optimizer.param_groups for p in group["params"]
                          if p.grad is not None]
            grad_norm = float(torch.nn.utils.clip_grad_norm_(
                parameters, self.config.max_grad_norm, error_if_nonfinite=True,
            ))
            self.optimizer.step()
        log_progress(
            "  train: optimizer step done"
            if did_backward
            else "  train: skipped optimizer (no gradients)"
        )
        return dict(
            loss=mean_loss,
            rewards=[item.reward for item in rollouts],
            advantages=advantages,
            success_rate=sum(item.success for item in rollouts) / len(rollouts),
            traces=sum(len(item.traces) for item in rollouts),
            reasons=[item.reason for item in rollouts],
            optimizer_step=did_backward,
            grad_norm=grad_norm,
            reward_std=math.sqrt(sum((r.reward - reward_mean) ** 2
                                     for r in rollouts) / len(rollouts)),
            completion_tokens=sum(len(t.completion_token_ids) for r in rollouts for t in r.traces),
            mixed_success_group=any(r.success for r in rollouts) and not all(r.success for r in rollouts),
            task_signal=any(a != 0 for a in advantages),
            model_calls=[r.metadata.get("model_calls", len(r.traces)) for r in rollouts],
            workers_created=[r.metadata.get("workers_created") for r in rollouts],
            episodes=[dict(reward=r.reward, success=r.success, reason=r.reason,
                           steps=r.steps, **r.metadata) for r in rollouts],
            calls_by_role={role: sum(t.role == role for r in rollouts for t in r.traces)
                           for role in sorted({t.role for r in rollouts for t in r.traces})},
        )

    def _trace_loss(self, trace: GenerationTrace, advantage: float):
        new = self.backend.completion_logprobs(trace, reference=False)
        ref = (self.backend.completion_logprobs(trace, reference=True)
               if self.config.kl_coef else trace.old_logprobs)
        if _is_tensor(new):
            import torch
            old = torch.tensor(trace.old_logprobs, device=new.device, dtype=new.dtype)
            if not _is_tensor(ref):
                ref = torch.tensor(ref, device=new.device, dtype=new.dtype)
            else:
                ref = ref.detach()
            return _torch_grpo_loss(new, old.detach(), ref, advantage,
                                    clip_eps=self.config.clip_eps, kl_coef=self.config.kl_coef)
        if _is_tensor(ref):
            ref = ref.detach().cpu().tolist()
        return token_grpo_loss(
            new, trace.old_logprobs, ref, advantage,
            clip_eps=self.config.clip_eps, kl_coef=self.config.kl_coef,
        )


def _is_tensor(value) -> bool:
    return hasattr(value, "backward") and hasattr(value, "detach")


def _torch_grpo_loss(new, old, ref, advantage, *, clip_eps, kl_coef):
    import torch
    if new.ndim != 1 or new.shape != old.shape or new.shape != ref.shape or new.numel() == 0:
        raise ValueError("Expected matching nonempty token log-probability vectors")
    ratio = torch.exp(new - old)
    unclipped = ratio * advantage
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantage
    policy = -torch.minimum(unclipped, clipped)
    if kl_coef == 0:
        return policy.mean()
    kl = torch.exp(ref - new) - (ref - new) - 1.0
    return (policy + kl_coef * kl).mean()
