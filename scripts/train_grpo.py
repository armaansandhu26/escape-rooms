#!/usr/bin/env python3
"""Train a shared LoRA on Qwen 3.5 9B with multi-agent GRPO.

Workers start unaware of each other. The orchestrator sees the roster.
Successful episodes receive a team reward with a small turn penalty; failures score 0.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from dataclasses import asdict
import json
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from motiverooms.rl.client import ScriptedLanguageModel
from motiverooms.rl.trainer import GRPOConfig, GRPOTrainer, load_train_config
from motiverooms.tool_calls import ToolResponse


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/train_grpo_qwen.yaml")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--group-size", type=int)
    parser.add_argument("--resume", type=Path,
                        help="Resume a training checkpoint into a fresh output; --steps is the total target.")
    parser.add_argument("--seed", type=int, help="Use one fixed training seed (sets seed_strategy=cycle).")
    parser.add_argument("--dry-run", action="store_true", help="Print the resolved config and exit.")
    parser.add_argument("--preflight", action="store_true",
                        help="Validate config and check CUDA/training dependencies without loading weights.")
    parser.add_argument("--smoke", action="store_true",
                        help="One CPU group with scripted tool responses; no model weights.")
    parser.add_argument("--eval-only", action="store_true",
                        help="Evaluate the initial policy only; no optimizer, training or adapter saves.")
    parser.add_argument("--no-puzzle-board", action="store_true",
                        help="Disable structured puzzle state for a matched control evaluation.")
    return parser.parse_args(argv)


def smoke_backend():
    spawn = ToolResponse((dict(
        type="function_call", name="spawn_agent", call_id="spawn",
        arguments=json.dumps(dict(task_name="scout", message="Search the starting room.", fork_turns="none")),
    ),))
    spawn_two = ToolResponse((dict(
        type="function_call", name="spawn_agent", call_id="spawn2",
        arguments=json.dumps(dict(task_name="helper", message="Search another room.", fork_turns="none")),
    ),))
    wait = ToolResponse((dict(
        type="function_call", name="wait_agent", call_id="wait",
        arguments=json.dumps(dict(timeout_ms=1)),
    ),))
    inspect = ToolResponse((dict(
        type="function_call", name="inspect", call_id="inspect",
        arguments=json.dumps(dict(node_id="desk")),
    ),))
    responses = [spawn, spawn_two, wait]
    responses.extend([inspect, wait] * 40)
    return ScriptedLanguageModel(responses)


def main(argv=None) -> int:
    args = parse_args(argv)
    config = load_train_config(args.config)
    if args.no_puzzle_board:
        config.structured_puzzle_state = False
    if args.output:
        config.output = str(args.output)
    if args.steps is not None:
        config.steps = args.steps
    if args.group_size is not None:
        config.group_size = args.group_size
    if args.seed is not None:
        config.seeds = (args.seed,)
        config.seed_strategy = "cycle"
    config.validate()
    if args.eval_only and (args.resume or args.smoke or not config.eval_seeds or config.room):
        raise ValueError("--eval-only requires generated eval rooms and cannot combine with --resume or --smoke")
    print("GRPO / LoRA training")
    print(f"  model: {config.model_id}")
    print("  weights: one shared base + one shared LoRA for /root and all workers")
    print(f"  shared model-call cap per episode: {config.max_model_calls}")
    print(f"  reward: {config.mode} (0 on failure; else 1 - {config.binary_step_penalty} * room turns)")
    print(f"  worker awareness: {config.partner_awareness}")
    print(f"  team: {config.worker_lifecycle} | initial={config.initial_workers} "
          f"min={config.min_subagents} max={config.max_subagents}")
    print(f"  group_size: {config.group_size} | steps: {config.steps}")
    print(f"  LoRA rank={config.lora_rank} alpha={config.lora_alpha}")
    if args.dry_run:
        print(json.dumps(asdict(config), indent=2))
        return 0
    if args.preflight:
        from motiverooms.rl.preflight import training_preflight
        report = training_preflight(load_in_4bit=config.load_in_4bit)
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else 1
    if args.smoke:
        if args.resume:
            raise ValueError("--resume cannot be combined with --smoke")
        config.group_size = min(config.group_size, 2)
        config.max_steps = 2
        config.writing_station = False
        config.save_episode_logs = False
        config.room = str(ROOT / "rooms/examples/shared_mat.yaml")
        trainer = GRPOTrainer(smoke_backend(), config)
        room = trainer.load_room(config.seeds[0])
        metrics = trainer.train_step(room)
        print(f"  smoke loss={metrics['loss']:.4f} rewards={metrics['rewards']} traces={metrics['traces']}")
        return 0

    output = Path(config.output)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory is not empty: {output}. Choose a new --output for each run.")

    from motiverooms.rl.qwen import QwenLoRAModel, QwenLoRASettings, TrainExtraError
    import random
    try:
        try:
            import torch
        except ImportError as error:
            raise TrainExtraError("Install training support: pip install -e '.[train]'") from error
        random.seed(config.sampling_seed)
        torch.manual_seed(config.sampling_seed)
        from motiverooms.rl.checkpoint import read_checkpoint, restore_checkpoint, save_checkpoint
        resumed = read_checkpoint(args.resume, config) if args.resume else None
        model = QwenLoRAModel(QwenLoRASettings(
            model_id=config.model_id, lora_rank=config.lora_rank, lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout, max_new_tokens=config.max_new_tokens,
            temperature=config.temperature, load_in_4bit=config.load_in_4bit,
        ))
    except TrainExtraError as error:
        print(error, file=sys.stderr)
        return 1
    optimizer = None if args.eval_only else torch.optim.AdamW(model.trainable_parameters(), lr=config.learning_rate)
    start_step = 0
    if resumed is not None:
        restore_checkpoint(resumed, model, optimizer)
        start_step = resumed["next_step"]
        print(f"  resumed {start_step} completed steps; continuing to {config.steps}", flush=True)
    trainer = GRPOTrainer(model, config, optimizer=optimizer)
    trainer.completed_groups = start_step
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")
    from importlib import metadata
    import platform
    versions = {}
    for name in ("torch", "transformers", "peft", "accelerate", "bitsandbytes"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    runtime = dict(python=sys.version, platform=platform.platform(), cuda=torch.version.cuda,
                   eval_only=args.eval_only,
                   packages=versions, policy_sharing="one_base_one_lora_all_roles",
                   resumed_from=str(args.resume.resolve()) if args.resume else None,
                   completed_steps_at_start=start_step)
    (output / "runtime.json").write_text(json.dumps(runtime, indent=2) + "\n")

    def evaluate(step):
        # Evaluation must not change the training sampler's random stream.
        python_state = random.getstate()
        try:
            with torch.random.fork_rng():
                random.seed(config.sampling_seed + 1)
                torch.manual_seed(config.sampling_seed + 1)
                metrics = trainer.evaluate()
        finally:
            random.setstate(python_state)
        metrics["step"] = step
        with (output / "evaluation.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(metrics) + "\n")
        print(f"eval {step}: success={metrics['success_rate']:.2f} reward={metrics['mean_reward']:.3f}",
              flush=True)
        if any(reason in {"policy_error", "api_error"} for reason in metrics.get("reasons", [])):
            raise RuntimeError("Evaluation rollout error: inspect evaluation.jsonl before training")

    if args.eval_only:
        evaluate(-1)
        return 0
    if config.eval_interval:
        evaluate(start_step - 1)
    for step in range(start_step, config.steps):
        started = perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        seed = config.training_seed(step)
        room = trainer.load_room(seed)
        metrics = trainer.train_step(room)
        metrics["step"] = step
        metrics["seed"] = seed
        metrics["wall_seconds"] = perf_counter() - started
        metrics["peak_cuda_allocated_gib"] = (torch.cuda.max_memory_allocated() / 2**30
                                              if torch.cuda.is_available() else None)
        with (output / "history.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(metrics) + "\n")
        print(f"step {step}: loss={metrics['loss']:.4f} success={metrics['success_rate']:.2f} "
              f"rewards={metrics['rewards']} update={metrics['optimizer_step']}", flush=True)
        if any(reason in {"policy_error", "api_error"} for reason in metrics.get("reasons", [])):
            raise RuntimeError("Rollout error: inspect history.jsonl before continuing training")
        if metrics["reward_std"] == 0:
            print("  Equal rewards: no task-learning signal in this group; only KL regularization applies.",
                  flush=True)
        if (step + 1) % 5 == 0:
            adapter = output / f"adapter_step_{step + 1}"
            model.model.save_pretrained(adapter)
            model.tokenizer.save_pretrained(adapter)
        if (step + 1) % 5 == 0 or step + 1 == config.steps:
            save_checkpoint(output / f"checkpoint_step_{step + 1}.pt", model, optimizer, config, step + 1)
        if config.eval_interval and ((step + 1) % config.eval_interval == 0 or step + 1 == config.steps):
            evaluate(step)
    model.model.save_pretrained(output / "adapter_final")
    model.tokenizer.save_pretrained(output / "adapter_final")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
