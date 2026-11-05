#!/usr/bin/env python3
"""Preview/run paired roster experiments, then compare replay-verified recordings."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shlex
from statistics import mean
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from motiverooms.connected_generator import ConnectedRoomsConfig
from motiverooms.experiment import digest, replay
from motiverooms.exploration_generator import generate_exploration_episode

CONDITIONS = ("fixed_two", "dynamic")
MEASURES = ("joint_steps", "total_actions", "api_calls", "orchestrator_calls", "total_tokens", "elapsed_seconds")


def make_plan(seeds, repeats, rooms, model, max_calls, max_tokens):
    if len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("Provide distinct seeds")
    rows = []
    for seed_index, seed in enumerate(seeds):
        case = generate_exploration_episode(seed, ConnectedRoomsConfig(rooms), version=2,
                                             torch_affordance="portable")
        for repeat in range(repeats):
            # Alternate condition order across seeds/repeats to reduce order effects.
            order = CONDITIONS if (seed_index + repeat) % 2 == 0 else CONDITIONS[::-1]
            for condition in order:
                rows.append(dict(seed=seed, repeat=repeat + 1, condition=condition,
                                 filename=f"seed{seed}_repeat{repeat + 1}_{condition}.jsonl",
                                 turn_budget=case.metadata["recommended_turn_budget"]))
    return dict(schema_version=1, num_rooms=rooms, seeds=seeds, repeats=repeats, model=model,
                max_api_calls_per_episode=max_calls, max_tokens_per_episode=max_tokens,
                temperature=None, max_output_tokens=4096, episodes=rows)


def episode_command(plan, row, output):
    args = [sys.executable, "-u", str(ROOT / "scripts/rollout_llm.py"),
            "--num-rooms", str(plan["num_rooms"]), "--seed", str(row["seed"]),
            "--exploration-version", "2", "--torch-affordance", "portable",
            "--worker-lifecycle", "fixed_initial" if row["condition"] == "fixed_two" else "dynamic",
            "--min-subagents", "1", "--turn-budget", str(row["turn_budget"]),
            "--max-steps", str(row["turn_budget"]), "--orchestrator-max-output-tokens", "4096",
            "--max-api-calls", str(plan["max_api_calls_per_episode"]),
            "--max-tokens", str(plan["max_tokens_per_episode"]),
            "--output", str(output / row["filename"])]
    if row["condition"] == "fixed_two":
        args += ["--initial-workers", "2"]
    return args


def read_events(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def compare(output):
    plan = json.loads((output / "plan.json").read_text())
    results, missing, incomplete = [], [], []
    fingerprints = {}
    for row in plan["episodes"]:
        path = output / row["filename"]
        if not path.exists():
            missing.append(row["filename"])
            continue
        events = read_events(path)
        if not any(e["type"] == "end" for e in events):
            incomplete.append(row["filename"])
            continue
        metrics = replay(path)  # Fail explicitly if transitions or observations disagree.
        start = events[0]
        metadata = start["metadata"]
        protocol = metadata["protocol"]
        calls = [e for e in events if e["type"] == "model_call"]
        if any(e["model"] != plan["model"] for e in calls):
            raise ValueError(f"Model mismatch: {path}")
        if (metadata["seed"] != row["seed"] or len(start["room"]["locations"]) != plan["num_rooms"]
                or start["config"]["turn_budget"] != row["turn_budget"]
                or protocol["max_steps"] != row["turn_budget"]
                or protocol["max_api_calls"] != plan["max_api_calls_per_episode"]
                or protocol["max_tokens"] != plan["max_tokens_per_episode"]
                or metadata["model_settings"]["temperature"] is not None
                or metadata["model_settings"]["max_output_tokens"] != plan["max_output_tokens"]):
            raise ValueError(f"Episode settings mismatch: {path}")
        expected = "fixed_initial" if row["condition"] == "fixed_two" else "dynamic"
        if metadata["worker_lifecycle"] != expected:
            raise ValueError(f"Lifecycle mismatch: {path}")
        if row["condition"] == "fixed_two" and metadata["controller_options"]["initial_workers"] != 2:
            raise ValueError(f"Fixed-two count was not enforced: {path}")
        room = dict(start["room"])
        room.pop("wings"); room.pop("start_locations")
        fingerprint = digest(dict(room=room, config=start["config"], code=start["code"]["source_sha256"]))
        key = (row["seed"], row["repeat"])
        if key in fingerprints and fingerprints[key] != fingerprint:
            raise ValueError(f"Paired puzzle/runtime mismatch: {key}")
        fingerprints[key] = fingerprint
        collaboration = [e for e in events if e["type"] == "collaboration_call"]
        results.append(dict(row, **{k: metrics[k] for k in MEASURES},
                            reason=metrics["termination_reason"],
                            success=metrics["termination_reason"] == "success" and metrics["joint_escape"],
                            initial_workers=metadata["num_subagents"],
                            total_workers=len(metrics["per_agent"]),
                            late_spawns=sum(e["type"] == "worker_spawned" for e in events),
                            kills=sum(e["type"] == "worker_killed" for e in events),
                            worker_messages=sum(e["action"] == "send_message" and e["agent"] != "/root"
                                                for e in collaboration),
                            root_messages=sum(e["action"] == "send_message" and e["agent"] == "/root"
                                              for e in collaboration),
                            invalid_actions=sum(s["invalid_actions"] for s in metrics["per_agent"].values()),
                            wrong_attempts=sum(s["wrong_attempts"] for s in metrics["per_agent"].values())))
    groups = {c: [r for r in results if r["condition"] == c] for c in CONDITIONS}
    aggregates = {c: dict(episodes=len(rows), successes=sum(r["success"] for r in rows),
                          outcomes=dict(Counter(r["reason"] for r in rows)),
                          means={k: mean(r[k] for r in rows) if rows else None for k in MEASURES})
                  for c, rows in groups.items()}
    paired = []
    for seed in plan["seeds"]:
        for repeat in range(1, plan["repeats"] + 1):
            pair = {r["condition"]: r for r in results if r["seed"] == seed and r["repeat"] == repeat}
            if len(pair) == 2:
                good = all(r["success"] for r in pair.values())
                paired.append(dict(seed=seed, repeat=repeat, both_successful=good,
                                   differences={k: pair["dynamic"][k] - pair["fixed_two"][k]
                                                for k in MEASURES} if good else None))
    summary = dict(plan=plan, aggregates=aggregates, paired=paired, episodes=results,
                   missing=missing, incomplete=incomplete)
    (output / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = ["# Six-room roster comparison", "",
             f"Model: {plan['model']}. Seeds: {plan['seeds']}. Repeats per seed: {plan['repeats']}.", "",
             "Successes include all terminal attempts in the denominator, including errors and budget stops.",
             "Aggregate means below include every terminal attempt; shorter failed episodes can lower means.", "",
             "| Metric | Fixed two | Dynamic |", "| --- | ---: | ---: |"]
    lines.append("| Successful / terminal attempts | " + " | ".join(
        f"{aggregates[c]['successes']}/{aggregates[c]['episodes']}" for c in CONDITIONS) + " |")
    for key in MEASURES:
        values = [aggregates[c]["means"][key] for c in CONDITIONS]
        lines.append(f"| Mean {key} | " + " | ".join(f"{v:,.2f}" if v is not None else "—" for v in values) + " |")
    lines += ["", "## Per episode", "",
              "| Seed / repeat | Condition | Outcome | Initial / total workers | Steps | Actions | Tokens | Seconds | Kills |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in sorted(results, key=lambda x: (x["seed"], x["repeat"], x["condition"])):
        lines.append(f"| {r['seed']} / {r['repeat']} | {r['condition']} | {r['reason']} | "
                     f"{r['initial_workers']} / {r['total_workers']} | {r['joint_steps']} | {r['total_actions']} | "
                     f"{r['total_tokens']:,} | {r['elapsed_seconds']:.1f} | {r['kills']} |")
    good_pairs = [p for p in paired if p["both_successful"]]
    lines += ["", f"## Paired differences on {len(good_pairs)} pairs where both conditions succeeded", "",
              "Dynamic minus fixed two; negative means dynamic used less. Failed pairs are excluded only from this subsection.", ""]
    for key in MEASURES:
        if good_pairs:
            lines.append(f"- Mean {key} difference: {mean(p['differences'][key] for p in good_pairs):,.2f}")
    lines += ["", f"Missing: {len(missing)}. Incomplete: {len(incomplete)}.",
              "Each completed recording was replay-verified. Raw episode logs preserve errors and exact messages.",
              "Dynamic team size is unconstrained above one: this compares roster policies, not a pure timing effect at equal team size.",
              "Two repeats per seed are not independent new puzzles. Results are descriptive; no significance claim is made.",
              "Shared escape automatically includes workers elsewhere in the map; it does not require everyone to reach the exit."]
    report = "\n".join(lines) + "\n"
    (output / "comparison.md").write_text(report)
    print(report)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="Run paid Azure episodes; otherwise preview only.")
    mode.add_argument("--compare", type=Path, metavar="DIRECTORY", help="Compare saved recordings without model calls.")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/gpt61_sol_6room_matched")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 57, 91])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--num-rooms", type=int, default=6)
    parser.add_argument("--model", default="gpt-6.1-sol")
    parser.add_argument("--max-api-calls", type=int, default=1200)
    parser.add_argument("--max-tokens", type=int, default=6000000)
    args = parser.parse_args(argv)
    if args.compare:
        compare(args.compare.resolve())
        return 0
    if min(args.repeats, args.num_rooms, args.max_api_calls, args.max_tokens) < 1:
        parser.error("Counts and budgets must be positive")
    plan = make_plan(args.seeds, args.repeats, args.num_rooms, args.model, args.max_api_calls, args.max_tokens)
    output = args.output.resolve()
    print(f"{len(plan['episodes'])} episodes; alternating paired order; budgets are per episode.", flush=True)
    for row in plan["episodes"]:
        print(f"seed={row['seed']} repeat={row['repeat']} {row['condition']} turns={row['turn_budget']}")
    if not args.execute:
        print("Preview only: add --execute to run. Example first episode:")
        print(shlex.join(episode_command(plan, plan["episodes"][0], output)))
        return 0
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "plan.json"
    if manifest.exists() and json.loads(manifest.read_text()) != plan:
        parser.error("Existing plan differs; use a new --output directory")
    if not manifest.exists():
        manifest.write_text(json.dumps(plan, indent=2) + "\n")
    env = dict(os.environ, AZURE_OPENAI_MODEL=args.model, AZURE_OPENAI_TEMPERATURE="default",
               AZURE_OPENAI_MAX_OUTPUT_TOKENS="4096")
    for row in plan["episodes"]:
        path = output / row["filename"]
        if path.exists():
            if any(e["type"] == "end" for e in read_events(path)):
                print(f"Retaining completed attempt: {path.name}", flush=True)
                continue
            parser.error(f"Incomplete recording retained at {path}; move it aside before resuming")
        print(f"Running {row['filename']}", flush=True)
        completed = subprocess.run(episode_command(plan, row, output), cwd=ROOT, env=env)
        if completed.returncode:
            print(f"Episode exited {completed.returncode}; preserving its outcome and continuing.", flush=True)
    result = compare(output)
    return 1 if result["missing"] or result["incomplete"] or any(not r["success"] for r in result["episodes"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
