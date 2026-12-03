#!/usr/bin/env python3
"""Aggregate escape-room probe metrics from evaluation.jsonl and rollout logs."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

FRAGMENT_RE = re.compile(
    r"\b(fragment_\w+)\b(?:(?!\bfragment_)[^.!?\n]){0,75}?\b([a-z]+)\s*:\s*(\d{1,8})\b",
    re.I,
)
ROOT_AGENTS = {"/root", "orchestrator", "root"}


def analyze_rollout(path: Path) -> dict:
    stats: dict = {"path": str(path)}
    model_by_agent: Counter = Counter()
    rejections: Counter = Counter()
    rejection_samples: defaultdict[str, list] = defaultdict(list)
    status_counts: Counter = Counter()
    end = None
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = row.get("type")
        if kind == "model_call":
            agent = row.get("agent") or "?"
            model_by_agent[agent] += 1
            status_counts[row.get("status") or "?"] += 1
        elif kind == "collaboration_rejected":
            key = f"{row.get('action')}|{row.get('error')}"
            rejections[key] += 1
            if len(rejection_samples[key]) < 2:
                rejection_samples[key].append(
                    dict(step=row.get("step"), arguments=row.get("arguments")))
        elif kind == "end":
            end = row
    total_calls = sum(model_by_agent.values())
    root_calls = sum(c for a, c in model_by_agent.items() if a in ROOT_AGENTS)
    stats["model_calls"] = total_calls
    stats["root_model_calls"] = root_calls
    stats["root_call_share"] = round(root_calls / total_calls, 3) if total_calls else 0.0
    stats["generation_status"] = dict(status_counts)
    stats["collaboration_rejections"] = dict(rejections)
    stats["rejection_samples"] = {k: v for k, v in rejection_samples.items()}
    if end:
        state = end.get("state") or {}
        opened = sorted(state.get("opened_nodes") or [])
        stats["reason"] = end.get("reason")
        stats["env_steps"] = state.get("env_step")
        stats["safes_opened"] = [n for n in opened if n.startswith("safe_")]
        stats["opened_nodes"] = opened
        fragments: dict[tuple[str, str], str] = {}
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("type") not in {"decision", "tool_result", "physical_item_event"}:
                continue
            text = json.dumps(row, ensure_ascii=False)
            for match in FRAGMENT_RE.finditer(text):
                clue, label, digits = match.group(1), match.group(2).lower(), match.group(3)
                fragments[(label, clue)] = digits
        stats["fragments_seen"] = [
            dict(label=label, clue=clue, digits=digits)
            for (label, clue), digits in sorted(fragments.items())
        ]
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Probe output dir with evaluation.jsonl")
    args = parser.parse_args()
    eval_path = args.run_dir / "evaluation.jsonl"
    summary = json.loads(eval_path.read_text(encoding="utf-8").splitlines()[-1])
    rollouts = sorted(args.run_dir.glob("episodes/eval/**/rollout_*.jsonl"))
    episodes = []
    for ep in summary.get("episodes", []):
        seed, repeat = ep.get("seed"), ep.get("repeat")
        match = [p for p in rollouts if f"room_{seed}" in str(p) and f"rollout_{repeat:03d}" in p.name]
        detail = analyze_rollout(match[0]) if match else {}
        episodes.append({**ep, **detail})
    agg_rejections: Counter = Counter()
    for ep in episodes:
        for k, v in (ep.get("collaboration_rejections") or {}).items():
            agg_rejections[k] += v
    out = dict(
        success_rate=summary.get("success_rate"),
        mean_reward=summary.get("mean_reward"),
        reasons=summary.get("reasons"),
        episodes=episodes,
        aggregate_collaboration_rejections=dict(agg_rejections),
    )
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())