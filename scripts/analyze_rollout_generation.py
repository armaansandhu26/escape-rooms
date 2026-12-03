#!/usr/bin/env python3
"""Summarize tool-call generation quality from a save_episode_logs JSONL rollout."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path)
    args = parser.parse_args()
    stats = Counter()
    reject_by_error: Counter = Counter()
    reject_by_action: Counter = Counter()
    agent_calls: Counter = Counter()
    cap_threshold = 500
    for line in args.jsonl.read_text(encoding="utf-8", errors="ignore").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("type") != "model_call":
            if row.get("type") == "collaboration_rejected":
                stats["collaboration_rejected"] += 1
                reject_by_error[row.get("error") or "?"] += 1
                reject_by_action[row.get("action") or "?"] += 1
            if row.get("type") == "agent_response_rejected":
                stats["agent_response_rejected"] += 1
            continue
        stats["model_calls"] += 1
        agent_calls[row.get("agent") or "?"] += 1
        status = row.get("status") or "?"
        stats[f"status:{status}"] += 1
        usage = row.get("usage") or {}
        if usage.get("output_tokens", 0) >= cap_threshold:
            stats["output_at_cap"] += 1
        items = row.get("output_items") or []
        if not items:
            stats["no_parsed_tool"] += 1
        out = row.get("output") or ""
        if out.count("<tool_call>") > 1:
            stats["multi_tool_markup"] += 1
        if re.search(r"\nuser\n|\nassistant\n", out, re.I):
            stats["hallucinated_turn_markers"] += 1
    end = None
    for line in args.jsonl.read_text(encoding="utf-8", errors="ignore").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("type") == "end":
            end = row
    opened = []
    if end:
        state = end.get("state") or {}
        opened = sorted(state.get("opened_nodes") or [])
        stats["env_steps"] = state.get("env_step", 0)
    total = stats["model_calls"] or 1
    root = agent_calls["/root"] + agent_calls.get("orchestrator", 0)
    stats["root_call_share"] = round(root / total, 3)
    print(json.dumps(dict(stats), indent=2))
    if reject_by_error:
        print("collaboration_rejections_by_error:", dict(reject_by_error))
        print("collaboration_rejections_by_action:", dict(reject_by_action))
    print("model_calls_by_agent:", dict(agent_calls))
    print("opened_nodes:", opened)
    safe_opens = [n for n in opened if n.startswith("safe_")]
    print("safes_opened:", safe_opens)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())