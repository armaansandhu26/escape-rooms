#!/usr/bin/env python3
"""Verify a reproducible generator matrix without model calls; optionally save a report."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from motiverooms.connected_generator import ConnectedRoomsConfig
from motiverooms.exploration_generator import generate_exploration_episode


def check_matrix(sizes, seeds, version=6):
    summaries = []
    for count in sizes:
        cases = [generate_exploration_episode(seed, ConnectedRoomsConfig(count), version=version) for seed in range(seeds)]
        steps = [case.metadata['reference_joint_steps'] for case in cases]
        summaries.append(dict(rooms=count, seeds=seeds, verified=len(cases),
            puzzle_counts=sorted({case.metadata['solvability_certificate']['semantic_puzzles'] for case in cases}),
            families=dict(Counter(p['family'] for p in (cases[0].metadata['modules'] if version >= 5 else [p for s in cases[0].metadata['sectors'] for p in s['puzzles']]))),
            distinct_structures=len({c.metadata.get('structural_signature') for c in cases}) if version >= 5 else None,
            reference_steps=dict(min=min(steps), mean=mean(steps), max=max(steps)),
            room_hashes=[case.metadata['solvability_certificate']['room_sha256'] for case in cases]))
    return dict(generator_version=version, seed_range=[0, seeds - 1], total_verified=sum(s['verified'] for s in summaries),
                model_calls=0, results=summaries,
                scope='Unique answers within authored clue grammars and actual engine escape; not an empirical agent difficulty score.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=int, choices=[4,5,6], default=6)
    parser.add_argument('--sizes', type=int, nargs='+', default=[1, 4, 8, 16])
    parser.add_argument('--seeds', type=int, default=25)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.seeds < 1 or any(size < 1 for size in args.sizes):
        parser.error('sizes and seeds must be positive')
    report = check_matrix(args.sizes, args.seeds, args.version)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n')
    for result in report['results']:
        steps = result['reference_steps']
        print(f"{result['rooms']} rooms: {result['verified']}/{result['seeds']} verified; "
              f"reference {steps['min']}–{steps['max']} steps; {result['puzzle_counts']} puzzles")
    print(f"Total: {report['total_verified']} verified; no model calls.")


if __name__ == '__main__':
    main()
