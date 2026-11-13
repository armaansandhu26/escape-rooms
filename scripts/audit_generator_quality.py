#!/usr/bin/env python3
"""Audit v5/v6 map diversity and semantic clue necessity without model calls.

Unlike a missing-field parser check, ablation enumerates configurations consistent
with the remaining clues. A single candidate means the removed record was not
necessary on that instance. This does not measure an LLM's empirical difficulty.
"""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import permutations, product
import json
from pathlib import Path
import random
import re
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from motiverooms.connected_generator import ConnectedRoomsConfig
from motiverooms.intertwined_exploration import generate_intertwined_episode
from motiverooms.intertwined_templates import FAMILIES, make_mechanism


def candidates(puzzle, dropped=None):
    """Independent enumeration within the printed mechanism's parameter domains."""
    task = puzzle.task
    records = [text for i, text in enumerate(puzzle.evidence) if i != dropped]
    text = "\n".join(records)
    family = puzzle.family
    if family == "valves":
        gains = [int(v) for v in re.findall(r"[ABC]=([0-9]+)", task)]
        total = re.search(r"Total opening: ([0-9]+)", text)
        flow = re.search(r"Delivered flow: ([0-9]+)", text)
        return {"".join(map(str, p)) for p in product(range(5), repeat=3)
                if (not total or sum(p) == int(total[1]))
                and (not flow or sum(a*b for a, b in zip(gains, p)) == int(flow[1]))}
    if family == "timing":
        pa, a = map(int, re.search(r"period ([0-9]+), phase ([0-9]+)", task).groups())
        sensor = re.search(r"Pulse B: period ([0-9]+), phase ([0-9]+)", text)
        window = re.search(r"window: ([0-9]+) through ([0-9]+)", text)
        lo, hi = map(int, window.groups()) if window else (0, 999)
        return {f"{t:03d}" for t in range(lo, hi + 1) if t % pa == a
                and (not sensor or t % int(sensor[1]) == int(sensor[2]))}
    if family == "optics":
        directions = "NESW"
        target = re.search(r"Screen target: ([NESW ]+)\.", task)[1].split()
        rotation = re.search(r"rotation: ([0-9]+)", text)
        mirror = re.search(r"reflection: (yes|no)", text)
        order = re.search(r"order: (forward|reversed)", text)
        rotations = [int(rotation[1]) // 90] if rotation else range(4)
        mirrors = [mirror[1] == "yes"] if mirror else [False, True]
        reversals = [order[1] == "reversed"] if order else [False, True]
        result = set()
        for p in product(directions, repeat=4):
            for rotate, reflect, reverse in product(rotations, mirrors, reversals):
                values = [directions[(directions.index(v) + rotate) % 4] for v in p]
                if reflect:
                    values = [dict(N="N", S="S", E="W", W="E")[v] for v in values]
                if reverse:
                    values.reverse()
                if values == target:
                    result.add("".join(p))
        return result
    if family == "signal":
        digits = list(map(int, re.search(r"Intercept: ([0-9 ]+)\.", task)[1].split()))
        routing = re.search(r"Source positions: ([1-4 ]+)\.", text)
        shift = re.search(r"adds ([0-9]) modulo", text)
        routes = [tuple(map(int, routing[1].split()))] if routing else permutations(range(1, 5))
        offsets = [int(shift[1])] if shift else range(10)
        return {"".join(str((digits[i-1] + offset) % 10) for i in route)
                for route in routes for offset in offsets}
    if family == "archive":
        stamps = dict(re.findall(r"([A-Z]+)=([0-9])", task))
        constraints = re.findall(r"([A-Z]+) precedes ([A-Z]+)", text)
        return {"".join(stamps[k] for k in p) for p in permutations(stamps)
                if all(p.index(a) < p.index(b) for a, b in constraints)}
    if family == "circuit":
        edges = re.findall(r"([A-Z][0-9])>([A-Z][0-9]) \[([a-z]+)\]", task)
        spec = re.search(r"Feed: ([A-Z][0-9]); return: ([A-Z][0-9]). Usable coating: ([a-z]+)", text)
        broken = re.search(r"Failed link: ([A-Z][0-9])>([A-Z][0-9])", text)
        bad = broken.groups() if broken else None
        nodes = {node for a, b, _ in edges for node in (a, b)}
        specs = [spec.groups()] if spec else product(nodes, nodes, {c for _, _, c in edges})
        answers = set()

        def walk(at, end, coating, seen, path):
            if at == end:
                if path:
                    answers.add("; ".join(f"{a}-{b}" for a, b in path))
                return
            for a, b, coat in edges:
                if a == at and b not in seen and coat == coating and (a, b) != bad:
                    walk(b, end, coating, seen | {b}, path + [(a, b)])

        for start, end, coating in specs:
            walk(start, end, coating, {start}, [])
        return answers
    raise ValueError(family)


def audit_templates(samples, version=5):
    summaries = {}
    for family in FAMILIES:
        counts = [Counter(), Counter()]
        answers = Counter()
        path_lengths = Counter()
        examples = []
        for seed in range(samples):
            puzzle = make_mechanism(family, random.Random(seed), revision=2 if version == 6 else 1)
            assert candidates(puzzle) == {puzzle.answer}, (family, seed)
            answers[puzzle.answer] += 1
            if family == "circuit":
                path_lengths[len(puzzle.answer.split("; "))] += 1
            for dropped in (0, 1):
                possible = candidates(puzzle, dropped)
                assert puzzle.answer in possible
                counts[dropped][len(possible)] += 1
                if len(possible) == 1 and len(examples) < 3:
                    examples.append(dict(seed=seed, dropped_record=dropped,
                                         task=puzzle.task, evidence=puzzle.evidence, answer=puzzle.answer))
        summaries[family] = dict(samples=samples, unique_answers=len(answers),
            most_common_answer_fraction=answers.most_common(1)[0][1] / samples,
            redundant_record_counts=[c[1] for c in counts],
            remaining_candidate_histograms=[dict(sorted(c.items())) for c in counts],
            circuit_solution_path_lengths=dict(path_lengths) if family == "circuit" else None,
            redundant_record_examples=examples)
    return summaries


def audit_maps(sizes, samples, version=5):
    results = []
    for size in sizes:
        structures, hashes, families = set(), set(), Counter()
        bootstrap_pairs = Counter()
        roots, merges, depths, steps, cross_room, edge_counts = [], [], [], [], [], []
        for seed in range(samples):
            case = generate_intertwined_episode(seed, ConnectedRoomsConfig(size), version=version)
            modules = case.metadata["modules"]
            bootstrap_pairs[" / ".join(m["family"] for m in modules[:2])] += 1
            depth, by_id = {}, {m["target"]: m for m in modules}
            for module in modules:
                depth[module["target"]] = 1 + max((depth[p] for p in module["parents"]), default=0)
                families[module["family"]] += 1
            roots.append(sum(not m["parents"] for m in modules))
            merges.append(sum(len(m["parents"]) >= 2 for m in modules))
            depths.append(max(depth.values()))
            edges = [(p, m) for m in modules for p in m["parents"]]
            edge_counts.append(len(edges))
            cross_room.append(sum(by_id[p]["location"] != m["location"] for p, m in edges))
            steps.append(case.metadata["reference_joint_steps"])
            structures.add(case.metadata["structural_signature"])
            hashes.add(case.metadata["solvability_certificate"]["room_sha256"])
            assert case.metadata["solvability_certificate"]["status"] == "passed"
        def summary(values):
            return dict(min=min(values), mean=mean(values), max=max(values))
        results.append(dict(rooms=size, verified=samples, distinct_structures=len(structures),
            distinct_room_hashes=len(hashes), family_instances=dict(families),
            bootstrap_family_pairs=dict(bootstrap_pairs),
            initial_branches=summary(roots), merge_nodes=summary(merges),
            dependency_depth=summary(depths), edges=summary(edge_counts),
            cross_room_edges=summary(cross_room), witness_actions=summary(steps)))
        print(f"{size} rooms: {samples} verified, {len(structures)} structural signatures", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1, 3, 8, 16, 20])
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--template-samples", type=int, default=200)
    parser.add_argument("--version", type=int, choices=[5, 6], default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.seeds, args.template_samples, *args.sizes) < 1:
        parser.error("sizes and sample counts must be positive")
    report = dict(generator_version=args.version, seed_range=[0, args.seeds-1], model_calls=0,
        maps=audit_maps(args.sizes, args.seeds, args.version), templates=audit_templates(args.template_samples, args.version),
        scope="Constructive engine verification, labeled structural diversity, and independent candidate enumeration. No LLM difficulty or generalization measurement.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for family, result in report["templates"].items():
        print(f"{family}: redundant record counts {result['redundant_record_counts']} / {args.template_samples}")


if __name__ == "__main__":
    main()
