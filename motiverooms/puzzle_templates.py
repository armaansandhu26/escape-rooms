"""Authored textual puzzle grammars with independent, clue-reading solvers.

Solvers receive only the two printed clue texts, never a stored answer, seed,
room metadata or code dictionary. Ambiguous or malformed clues are rejected.
"""
from dataclasses import dataclass
from itertools import permutations
import random
import re

FAMILIES = ("ordering", "substitution", "spatial", "comparison")


@dataclass(frozen=True)
class PrintedPuzzle:
    family: str
    task: str
    evidence: str
    answer: str


def solve_printed_puzzle(family: str, task: str, evidence: str) -> str:
    """Derive the unique answer from exactly what an agent can inspect."""
    if family == "ordering":
        mapping = dict(re.findall(r"\b([A-Z]+)=([0-9])\b", task))
        constraints = re.findall(r"([A-Z]+) precedes ([A-Z]+)\.", evidence)
        if len(mapping) != 4 or not constraints or any(a not in mapping or b not in mapping for a, b in constraints):
            raise ValueError("Malformed ordering clues")
        orders = [p for p in permutations(mapping) if all(p.index(a) < p.index(b) for a, b in constraints)]
        if len(orders) != 1:
            raise ValueError("Ordering clues do not determine a unique arrangement")
        return "".join(mapping[label] for label in orders[0])
    if family == "substitution":
        bindings = re.findall(r"\b([A-Z]+)=([0-9])\b", evidence)
        mapping = dict(bindings)
        if len(mapping) != len(bindings):
            raise ValueError("Ambiguous substitution legend")
        match = re.search(r"Signal strip: ([A-Z ]+)\.", task)
        symbols = match.group(1).split() if match else []
        if len(symbols) != 4 or any(symbol not in mapping for symbol in symbols):
            raise ValueError("Incomplete substitution clues")
        return "".join(mapping[symbol] for symbol in symbols)
    if family == "spatial":
        grid = [line.split() for line in task.splitlines() if re.fullmatch(r"[0-9]( [0-9]){3}", line)]
        match = re.search(r"Start at row ([1-4]), column ([1-4]); read the start, then ([NSEW ]+)\.", evidence)
        if len(grid) != 4 or not match or len(match.group(3).split()) != 3:
            raise ValueError("Malformed grid or stencil")
        row, col = int(match.group(1)) - 1, int(match.group(2)) - 1
        values = [grid[row][col]]
        for direction in match.group(3).split():
            if direction not in {"N", "S", "E", "W"}:
                raise ValueError("Invalid stencil direction")
            dr, dc = {"N": (-1, 0), "S": (1, 0), "E": (0, 1), "W": (0, -1)}[direction]
            row, col = row + dr, col + dc
            if not (0 <= row < 4 and 0 <= col < 4):
                raise ValueError("Stencil leaves the plate")
            values.append(grid[row][col])
        return "".join(values)
    if family == "comparison":
        rows = re.findall(r"^([A-Z]+) \| ([0-9]+) \| ([a-z]+) \| ([0-9]{4})$", task, re.M)
        minimum = re.search(r"pressure at least ([0-9]+)", evidence)
        excluded = re.search(r"exclude the ([a-z]+) fuse", evidence)
        if len(rows) != 4 or not minimum or not excluded:
            raise ValueError("Incomplete service records")
        candidates = [pin for _, pressure, fuse, pin in rows
                      if int(pressure) >= int(minimum.group(1)) and fuse != excluded.group(1)]
        if len(candidates) != 1:
            raise ValueError("Service records do not identify a unique cartridge")
        return candidates[0]
    raise ValueError(f"Unknown puzzle family: {family}")


def make_printed_puzzle(family: str, rng: random.Random) -> PrintedPuzzle:
    """Sample puzzle parameters, then check them with a separate solver."""
    if family == "ordering":
        labels = rng.sample(["ASTER", "BIRCH", "CEDAR", "DAHLIA", "ELM", "FERN"], 4)
        digits = rng.sample(list("0123456789"), 4)
        order = rng.sample(labels, 4)
        mapping = dict(zip(labels, digits))
        task = "Specimen rack; four slots run left to right. Stamps: " + "; ".join(f"{k}={v}" for k, v in mapping.items()) + "."
        constraints = [f"{a} precedes {b}." for a, b in zip(order, order[1:])]
        rng.shuffle(constraints)
        evidence = "Curator's placement notes (precedence is left to right):\n" + "\n".join(constraints)
        answer = "".join(mapping[label] for label in order)
    elif family == "substitution":
        labels = rng.sample(["SUN", "MOON", "STAR", "WAVE", "LEAF", "EYE"], 4)
        mapping = dict(zip(labels, rng.sample(list("0123456789"), 4)))
        order = rng.sample(labels, 4)
        task = "Receiver display, read left to right. Signal strip: " + " ".join(order) + "."
        evidence = "Signal codebook: " + "; ".join(f"{k}={v}" for k, v in mapping.items()) + "."
        answer = "".join(mapping[label] for label in order)
    elif family == "spatial":
        grid = [[str(rng.randrange(10)) for _ in range(4)] for _ in range(4)]
        row, col = rng.randrange(4), rng.randrange(4)
        start = (row, col)
        visited, directions, values = {start}, [], [grid[row][col]]
        for _ in range(3):
            choices = [(d, row + dr, col + dc) for d, dr, dc in [("N", -1, 0), ("S", 1, 0), ("E", 0, 1), ("W", 0, -1)]
                       if 0 <= row + dr < 4 and 0 <= col + dc < 4 and (row + dr, col + dc) not in visited]
            direction, row, col = rng.choice(choices)
            visited.add((row, col))
            directions.append(direction)
            values.append(grid[row][col])
        task = "Calibration plate. North is up; west is left.\n" + "\n".join(" ".join(line) for line in grid)
        evidence = (f"Tracing stencil. Rows count from north, columns from west. Start at row {start[0] + 1}, column {start[1] + 1}; "
                    f"read the start, then {' '.join(directions)}.")
        answer = "".join(values)
    elif family == "comparison":
        colors = rng.sample(["red", "blue", "green", "white"], 2)
        minimum = rng.choice([40, 50, 60])
        rows = [(label, rng.randrange(minimum - 20, minimum) if i < 2 else rng.randrange(minimum, minimum + 20),
                 colors[i % 2], f"{pin:04d}")
                for i, (label, pin) in enumerate(zip(["ALPHA", "BETA", "GAMMA", "DELTA"], rng.sample(range(10000), 4)))]
        answer = rows[3][3]
        rng.shuffle(rows)
        task = "Service cartridges: label | pressure | fuse | stamped PIN\n" + "\n".join(f"{label} | {pressure} | {fuse} | {pin}" for label, pressure, fuse, pin in rows)
        evidence = f"Safety bulletin: pressure at least {minimum}; exclude the {colors[0]} fuse. Only an approved cartridge's stamped PIN may be used."
    else:
        raise ValueError(f"Unknown puzzle family: {family}")
    if solve_printed_puzzle(family, task, evidence) != answer:
        raise ValueError("Printed clues disagree with the authored solution")
    return PrintedPuzzle(family, task, evidence, answer)


def solve_symbol_sequence(sequence: str, inscriptions: list[str]) -> str:
    """Resolve a symbol frieze using recovered tiles, rejecting missing/duplicate labels."""
    mapping = {}
    for inscription in inscriptions:
        match = re.fullmatch(r"([A-Za-z]+): ([0-9]+)", inscription)
        if not match or match.group(1) in mapping:
            raise ValueError("Malformed or duplicate symbol tile")
        mapping[match.group(1)] = match.group(2)
    symbols = sequence.split(" → ")
    if len(symbols) != len(mapping) or set(symbols) != set(mapping):
        raise ValueError("Sequence and recovered tiles do not match")
    return "".join(mapping[symbol] for symbol in symbols)
