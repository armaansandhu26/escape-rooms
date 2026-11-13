"""Independent clue ablation catches redundancy missed by parser rejection."""
import random

import pytest

from motiverooms.intertwined_templates import FAMILIES, make_mechanism
from scripts.audit_generator_quality import candidates


@pytest.mark.parametrize("family", FAMILIES)
def test_independent_constraints_match_complete_printed_puzzles(family):
    for seed in range(25):
        puzzle = make_mechanism(family, random.Random(seed))
        assert candidates(puzzle) == {puzzle.answer}
        for dropped in (0, 1):
            assert puzzle.answer in candidates(puzzle, dropped)


@pytest.mark.parametrize("family, seed, dropped", [
    ("valves", 1, 0), ("timing", 7, 0), ("optics", 29, 1),
])
def test_redundant_clues_are_detected_semantically(family, seed, dropped):
    puzzle = make_mechanism(family, random.Random(seed), revision=1)
    assert candidates(puzzle, dropped) == {puzzle.answer}


@pytest.mark.parametrize("family", ["circuit", "signal", "archive"])
def test_clue_removal_leaves_multiple_configurations(family):
    puzzle = make_mechanism(family, random.Random(0))
    assert all(len(candidates(puzzle, dropped)) > 1 for dropped in (0, 1))
