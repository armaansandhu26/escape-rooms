"""Semantic checks and counterexamples, in addition to executable witnesses."""
from collections import Counter
from copy import deepcopy
from dataclasses import replace
import random

import pytest
import yaml

from motiverooms.connected_generator import ConnectedRoomsConfig
from motiverooms.env import MotiveRoomsEnv
from motiverooms.experiment import replay
from motiverooms.exploration_generator import generate_exploration_episode
from motiverooms.object_affordances import with_object_affordances
from motiverooms.puzzle_templates import FAMILIES, make_printed_puzzle, solve_printed_puzzle, solve_symbol_sequence
from motiverooms.quality_exploration import verify_quality_episode
from motiverooms.schema import Room, RoomValidationError
from scripts.evaluate import execute_plan, load_cases, make_plan


@pytest.mark.parametrize('count', [1, 2, 3, 4, 5, 8, 12, 16, 20])
def test_seed_sweep_has_semantically_verified_escape_and_balanced_sectors(count):
    for seed in range(20):
        case = generate_exploration_episode(seed, ConnectedRoomsConfig(count), version=4)
        assert case.metadata['generator_version'] == 4
        assert case.metadata['solvability_certificate']['status'] == 'passed'
        assert Room.from_dict(case.room.to_dict()) == case.room
        assert len(case.room.codes['exit_code']) == max(4, len(case.metadata['sectors']))
        homes = set()
        for sector in case.metadata['sectors']:
            assert Counter(p['family'] for p in sector['puzzles']) == Counter(FAMILIES)
            for i, puzzle in enumerate(sector['puzzles']):
                homes.add(puzzle['location'])
                evidence = case.room.node(puzzle['evidence'])
                assert evidence.hidden == (i > 0)
                if i:
                    parent = case.room.node(sector['puzzles'][i - 1]['target'])
                    assert puzzle['depends_on'] == parent.id
                    assert evidence.id in parent.contents
                    assert evidence.location == parent.location
        assert homes == set(case.room.locations)
        if count == 16:
            assert len(case.metadata['sectors']) == 4
            assert case.metadata['solvability_certificate']['semantic_puzzles'] == 21


def test_solvers_work_on_hand_authored_evidence_and_reject_ambiguity():
    task = 'Stamps: ASTER=0; BIRCH=7; CEDAR=2; DAHLIA=9.'
    notes = 'BIRCH precedes CEDAR. ASTER precedes BIRCH. CEDAR precedes DAHLIA.'
    assert solve_printed_puzzle('ordering', task, notes) == '0729'
    with pytest.raises(ValueError, match='unique'):
        solve_printed_puzzle('ordering', task, 'ASTER precedes BIRCH.')
    assert solve_printed_puzzle('substitution', 'Signal strip: STAR MOON STAR SUN.', 'STAR=0; SUN=7; MOON=2') == '0207'
    with pytest.raises(ValueError, match='Ambiguous'):
        solve_printed_puzzle('substitution', 'Signal strip: STAR MOON STAR SUN.', 'STAR=0; SUN=7; MOON=2; STAR=4')
    grid = '1 2 3 4\n5 6 7 8\n9 0 1 2\n3 4 5 6'
    assert solve_printed_puzzle('spatial', grid, 'Start at row 2, column 2; read the start, then E S W.') == '6710'
    with pytest.raises(ValueError, match='leaves'):
        solve_printed_puzzle('spatial', grid, 'Start at row 1, column 1; read the start, then N E E.')
    records = 'A | 10 | red | 1000\nB | 20 | blue | 2000\nC | 50 | red | 3000\nD | 60 | blue | 0042'
    assert solve_printed_puzzle('comparison', records, 'pressure at least 40; exclude the red fuse') == '0042'
    with pytest.raises(ValueError, match='unique'):
        solve_printed_puzzle('comparison', records, 'pressure at least 5; exclude the red fuse')
    assert solve_symbol_sequence('star → moon', ['moon: 07', 'star: 12']) == '1207'
    with pytest.raises(ValueError):
        solve_symbol_sequence('star → moon', ['star: 1'])


@pytest.mark.parametrize('family', FAMILIES)
def test_template_variation_and_independent_answer_derivation(family):
    variants = [make_printed_puzzle(family, random.Random(seed)) for seed in range(100)]
    assert len({p.task for p in variants}) > 80
    for p in variants:
        assert solve_printed_puzzle(family, p.task, p.evidence) == p.answer


def altered(case, node_id, **updates):
    return replace(case, room=replace(case.room, nodes=tuple(replace(n, **updates) if n.id == node_id else n for n in case.room.nodes)))


def test_verifier_rejects_wrong_lock_answer_unreachable_tools_and_ambiguous_clues():
    case = generate_exploration_episode(42, ConnectedRoomsConfig(16), version=4)
    codes = dict(case.room.codes, exit_code='99999999')
    with pytest.raises(ValueError, match='verification'):
        verify_quality_episode(replace(case, room=replace(case.room, codes=codes)))
    with pytest.raises(ValueError, match='verification'):
        verify_quality_episode(altered(case, 'equipment_tray', location='room_16'))
    puzzle = next(p for s in case.metadata['sectors'] for p in s['puzzles'] if p['family'] == 'ordering')
    with pytest.raises(ValueError):
        verify_quality_episode(altered(case, puzzle['evidence'], text='ASTER precedes BIRCH.'))
    metadata = deepcopy(case.metadata)
    metadata['reference'][0]['A'] = 'wait()'
    with pytest.raises(ValueError, match='Stored reference'):
        verify_quality_episode(replace(case, metadata=metadata))


def test_identical_tools_work_and_pen_answers_are_recoverable():
    case = generate_exploration_episode(42, ConnectedRoomsConfig(1), version=4)
    room = case.room
    env = MotiveRoomsEnv(room, turn_budget=200)
    slate = next(n for n in room.nodes if n.writing_code)
    answer = room.codes[slate.writing_code]
    wrong = '0000' if answer != '0000' else '1111'
    assert not env.engine.step('A', f'write_on({slate.id}, pen_b, {answer})').valid
    assert env.engine.step('A', 'take(pen_b)').valid
    for _ in range(30):
        result = env.engine.step('A', f'write_on({slate.id}, pen_b, {wrong})')
        assert result.valid and 'does not accept' in result.result
        assert slate.id not in env.engine.opened_nodes
        assert not env.engine.is_visible(room.node(slate.contents[0]))
    result = env.engine.step('A', f'write_on({slate.id}, pen_b, {answer})')
    assert result.valid and slate.id in env.engine.opened_nodes
    assert all(env.engine.is_visible(room.node(child)) for child in slate.contents)
    assert len(env.engine.annotations[slate.id]) == 1
    assert env.engine.annotations[slate.id][0]['version'] == 31
    ledger = room.node('wall_plaque')
    assert ledger.kind == 'clue' and ledger.writing_capacity and ledger.text
    assert env.engine.step('A', 'write_on(wall_plaque, pen_b, Remember the sector seals)').valid
    inspected = env.engine.step('A', 'inspect(wall_plaque)')
    assert inspected.valid and ledger.text in inspected.result and 'Remember the sector seals' in inspected.result
    # Alternate tools execute the entire same witness, including every magnet case.
    env = MotiveRoomsEnv(room, turn_budget=200)
    for tick in case.metadata['reference']:
        action = tick['A'].replace('pen_a', 'pen_b').replace('magnet_a', 'magnet_b')
        outcomes = env.step_joint(dict(A=action, B='wait()'))
        assert all(o.valid and o.result != 'wrong' for o in outcomes.values())
    assert env.round_over and all(a.escaped for a in env.engine.agents.values())


@pytest.mark.parametrize('version', ['v1', 'v2', 'v3'])
def test_observations_hide_exact_requirements_answers_and_unrevealed_evidence(version):
    case = generate_exploration_episode(42, ConnectedRoomsConfig(1), version=4)
    env = MotiveRoomsEnv(case.room, observation_version=version)
    observation = env.observe('A')
    assert 'Accepted item IDs' not in observation
    assert 'locked: needs magnetic wand' not in observation
    assert 'writing_code' not in observation
    for sector in case.metadata['sectors']:
        for puzzle in sector['puzzles'][1:]:
            assert case.room.node(puzzle['evidence']).text not in observation
            assert puzzle['evidence'] not in observation
    plaque = case.room.node('wall_plaque')
    assert 'exit' not in (plaque.desc + plaque.text).lower()


@pytest.mark.parametrize('updates', [dict(writing_code='missing'), dict(writing_code=[]), dict(writing_capacity=0),
                                      dict(writing_capacity=2), dict(contents=()), dict(reveal_requirements='yes')])
def test_invalid_writing_puzzle_schema_is_rejected(updates):
    case = generate_exploration_episode(42, version=4)
    slate = next(n for n in case.room.nodes if n.writing_code)
    with pytest.raises(RoomValidationError):
        altered(case, slate.id, **updates)


def test_reproducible_rng_and_varied_dependency_order():
    before = random.getstate()
    cases = [generate_exploration_episode(seed, ConnectedRoomsConfig(16), version=4) for seed in range(10)]
    assert random.getstate() == before
    assert cases[0] == generate_exploration_episode(0, ConnectedRoomsConfig(16), version=4)
    assert len({tuple(p['family'] for p in c.metadata['sectors'][0]['puzzles']) for c in cases}) > 5


@pytest.mark.parametrize('condition', ['baseline', 'writing', 'writing_dials'])
def test_overlays_revalidate_certificates(condition):
    case = with_object_affordances(generate_exploration_episode(42, ConnectedRoomsConfig(16), version=4), condition)
    assert verify_quality_episode(case) == case.metadata['solvability_certificate']
    assert 'notebook' not in {node.id for node in case.room.nodes}
    assert 'notepad' not in {node.id for node in case.room.nodes}


def test_new_default_offline_evaluation_and_replay(tmp_path):
    config = yaml.safe_load(open('config/eval_exploration_reasoning_v4.yaml'))
    config.update(seeds=[42], progress=False)
    cases = load_cases(config, 'unused')
    assert len(cases[0][0].locations) == 16
    records = execute_plan(config, make_plan(config, cases, offline=True), tmp_path / 'batch', offline=True)
    assert len(records) == 1 and records[0]['metrics']['joint_escape']
    assert replay(records[0]['path']) == records[0]['metrics']


def test_browser_payload_does_not_filter_to_the_secret_correct_tool():
    from motiverooms.web_game import WebGame
    case = generate_exploration_episode(42, ConnectedRoomsConfig(1), version=4)
    game = WebGame(case.room, turn_budget=100)
    for item in ('pen_a', 'magnet_a'):
        assert game.engine.step('A', f'take({item})').valid
    cover = next(n for n in case.room.nodes if n.requires and n.requires.items)
    payload = game._node_payload('A', cover)
    assert {item['id'] for item in payload['usable_items']} == {'pen_a', 'magnet_a'}
    assert game._node_payload('A', case.room.node('final_exit'))['usable_items'] == []
    slate = next(n for n in case.room.nodes if n.writing_code)
    assert game._node_payload('A', slate)['status'] == 'Answer slate'
