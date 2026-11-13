"""V5: executable seeds, graph variation and adversarial live-state checks."""
from copy import deepcopy
from dataclasses import replace
import random

import pytest
import yaml

from motiverooms.actions import parse_action
from motiverooms.connected_generator import ConnectedRoomsConfig
from motiverooms.engine import RoomEngine
from motiverooms.env import MotiveRoomsEnv
from motiverooms.experiment import replay
from motiverooms.exploration_generator import generate_exploration_episode
from motiverooms.intertwined_exploration import generate_intertwined_episode, verify_intertwined_episode
from motiverooms.intertwined_templates import FAMILIES, make_mechanism, solve_mechanism
from motiverooms.mechanism_text import parse_connections
from motiverooms.object_affordances import with_object_affordances
from motiverooms.schema import Room, RoomValidationError
from scripts.evaluate import execute_plan, load_cases, make_plan
from scripts.rollout_llm import load_episode, parse_args


@pytest.mark.parametrize('count', [1,2,3,4,6,8,12,16,20])
def test_seed_sweep_semantic_and_engine_verified(count):
    for seed in range(20):
        c=generate_exploration_episode(seed,ConnectedRoomsConfig(count),version=5)
        assert c.metadata['generator_version']==5
        assert c.metadata['solvability_certificate']['status']=='passed'
        assert Room.from_dict(c.room.to_dict())==c.room
        modules=c.metadata['modules']
        assert len(modules)==max(6,count)
        assert set(m['location'] for m in modules)==set(c.room.locations)
        assert set(m['family'] for m in modules)==set(FAMILIES)
        assert set(m['instrument'] for m in modules)>={'uv_torch','working_meter','mounted_lens'}
        assert any(len(m['parents'])>=2 for m in modules)
        assert sum(not m['parents'] for m in modules)>=2
        assert len(c.room.codes['exit_code'])==4
        # Independent environment replay also verifies the recommended budget.
        env=MotiveRoomsEnv(c.room,turn_budget=c.metadata['recommended_turn_budget'])
        for tick in c.metadata['reference']:
            outcomes=env.step_joint(tick)
            assert all(o.valid and o.result!='wrong' for o in outcomes.values())
        assert all(a.escaped for a in env.engine.agents.values())
        assert {t['result'] for t in env.engine.item_transformations}=={'uv_torch','working_meter','mounted_lens'}


@pytest.mark.parametrize('family',FAMILIES)
def test_each_template_has_unique_clue_derived_configuration_and_needs_both_records(family):
    for seed in range(40):
        p=make_mechanism(family,random.Random(seed))
        assert solve_mechanism(family,p.task,p.evidence)==p.answer
        for missing in range(2):
            with pytest.raises(ValueError):
                solve_mechanism(family,p.task,[p.evidence[1-missing]])


def test_hand_authored_optical_and_circuit_solutions():
    assert solve_mechanism('optics','Screen target: E N W S.',
        ['Clockwise rotation: 90 degrees.','Horizontal reflection: yes. Channel order: reversed.'])=='ENWS'
    task='A1>B2 [copper]\nB2>C3 [copper]\nA1>D4 [copper]\nD4>C3 [copper]'
    records=['Feed: A1; return: C3. Usable coating: copper.','Failed link: D4>C3.']
    assert solve_mechanism('circuit',task,records)=='A1-B2; B2-C3'
    with pytest.raises(ValueError,match='2 solutions'):
        solve_mechanism('circuit',task,['Feed: A1; return: C3. Usable coating: copper.','Failed link: X1>Y2.'])
    assert parse_connections('b2-a1, c3-b2')==parse_connections('A1-B2; B2-C3')
    with pytest.raises(ValueError):parse_connections('A1-B2; B2-A1')


def execute_prefix(case):
    engine=RoomEngine(case.room,turn_budget=2000)
    for a in case.metadata['reference_actions'][:-1]:
        r=engine.step('A',a)
        assert r.valid and r.result!='wrong',(a,r)
    return engine


def test_live_circuit_and_optics_can_be_broken_and_restored_without_losing_solvability():
    case=generate_intertwined_episode(42,ConnectedRoomsConfig(1),version=5);engine=execute_prefix(case)
    door=case.room.node('final_exit');code=case.room.codes['exit_code']
    assert engine.prerequisites_met(door)
    circuit=case.room.node(case.metadata['modules'][0]['target'])
    result=engine.step('A',f'write_on({circuit.id}, pen_a, A1-Z9)')
    assert result.valid and 'does not accept' in result.result
    assert not engine.prerequisites_met(door)
    action=parse_action(f'enter({code}, final_exit)')
    assert engine.action_rejection_reason('A',action)
    assert not engine.step('A',action).valid
    display=engine.step('A','inspect(phase_display)')
    assert case.room.node('phase_display').text not in display.result
    # Semantically identical connections can be reversed and reordered.
    leads=['-'.join(reversed(lead.split('-'))) for lead in reversed(circuit.writing_connections)]
    assert engine.step('A',f'write_on({circuit.id}, pen_a, {"; ".join(leads)})').valid
    assert engine.prerequisites_met(door)
    optical=next(case.room.node(m['target']) for m in case.metadata['modules'] if m['family']=='optics')
    correct=case.room.codes[optical.requires.code]
    wrong='NNNN' if correct!='NNNN' else 'SSSS'
    assert engine.step('A',f'set_dials({optical.id}, {wrong})').valid
    assert not engine.prerequisites_met(door)
    assert not engine.step('A',f'enter({code}, final_exit)').valid
    assert engine.step('A',f'set_dials({optical.id}, {correct})').valid
    assert engine.step('A',f'enter({code}, final_exit)').valid
    assert all(a.escaped for a in engine.agents.values())


def test_final_code_cannot_bypass_unsolved_stations():
    c=generate_intertwined_episode(42,ConnectedRoomsConfig(1),version=5);engine=RoomEngine(c.room,100)
    assert not engine.step('A',f"enter({c.room.codes['exit_code']}, final_exit)").valid
    assert not any(a.escaped for a in engine.agents.values())


def test_dependencies_are_acyclic_and_schema_rejects_self_or_missing_references():
    c=generate_intertwined_episode(42,ConnectedRoomsConfig(1),version=5);nodes=list(c.room.nodes)
    module=c.metadata['modules'][0];target=c.room.node(module['target'])
    for prereqs in [(target.id,),('does_not_exist',),('building_notice',)]:
        with pytest.raises(RoomValidationError):
            replace(c.room,nodes=tuple(replace(n,prerequisites=prereqs) if n.id==target.id else n for n in nodes))
    dependent=next(m for m in c.metadata['modules'] if target.id in m['parents'])
    with pytest.raises(RoomValidationError,match='cycles'):
        replace(c.room,nodes=tuple(replace(n,prerequisites=(dependent['target'],)) if n.id==target.id else n for n in nodes))


def test_seed_changes_composition_edges_placement_and_reasoning_parameters():
    before=random.getstate()
    cases=[generate_intertwined_episode(seed,ConnectedRoomsConfig(16),version=5) for seed in range(30)]
    assert random.getstate()==before
    assert cases[0]==generate_intertwined_episode(0,ConnectedRoomsConfig(16),version=5)
    assert len({c.metadata['structural_signature'] for c in cases})==30
    assert len({c.metadata['modules'][0]['location'] for c in cases})>8
    assert len({tuple(c.room.passages) for c in cases})==30


def test_verifier_detects_corrupted_clues_missing_component_and_wrong_configuration():
    c=generate_intertwined_episode(42,ConnectedRoomsConfig(1),version=5)
    optical=next(c.room.node(m['target']) for m in c.metadata['modules'] if m['family']=='optics')
    codes=dict(c.room.codes);codes[optical.requires.code]='AAAA'
    with pytest.raises(RoomValidationError):replace(c.room,codes=codes)
    # A different valid configuration must be rejected by the execution proof.
    codes[optical.requires.code]='NNNN' if c.room.codes[optical.requires.code]!='NNNN' else 'SSSS'
    with pytest.raises(ValueError):verify_intertwined_episode(replace(c,room=replace(c.room,codes=codes)))
    m=c.metadata['modules'][0];clue=m['evidence'][0]
    broken=replace(c.room,nodes=tuple(replace(n,text='Incomplete record.') if n.id==clue else n for n in c.room.nodes))
    with pytest.raises(ValueError):verify_intertwined_episode(replace(c,room=broken))
    metadata=deepcopy(c.metadata);metadata['item_sources']['battery_pack']=metadata['item_sources']['glass_lens']
    with pytest.raises(ValueError):verify_intertwined_episode(replace(c,metadata=metadata))


@pytest.mark.parametrize('condition',['baseline','writing','writing_dials'])
def test_object_conditions_and_alternate_conductive_pen_preserve_verified_solution(condition):
    case=with_object_affordances(generate_intertwined_episode(42,ConnectedRoomsConfig(4),version=5),condition)
    assert verify_intertwined_episode(case)==case.metadata['solvability_certificate']
    env=MotiveRoomsEnv(case.room,turn_budget=case.metadata['recommended_turn_budget'])
    for tick in case.metadata['reference']:
        tick={a:text.replace('pen_a','pen_b') for a,text in tick.items()}
        assert all(o.valid and o.result!='wrong' for o in env.step_joint(tick).values())
    assert env.round_over


def test_native_tools_expose_no_connection_answers_or_prerequisite_ids():
    c=generate_intertwined_episode(42,ConnectedRoomsConfig(1),version=5)
    for version in ['v1','v2','v3']:
        env=MotiveRoomsEnv(c.room,observation_version=version)
        obs=env.observe('A')
        assert 'writing_connections' not in obs and 'Accepted item IDs' not in obs
        assert 'prerequisites' not in obs
        circuit=c.room.node(c.metadata['modules'][0]['target'])
        assert '; '.join(circuit.writing_connections) not in obs
    assert env.object_affordances==('write_on','set_dials')


def test_default_cli_and_offline_batch_replay(tmp_path):
    room,meta=load_episode(parse_args(['--num-rooms','16','--seed','42']))
    assert meta['generator_version']==6 and len(room.locations)==16
    config=yaml.safe_load(open('config/eval_exploration_intertwined_v5.yaml'));config.update(seeds=[42],progress=False)
    cases=load_cases(config,'unused')
    records=execute_plan(config,make_plan(config,cases,offline=True),tmp_path/'batch',offline=True)
    assert records[0]['metrics']['joint_escape']
    assert replay(records[0]['path'])==records[0]['metrics']


def test_saved_single_agent_map_has_a_reverified_certificate(tmp_path):
    from scripts.gen_intertwined import save_generated_map
    from motiverooms.schema import load_room
    path=tmp_path/'solo.yaml'
    case=save_generated_map(path,seed=42,num_rooms=16,agents=1)
    assert tuple(case.room.wings)==('A',)
    assert load_room(path)==case.room
    assert all(set(tick)=={'A'} for tick in case.metadata['reference'])
    assert verify_intertwined_episode(case)==case.metadata['solvability_certificate']
    with pytest.raises(FileExistsError):save_generated_map(path,seed=1,num_rooms=16,agents=1)
