#!/usr/bin/env python3
"""Save a verified v6 map (or historical v5) with one or two agents."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from motiverooms.connected_generator import ConnectedRoomsConfig
from motiverooms.intertwined_exploration import generate_intertwined_episode, verify_intertwined_episode
from motiverooms.schema import dump_room


def save_generated_map(path: Path, *, seed: int, num_rooms: int=16, agents: int=2, version: int=6):
    if agents not in (1,2):
        raise ValueError('agents must be 1 or 2')
    metadata_path=path.with_suffix('.metadata.json')
    if path.exists() or metadata_path.exists():
        raise FileExistsError('Choose a new output path; a room or its metadata already exists')
    case=generate_intertwined_episode(seed,ConnectedRoomsConfig(num_rooms),version=version)
    if agents==1:
        room=replace(case.room,id=case.room.id+'_solo',wings={'A':case.room.space},start_locations={'A':case.room.start_locations['A']})
        metadata=dict(case.metadata,reference=[{'A':a} for a in case.metadata['reference_actions']])
        case=replace(case,room=room,metadata=metadata)
        metadata['solvability_certificate']=verify_intertwined_episode(case)
    path.parent.mkdir(parents=True,exist_ok=True)
    dump_room(case.room,path)
    metadata_path.write_text(json.dumps(case.metadata,indent=2)+'\n')
    return case


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-rooms',type=int,default=16)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--agents',type=int,choices=[1,2],default=2)
    parser.add_argument('--version',type=int,choices=[5,6],default=6)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    case=save_generated_map(args.output,seed=args.seed,num_rooms=args.num_rooms,agents=args.agents,version=args.version)
    print(f'Verified {args.num_rooms}-room map with {args.agents} agent(s): {args.output.resolve()}')
    print(f"Reference actions: {case.metadata['reference_joint_steps']}; recommended turn budget: {case.metadata['recommended_turn_budget']}")
    print('The metadata sidecar contains evaluator solutions; do not supply it to an agent.')


if __name__=='__main__':main()
