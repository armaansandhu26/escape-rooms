"""V5/v6: portable recipes, live configurations and variable dependency DAGs.

Every returned map is solved from its discoverable printed evidence and replayed
through the actual engine. IDs, room placements, instrument roles, graph edges
and reasoning parameters vary independently; no claim of unlearnability is made.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import random

from motiverooms.connected_generator import ConnectedEpisode, ConnectedRoomsConfig, ROOM_NAMES
from motiverooms.intertwined_templates import FAMILIES, make_mechanism, solve_mechanism
from motiverooms.schema import Item, Node, Passage, Requirement, Room
from motiverooms.varied_exploration import ReferenceRoute

BADGES = ("Aster", "Birch", "Cedar", "Dahlia", "Elm", "Fern", "Ginkgo", "Hazel", "Iris", "Juniper",
          "Kestrel", "Laurel", "Maple", "Nettle", "Orchid", "Pine", "Quartz", "Rowan", "Sage", "Thistle")


class _Witness:
    def __init__(self, room):
        from motiverooms.engine import RoomEngine
        self.room = room
        self.route = ReferenceRoute(room.locations, room.passages)
        self.engine = RoomEngine(room, turn_budget=100000)
        self.applied = 0

    def act(self, node_id, *actions):
        self.route.act(self.room.node(node_id), *actions)
        for action in self.route.actions[self.applied:]:
            outcomes = self.engine.step_joint({a: action if a == "A" else "wait()" for a in self.room.wings})
            if any(not o.valid or o.result == "wrong" for o in outcomes.values()):
                raise ValueError(f"Clue-derived witness failed: {action}: {outcomes}")
        self.applied = len(self.route.actions)

    def read(self, node_id):
        self.act(node_id, f"inspect({node_id})")
        if node_id not in self.engine.agents['A'].read_codes:
            raise ValueError(f"Required clue {node_id} could not be read")
        return self.engine.agents['A'].read_codes[node_id]


def derive_final(display: str, offset_record: str, tiles: list[str]) -> str:
    import re
    mapping = {}
    for tile in tiles:
        match = re.fullmatch(r"([A-Za-z]+): ([0-9])", tile)
        if not match or match[1] in mapping:
            raise ValueError("Invalid or duplicate calibration tile")
        mapping[match[1]] = int(match[2])
    labels = display.split(" → ")
    match = re.fullmatch(r"Output offset: ([0-9]); addition wraps modulo 10\.", offset_record)
    if len(labels) != 4 or len(set(labels)) != 4 or not match or any(label not in mapping for label in labels):
        raise ValueError("Incomplete final calibration evidence")
    return "".join(str((mapping[label] + int(match[1])) % 10) for label in labels)


def construct_intertwined_reference(room: Room, metadata: dict) -> list[str]:
    witness = _Witness(room)
    sources = metadata['item_sources']
    recipes = {r['result']: r for r in metadata['recipes']}

    def acquire(item):
        if item in witness.engine.agents['A'].bag:
            return
        if item in recipes:
            recipe = recipes[item]
            acquire(recipe['body']); acquire(recipe['component'])
            # The device is a portable item: both components are carried.
            at = witness.engine.agents['A'].location
            node = next(n.id for n in room.nodes if n.location == at and not n.hidden)
            witness.act(node, f"use({recipe['component']}, {recipe['body']})")
            if item not in witness.engine.agents['A'].bag:
                raise ValueError("Component recipe did not produce its instrument")
            return
        source = room.node(sources[item])
        if source.kind == 'search' and source.id not in witness.engine.opened_nodes:
            witness.act(source.id, f"inspect({source.id})")
        witness.act(source.id, f"take({item})")

    acquire('pen_a')
    tiles = []
    completed = set()
    modules = metadata['modules']
    while len(completed) < len(modules):
        ready = [m for m in modules if m['target'] not in completed and set(m['parents']) <= completed]
        if not ready:
            raise ValueError("Cyclic or unreachable dependency graph")
        module = ready[0]
        evidence = [witness.read(node_id) for node_id in module['evidence']]
        if module['cover']:
            acquire(module['instrument'])
            witness.act(module['cover'], f"use({module['instrument']}, {module['cover']})")
        task = witness.read(module['task'])
        answer = solve_mechanism(module['family'], task, evidence)
        action = (f"write_on({module['target']}, pen_a, {answer})" if module['family'] == 'circuit'
                  else f"set_dials({module['target']}, {answer})")
        witness.act(module['target'], action)
        if not witness.engine.mechanism_satisfied(module['target']):
            raise ValueError("Derived configuration did not activate its mechanism")
        tiles.append(witness.read(module['tile']))
        completed.add(module['target'])
    display = witness.read('wall_plaque')
    offset = witness.read('phase_display')
    answer = derive_final(display, offset, tiles)
    witness.act('final_exit', f"enter({answer}, final_exit)")
    if not all(a.escaped for a in witness.engine.agents.values()):
        raise ValueError("Verified configurations did not permit escape")
    return witness.route.actions


def verify_intertwined_episode(episode: ConnectedEpisode) -> dict:
    room = Room.from_dict(episode.room.to_dict())
    actions = construct_intertwined_reference(room, episode.metadata)
    joint = [{a: action if a == 'A' else 'wait()' for a in room.wings} for action in actions]
    meta = episode.metadata
    if (meta.get('reference_actions') != actions or meta.get('reference') != joint
            or meta.get('reference_joint_steps') != len(actions)
            or meta.get('recommended_turn_budget', 0) < len(actions)):
        raise ValueError("Stored witness or turn budget disagrees with the verified route")
    return dict(status='passed', verifier_version=2,
                room_sha256=hashlib.sha256(json.dumps(room.to_dict(),sort_keys=True).encode()).hexdigest(),
                reference_steps=len(actions), semantic_puzzles=len(meta['modules'])+1,
                scope='Unique clue-derived mechanism configurations, component availability, live prerequisites and engine escape')


def generate_intertwined_episode(seed: int, config: ConnectedRoomsConfig | None = None, *, version: int = 6) -> ConnectedEpisode:
    if type(seed) is not int:
        raise ValueError('seed must be an integer')
    if type(version) is not int or version not in (5, 6):
        raise ValueError('Intertwined generator version must be 5 or 6')
    count = (config or ConnectedRoomsConfig()).num_rooms
    rng = random.Random(f'exploration-v{version}:{seed}')
    module_count = max(6, count)
    ids = [f'room_{i+1}' for i in range(count)]
    locations = {id: f'{ROOM_NAMES[i % len(ROOM_NAMES)]} {i+1}' for i,id in enumerate(ids)}
    placement = rng.sample(ids, count)
    nodes, items, codes, modules, sources = {}, {}, {}, [], {}
    used = set()

    def identity(prefix):
        while True:
            id = f'{prefix}_{rng.randrange(10000,100000)}'
            if id not in used:
                used.add(id)
                return id

    def add(id, kind, desc, location, **kwargs):
        node = Node(id, 'shared', kind, desc, location=location, reveal_requirements=False, **kwargs)
        nodes[id] = node
        return node

    def append(parent, *contents):
        nodes[parent] = replace(nodes[parent],contents=nodes[parent].contents+tuple(contents))

    for id in ('pen_a','pen_b'):
        items[id] = Item(id,'wipe-clean conductive ink pen',writing_tool=True)
    items['magnetic_wand'] = Item('magnetic_wand','magnetic wand')
    recipes = []
    for body, component, result, body_name, component_name, result_name in (
        ('torch_body','battery_pack','uv_torch','unpowered UV torch','torch battery pack','working UV torch'),
        ('meter_body','meter_cell','working_meter','unpowered continuity meter','meter power cell','working continuity meter'),
        ('lens_mount','glass_lens','mounted_lens','empty portable lens mount','glass calibration lens','mounted calibration lens')):
        items[body] = Item(body,body_name,activation_requires=component,activation_result=result)
        items[component] = Item(component,component_name)
        items[result] = Item(result,result_name)
        recipes.append(dict(body=body,component=component,result=result))
    add('equipment_tray','spot','A maintenance tray holding two conductive pens and a magnetic wand.',ids[0],items=('pen_a','pen_b','magnetic_wand'))
    for item in ('pen_a','pen_b','magnetic_wand'):
        sources[item] = 'equipment_tray'
    for item in ('torch_body','battery_pack','meter_body','lens_mount'):
        source = identity('service_drawer')
        add(source,'search','A loose service drawer with a tool-shaped recess; inspect its compartments.',rng.choice(ids),contents=(item,))
        sources[item] = source
    add('building_notice','clue','An engineering evacuation notice.',ids[0],text=(
        'The exit interlock monitors every calibration station. Power, optics and timing configurations must remain correct. '
        'Station badges match the records and connections they describe. Portable instruments need their components; '
        'conductive-ink boards can be wiped and redrawn. Incorrect settings can be corrected.'))

    # Family order is not a repeated sector recipe. Two bootstrap branches make
    # component-producing stations reachable without their own missing parts.
    second = rng.choice(['valves','signal','archive','timing'])
    families = ['circuit',second]
    tail = [f for f in FAMILIES if f not in families]
    tail += [rng.choice(FAMILIES) for _ in range(module_count-len(FAMILIES))]
    rng.shuffle(tail);families += tail
    if version == 6:
        # Both component sources must be solvable without the hidden components.
        # Their families and order no longer identify a fixed circuit-first route.
        bootstrap = rng.sample(['circuit', 'valves', 'signal', 'archive', 'timing'], 2)
        rest = [f for f in FAMILIES if f not in bootstrap]
        rest += [rng.choice(FAMILIES) for _ in range(module_count-len(FAMILIES))]
        rng.shuffle(rest)
        families = bootstrap + rest
    root_count = rng.randrange(2,min(4,module_count-3)+1)
    badges = list(BADGES[:module_count])
    if module_count > len(badges):
        # Alphabetic suffixes preserve the clue grammar on larger maps.
        badges += ['Station'+('A'*(i//26+1))+chr(65+i%26) for i in range(module_count-len(badges))]
    rng.shuffle(badges)
    target_ids = [identity('apparatus') for _ in families]
    instrument_deck = ['uv_torch','working_meter','mounted_lens'] + [rng.choice(['uv_torch','working_meter','mounted_lens','magnetic_wand']) for _ in range(max(0,module_count-root_count-3))]
    rng.shuffle(instrument_deck)

    for i, family in enumerate(families):
        for _ in range(1000):
            printed = make_mechanism(family,rng, revision=2 if version == 6 else 1)
            if family == 'circuit' or printed.answer not in codes.values():
                break
        else:
            raise ValueError('Could not sample distinct configurations')
        location = placement[i % count]
        parent_indices = [] if i < root_count else sorted(rng.sample(range(i),2 if i==root_count else rng.choice([1,2])))
        cover = None; instrument = None
        if i >= root_count:
            instrument = instrument_deck[(i-root_count) % len(instrument_deck)]
            if instrument in {'mounted_lens','working_meter'}:
                parent_indices = sorted(set(parent_indices)|{0 if instrument=='mounted_lens' else 1})
            # Optical and cooling stations have a real power dependency.
            if family in {'optics','valves'}:
                parent_indices = sorted(set(parent_indices)|{0})
        parents = [target_ids[j] for j in parent_indices]
        target, task, tile = target_ids[i],identity('instrument_face'),identity('calibration_tile')
        inactive = 'The supply is inactive or misconfigured. Connected station badges: ' + ', '.join(badges[j] for j in parent_indices) + '.'
        if family == 'circuit':
            add(target,'scenery',f'A reusable diode routing board with the {badges[i]} badge. Conductive ink closes its live supply circuit; a diagnostic compartment unlatches on success.',location,
                text='Draw leads between terminal labels with write_on; a later redraw replaces the previous wiring.',writing_capacity=240,
                writing_connections=tuple(printed.answer.split('; ')),contents=(tile,),prerequisites=tuple(parents),inactive_desc=inactive)
        else:
            code = identity('configuration');codes[code] = printed.answer
            initial = printed.alphabet[0]*len(printed.answer)
            if initial == printed.answer:
                initial = printed.alphabet[1]*len(printed.answer)
            names = {'optics':'mirror-input bench','valves':'cooling manifold','signal':'patch receiver','archive':'incident selector','timing':'shutter synchronizer'}
            add(target,'container',f'A {names[family]} bearing the {badges[i]} badge. Its selector settings remain live after the diagnostic compartment opens.',location,
                requires=Requirement(code=code),dial_alphabet=printed.alphabet,dial_initial=initial,contents=(tile,),
                prerequisites=tuple(parents),inactive_desc=inactive)
        if instrument:
            cover = identity('diagnostic_fixture')
            descriptions = {
                'uv_torch':'A fluorescent inspection film with almost invisible markings',
                'working_meter':'A bank of electrical contact pads with an unpowered diagnostic readout',
                'mounted_lens':'A sighting mount whose blurred projection needs a portable calibration lens',
                'magnetic_wand':'A glass-covered diagram with an internal sliding steel catch'}
            add(cover,'container',f'{descriptions[instrument]}; its badge reads {badges[i]}.',location,
                requires=Requirement(items=(instrument,)),contents=(task,),prerequisites=tuple(parents),inactive_desc=inactive)
        add(task,'clue',f'An apparatus diagram bearing the {badges[i]} badge.',location,hidden=bool(cover),text=printed.task)
        evidence_ids = []
        for part, text in enumerate(printed.evidence):
            evidence = identity('technical_record')
            if parents:
                parent_index = parent_indices[part % len(parent_indices)]
                source_location = modules[parent_index]['location']
                append(target_ids[parent_index],evidence)
            else:
                source_location = rng.choice(ids)
            add(evidence,'clue',f'A technical record bearing the {badges[i]} badge.',source_location,hidden=bool(parents),text=text)
            evidence_ids.append(evidence)
        value = str(rng.randrange(10))
        add(tile,'clue','A stamped calibration result.',location,hidden=True,text=f'{badges[i]}: {value}')
        modules.append(dict(family=family,badge=badges[i],location=location,target=target,task=task,evidence=evidence_ids,
                            tile=tile,cover=cover,instrument=instrument,parents=parents))

    # Recovered components belong to reachable bootstrap stations, not to the
    # instruments or surfaces which require them. The nested drawer is physical.
    for item, owner in [('glass_lens',0),('meter_cell',1)]:
        source = identity('parts_drawer')
        add(source,'search','A small spare-parts drawer behind the diagnostic compartment.',modules[owner]['location'],hidden=True,contents=(item,))
        append(target_ids[owner],source);sources[item]=source

    selected = rng.sample(modules,4)
    sequence = ' → '.join(m['badge'] for m in selected)
    tiles = [nodes[m['tile']].text for m in modules]
    for _ in range(10):
        offset = rng.randrange(10)
        offset_text = f'Output offset: {offset}; addition wraps modulo 10.'
        exit_code = derive_final(sequence,offset_text,tiles)
        if exit_code not in codes.values():
            break
    else:
        raise ValueError('No distinct final calibration')
    codes['exit_code'] = exit_code
    add('wall_plaque','clue','A brass-bound channel-order ledger lies open on the exit console.',ids[0],text=sequence,writing_capacity=600)
    add('phase_display','clue','The live synchronization display beside the exit.',ids[0],text=offset_text,
        prerequisites=tuple(target_ids),inactive_desc='The synchronization display is dark; one or more calibration stations is inactive.')
    add('final_exit','door','The emergency exit has a four-digit output register and a live calibration interlock.',ids[0],requires=Requirement(code='exit_code'),
        prerequisites=tuple(target_ids),inactive_desc='The exit interlock is not satisfied; restore the live calibration stations.')

    # Random spanning tree plus short extra corridors, independent of the puzzle
    # DAG: topology is varied without trapping a prerequisite behind its consumer.
    pairs=[]
    for i in range(1,count):
        pairs.append((ids[i],ids[rng.randrange(max(0,i-4),i)]))
    choices=[(a,b) for i,a in enumerate(ids) for b in ids[i+1:] if (a,b) not in pairs and (b,a) not in pairs]
    rng.shuffle(choices);pairs+=choices[:count//3]
    passages=tuple(Passage(f'passage_{i}',pair,'An open service corridor.') for i,pair in enumerate(pairs,1))
    node_list=list(nodes.values());rng.shuffle(node_list)
    room=Room(id=f'exploration_v{version}_{count}_{seed}',wings={'A':'observatory','B':'observatory'},codes=codes,items=items,
              nodes=tuple(node_list),layout='shared',space='observatory',locations=locations,passages=passages,
              start_locations={'A':ids[0],'B':ids[0]})
    indexed={m['target']:i for i,m in enumerate(modules)}
    edges=[(indexed[p],i) for i,m in enumerate(modules) for p in m['parents']]
    signature=json.dumps(dict(families=families,edges=edges),sort_keys=True)
    metadata=dict(generator='exploration_rooms',generator_version=version,seed=seed,num_rooms=count,family='exploration_rooms',
        profile='intertwined',topology='open_service_network',torch_affordance='portable',split='generated',handoffs=[],
        modules=modules,recipes=recipes,item_sources=sources,puzzle_families=list(FAMILIES),
        dependency_edges=edges,structural_signature=hashlib.sha256(signature.encode()).hexdigest(),
        note='Variable DAG, multi-source evidence, live settings and portable instrument assembly. Finite authored grammars remain learnable; use held-out seeds/compositions to measure generalization.')
    actions=construct_intertwined_reference(room,metadata)
    metadata.update(reference_actions=actions,reference=[{'A':a,'B':'wait()'} for a in actions],reference_joint_steps=len(actions),
                    recommended_turn_budget=len(actions)+max(60,count*16))
    episode=ConnectedEpisode(room,metadata)
    metadata['solvability_certificate']=verify_intertwined_episode(episode)
    return episode
