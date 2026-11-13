"""Balanced v3 modules: three gates and eight non-movement actions per room.

Each room supplies a key, a tool challenge and a keypad safe. Code evidence
points to a matching emblem in another room. Equal structural difficulty is
intentional; equal empirical LLM difficulty still needs measured evaluation.
"""
from __future__ import annotations

import random

from motiverooms.connected_generator import ConnectedEpisode, ConnectedRoomsConfig, ROOM_NAMES
from motiverooms.schema import Item, Node, Passage, Requirement, Room
from motiverooms.varied_exploration import ReferenceRoute, SEARCH_FIXTURES

# Every template has identical dependency depth. Pen mechanisms are ordinary
# use(item, target) actions, while the same pen also supports write_on.
MECHANISMS = (
    ("pen", "ballpoint pen", "A carbon-copy pad with an unmarked top sheet. Its recessed guide can be traced with a pen."),
    ("pen", "ballpoint pen", "A narrow recessed release beside a paper compartment, about the width of a pen tip."),
    ("magnet", "magnetic wand", "A sealed glass tray with a steel catch that can slide along a channel."),
    ("solvent", "bottle of ink solvent", "A laminated card covered in a layer of soluble ink."),
)
SYMBOLS = ("sun", "moon", "star", "wave", "leaf", "flame", "eye", "crown",
           "key", "bell", "fish", "tree", "mountain", "feather", "shell", "diamond")


def generate_balanced_exploration_episode(seed: int, config: ConnectedRoomsConfig | None = None) -> ConnectedEpisode:
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    count = (config or ConnectedRoomsConfig()).num_rooms
    rng = random.Random(f"exploration-v3:{seed}")
    locations = {f"room_{i + 1}": f"{ROOM_NAMES[i % len(ROOM_NAMES)]} {i + 1}" for i in range(count)}
    ids = list(locations)
    symbols = list(SYMBOLS[:count]) + [f"crest_{i}" for i in range(17, count + 1)]
    rng.shuffle(symbols)
    fragments = [f"{rng.randrange(100):02d}" for _ in ids]
    # Unique four-digit intermediate codes, distinct from the final code even
    # in the two-room case. Deterministic rejection avoids accidental aliases.
    order = rng.sample(range(count), count)
    exit_code = "".join(fragments[i] for i in order)
    values = rng.sample([f"{n:04d}" for n in range(10000) if f"{n:04d}" != exit_code], count)
    codes = {f"code_{i + 1}": value for i, value in enumerate(values)}
    codes["exit_code"] = exit_code
    items, nodes, modules = {}, [], []
    templates = [i % len(MECHANISMS) for i in range(count)]
    rng.shuffle(templates)
    offset = rng.randrange(1, count) if count > 1 else 0

    def add(id, kind, desc, location, **kwargs):
        node = Node(id, "shared", kind, desc, location=location, **kwargs)
        nodes.append(node)
        return node

    for i, location in enumerate(ids):
        tag = i + 1
        source, drawer, challenge, clue, safe, fragment = (f"{name}_{tag}" for name in
            ("search", "drawer", "mechanism", "evidence", "safe", "fragment"))
        key = f"small_key_{tag}"
        kind, tool_name, description = MECHANISMS[templates[i]]
        tool = f"{kind}_{tag}"
        items[key] = Item(key, f"small key with a {symbols[i]} stamp")
        items[tool] = Item(tool, tool_name, writing_tool=kind == "pen")
        fixture = rng.choice(SEARCH_FIXTURES)
        add(source, "search", fixture.description, location, contents=(key,))
        add(drawer, "container", f"A drawer with a {symbols[i]} stamp beside its keyhole.", location,
            requires=Requirement(items=(key,)), contents=(tool,))
        add(challenge, "container", description, location,
            requires=Requirement(items=(tool,)), contents=(clue,))
        # Matching emblems provide evidence without naming an action or target ID.
        emblem = f"crest {tag}"
        add(clue, "clue", f"A card bearing {emblem}.", location, hidden=True, code=f"code_{tag}",
            writing_capacity=240)
        destination = ids[(i + offset) % count]
        add(safe, "container", f"A safe bearing {emblem} above a four-digit numeric keypad.", destination,
            requires=Requirement(code=f"code_{tag}"), contents=(fragment,))
        add(fragment, "clue", "A small engraved tile.", destination, hidden=True,
            text=f"{symbols[i]}: {fragments[i]}")
        modules.append(dict(location=location, source=source, key=key, drawer=drawer, tool=tool,
                            challenge=challenge, clue=clue, safe=safe, fragment=fragment,
                            destination=destination, template=templates[i], dependency_depth=3,
                            required_actions=8))
    add("wall_plaque", "clue", "A frieze of symbols.", rng.choice(ids),
        text=" → ".join(symbols[i] for i in order))
    add("final_exit", "door", f"The final exit has a numeric keypad with {len(exit_code)} digit positions.", ids[0],
        requires=Requirement(code="exit_code"))
    add("notebook", "scenery", "A notebook with blank pages.", ids[0], writing_capacity=1000)
    pairs = list(zip(ids, ids[1:]))
    if count > 2:
        pairs.append((ids[-1], ids[0]))
    # Ring plus short corridors: at most four neighbors, smaller routing cost
    # at sixteen rooms, and no unreachable prerequisites behind passage locks.
    if count >= 8:
        for i in range(count // 2):
            pairs.append((ids[i], ids[i + count // 2]))
    passages = tuple(Passage(f"passage_{i}", pair, "An open corridor.") for i, pair in enumerate(pairs, 1))
    route = ReferenceRoute(locations, passages)
    for module in modules:
        route.visit(module["location"])
        route.actions.extend((f"inspect({module['source']})", f"take({module['key']})",
                              f"use({module['key']}, {module['drawer']})", f"take({module['tool']})",
                              f"use({module['tool']}, {module['challenge']})", f"inspect({module['clue']})"))
    # Collect in physical room order to avoid repeated cross-map shuttling.
    for destination in ids:
        module = next(m for m in modules if m["destination"] == destination)
        route.visit(destination)
        code = codes[f"code_{modules.index(module) + 1}"]
        route.actions.extend((f"enter({code}, {module['safe']})", f"inspect({module['fragment']})"))
    route.act(next(n for n in nodes if n.id == "wall_plaque"), "inspect(wall_plaque)")
    route.visit(ids[0])
    route.actions.append(f"enter({exit_code}, final_exit)")
    rng.shuffle(nodes)
    room = Room(id=f"exploration_v3_{count}_{seed}", wings={"A": "building", "B": "building"},
                codes=codes, items=items, nodes=tuple(nodes), layout="shared", space="building",
                locations=locations, passages=passages, start_locations={"A": ids[0], "B": ids[0]})
    return ConnectedEpisode(room, dict(generator="exploration_rooms", generator_version=3, seed=seed,
        num_rooms=count, topology="open_ring_chords" if count >= 8 else "open_ring" if count > 2 else "open_chain",
        family="exploration_rooms", profile="balanced", split="generated", handoffs=[], modules=modules,
        reference=[{"A": action, "B": "wait()"} for action in route.actions], reference_actions=route.actions,
        reference_joint_steps=len(route.actions), recommended_turn_budget=len(route.actions) + max(24, count * 8),
        note="Equal structural depth and action count; empirical difficulty is not guaranteed. Reference is evaluator-only."))
