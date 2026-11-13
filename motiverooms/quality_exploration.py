"""V4: themed dependency chains, semantic clue checks and engine-verified escape.

Four reasoning families form each sector. Earlier puzzles reveal evidence for
later ones; all four results feed a sector cabinet. Sector results feed a short
final code. Open navigation prevents accidental spatial dependency deadlocks.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
import random

from motiverooms.connected_generator import ConnectedEpisode, ConnectedRoomsConfig
from motiverooms.puzzle_templates import FAMILIES, make_printed_puzzle, solve_printed_puzzle, solve_symbol_sequence
from motiverooms.schema import Item, Node, Passage, Requirement, Room
from motiverooms.varied_exploration import ReferenceRoute

SECTORS = ("Aurora", "Meridian", "Zenith", "Horizon")
SPACES = ("Specimen Archive", "Signal Gallery", "Calibration Lab", "Service Workshop")
MOTIFS = ("comet", "orbit", "lens", "prism")


def construct_reference(room: Room, metadata: dict) -> list[str]:
    """Build a witness from printed evidence, not from the room's accepted codes."""
    route = ReferenceRoute(room.locations, room.passages)
    route.actions.extend(("take(pen_a)", "take(magnet_a)"))
    final_tiles = []
    for sector in metadata["sectors"]:
        tiles = []
        for puzzle in sector["puzzles"]:
            evidence, task, target = (room.node(puzzle[key]) for key in ("evidence", "task", "target"))
            route.act(evidence, f"inspect({evidence.id})")
            if puzzle["cover"]:
                cover = room.node(puzzle["cover"])
                route.act(cover, f"use(magnet_a, {cover.id})")
            route.act(task, f"inspect({task.id})")
            answer = solve_printed_puzzle(puzzle["family"], task.text, evidence.text)
            action = (f"write_on({target.id}, pen_a, {answer})" if target.writing_code
                      else f"enter({answer}, {target.id})")
            route.act(target, action)
            tile = room.node(puzzle["tile"])
            route.act(tile, f"inspect({tile.id})")
            tiles.append(tile.text)
        sequence, target, tile = (room.node(sector[key]) for key in ("sequence", "target", "tile"))
        route.act(sequence, f"inspect({sequence.id})")
        answer = solve_symbol_sequence(sequence.text, tiles)
        route.act(target, f"enter({answer}, {target.id})")
        route.act(tile, f"inspect({tile.id})")
        final_tiles.append(tile.text)
    sequence = room.node("wall_plaque")
    route.act(sequence, "inspect(wall_plaque)")
    answer = solve_symbol_sequence(sequence.text, final_tiles)
    route.act(room.node("final_exit"), f"enter({answer}, final_exit)")
    return route.actions


def verify_quality_episode(episode: ConnectedEpisode) -> dict:
    """Fail closed if clue-derived actions cannot actually escape this exact room.

    Rebuild the witness instead of trusting a saved reference. This checks text
    semantics, hidden evidence reachability, item availability and lock answers.
    It proves an escape route exists, not that every possible action succeeds.
    """
    from motiverooms.engine import RoomEngine

    room = Room.from_dict(episode.room.to_dict())
    actions = construct_reference(room, episode.metadata)
    engine = RoomEngine(room, turn_budget=len(actions) + 1)
    for index, action in enumerate(actions):
        outcomes = engine.step_joint({"A": action, "B": "wait()"})
        if any(not outcome.valid or outcome.result == "wrong" for outcome in outcomes.values()):
            raise ValueError(f"Generated room failed verification at step {index + 1}: {action}: {outcomes}")
    if not all(agent.escaped for agent in engine.agents.values()):
        raise ValueError("Generated room's clue-derived witness did not escape")
    expected_joint = [{"A": action, "B": "wait()"} for action in actions]
    if (episode.metadata.get("reference_actions") != actions
            or episode.metadata.get("reference") != expected_joint
            or episode.metadata.get("reference_joint_steps") != len(actions)
            or episode.metadata.get("recommended_turn_budget", 0) < len(actions)):
        raise ValueError("Stored reference disagrees with clue-derived witness")
    return dict(verifier_version=1, status="passed", reference_steps=len(actions),
                semantic_puzzles=sum(len(s["puzzles"]) + 1 for s in episode.metadata["sectors"]) + 1,
                room_sha256=hashlib.sha256(json.dumps(room.to_dict(), sort_keys=True).encode()).hexdigest(),
                scope="Unique template answers from printed clues; executable escape through actual engine")


def generate_quality_exploration_episode(seed: int, config: ConnectedRoomsConfig | None = None) -> ConnectedEpisode:
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    count = (config or ConnectedRoomsConfig()).num_rooms
    rng = random.Random(f"exploration-v4:{seed}")
    sector_count = math.ceil(count / 4)
    labels = [SECTORS[i] if i < len(SECTORS) else f"Annex{chr(65 + i - len(SECTORS))}" for i in range(sector_count)]
    ids = [f"room_{i + 1}" for i in range(count)]
    # Evenly distribute small maps; each sector always retains its four puzzle
    # families, sharing rooms when fewer than four physical rooms are available.
    sizes = [count // sector_count + (i < count % sector_count) for i in range(sector_count)]
    groups, cursor, locations = [], 0, {}
    for label, size in zip(labels, sizes):
        group = ids[cursor:cursor + size]
        cursor += size
        groups.append(group)
        for i, location in enumerate(group):
            locations[location] = f"{label} {SPACES[i]}"
    nodes, codes, sectors = {}, {}, []
    used_ids = set()

    def identity(prefix):
        while True:
            value = f"{prefix}_{rng.randrange(10000, 100000)}"
            if value not in used_ids:
                used_ids.add(value)
                return value

    def add(id, kind, desc, location, **kwargs):
        node = Node(id, "shared", kind, desc, location=location, reveal_requirements=False, **kwargs)
        nodes[id] = node
        return node

    items = {id: Item(id, name, writing_tool=id.startswith("pen")) for id, name in (
        ("pen_a", "wipe-clean ink pen"), ("pen_b", "wipe-clean ink pen"),
        ("magnet_a", "magnetic wand"), ("magnet_b", "magnetic wand"))}
    add("equipment_tray", "spot", "A maintenance tray holding two pens and two magnetic wands.", ids[0], items=tuple(items))
    add("building_notice", "clue", "An observatory evacuation notice.", ids[0],
        text="The emergency exit awaits the observatory's sector certificates. Each sector has four calibration stations and a certificate cabinet. Portable maintenance tools may be reused throughout the building.")

    for label, group in zip(labels, groups):
        families = rng.sample(list(FAMILIES), 4)
        motifs = rng.sample(list(MOTIFS), 4)
        # Unequal labels prevent object IDs from encoding clue-to-lock matches.
        puzzles = []
        for i, family in enumerate(families):
            for attempt in range(1000):
                printed = make_printed_puzzle(family, rng)
                if printed.answer not in codes.values():
                    break
            else:
                raise ValueError("Could not generate distinct station answers")
            location = group[i % len(group)]
            badge = f"{label} / {motifs[i]}"
            task, evidence, target, tile = (identity(prefix) for prefix in ("display", "record", "station", "tile"))
            code_id = identity("solution")
            codes[code_id] = printed.answer
            cover = identity("glass_case") if family == "substitution" else None
            add(task, "clue", f"A display carrying the {badge} badge.", location,
                hidden=cover is not None, text=printed.task)
            if cover:
                add(cover, "container", f"A glass case carrying the {badge} badge. A steel catch slides inside a narrow channel, beyond finger reach.", location,
                    requires=Requirement(items=("magnet_a", "magnet_b")), contents=(task,))
            if family == "spatial":
                add(target, "scenery", f"A tracing slate carrying the {badge} badge. Its optical reader accepts four digits copied from a calibration path. Wipe-clean ink can be replaced; a latch protects the result compartment.", location,
                    text="A north arrow and four blank answer boxes are printed beside the reader. Trace the plate's digits onto these boxes with a pen.",
                    writing_capacity=80, writing_code=code_id, contents=(tile,))
            else:
                desc = {"ordering": "A specimen rack with four numbered wheels, left to right",
                        "substitution": "A receiver with a four-digit numeric keypad",
                        "comparison": "A service panel with a four-digit numeric keypad"}[family]
                add(target, "container", f"{desc}; its badge reads {badge}. A small result compartment sits below.", location,
                    requires=Requirement(code=code_id), contents=(tile,),
                    **(dict(dial_alphabet="0123456789", dial_initial="0000") if family == "ordering" else {}))
            # The first evidence sheet is visible elsewhere in the sector. Each
            # later sheet is inside the previous station, constructing a DAG.
            evidence_location = group[(i + 1) % len(group)] if i == 0 else nodes[puzzles[-1]["target"]].location
            add(evidence, "clue", f"A technical record carrying the {badge} badge.", evidence_location,
                hidden=i > 0, text=printed.evidence)
            if i:
                previous = nodes[puzzles[-1]["target"]]
                nodes[previous.id] = replace(previous, contents=previous.contents + (evidence,))
            puzzles.append(dict(family=family, task=task, evidence=evidence, target=target,
                                tile=tile, cover=cover, badge=badge, location=location,
                                depends_on=puzzles[-1]["target"] if i else None))
        sequence, cabinet, certificate = (identity(prefix) for prefix in ("frieze", "cabinet", "certificate"))
        symbol_order = rng.sample(motifs, 4)
        for attempt in range(1000):
            digits = dict(zip(motifs, rng.sample(list("0123456789"), 4)))
            combination = "".join(digits[symbol] for symbol in symbol_order)
            if combination not in codes.values():
                break
        else:
            raise ValueError("Could not generate a distinct sector answer")
        for puzzle, motif in zip(puzzles, motifs):
            add(puzzle["tile"], "clue", f"An engraved result tile carrying the {label} seal.", puzzle["location"],
                hidden=True, text=f"{motif}: {digits[motif]}")
        add(sequence, "clue", f"A frieze above the {label} certificate cabinet.", group[-1], text=" → ".join(symbol_order))
        code_id = identity("solution")
        codes[code_id] = combination
        add(cabinet, "container", f"The {label} certificate cabinet has four numbered slots, left to right, above its numeric keypad.", group[-1],
            requires=Requirement(code=code_id), contents=(certificate,))
        sectors.append(dict(label=label, locations=group, puzzles=puzzles, sequence=sequence, target=cabinet, tile=certificate))

    final_order = rng.sample(labels, len(labels))
    for attempt in range(1000):
        width = max(4, sector_count)
        digits = {label: "".join(str(rng.randrange(10)) for _ in range(width // sector_count + (i < width % sector_count)))
                  for i, label in enumerate(labels)}
        exit_code = "".join(digits[label] for label in final_order)
        if exit_code not in codes.values():
            break
    else:
        raise ValueError("Could not generate a distinct exit answer")
    codes["exit_code"] = exit_code
    for sector in sectors:
        add(sector["tile"], "clue", "An observatory sector certificate.", nodes[sector["target"]].location,
            hidden=True, text=f"{sector['label']}: {digits[sector['label']]}")
    add("wall_plaque", "clue", "A brass-bound sector-order ledger lies open on a reading stand.", ids[0],
        text=" → ".join(final_order), writing_capacity=600)
    add("final_exit", "door", f"The emergency exit has a numeric keypad with {len(exit_code)} digit positions.", ids[0],
        requires=Requirement(code="exit_code"))
    # Small loops inside sectors, connected by a central corridor. No clue is
    # trapped behind the door it explains, and every physical room has a station.
    pairs = []
    for group in groups:
        pairs.extend(zip(group, group[1:]))
        if len(group) > 2:
            pairs.append((group[-1], group[0]))
    pairs.extend((groups[0][0], group[0]) for group in groups[1:])
    passages = tuple(Passage(f"passage_{i}", pair, "An open observatory corridor.") for i, pair in enumerate(pairs, 1))
    node_list = list(nodes.values())
    rng.shuffle(node_list)
    room = Room(id=f"exploration_v4_{count}_{seed}", wings={"A": "observatory", "B": "observatory"},
                codes=codes, items=items, nodes=tuple(node_list), layout="shared", space="observatory",
                locations=locations, passages=passages, start_locations={"A": ids[0], "B": ids[0]})
    metadata = dict(generator="exploration_rooms", generator_version=4, seed=seed, num_rooms=count,
                    topology="sector_loops", torch_affordance="not_applicable", family="exploration_rooms", profile="reasoning", split="generated",
                    handoffs=[], sectors=sectors, puzzle_families=list(FAMILIES),
                    note="Four families per sector, evidence dependencies, short final synthesis. Verified solvability is not a guarantee of equal empirical difficulty.")
    actions = construct_reference(room, metadata)
    metadata.update(reference_actions=actions, reference=[{"A": action, "B": "wait()"} for action in actions],
                    reference_joint_steps=len(actions), recommended_turn_budget=len(actions) + max(40, count * 12))
    episode = ConnectedEpisode(room, metadata)
    metadata["solvability_certificate"] = verify_quality_episode(episode)
    return episode
