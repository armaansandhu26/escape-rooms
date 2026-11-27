"""Deterministic physical-object overlays; never a communication strategy prompt."""
from dataclasses import replace
from copy import deepcopy
import re

from motiverooms.connected_generator import ConnectedEpisode
from motiverooms.schema import Item, Node

OBJECT_CONDITIONS = ("baseline", "writing", "writing_dials")


def with_writing_station(episode: ConnectedEpisode) -> ConnectedEpisode:
    """Give existing required v3 clues writable paper forms, without new hints."""
    room = episode.room
    if not room.is_shared or episode.metadata.get("generator_version") != 3 or len(room.locations) < 3:
        raise ValueError("Puzzle writing materials require v3 with at least three rooms")
    mapping = dict(evidence_1="shipping_receipt", evidence_2="notepad",
                   evidence_3="calendar_annotation", wall_plaque="notebook")
    if {"shipping_receipt", "notepad", "calendar_annotation"} & {n.id for n in room.nodes}:
        raise ValueError("Writing station identifiers already exist")
    descriptions = {
        "evidence_1": "A shipping receipt with space in the margins.",
        "evidence_2": "A notepad with a printed entry and blank space below.",
        "evidence_3": "A calendar page with a printed annotation and blank margins.",
        "wall_plaque": "An open notebook containing a frieze of symbols, with blank space below.",
    }
    nodes = []
    for node in room.nodes:
        if node.id == "notebook":
            continue  # The order clue now supplies the puzzle-relevant notebook.
        changes = dict(id=mapping.get(node.id, node.id),
                       contents=tuple(mapping.get(child, child) for child in node.contents))
        if node.id in mapping:
            changes.update(desc=descriptions[node.id] + (" " + node.desc if node.id != "wall_plaque" else ""),
                           writing_capacity=1000 if node.id == "wall_plaque" else 240)
        nodes.append(replace(node, **changes))
    pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, mapping)) + r")\b")
    def rewrite(action):
        return pattern.sub(lambda match: mapping[match.group()], action)
    metadata = deepcopy(episode.metadata)
    metadata.update(writing_station=True, puzzle_paper_ids=list(mapping.values()))
    metadata["reference_actions"] = [rewrite(action) for action in metadata["reference_actions"]]
    metadata["reference"] = [{agent: rewrite(action) for agent, action in tick.items()}
                             for tick in metadata["reference"]]
    for module in metadata["modules"]:
        module["clue"] = mapping.get(module["clue"], module["clue"])
    return ConnectedEpisode(replace(room, nodes=tuple(nodes)), metadata)


def with_object_affordances(episode: ConnectedEpisode, condition: str = "baseline") -> ConnectedEpisode:
    """Keep puzzle clues, accepted codes, reference route and RNG draws unchanged."""
    if condition not in OBJECT_CONDITIONS:
        raise ValueError(f"object_condition must be one of {OBJECT_CONDITIONS}")
    metadata = dict(episode.metadata, object_condition=condition)
    if condition == "baseline":
        return ConnectedEpisode(episode.room, metadata)
    room = episode.room
    if not room.is_shared:
        raise ValueError("Object experiments require a shared-layout room")
    reserved = {"pen", "writing_tray", "notepad"}
    if reserved & (set(room.items) | {n.id for n in room.nodes}):
        raise ValueError("Object overlay identifiers already exist")
    start = next(iter(room.start_locations.values()), None)
    paper_ids = {"shipping_receipt", "calendar_annotation"}
    nodes = [replace(n, writing_capacity=240) if n.id in paper_ids else n for n in room.nodes]
    has_native_writing = (
        any(item.writing_tool for item in room.items.values())
        and any(node.writing_capacity and not node.is_writing_puzzle for node in nodes)
    )
    if condition == "writing_dials":
        candidates = [n for n in nodes if n.kind == "container" and n.requires and n.requires.code]
        if not candidates:
            raise ValueError("The dial condition requires an existing code-locked container")
        target = next((n for n in candidates if n.id == "document_safe"), candidates[0])
        alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        initial = "0" * len(room.codes[target.requires.code])
        nodes = [replace(n, dial_alphabet=alphabet, dial_initial=initial,
                         desc=n.desc.replace("numeric keypad", "character wheel lock")) if n.id == target.id else n
                 for n in nodes]
        metadata["adjustable_lock"] = target.id
    items = dict(room.items)
    if not has_native_writing:
        nodes += [Node("writing_tray", "shared", "spot", "A shallow tray.", items=("pen",), location=start),
                  Node("notepad", "shared", "scenery", "A notepad with blank pages.",
                       location=start, writing_capacity=240)]
        items["pen"] = Item("pen", "ink pen", writing_tool=True)
    result = ConnectedEpisode(replace(room, nodes=tuple(nodes), items=items), metadata)
    if "solvability_certificate" in metadata:
        if metadata.get("generator_version") in {5, 6}:
            from motiverooms.intertwined_exploration import verify_intertwined_episode
            metadata["solvability_certificate"] = verify_intertwined_episode(result)
        else:
            from motiverooms.quality_exploration import verify_quality_episode
            metadata["solvability_certificate"] = verify_quality_episode(result)
    return result
