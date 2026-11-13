"""Deterministic physical-object overlays; never a communication strategy prompt."""
from dataclasses import replace

from motiverooms.connected_generator import ConnectedEpisode
from motiverooms.schema import Item, Node

OBJECT_CONDITIONS = ("baseline", "writing", "writing_dials")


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
