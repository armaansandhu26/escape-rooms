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
    nodes += [Node("writing_tray", "shared", "spot", "A shallow tray.", items=("pen",), location=start),
              Node("notepad", "shared", "scenery", "A notepad with blank pages.",
                   location=start, writing_capacity=240)]
    items = dict(room.items, pen=Item("pen", "ink pen", writing_tool=True))
    return ConnectedEpisode(replace(room, nodes=tuple(nodes), items=items), metadata)
