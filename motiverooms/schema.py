"""Room data structures and strict YAML validation.

The schema deliberately uses plain dataclasses.  They make room state easy to
inspect in a debugger and keep the environment independent of validation
frameworks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Literal, Mapping
import re

import yaml

AgentId = str
NodeKind = Literal["clue", "spot", "container", "door", "search", "scenery"]
RoomLayout = Literal["split", "shared"]
NodeZone = Literal["A", "B", "shared"]
NODE_KINDS = {"clue", "spot", "container", "door", "search", "scenery"}
ROOM_LAYOUTS = {"split", "shared"}
NODE_ZONES = {"A", "B", "shared"}


class RoomValidationError(ValueError):
    """Raised when a room cannot be represented or safely played."""


@dataclass(frozen=True)
class Item:
    id: str
    name: str
    writing_tool: bool = False
    activation_requires: str | None = None
    activation_result: str | None = None


@dataclass(frozen=True)
class Requirement:
    """Exactly one code or one-or-more interchangeable items."""

    code: str | None = None
    items: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Requirement":
        unknown = set(data) - {"code", "item"}
        if unknown:
            raise RoomValidationError(
                f"Unknown requirement field(s): {', '.join(sorted(unknown))}"
            )
        raw_items = data.get("item", [])
        if isinstance(raw_items, str):
            raw_items = [raw_items]
        if not isinstance(raw_items, list):
            raise RoomValidationError("Requirement 'item' must be a list")
        return cls(code=data.get("code"), items=tuple(raw_items))

    def to_dict(self) -> dict[str, Any]:
        if self.code is not None:
            return {"code": self.code}
        return {"item": list(self.items)}


@dataclass(frozen=True)
class Node:
    id: str
    wing: NodeZone
    kind: NodeKind
    desc: str
    hidden: bool = False
    code: str | None = None
    items: tuple[str, ...] = ()
    requires: Requirement | None = None
    contents: tuple[str, ...] = ()
    location: str | None = None
    text: str | None = None
    writing_capacity: int = 0
    dial_alphabet: str = ""
    dial_initial: str = ""
    reveal_requirements: bool = True
    writing_code: str | None = None
    writing_connections: tuple[str, ...] = ()
    prerequisites: tuple[str, ...] = ()
    inactive_desc: str = "The mechanism is inactive; check its connected systems."

    @property
    def is_writing_puzzle(self) -> bool:
        return self.writing_code is not None or bool(self.writing_connections)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Node":
        required = {"id", "wing", "kind", "desc"}
        missing = required - set(data)
        if missing:
            raise RoomValidationError(
                f"Node is missing field(s): {', '.join(sorted(missing))}"
            )
        allowed = required | {"hidden", "code", "items", "requires", "contents", "location", "text",
                              "writing_capacity", "dial_alphabet", "dial_initial", "reveal_requirements", "writing_code", "writing_connections", "prerequisites", "inactive_desc"}
        unknown = set(data) - allowed
        if unknown:
            raise RoomValidationError(
                f"Node {data['id']!r} has unknown field(s): "
                f"{', '.join(sorted(unknown))}"
            )

        requirement = data.get("requires")
        return cls(
            id=str(data["id"]),
            wing=data["wing"],
            kind=data["kind"],
            desc=str(data["desc"]),
            hidden=bool(data.get("hidden", False)),
            code=data.get("code"),
            items=tuple(data.get("items", ())),
            requires=(
                Requirement.from_dict(requirement)
                if isinstance(requirement, Mapping)
                else None
            ),
            contents=tuple(data.get("contents", ())),
            location=data.get("location"),
            text=data.get("text"),
            writing_capacity=data.get("writing_capacity", 0),
            dial_alphabet=data.get("dial_alphabet", ""),
            dial_initial=data.get("dial_initial", ""),
            reveal_requirements=data.get("reveal_requirements", True),
            writing_code=data.get("writing_code"),
            writing_connections=tuple(data.get("writing_connections", ())),
            prerequisites=tuple(data.get("prerequisites", ())),
            inactive_desc=data.get("inactive_desc", "The mechanism is inactive; check its connected systems."),
        )

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.id,
            "wing": self.wing,
            "kind": self.kind,
            "desc": self.desc,
        }
        if self.hidden:
            data["hidden"] = True
        if self.code is not None:
            data["code"] = self.code
        if self.items:
            data["items"] = list(self.items)
        if self.requires is not None:
            data["requires"] = self.requires.to_dict()
        if self.contents:
            data["contents"] = list(self.contents)
        if self.location is not None:
            data["location"] = self.location
        if self.text is not None:
            data["text"] = self.text
        if self.writing_capacity:
            data["writing_capacity"] = self.writing_capacity
        if not self.reveal_requirements:
            data["reveal_requirements"] = False
        if self.writing_code is not None:
            data["writing_code"] = self.writing_code
        if self.writing_connections:
            data["writing_connections"] = list(self.writing_connections)
        if self.prerequisites:
            data["prerequisites"] = list(self.prerequisites)
        if self.inactive_desc != "The mechanism is inactive; check its connected systems.":
            data["inactive_desc"] = self.inactive_desc
        if self.dial_alphabet:
            data.update(dial_alphabet=self.dial_alphabet, dial_initial=self.dial_initial)
        return data


@dataclass(frozen=True)
class Passage:
    """One bidirectional connection; unlocking either side opens the same lock."""

    id: str
    locations: tuple[str, str]
    desc: str
    requires: Requirement | None = None
    kind: ClassVar[Literal["passage"]] = "passage"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Passage":
        if not isinstance(data, Mapping):
            raise RoomValidationError("Passages must be mappings")
        if set(data) - {"id", "locations", "desc", "requires"}:
            raise RoomValidationError("Unknown passage field")
        if not {"id", "locations", "desc"} <= set(data):
            raise RoomValidationError("Passages require id, locations and desc")
        locations = data["locations"]
        if not isinstance(locations, (list, tuple)) or len(locations) != 2:
            raise RoomValidationError("Passages must connect exactly two locations")
        if "requires" in data and not isinstance(data["requires"], Mapping):
            raise RoomValidationError("Passage requirements must be mappings")
        return cls(id=data["id"], locations=tuple(locations), desc=data["desc"],
                   requires=Requirement.from_dict(data["requires"]) if "requires" in data else None)

    def to_dict(self) -> dict[str, Any]:
        data = dict(id=self.id, locations=list(self.locations), desc=self.desc)
        if self.requires is not None:
            data["requires"] = self.requires.to_dict()
        return data

    def other_location(self, location: str) -> str:
        if location not in self.locations:
            raise ValueError(f"Passage {self.id} is not adjacent to {location}")
        return self.locations[1] if location == self.locations[0] else self.locations[0]


@dataclass(frozen=True)
class Room:
    id: str
    wings: dict[AgentId, str]
    codes: dict[str, str]
    items: dict[str, Item]
    nodes: tuple[Node, ...]
    layout: RoomLayout = "split"
    space: str | None = None
    locations: dict[str, str] = field(default_factory=dict)
    passages: tuple[Passage, ...] = ()
    start_locations: dict[AgentId, str] = field(default_factory=dict)
    _nodes_by_id: dict[str, Node] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_nodes_by_id", {node.id: node for node in self.nodes})
        self.validate()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Room":
        required = {"id", "wings", "codes", "items", "nodes"}
        optional = {"layout", "space", "locations", "passages", "start_locations"}
        missing = required - set(data)
        if missing:
            raise RoomValidationError(
                f"Room is missing field(s): {', '.join(sorted(missing))}"
            )
        unknown = set(data) - required - optional
        if unknown:
            raise RoomValidationError(
                f"Room has unknown field(s): {', '.join(sorted(unknown))}"
            )

        raw_items = data["items"]
        if not isinstance(raw_items, Mapping):
            raise RoomValidationError("'items' must be a mapping")
        items = {
            str(item_id): Item(id=str(item_id), name=str(item_data["name"]),
                               writing_tool=item_data.get("writing_tool", False),
                               activation_requires=item_data.get("activation_requires"),
                               activation_result=item_data.get("activation_result"))
            for item_id, item_data in raw_items.items()
        }
        layout = str(data.get("layout", "split"))
        if layout not in ROOM_LAYOUTS:
            raise RoomValidationError(
                f"layout must be one of {', '.join(sorted(ROOM_LAYOUTS))}"
            )
        space = data.get("space")
        if space is not None:
            space = str(space)
        return cls(
            id=str(data["id"]),
            wings=dict(data["wings"]),
            codes={str(name): str(value) for name, value in data["codes"].items()},
            items=items,
            nodes=tuple(Node.from_dict(node) for node in data["nodes"]),
            layout=layout,  # type: ignore[arg-type]
            space=space,
            locations=dict(data.get("locations", {})),
            passages=tuple(Passage.from_dict(passage) for passage in data.get("passages", [])),
            start_locations=dict(data.get("start_locations", {})),
        )

    def node(self, node_id: str) -> Node:
        try:
            return self._nodes_by_id[node_id]
        except KeyError as error:
            raise KeyError(f"Unknown node: {node_id}") from error

    def nodes_in_wing(self, agent: AgentId) -> tuple[Node, ...]:
        return tuple(node for node in self.nodes if node.wing == agent)

    def nodes_for_agent(self, agent: AgentId) -> tuple[Node, ...]:
        if self.layout == "shared":
            return self.nodes
        return self.nodes_in_wing(agent)

    @property
    def is_shared(self) -> bool:
        return self.layout == "shared"

    def validate(self) -> None:
        errors: list[str] = []
        if not self.id:
            errors.append("Room id must not be empty")
        if self.is_shared:
            if not self.wings or any(not isinstance(agent, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", agent)
                                     for agent in self.wings):
                errors.append("Shared rooms require one or more agents with identifier IDs")
        elif not self.wings or set(self.wings) not in ({"A"}, {"A", "B"}):
            errors.append("Wings must contain A, and may optionally contain B")
        if any(not name for name in self.wings.values()):
            errors.append("Wing names must not be empty")
        if self.layout == "shared":
            if not self.space:
                errors.append("Shared layout requires a non-empty 'space' name")
            elif any(name != self.space for name in self.wings.values()):
                errors.append(
                    "In shared layout every agent entry in 'wings' must match 'space'"
                )

        code_values = list(self.codes.values())
        dial_codes = {n.requires.code for n in self.nodes if n.dial_alphabet and n.requires}
        if any(not isinstance(value, str) or not value or not value.isascii()
               or (not value.isalnum() if key in dial_codes else not value.isdigit())
               for key, value in self.codes.items()):
            errors.append("Every code must be a nonempty ASCII numeric string")
        if any(type(item.writing_tool) is not bool for item in self.items.values()):
            errors.append("Item writing_tool must be a boolean")
        if len(code_values) != len(set(code_values)):
            errors.append("Code values must be unique")

        node_ids = [node.id for node in self.nodes]
        if len(node_ids) != len(set(node_ids)):
            errors.append("Node ids must be unique")
        overlap = set(node_ids) & set(self.items)
        if overlap:
            errors.append(
                "Node and item ids must not overlap: " + ", ".join(sorted(overlap))
            )

        content_parents: dict[str, list[str]] = {}
        item_locations: dict[str, list[str]] = {
            item_id: [] for item_id in self.items
        }
        produced: dict[str, list[str]] = {}
        for item in self.items.values():
            if item.activation_requires is None and item.activation_result is None:
                continue
            if (not isinstance(item.activation_requires, str) or not isinstance(item.activation_result, str)
                    or item.activation_requires not in self.items or item.activation_result not in self.items
                    or len({item.id, item.activation_requires, item.activation_result}) != 3):
                errors.append(f"Item {item.id!r} activation requires distinct defined input and output items")
                continue
            produced.setdefault(item.activation_result, []).append(item.id)
        for item in self.items.values():
            seen, current = set(), item
            while isinstance(current.activation_result, str) and current.activation_result in self.items:
                if current.id in seen:
                    errors.append("Item activation recipes may not form cycles")
                    break
                seen.add(current.id)
                current = self.items[current.activation_result]
        for node in self.nodes:
            errors.extend(self._validate_node(node))
            for item_id in node.items:
                if item_id in item_locations:
                    item_locations[item_id].append(node.id)
            for content_id in node.contents:
                content_parents.setdefault(content_id, []).append(node.id)
                if content_id in item_locations:
                    item_locations[content_id].append(node.id)

        for node in self.nodes:
            parents = content_parents.get(node.id, [])
            if node.hidden and len(parents) != 1:
                errors.append(
                    f"Hidden node {node.id!r} must belong to exactly one container or searchable object"
                )
            if parents and not node.hidden:
                errors.append(
                    f"Contained node {node.id!r} must set hidden: true"
                )

        visited, visiting = set(), set()
        def visit_dependency(node_id):
            if node_id in visiting:
                errors.append("Mechanism prerequisites may not form cycles")
                return
            if node_id in visited:
                return
            visiting.add(node_id)
            for parent in self._nodes_by_id[node_id].prerequisites:
                if isinstance(parent, str) and parent in self._nodes_by_id:
                    visit_dependency(parent)
            visiting.remove(node_id)
            visited.add(node_id)
        for node in self.nodes:
            visit_dependency(node.id)

        for item_id, locations in item_locations.items():
            if len(locations) + len(produced.get(item_id, [])) != 1:
                errors.append(
                    f"Item {item_id!r} must have exactly one location or activation source"
                )

        if self.layout == "shared":
            doors = [node for node in self.nodes if node.kind == "door"]
            if len(doors) != 1:
                errors.append("Shared layout must contain exactly one exit door")
        else:
            for agent in self.wings:
                doors = [
                    node
                    for node in self.nodes
                    if node.wing == agent and node.kind == "door"
                ]
                if len(doors) != 1:
                    errors.append(f"Wing {agent} must contain exactly one door")

        if errors:
            raise RoomValidationError("; ".join(errors))
        self._validate_navigation()

    def _validate_navigation(self) -> None:
        if not self.locations:
            if self.passages or self.start_locations or any(n.location is not None for n in self.nodes):
                raise RoomValidationError("Navigation requires defined locations")
            return
        if not self.is_shared:
            raise RoomValidationError("Connected locations currently require a shared layout")
        for location, name in self.locations.items():
            if (not isinstance(location, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", location)
                    or not isinstance(name, str) or not name):
                raise RoomValidationError("Locations require identifier IDs and nonempty names")
        if set(self.start_locations) != set(self.wings) or any(
            not isinstance(location, str) or location not in self.locations
            for location in self.start_locations.values()
        ):
            raise RoomValidationError("Each agent requires a valid start location")
        if any(not isinstance(node.location, str) or node.location not in self.locations for node in self.nodes):
            raise RoomValidationError("Every node requires a defined location")
        for node in self.nodes:
            for child in node.contents:
                if child in self._nodes_by_id and self.node(child).location != node.location:
                    raise RoomValidationError("Containers and their child nodes must share a location")
        used_ids = set(self._nodes_by_id) | set(self.items)
        pairs = set()
        adjacency = {location: set() for location in self.locations}
        for passage in self.passages:
            if not isinstance(passage.id, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", passage.id):
                raise RoomValidationError("Passage IDs must be identifiers")
            if passage.id in used_ids or not passage.desc:
                raise RoomValidationError("Passages require unique IDs and nonempty descriptions")
            used_ids.add(passage.id)
            if len(passage.locations) != 2 or any(not isinstance(p, str) or p not in self.locations for p in passage.locations):
                raise RoomValidationError("Passages require two defined locations")
            pair = frozenset(passage.locations)
            if len(pair) != 2 or pair in pairs:
                raise RoomValidationError("Passages must connect distinct locations without duplicate edges")
            pairs.add(pair)
            if passage.requires is not None:
                errors = self._validate_requirement(f"Passage {passage.id!r}", passage.requires)
                if errors:
                    raise RoomValidationError("; ".join(errors))
            a, b = passage.locations
            adjacency[a].add(b)
            adjacency[b].add(a)
        reached, pending = set(), [next(iter(self.locations))]
        while pending:
            location = pending.pop()
            if location not in reached:
                reached.add(location)
                pending.extend(adjacency[location] - reached)
        if reached != set(self.locations):
            raise RoomValidationError("All locations must be connected")

    def _validate_node(self, node: Node) -> list[str]:
        errors: list[str] = []
        label = f"Node {node.id!r}"
        if not node.id or not node.desc:
            errors.append(f"{label} must have a non-empty id and description")
        if self.layout == "shared":
            if node.wing != "shared":
                errors.append(f"{label} must use wing: shared in a shared room")
        elif node.wing not in self.wings:
            errors.append(f"{label} uses undefined wing {node.wing!r}")
        if node.kind not in NODE_KINDS:
            errors.append(f"{label} has unsupported kind {node.kind!r}")
        if type(node.writing_capacity) is not int or not 0 <= node.writing_capacity <= 2000:
            errors.append(f"{label} writing_capacity must be an integer from 0 to 2000")
        elif node.writing_capacity and node.kind not in {"clue", "scenery"}:
            errors.append(f"{label} writable surfaces must be clue/scenery nodes")
        if type(node.reveal_requirements) is not bool:
            errors.append(f"{label} reveal_requirements must be a boolean")
        if node.writing_connections:
            from motiverooms.mechanism_text import parse_connections
            try:
                parse_connections("; ".join(node.writing_connections))
            except (ValueError, TypeError):
                errors.append(f"{label} has invalid writing_connections")
            if (node.writing_code is not None or node.kind != "scenery"
                    or type(node.writing_capacity) is not int or node.writing_capacity < 1 or not node.contents):
                errors.append(f"{label} connection puzzles require writable scenery, contents and no writing_code")
            if any(child in self.items for child in node.contents):
                errors.append(f"{label} writing puzzles reveal nodes, not inventory items")
        if not isinstance(node.inactive_desc, str) or not node.inactive_desc.strip():
            errors.append(f"{label} inactive_desc must be nonempty text")
        if any(not isinstance(parent, str) or parent not in self._nodes_by_id
               or parent == node.id for parent in node.prerequisites):
            errors.append(f"{label} prerequisites must reference other defined nodes")
        elif any(not (self._nodes_by_id[parent].requires or self._nodes_by_id[parent].is_writing_puzzle)
                 for parent in node.prerequisites):
            errors.append(f"{label} prerequisites must reference mechanisms")
        if all(isinstance(parent, str) for parent in node.prerequisites) and len(set(node.prerequisites)) != len(node.prerequisites):
            errors.append(f"{label} prerequisites must be distinct")
        if node.writing_code is not None:
            if (not isinstance(node.writing_code, str) or node.writing_code not in self.codes
                    or node.kind != "scenery" or type(node.writing_capacity) is not int
                    or node.writing_capacity <= 0 or not node.contents):
                errors.append(f"{label} writing_code requires a defined code, writable scenery and contents")
            elif len(self.codes[node.writing_code]) > node.writing_capacity:
                errors.append(f"{label} writing capacity must fit its answer")
            if any(child in self.items for child in node.contents):
                errors.append(f"{label} writing puzzles reveal nodes, not inventory items")
        if not isinstance(node.dial_alphabet, str) or not isinstance(node.dial_initial, str):
            errors.append(f"{label} dial fields must be strings")
        elif node.dial_alphabet or node.dial_initial:
            combination = self.codes.get(node.requires.code, "") if node.requires else ""
            if (node.kind != "container" or not node.requires or not node.requires.code
                    or not node.dial_alphabet or not node.dial_alphabet.isascii()
                    or not node.dial_alphabet.isalnum() or len(set(node.dial_alphabet)) != len(node.dial_alphabet)
                    or not 1 <= len(combination) <= 16 or len(node.dial_initial) != len(combination)
                    or not set(node.dial_initial + combination) <= set(node.dial_alphabet)):
                errors.append(f"{label} dials require a code-locked container, unique ASCII alphabet and matching initial value")

        if node.text is not None and (node.kind not in {"clue", "scenery"}
                                      or not isinstance(node.text, str) or not node.text.strip()):
            errors.append(f"{label} text requires a clue/scenery node and nonempty text")
        if node.kind == "clue":
            if (node.code is None) == (node.text is None):
                errors.append(f"{label} must define exactly one code reference or text")
            elif node.code is not None and node.code not in self.codes:
                errors.append(f"{label} must reference a defined code")
        elif node.code is not None:
            errors.append(f"{label} may not define 'code' unless it is a clue")

        if node.kind == "spot":
            for item_id in node.items:
                if item_id not in self.items:
                    errors.append(f"{label} contains unknown item {item_id!r}")
        elif node.items:
            errors.append(f"{label} may not define 'items' unless it is a spot")

        if node.kind in {"container", "door"}:
            if node.requires is None:
                errors.append(f"{label} must define a requirement")
            else:
                errors.extend(self._validate_requirement(label, node.requires))
        elif node.requires is not None:
            errors.append(
                f"{label} may not define 'requires' unless it is a container or door"
            )

        if node.kind in {"container", "search"} or node.is_writing_puzzle:
            valid_contents = set(self._nodes_by_id) | set(self.items)
            for content_id in node.contents:
                if content_id not in valid_contents:
                    errors.append(f"{label} contains unknown id {content_id!r}")
        elif node.contents:
            errors.append(
                f"{label} may not define 'contents' unless it is a container or searchable object"
            )
        return errors

    def _validate_requirement(
        self, node_label: str, requirement: Requirement
    ) -> list[str]:
        has_code = requirement.code is not None
        has_items = bool(requirement.items)
        if has_code == has_items:
            return [f"{node_label} must require exactly one code or item list"]
        if has_code and requirement.code not in self.codes:
            return [f"{node_label} requires unknown code {requirement.code!r}"]
        unknown_items = set(requirement.items) - set(self.items)
        if unknown_items:
            return [
                f"{node_label} requires unknown item(s): "
                + ", ".join(sorted(unknown_items))
            ]
        return []

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.id,
            "wings": dict(self.wings),
            "codes": dict(self.codes),
            "items": {
                item_id: {"name": item.name, **({"writing_tool": True} if item.writing_tool else {})}
                | (dict(activation_requires=item.activation_requires, activation_result=item.activation_result)
                   if item.activation_requires is not None else {})
                for item_id, item in self.items.items()
            },
            "nodes": [node.to_dict() for node in self.nodes],
        }
        if self.layout != "split":
            data["layout"] = self.layout
        if self.space is not None:
            data["space"] = self.space
        if self.locations:
            data.update(locations=dict(self.locations), start_locations=dict(self.start_locations),
                        passages=[passage.to_dict() for passage in self.passages])
        return data


def load_room(path: str | Path) -> Room:
    """Load and validate one room from YAML."""

    with Path(path).open(encoding="utf-8") as room_file:
        data = yaml.safe_load(room_file)
    if not isinstance(data, Mapping):
        raise RoomValidationError("Room YAML must contain a mapping at its root")
    return Room.from_dict(data)


def dump_room(room: Room, path: str | Path) -> None:
    """Write a room in a deterministic, human-readable YAML representation."""

    with Path(path).open("w", encoding="utf-8") as room_file:
        yaml.safe_dump(
            room.to_dict(),
            room_file,
            sort_keys=False,
            allow_unicode=True,
        )
