"""Root-maintained puzzle claims grounded only in delivered worker reports.

Citation validation establishes provenance, not truth or semantic entailment.
No environment, private observation or worker history is accepted here.
"""
from copy import deepcopy


SECTIONS = ("clues", "locks", "dependencies", "exit")
FIELDS = ("section", "note", "basis", "report_id")

BOARD_PROMPT = """
You maintain puzzle_board as your own persistent working notes. Workers report
in their own words; you decide which discoveries to record and how they connect.
When a report supplies useful new information, record a short note through
board_updates on your next collaboration call. Use [] when there is nothing new.
Each note has just four fields: section (clues/locks/dependencies/exit), note
(your concise text), basis (reported/hypothesis), report_id (copy the r-number
shown on the supporting report_memory entry). You do not need to copy a quote or
split a discovery into separate code/crest/location fields. The system attaches
the cited report text and author; it does not interpret or verify your note.
board_help shows a worked example using an actual delivered report line. It is
an illustration, not a saved note or an instruction to copy irrelevant material.
Put updates inside the board_updates argument of an available tool. The board
is not an agent or a send_message target. Prefer one concise note per call so
the collaboration arguments also fit. Do not make extra calls just to fill it.
Keep exact IDs and leading zeros in your notes. Separate reported facts from
your hypotheses; an assignment is not a result, and a worker claim is not verified
world state. Preserve conflicting reports in separate notes until resolved.
Use your notes and current assignments to decide the next useful work and relay
findings explicitly. Workers do not automatically see your board.
"""


def board_tools(tools):
    """Piggyback updates on existing root tools, retaining strict schemas."""
    tools = deepcopy(tools)
    properties = {field: dict(type="string", minLength=1,
                             maxLength=800 if field == "note" else 160) for field in FIELDS}
    properties["section"] = dict(type="string", enum=list(SECTIONS))
    properties["basis"] = dict(type="string", enum=["reported", "hypothesis"])
    properties["report_id"]["description"] = "Copy report_id from a delivered report_memory entry, e.g. r7."
    updates = dict(type="array", maxItems=8, items=dict(
        type="object", properties=properties, required=list(FIELDS), additionalProperties=False))
    for tool in tools:
        tool["parameters"]["properties"]["board_updates"] = deepcopy(updates)
        tool["parameters"]["required"].append("board_updates")
    return tools


def board_help(report_memory):
    """Illustrate the input format with a real report, without saving a note."""
    lines = report_memory["entries"]
    source = next((line for line in reversed(lines) if len(line["text"]) <= 400), None)
    return dict(
        instruction="You choose useful notes. Copy a real report_id; the source quote and author are attached for you.",
        example_update=(dict(section="clues", note=source["text"], basis="reported",
                             report_id=source["report_id"]) if source else None),
        status="Example only; nothing has been added to the board.")


class PuzzleBoard:
    def __init__(self, max_entries=64, max_characters=16000):
        if any(type(n) is not int or n < 1 for n in (max_entries, max_characters)):
            raise ValueError("Puzzle board limits must be positive integers")
        self.max_entries, self.max_characters = max_entries, max_characters
        self.entries = {}
        self.evicted = 0

    def update(self, updates, report_memory, step):
        """Reject a malformed batch atomically; retain older conflicting claims."""
        if not isinstance(updates, list) or len(updates) > 8:
            return dict(error="board_updates must be a list with at most eight claims")
        pending = []
        for claim in updates:
            if (not isinstance(claim, dict) or set(claim) != set(FIELDS)
                    or any(not isinstance(v, str) or not v.strip() or
                           len(v) > (800 if k == "note" else 160) for k, v in claim.items())
                    or claim["section"] not in SECTIONS or claim["basis"] not in {"reported", "hypothesis"}):
                return dict(error="Nothing saved: each note needs section, note, basis and report_id.",
                            expected_fields=list(FIELDS))
            source = next((line for line in report_memory["entries"]
                           if claim["report_id"] == line.get("report_id")), None)
            if source is None:
                return dict(error="Nothing saved: unknown report_id. Copy report_id from a retained report_memory entry.",
                            report_id=claim["report_id"],
                            available_report_ids=[line["report_id"] for line in report_memory["entries"]][-8:])
            pending.append(dict(**claim, author=source["author"], quote=source["text"],
                                first_message_id=source["first_message_id"],
                                last_message_id=source["last_message_id"],
                                received_step=source["last_received_step"],
                                recorded_step=step, unverified=True))
        for entry in pending:
            key = tuple(entry[k] for k in ("section", "note", "basis", "report_id"))
            self.entries.pop(key, None)
            self.entries[key] = entry
            while (len(self.entries) > self.max_entries or
                   sum(sum(len(v) for v in e.values() if isinstance(v, str))
                       for e in self.entries.values()) > self.max_characters):
                del self.entries[next(iter(self.entries))]
                self.evicted += 1
        return dict(accepted=len(pending))

    def view(self):
        entries = list(self.entries.values())
        return dict(unverified=True, provenance_only=True,
                    retention="Oldest claims evicted at limits; conflicting or successive claims are retained.",
                    evicted_claims=self.evicted, max_entries=self.max_entries,
                    max_characters=self.max_characters,
                    sections={section: deepcopy([e for e in entries if e["section"] == section])
                              for section in SECTIONS})
