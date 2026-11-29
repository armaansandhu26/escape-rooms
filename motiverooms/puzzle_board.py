"""Root-maintained puzzle claims grounded only in delivered worker reports.

Citation validation establishes provenance, not truth or semantic entailment.
No environment, private observation or worker history is accepted here.
"""
from copy import deepcopy


SECTIONS = ("clues", "locks", "dependencies", "exit")
FIELDS = ("section", "subject", "attribute", "value", "basis", "message_id", "quote")

BOARD_PROMPT = """
Maintain puzzle_board through board_updates on your existing collaboration calls.
Use [] when there is no new evidence; do not spend a separate call maintaining it.
Prefer one short claim per call to leave room for the collaboration arguments.
Each update is one small claim: section (clues/locks/dependencies/exit), subject
(reported object ID), attribute, value (string), basis (reported/hypothesis),
message_id and an exact quote from that delivered report_memory line.
Examples of attributes: code, crest, room, holder, prerequisite, status, symbol,
order, attempted_code, rejected_code. Keep codes as strings with leading zeros.
Record clue code and crest separately under the same source object. Record each
lock's reported crest and room under its lock ID. Never infer a crest from an ID's
numeric suffix. A proposed clue-to-lock match is a hypothesis, not an observation.
Record a reported rejection under that lock's rejected_code; do not repeat it
without new evidence. Preserve conflicting claims and request clarification only
when the conflict blocks an action. Entries remain attributed worker claims;
citations do not establish truth. Only report an opened lock when a worker reports
the actual result, never because you assigned or proposed opening it.
Use current_assignments and workers for requested work and lifecycle status;
neither establishes physical progress. Resume existing workers with missing
prerequisites or new evidence before creating duplicate searchers. Relay exact
source/crest/code/target mappings, with unknowns explicit. Ask workers to report
exact clue text, object IDs, locations, held prerequisites and actual tool outcomes
at useful milestones, rather than narrating every action.
"""


def board_tools(tools):
    """Piggyback updates on existing root tools, retaining strict schemas."""
    tools = deepcopy(tools)
    properties = {field: dict(type="string", minLength=1,
                             maxLength=400 if field == "quote" else 160) for field in FIELDS}
    properties["section"] = dict(type="string", enum=list(SECTIONS))
    properties["basis"] = dict(type="string", enum=["reported", "hypothesis"])
    updates = dict(type="array", maxItems=8, items=dict(
        type="object", properties=properties, required=list(FIELDS), additionalProperties=False))
    for tool in tools:
        tool["parameters"]["properties"]["board_updates"] = deepcopy(updates)
        tool["parameters"]["required"].append("board_updates")
    return tools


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
                           len(v) > (400 if k == "quote" else 160) for k, v in claim.items())
                    or claim["section"] not in SECTIONS or claim["basis"] not in {"reported", "hypothesis"}):
                return dict(error="Malformed board claim; use the board_updates schema")
            source = next((line for line in report_memory["entries"]
                           if claim["message_id"] in {line["first_message_id"], line["last_message_id"]}
                           and claim["quote"] in line["text"]), None)
            if source is None:
                return dict(error="Board citation must quote a retained delivered worker report",
                            message_id=claim["message_id"])
            pending.append(dict(**claim, author=source["author"], received_step=source["last_received_step"],
                                recorded_step=step, unverified=True))
        for entry in pending:
            key = tuple(entry[k] for k in ("section", "subject", "attribute", "value", "basis", "author"))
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
        conflicts = {}
        for entry in entries:
            if entry["basis"] == "reported":
                key = (entry["section"], entry["subject"], entry["attribute"])
                conflicts.setdefault(key, set()).add(entry["value"])
        return dict(unverified=True, provenance_only=True,
                    retention="Oldest claims evicted at limits; conflicting or successive claims are retained.",
                    evicted_claims=self.evicted, max_entries=self.max_entries,
                    max_characters=self.max_characters,
                    sections={section: deepcopy([e for e in entries if e["section"] == section])
                              for section in SECTIONS},
                    differing_claims=[dict(section=k[0], subject=k[1], attribute=k[2], values=sorted(v))
                                      for k, v in conflicts.items() if len(v) > 1])
