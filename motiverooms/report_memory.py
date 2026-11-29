"""Bounded, attributed quotations of messages actually delivered to root."""
from copy import deepcopy


class ReportMemory:
    """Deduplicate exact report lines without interpreting them as world state.

    No environment or worker conversation is accepted here. New claims do not
    overwrite older conflicting claims: both retain their provenance and age.
    """

    def __init__(self, max_entries=96, max_characters=16000):
        if any(type(n) is not int or n < 1 for n in (max_entries, max_characters)):
            raise ValueError("Report memory limits must be positive integers")
        self.max_entries = max_entries
        self.max_characters = max_characters
        self._entries = {}
        self._sequence = 0
        self.evicted = 0

    def record(self, messages, step):
        for message in messages:
            for line in message["content"].splitlines():
                if not line.strip():
                    continue
                key = (message["author"], line)
                previous = self._entries.pop(key, {})
                if not previous:
                    self._sequence += 1
                self._entries[key] = dict(
                    report_id=previous.get("report_id", f"r{self._sequence}"),
                    author=message["author"], text=line, kind=message["kind"],
                    first_message_id=previous.get("first_message_id", message["id"]),
                    last_message_id=message["id"],
                    first_received_step=previous.get("first_received_step", step),
                    last_received_step=step)
                while (len(self._entries) > self.max_entries or
                       sum(len(e["text"]) for e in self._entries.values()) > self.max_characters):
                    del self._entries[next(iter(self._entries))]
                    self.evicted += 1

    def view(self, *, include_ids=False):
        entries = deepcopy(list(self._entries.values()))
        if not include_ids:
            for entry in entries:
                entry.pop("report_id")
        return dict(unverified=True, retention="Oldest distinct report lines are evicted at the limits.",
                    max_entries=self.max_entries, max_characters=self.max_characters,
                    evicted_lines=self.evicted, entries=entries)
