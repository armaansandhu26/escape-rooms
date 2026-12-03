"""Extract a compact index of numerical puzzle clues from delivered reports."""

import re


_LOCK = r"(?:safe|door|lock|exit)(?:_\w+)?|\w+_(?:safe|door|lock|exit)"
_CODE = r"(?<!\d)\d{2,12}(?!\d)"
_REJECTED_PAIR = re.compile(
    rf"\b({_LOCK})\b[^.\n]{{0,48}}?\bcode\s+[\"']?({_CODE})[\"']?"
    rf"\s+(?:was\s+)?(?:wrong|failed|rejected)\b"
    rf"|\bcode\s+[\"']?({_CODE})[\"']?[^.\n]{{0,50}}?"
    rf"\b(?:failed|was rejected|was wrong)\s+(?:on|at|by|for)\s+({_LOCK})\b",
    re.IGNORECASE,
)
_REJECTED_CODE = re.compile(rf"\bcode\s+[\"']?({_CODE})[\"']?\s+(?:was\s+)?(?:wrong|failed|rejected)\b", re.IGNORECASE)
_REJECTED_LIST = re.compile(rf"\bsuggested codes failed\s*\(({_CODE}(?:,\s*{_CODE})+)\)", re.IGNORECASE)
_CREST_CODE = re.compile(
    rf"\b(evidence_\w+)\b[^.\n]{{0,65}}?\bcrest\s+(\d+)\b[^.\n]{{0,30}}?\bcode\s+[\"'*]*({_CODE})",
    re.IGNORECASE,
)
_CODE_ON_CREST = re.compile(
    rf"\bcode\s+[\"']?({_CODE})[\"']?\s+(?:on|from)\s+(evidence_\w+)\s*\(crest\s+(\d+)\)",
    re.IGNORECASE,
)
_FRAGMENT = re.compile(
    r"\b(fragment_\w+)\b(?:(?!\bfragment_)[^.!?\n]){0,75}?\b([a-z]+)\s*:\s*(\d{1,8})\b",
    re.IGNORECASE,
)
_ORDER = re.compile(r"\bwall[_ ]plaque\b[^.!?\n]{0,55}?\b([a-z]+)\s*→\s*([a-z]+)\b", re.IGNORECASE)
_OPENED = re.compile(
    r"(?:\bi (?:have )?opened|(?:^|[.:])\s*opened)\s+(safe_\w+)\b"
    r"|\b(safe_\w+)\b\s+(?:is (?:now )?open|opened with code)\b",
    re.IGNORECASE,
)
_EXIT = re.compile(r"\b(final_exit)\b\s*[:(]?\s*(?:is\s+)?locked\b", re.IGNORECASE)


def summarize_reports(memory):
    """Index report claims with provenance and derive an unverified exit candidate."""
    codes, fragments, orders = {}, {}, {}
    opened, rejected, exits = {}, {}, {}
    for entry in memory["entries"]:
        text = entry["text"].replace("**", "").lower()
        source = dict(author=entry["author"], message_id=entry["last_message_id"],
                      step=entry["last_received_step"])
        for clue, crest, code in _CREST_CODE.findall(text):
            codes[clue, crest, code] = source
        for code, clue, crest in _CODE_ON_CREST.findall(text):
            codes[clue, crest, code] = source
        for clue, label, digits in _FRAGMENT.findall(text):
            fragments[clue, label, digits] = source
        for order in _ORDER.findall(text):
            orders[order] = source
        for before, after in _OPENED.findall(text):
            opened[before or after] = source
        for lock, code, reverse_code, reverse_lock in _REJECTED_PAIR.findall(text):
            rejected[lock or reverse_lock, code or reverse_code] = source
        for code in _REJECTED_CODE.findall(text):
            rejected.setdefault((None, code), source)
        for match in _REJECTED_LIST.finditer(text):
            for code in re.findall(_CODE, match[1]):
                rejected.setdefault((None, code), source)
        for exit_id in _EXIT.findall(text):
            exits[exit_id] = source

    scoped_reports = {(code, source["message_id"]) for (lock, code), source in rejected.items() if lock}
    rejections = [(lock, code, source) for (lock, code), source in rejected.items()
                  if lock or (code, source["message_id"]) not in scoped_reports]
    summary = {
        "unverified_worker_reports": True,
        "crest_codes": [dict(clue=clue, crest=crest, code=code, **source)
                        for (clue, crest, code), source in list(codes.items())[-8:]],
        "exit_fragments": [dict(clue=clue, label=label, digits=digits, **source)
                           for (clue, label, digits), source in list(fragments.items())[-8:]],
        "reported_open_safes": [dict(lock=lock, **source)
                                for lock, source in list(opened.items())[-8:]],
        "rejected_codes": [dict(lock=lock, code=code, **source)
                           for lock, code, source in rejections[-8:]],
    }
    if len(exits) == 1 and len(orders) == 1:
        exit_id, exit_source = next(iter(exits.items()))
        order, order_source = next(iter(orders.items()))
        values = [{digits for _, label, digits in fragments if label == part} for part in order]
        objective = dict(exit=exit_id, order=order, exit_report=exit_source, order_report=order_source)
        if all(len(matches) == 1 for matches in values):
            code = "".join(next(iter(matches)) for matches in values)
            objective["status"] = ("candidate_previously_rejected" if (exit_id, code) in rejected
                                   else "ready_to_attempt")
            objective["candidate_code"] = code
        else:
            objective["status"] = "await_unambiguous_fragments"
            objective["unresolved_labels"] = [label for label, matches in zip(order, values) if len(matches) != 1]
        summary["exit_objective"] = objective
    return summary
