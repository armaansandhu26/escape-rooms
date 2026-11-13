"""Canonical conductive-ink connections; independent of puzzle authoring."""
import re


def parse_connections(text: str) -> frozenset[tuple[str, str]]:
    """Accept unordered, undirected leads separated by semicolons or commas."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Draw at least one connection")
    result = set()
    for part in re.split(r'[;,]', text.strip()):
        match = re.fullmatch(r'\s*([A-Z][A-Z0-9]*)\s*[-–>]\s*([A-Z][A-Z0-9]*)\s*', part.upper())
        if not match or match[1] == match[2]:
            raise ValueError("Use connections such as A1-B2; B2-C3")
        pair = tuple(sorted(match.groups()))
        if pair in result:
            raise ValueError("A connection was repeated")
        result.add(pair)
    return frozenset(result)
