"""Composable mechanism grammars with clue-only, exhaustive solution checks.

Two evidence sheets are necessary inputs. Solutions are physical configurations
or drawn connections, rather than a universal numeric-keypad operation.
"""
from dataclasses import dataclass
from itertools import permutations, product
import random
import re

FAMILIES = ("circuit", "optics", "valves", "signal", "archive", "timing")
DIRECTIONS = "NESW"


@dataclass(frozen=True)
class MechanismPuzzle:
    family: str
    task: str
    evidence: tuple[str, str]
    answer: str
    alphabet: str = "0123456789"


def _one(values):
    if len(values) != 1:
        raise ValueError(f"Printed clues admit {len(values)} solutions; expected one")
    return values[0]


def solve_mechanism(family: str, task: str, evidence: list[str] | tuple[str, ...]) -> str:
    """Derive an answer without access to codes, seed, or evaluator metadata."""
    text = "\n".join(evidence)
    try:
        if family == "circuit":
            feed, end = re.search(r"Feed: ([A-Z][0-9]); return: ([A-Z][0-9])", text).groups()
            material = re.search(r"Usable coating: ([a-z]+)", text)[1]
            broken = re.search(r"Failed link: ([A-Z][0-9])>([A-Z][0-9])", text).groups()
            edges = [(a, b) for a, b, coat in re.findall(r"([A-Z][0-9])>([A-Z][0-9]) \[([a-z]+)\]", task)
                     if coat == material and (a, b) != broken]
            solutions = []
            def walk(at, path, seen):
                if at == end:
                    solutions.append("; ".join(f"{a}-{b}" for a, b in path))
                    return
                for a, b in edges:
                    if a == at and b not in seen:
                        walk(b, path + [(a, b)], seen | {b})
            walk(feed, [], {feed})
            return _one(solutions)
        if family == "optics":
            target = re.search(r"Screen target: ([NESW ]+)\.", task)[1].split()
            rotation = int(re.search(r"Clockwise rotation: (0|90|180|270) degrees", text)[1]) // 90
            mirrored = re.search(r"Horizontal reflection: (yes|no)", text)[1] == "yes"
            reverse = re.search(r"Channel order: (forward|reversed)", text)[1] == "reversed"
            def project(values):
                result = [DIRECTIONS[(DIRECTIONS.index(v) + rotation) % 4] for v in values]
                if mirrored:
                    result = [{"N": "N", "S": "S", "E": "W", "W": "E"}[v] for v in result]
                return result[::-1] if reverse else result
            return _one(["".join(p) for p in product(DIRECTIONS, repeat=4) if project(p) == target])
        if family == "valves":
            gains = dict((k, int(v)) for k, v in re.findall(r"([ABC])=([0-9]+)", task))
            total = int(re.search(r"Total opening: ([0-9]+)", text)[1])
            flow = int(re.search(r"Delivered flow: ([0-9]+)", text)[1])
            return _one(["".join(map(str, p)) for p in product(range(5), repeat=3)
                         if sum(p) == total and sum(gains[k] * p[i] for i, k in enumerate("ABC")) == flow])
        if family == "signal":
            digits = re.search(r"Intercept: ([0-9 ]+)\.", task)[1].split()
            routing = re.search(r"Source positions: ([1-4 ]+)\.", text)[1].split()
            shift = int(re.search(r"Receiver adds ([0-9]) modulo 10", text)[1])
            if len(digits) != 4 or sorted(routing) != list("1234"):
                raise ValueError("Invalid routing or intercept")
            return "".join(str((int(digits[int(i) - 1]) + shift) % 10) for i in routing)
        if family == "archive":
            stamps = dict(re.findall(r"([A-Z]+)=([0-9])", task))
            constraints = re.findall(r"([A-Z]+) precedes ([A-Z]+)", text)
            if len(stamps) != 4 or any(a not in stamps or b not in stamps for a, b in constraints):
                raise ValueError("Incomplete archive labels")
            orders = [p for p in permutations(stamps) if all(p.index(a) < p.index(b) for a, b in constraints)]
            return "".join(stamps[k] for k in _one(orders))
        if family == "timing":
            period_a, phase_a = map(int, re.search(r"Pulse A: period ([0-9]+), phase ([0-9]+)", task).groups())
            period_b, phase_b = map(int, re.search(r"Pulse B: period ([0-9]+), phase ([0-9]+)", text).groups())
            lo, hi = map(int, re.search(r"Observation window: ([0-9]+) through ([0-9]+)", text).groups())
            return _one([f"{t:03d}" for t in range(lo, hi + 1) if t % period_a == phase_a and t % period_b == phase_b])
    except (AttributeError, KeyError, IndexError, TypeError, ZeroDivisionError) as error:
        raise ValueError(f"Incomplete or malformed {family} clues") from error
    raise ValueError(f"Unknown mechanism family: {family}")


def make_mechanism(family: str, rng: random.Random, *, revision: int = 2) -> MechanismPuzzle:
    if revision not in (1, 2):
        raise ValueError("Unknown mechanism revision")
    # Keep revision 1 reproducible for existing v5 experiments.
    for _ in range(1000):
        result = _sample_mechanism(family, rng, revision=revision)
        if revision == 1 or _both_records_needed(result):
            return result
    raise ValueError(f"Could not sample nonredundant {family} clues")


def _both_records_needed(puzzle: MechanismPuzzle) -> bool:
    """Reject semantic shortcuts, rather than checking for parser failures."""
    if puzzle.family == "valves":
        gains = [int(v) for v in re.findall(r"[ABC]=([0-9]+)", puzzle.task)]
        total = int(re.search(r"Total opening: ([0-9]+)", puzzle.evidence[0])[1])
        flow = int(re.search(r"Delivered flow: ([0-9]+)", puzzle.evidence[1])[1])
        domain = list(product(range(5), repeat=3))
        return (sum(sum(p) == total for p in domain) > 1 and
                sum(sum(a*b for a, b in zip(gains, p)) == flow for p in domain) > 1)
    if puzzle.family == "timing":
        pa, a = map(int, re.search(r"period ([0-9]+), phase ([0-9]+)", puzzle.task).groups())
        pb, b = map(int, re.search(r"period ([0-9]+), phase ([0-9]+)", puzzle.evidence[0]).groups())
        lo, hi = map(int, re.search(r"window: ([0-9]+) through ([0-9]+)", puzzle.evidence[1]).groups())
        return (sum(t % pa == a for t in range(lo, hi+1)) > 1 and
                sum(t % pa == a and t % pb == b for t in range(1000)) > 1)
    if puzzle.family == "optics":
        # Unknown rotation always gives distinct inputs. Without record two,
        # require reflection/reversal to produce distinct possible inputs too.
        # Test the target domain after the known rotation, since its axes matter.
        target = re.search(r"Screen target: ([NESW ]+)\.", puzzle.task)[1].replace(" ", "")
        reflected_target = "".join({"N":"N", "S":"S", "E":"W", "W":"E"}[v] for v in target)
        return len({target, target[::-1], reflected_target, reflected_target[::-1]}) > 1
    return True  # Other families are nonredundant by construction and audited independently.


def _sample_mechanism(family: str, rng: random.Random, *, revision: int) -> MechanismPuzzle:
    alphabet = "0123456789"
    if family == "circuit":
        a, b, c, d, e, f = rng.sample([f"{letter}{i}" for letter, i in zip("ABCDEFGH", range(1, 9))], 6)
        good, bad = rng.sample(["copper", "silver", "carbon"], 2)
        links = [(a,b,good),(b,c,good),(c,d,good),(a,e,good),(e,d,good),(a,f,bad),(f,d,bad)]
        rng.shuffle(links)
        task = ("Diode board. Current follows the printed arrows. Draw exactly one intact feed-to-return path with a pen, "
                "using leads such as A1-B2; B2-C3. Connections may be written in any order.\n" +
                "\n".join(f"{x}>{y} [{coat}]" for x,y,coat in links))
        evidence = (f"Bench specification. Feed: {a}; return: {d}. Usable coating: {good}.",
                    f"Continuity report. Failed link: {e}>{d}. Other links are intact.")
        answer = f"{a}-{b}; {b}-{c}; {c}-{d}"
        if revision == 2:
            terminals = rng.sample([f"{letter}{i % 10}" for i, letter in enumerate("ABCDEFGHIJKLMN", 1)], 12)
            feed, end = terminals[:2]
            lengths = [rng.randrange(2, 5), rng.randrange(2, 4), 2]
            cursor, paths, links = 2, [], []
            for index, length in enumerate(lengths):
                path = [feed] + terminals[cursor:cursor+length-1] + [end]
                cursor += length-1
                paths.append(path)
                links.extend((x, y, good if index < 2 else bad) for x, y in zip(path, path[1:]))
            failed = rng.choice(list(zip(paths[1], paths[1][1:])))
            # A variable dead-end branch prevents a fixed three-route drawing.
            if rng.choice([False, True]):
                links.append((rng.choice(paths[0][:-1]), terminals[cursor], good))
            rng.shuffle(links)
            task = ("Diode board. Current follows the printed arrows. Draw exactly one intact feed-to-return path with a pen, "
                    "using leads such as A1-B2; B2-C3. Connections may be written in any order.\n" +
                    "\n".join(f"{x}>{y} [{coat}]" for x,y,coat in links))
            evidence = (f"Bench specification. Feed: {feed}; return: {end}. Usable coating: {good}.",
                        f"Continuity report. Failed link: {failed[0]}>{failed[1]}. Other links are intact.")
            answer = "; ".join(f"{x}-{y}" for x, y in zip(paths[0], paths[0][1:]))
    elif family == "optics":
        answer = "".join(rng.choice(DIRECTIONS) for _ in range(4))
        rotation, mirrored, reverse = rng.randrange(4), rng.choice([False,True]), rng.choice([False,True])
        values = [DIRECTIONS[(DIRECTIONS.index(v) + rotation) % 4] for v in answer]
        if mirrored:
            values = [{"N":"N","S":"S","E":"W","W":"E"}[v] for v in values]
        if reverse:
            values.reverse()
        task = ("Optical bench. Four input-arrow wheels are read left to right; light rotates, then reflects, then follows channel order. "
                f"Screen target: {' '.join(values)}. Adjust input arrows to match the target.")
        evidence = (f"Lens engraving. Clockwise rotation: {rotation * 90} degrees.",
                    f"Mirror service record. Horizontal reflection: {'yes' if mirrored else 'no'}. Channel order: {'reversed' if reverse else 'forward'}.")
        alphabet = DIRECTIONS
    elif family == "valves":
        for _ in range(1000):
            gains = rng.sample(range(1, 16), 3)
            values = [rng.randrange(5) for _ in range(3)]
            total, flow = sum(values), sum(a*b for a,b in zip(gains,values))
            candidates = [p for p in product(range(5),repeat=3) if sum(p)==total and sum(a*b for a,b in zip(gains,p))==flow]
            if len(candidates)==1 and 1 < total < 11:
                break
        else:
            raise ValueError("Could not construct unique valve settings")
        task = ("Cooling manifold. Set valve wheels A, B, C from left to right, each 0..4. "
                "Opening one step contributes its port gain to delivered flow. Port gains: " +
                "; ".join(f"{k}={v}" for k,v in zip("ABC",gains)) + ".")
        evidence = (f"Pump load specification. Total opening: {total}.", f"Cooling demand. Delivered flow: {flow}.")
        answer = "".join(map(str,values)); alphabet = "01234"
    elif family == "signal":
        digits = rng.sample(range(10),4); routing = rng.sample(list("1234"),4); shift = rng.randrange(1,10)
        task = "Receiver. Adjust its four output wheels, left to right. Intercept: " + " ".join(map(str,digits)) + "."
        evidence = ("Patch routing. Source positions: " + " ".join(routing) + ".",f"Offset calibration. Receiver adds {shift} modulo 10 after routing.")
        answer = "".join(str((digits[int(i)-1]+shift)%10) for i in routing)
    elif family == "archive":
        labels = rng.sample(["ALPHA","BETA","GAMMA","DELTA","EPSILON","ZETA"],4)
        stamps = dict(zip(labels,rng.sample(list("0123456789"),4)));order=rng.sample(labels,4)
        relations=[f"{a} precedes {b}." for a,b in zip(order,order[1:])];rng.shuffle(relations)
        task = "Incident reconstruction. Set badge digits in chronological order, earliest to latest. Recovered badges: " + "; ".join(f"{k}={v}" for k,v in stamps.items()) + "."
        evidence = ("Witness statement. " + " ".join(relations[:2]), "Equipment timestamp record. " + relations[2])
        answer = "".join(stamps[k] for k in order)
    elif family == "timing":
        pa,pb=rng.sample([5,7,11,13],2);value=rng.randrange(30,950)
        lo=max(0,value-rng.randrange(5,15));hi=min(999,value+rng.randrange(5,15))
        task=f"Shutter synchronizer. Three tick wheels. Pulse A: period {pa}, phase {value%pa}. A pulse occurs when tick modulo period equals phase."
        evidence=(f"Second sensor. Pulse B: period {pb}, phase {value%pb}.",f"Exposure log. Observation window: {lo} through {hi}.")
        answer=f"{value:03d}"
    else:
        raise ValueError(f"Unknown mechanism family: {family}")
    result=MechanismPuzzle(family,task,evidence,answer,alphabet)
    if solve_mechanism(family,task,evidence)!=answer:
        raise ValueError("Authored configuration disagrees with printed evidence")
    return result
