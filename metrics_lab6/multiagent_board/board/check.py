"""Checks one reason against the measurements. Agents may argue, but not with invented numbers."""
from __future__ import annotations

import re

from .evidence import LIMIT, MEASURES, Case

CITE = re.compile(r"\b([HSBDWNQI])(\d{1,2})\b")
IMAGE = re.compile(r"\bimages?\s+(\d{1,2})(?:\s*(?:,|and|or|to)\s*(\d{1,2}))*", re.I)
NUMBER = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?")
NAMES = re.compile(r"darkest 5 ?%|1/TR", re.I)   # numbers that belong to a measure's name
TOP = re.compile(r"\b(highest|largest|greatest|maximum|furthest|farthest|brightest)\b", re.I)
LOW = re.compile(r"\b(lowest|least|smallest|minimum|shallowest)\b", re.I)
HEDGE = re.compile(r"\b(not|among|than|second|near|close|one of|almost|candidates?)\b", re.I)
VERSUS = re.compile(r"\bimage (\d+)\b[^.;]*?\b(higher|larger|greater|lower|smaller|less|fewer)\b[^.;]*?\bthan\b"
                    r"[^.;]*?\bimage (\d+)", re.I)


def check_reason(case: Case, text, letters: str, seen: frozenset[str] = frozenset()) -> str | None:
    """None if the reason may be shown, else why not. `letters` are the measures the agent sees for every image;
    `seen` are further facts it got from a tool or from another agent."""
    if not isinstance(text, str) or not text.strip():
        return "empty"
    cites = [(x, int(n)) for x, n in CITE.findall(text)]
    if not cites:
        return "cites no fact"
    for x, n in cites:
        if n not in case.images or case.value(x, n) is None:
            return f"fact {x}{n} does not exist"
        if x not in letters and f"{x}{n}" not in seen:
            return f"fact {x}{n} was not shown to this agent"
    about = {n for _, n in cites}
    for m in IMAGE.finditer(text):
        for g in re.findall(r"\d+", m.group(0)):
            if int(g) not in about:
                return f"names image {g} without citing a fact about it"
    body = IMAGE.sub(" ", CITE.sub(" ", NAMES.sub(" ", text)))
    allowed = [float(case.value(x, n)) for x, n in cites] + [LIMIT] + [case.images[n]["offset_hz"] for n in about]
    for tok in NUMBER.findall(body):
        decimals = len(tok.partition(".")[2])
        if not any(abs(round(v, decimals) - float(tok)) < 1e-9 or abs(abs(v) - abs(float(tok))) < 1e-9 for v in allowed):
            return f"number {tok} is not in the cited facts"
    kinds = {x for x, _ in cites}
    if len(kinds) == 1:   # superlatives and comparisons can be checked when one measure is cited
        x = kinds.pop()
        values = {n: case.value(x, n) for n in case.images if case.value(x, n) is not None}
        if len(about) == 1 and not HEDGE.search(text):
            n = next(iter(about))
            if TOP.search(text) and values[n] < max(values.values()):
                return f"image {n} does not have the highest {MEASURES[x][0]}"
            if LOW.search(text) and values[n] > min(values.values()):
                return f"image {n} does not have the lowest {MEASURES[x][0]}"
        m = VERSUS.search(text)
        if m:
            a, word, b = int(m.group(1)), m.group(2).lower(), int(m.group(3))
            up = word in ("higher", "larger", "greater")
            if a in values and b in values and not (values[a] > values[b] if up else values[a] < values[b]):
                return f"the comparison of images {a} and {b} is the wrong way round"
    return None


def facts_in(text: str) -> set[str]:
    return {x + n for x, n in CITE.findall(text)}
