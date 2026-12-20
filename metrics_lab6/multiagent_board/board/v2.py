"""Version 2: rank over better measurements, then one agent compares the best images in pairs."""
from __future__ import annotations

from itertools import combinations

from .agents import TASK
from .evidence import Case
from .llm import parse
from .protocol import screened

# key: (meaning, +1 if higher is better, -1 if lower is better)
RANKED = {
    "homogeneity": ("evenness of the signal over the heart muscle (1 = perfectly even)", 1),
    "banded_pct": ("percent of the muscle that is dark", -1),
    "band_depth": ("depth of the darkest 5% of the muscle", -1),
    "fit_hz": ("Hz between this offset and the fitted dark band", 1),
    "largest_dark_pct": ("largest connected dark region, percent of the muscle", -1),
    "neighbour_homogeneity": ("evenness averaged with the neighbouring offsets", 1),
}
SYSTEM = (TASK + "Two images remain. For each measurement you see both values and which image is better. Decide which image a "
          "radiographer should use. Judge how large each difference is: a tiny difference says nothing, a solid dark region or "
          "clearly uneven signal matters most. Do not simply count measurements. "
          'Reply with JSON only: {"reason": "<one sentence>", "image": <int>}.')


def join(case: Case, extra: dict) -> Case:
    for n, m in case.images.items():
        m.update(extra[str(n)])
    return case


def ranking(case: Case, keys=tuple(RANKED)) -> list[int]:
    """Candidates from best to worst by mean rank; tied values share a rank, tied images go by homogeneity."""
    im, cand = case.images, case.candidates

    def rank(n, k):
        v = [RANKED[k][1] * im[m][k] for m in cand]
        mine = RANKED[k][1] * im[n][k]
        return sum(x > mine for x in v) + (sum(x == mine for x in v) - 1) / 2
    return sorted(cand, key=lambda n: (sum(rank(n, k) for k in keys) / len(keys), -im[n]["homogeneity"], n))


def by_rank(case: Case, keys=tuple(RANKED)) -> int:
    return case.stage_a if screened(case) else ranking(case, keys)[0]


def pair_text(case: Case, a: int, b: int) -> str:
    out = [f"Image {a} or image {b}?"]
    for k, (meaning, sign) in RANKED.items():
        x, y = case.images[a][k], case.images[b][k]
        verdict = "equal" if x == y else f"image {a if sign * x > sign * y else b} is better"
        out.append(f"- {meaning}: image {a} = {x:g}, image {b} = {y:g}; {verdict}")
    return "\n".join(out)


def pairwise(case: Case, client) -> dict:
    """Most pair wins among the three best-ranked images; ties and unreadable answers go to the ranking."""
    why = screened(case)
    if why:
        return {"image": case.stage_a, "screen": why}
    top = ranking(case)[:3]
    wins, duels = dict.fromkeys(top, 0), []
    for a, b in combinations(sorted(top), 2):
        d = parse(client.ask(f"{case.code}/v2/{a}-{b}", SYSTEM, pair_text(case, a, b))["reply"])
        try:
            w = int(d["image"])
        except (KeyError, TypeError, ValueError):
            w = None
        valid = w in (a, b)
        w = w if valid else min((a, b), key=top.index)
        wins[w] += 1
        duels.append({"pair": [a, b], "winner": w, "valid": valid, "reason": str(d.get("reason", ""))})
    return {"image": max(top, key=lambda n: (wins[n], -top.index(n))), "screen": None, "top": top, "duels": duels}
