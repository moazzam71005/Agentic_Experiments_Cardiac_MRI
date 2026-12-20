"""Measurements of one series, the facts each agent may cite, and the tools agents can request.

A fact ID is a letter plus the image number: H7 is the homogeneity of image 7.
"""
from __future__ import annotations

from dataclasses import dataclass

LIMIT = 8.0   # percent of the heart muscle in a dark band; the product's fixed rule
# letter: (key, meaning, +1 if higher is better, -1 if lower is better, 0 if neither)
MEASURES = {
    "H": ("homogeneity", "signal homogeneity over the heart muscle (1 = perfectly even)", 1),
    "S": ("segment_cov", "signal variation inside the least even of six wall segments", -1),
    "B": ("banded_pct", "percent of the heart muscle inside a dark band", -1),
    "D": ("band_depth", "how far the darkest 5% of the muscle falls below the average", -1),
    "W": ("septal_pct", "percent of the banded muscle that lies in the septal half of the wall", 0),
    "N": ("null_hz", "Hz between this offset and the dark bands measured in the sweep", 1),
    "Q": ("null_wrapped_hz", "the same distance when bands repeat every 1/TR", 1),
    "I": ("signal", "mean muscle signal relative to the brightest image", 0),
}


@dataclass
class Case:
    code: str
    images: dict[int, dict]
    stage_a: int
    product: int
    myocardium_px: int
    band_spacing_hz: int

    @classmethod
    def load(cls, code: str, d: dict) -> "Case":
        return cls(code, {int(k): v for k, v in d["images"].items()}, d["stage_a"], d["product"],
                   d["myocardium_px"], d["band_spacing_hz"])

    def value(self, letter: str, image: int):
        return self.images[image][MEASURES[letter][0]]

    @property
    def candidates(self) -> list[int]:
        return [n for n, m in self.images.items() if m["banded_pct"] <= LIMIT]


def best(case: Case, key: str, sign: int) -> int:
    """First choice of one measurement; ties go to higher homogeneity, then to the image nearer the sweep centre."""
    im = case.images
    return max(im, key=lambda n: (sign * im[n][key], im[n]["homogeneity"], -abs(im[n]["offset_hz"])))


def tool_choices(case: Case) -> dict[str, int]:
    return {"uniformity": case.stage_a, "banding": best(case, "banded_pct", -1),
            "physics": best(case, "null_wrapped_hz", 1), "prior": best(case, "neural", 1)}


def table(case: Case, letters: str, images=None) -> str:
    out = []
    for n in images or case.images:
        vals = [f"{x}{n}={case.value(x, n):g}" for x in letters if case.value(x, n) is not None]
        out.append(f"image {n} ({case.images[n]['offset_hz']:+.0f} Hz): " + " ".join(vals))
    return "\n".join(out)


def legend(letters: str) -> str:
    better = {1: "higher is better", -1: "lower is better", 0: "context only"}
    return "\n".join(f"{x}: {MEASURES[x][1]}; {better[MEASURES[x][2]]}" for x in letters)


def run_tool(case: Case, request) -> tuple[str, list[int]] | None:
    """`compare` two images or `detail` of one, over all measurements. None when the request makes no sense."""
    if not isinstance(request, dict):
        return None
    try:
        images = [int(n) for n in request.get("images") or []]
    except (TypeError, ValueError):
        return None
    want = {"compare": 2, "detail": 1}.get(request.get("tool"))
    if want is None or len(set(images)) != want or any(n not in case.images for n in images):
        return None
    return table(case, "".join(MEASURES), images), images
