"""Experiment 20: measure and rank the 13 images of a scout over three heart regions (see PLAN.md)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

REGIONS = {"M": 2, "L": 1, "R": 3}   # label in the consensus mask: heart muscle, LV blood pool, RV blood pool
NAMES = {"M": "heart muscle", "L": "LV blood pool", "R": "RV blood pool"}
DARK, MIN_PIXELS, LIMIT = 0.60, 60, 0.08


def region_mask(mask, region: str):
    """Pixels to measure, or None if the region is too small. Blood pools lose their edge pixels."""
    m = mask == REGIONS[region]
    if region != "M":
        m = ndimage.binary_erosion(m)
    return m if int(m.sum()) >= MIN_PIXELS else None


def measure(images, numbers, mask) -> dict[str, dict[int, tuple[float, float]]]:
    """region -> image number -> (evenness, dark fraction)"""
    out = {}
    for region in REGIONS:
        m = region_mask(mask, region)
        if m is None:
            continue
        out[region] = {}
        for img, n in zip(images, numbers):
            px = np.asarray(img, float)[m]
            mu = max(float(px.mean()), 1e-6)
            out[region][int(n)] = (max(0.0, 1 - float(px.std()) / mu), float((px < DARK * mu).mean()))
    return out


def ranks(values: dict[int, float], higher_is_better: bool) -> dict[int, float]:
    """0 = best; equal values share the middle rank."""
    v = {n: x if higher_is_better else -x for n, x in values.items()}
    return {n: sum(y > x for y in v.values()) + (sum(y == x for y in v.values()) - 1) / 2 for n, x in v.items()}


def region_rank(case, regions, among) -> dict[int, float]:
    """Mean rank of each image over both measurements of the given regions."""
    total = {n: [] for n in among}
    for r in regions:
        if r in case:
            for i, higher in ((0, True), (1, False)):
                for n, x in ranks({n: case[r][n][i] for n in among}, higher).items():
                    total[n].append(x)
    return {n: float(np.mean(x)) for n, x in total.items()}


def order(case, regions, among) -> list[int]:
    score = region_rank(case, regions, among)
    return sorted(among, key=lambda n: (score[n], -case["M"][n][0], n))


def candidates(case) -> list[int]:
    return [n for n, (_, dark) in case["M"].items() if dark <= LIMIT]


def choose(case, regions, fallback: int) -> int:
    """Best image within the banding limit on the muscle; the fallback if there is no real choice."""
    c = candidates(case)
    return order(case, regions, c)[0] if len(c) > 1 else fallback


def shortlist(case, fallback: int, size: int = 3) -> int:
    """The best images by muscle, then the one the two blood pools prefer."""
    c = candidates(case)
    return order(case, "LR", order(case, "M", c)[:size])[0] if len(c) > 1 else fallback
