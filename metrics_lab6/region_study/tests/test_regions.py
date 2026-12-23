import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from regions import candidates, choose, measure, order, ranks, region_mask, shortlist  # noqa: E402


def heart():
    """LV pool (1) inside the muscle ring (2), RV pool (3) beside it."""
    y, x = np.mgrid[:80, :100]
    r = np.hypot(y - 40, x - 40)
    m = np.zeros((80, 100), np.uint8)
    m[np.hypot(y - 40, x - 66) < 16] = 3
    m[r < 18] = 2
    m[r < 12] = 1
    return m


def scan(mask, dark_label=None):
    img = np.where(mask == 2, 100.0, 200.0)
    if dark_label:   # a dark band through the upper half of one region
        img[(mask == dark_label) & (np.arange(80)[:, None] < 40)] *= 0.2
    return img


def test_a_band_only_affects_its_own_region():
    m = heart()
    clean, band = scan(m), scan(m, dark_label=3)
    got = measure([clean, band], [7, 8], m)
    assert got["R"][8][1] > 0.4 and got["R"][8][0] < got["R"][7][0]
    assert got["L"][8] == got["L"][7] == got["M"][8] == (1.0, 0.0)


def test_pools_lose_their_edge_and_small_regions_are_skipped():
    m = heart()
    assert region_mask(m, "L").sum() < (m == 1).sum() and region_mask(m, "M").sum() == (m == 2).sum()
    m[m == 3] = 0
    m[0, :70] = 3    # one pixel thick: nothing is left after shrinking
    assert "R" not in measure([scan(m)], [1], m)


def test_equal_values_share_a_rank():
    assert ranks({1: 0.5, 2: 0.9, 3: 0.5}, True) == {2: 0, 1: 1.5, 3: 1.5}


CASE = {"M": {6: (.70, .02), 7: (.80, .01), 8: (.78, .03), 9: (.90, .20)},
        "L": {6: (.50, .10), 7: (.40, .20), 8: (.90, .01), 9: (.95, .00)},
        "R": {6: (.60, .10), 7: (.40, .30), 8: (.80, .02), 9: (.85, .01)}}


def test_the_muscle_limit_holds_for_every_combination():
    assert candidates(CASE) == [6, 7, 8]
    assert order(CASE, "LR", [6, 7, 8, 9])[0] == 9        # the pools alone would take the banded image
    assert choose(CASE, "M", 1) == 7 and choose(CASE, "MLR", 1) == 8 and shortlist(CASE, 1) == 8


def test_without_a_real_choice_the_fallback_stays():
    one = {r: {n: v for n, v in d.items() if n in (8, 9)} for r, d in CASE.items()}
    assert choose(one, "MLR", 5) == 5 and shortlist(one, 5) == 5
