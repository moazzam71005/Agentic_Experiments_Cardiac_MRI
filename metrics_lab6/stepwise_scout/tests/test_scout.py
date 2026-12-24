import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scout import POLICIES, Gatekeeper, climb, fixed  # noqa: E402

MASK = np.zeros((20, 20), np.uint8)
MASK[5:15, 5:15] = 2


def series(best, numbers=range(1, 14), masks=None):
    """Muscle signal gets less even with the distance from image `best`."""
    pattern = np.indices((20, 20)).sum(0) % 2 * 2 - 1
    images = [100 + 3.0 * abs(n - best) * pattern for n in numbers]
    return Gatekeeper(images, masks or [MASK] * len(images), numbers)


def test_only_revealed_images_are_scored():
    g = series(8)
    g.ask(3)
    g.ask(3)
    assert g.seen == [3] and list(g.scores()) == [3] and g.best() == 3


def test_the_mask_uses_only_revealed_images():
    other = np.zeros_like(MASK)
    other[0:4, 0:4] = 2
    images = [np.where(MASK == 2, 100.0, 50.0)] * 3
    images[0][0, 0] = 10.0
    g = Gatekeeper(images, [MASK, other, other], [1, 2, 3])
    g.ask(1)
    assert g.scores()[1][0] == 1.0          # its own mask: even
    g.ask(2)
    g.ask(3)
    assert g.scores()[1][0] < 1.0           # now outvoted by the other two


def test_a_missing_image_costs_nothing():
    g = series(3, numbers=range(2, 14))
    assert g.ask(1) is False and g.seen == []


def test_climb_walks_to_a_distant_best_image_and_stops():
    g = series(12)
    assert climb(7, 8, 9)(g) == 12 and sorted(g.seen) == [7, 8, 9, 10, 11, 12, 13]
    g = series(8)
    assert climb(7, 8, 9)(g) == 8 and len(g.seen) == 3


def test_climb_stops_at_the_end_of_the_sweep():
    g = series(1, numbers=range(2, 14))
    assert climb(7, 8, 9)(g) == 2 and min(g.seen) == 2


def test_banded_images_lose_to_acceptable_ones():
    clean = np.where(np.indices((20, 20)).sum(0) % 2, 130.0, 70.0)            # uneven, nothing dark
    band = np.full((20, 20), 100.0)
    band[5:6, 5:15] = 20.0                                                    # even apart from a 10% band
    g = Gatekeeper([clean, band], [MASK, MASK], [7, 8])
    assert fixed(7, 8)(g) == 7 and g.scores()[8][0] > g.scores()[7][0]


def test_coarse_to_fine_uses_fewer_images_than_the_sweep():
    for b in range(1, 14):
        g = series(b)
        assert POLICIES["Coarse to fine"](g) == b and len(g.seen) <= 9
