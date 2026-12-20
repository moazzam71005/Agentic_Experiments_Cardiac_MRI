import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from measure2 import distance, fit_bands, largest_region, measure, profile  # noqa: E402

TR, NUMBERS = 2.86, list(range(1, 14))
OFFSETS = np.array([-150 + 25.0 * (n - 1) for n in NUMBERS])


def series(band_hz, shape=(24, 24), noise=0.0):
    img = profile(OFFSETS[:, None, None] - np.full(shape, band_hz), TR)
    return 100 * img / img.max() + np.random.default_rng(0).normal(0, noise, (13, *shape))


def test_profile_is_dark_at_the_band_and_repeats():
    assert profile(0, TR) < 0.1 * profile(500 / TR, TR)
    assert profile(40, TR) == pytest.approx(profile(40 + 1000 / TR, TR))


@pytest.mark.parametrize("band", [-120, -37, 10, 160])   # 160 Hz lies outside the sweep
def test_fit_finds_the_band_between_and_beyond_the_sampled_offsets(band):
    bands, period = fit_bands(series(band, noise=3), OFFSETS, TR)
    assert distance(band, bands, period).max() <= 10


def test_largest_region_separates_a_band_from_scattered_pixels():
    band, dots = np.zeros((20, 20), bool), np.zeros((20, 20), bool)
    band[5:7, :10] = True
    dots[::4, ::4] = True
    assert band.sum() < dots.sum() and largest_region(band) == 20 and largest_region(dots) == 1
    assert largest_region(np.zeros((4, 4), bool)) == 0


def test_missing_image_keeps_the_numbering():
    mask = np.zeros((24, 24), int)
    mask[6:18, 6:18], mask[9:15, 9:15] = 2, 1
    out = measure(series(150)[1:], NUMBERS[1:], mask, TR)
    assert list(out) == NUMBERS[1:]
    best = max(out, key=lambda n: out[n]["fit_hz"])
    assert abs(distance(OFFSETS[best - 1], 150, 1000 / TR) - 500 / TR) <= 15
