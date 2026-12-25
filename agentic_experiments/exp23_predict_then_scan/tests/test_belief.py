import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from belief import Belief, Particles, acceptable, draw_field, field, information, signal, surprise  # noqa: E402
from smooth import START, kernel, predict  # noqa: E402


@pytest.fixture(scope="module")
def P():
    return Particles(4000)


def test_dark_band_at_half_over_tr_and_repeats():
    df = np.arange(0, 400, 1.0)
    assert abs(df[signal(df[:300], 3.0).argmin()] - 1000 / 6) <= 1
    assert np.allclose(signal(df, 3.0), signal(df + 1000 / 3, 3.0))


def test_uniform_field_wants_the_opposite_offset():
    q = {k: np.zeros(1) for k in ("c", "gx", "gy", "p", "at", "shim")} | {"c": np.array([100.0]), "tr": np.array([3.0])}
    f = field(q)
    assert acceptable(f, 3.0, -100)[0] and not acceptable(f, 3.0, 75)[0]


def test_field_belief_beats_guessing_on_its_own_data(P):
    rng = np.random.default_rng(3)
    q, model, guess = draw_field(rng, 20), [], []
    f = field(q)
    for i in range(20):
        y = {o: np.log(signal(f[i] + o, q["tr"][i]).mean(-1)) + rng.normal(0, 0.15, 6) for o in (-75, 0, 75, -150, 150)}
        b = Belief(P)
        for o in (-75, 0, 75):
            b.add(o, y[o])
        for o in (-150, 150):
            model.append(np.abs(y[o] - b.predict(o)[0]).mean())
            guess.append(np.abs(y[o] - (y[-75] + y[0] + y[75]) / 3).mean())
    assert np.mean(model) < 0.6 * np.mean(guess)


def test_information_falls_after_the_same_scan(P):
    b = Belief(P)
    b.add(0, np.zeros(6))
    before = information(b.predict(100)[1], b.sigma)
    b.add(100, b.predict(100)[0])
    assert information(b.predict(100)[1], b.sigma) < before


def test_surprise_grows_with_the_mismatch():
    c = np.eye(6)
    assert surprise(np.zeros(6), np.zeros(6), c) == 0 < surprise(np.ones(6), np.zeros(6), c)


def test_smooth_kernel_is_valid_and_near_scans_inform_most():
    x = np.array([(o, s) for o in (-50, 0, 25) for s in range(6)], float)
    k = kernel(START, x, x)
    assert np.allclose(k, k.T) and np.linalg.eigvalsh(k).min() > 0
    y = np.zeros(18)
    near, far = (predict(START, x, y, np.array([(o, 0.0)]))[1][0, 0] for o in (50, 250))
    assert near < far


def test_smooth_belief_is_calibrated_on_its_own_data():
    rng = np.random.default_rng(1)
    x = np.array([(o, s) for o in (0, 25, 50, 75) for s in range(6)], float)
    c = np.linalg.cholesky(kernel(START, x, x))
    z = []
    for _ in range(200):
        y = c @ rng.normal(size=24)
        mu, cov = predict(START, x[:18], y[:18], x[18:])
        z.append(surprise(y[18:], mu, cov))
    assert abs(np.mean(z) - 6) < 0.8


def test_added_faults_deliver_the_wrong_images():
    try:
        from g3_real_faults import FAULTS, ORDER, delivered
    except ModuleNotFoundError:
        pytest.skip("needs the board code")
    assert delivered("none") == list(ORDER) == delivered("patient moved")
    assert delivered("previous image again") == [7, 8, 9, 9, 6, 10]
    assert delivered("50 Hz steps") == [7, 9, 11, 5, 13, 3]
    assert delivered("frequency jump") == [7, 8, 9, 9, 13, 8]
    assert all(1 <= n <= 13 for f in FAULTS for n in delivered(f))
