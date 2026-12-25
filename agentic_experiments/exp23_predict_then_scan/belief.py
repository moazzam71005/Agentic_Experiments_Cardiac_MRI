"""The belief over the field in the heart wall: particles, bSSFP signal curve, prediction, information, surprise."""
from __future__ import annotations

import numpy as np

GRID = np.arange(-250, 251, 25)          # offsets with a table entry, Hz
SCANNER = np.arange(-150, 151, 25)       # offsets the scanner offers: images 1 to 13
SEG, PTS = 6, 5                          # wall segments, field points per segment
T1, T2, FLIP = 1200.0, 45.0, np.deg2rad(50)
TAU = 1.0                                # spread of the unknown brightness of a segment (log scale)
ANGLE = (np.arange(SEG * PTS).reshape(SEG, PTS) - PTS // 2) * 2 * np.pi / (SEG * PTS)   # 0 faces the right ventricle


def signal(df, tr):
    """Steady-state bSSFP signal of muscle at TE = TR/2; off-resonance in Hz, TR in ms (SIMULATION_PLAN.md, appendix A)."""
    e1, e2 = np.exp(-tr / T1), np.exp(-tr / T2)
    th = 2 * np.pi * df * tr * 1e-3 + np.pi
    num = (1 - e1) * np.sin(FLIP) * np.sqrt(1 + e2 ** 2 - 2 * e2 * np.cos(th))
    den = 1 - e1 * np.cos(FLIP) - e2 ** 2 * (e1 - np.cos(FLIP)) - e2 * (1 - e1) * (1 + np.cos(FLIP)) * np.cos(th)
    return num / den * np.exp(-tr / 2 / T2)


def draw_field(rng, n, centre=50.0, slope=25.0, peak=40.0, tr=(2.8, 3.4)):
    """Prior. A free peak position covers the unknown direction of the lung in a series rotated to the right ventricle."""
    return {"c": rng.normal(0, centre, n), "gx": rng.normal(0, slope, n), "gy": rng.normal(0, slope, n),
            "p": rng.normal(0, peak, n), "at": rng.uniform(-np.pi, np.pi, n), "tr": rng.uniform(*tr, n),
            "shim": rng.uniform(0.1, 0.5, n)}


def field(q, shimmed=False):
    """Off-resonance (particle, segment, point) in Hz. A re-shim leaves the fraction q['shim'] of centre and slope."""
    e = lambda v: np.asarray(v)[..., None, None]
    k = e(q["shim"]) if shimmed else 1.0
    d = np.angle(np.exp(1j * (ANGLE - e(q["at"]))))
    return k * (e(q["c"]) + e(q["gx"]) * np.cos(ANGLE) + e(q["gy"]) * np.sin(ANGLE)) + e(q["p"]) * np.exp(-d ** 2 / (2 * 0.6 ** 2))


def acceptable(f, tr, offset):
    """At most 1% of the wall below 60% of its on-resonance signal; with 30 points, none."""
    tr = np.asarray(tr)[..., None, None]
    return (signal(f + offset, tr) < 0.6 * signal(0.0, tr)).mean((-1, -2)) <= 0.01


class Particles:
    """Prior draws with every prediction tabulated. Shared by all patients."""

    def __init__(self, n=12000, seed=0, soft=False, **prior):
        rng = np.random.default_rng(seed)
        q = draw_field(rng, n, **prior)
        q["share"] = rng.uniform(0, 1, n) if soft else np.ones(n)     # part of the signal that follows the curve
        self.n = n
        self.log_m = np.empty((2, len(GRID), n, SEG), np.float32)
        self.ok = np.empty((2, len(GRID), n), bool)
        for s in (0, 1):
            f = field(q, bool(s)).astype(np.float32)
            for i, o in enumerate(GRID):
                tr, a = q["tr"][:, None, None].astype(np.float32), q["share"][:, None, None]
                self.log_m[s, i] = np.log((a * signal(f + o, tr) / signal(0.0, tr) + 1 - a).mean(-1))
                self.ok[s, i] = acceptable(f, q["tr"], o)


def at(offset):
    return int(np.clip(round((offset - GRID[0]) / 25), 0, len(GRID) - 1))


class Belief:
    """Posterior for one patient under one hypothesis. `shift` is an assumed jump of the centre frequency."""

    def __init__(self, P: Particles, sigma=0.15):
        self.P, self.sigma, self.shift, self.shimmed = P, sigma, 0, False
        self.r = np.zeros((P.n, SEG), np.float32)
        self.r2 = np.zeros(P.n, np.float32)
        self.k = np.zeros(SEG)                       # images used, per segment
        self.extra = 0.0                             # log likelihood of data treated as outliers

    def copy(self):
        b = object.__new__(Belief)
        b.__dict__.update(self.__dict__)
        b.r, b.r2, b.k = self.r.copy(), self.r2.copy(), self.k.copy()
        return b

    def table(self, offset):
        return self.P.log_m[int(self.shimmed), at(offset + self.shift)]

    def add(self, offset, y, use=None):
        use = np.ones(SEG) if use is None else use
        d = ((y - self.table(offset)) * use).astype(np.float32)
        self.r += d
        self.r2 += (d ** 2).sum(1)
        self.k += use

    def loglik(self):
        s2, t2 = self.sigma ** 2, TAU ** 2
        shrink = t2 / (s2 + self.k * t2)
        const = -0.5 * (self.k * np.log(s2) + np.log1p(self.k * t2 / s2)).sum()
        return -0.5 / s2 * (self.r2 - (self.r ** 2 * shrink).sum(1)) + const + self.extra

    def weights(self):
        """Particle weights and the log evidence of this hypothesis."""
        l = self.loglik()
        top = l.max()
        w = np.exp(l - top)
        return w / w.sum(), top + np.log(w.mean())

    def predict(self, offset, w=None):
        """Mean and covariance of the next image's six log signals."""
        w = self.weights()[0] if w is None else w
        t2, s2 = TAU ** 2, self.sigma ** 2
        b = self.r * (t2 / (s2 + self.k * t2))
        m = b + self.table(offset)
        mu = w @ m
        d = (m - mu) * np.sqrt(w)[:, None]
        return mu, d.T @ d + np.diag(s2 + s2 * t2 / (s2 + self.k * t2))

    def p_ok(self, offset, w=None):
        w = self.weights()[0] if w is None else w
        return float(w @ self.P.ok[int(self.shimmed), at(offset + self.shift)])


def information(cov, sigma):
    """Expected information from an image with this predictive covariance (Gaussian approximation), in nats."""
    return 0.5 * np.linalg.slogdet(cov / sigma ** 2)[1]


def surprise(y, mu, cov):
    d = y - mu
    return float(d @ np.linalg.solve(cov, d))
