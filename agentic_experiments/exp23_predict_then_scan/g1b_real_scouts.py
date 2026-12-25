"""Gate G1b: the two repairs of amendment 1, on the 25 real scouts, leaving out the patient being tested."""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import wilcoxon

from belief import SEG, Belief, Particles
from g1_real_scouts import BOARD, HERE, SEEN, guesses, hz, walls
from smooth import fit, predict

SIGMAS = (0.15, 0.20, 0.30)


def load():
    return {f.stem: walls(f) for f in sorted((BOARD / "cache.local").glob("P*.npz"))}


def rmse(e):
    return float(np.sqrt(np.mean(np.square(np.concatenate(e)))))


def soft(sigma):
    """Error and share inside the 95% band, per patient, for one noise level."""
    P, out = Particles(20000, soft=True, tr=(2.6, 3.6)), {}
    for c, (have, y) in load().items():
        b = Belief(P, sigma)
        for k in SEEN:
            b.add(hz(k), y[k], have.astype(float))
        w, _ = b.weights()
        e, i = [], []
        for n in y:
            if n not in SEEN:
                mu, cov = b.predict(hz(n), w)
                e.append((y[n] - mu)[have])
                i.append((np.abs(y[n] - mu) / np.sqrt(np.diag(cov)))[have] < 1.96)
        out[c] = (rmse(e), float(np.mean(np.concatenate(i))))
    return out


def points(have, numbers):
    return np.array([(hz(n), s) for n in numbers for s in range(SEG) if have[s]], float)


def values(have, y, numbers, mean):
    return np.concatenate([(y[n] - mean[n])[have] for n in numbers])


def curves(data):
    """Each patient's level removed, then the mean brightness at each image number."""
    level = {c: np.mean([v[h] for v in y.values()]) for c, (h, y) in data.items()}
    return level, {n: np.mean([(y[n] - level[c])[h].mean() for c, (h, y) in data.items() if n in y]) for n in range(1, 14)}


def smooth(code):
    data = load()
    have, y = data.pop(code)
    level, mean = curves(data)
    h = fit([(points(a, sorted(v)), values(a, v, sorted(v), mean) - level[c]) for c, (a, v) in data.items()])
    base = np.mean([(y[k] - mean[k])[have].mean() for k in SEEN])
    x, new = points(have, SEEN), [n for n in y if n not in SEEN]
    mu, cov = predict(h, x, values(have, y, SEEN, mean) - base, points(have, new))
    e = values(have, y, new, mean) - base - mu
    return rmse([e]), float(np.mean(np.abs(e) / np.sqrt(np.diag(cov)) < 1.96)), np.exp(h).round(3).tolist()


def main():
    data = load()
    codes = list(data)
    with ProcessPoolExecutor(6) as ex:
        s, g = [ex.submit(soft, v) for v in SIGMAS], list(ex.map(smooth, codes))
        s = dict(zip(SIGMAS, (f.result() for f in s)))
    res = {"soft": [], "smooth": [v[0] for v in g]}
    inside = {"soft": [], "smooth": [v[1] for v in g]}
    for c in codes:
        best = min(SIGMAS, key=lambda v: np.mean([s[v][k][0] for k in codes if k != c]))
        res["soft"].append(s[best][c][0])
        inside["soft"].append(s[best][c][1])
    for k in ("mean", "nearest", "interpolation"):
        res[k] = [rmse([(y[n] - guesses(y, n)[k])[h] for n in y if n not in SEEN]) for h, y in data.values()]
    ref = min(("mean", "nearest", "interpolation"), key=lambda k: np.mean(res[k]))
    out = {"rmse": {k: round(float(np.mean(v)), 3) for k, v in res.items()}, "best_guess": ref, "settings_example": g[0][2]}
    for k in ("soft", "smooth"):
        d = np.array(res[k]) - np.array(res[ref])
        out[k] = {"better_in": int((d < 0).sum()), "p": float(wilcoxon(d).pvalue), "inside_95": round(float(np.mean(inside[k])), 3)}
    print(json.dumps(out, indent=1))
    (HERE / "data" / "g1b.json").write_text(json.dumps(out, indent=1), newline="\n")


if __name__ == "__main__":
    main()
