"""Gate G3: does surprise notice faults added to real scouts? Rules in amendment 2 of PLAN.md."""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import chi2

from belief import SEG
from extract import sector_map
from g1_real_scouts import BOARD, HERE
from g1b_real_scouts import curves, load, points, values
from smooth import fit, predict

ORDER = (7, 8, 9, 6, 10, 5)
START = 3                                        # index of the first faulty scan
SHIFT = 6                                        # pixels


def delivered(fault):
    """Image really shown for each request."""
    o = list(ORDER)
    if fault == "previous image again":
        return o[:START] + o[START - 1:-1]
    if fault == "50 Hz steps":
        return [7 + 2 * (n - 7) for n in o]
    if fault == "frequency jump":
        return o[:START] + [n + 3 for n in o[START:]]
    return o


FAULTS = ("none", "previous image again", "50 Hz steps", "frequency jump", "patient moved")


def moved(code, seed):
    """Wall signals when the outline is SHIFT pixels off, in a random direction."""
    z = np.load(BOARD / "cache.local" / f"{code}.npz")
    a = np.random.default_rng(seed).uniform(0, 2 * np.pi)
    m = np.roll(z["mask"], (round(SHIFT * np.sin(a)), round(SHIFT * np.cos(a))), (0, 1))
    sec, _ = sector_map(m, 1, 3)
    return {int(n): np.array([np.log(max(i[(m == 2) & (sec == s)].mean(), 1)) if ((m == 2) & (sec == s)).any() else 1.0
                              for s in range(SEG)]) for n, i in zip(z["numbers"], z["images"].astype(float))}


def p_values(h, mean, have, shown):
    """shown: the wall signals in the order received, believed to belong to ORDER."""
    y = dict(zip(ORDER, shown))
    out = []
    for k in range(1, len(ORDER)):
        seen, n = ORDER[:k], ORDER[k]
        base = np.mean([(y[j] - mean[j])[have].mean() for j in seen])
        mu, cov = predict(h, points(have, seen), values(have, y, seen, mean) - base, points(have, [n]))
        d = values(have, y, [n], mean) - base - mu
        out.append(float(chi2.sf(d @ np.linalg.solve(cov, d), len(d))))
    return out


def one(args):
    i, code = args
    data = load()
    have, y = data.pop(code)
    level, mean = curves(data)
    h = fit([(points(a, sorted(v)), values(a, v, sorted(v), mean) - level[c]) for c, (a, v) in data.items()])
    m = moved(code, i)
    return {f: p_values(h, mean, have, [m[n] if f == "patient moved" and k >= START else y[n] for k, n in enumerate(delivered(f))])
            for f in FAULTS}


def auc(fault, normal):
    f, n = np.array(fault)[:, None], np.array(normal)[None]
    return float(((f < n) + 0.5 * (f == n)).mean())


def main():
    codes = list(load())
    with ProcessPoolExecutor(6) as ex:
        r = dict(zip(codes, ex.map(one, enumerate(codes))))
    low = {f: [min(x[f]) for x in r.values()] for f in FAULTS}
    cut = 0.05 / (len(ORDER) - 1)
    out = {"normal scans with p < 0.05": round(float(np.mean([p < 0.05 for x in r.values() for p in x["none"]])), 3),
           "cases flagged (p < 0.01)": {f: sum(v < cut for v in low[f]) for f in FAULTS},
           "auc": {f: round(auc(low[f], low["none"]), 3) for f in FAULTS[1:]}}
    print(json.dumps(out, indent=1))
    (HERE / "data" / "g3.json").write_text(json.dumps(out, indent=1), newline="\n")


if __name__ == "__main__":
    main()
