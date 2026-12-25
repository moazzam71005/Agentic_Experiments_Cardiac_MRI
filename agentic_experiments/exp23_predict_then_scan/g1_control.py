"""Control for G1b (added after its result): is the learned belief better than "mean of the seen images + average curve"?

Two tasks: far (seen 4, 7, 10; predict the rest, as in G1b) and next (seen 6, 7, 8, 9; predict 5 and 10, one step away).
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import wilcoxon

from g1_real_scouts import HERE
from g1b_real_scouts import curves, load, points, rmse, values
from smooth import fit, predict

TASKS = {"far": ((4, 7, 10), (1, 2, 3, 5, 6, 8, 9, 11, 12, 13)), "next": ((6, 7, 8, 9), (5, 10))}


def one(code):
    data = load()
    have, y = data.pop(code)
    level, mean = curves(data)
    h = fit([(points(a, sorted(v)), values(a, v, sorted(v), mean) - level[c]) for c, (a, v) in data.items()])
    out = {}
    for t, (seen, new) in TASKS.items():
        new = [n for n in new if n in y]
        base = np.mean([(y[k] - mean[k])[have].mean() for k in seen])
        mu, cov = predict(h, points(have, seen), values(have, y, seen, mean) - base, points(have, new))
        e = values(have, y, new, mean) - base - mu
        plain = np.mean([y[k] for k in seen], 0)
        curve = np.mean([y[k] - mean[k] for k in seen], 0)
        near = {n: y[min(seen, key=lambda k: abs(k - n))] for n in new}
        s = float(e @ np.linalg.solve(cov, e) / len(e))
        out[t] = {"belief": rmse([e]), "mean": rmse([(y[n] - plain)[have] for n in new]),
                  "mean + curve": rmse([(y[n] - curve - mean[n])[have] for n in new]),
                  "nearest + curve": rmse([(y[n] - mean[n] - near[n] + mean[min(seen, key=lambda k: abs(k - n))])[have] for n in new]),
                  "inside": float(np.mean(np.abs(e) / np.sqrt(np.diag(cov)) < 1.96)), "surprise_per_value": s}
    return out


def main():
    with ProcessPoolExecutor(6) as ex:
        r = list(ex.map(one, load()))
    res = {}
    for t in TASKS:
        v = {k: np.array([x[t][k] for x in r]) for k in r[0][t]}
        res[t] = {k: round(float(x.mean()), 3) for k, x in v.items()}
        for k in ("mean + curve", "nearest + curve"):
            d = v["belief"] - v[k]
            res[t]["against " + k] = {"better_in": int((d < 0).sum()), "p": float(wilcoxon(d).pvalue)}
    print(json.dumps(res, indent=1))
    (HERE / "data" / "g1_control.json").write_text(json.dumps(res, indent=1), newline="\n")


if __name__ == "__main__":
    main()
