"""Gate G1: after images 4, 7 and 10, does the field model predict the other real images better than simple guesses?"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
BOARD = HERE.parents[1] / "metrics_lab6" / "multiagent_board"
sys.path[:0] = [str(HERE), str(BOARD)]
from belief import SEG, Belief, Particles  # noqa: E402
from extract import sector_map  # noqa: E402

SEEN = (4, 7, 10)
hz = lambda n: 25 * (n - 7)


def walls(f):
    """Image number -> log mean signal of the wall segments. A segment without muscle pixels is dropped for every method."""
    z = np.load(f)
    sec, _ = sector_map(z["mask"], 1, 3)
    myo = z["mask"] == 2
    have = np.array([(myo & (sec == s)).any() for s in range(SEG)])
    return have, {int(n): np.log([max(im[myo & (sec == s)].mean(), 1) if have[s] else 1.0 for s in range(SEG)]) for n, im in zip(z["numbers"], z["images"].astype(float))}


def guesses(y, n):
    s = np.array([y[k] for k in SEEN])
    return {"mean": s.mean(0), "nearest": y[min(SEEN, key=lambda k: (abs(k - n), k))],
            "interpolation": np.array([np.interp(n, SEEN, s[:, j]) for j in range(SEG)])}


def main():
    data = {f.stem: walls(f) for f in sorted((BOARD / "cache.local").glob("P*.npz"))}
    P = Particles(20000, tr=(2.6, 3.6))
    out = {}
    for sigma in (0.15, 0.10, 0.30):
        err = {k: [] for k in ("model", "mean", "nearest", "interpolation")}
        inside = []
        for have, y in data.values():
            b = Belief(P, sigma)
            for k in SEEN:
                b.add(hz(k), y[k], have.astype(float))
            w, _ = b.weights()
            e = {k: [] for k in err}
            for n in y:
                if n in SEEN:
                    continue
                mu, cov = b.predict(hz(n), w)
                e["model"].append((y[n] - mu)[have])
                inside += list((np.abs(y[n] - mu) < 1.96 * np.sqrt(np.diag(cov)))[have])
                for g, v in guesses(y, n).items():
                    e[g].append((y[n] - v)[have])
            for k in err:
                err[k].append(float(np.sqrt(np.mean(np.square(np.concatenate(e[k]))))))
        best = min(("mean", "nearest", "interpolation"), key=lambda k: np.mean(err[k]))
        d = np.array(err["model"]) - np.array(err[best])
        out[sigma] = {"rmse": {k: round(float(np.mean(v)), 3) for k, v in err.items()}, "best_guess": best,
                      "model_better_in": int((d < 0).sum()), "patients": len(d), "p": float(wilcoxon(d).pvalue),
                      "inside_95": round(float(np.mean(inside)), 3)}
        print(sigma, out[sigma], flush=True)
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data" / "g1.json").write_text(json.dumps(out, indent=1), newline="\n")


if __name__ == "__main__":
    main()
