"""Version 2 measurements from the local cache; writes numbers only to data/cases_v2.json."""
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
LV, MYO = 1, 2
DARK = 0.60
T1, T2, FLIP, GRID_HZ = 1200.0, 50.0, np.deg2rad(50), 5.0


def profile(off_hz, tr_ms):
    """Steady-state bSSFP signal at a distance `off_hz` from the centre of a dark band."""
    e1, e2, c = np.exp(-tr_ms / T1), np.exp(-tr_ms / T2), np.cos(2 * np.pi * np.asarray(off_hz) * tr_ms / 1000)
    return np.sqrt(1 + e2 * e2 - 2 * e2 * c) / ((1 - e1 * np.cos(FLIP)) * (1 - e2 * c) - e2 * (e1 - np.cos(FLIP)) * (e2 - c))


def fit_bands(images, offsets, tr_ms):
    """Frequency of the dark band at every pixel (Hz, repeating every 1/TR), by least squares with a free amplitude."""
    period = 1000.0 / tr_ms
    grid = np.arange(0, period, GRID_HZ)
    curves = profile(np.asarray(offsets)[None] - grid[:, None], tr_ms)          # grid x images
    curves /= np.linalg.norm(curves, axis=1, keepdims=True)
    y = np.asarray(images, float)
    energy = (y ** 2).sum(0)
    match = np.tensordot(curves, y, axes=(1, 0)) ** 2                             # explained energy, grid x H x W
    residual = np.stack([ndimage.uniform_filter(energy - m, size=3) for m in match])
    return grid[residual.argmin(0)], period


def distance(offset, bands, period):
    d = np.abs(offset - bands) % period
    return np.minimum(d, period - d)


def largest_region(dark):
    lab, n = ndimage.label(dark, structure=np.ones((3, 3)))
    return int(np.bincount(lab.ravel())[1:].max()) if n else 0


def measure(images, numbers, mask, tr_ms):
    offsets = [-150 + 25.0 * (n - 1) for n in numbers]
    myo, pool = mask == MYO, mask == LV
    bands, period = fit_bands(images, offsets, tr_ms)
    hom, out = {}, {}
    for img, n, off in zip(images, numbers, offsets):
        mu = img[myo].mean()
        hom[n] = 1 - img[myo].std() / mu
        out[n] = {"fit_hz": round(float(np.percentile(distance(off, bands[myo], period), 5)), 1),
                  "largest_dark_pct": round(100 * largest_region(myo & (img < DARK * mu)) / int(myo.sum()), 1),
                  "contrast": round(float(img[pool].mean() / mu), 2),
                  "pool_homogeneity": round(float(1 - img[pool].std() / img[pool].mean()), 3)}
    for n in numbers:
        near = [hom[m] for m in (n - 1, n, n + 1) if m in hom]
        out[n]["neighbour_homogeneity"] = round(float(np.mean(near)), 3)
    return out


def main():
    cases = {}
    for f in sorted((HERE / "cache.local").glob("P*.npz")):
        z = np.load(f)
        cases[f.stem] = measure(z["images"].astype(float), [int(n) for n in z["numbers"]], z["mask"], 2 * float(z["te"]))
    (HERE / "data" / "cases_v2.json").write_text(json.dumps(cases, indent=1), newline="\n")
    print(len(cases), "cases")


if __name__ == "__main__":
    main()
