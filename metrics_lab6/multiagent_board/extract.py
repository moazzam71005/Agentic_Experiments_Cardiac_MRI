"""Measure the 25 series once and store numbers only, under case codes (P01..P25, the product evaluation's order).

The expert's choices go to a separate file that only score.py reads, so no agent code can see them.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pydicom

HERE = Path(__file__).resolve().parent
EXCLUDE = {"Patient-KP"}   # 50 Hz steps, as in the earlier experiments
SECTORS = 6


def sector_map(mask, lv, rv):
    """Six 60-degree wall segments around the cavity centre. Segments 0, 1 and 5 face the right ventricle."""
    cy, cx = (c.mean() for c in np.nonzero(mask == lv))
    yy, xx = np.indices(mask.shape)
    angle = np.arctan2(yy - cy, xx - cx)
    r = np.nonzero(mask == rv)
    zero = np.arctan2(r[0].mean() - cy, r[1].mean() - cx) if len(r[0]) else 0.0
    return np.floor(((angle - zero + np.pi / SECTORS) % (2 * np.pi)) / (2 * np.pi / SECTORS)).astype(int) % SECTORS, bool(len(r[0]))


def wrapped_distance(offset, nulls, period):
    d = np.abs(offset - nulls) % period
    return np.minimum(d, period - d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", required=True, type=Path, help="product repository")
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--gt", required=True)
    a = ap.parse_args()
    sys.path[:0] = [str(a.core / "core"), str(a.core / "evals")]
    from cinescout_core.ingest import read_folder
    from cinescout_core.measure import BAND_THRESHOLD, measure, offsets_for
    from cinescout_core.segment import LV, MYO, RV, Segmenter
    from scipy import ndimage
    from run_eval import load_gt

    res = a.core / "evals" / "results"
    recorded = {c["case"]: c for c in json.loads((res / "selector_v0_2_arbitrated.json").read_text())["cases"]}
    neural = json.loads((res / "neural_loocv_scores.local.json").read_text())
    gt, seg, cases, expert = load_gt(a.gt), Segmenter.shared(), {}, {}
    folders = sorted(p for p in a.data.iterdir() if p.is_dir() and p.name not in EXCLUDE)
    for k, folder in enumerate(folders, 1):
        code = f"P{k:02d}"
        series, _ = read_folder(str(folder))
        te = float(pydicom.dcmread(next(p for p in folder.iterdir() if p.is_file()), stop_before_pixels=True).EchoTime)
        period = 1000.0 / (2 * te)   # Hz between dark bands, TR = 2 x TE
        mask, _, dice = seg.consensus_with_agreement(series.images)
        nums = series.instance_numbers
        offs = offsets_for(nums, -150, 25)
        rows, nmap = measure(series.images, mask, nums, offs)
        myo = mask == MYO
        roi = ndimage.binary_dilation(myo, iterations=2)
        sectors, has_rv = sector_map(mask, LV, RV)
        top = max(r.myo_mean for r in rows)
        images = {}
        for img, r, d in zip(series.images, rows, dice):
            px = img[myo].astype(float)
            banded = px < BAND_THRESHOLD * px.mean()
            where = sectors[myo]
            cov = [float(px[where == s].std() / px[where == s].mean()) for s in range(SECTORS) if (where == s).sum() >= 10]
            septal = np.isin(where, (0, 1, 5))
            images[r.image_no] = {
                "offset_hz": r.offset_hz, "homogeneity": round(r.homogeneity, 3), "segment_cov": round(max(cov), 3),
                "banded_pct": round(100 * r.banded_fraction, 1), "band_depth": round(r.trough_depth, 3),
                "septal_pct": round(100 * float(septal[banded].mean()), 0) if banded.any() and has_rv else None,
                "null_hz": round(r.null_distance_hz, 0),
                "null_wrapped_hz": round(float(np.percentile(wrapped_distance(r.offset_hz, nmap[roi], period), 5)), 0),
                "signal": round(r.myo_mean / top, 2), "neural": round(neural[folder.name][str(r.image_no)], 3),
                "mask_dice": round(float(d), 2)}
            assert abs(recorded[code]["homogeneity"][str(r.image_no)] - r.homogeneity) < 1e-6, (code, r.image_no)
        cases[code] = {"images": images, "myocardium_px": int(myo.sum()), "band_spacing_hz": round(period),
                       "stage_a": recorded[code]["stage_a"], "product": recorded[code]["pred"]}
        expert[code] = gt[folder.name]
        print(code, len(nums), "images", flush=True)
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data" / "cases.json").write_text(json.dumps(cases, indent=1), newline="\n")
    (HERE / "data" / "expert.json").write_text(json.dumps(expert, indent=1), newline="\n")


if __name__ == "__main__":
    main()
