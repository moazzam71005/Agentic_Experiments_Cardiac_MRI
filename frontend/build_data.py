"""Build the static data the FreqScout frontend reads.

Run from the repository root:

    python3 frontend/build_data.py

Reads the Exp 11 agent outputs, the radiographer ground truth, the Exp 17/18
LOOCV results and the patient strip images, and writes:

    frontend/data/cases.json     every case: sweep, verdicts, evidence, report
    frontend/data/results.json   experiment comparison + per-case errors
    frontend/img/<id>.webp       one sprite per case, 13 tiles side by side
    frontend/img/<id>-myo.webp   the same, zoomed on the myocardium
"""
import csv
import json
import re
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "frontend"
EXP11 = ROOT / "Agentic_Cardiac_MRI_Outputs" / "agent_outputs_exp11"
STRIPS = ROOT / "metrics_lab4" / "agentic_reasoning" / "data" / "patient_strips"
GT_CSV = ROOT / "metrics_lab5" / "agentic_reasoning" / "data" / "ground_truth.csv"
EXP17_CSV = ROOT / "outputs_exp17_dinov2_bilstm" / "dinov2_bilstm_loocv_results.csv"
EXP18_DIR = ROOT / "metrics_lab5" / "agentic_reasoning" / "outputs_exp18_vit_bilstm_gated"

N_SLICES = 13
TILE = 200          # output tile edge in px (sprite is 13 * TILE wide)
LABEL_BAND = 0.19   # fraction of strip height holding the baked-in "#n / Hz" label
STEP_HZ = 25


def r(x, n=4):
    return None if x is None else round(float(x), n)


def verdict_of(s):
    """Stage A writes 'reject' for both hard vetoes and near-wall offsets;
    the narrative calls the latter suboptimal, so split them the same way."""
    v = s.get("verdict", "reject")
    if v == "reject" and "suboptimal" in (s.get("reason") or "").lower():
        return "suboptimal"
    return v


def parse_narrative(text):
    """Split the 7-block narrative into [{n, title, lines}]."""
    sections, cur = [], None
    for raw in text.splitlines():
        m = re.match(r"^(\d+)\.\s+(.+)$", raw.strip())
        head = m.group(2).split("(")[0].strip() if m else ""
        if m and head and head.upper() == head and not raw.startswith((" ", "\t")):
            cur = {"n": int(m.group(1)), "title": head.capitalize(), "lines": []}
            sections.append(cur)
        elif cur is not None and raw.strip():
            cur["lines"].append(raw.strip().lstrip("-").strip() if raw.lstrip().startswith("-") else raw.strip())
            if raw.lstrip().startswith("-"):
                cur["lines"][-1] = "• " + cur["lines"][-1]
    return sections


def load_gt():
    gt = {}
    with open(GT_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            gt[row["patient_id"]] = {"slice": int(row["gt_image_no"]) - 1, "hz": float(row["gt_offset_hz"])}
    return gt


def tiles_from_strip(path):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    tw = w / N_SLICES
    top = int(h * LABEL_BAND)
    out = Image.new("RGB", (TILE * N_SLICES, TILE), (0, 0, 0))
    for i in range(N_SLICES):
        box = (round(i * tw), top, round((i + 1) * tw), h)
        tile = im.crop(box)
        side = min(tile.size)
        cx, cy = tile.size[0] / 2, tile.size[1] / 2
        tile = tile.crop((int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2)))
        out.paste(tile.resize((TILE, TILE), Image.LANCZOS), (i * TILE, 0))
    return out


def build_images(pid):
    made = {}
    for kind, suffix in (("full", ""), ("myo", "-myo")):
        src = STRIPS / f"{pid}_{'full' if kind == 'full' else 'myo_zoom'}_strip.png"
        if not src.exists():
            continue
        dst = OUT / "img" / f"{pid}{suffix}.webp"
        tiles_from_strip(src).save(dst, "WEBP", quality=72, method=6)
        made[kind] = f"img/{dst.name}"
    return made


def build_cases(gt):
    cases = []
    for d in sorted(p for p in EXP11.iterdir() if p.is_dir()):
        pid = d.name
        a = json.loads((d / "stage_a.json").read_text(encoding="utf-8"))
        cons = json.loads((d / "consistency.json").read_text(encoding="utf-8"))
        narrative = (d / "narrative.txt").read_text(encoding="utf-8") if (d / "narrative.txt").exists() else ""
        repairs = json.loads((d / "repair_issues.json").read_text(encoding="utf-8")) if (d / "repair_issues.json").exists() else []

        slices = []
        for s in sorted(a["per_slice"], key=lambda s: s["slice_idx"]):
            b = s.get("banding") or {}
            slices.append({
                "i": s["slice_idx"],
                "hz": s["offset_hz"],
                "score": r(s.get("composite_score")),
                "verdict": verdict_of(s),
                "homogeneity": r(s.get("homogeneity")),
                "cnr": r(s.get("cnr"), 3),
                "bfm": r(s.get("banded_fraction_myo")),
                "burden": r(s.get("banding_burden")),
                "neural": r(s.get("neural_score")),
                "vlm": s.get("vlm_verdict"),
                "band": {
                    "present": bool(b.get("present")),
                    "location": b.get("location"),
                    "severity": b.get("severity"),
                    "myo": bool(b.get("overlaps_myocardium")),
                    "pool": bool(b.get("overlaps_lv_pool")),
                },
                "reason": s.get("reason"),
            })

        rec = a["recommended_offset"]
        pb = a.get("passband") or {}
        acc = pb.get("acceptable_set") or []
        g = gt.get(pid)
        err = None if g is None else abs(rec["offset_hz"] - g["hz"])
        cases.append({
            "id": pid,
            "slices": slices,
            "rec": {"i": rec["slice_idx"], "hz": rec["offset_hz"], "confidence": r(rec.get("confidence"), 3),
                    "label": rec.get("confidence_label"), "basis": rec.get("confidence_basis"), "reason": rec.get("reason")},
            "passband": {"peak": pb.get("peak_idx"), "acceptable": acc, "rejected": pb.get("rejected_set") or []},
            "neighbours": [n["slice_idx"] for n in a.get("acceptable_neighbors") or []],
            "evidence": {
                "neural": cons.get("neural_top1"),
                "cv": cons.get("cv_top1"),
                "vlm": cons.get("vlm_top1"),
                "agreement": a.get("evidence_agreement"),
                "disagreements": cons.get("disagreements") or a.get("disagreements") or [],
                "sources": a.get("evidence_sources") or [],
            },
            "gt": g,
            "errorHz": err,
            "outcome": None if err is None else ("exact" if err == 0 else "within" if err <= STEP_HZ else "miss"),
            "report": parse_narrative(narrative),
            "repairs": repairs,
            "images": build_images(pid),
        })
    return cases


def summarise(errors, hits):
    n = len(errors)
    return {
        "n": n,
        "top1": round(100 * sum(1 for e in errors if e == 0) / n, 1),
        "within": round(100 * sum(1 for e in errors if e <= STEP_HZ) / n, 1),
        "mae": round(sum(errors) / n, 1),
    }


def build_results(cases):
    # Exp 1 to 11 as reported in EXPERIMENTS_SUMMARY_TABLE.md (LOOCV unless stated).
    rows = [
        {"id": "Exp 1", "name": "Direct CNN slice scoring", "detail": "ResNet18, 5-fold CV (optimistic, leakage)", "top1": "22.7%", "clinical": None, "mae": "33.8 Hz", "protocol": "5-fold"},
        {"id": "Exp 2", "name": "Ranking losses", "detail": "ListNet + pairwise margin", "top1": "3.8%", "clinical": None, "mae": "54.8 Hz"},
        {"id": "Exp 3", "name": "Siamese pairwise network", "detail": "EfficientNet-B0, 78 pairs per case", "top1": "15.4%", "clinical": None, "mae": "62.5 Hz"},
        {"id": "Exp 7", "name": "Neural-only agent", "detail": "DINOv2-L ranker prior", "top1": "23.1%", "clinical": "38.5%", "mae": "64.4 Hz"},
        {"id": "Exp 8", "name": "Myocardium-grounded CV", "detail": "LVSA U-Net + banded fraction", "top1": "30.8%", "clinical": "42.3%", "mae": "63.5 Hz"},
        {"id": "Exp 9", "name": "Fusion + centre prior", "detail": "Gaussian prior, VLM weight 0", "top1": "34.6%", "clinical": "65.4%", "mae": "26.9 Hz"},
        {"id": "Exp 10", "name": "Passband fusion", "detail": "1 − BFM 0.70, neural 0.20, prior 0.10", "top1": "42.3%", "clinical": "76.9%", "mae": "22.1 Hz"},
        {"id": "Exp 11", "name": "Agentic clinical reasoner", "detail": "Exp 10 selector + evidence reconciliation", "top1": "42.3%", "clinical": "76.9%", "mae": "22.1 Hz"},
    ]
    if EXP17_CSV.exists():
        with open(EXP17_CSV, encoding="utf-8") as f:
            rr = list(csv.DictReader(f))
        errs = [abs(float(x["error_hz"])) for x in rr]
        s = summarise(errs, None)
        rows.append({"id": "Exp 17", "name": "DINOv2 ViT + BiLSTM ranker", "detail": f"LOOCV, n = {s['n']}", "top1": f"{s['top1']}%", "clinical": f"{s['within']}%", "mae": f"{s['mae']} Hz"})
    p18 = EXP18_DIR / "per_patient_evaluation.csv"
    if p18.exists():
        with open(p18, encoding="utf-8") as f:
            rr = list(csv.DictReader(f))
        errs = [abs(float(x["err_hz"])) for x in rr]
        s = summarise(errs, None)
        rows.append({"id": "Exp 18", "name": "Gated LLM arbitration", "detail": f"ViT+BiLSTM, arbitration on low margin, n = {s['n']}", "top1": f"{s['top1']}%", "clinical": f"{s['within']}%", "mae": f"{s['mae']} Hz"})

    def mae_of(row):
        return float(row["mae"].split()[0])
    loocv = [x for x in rows if x.get("protocol") != "5-fold" and x["clinical"]]
    best = min(loocv, key=lambda x: (mae_of(x), -float(x["clinical"].rstrip("%"))))
    best["best"] = True

    per_case = [{"id": c["id"], "predHz": c["rec"]["hz"], "gtHz": c["gt"]["hz"] if c["gt"] else None,
                 "errorHz": c["errorHz"], "outcome": c["outcome"], "confidence": c["rec"]["confidence"]}
                for c in cases]
    errs = [c["errorHz"] for c in cases if c["errorHz"] is not None]
    return {"experiments": rows, "exp11": {"summary": summarise(errs, None), "cases": per_case}}


def main():
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    (OUT / "img").mkdir(parents=True, exist_ok=True)
    gt = load_gt()
    cases = build_cases(gt)
    (OUT / "data" / "cases.json").write_text(json.dumps(cases, separators=(",", ":")))
    (OUT / "data" / "results.json").write_text(json.dumps(build_results(cases), separators=(",", ":")))
    print(f"{len(cases)} cases, {sum(1 for c in cases if c['images'])} with images")


if __name__ == "__main__":
    main()
