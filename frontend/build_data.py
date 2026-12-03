"""Build the fixtures the CardioTuneAI frontend reads.

Run from the repository root:

    python3 frontend/build_data.py

Everything written here is derived from files already in the repository. Nothing
is invented: a value the sources do not hold is written as null and the UI shows
it as not available.

Sources
  Dr-Dataset/1st_cohort_SAX/<id>/*.dcm          DICOM headers (pixels are read by the browser)
  1stcohortSAX (1).xlsx                          offset manifest: Min / Step / Max Hz, reference image no
  Agentic_Cardiac_MRI_Outputs/agent_outputs_exp11/<id>/   Stage A findings, consistency, narrative, audit, loop trace
  Agentic_Cardiac_MRI_Outputs/exp11_pipeline.log  observed tool events with timestamps
  metrics_lab5/agentic_reasoning/data/ground_truth.csv     reference offset
  outputs_exp17_dinov2_bilstm/…, metrics_lab5/…/outputs_exp18_vit_bilstm_gated/…   evaluation rows

Writes
  frontend/data/studies.json     Study + Offset + AnalysisRun view models (see js/contracts.js)
  frontend/data/evaluation.json  aggregate and case-level evaluation
"""
import csv
import json
import re
from datetime import datetime
from pathlib import Path

import openpyxl
import pydicom

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "frontend" / "data"
DICOM_ROOT = ROOT / "Dr-Dataset" / "1st_cohort_SAX"
EXCEL = ROOT / "1stcohortSAX (1).xlsx"
EXP11 = ROOT / "Agentic_Cardiac_MRI_Outputs" / "agent_outputs_exp11"
LOG = ROOT / "Agentic_Cardiac_MRI_Outputs" / "exp11_pipeline.log"
GT_CSV = ROOT / "metrics_lab5" / "agentic_reasoning" / "data" / "ground_truth.csv"
EXP17_CSV = ROOT / "outputs_exp17_dinov2_bilstm" / "dinov2_bilstm_loocv_results.csv"
EXP18_CSV = ROOT / "metrics_lab5" / "agentic_reasoning" / "outputs_exp18_vit_bilstm_gated" / "per_patient_evaluation.csv"
ADRE = EXP11 / "adre_cases.json"

TS = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),(\d{3})\s+(\w+)\s+(\S+)\s+\|\s+(.*)$")
TS_FMT = "%Y-%m-%d %H:%M:%S"

SCORE_DEFINITION = ("Stage A composite score from the Exp 10 fusion selector, 0 to 1, higher is better. "
                    "Reported weights: 1 − banded fraction 0.70, neural ranker 0.20, centre prior 0.10. "
                    "Not a probability and not comparable across model versions.")
MARGIN_DEFINITION = ("Exp 11 heuristic from the banded-fraction margin across the passband. "
                     "Uncalibrated: it is not a probability that the offset is correct.")


def rel(p):
    return Path(p).relative_to(ROOT).as_posix()


def num(x, n=4):
    return None if x is None else round(float(x), n)


def hz_label(hz):
    if hz is None:
        return "unknown"
    return "0" if hz == 0 else f"{'+' if hz > 0 else '−'}{abs(hz):g}"


# ---------------------------------------------------------------- manifest
def load_manifest():
    wb = openpyxl.load_workbook(EXCEL, data_only=True)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))
    hdr_i = next(i for i, r in enumerate(rows) if r and "Anonymized ID" in r)
    hdr = rows[hdr_i]
    col = {name: hdr.index(name) for name in hdr if name}
    out = {}
    for r in rows[hdr_i + 1:]:
        pid = r[col["Anonymized ID"]]
        if not pid:
            continue
        out[pid] = {
            "plane": r[col["Plane"]],
            "minHz": float(r[col["Min Freq (Hz)"]]),
            "stepHz": float(r[col["Freq Step (Hz)"]]),
            "maxHz": float(r[col["Max Freq (Hz)"]]),
            "manualHz": float(r[col["Manual frequency (Hz)"]]),
            "imageNo": int(r[col["image no"]]),
        }
    return out


def load_gt():
    with open(GT_CSV, encoding="utf-8") as f:
        return {row["patient_id"]: row for row in csv.DictReader(f)}


# ---------------------------------------------------------------- DICOM
def read_headers(pid):
    files = sorted((DICOM_ROOT / pid).glob("*.dcm"))
    out = []
    for f in files:
        h = pydicom.dcmread(f, stop_before_pixels=True)
        out.append({
            "file": "../" + rel(f).replace("\\", "/"),
            "fileName": f.name,
            "bytes": f.stat().st_size,
            "instanceNumber": int(h.InstanceNumber),
            "seriesUid": str(h.SeriesInstanceUID),
            "seriesNumber": int(getattr(h, "SeriesNumber", 0) or 0) or None,
            "transferSyntax": str(h.file_meta.TransferSyntaxUID),
            "rows": int(h.Rows), "cols": int(h.Columns),
            "pixelSpacing": [float(x) for x in h.PixelSpacing] if "PixelSpacing" in h else None,
            "position": [round(float(x), 4) for x in h.ImagePositionPatient] if "ImagePositionPatient" in h else None,
            "orientation": [round(float(x), 6) for x in h.ImageOrientationPatient] if "ImageOrientationPatient" in h else None,
            "window": [float(h.WindowCenter), float(h.WindowWidth)] if "WindowCenter" in h else None,
            "acquisitionTime": str(getattr(h, "AcquisitionTime", "") or "") or None,
            "triggerTime": float(h.TriggerTime) if getattr(h, "TriggerTime", None) not in (None, "") else None,
            "cardiacImages": int(h.CardiacNumberOfImages) if getattr(h, "CardiacNumberOfImages", None) not in (None, "") else None,
            "frames": int(getattr(h, "NumberOfFrames", 1) or 1),
            "imagingFrequencyMHz": float(h.ImagingFrequency) if "ImagingFrequency" in h else None,
            "series": {
                "manufacturer": str(getattr(h, "Manufacturer", "") or "") or None,
                "model": str(getattr(h, "ManufacturerModelName", "") or "") or None,
                "fieldT": float(h.MagneticFieldStrength) if "MagneticFieldStrength" in h else None,
                "sequence": str(getattr(h, "SequenceName", "") or "") or None,
                "sliceThickness": float(h.SliceThickness) if "SliceThickness" in h else None,
                "tr": float(h.RepetitionTime) if "RepetitionTime" in h else None,
                "te": float(h.EchoTime) if "EchoTime" in h else None,
                "flip": float(h.FlipAngle) if "FlipAngle" in h else None,
                "bitsStored": int(h.BitsStored),
                "photometric": str(h.PhotometricInterpretation),
            },
        })
    return out


# ---------------------------------------------------------------- log → trace
def parse_log():
    events = {}
    current = None
    for line in LOG.read_text(encoding="utf-8", errors="replace").splitlines():
        m = TS.match(line)
        if not m:
            continue
        ts = datetime.strptime(m.group(1), TS_FMT).isoformat() + "." + m.group(2)
        level, logger, msg = m.group(3), m.group(4), m.group(5)
        pm = re.search(r"(Patient-[A-Z]+)", msg)
        if "Running pipeline for patient" in msg and pm:
            current = pm.group(1)
        pid = pm.group(1) if pm else current
        if not pid or "accelerate" in logger:
            continue
        events.setdefault(pid, []).append({"ts": ts, "level": level, "logger": logger.split(".")[-1], "msg": msg})
    return events


def build_trace(pid, lines, loop):
    """Observable events only: one per agent iteration (tool chosen and its log lines),
    then consistency, Stage A, narrative and repair. No hidden reasoning."""
    reasons = {it["iteration"]: it.get("reasoning", "") for it in loop.get("iterations", [])}
    out, cur = [], None

    def close(ts):
        if cur and not cur.get("finishedAt"):
            cur["finishedAt"] = ts

    for ln in lines:
        msg = ln["msg"]
        it = re.search(r"\] Iter (\d+): (\d+) unsatisfied items, next_tool=(\w+)", msg)
        if it:
            close(ln["ts"])
            n, tool = int(it.group(1)), it.group(3)
            if tool == "None":
                cur = None
                continue
            purpose = re.sub(r"^Running \w+ to satisfy: ", "", reasons.get(n, ""))
            cur = {"eventId": f"{pid}:iter{n}", "stage": f"Iteration {n}", "toolName": tool,
                   "actionSummary": purpose or f"Run {tool}", "startedAt": ln["ts"], "finishedAt": None,
                   "status": "complete", "log": [], "evidenceIds": []}
            out.append(cur)
            continue
        if "Consistency[" in msg:
            close(ln["ts"]); cur = None
            if any(e["toolName"] == "consistency" for e in out):
                continue
            out.append({"eventId": f"{pid}:consistency", "stage": "Reconcile", "toolName": "consistency",
                        "actionSummary": "Compare neural, CV and VLM top picks", "startedAt": ln["ts"],
                        "finishedAt": ln["ts"], "status": "complete", "log": [msg], "evidenceIds": ["claim-neural", "claim-vlm"]})
            continue
        if "Loop done" in msg:
            close(ln["ts"]); cur = None
            out.append({"eventId": f"{pid}:loop", "stage": "Agent loop", "toolName": "reasoning_loop",
                        "actionSummary": "Stop: checklist satisfied or no further tools", "startedAt": ln["ts"],
                        "finishedAt": ln["ts"], "status": "complete", "log": [msg], "evidenceIds": []})
            continue
        if "Stage-C narrative generated" in msg:
            out.append({"eventId": f"{pid}:narrative", "stage": "Stage C", "toolName": "stage_b_narrative",
                        "actionSummary": "Generate the 7-block report narrative", "startedAt": ln["ts"],
                        "finishedAt": ln["ts"], "status": "complete", "log": [msg], "evidenceIds": []})
            continue
        if "Repair found" in msg:
            out.append({"eventId": f"{pid}:repair", "stage": "Audit", "toolName": "repair",
                        "actionSummary": "Check narrative claims against Stage A", "startedAt": ln["ts"],
                        "finishedAt": ln["ts"], "status": "warning", "log": [msg], "evidenceIds": []})
            continue
        if cur is not None and ln["logger"] not in ("pipeline", "reasoning_loop"):
            cur["log"].append(msg)
            if ln["level"] == "WARNING":
                cur["status"] = "warning"
    for e in out:
        if e["toolName"] == "segment":
            e["evidenceIds"] = ["seg"]
        elif e["toolName"] == "banding":
            e["evidenceIds"] = ["claim-banding"]
        elif e["toolName"] == "neural":
            e["evidenceIds"] = ["claim-neural"]
        elif e["toolName"] == "vlm":
            e["evidenceIds"] = ["claim-vlm"]
    return out


# ---------------------------------------------------------------- narrative
def parse_narrative(text):
    sections, cur = [], None
    for raw in text.splitlines():
        s = raw.strip()
        m = re.match(r"^(\d+)\.\s+(.+)$", s)
        head = m.group(2).split("(")[0].strip() if m else ""
        if m and head and head.upper() == head and not raw.startswith((" ", "\t")):
            cur = {"n": int(m.group(1)), "title": head.capitalize(), "lines": []}
            sections.append(cur)
        elif cur is not None and s:
            cur["lines"].append(("• " + s.lstrip("-").strip()) if s.startswith("-") else s)
    return sections


# ---------------------------------------------------------------- study
def verdict_of(s):
    v = s.get("verdict", "reject")
    if v == "reject" and "suboptimal" in (s.get("reason") or "").lower():
        return "suboptimal"
    return v


def build_study(pid, man, gt_row, log_events, run_id):
    headers = read_headers(pid)
    d = EXP11 / pid
    a = json.loads((d / "stage_a.json").read_text(encoding="utf-8"))
    cons = json.loads((d / "consistency.json").read_text(encoding="utf-8"))
    loop = json.loads((d / "loop_trace.json").read_text(encoding="utf-8")) if (d / "loop_trace.json").exists() else {}
    narrative = (d / "narrative.txt").read_text(encoding="utf-8") if (d / "narrative.txt").exists() else ""
    repairs = json.loads((d / "repair_issues.json").read_text(encoding="utf-8")) if (d / "repair_issues.json").exists() else []
    per = sorted(a["per_slice"], key=lambda s: s["slice_idx"])

    warnings = []
    expected = int(round((man["maxHz"] - man["minHz"]) / man["stepHz"])) + 1
    inst = [h["instanceNumber"] for h in headers]
    contiguous = inst == list(range(1, len(inst) + 1))
    if len(headers) != expected:
        warnings.append({"code": "missing-offsets", "severity": "warning",
                         "message": f"Manifest expects {expected} offsets ({hz_label(man['minHz'])} to {hz_label(man['maxHz'])} Hz, step {man['stepHz']:g}); {len(headers)} DICOM files present."})
    if not contiguous:
        missing = sorted(set(range(1, max(inst) + 1)) - set(inst))
        warnings.append({"code": "instance-gap", "severity": "blocking",
                         "message": f"InstanceNumber {', '.join(map(str, missing))} absent. The pipeline assigned offsets by file order "
                                    f"(first file = {hz_label(man['minHz'])} Hz); assigning by InstanceNumber would shift every offset by "
                                    f"{man['stepHz']:g} Hz. Mapping needs review."})
    if len({h["seriesUid"] for h in headers}) > 1:
        warnings.append({"code": "mixed-series", "severity": "blocking", "message": "Files come from more than one series."})
    if len(set(map(lambda h: tuple(h["position"] or []), headers))) > 1:
        warnings.append({"code": "position-mismatch", "severity": "warning", "message": "ImagePositionPatient differs between offsets."})
    if len(per) != len(headers):
        warnings.append({"code": "run-count-mismatch", "severity": "blocking",
                         "message": f"Analysis run has {len(per)} offsets but {len(headers)} files are present."})

    offsets = []
    for i, h in enumerate(headers):
        s = per[i] if i < len(per) else None
        pipeline_hz = s["offset_hz"] if s else None
        by_instance = man["minHz"] + man["stepHz"] * (h["instanceNumber"] - 1)
        offsets.append({
            "offsetId": f"o{i}",
            "hz": pipeline_hz if contiguous else None,
            "hzSource": "manifest" if contiguous else "unknown",
            "hzCandidates": None if contiguous else {"fileOrder": pipeline_hz, "instanceNumber": by_instance},
            "seriesIds": [h["seriesUid"]],
            "frameCount": h["frames"],
            "availability": "available",
            "sortIndex": i,
            "instanceNumber": h["instanceNumber"],
            "file": h["file"], "fileName": h["fileName"], "bytes": h["bytes"],
            "rows": h["rows"], "cols": h["cols"], "pixelSpacing": h["pixelSpacing"],
            "position": h["position"], "window": h["window"],
            "transferSyntax": h["transferSyntax"], "triggerTime": h["triggerTime"],
            "cardiacImages": h["cardiacImages"],
        })

    h0 = headers[0]
    registration = {
        "samePosition": len({tuple(h["position"] or []) for h in headers}) == 1,
        "sameOrientation": len({tuple(h["orientation"] or []) for h in headers}) == 1,
        "sameMatrix": len({(h["rows"], h["cols"], tuple(h["pixelSpacing"] or [])) for h in headers}) == 1,
    }
    registration["verified"] = all(registration.values())

    # ---- ranking
    ranked = sorted(range(len(per)), key=lambda i: -(per[i].get("composite_score") or 0))
    ranking = [{"offsetId": f"o{i}", "rank": r + 1, "rawScore": num(per[i].get("composite_score")),
                "scoreDefinition": SCORE_DEFINITION} for r, i in enumerate(ranked)]
    rec = a["recommended_offset"]
    rec_id = f"o{rec['slice_idx']}"
    run_warnings = []
    if ranking and ranking[0]["offsetId"] != rec_id:
        run_warnings.append({"code": "rec-not-top", "severity": "warning",
                             "message": "Recommended offset is not the highest composite score; the reasoner selected a different candidate."})
    top = ranking[:3]
    if len(top) >= 2 and top[0]["rawScore"] is not None and top[1]["rawScore"] is not None and top[0]["rawScore"] - top[1]["rawScore"] < 0.02:
        run_warnings.append({"code": "close-candidates", "severity": "info",
                             "message": f"Top two composite scores differ by {top[0]['rawScore'] - top[1]['rawScore']:.3f}."})

    # ---- evidence
    seg_lines = [ln["msg"] for ln in log_events if ln["logger"] == "segment"]
    seg_fallback = any("intensity_fallback" in m for m in seg_lines)
    evidence = []

    def ev(eid, **kw):
        e = {"evidenceId": eid, "runId": run_id, "offsetId": None, "frameRef": None, "type": None, "label": None,
             "state": "unavailable", "value": None, "unit": None, "tool": None, "modelVersion": None,
             "overlayRef": None, "uncertainty": None, "citations": [], "qualityFlags": [], "detail": None}
        e.update(kw)
        evidence.append(e)
        return e

    seg_src = next((re.search(r"source slice (\d+)", m) for m in seg_lines if "source slice" in m), None)
    ev("seg", type="segmentation", label="LV / myocardium segmentation", tool="segment",
       state="uncertain" if seg_fallback else "supported",
       offsetId=f"o{seg_src.group(1)}" if seg_src else None,
       frameRef={"instanceNumber": headers[int(seg_src.group(1))]["instanceNumber"], "frame": 1} if seg_src and int(seg_src.group(1)) < len(headers) else None,
       value="intensity fallback" if seg_fallback else "LVSA U-Net",
       modelVersion="intensity_fallback" if seg_fallback else "Unet_LVSA_best",
       qualityFlags=["U-Net checkpoint not found at run time; intensity-based fallback mask used. Banding metrics depend on this mask."] if seg_fallback else [],
       detail="The mask was not saved with the run outputs, so it cannot be drawn as an overlay.",
       citations=[rel(LOG)])

    bfm = [(i, s.get("banded_fraction_myo")) for i, s in enumerate(per) if s.get("banded_fraction_myo") is not None]
    ok = [(i, v) for i, v in bfm if verdict_of(per[i]) != "reject"]
    pool = ok or bfm
    best_i, best_v = min(pool, key=lambda t: t[1]) if pool else (None, None)
    ri = rec["slice_idx"]
    rv = per[ri].get("banded_fraction_myo")
    order = sorted(v for _, v in pool)
    pos = order.index(rv) + 1 if rv in order else None
    for i, s in enumerate(per):
        b = s.get("banding") or {}
        flags = []
        if b.get("overlaps_myocardium"):
            flags.append(f"Band crosses myocardium ({b.get('location') or 'sector unknown'})")
        if b.get("overlaps_lv_pool"):
            flags.append("Band crosses LV blood pool")
        ev(f"bfm:o{i}", offsetId=f"o{i}", frameRef={"instanceNumber": headers[i]["instanceNumber"], "frame": 1},
           type="local-artifact", label="Banded fraction in myocardium", tool="banding",
           state="supported" if i == ri and pos == 1 else ("uncertain" if i == ri else "supported"),
           value=num(s.get("banded_fraction_myo") * 100 if s.get("banded_fraction_myo") is not None else None, 2), unit="%",
           qualityFlags=flags + (["Mask from intensity fallback"] if seg_fallback else []),
           detail=s.get("reason"), citations=[rel(d / "stage_a.json")])
        ev(f"hom:o{i}", offsetId=f"o{i}", frameRef={"instanceNumber": headers[i]["instanceNumber"], "frame": 1},
           type="image-quality", label="Myocardial homogeneity (1 − CoV)", tool="quality", state="supported",
           value=num(s.get("homogeneity"), 3), citations=[rel(d / "stage_a.json")])
        ev(f"cnr:o{i}", offsetId=f"o{i}", frameRef={"instanceNumber": headers[i]["instanceNumber"], "frame": 1},
           type="image-quality", label="CNR, blood pool vs. myocardium", tool="quality", state="supported",
           value=num(s.get("cnr"), 2), citations=[rel(d / "stage_a.json")])
        ev(f"neural:o{i}", offsetId=f"o{i}", type="ranker-score", label="Neural ranker score", tool="neural",
           modelVersion="Exp 5 DINOv2-L stack transformer, LOOCV", state="supported",
           value=num(s.get("neural_score"), 4), citations=["exp5_outputs/exp5_loocv_per_patient.csv"])

    claims = []

    def claim(cid, text, state, refs, tool, note=None):
        claims.append({"claimId": cid, "text": text, "state": state, "evidenceIds": refs, "tool": tool, "note": note})

    hz = lambda i: per[i]["offset_hz"]
    if rv is not None:
        if pos == 1:
            claim("claim-banding", f"Lowest banded fraction in the myocardium among non-vetoed offsets: {rv*100:.1f}% at {hz_label(hz(ri))} Hz.",
                  "supported", [f"bfm:o{ri}"], "banding")
        else:
            claim("claim-banding", f"Banded fraction {rv*100:.1f}% at {hz_label(hz(ri))} Hz ranks {pos} of {len(order)}; lowest is {best_v*100:.1f}% at {hz_label(hz(best_i))} Hz.",
                  "uncertain", [f"bfm:o{ri}", f"bfm:o{best_i}"], "banding")
    acc = (a.get("passband") or {}).get("acceptable_set") or []
    peak = (a.get("passband") or {}).get("peak_idx")
    if not acc:
        claim("claim-passband", "Passband acceptable set is empty for this run.", "not-assessable", [], "physics")
    elif ri in acc:
        claim("claim-passband", f"Inside the passband acceptable set ({', '.join(hz_label(hz(i)) for i in acc)} Hz; peak {hz_label(hz(peak)) if peak is not None else 'unknown'} Hz).",
              "supported", [f"bfm:o{i}" for i in acc], "physics")
    else:
        claim("claim-passband", f"Outside the passband acceptable set ({', '.join(hz_label(hz(i)) for i in acc)} Hz).",
              "contradictory", [f"bfm:o{i}" for i in acc], "physics")
    nt = cons.get("neural_top1")
    if nt is not None:
        claim("claim-neural", f"Neural ranker top-1 is {hz_label(hz(nt))} Hz" + (" (agrees)." if nt == ri else f", not {hz_label(hz(ri))} Hz."),
              "supported" if nt == ri else "contradictory", [f"neural:o{nt}", f"neural:o{ri}"], "neural")
    vt = cons.get("vlm_top1")
    if vt is not None:
        claim("claim-vlm", f"VLM preferred {hz_label(hz(vt))} Hz" + (" (agrees)." if vt == ri else "."),
              "supported" if vt == ri else "contradictory", [], "vlm",
              note="Qwen2-VL-2B-Instruct. Advisory only: zero fusion weight since Exp 9 found a centre bias.")
    claim("claim-seg", "Myocardium mask quality" + (": intensity fallback, U-Net checkpoint missing." if seg_fallback else ": LVSA U-Net."),
          "uncertain" if seg_fallback else "supported", ["seg"], "segment")
    claim("claim-attention", "Model attention map (Grad-CAM) for the recommended offset.", "unavailable", [], "neural",
          note="Not produced by this run. No attention overlay is drawn.")

    # ---- reference
    ref = None
    if gt_row:
        ref_hz = float(gt_row["gt_offset_hz"])
        ref_i = next((i for i, s in enumerate(per) if s["offset_hz"] == ref_hz), None)
        ref = {"hz": ref_hz, "offsetId": f"o{ref_i}" if ref_i is not None else None, "imageNo": man["imageNo"],
               "manualHz": man["manualHz"], "source": f"{rel(GT_CSV)} gt_offset_hz (image no {man['imageNo']} in {EXCEL.name})"}

    lines = log_events
    started = lines[0]["ts"] if lines else None
    finished = next((ln["ts"] for ln in lines if "Outputs saved" in ln["msg"]), lines[-1]["ts"] if lines else None)
    trace = build_trace(pid, lines, loop)
    if seg_fallback:
        for t in trace:
            if t["toolName"] == "segment":
                t["status"] = "warning"
                t["log"].append("Run-level warning at start-up: U-Net checkpoint not found; intensity-based fallback used.")

    run = {
        "runId": f"{run_id}/{pid}",
        "studyId": pid,
        "state": "complete",
        "startedAt": started, "completedAt": finished,
        "modelVersions": {
            "selector": "Exp 10 fused selector (frozen in Exp 11)",
            "neural": "Exp 5 DINOv2-L stack transformer, LOOCV scores",
            "segmentation": "intensity_fallback (U-Net checkpoint not found)" if seg_fallback else "LVSA U-Net",
            "vlm": "Qwen/Qwen2-VL-2B-Instruct",
            "narrative": "freqscout_agent.generation.stage_b_narrative (no LLM load recorded in the run log)",
        },
        "stageStatus": [{"stage": "Stage A findings", "status": "complete"},
                        {"stage": "Agent loop", "status": "complete"},
                        {"stage": "Stage C narrative", "status": "complete"},
                        {"stage": "Narrative audit", "status": "warning" if repairs else "complete"}],
        "ranking": ranking,
        "recommendation": {"offsetId": rec_id, "marginScore": num(rec.get("confidence"), 3), "marginLabel": rec.get("confidence_label"),
                           "marginBasis": rec.get("confidence_basis"), "marginDefinition": MARGIN_DEFINITION, "reason": rec.get("reason")},
        "verdicts": {f"o{i}": {"verdict": verdict_of(s), "reason": s.get("reason"),
                               "band": s.get("banding"), "vlm": s.get("vlm_verdict")} for i, s in enumerate(per)},
        "passband": {"peak": f"o{peak}" if peak is not None else None, "acceptable": [f"o{i}" for i in acc]},
        "agreement": a.get("evidence_agreement"),
        "disagreements": cons.get("disagreements") or [],
        "warnings": run_warnings,
        "evidence": evidence,
        "claims": claims,
        "trace": trace,
        "narrative": parse_narrative(narrative),
        "narrativeAudit": repairs,
        "provenance": {"outputs": rel(d), "log": rel(LOG), "manifest": EXCEL.name, "dicom": rel(DICOM_ROOT / pid)},
    }

    status = "ok"
    if any(w["severity"] == "blocking" for w in warnings):
        status = "needs-review"
    elif warnings:
        status = "warning"

    return {
        "id": pid, "source": "real", "anonymizedLabel": pid,
        "metadataStatus": status, "importWarnings": warnings,
        "manifest": {**man, "expectedOffsets": expected, "source": EXCEL.name,
                     "rule": f"{hz_label(man['minHz'])} Hz + {man['stepHz']:g} Hz × position, from {EXCEL.name}"},
        "series": [{"uid": h0["seriesUid"], "number": h0["seriesNumber"], **h0["series"],
                    "imagingFrequencyMHz": h0["imagingFrequencyMHz"], "rows": h0["rows"], "cols": h0["cols"],
                    "pixelSpacing": h0["pixelSpacing"], "orientation": h0["orientation"],
                    "transferSyntax": h0["transferSyntax"], "triggerTime": h0["triggerTime"],
                    "cardiacImages": h0["cardiacImages"], "frames": h0["frames"]}],
        "frequencyInDicom": len({h["imagingFrequencyMHz"] for h in headers}) > 1,
        "offsets": offsets,
        "registration": registration,
        "reference": ref,
        "run": run,
    }


# ---------------------------------------------------------------- evaluation
def evaluation(studies):
    cases = []
    for s in studies:
        r, ref = s["run"], s["reference"]
        rec_id = r["recommendation"]["offsetId"]
        hz = {o["offsetId"]: o["hz"] for o in s["offsets"]}
        pipeline_hz = {f"o{i}": None for i in range(len(s["offsets"]))}
        stage = json.loads((ROOT / r["provenance"]["outputs"] / "stage_a.json").read_text(encoding="utf-8"))["per_slice"]
        for st in stage:
            pipeline_hz[f"o{st['slice_idx']}"] = st["offset_hz"]
        pred = pipeline_hz[rec_id]
        rank_of_ref = next((e["rank"] for e in r["ranking"] if ref and e["offsetId"] == ref["offsetId"]), None)
        err = abs(pred - ref["hz"]) if ref else None
        step = s["manifest"]["stepHz"]
        cases.append({
            "id": s["id"], "predHz": pred, "refHz": ref["hz"] if ref else None, "manualHz": ref["manualHz"] if ref else None,
            "errorHz": err, "errorSteps": None if err is None else int(round(err / step)), "stepHz": step,
            "outcome": None if err is None else ("exact" if err == 0 else "within" if err <= 25 else "miss"),
            "refRank": rank_of_ref, "top3": rank_of_ref is not None and rank_of_ref <= 3,
            "marginScore": r["recommendation"]["marginScore"], "marginLabel": r["recommendation"]["marginLabel"],
            "mappingStatus": s["metadataStatus"], "nOffsets": len(s["offsets"]),
        })

    def summary(cs):
        cs = [c for c in cs if c["errorHz"] is not None]
        n = len(cs)
        if not n:
            return None
        return {"n": n,
                "top1": round(100 * sum(c["errorHz"] == 0 for c in cs) / n, 1),
                "top3": round(100 * sum(c["top3"] for c in cs) / n, 1),
                "within25": round(100 * sum(c["errorHz"] <= 25 for c in cs) / n, 1),
                "maeHz": round(sum(c["errorHz"] for c in cs) / n, 1)}

    reported = [
        {"id": "Exp 1", "name": "Direct CNN slice scoring", "protocol": "5-fold CV (patient leakage)", "top1": 22.7, "within25": None, "maeHz": 33.8},
        {"id": "Exp 2", "name": "Ranking losses (ListNet + pairwise)", "protocol": "LOOCV", "top1": 3.8, "within25": None, "maeHz": 54.8},
        {"id": "Exp 3", "name": "Siamese pairwise network", "protocol": "LOOCV", "top1": 15.4, "within25": None, "maeHz": 62.5},
        {"id": "Exp 7", "name": "Neural-only agent", "protocol": "LOOCV", "top1": 23.1, "within25": 38.5, "maeHz": 64.4},
        {"id": "Exp 8", "name": "Myocardium-grounded CV fusion", "protocol": "LOOCV", "top1": 30.8, "within25": 42.3, "maeHz": 63.5},
        {"id": "Exp 9", "name": "Fusion + centre physics prior", "protocol": "LOOCV", "top1": 34.6, "within25": 65.4, "maeHz": 26.9},
        {"id": "Exp 10", "name": "Passband fusion selector", "protocol": "LOOCV", "top1": 42.3, "within25": 76.9, "maeHz": 22.1},
        {"id": "Exp 11", "name": "Agentic clinical reasoner", "protocol": "Full pipeline run", "top1": 42.3, "within25": 76.9, "maeHz": 22.1},
    ]
    for r in reported:
        r.update({"n": 26, "source": "Reported in EXPERIMENTS_SUMMARY_TABLE.md (not recomputed)", "computed": False})
    computed = []
    if EXP17_CSV.exists():
        with open(EXP17_CSV, encoding="utf-8") as f:
            rr = list(csv.DictReader(f))
        errs = [abs(float(x["error_hz"])) for x in rr]
        computed.append({"id": "Exp 17", "name": "DINOv2 ViT + BiLSTM ranker", "protocol": "LOOCV", "n": len(rr),
                         "top1": round(100 * sum(x["is_top1"] == "True" for x in rr) / len(rr), 1),
                         "within25": round(100 * sum(e <= 25 for e in errs) / len(rr), 1),
                         "maeHz": round(sum(errs) / len(rr), 1), "source": rel(EXP17_CSV), "computed": True})
    if EXP18_CSV.exists():
        with open(EXP18_CSV, encoding="utf-8") as f:
            rr = list(csv.DictReader(f))
        errs = [abs(float(x["err_hz"])) for x in rr]
        computed.append({"id": "Exp 18", "name": "ViT + BiLSTM with gated LLM arbitration", "protocol": "LOOCV", "n": len(rr),
                         "top1": round(100 * sum(x["is_top1"] == "True" for x in rr) / len(rr), 1),
                         "within25": round(100 * sum(e <= 25 for e in errs) / len(rr), 1),
                         "maeHz": round(sum(errs) / len(rr), 1), "source": rel(EXP18_CSV), "computed": True})

    manual_opposite = sum(1 for c in cases if c["manualHz"] is not None and c["refHz"] is not None and c["manualHz"] == -c["refHz"] and c["refHz"] != 0)
    manual_equal = sum(1 for c in cases if c["manualHz"] is not None and c["manualHz"] == c["refHz"])
    adre = json.loads(ADRE.read_text(encoding="utf-8"))["summary"] if ADRE.exists() else None
    return {
        "dataset": {"origin": "real", "cohort": "1st cohort SAX", "n": len(cases)},
        "run": {"id": studies[0]["run"]["runId"].split("/")[0] if studies else None, "label": "Exp 11 saved outputs"},
        "definitions": {
            "groundTruth": f"Reference offset = gt_offset_hz in {rel(GT_CSV)}, i.e. the radiographer's 'image no' in {EXCEL.name} mapped through that row's Min and Step.",
            "top1": "Agent's recommended offset equals the reference offset.",
            "top3": "Reference offset is among the three highest Stage A composite scores.",
            "tolerance": "Within ±25 Hz: absolute error ≤ 25 Hz (one step on the 25 Hz protocol; less than one step on the 50 Hz protocol).",
            "mae": "Mean absolute error in Hz between recommended and reference offsets.",
            "solved": "No observer 'solved' criterion is recorded in the repository.",
            "manualColumn": f"'Manual frequency (Hz)' in {EXCEL.name} equals the reference in {manual_equal} of {len(cases)} rows and has the opposite sign in {manual_opposite}. Its sign convention is not documented, so it is not used as a second observer.",
        },
        "exp11": {"summary": summary(cases), "summaryExcludingReview": summary([c for c in cases if c["mappingStatus"] != "needs-review"]),
                  "adreSummary": adre, "cases": cases},
        "experiments": reported + computed,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    gt = load_gt()
    log = parse_log()
    first = next(iter(log.values()))[0]["ts"] if log else None
    run_id = "exp11-" + (first[:19].replace("-", "").replace(":", "") if first else "unknown")
    pids = sorted(p.name for p in EXP11.iterdir() if p.is_dir())
    studies = [build_study(pid, manifest[pid], gt.get(pid), log.get(pid, []), run_id) for pid in pids]
    meta = {"generatedFrom": [rel(DICOM_ROOT), EXCEL.name, rel(EXP11), rel(LOG), rel(GT_CSV)], "runId": run_id}
    (OUT / "studies").mkdir(exist_ok=True)
    index = []
    for s in studies:
        (OUT / "studies" / f"{s['id']}.json").write_text(json.dumps(s, separators=(",", ":")))
        r = s["run"]
        rec = next(o for o in s["offsets"] if o["offsetId"] == r["recommendation"]["offsetId"])
        index.append({"id": s["id"], "source": s["source"], "anonymizedLabel": s["anonymizedLabel"],
                      "metadataStatus": s["metadataStatus"], "warningCount": len(s["importWarnings"]),
                      "offsetCount": len(s["offsets"]), "stepHz": s["manifest"]["stepHz"],
                      "analysisState": r["state"], "runId": r["runId"], "recommendedHz": rec["hz"],
                      "recommendedOffsetId": rec["offsetId"], "marginLabel": r["recommendation"]["marginLabel"],
                      "updatedAt": r["completedAt"], "bytes": sum(o["bytes"] for o in s["offsets"])})
    (OUT / "index.json").write_text(json.dumps({"meta": meta, "studies": index}, separators=(",", ":")))
    (OUT / "evaluation.json").write_text(json.dumps(evaluation(studies), separators=(",", ":")))
    flagged = [s["id"] + ":" + s["metadataStatus"] for s in studies if s["metadataStatus"] != "ok"]
    print(f"{len(studies)} studies, run {run_id}; flagged {flagged}")


if __name__ == "__main__":
    main()
