"""Compare the five existing automated offset choices in Exp11 outputs."""

import csv
import json
from collections import Counter
from itertools import combinations
from pathlib import Path


ROOT = Path(__file__).parent / "agent_outputs_exp11"
SOURCES = ("selector", "neural", "cv", "vlm", "passband")


def fleiss_kappa(votes):
    """Nominal Fleiss kappa for complete, equal-sized rating sets."""
    n = len(next(iter(votes)))
    assert all(len(row) == n for row in votes) and n > 1
    counts = [Counter(row) for row in votes]
    observed = sum(sum(c * (c - 1) for c in row.values()) / (n * (n - 1)) for row in counts) / len(votes)
    totals = Counter(value for row in votes for value in row)
    expected = sum((count / (len(votes) * n)) ** 2 for count in totals.values())
    return (observed - expected) / (1 - expected) if expected < 1 else None


assert fleiss_kappa([[0] * 5, [1] * 5]) == 1.0

rows = []
for patient in sorted(ROOT.glob("Patient-*")):
    stage = patient / "stage_a.json"
    if not stage.exists():
        continue
    data = json.loads(stage.read_text(encoding="utf-8"))
    slices = data["per_slice"]
    vlm = [s["slice_idx"] for s in slices if s["vlm_verdict"] == "optimal"]
    assert len(vlm) == 1, f"Expected one VLM vote for {patient.name}"
    slice_hz = {s["slice_idx"]: s["offset_hz"] for s in slices}
    slice_votes = {
        "selector": data["recommended_offset"]["slice_idx"],
        "neural": data["neural_top3"][0],
        "cv": min(slices, key=lambda s: (s["banded_fraction_myo"], s["slice_idx"]))["slice_idx"],
        "vlm": vlm[0],
        "passband": data["passband"]["peak_idx"],
    }
    assert all(vote in slice_hz for vote in slice_votes.values())
    votes = {source: slice_hz[index] for source, index in slice_votes.items()}
    rows.append({"patient_id": patient.name, **votes})

assert len(rows) == 26, f"Expected 26 reports, found {len(rows)}"
out = Path(__file__).parent
with (out / "automated_source_votes.csv").open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=("patient_id", *SOURCES))
    writer.writeheader()
    writer.writerows(rows)

vote_rows = [[row[source] for source in SOURCES] for row in rows]
unanimous = sum(len(set(votes)) == 1 for votes in vote_rows)
majority = sum(max(Counter(votes).values()) >= 3 for votes in vote_rows)
kappa = fleiss_kappa(vote_rows)
pairwise = []
for first, second in combinations(SOURCES, 2):
    exact = sum(row[first] == row[second] for row in rows)
    pairwise.append(f"| {first} vs {second} | {exact}/26 ({exact / 26:.1%}) |")

report = f"""# Automated source agreement (Exp11)

Five existing computational outputs were compared on all 26 patients: selector recommendation, neural top-1, minimum myocardial banded fraction (CV), VLM `optimal` verdict, and passband peak. Votes are RF offsets in Hz in [automated_source_votes.csv](automated_source_votes.csv). Hz is used because Patient-KP has 50 Hz steps while the other patients have 25 Hz steps.

- Exact five-source unanimity: {unanimous}/26 ({unanimous / 26:.1%})
- At least three sources select the same offset: {majority}/26 ({majority / 26:.1%})
- Nominal Fleiss kappa across five sources: {kappa:.3f}

| Pair | Exact agreement |
| --- | ---: |
{chr(10).join(pairwise)}

These sources share inputs and some are combined by the selector; they are **not independent annotators or medical practitioners**. This is inter-method consistency, not clinical validation. Kappa treats all different offsets equally and does not account for neighboring acceptable offsets. The VLM vote is extracted from its `optimal` verdict even when the report rejects that offset.
"""
(out / "AUTOMATED_AGREEMENT.md").write_text(report, encoding="utf-8")
print(report)
