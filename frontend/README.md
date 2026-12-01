# FreqScout review frontend

A static web app for reviewing the agent's bSSFP frequency-offset selection. You can step through each of the 26 scouts, inspect each of its 13 offsets, check the agent's evidence and report, and compare experiments.

It is built on the FreqScout design system (tokens, components and usage rules).

## Run

```bash
python3 frontend/build_data.py
```

```bash
python3 -m http.server 8000 --directory frontend
```

Then open http://localhost:8000. The page has to be served over HTTP, because opening `index.html` as a file blocks the data fetch.

## What's in it

- **Cases** (`#/case/<id>`): the recommendation, its confidence, and the radiographer's choice with the error.
  - The 13-offset sweep, with the acceptable set shaded and the radiographer's pick marked.
  - A slice inspector with full and myocardium-zoom views. Use ← and → to step through offsets.
  - Per-slice metrics, the evidence table with disagreements, the 7-section clinical report (printable), and the narrative audit.
  - Filter cases by misses or low confidence.
- **Results** (`#/results`): the experiment comparison table, plus a per-case signed-error chart and table for the saved Exp 11 outputs.

## Data

`build_data.py` reads these files and writes `data/*.json` plus one WebP sprite per case to `img/`:

| Source | Used for |
| --- | --- |
| `Agentic_Cardiac_MRI_Outputs/agent_outputs_exp11/*` | sweep, verdicts, evidence, report, audit |
| `metrics_lab5/agentic_reasoning/data/ground_truth.csv` | radiographer choice (`gt_image_no` is 1-based) |
| `metrics_lab4/agentic_reasoning/data/patient_strips/*.png` | slice images (label band cropped off) |
| `outputs_exp17_dinov2_bilstm/…loocv_results.csv`, `…/outputs_exp18_vit_bilstm_gated/per_patient_evaluation.csv` | Exp 17 and 18 rows |

Exp 1 to 11 rows are copied from `EXPERIMENTS_SUMMARY_TABLE.md`. Re-run the script after new agent runs.

Stage A labels near-wall offsets `reject`. The narrative calls them suboptimal, so the build script shows them as `suboptimal` whenever the reason says so.

## Performance

- No framework and no build step: one ES module (about 20 KB), three stylesheets, and two JSON files (about 210 KB, gzip-friendly).
- Each case loads only its own sprite (about 40 KB WebP for all 13 slices). The next case's sprite is prefetched.
- Slice changes re-render only the sweep, the viewer and the thumbnails.

## Accessibility

- Verdicts and outcomes use shapes plus words, never colour alone.
- Everything works by keyboard, with visible focus rings and a skip link.
- The error chart has a table alternative, and the layout respects reduced motion.
