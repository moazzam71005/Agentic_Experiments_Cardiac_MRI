# CardioTuneAI frontend

A browser workstation for reviewing bSSFP frequency-scout offsets and the evidence behind the agent's pick. Built to the *CardioTuneAI Frontend Design Specification v1.0*. Research prototype: not for clinical decision-making.

It uses plain ES modules with no build step and no dependencies. The DICOM files are decoded in the browser.

## Run

From the **repository root** (the app reads the DICOMs in `Dr-Dataset/`):

```bash
python3 frontend/build_data.py
```

```bash
python3 -m http.server 8000
```

Then open http://localhost:8000/frontend/.

`build_data.py` needs `pydicom` and `openpyxl`. It only has to run again when the pipeline outputs change. The generated `data/` folder is committed.

## Screens

| Route | What it is |
| --- | --- |
| `#/overview` | Studies that need attention, the latest runs, and the headline numbers (computed from the run outputs, with their definitions). |
| `#/studies` | Study library: search, filters, sortable columns. |
| `#/studies/import` | Five-step import: select, validate, map offsets, review, open. Imported files stay in memory for the session only. |
| `#/studies/:id/analyze` | The workstation. Its parts are described below. |
| `#/studies/:id/evidence` | The image (about 62% of the width) beside the claims, the evidence items for the shown offset, the tool trace (an observable log, not reasoning), and the generated narrative with its audit. |
| `#/reports/:id` | Document preview with print/PDF and JSON export. Generated text is boxed and labelled. Every page carries the run ID, a timestamp and the research disclaimer. |
| `#/evaluation` | Real cohort only. Filters, the per-study plot and table, the experiment history (computed rows vs. reported rows), and the definitions. |
| `#/settings` | Theme, reduced motion, playback, shortcuts, limits, model status, diagnostics. |
| `#/demo` | A deterministic synthetic phantom, labelled everywhere, with one image deliberately missing. |

The workstation (`#/studies/:id/analyze`) has five parts:

- An offsets pane on the left.
- A DICOM viewer in the centre, with W/L, zoom, pan, invert, reset and fullscreen.
- A recommendation panel on the right. It shows rank, the score with its definition, "why this offset", alternatives and data quality.
- A filmstrip with a visible sort mode.
- Side-by-side comparison.

The panes can be resized, and their sizes are remembered. Below 1440 px the panel becomes a drawer. Below 768 px the screen is read-only.

## Data honesty rules the UI enforces

- **Offset Hz:** the Hz value is not stored in these DICOMs; it comes from the cohort manifest (`hzSource: manifest`).
  - Patient-BVE has no InstanceNumber 1, so its mapping is ambiguous. Its offsets show as **unknown** until a person chooses a mapping in *Review mapping*. That choice lasts for the session only and is marked `manual`.
- **No cine:** every offset is one single-frame image, so cine playback is disabled and the UI says why.
- **Scores:** a score is always shown with its definition. The Exp 11 margin is uncalibrated and is never called confidence.
- **Comparison:** linked zoom and pan are offered only when the geometry matches. Swipe and difference views stay disabled because intensity normalisation is not verified.
- **Missing outputs:** missing items, such as the Grad-CAM map and the segmentation mask, are shown as *unavailable*. Nothing is drawn in their place.
- **Evaluation:** only the 26 real studies count. Imported and synthetic data never do.

## Tests

```bash
node --test frontend/tests/unit/*.test.mjs
```

```bash
node frontend/tests/e2e/acceptance.mjs
```

The unit tests cover DICOM parsing on all 323 real files, the data contract, and the demo. The acceptance script needs Playwright with Chromium, and it checks spec section 11, items 8 to 19.

## Privacy

Preferences are the only thing kept in `localStorage`. Imports, mapping choices and captures stay in memory. Nothing is sent to an analytics or telemetry service, and error messages shown in the UI have file paths removed.
