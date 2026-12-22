# Simulation study: plan for the coding agent

**Goal.** Build synthetic frequency scouts (13 images, -150 to +150 Hz) in which the best offset is known, then measure how each selection method holds up as conditions get worse. This is the robustness evidence to have before leaning on the 25 real patients.

**Question the study answers.** When does each method fail, and does it beat "always image 8" once the best offset really varies between patients?

**Success is a clear answer, not a win.** If image 8 or a one-line rule beats our selector, report that.

---

## 1. Rules

1. Work in `simulation/` in this repo. Import `E:\cinescout\core` read-only. Never edit the product from here.
2. Python: this repo's `.venv` (it has torch CPU, scipy, matplotlib, pydicom). It has no pytest; install it there for the tests.
3. This repo is public. Commit code, configs, aggregate tables and images made only from the procedural phantom. Never commit real scouts, crops or masks of them, anything built on a real patient's anatomy, or third-party datasets. Put those in `simulation/local/` and add it to `.gitignore` first.
4. Never use the reader's chosen images to set a simulator parameter. Tuning to image statistics (section 5) is allowed. Tuning to a selector's score is not.
5. No LLM calls. Use `measure()` and `select()` directly, not the full pipeline, so the Groq quota is untouched.
6. Every random draw comes from a recorded seed. Every result table names its config file.
7. Run one U-Net process at a time. Three in parallel used up this machine's memory during the feasibility check.
8. Stop at each gate (G1 to G4). If a gate fails, write down why and stop. Do not loosen the gate.

## 2. What the feasibility check found (22 Dec 2026)

A throwaway prototype was compared with real scouts. These results shape the design.

| Finding | Consequence |
|---|---|
| The standard bSSFP formula matches a pulse-by-pulse Bloch simulation (largest difference 3e-10). | The static-tissue part is easy and correct. Appendix A has the code. |
| The formula alone describes real scouts badly. Fitted per pixel in 24 patients, median R2 was only 0.04 to 0.45, and lowest inside the heart in the two patients inspected. | **A static-only simulator is not good enough.** Do not run the main study on one. |
| In real scouts, blood gets brighter and patchier at the outer offsets. Static theory says it should go dark. Blood was brighter at the outer offsets in 21 of 24 patients, and patchier in 23 of 24. | Flow has to be modelled. |
| Simulated fresh blood (not yet at steady state) gives 0.57 signal at 150 Hz and 0.39 at 0 Hz, so it is brighter near the band. | This reproduces the direction of the real effect from physics, with no painted-on texture. |
| Adding fresh blood and small motion made one test case look closer to real. Its outer images were still too smooth: real blood varied more (CoV about 0.5, prototype about 0.3), with dark speckle and streaks the prototype lacks. | Still to build: outflow, velocity spread, streaks. This is the main technical risk. |
| Using a real image as anatomy left its own shading and bands in the simulation. | Build anatomy from tissue labels, not from a scan's intensities. |
| The TR fit was nearly flat from 2.6 to 3.6 ms. | TR cannot be recovered from the images. Ask for it, and test a range. |

**Target quality:** correct band positions, believable blood artefacts, contrast, noise and motion. The target is not images an expert cannot tell from real ones, and the paper must not say so.

## 3. Reuse, do not rebuild

| Need | Use |
|---|---|
| Metrics per image, null map | `cinescout_core.measure.measure(images, mask, instance_numbers, offsets)` |
| Product rule | `cinescout_core.select.select(rows, load_config())` |
| Heart segmentation | `cinescout_core.segment.Segmenter.shared().consensus(images)` (0 background, 1 LV blood, 2 myocardium, 3 RV blood) |
| Reading real scouts | `cinescout_core.ingest.read_folder(path)`, which sorts by InstanceNumber |
| Confidence intervals | `wilson()` in `E:\cinescout\evals\run_eval.py` |

**Do not evaluate on `E:\cinescout\core\tests\synth.py`.** It is a unit-test phantom that is band-free at image 8 by construction, so it favours image 8.

## 4. The simulator

Layout: `simulation/{signal,anatomy,field,flow,acquire,truth,realism,methods,run,report}.py`, `configs/*.yaml`, `tests/`, `PROTOCOL.md`, `RESULTS.md`.

**4.1 Signal (`signal.py`).** `prof` and `flow_lut` from Appendix A. Defaults: flip 50 degrees, TE = TR/2, TR 3.0 ms (assumed). The scan header gives TE 1.45 ms, which would mean TR near 2.9 ms if the echo is centred. The header's RepetitionTime (about 350 ms) is not the RF TR.
Starting T1/T2 in ms at 3T: myocardium 1200/45, blood 1900/200, fat 380/70. Find and cite a source for each value, and draw each patient's values within about 10%.

**4.2 Anatomy (`anatomy.py`).** Returns a label map and a proton-density map at 256 x 208, 1.33 mm.
- *Level A, first:* procedural. Body, chest-wall fat, lungs, liver, LV blood with papillary muscles, myocardium ring, RV crescent. Randomise size, wall thickness, position and rotation. No licence or privacy issue.
- *Level B, after G2:* heart shapes from public labels. ACDC is reported as CC BY-NC-SA 4.0 on a Hugging Face copy; confirm on the official page. M&Ms has its own agreement: research only, no redistribution. The user registers and downloads; the agent does not.

**4.3 Field map (`field.py`).** `B0 = centre + gradients + second-order terms + a local peak near the lung/inferior wall`, in Hz. Controls: `centre` and `span` (5th to 95th percentile over the myocardium). Take plausible 3T ranges from published cardiac shimming papers and cite them.

**4.4 Blood (`flow.py`).** For each blood voxel, average several groups of spins that differ in:
- pulses received since entering the slice (fresh blood)
- off-resonance change per TR, from moving through the field gradient
- outflow: spins that have left the slice but still add signal
- velocity that changes between phase-encode lines, which causes streaks along the phase-encode direction

Read first: the slice-encoding paper on outflow artefacts in cine bSSFP (PMC10185493), and Schär et al., ISMRM 2004 abstract 2569, on flow artefacts near dark bands at 3T.

**4.5 Acquisition (`acquire.py`).** In order: slice-profile averaging over flip angle, coil shading, k-space sampling at 158 phase-encode lines with streaks, complex noise before magnitude, then 12-bit scaling. Each of the 13 images gets its own small shift and heart-size change.

**4.6 Sign.** `off-resonance = B0 + offset`, and image `i` has offset `-150 + 25*(i-1)`. This is the image-number convention. The value typed on the scanner has the opposite sign in the reader's sheet. Keep scanner values out of this study.

**4.7 Known best offset (`truth.py`).** Computed from the noise-free field map and signal formula, never from the simulated images.
- *Best offset:* the offset at which the 5th percentile, over the myocardium, of distance to the nearest dark band is largest. Bands sit at `(k + 1/2)/TR`.
- *Best image:* the grid image nearest to it.
- *Acceptable set:* every image where at most 1% of the myocardium has static signal below 60% of its on-resonance value.
- *Sensitivity check:* repeat with LV blood included, since a reader may weigh it.

**Bias to state in the paper:** the null-map method uses nearly the same definition, so its simulated score is flattering. Report it as a reference line, not as a winner.

## 5. Realism check

Compute these for the 24 real scouts (exclude the 50 Hz-step patient and the one with a missing image) and for 100 simulated ones. Save only cohort summaries.

1. Blood brightness, outer images (1, 2, 12, 13) divided by central images (6 to 9)
2. Blood CoV in central images, and in outer images
3. Myocardium brightness, outer divided by central
4. Blood-to-myocardium contrast in central images
5. Homogeneity curve across the 13 images: height, width and image-to-image jitter
6. Background noise relative to myocardium signal
7. Median R2 of the static formula fit in blood and in myocardium

**Pass rule:** for each statistic, the simulated median lies inside the real 10th to 90th percentile range. At least 6 of the 7 pass, and both blood statistics (1 and 2) must pass.

Reference values from the feasibility check, using U-Net masks:

| Statistic (24 real scouts) | Median | 10th to 90th percentile |
|---|---|---|
| Blood brightness, outer / central | 1.18 | 0.98 to 1.26 |
| Blood CoV, central images | 0.27 | 0.24 to 0.32 |
| Blood CoV, outer images | 0.48 | 0.36 to 0.61 |
| Myocardium brightness, outer / central | 1.01 | 0.80 to 1.21 |

Also save a side-by-side sheet, real above simulated, in `simulation/local/`. Optional but valuable: a clinician sorts 20 mixed images into real or simulated, and names what gave the simulated ones away.

## 6. Experiments

**Methods.** Always image 7; always image 8; highest homogeneity (the product's base rule); lowest banded fraction; lowest band depth; null map (reference). Report the product rule with and without its "review manually" cases. Learned rankers (EfficientNet, DINOv2 + BiLSTM) are optional and come last: they were trained on the real scouts, so this tests transfer.

**How the best offset is spread.** Run both, and always show both:
- **Uniform:** field centre uniform in +/-75 Hz. Image 8 has no built-in advantage. This is the main robustness test.
- **Clustered:** centre drawn so that best images concentrate near the middle, as in practice. Fix its width from published field data, not from the reader's choices. Image 8 should do well here.

Beating image 8 on the uniform set is expected and is **not** a finding by itself. What matters is how fast each method degrades, and the clustered result.

| ID | What changes | Levels |
|---|---|---|
| E1 | Nothing (easy case) | flow, motion and noise off |
| E2 | Realistic mix, **main result** | settings that passed G2 |
| E3 | Noise | 4 levels |
| E4 | Field span over the heart | 40, 80, 120, 160, 200 Hz |
| E5 | TR | 2.6, 2.9, 3.2, 3.6 ms |
| E6 | Blood artefact strength | off, half, full, 1.5x |
| E7 | Motion between images | 0, 1, 2, 4 mm |
| E8 | Segmentation | true mask, U-Net mask, mask shifted or eroded by 1 to 3 pixels |

Use 300 synthetic patients for E1 and E2, and 100 per level for E3 to E8. Keep the same patients across levels so comparisons are paired. Use true masks except in E8, and in one U-Net run of E2 on 100 cases. First check that the U-Net finds the heart in synthetic images at all; if it does not, report that and keep true masks.

**Report for each cell:** exact, within one image, in the acceptable set, mean error in Hz, misses of 3 or more images, share sent to manual review. Give 95% intervals. Compare each method with image 8 by exact McNemar on the same patients, with Holm correction across methods. The main measure is **acceptable-set rate on E2**.

## 7. Order of work

| Step | Do | Gate |
|---|---|---|
| 1 | Skeleton, `signal`, `anatomy` A, `field`, `truth`, tests | **G1:** all tests in section 8 pass |
| 2 | `flow`, `acquire`, `realism`; tune to section 5 | **G2:** realism pass rule met |
| 3 | Write `PROTOCOL.md`: every setting, seed, method, measure and test. Commit it **before** any method is scored | **G3:** committed, user has seen it |
| 4 | Run E1 and E2, then E3 to E8 | **G4:** rerunning one cell from its seed gives identical numbers |
| 5 | `RESULTS.md` and four figures: example scouts, realism, main result, degradation curves | |
| 6 | Level B anatomy; repeat E2 only | |

**For the meeting with the clinical collaborator:** steps 1 and 2 are enough. Bring the side-by-side sheet and the realism table, and agree the protocol before step 4.

**If G2 fails** after a serious attempt at outflow and streaks, stop and report which statistics fail. Then either narrow the claim to band position in the myocardium only, or move the blood model to KomaMRI (free, Julia). Do not add hand-drawn speckle to pass.

## 8. Tests

1. `prof` agrees with 1,500 pulses of `flow_lut` with no drift, to 1e-6, at three TRs.
2. Signal minimum falls at `1/(2*TR)`, and the pattern repeats every `1/TR`.
3. A uniform field at +50 Hz has best offset -50 Hz, which is image 5. This catches sign errors.
4. Moving the field centre by +25 Hz moves the best image down by one.
5. With noise, flow and motion off and a narrow field span, highest homogeneity lands in the acceptable set in at least 95% of cases. If not, find out why before going on.
6. Best images on the uniform set are spread out, with no image above 25%.
7. Same seed, same pixels.
8. No file outside `simulation/local/` contains a patient code or a real image.

## 9. Needed from people

- **Clinical collaborator:** the true RF TR of the scout; whether readers judge myocardium only or blood too; whether field maps exist for any patient.
- **User:** ACDC registration if Level B goes ahead; approval of `PROTOCOL.md`.

Until the TR arrives, use 3.0 ms and call it an assumption. E5 shows how much it matters.

## 10. What the paper may and may not say

**May:** results hold under a stated physical model; which conditions break each method; the simulator matches the listed statistics of real scouts.

**May not:** that simulated accuracy predicts clinical accuracy; that simulated patients add to the sample of 25; that the images are indistinguishable from real; that the method beats image 8 in patients. On the real data no method does so significantly (image 8: 28% exact, 84% within one).

Say plainly that simulator settings were tuned to image statistics from the same 25-patient cohort, though not to the reader's choices.

---

## Appendix A. Checked physics code

```python
import numpy as np
A = np.deg2rad(50)

def prof(df, TR, T1, T2, a=A):
    """Steady-state bSSFP signal at TE = TR/2. df in Hz, times in ms. Centre of the pass band at df = 0."""
    E1, E2 = np.exp(-TR/T1), np.exp(-TR/T2)
    th = 2*np.pi*df*TR*1e-3 + np.pi
    num = (1-E1)*np.sin(a)*np.sqrt(1 + E2**2 - 2*E2*np.cos(th))
    den = 1 - E1*np.cos(a) - E2**2*(E1-np.cos(a)) - E2*(1-E1)*(1+np.cos(a))*np.cos(th)
    return num/den*np.exp(-TR/2/T2)

def flow_lut(TR=3.0, T1=1900., T2=200., N=90, dfs=np.arange(-360, 361, 6.),
             drifts=(-3., -1., 0., 1., 3.), a=A):
    """Signal of fresh blood after each of N pulses. Returns dfs, drifts, |M|[pulse, df, drift].
    drift = change in off-resonance per TR (Hz). Starts with a half-angle pulse, then alternates sign."""
    d, g = np.meshgrid(dfs, drifts, indexing="ij")
    M = np.stack([0*d, 0*d, 1+0*d])
    def rx(M, a):
        c, s = np.cos(a), np.sin(a)
        return np.stack([M[0], c*M[1]+s*M[2], -s*M[1]+c*M[2]])
    def prec(M, df, t):
        p = 2*np.pi*df*t*1e-3; c, s = np.cos(p), np.sin(p)
        e1, e2 = np.exp(-t/T1), np.exp(-t/T2)
        return np.stack([e2*(c*M[0]+s*M[1]), e2*(-s*M[0]+c*M[1]), 1-e1+e1*M[2]])
    M = prec(rx(M, -a/2), d, TR/2)
    out = []
    for n in range(N):
        df = d + g*n
        H = prec(rx(M, a*(1 if n % 2 == 0 else -1)), df, TR/2)
        out.append(np.hypot(H[0], H[1]))
        M = prec(H, df, TR/2)
    return np.asarray(dfs), np.asarray(drifts), np.array(out)
```
