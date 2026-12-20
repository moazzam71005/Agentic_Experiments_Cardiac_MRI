# Experiment 19, version 2: better measurements and pairwise decisions

Written after the first run and committed before any version 2 number was computed. The first run showed that more voices
did not help, so version 2 improves the evidence and makes each decision smaller.

## New measurements (no LLM, no training)

| ID | Measurement | Better |
|---|---|---|
| F | Distance in Hz from the fitted dark band. The bSSFP signal curve is fitted to every pixel over all 13 images, instead of taking the darkest image. Reported as the 5th percentile over the heart muscle, as for N and Q | higher |
| C | Largest connected dark region, in percent of the heart muscle. One solid band is worse than scattered dark pixels | lower |
| R | Mean homogeneity of the image and its direct neighbours: how safe the choice is if the frequency drifts | higher |
| K | Contrast between blood and muscle | context only |
| P | Evenness of the signal in the blood pool | context only |

Fixed in advance: T1 1200 ms, T2 50 ms, flip angle 50 degrees, TR = 2 x TE, 5 Hz grid, residuals averaged over 3 x 3 pixels.
A dark pixel is below 60% of the muscle average, as in the product. K and P take no part in any decision, because we do
not know yet how the expert uses them.

## Arms

All arms keep the 8% banding limit and the screen of version 1, so clear cases keep the Stage A choice.

| ID | Method |
|---|---|
| R2 | Mean rank over six measurements (H, B, D, F, C, R), equal weights, no LLM |
| N2 | As R2, but the set of measurements is chosen on the other 24 patients (leave one patient out) |
| P2 | The three best images of R2 are compared in pairs by one LLM agent; most wins decides, ties go to R2 |

P2 is the proposed method. In each pair the code states which image is better on every measurement, so the agent weighs the
evidence and calculates nothing. It needs at most 3 requests per unclear case.

## Judging

- Primary: P2 against the current product, within one image, exact McNemar test.
- All arms are reported, including the ones that fail. Nothing is adjusted after the numbers are seen; a further idea
  becomes version 3.
- These are the same 25 patients as before. A gain here is a reason to test on new patients, not proof.
- Waiting for the doctor: the reasons behind the choices (a rule card for the agent), and whether the 8% limit holds when
  every image is poor.
