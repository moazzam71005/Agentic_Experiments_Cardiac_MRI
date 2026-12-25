# Experiment 23: first checks, no LLM (25 and 26 December 2026)

25 real scouts, one centre. Rules were committed before each run, except where marked. Files: `data/g1.json`, `g1b.json`,
`g1_control.json`, `g3.json`.

| Gate | Question | Result |
|---|---|---|
| G1 | Does the textbook signal formula predict real walls? | **Failed.** Error 0.71 against 0.36 for a simple guess; worse in 25 of 25 patients |
| G1b | Does either of two repairs? | Soft physics **failed** (0.37). Learned smooth belief **passed** (0.31, better in 24 of 25, p < 0.001) |
| G2 | Is there room for an agent? | **Not run.** It needs the image simulator |
| G3 | Does surprise notice faults added to real scouts? | **Failed as a whole.** Two of four faults pass |

Errors are root mean square, on the log of wall brightness. Three images seen, the rest predicted.

## What we learned

1. **The formula is not enough, in a way that matters.** It says a wall should lose most of its signal at ±150 Hz. In our scouts the
   mean hardly changes and dark dips are shallow. A Bayesian method built only on the formula would be confidently wrong.
2. **The learned belief is honest but modest.** 93% of real values fall inside its 95% range. Against a fairer guess, which is also
   given the average curve of the other patients, it still wins in 22 of 25, but the error is only 9% lower (0.31 against 0.34).
   One step ahead it is not significantly better (0.24 against 0.26, p = 0.16). This control was added after seeing G1b.
3. **A scan tells little about offsets far away.** Similarity fades over about 23 Hz, one step of the scout. So few scans cannot
   replace many by calculation alone.
4. **Passive surprise catches gross faults only.**

| Fault added | AUC (pass at 0.80) | Cases flagged, of 25 |
|---|---|---|
| Patient moved 8 mm | 0.84 | 18 |
| 50 Hz steps | 0.81 | 14 |
| Frequency jump of 75 Hz | 0.70 | 8 |
| Previous image shown again | 0.50 | 6 |
| None (false alarms) | - | 5 |

   Per scan the false alarm rate is right (6.4% at a 5% cut-off). Per case it is too high: 5 of 25 at a cut-off meant to give about 1.

## What this changes: see amendment 3 in `PLAN.md`

Waiting to be surprised is not enough. The agent has to *test its own set-up*, as an experimenter does with a control measurement.

## Limits

Faults were added by us to finished scans, with fixed sizes. Heart outlines come from all 13 images, which a live scan would not
have. The same 25 patients were used to choose the belief and to test the surprise.
