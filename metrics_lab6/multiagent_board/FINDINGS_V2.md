# Experiment 19, version 2: findings so far (20 December 2026)

The arms without an LLM are complete. The pairwise agent (P2) waits for API quota. Tables are in `RESULTS_V2.md` and
`ROBUSTNESS_V2.md`.

1. **The equal-weight ranking over six measurements (R2) is the best result so far:** 12 exact, 23 of 25 within one image,
   18 Hz, without any LLM call. The current product has 12, 21 and 20 Hz. 23 is the most the 8% banding limit allows.
   The rule was committed before its result was computed.
2. **It is not proof of an improvement.** R2 gains two cases (P05, P23) and loses none, exact McNemar p = 0.50. The
   measurements were also chosen by people who had already seen these 25 patients.
3. **The result is fragile.** Leaving out any one measurement gives 19 to 21. Random weights give a median of 20, and only
   19% reach 22. Choosing the measurement set on the other 24 patients (N2) gives 21, the same as the product. So a fair
   expectation for new patients is closer to 21 than to 23.
4. **The new measurements seem to carry useful information.** The three old ones alone give 19 with this ranking, the three
   new ones alone 22, all six 23.
5. **First replies of the pairwise agent:** P02 agrees with R2 and the expert. On P05 it moved from the expert's image 4 to
   image 6, so P2 cannot do better than R2 within one image.

## What to do with this

- Do not put R2 in the product yet. Freeze it as it is and test it once on new patients.
- Finish P2, about 31 requests, to report the planned primary comparison.
- Ask the doctor about P05 and P23, where R2 and the product differ, and about the 8% limit on P07 and P14.
