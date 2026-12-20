# Experiment 19, version 2: findings so far (20 December 2026)

The arms without an LLM are complete. The pairwise agent (P2) has finished 20 of 25 cases; P19, P20, P21, P23 and P25 wait for
API quota. Tables are in `RESULTS_V2.md` and `ROBUSTNESS_V2.md`.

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
5. **The pairwise agent (P2) makes the ranking worse.** On the 20 finished cases it is within one image on 15; R2 is on 18 and
   the product on 17. It turned a right choice of R2 into a miss on P05, P15 and P17. Even if the five waiting cases all succeed,
   P2 reaches 20 of 25, below the product, so the planned primary comparison cannot come out in its favour.

6. **Why P2 fails on P15 and P17: it overrates tiny differences.** On P15 it read 0.7 and 1 percent dark muscle as "70% vs
   100%" and chose image 7. On P17 it preferred 0% over 0.6%. Both are far below the 8% limit. The prompt told it to ignore tiny
   differences, but did not say how large a meaningful difference is, and the values carried no % sign, which is partly our fault.
   A version 3 would state the unit and let the code call small differences equal, with the threshold set by the doctor.

## What to do with this

- Do not put R2 in the product yet. Freeze it as it is and test it once on new patients.
- Finish P2, 15 requests, to report the planned primary comparison.
- Ask the doctor about P05 and P23, where R2 and the product differ, and about the 8% limit on P07 and P14.
