# Experiment 20: findings (23 December 2026)

Plan: `PLAN.md` (committed before the run). Tables: `RESULTS.md`. No LLM was used.

1. **The blood pools do carry information about the best offset.** Alone, the LV pool is within one image of the expert on 16 of 25
   cases and the RV pool on 17. The expert's image ranks near the top in both (0.16 and 0.17, where 0.5 is chance).
2. **The heart muscle is still the best single region:** 20 of 25, and the expert's image ranks at 0.08. Alone, neither pool reaches
   "always image 8" (21).
3. **The primary arm fails.** Equal weight on all three regions gives 21 of 25 against 20 for the muscle alone (2 cases gained,
   1 lost, p = 1.00), with fewer exact choices (10 against 13) and a larger error (24 against 22 Hz).
4. **Muscle plus LV pool looks better:** 13 exact, 22 of 25, 18 Hz, gaining P02 and P21 and losing none against the muscle alone
   (p = 0.50). Leave-one-patient-out selection chose this pair for all 25 patients, so the choice of regions is stable.
   It was not the primary arm, the gain is two cases, and "always image 8" already has 21. It is a hypothesis, not a result.
5. **The RV pool pulls the choice away from the expert.** Adding it to muscle plus LV pool turns P02 and
   P15 into misses, gains P23, and costs three exact choices (P02, P03, P13).
   Likely reasons are the thin, irregular shape and faster inflow, but this experiment does not test them.
6. **P07 shows what a fixed rule misses.** Only image 4 passes the 8% limit there, so every combined arm keeps it,
   five images from the expert's image 9. The LV pool alone chooses image 9. A system that looks at the LV pool
   *because* the muscle gives no answer could find it. That is a reason to try an agent that chooses its next measurement.

## What to do with this

- Keep the selector as it is. Freeze ML and test it once on new patients, together with R2 from Exp 19.
- Give the three regions to the agent of Exp 21 as separate tools, not as one blended score.
- Ask the doctor: do you look at the blood pools when you choose, and does a band there count against an image?
