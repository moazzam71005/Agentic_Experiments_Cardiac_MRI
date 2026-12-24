# Experiment 22, part 1: findings (24 December 2026)

Plan: `PLAN.md` (committed before the run). Tables: `RESULTS.md`. No LLM was used.

1. **Climbing from the centre does best:** 14 exact, 23 of 25 within one image, 14 Hz, with 3.8 images on average and never more
   than 5. The full sweep with the same scoring rule has 12, 20 and 23 Hz. Four cases gained, one lost, p = 0.38.
2. **This is mostly the centre, not the climbing.** Looking only at images 7, 8 and 9 already gives 15 exact and 22 within one.
   The expert's image is close to the centre in most of these patients, so not looking far away avoids mistakes such as P07 and P21.
   We knew that before choosing the start, so this is not evidence for new patients.
3. **The fairer search is no better than the sweep.** Coarse to fine, which starts from images 4, 7 and 10, gets 19 of 25 against
   20 and ends on the sweep's image or the one beside it in 23 of 25, with 5.4 images instead of 13.
4. **Skipping images hurts.** Every second image gives 16 and every third 15, although each could always offer an image next to the
   expert's. The loss is in the choice, so more careful scoring matters more than more images.
5. **Climbing fails where the centre is wrong.** In P05 the expert chose image 4; climbing stopped at 7.

## What this means for the agent

By the rule fixed in the plan, simple rules already do the job on these 25 patients: both searching policies are within one case of
the full sweep or better with fewer than 7 images. **An LLM agent has almost no room to show a benefit here,** and "always image 8"
needs one image for 21 of 25.

The agent has to be tested where these rules break: a best offset far from the centre (P05), two separate good regions, or no good
offset at all. There are too few such cases here, so the next step is the simulator (`SIMULATION_PLAN.md`), with Climb and Coarse
to fine as the policies to beat.

## Limits

- The images were taken in one sweep. A real step-by-step scan would add pauses and possibly new breath-holds between images.
- The scoring rule is homogeneity with the 8% limit, not the full product, so the full sweep here (20) is not the product (21).
