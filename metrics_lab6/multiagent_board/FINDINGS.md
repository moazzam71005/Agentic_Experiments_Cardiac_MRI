# Experiment 19: findings after the first run (20 December 2026)

One day of API quota: 99 requests. All 25 cases are done for the single agent (S1) and the independent board vote (M1). The
debate is done for all but three cases (P20, P21, P25). Tables are in `RESULTS.md`.

## What we see so far

1. **The board does not beat the current product.** With the moderator it is within one image on 18 of 22 finished cases. If
   all three waiting cases succeed it reaches 21 of 25, the same as the product. So this version cannot meet the plan's
   rule for adoption on accuracy.
2. **The single agent with all the evidence did at least as well:** 22 of 25 against 21 for the product. That is one case, its
   mean error is slightly worse (22 Hz against 20 Hz), and it has three large misses against one. It is not evidence of a
   real improvement. It does agree with Wang et al. (ACL 2024), who found that a strong single agent nearly matches a group.
3. **Asking more tools helps about as much as asking agents.** A plain vote of the four tools, without any LLM, also
   gives 21 of 25.
4. **The debate hardly changes anyone's mind.** In 8 debates only one agent moved from one valid image to another, so the
   vote after the debate equals the vote before it. The likely reason is that each specialist argues for one
   measurement and its role tells it to keep doing so.
5. **The moderator decides, and not always for the better.** It overruled the vote three times: better on P11, worse on P10,
   and worse on P17, where it left image 8 (one from the expert's) for image 6. It said "high" or "medium" confidence every
   time and never referred a case to the reader.
6. **The banding limit costs two cases.** P07 and P14 cannot be right for any arm, so 23 of 25 is the ceiling.

## Faults found in our own setup

The setup stays unchanged until the three waiting debates are done, so that all cases are treated alike.

- 43 of 200 reasons failed the check, but most were not false claims: 29 had no usable citation, mainly because the physics
  agent wrote [7] instead of [N7]. Its reasons therefore rarely reached the other agents, which weakened the debate.
- The check wrongly removed at least three reasons, because it read "least even segment" and "brightest image" in a
  measurement's own name as a claim.
- It also let false claims through when a sentence cites several measurements. On P18 the critic said image 9 has less banding
  than image 6; the cited values are 6.9% and 6.6%. The product's stricter sentence checker does not share this code.

## Next

1. Finish P20, P21 and P25 with the same version (11 to 12 requests).
2. Version 2, to be written down before it runs: correct the check, show the physics agent its own citation format, and
   let the specialists weigh all measurements in round 1.
3. Run the single agent several times with a vote (S2), because S1 is now the method to beat.
4. Every choice made after seeing these results is tuned on these 25 cases. Only a new series can confirm a gain.
