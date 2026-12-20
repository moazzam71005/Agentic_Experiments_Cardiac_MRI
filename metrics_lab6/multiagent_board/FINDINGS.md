# Experiment 19: findings of the first run (20 December 2026)

All 25 cases are done for every arm, with 111 LLM requests. Tables are in `RESULTS.md`.

## What we found

1. **The board does not beat the current product.** With the moderator it is within one image on 20 of 25 cases, the product
   on 21, and its mean error is larger (25 Hz against 20 Hz). It does not meet the plan's rule for adoption.
2. **The single agent with all the evidence did at least as well:** 22 of 25. That is one case more than the product, its
   mean error is slightly worse (22 Hz against 20 Hz), and it has three large misses against one. It is not evidence of a
   real improvement. It does agree with Wang et al. (ACL 2024), who found that a strong single agent nearly matches a group.
3. **Asking more tools helps about as much as asking agents.** A plain vote of the four tools, without any LLM, also
   gives 21 of 25.
4. **The debate hardly changes anyone's mind.** In 11 debates only one agent moved from one valid image to another, and
   the vote after the debate always equalled the vote before it. The likely reason is that each specialist argues for one
   measurement and its role tells it to keep doing so.
5. **The moderator is not reliable.** It overruled the vote four times: better on P11 and P20, worse on P10 and P17. On P21
   it kept image 11 where the expert chose 8. It said "high" or "medium" confidence every time and never referred a case.
6. **The banding limit costs two cases.** P07 and P14 cannot be right for any arm, so 23 of 25 is the ceiling.

## Faults found in our own setup

They stayed in place until the last case was done, so that all cases were treated alike.

- 56 of 267 reasons failed the check, but most were not false claims: 39 had no usable citation, mainly because the physics
  agent wrote [7] instead of [N7]. Its reasons therefore rarely reached the other agents, which weakened the debate.
- The check wrongly removed at least three reasons, because it read "least even segment" and "brightest image" in a
  measurement's own name as a claim.
- It also let false claims through when a sentence cites several measurements. On P18 the critic said image 9 has less banding
  than image 6; the cited values are 6.9% and 6.6%. The product's stricter sentence checker does not share this code.

## Next

Version 2 is described in `PLAN_V2.md`. Every choice made after seeing these results is tuned on these 25 cases, so only a new
series can confirm a gain.
