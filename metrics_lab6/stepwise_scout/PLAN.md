# Experiment 22, part 1: how many images does the choice need? (no LLM)

Written and committed on 24 December 2026, before any number below was computed. This is step 2 of `AGENTIC_RAG_PLAN.md`.

## Question

The scanner takes 13 images and one is chosen afterwards. If images are revealed one at a time, how many does a simple rule need to
choose as well as the full sweep? An LLM agent is only worth building if a simple rule leaves room for it.

## Set-up

A gatekeeper holds the 13 images of a patient. A policy sees an image, and its cost is counted, only after asking for it. Asking
for an image that is missing (P03 has 12) costs nothing and returns nothing.

**No leaking.** The product's heart mask is a vote over all 13 images, which a policy that saw five cannot have. So the U-Net runs
on each image, and the mask is the vote over the revealed images only. It is recomputed after every request.

**Score of an image:** homogeneity of the heart muscle inside that mask. Final choice: the most homogeneous revealed image with at
most 8% of the muscle in a dark band; if none qualifies, the most homogeneous one. This is the same for every policy, so the only
difference is which images were seen.

## Policies (fixed now)

| Policy | Images | Rule |
|---|---|---|
| One | 1 | Image 8 |
| Middle three | 3 | 7, 8, 9 |
| Every third | 5 | 1, 4, 7, 10, 13 |
| Every second | 7 | 1, 3, 5, 7, 9, 11, 13 |
| Climb | varies | Start with 7, 8, 9. While the best image is at the edge of the revealed run, ask for the next one on that side. Stop when both neighbours of the best image are known |
| Coarse to fine | varies | 4, 7, 10, then both neighbours of the best, then climb as above |
| Full sweep | 13 | All |

Climb starts at the centre because the sweep is centred there. Image 8 is also the expert's most common choice in these patients, so
starting there helps every policy that does it. Coarse to fine starts from evenly spread images and is the fairer test of searching.

## Judging

- Main table: within one image of the expert, exact, Hz error, and the mean and largest number of images used.
- Also: how often a policy ends on the same image as the full sweep, or next to it. This needs no expert.
- Comparison with the full sweep: exact McNemar test on within-one. With 25 patients this cannot show that two policies are equal.
- **Decision rule for the agent.** If Climb or Coarse to fine is within one case of the full sweep with 7 images or fewer, a fixed
  rule already does the job on these patients. The agent then has to be tested where these rules fail: cases with two separate good
  regions, no good offset, or a best offset far from the centre. That means the simulator or new patients.
