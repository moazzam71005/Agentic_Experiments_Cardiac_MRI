# Experiment 20: do the blood pools help to choose the offset?

Written and committed on 23 December 2026, before any number below was computed.

## Why

Every selector so far measures only the ring of heart muscle. The U-Net already finds three regions, and two of them are unused:

| Label | Region | Colour in the app | Used so far |
|---|---|---|---|
| 1 | LV blood pool, inside the ring | yellow | no (evenness and contrast were measured in Exp 19 v2, but took part in no decision) |
| 2 | LV heart muscle, the ring | green | yes, everything |
| 3 | RV blood pool, the crescent beside the ring | blue | no |

A reader looks at the whole heart. A dark band or flow artefact through a blood pool may count against an image even when the
muscle is clean. This experiment asks whether that information is in the images and whether it changes the choice.

**One thing to expect.** Blood moves. In 21 of 24 patients blood was brighter at the outer offsets, where the static bSSFP formula
says darker. So "dark pixels" may miss artefacts in blood, and evenness may be the better signal there. The LV pool also holds the
papillary muscles, which are dark in every image.

## Measurements

The same two for every region, so that regions are compared and not definitions. Numbers come from the shared mask of the series.

- **Evenness:** 1 - standard deviation / mean. Higher is better.
- **Dark fraction:** percent of pixels below 60% of the region's own mean. Lower is better.

Blood pools are shrunk by one pixel first, because their edge pixels are partly muscle. The muscle ring is used as in the product.
A region under 60 pixels is not measured.

## Step 1: each region on its own

For every region, rank the 13 images on both measurements and take the best mean rank. No banding limit, no other region.
This shows what each region "wants" (arms M, L, R). Also reported, as description only:

- how high the expert's image ranks within each region;
- how often the regions agree with each other.

## Step 2: combine the rankings

All arms choose only among images within the 8% banding limit on the muscle. If fewer than two images are within it, the arm keeps
the Stage A choice, as before.

| Arm | Rule |
|---|---|
| M8 | Muscle only, within the limit. The reference for "what do the pools add?" |
| ML | Mean rank over muscle and LV pool, equal weight |
| **MLR** | **Mean rank over all three regions, equal weight. The primary arm** |
| S | The three best images by muscle, then the one with the best mean rank in the two pools |
| N | The set of regions chosen on the other 24 patients (leave one patient out) |

Ties go to the image with the more even muscle, then to the lower image number.

## Judging

- Primary: MLR against M8, within one image of the expert, exact McNemar test. The product and "always image 8" are shown beside it.
- Every arm is reported. No weight, threshold or region is adjusted after the numbers are seen.
- These are the same 25 patients as in every earlier experiment. A gain is a reason to test on new patients, not proof.
- No LLM is used.

## What each outcome would mean

| Outcome | Next step |
|---|---|
| Pools agree with the muscle | They add confidence, not accuracy. Show them in the app, keep the selector |
| Pools disagree and MLR is better | Freeze MLR and test it on new patients. Give the regions to the agent of Exp 21 as tools |
| Pools disagree and MLR is worse | Ask the doctor whether blood pool artefacts matter for the choice, before using them again |
