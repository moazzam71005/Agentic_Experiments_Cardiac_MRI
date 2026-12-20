# Experiment 19: CINEScout Board, a multi-agent selector

Question: does a group of specialist agents that propose, challenge each other and decide together choose the bSSFP
frequency offset better than the current product (fixed rules plus one LLM call on close calls), and better than one
agent that is given all the same evidence?

The sections below were written and committed before any LLM reply was collected. Results go in `RESULTS.md`.

## The agents

| Agent | Kind | Evidence it can see |
|---|---|---|
| Uniformity | LLM | homogeneity; the least even wall segment |
| Banding | LLM | share of muscle in a band; band depth; share of the banded muscle that lies in the septum |
| Physics | LLM | distance from the measured dark bands, with and without the 1/TR repeat; relative muscle signal |
| Learned prior | code | held-out ViT + BiLSTM scores (Exp 17, the patient was never in the training fold) |
| Anatomy QC | code | muscle size and mask agreement; it can only raise a caution |
| Critic | LLM | all measurements; attacks the leading proposal; has no vote |
| Moderator | LLM | all proposals and a comparison of the proposed images; decides, and may refer the case to the reader |

The learned prior and the QC agent have one fixed thing to say, so they need no LLM call.

## Protocol

1. **Screen (code).** If the first choices of the four voting agents' tools lie within one image of each other, the case
   is clear: Stage A stands and no LLM is called. The same applies when fewer than two images pass the banding limit.
2. **Round 0.** Each specialist answers alone: an image, a confidence, up to three reasons, and one optional tool request
   (`compare` two images, or `detail` of one image over all its measurements).
3. **Early stop.** If the four proposals lie within one image of each other, the vote decides.
4. **Critic.** It raises its strongest objection to the leading proposal.
5. **Round 1.** Each specialist sees the others' checked reasons without their names, the objection and the answer to its
   tool request. It keeps or changes its proposal.
6. **Moderator.** It decides. If its choice fails the gate, the round-1 vote stands.

Fixed rules, which no agent can override: only images with at most 8% banded muscle can be proposed, and every reason is
checked against the measurements. Other agents never see a reason that failed the check.

**Vote:** the image with the most proposals within one image of it; ties go to more exact proposals, then to higher
homogeneity. All votes weigh the same. Nothing is fitted.

## Arms

| ID | Method |
|---|---|
| B0 | always image 8 |
| B1 | Stage A, homogeneity only |
| B2 | current product, recorded result |
| V0 | vote of the four tools' first choices, no LLM: shows what the wider evidence gives by itself |
| S1 | one agent with all the evidence, one call |
| M1 | board, round-0 vote |
| M2 | board, vote after the critic and one debate round |
| M4 | board with the moderator's decision: the proposed method |

S1 and all M arms use the same screen, so they differ only on the screened cases.

## Measures

- Primary: within one image of the expert, M4 against B2, exact McNemar test.
- Secondary: exact match, mean error in Hz, referrals, proposals changed for better or worse by the debate, share of
  reasons that failed the check, LLM requests and tokens per case.

## Changes from the plan, and limits known in advance

- One debate round instead of up to two, and one request per agent turn, because the LLM account allows 100 requests a day.
  Tool requests are answered in the next turn instead of in a loop. Self-consistency (S2) and the ablations come later.
- The scanner header stores a TR of about 350 ms, which is not the bSSFP TR. The physics agent uses TR = 2 x TE.
- The 25 cases were used throughout development, and their expert choices were known to us when this was designed. The
  prompts contain no case-specific hint and are not changed in response to accuracy. One case is worth 4 points, so only
  a large difference can be significant. A new series is still needed for a fair final test.
- In two cases (P07, P14) no image within the 8% limit lies within one image of the expert's choice. No arm that keeps the
  limit can get them right, so 23 of 25 (92%) is the ceiling.

## Run

The measurements come from the product package `cinescout_core`, so use its Python environment.

```bash
python extract.py --core E:/cinescout --data <1st_cohort_SAX dir> --gt <GT xlsx>   # writes data/, numbers only
python -m pytest -q tests
python run.py --env E:/cinescout/.env     # resumes from runs/calls.jsonl; stops when the quota is used up
python score.py                           # writes RESULTS.md
```
