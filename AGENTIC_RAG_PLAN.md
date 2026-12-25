# Experiments 21 and 22: from a pipeline to an agent, with retrieved evidence

Status: plan, 23 December 2026. **Continued by `agentic_experiments/exp23_predict_then_scan/PLAN.md`** (25 December), which is now the main direction. It replaces the debate board as the main direction, because the board
(Exp 19) did not choose better than the product.

## 1. The criticism, and why it is right

> "This is linear, not agentic. There is no RAG. The problem is solved, but the method has no technical depth or novelty."

| Point | What the code does today |
|---|---|
| Linear | Every case runs the same tools in the same order. The code, not the model, decides when the LLM is called, and it is called once to settle a close call. Anthropic's guide calls this a *workflow* (fixed code paths), not an *agent* (the model decides its next step) [1] |
| No RAG | The product retrieves nothing. The older FreqScout agent had a retriever, but its index was never built: it returned the same passages for any question. Its only document was a summary written by us, not a source |
| Novelty | Choosing the offset automatically from a segmented scout exists already: Tang 2013 [2], Goldfarb 2018 [3], Yoon 2022 [4] and a Siemens patent [5]. Our selector is a variant of a known idea |

So a paper needs a different question, not a better score on the same one.

**Test for "agentic" that we will apply to ourselves:** the next step depends on what the last step showed; the system can go back,
ask for more, or stop early; and different cases take different paths. If all 25 cases follow the same path, it is still a workflow
and we say so.

## 2. Experiment 21: evidence loop with retrieval (the ADRE idea, for frequency scouts)

ADRE (Masood, Moetesum et al.) keeps an evidence state, looks for gaps in it against retrieved guideline text, calls a tool to
fill the gap, checks consistency and stops when the evidence is enough. Here the same loop has to *choose an image*, so unlike a
report its answer can be scored against the expert.

```
 evidence state ──► gap analysis ──► next action ──► tool result or passage ──► back to the state
   (starts almost     (what is         one of:
    empty)             missing or       measure(region, images)     muscle, LV pool, RV pool (Exp 20)
                       contradictory?)  walls(image)                six wall segments
                                        band_position(region)       fitted dark band, in Hz
                                        mask_quality()              can the measurements be trusted?
                                        compare(a, b)               all values, small differences marked "equal"
                                        retrieve(question)          passages with source and page
                                        decide(image) / refer to the reader
```

Fixed code keeps the last word: the 8% limit, the sentence verifier and a budget of 12 steps. The LLM never sees an image.

**What P07 teaches.** Only one image passes the muscle limit, and every fixed rule takes it, five images from the expert. The LV
pool alone points to the expert's image (Exp 20). An agent that notices "the muscle gives me no real choice" and then asks for the
LV pool has something to gain there. P07 is an example for the design, so it cannot also count as evidence for it.

### Retrieval

- **Corpus: real documents only.** Tang 2013 [2], the 3D shimming study [6], the 3T practice review [7], SCMR protocol and
  reporting guidance, and a one-page rule card from the doctor. The text we wrote ourselves (`clinical_spec.md`) stays out.
  PDFs are not committed; the repo gets the source list and the build script.
- **Method:** heading-aware chunks, BM25 plus dense embeddings with equal weight, neighbouring chunks added, as in ADRE.
- **Test the retriever before the agent uses it:** 30 questions with a known passage, recall at 5 for BM25, dense and both.
  Gate: recall at 5 of at least 80%, or the agent run does not start.
- **Risk:** the sources describe principles ("the band should leave the heart"), not limits. Retrieval may improve the explanation
  and not the choice. That is why both are scored.

### Arms

| Arm | Loop | Retrieval |
|---|---|---|
| A0 single pass, all numbers given | no | no |
| A1 loop | yes | no |
| A2 retrieval only | no | yes |
| **A3 loop and retrieval (primary)** | yes | yes |
| A4 loop with *unrelated* passages | yes | placebo |

A4 separates "the right passage helped" from "more text changed the answer". Beside them: always image 8, the product, and the
fixed rule ML from Exp 20, which costs nothing.

**Scored on:** within one image (primary, A3 against the product, McNemar), exact, Hz error; share of sentences supported by a
measurement *and* a passage; steps and requests per case; number of different paths; three repeats for stability.

**Requests.** About 25 cases x 8 steps x 4 loop or retrieval arms = 800 per repeat. That does not fit the shared daily quota, so
use a local 8B model first and the hosted model only for A3.

## 3. Experiment 22: an agent that decides which offset to scan next (the candidate for novelty)

Today the scanner always takes 13 images and someone chooses afterwards. An agent could scan a few, look, and ask for the most
useful next offset, or stop. This is sequential decision making: the action changes what is seen next, which a pipeline cannot do.
SDBench [8] tests medical agents this way, by revealing test results only when the agent asks for them.

**We can test it on the scouts we already have.** A gatekeeper holds the 13 images of a patient and reveals one only on request.

| Policy | What it does |
|---|---|
| Full sweep | All 13 images, current product |
| Fixed few | Every second or third offset, then the same selector |
| Hill climbing | Start at the centre, move towards the better side |
| Model based | Fit the band position from the images so far, request the offset with the most expected information |
| **Agent** | Chooses the next offset, region or passage; stops when the evidence is enough |

**Question:** how many images does each policy need to be as good as the full sweep? Report within-one against images used.

Rules that keep it honest:
- The heart mask may use only the images revealed so far. The present mask is a vote over all 13 and would leak.
- "Always image 8" needs one image and is within one on 21 of 25. Any policy must beat *that*, not only the full sweep. On these
  25 patients there is very little room, so the main evidence has to come from the simulator (`SIMULATION_PLAN.md`), where the best
  offset really varies, and from new patients.
- Hill climbing or the model-based policy may match the LLM agent. If so, that is the result, and the LLM is not needed for it.

**Step after that, in the simulator only:** the agent may also ask for a finer step, a wider sweep or a re-shim. There the actions
change the field itself, and a scout with no good offset becomes a case that can be solved instead of refused.

**What I found on novelty (short search, not a review):** LLM agents for MRI in 2025 and 2026 mostly write pulse sequences
(Agent4MR [9]). I found none that chooses frequency offsets step by step. Tang 2013 sweeps the offsets inside one breath-hold,
which may make "fewer images" worth little in practice. **Ask Dr. Usman how long a scout takes and how often it is repeated
before building this.**

## 4. Order of work

| Step | Work | Stop if |
|---|---|---|
| 1 | Experiment 20, three regions | done, see `metrics_lab6/region_study/FINDINGS.md` |
| 2 | Exp 22 without an LLM: gatekeeper, fixed few, hill climbing | done, see `metrics_lab6/stepwise_scout/FINDINGS.md`. Simple rules match the full sweep with about 4 to 5 images, so the agent must be tested in the simulator |
| 3 | Collect the documents, build and test the retriever | recall at 5 stays under 80% |
| 4 | Exp 21, arms A0 to A4, on a local model | all cases take the same path |
| 5 | Exp 22 with the agent, then in the simulator | the agent does not beat the model-based policy |
| 6 | Freeze, then test once on new patients | |

## 5. Questions for the supervisors

1. Is a step-by-step scouting agent (Exp 22) deep enough for the paper, with the evidence loop (Exp 21) as its reasoning part?
2. May we reuse the ADRE code, or only the idea?
3. Which local model and GPU can we use?

## Sources

1. [Building effective agents](https://www.anthropic.com/research/building-effective-agents), Anthropic, 2024
2. [Tang et al., JCMR 2013](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3651374/): automatic calibration of the bSSFP offset at 3T
3. [Goldfarb and Cao, ISMRM 2018](https://cds.ismrm.org/protected/18MProceedings/PDFfiles/4787.html): 3D CNN for the centre frequency at 3T
4. [Yoon et al., 2022](https://cris.fau.de/publications/271329940): machine learning selection from frequency scouts
5. [EP4273568A1](https://data.epo.org/gpi/EP4273568A1): Siemens, selection of the frequency offset
6. [Automatic 3D shimming at 3T](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3560008/), SCMR 2013 abstract
7. [CMR at 3T, tips and tricks](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4328598/)
8. [Sequential Diagnosis with Language Models](https://arxiv.org/abs/2506.22405), 2025
9. [Agentic MR sequence development](https://arxiv.org/abs/2604.13282), 2026
10. Reading: [Agentic RAG survey](https://arxiv.org/abs/2501.09136), 2025

Entries 2 to 9 were read as search summaries only. Read the papers before citing them.
