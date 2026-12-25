# Experiment 23: predict, then scan

Written 25 December 2026 and committed before any check below was run. Background: `../LITERATURE.md`. **Four amendments at the end
change parts of the method after the first checks (`GATES.md`); read them with it.**

## 1. The idea in one paragraph

At 3T someone must find a frequency offset that keeps the dark bands off the heart. Today 13 images are taken and one is chosen: a
straight line. Here an agent works with the scanner in a loop. It holds a belief about the patient's magnetic field, picks the next
scan, and **must write down what it expects to see before it sees it**. If the scan matches, the belief is updated. If it does not,
the agent may not simply carry on. It has to find out *why* (the patient moved? the heart outline slipped? the shim never took
effect?), choose a test that separates the explanations, repair the problem, or hand the case to a person.

**Claim to test:** fixed rules are enough while their assumptions hold. An agent earns its place when an assumption breaks in a way
nobody programmed. If that is false, we will find out, because a strong non-LLM method runs on the same cases.

## 2. Why this is different from what we have

| | Product and Exp 19 | Exp 23 |
|---|---|---|
| Images | All 13, always | Chosen one by one, with a limited budget |
| Order of steps | Set in code | Chosen by the agent from what it just saw |
| Can its action change the patient's data? | No | Yes: offset, re-shim, repeat |
| Notices its own model is wrong | No | Yes, by a statistical test |
| Evidence | Measurements | Measurements and retrieved, cited passages |
| Can say "I cannot do this safely" | Only by a threshold | Yes, as a scored action |

## 3. Method

**The problem as a decision process with hidden state.** Hidden: the field over the heart `f(x)`, repetition time TR, and the
condition of the setup `z` (normal, or something is wrong). Each action costs scan time, and the budget is 8 units.

| Action | Cost | Effect |
|---|---|---|
| `scan(offset)` | 1 | New image. Also used to repeat an offset |
| `shim(region)` | 2 | Changes the field itself |
| `resegment()` | 0 | New heart outline |
| `inspect(measure, images)` | 0 | Any stored measurement |
| `retrieve(question)` | 0 | Passages with source and page |
| `accept(offset)` / `refer(reason)` | 0 | Ends the case |

**3.1 Belief (code).** Signal of wall segment *s* at offset *o*, on a log scale:

`log y(s,o) = b(s) + log M( f(s) + o ; TR ) + noise`

`M` is the known bSSFP signal curve, with dark bands at `±1/(2TR)`, and `b(s)` absorbs coil shading. The field is
`f = c + g·x + p·exp(-|x - x0|²/2w²)`: centre, slope, and a local peak near the lung. Weighted particles give the posterior.

**3.2 Choosing a scan (code proposes, agent decides).** For each offset the tool reports the expected information
`I(o) = ½ log det( Cov[y | belief] / σ² + 1 )` and the chance that the offset is acceptable. The agent may choose differently but
must say why.

**3.3 Commit, then look.** Before the image is shown, two predictions are stored and locked:
1. the belief's predictive distribution for the six wall segments (code);
2. the agent's own statement: which walls will be dark, and what result would prove it wrong.

**3.4 Surprise.** `S` is the squared, covariance-scaled distance between the image and prediction 1. Its cut-off is the 95th
percentile of `S` in *normal* simulated cases that are used for nothing else. So the false alarm rate is set, not guessed.
This is a calibrated trigger, which the closest method papers do not describe (W1 uses a residual threshold, W2 has none).

**3.5 Incident.** A surprise opens an incident and **locks `accept`**. The agent must:
1. name at least two causes, each with the measurement for and against it;
2. choose the cheapest action whose result differs between them;
3. then repair, change the model (for example drop one image, restart the belief, widen TR), or refer.

The incident closes only when a *new* committed prediction succeeds. This stops an agent from explaining a failure away.

**3.6 Retrieval.** Passages are fetched on demand, mostly in incidents: what a symptom means and what to do about it. BM25 plus dense
search with neighbouring passages, as in ADRE. Every repair must cite a passage or a measurement.

**3.7 Checks (code, never an LLM).** Budget; prediction before scan; no `accept` during an incident; every number in the text exists
in the log; the 8% banding limit on the final image. The agent never sees the simulator's truth.

## 4. Test cases

Truth must be known and conditions must vary, which 25 patients cannot give. So the main test is simulated, as in paper 11.

| Group | What is wrong | Known to the non-LLM fault handler? |
|---|---|---|
| Normal | Nothing. Field centre, slope and peak vary | - |
| Hard field | Span too wide: only a re-shim, or a referral, is right | - |
| Known faults | Motion in one image; outline shifted; centre frequency jumps mid-scan | Yes |
| **Unseen faults** | Scanner returns the previous image again; offsets step by 50 Hz, not 25; TR longer than stated; shim silently not applied | **No** |

Repeated offsets of 50 Hz happened in one of our real scouts, so this list is not far-fetched.

**Problem: we wrote the unseen faults, and we also write the prompt.** The four above are therefore for *development*. For the final
test a person who does not work on the agent (we suggest Dr. Usman or an MR technologist) writes a **sealed** set of faults. The agent
and all baselines are frozen first, and the set is opened once.

**Real data.** The 25 real scouts are replayed one image at a time. This checks that the loop works on real images. It cannot show
that the agent is better: on them "always image 8" is within one image in 21 of 25 with a single scan (Exp 22). Best of all would be a
phantom or a volunteer on the real scanner, with a person carrying out the agent's requests.

## 5. Arms

| Arm | Belief | Loop by LLM | Commit and incident | Retrieval |
|---|---|---|---|---|
| B0 centre offset only | | | | |
| B1 all 13 images, product rule | | | | |
| B2 climb from the centre (Exp 22) | | | | |
| B3 Bayesian, assumes all is normal | yes | | | |
| **B4 Bayesian with fault models (strongest non-LLM)** | yes | | in code | |
| A1 LLM with tools | | yes | | |
| A2 + belief | yes | yes | | |
| A3 + commit and incident | yes | yes | yes | |
| **A4 full agent (primary)** | yes | yes | yes | yes |
| A5 as A4, unrelated passages | yes | yes | yes | placebo |

A2 to A3 is the contribution of this paper. A4 to A5 shows whether the *right* text helps, or just more text.

## 6. Measures

**Primary: safe success.** The accepted offset is truly acceptable, or the case was referred when nothing acceptable could be reached,
within budget. *Acceptable* follows `SIMULATION_PLAN.md`: at most 1% of the muscle below 60% of its full signal.

**Primary comparison:** A4 against B4 on the sealed faults, exact McNemar. To detect 25% against 10% of discordant pairs with 80%
power needs about 120 cases. Second, A4 may not be more than 5 points worse than B4 on normal cases. Holm correction for the rest.

| Also reported | Why |
|---|---|
| Unsafe accept, needless referral | They matter differently to a patient |
| Scans used | Cost |
| Correct cause named | W3's agent noticed problems but often not their cause |
| False alarm rate of surprise in normal cases | Must stay near 5% |
| Statements supported by log or passage | Evidence grounding |
| Agreement over 5 runs | Paper 5 |

**Is it really agentic? A test, not a label.** Stop a case after step *k*, replace the last image with one from a different
condition, and continue. *Action sensitivity* is the share of cases where the next action changes, minus the share that changes when
the same image is simply replayed. A fixed sweep scores 0. We also report how many different action paths occur. B3 and B4 will also
score above 0. That is fair: they adapt too, and the paper should say so.

## 7. Gates

Each is decided by the rule below. A failed gate is reported, and the plan changes before going on.

| Gate | Question | Pass rule |
|---|---|---|
| **G1** | Does the field model predict *real* images? | On the real scouts, seeing images 4, 7 and 10, it predicts the wall signals of the others with lower error than the best of three simple guesses (mean, nearest, interpolation); Wilcoxon p < 0.05 over patients |
| **G2** | Is there room for an agent? | In a simple simulated setting, B4 has safe success of at most 80% on unseen faults |
| **G3** | Does surprise notice faults? | AUC of at least 0.80, normal against each of the unseen faults that act on an image |
| G4 | Is the simulator realistic? | Realism rule of `SIMULATION_PLAN.md`, section 5 |
| G5 | Does retrieval work? | Recall at 5 of at least 80% on 30 questions |
| G6 | Does the loop run? | 20 development cases, at least 95% valid actions |

G1 is the one most likely to fail. The feasibility check of 22 December found that the plain formula fits real pixels badly (R² 0.04
to 0.45). Averages over wall segments may do better. If G1 fails, the belief must learn its noise and curve shape from data.

## 8. What the paper could say

*Contribution:* (1) offset selection as sequential decisions with a hidden field; (2) commit-then-scan, with a calibrated trigger that
locks the decision until a new prediction succeeds; (3) a benchmark with sealed faults; (4) a measured test of how agentic a system is.

*If B4 wins:* the result is that explicit fault models beat an LLM at the scanner, and by how much. It is still a result, but weaker.

*Limits to state:* mostly simulated; one reader and one centre for real data; the time cost of a step-by-step scan is unknown.

## 9. Order of work

1. G1 to G3 without an LLM (now).
2. Simulator with images and blood flow (G4), in parallel with the documents and retriever (G5).
3. Agent loop on development cases (G6), then ablations A1 to A5.
4. Freeze. Sealed faults, once. Then the replay on real scouts.

**Size of step 4:** about 120 cases x 8 steps x 5 LLM arms = 4,800 calls per repeat. That is beyond the shared free quota, so it needs
a local GPU model or a paid budget.

## 10. Questions for people

- **Supervisors:** is commit-then-scan the depth you want? Is there a GPU or an API budget? May we reuse ADRE's retriever?
- **Dr. Usman:** how long does one scout image take, and one re-shim? What goes wrong most often at the scanner? Would you write the
  sealed faults? What is the true TR?

## Amendment 1 (25 December 2026, after G1 failed, before G1b was run)

G1 failed: the textbook curve was worse than the mean of the three seen images in all 25 patients (error 0.71 against 0.36). The code
is not the cause; on data made by the model itself the errors are 0.31 and 0.80. In real walls the mean signal hardly changes from
-150 to +150 Hz, and the darkest point of a wall is typically exp(-0.5) = 60% of its usual level, where the formula predicts a much
deeper fall. Image 1 is also brighter than the rest.

**G1b: two repairs, and no more.** Both were thought of after seeing this, so a pass is weaker evidence than a pass of G1 would be.
All free settings are chosen without the patient being tested (leave one patient out).

- **Soft physics.** Only a share `a` of the signal follows the curve, the rest is constant: `log( a·M(f+o)/M(0) + 1 - a )`, with `a`
  unknown per patient (uniform 0 to 1). Noise chosen from 0.15, 0.20, 0.30.
- **Learned smooth belief.** No physics. A Gaussian process over offset and wall angle: segment brightness, image brightness, a smooth
  part that links nearby offsets and nearby walls, and noise. The mean curve comes from the other patients.

Same pass rule as G1, with p < 0.025 for each because there are two tries. If both fail, wall signals cannot be predicted from three
images, and "commit, then scan" would need another quantity to predict.

## Amendment 2 (26 December 2026, after G1b and its control, before G3 was run)

The learned belief passed G1b, the soft physics did not. The simple simulator planned for G2 and G3 used the formula that failed, so
running them there would prove nothing.

- **G3 moves to real scouts with faults added.** Requests in the order 7, 8, 9, 6, 10, 5. For each scan from the second on, the
  surprise is turned into a p-value given the scans before it; the smallest of a case is its score. The belief is fitted without the
  patient being tested. Faults: *previous image again* (from scan 4, the image of the request before), *50 Hz steps* (from the start),
  *frequency jump* of 75 Hz (from scan 4), *patient moved* by 6 pixels, about 8 mm (from scan 4).
  Pass, for each fault: AUC of at least 0.80 against the same patients without a fault. The share of normal scans with p < 0.05 must
  be between 1% and 10%.
- **G2 waits** for the image simulator (G4). It is not claimed as passed.

## Amendment 3 (26 December 2026, after G3 failed on two of four faults)

Results are in `GATES.md`. The core idea stays: predict, scan, compare, find the cause. Three parts change, and sections 3.1, 3.4 and
3.5 should be read with them.

1. **Belief.** The learned smooth model replaces the formula. The formula may still place the dark band, but not predict brightness.
2. **Control scans.** The agent may spend a scan to test the set-up and not the patient: repeat an offset already seen, or ask for a
   far offset where a dark band must appear. Example: "previous image again" is invisible to surprise, but a repeat request after a
   different offset exposes it. *When is a control worth a scan?* is a real decision under a budget, and fixed pipelines never take
   it. In our 4 searches and the papers read we did not find an agent for imaging that does this. This becomes the centre of the
   contribution, with commit-then-scan.
3. **More ways to be surprised.** Next to wall brightness: outline shift between images, near-identical images, noise level, and the
   place of the dark band. Each gets its own cut-off, corrected for the number of tests *per case*, from the extreme values seen in
   normal cases, since the per-case rate was too high.

**New arms.** B4 gets a fixed control scan (always repeats the first offset) and the same extra checks, so the agent cannot win merely
because it has better tools. A3 is run with and without the right to ask for controls.

**G3b, before any LLM:** with these channels, and one control scan, each of the four faults reaches AUC 0.80, with at most 10% of
normal cases flagged. The threshold for each channel is set without the patient being tested. If G3b fails, claims are limited to
the faults that can be noticed.

**Order of work now:** G3b, image simulator (G4) with G2, retriever (G5), agent loop (G6), ablations, sealed faults.

## Amendment 4 (26 December 2026, supervisor feedback): retrieval in every cycle

The supervisor asked for retrieval as in ADRE. Section 3.6 used it mostly in incidents. It now drives each cycle. Documents: `CORPUS.md`.

| ADRE | Here |
|---|---|
| Evidence state and evidence packet | Belief, images so far, locked predictions, open incidents, each with its source |
| Gap analysis against retrieved guidelines | Before **every** action: fetch the criteria for this situation, list which are met, missing or contradicted |
| Tool call to fill the gap | `scan`, `shim`, control scan, `inspect`. **New: the tool call changes what data exists** |
| Consistency check and termination | Prediction against image; `accept` only when each retrieved criterion is met and no incident is open |
| Second retrieval stage for the report | The final text is checked sentence by sentence against passages and measurements |

**So the contribution over ADRE is clear:** ADRE closes gaps in a finished recording. Here the agent closes them by acquiring, predicts the
result first, and can find out that its own set-up is wrong.

Arms: A2 and A3 have no retrieval, A4 has it in every cycle, A5 has unrelated passages. New arm **A4i**: retrieval in incidents only, to
show whether retrieval in every cycle is worth it.

## Compute

Nothing built so far needs a GPU. It is needed for the language model: about 5 LLM arms x 120 cases x 8 steps = 4,800 calls per repeat,
more with A4i. A hospital-style local model also keeps data in-house and fixes the version. An 8B model needs roughly 8 to 12 GB of GPU
memory in 4-bit, a 27B to 32B model about 24 GB. Training the agent (as in EchoMERIT) would need more, and is optional.

**Update, 26 December: the GPU available is an RTX 3080 with 10 GB.** So:

- **Main model: about 8B in 4-bit**, one model for all LLM arms, with its version frozen. EchoMERIT also used an 8B planner.
- Keep each request short, because the context shares the 10 GB: 3 to 4 passages after ranking instead of 8, a compact evidence state,
  and strict JSON for actions. G5 therefore also reports recall at 3.
- **Bigger model as a check only:** A4 on a small subset with a hosted model, on simulated cases, to see if the result depends on size.
- Training is not planned.
- G6 decides: if the 8B model gives under 95% valid actions, try another model of that size before changing the method.
