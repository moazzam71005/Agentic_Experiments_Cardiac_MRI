# What the recent agent papers do, and what they leave open

25 December 2026. Numbers 1 to 18 are the papers collected for this project (PDFs not in the repo). W1 to W6 come from a short web
search. This is a reading for design, not a systematic review.

**How far each was read.** Abstract and opening: all 18. Full text: 11. Method or limitation passages: 1, 4, 5, 6, 7, 10, 12, 17, 18.
W1 to W3: parts of the HTML text. Read a paper in full before citing it in the manuscript.

## The papers

| # | Paper | What decides the next step | Main result | What we take |
|---|---|---|---|---|
| 1 | Bluethgen, Radiology agents review | Review | Separates fixed workflows from goal-directed, feedback-adaptive agents; warns that errors cascade over many turns | The definition; score the path, not only the answer |
| 2 | Mese, glass-box cine CMR | Fixed stages, called "agentic-style" by the authors | 0.925 accuracy, about the same as a random forest (0.938) on the same numbers | The warning: an LLM over fixed numbers adds little. This is what our product is today |
| 3 | Zhu, MedAgentAudit | Several debating agents | Agents repeat their first view in 98% of cases; unsupported observations in 17% | No debate. Check against measurements instead |
| 4 | Daghyani, EchoAgent | LLM loop of observe, think, act, with a "can this be measured?" model | Better than vision-language models on echo questions | Authors name the missing parts: explicit uncertainty, and error detection and recovery inside the loop |
| 5 | Zhang, on-premise agents | LLM agent in a hospital | Agreement over repeated runs predicts correctness (AUC 0.86); 49% of cases kept at 98.9% accuracy | Repeat runs, and hand over when they disagree |
| 6 | Liang, EchoMERIT | LLM planner with fixed-code checks around it | Fixed checks refuse 100% of unsupported questions, an LLM checker 91% | Safety checks are code, never an LLM |
| 7 | Dehghani, cine protocol with RAG | One LLM answer from retrieved text, before scanning | Better image quality, 6 repeats instead of 19, 68 patients at 1.5T | RAG helps in cine CMR, mostly in difficult patients. It does not look at the image it caused |
| 8 | Li, CineMR | Trained vision-language model calling tools | 35.9% correct on the first try | Tools matter more than the model's own reading |
| 9 | Zhu, MedAgentBoard | Benchmark | Multi-agent does not consistently beat one LLM or conventional methods | Always include strong non-LLM baselines |
| 10 | Qu, BAAI Cardiac Agent | Agent asks for another look when evidence is missing | Readers preferred it to a fixed pipeline (52 to 74% against 7 to 13%) | Evidence gaps should drive actions |
| 11 | Sefercioglu, Dx-Rx | LLM loop: measure, repair, check, go back | 64.5% of error removed; fixed rules 62.3%; perfect knowledge 64.6% | **Closest in spirit.** Known truth by simulation, ablation of the loop, rule-based and oracle baselines |
| 12 | Erdur, brain MRI agents | One agent against several | Handoff between agents best, one agent close behind | One agent first |
| 13 | Chen, RadFabric | Agents over 14 chest X-ray models | AUC 85.2% | - |
| 14 | Yan, stroke agents | Role agents in a set order, with RAG | 0.636 to 0.755, then 0.785 with RAG | Report the gain from RAG on its own |
| 15 | Ferber, oncology agent | LLM chooses tools | 30.3% to 87.2% with tools, 20 cases | Small sets are published when the method is deep |
| 16 | Alzamil, auditable framework | Loop until checks pass | Failures of evidence sufficiency 15.8% to 3.8% | Log every step |
| 17 | Salehi, systematic review | Review | About 30% of studies called agentic lacked real autonomy; none had external validation | The criticism of our own system, in print |
| 18 | Tripathi, architectures | Review | Tools, memory, safety layers | Vocabulary |

## The gap

**In all of these, the images already exist. The agent decides how to read or repair them.** Paper 7 does act before the scan, but
once, and it never sees the result. None of the 18 lets an agent choose the next acquisition in the same patient, learn from it, and
notice when its own picture of the situation is wrong.

## Closest work outside the 18

| | Work | Overlap | Difference from our plan |
|---|---|---|---|
| W1 | [Model Discovery Agent](https://arxiv.org/html/2608.09696v1), 2026 | LLM proposes models, Bayesian code fits them and picks experiments, and a failed prediction triggers new models | Goal is to discover a law, on synthetic systems. We found no way to refuse, no patient-like budget, no repair of the setup, no retrieved evidence |
| W2 | [Bayesian Model Discovery](https://arxiv.org/abs/2610.25747), 2026 | Same family, with expected information gain | Revises every round, no trigger; simulated only |
| W3 | [Agentic scanning tunnelling microscopy](https://arxiv.org/html/2609.27302v2), 2026 | LLM runs a real instrument and meets states it had not modelled | No explicit belief. **It noticed anomalies but often did not find the cause.** No comparison with non-LLM control |
| W4 | [Agents in Siemens IDEA](https://arxiv.org/html/2611.25726v1), 2026 | Agents with an MRI simulator | They write sequences. Researchers scan. No choice per patient |
| W5 | [Tang 2013](https://link.springer.com/article/10.1186/1532-429X-15-32) | Automatic offset at 3T | One fixed calculation, no feedback. **Page would not open; must be read** |
| W6 | [Cheung 2024](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11416635/) | Scores CMR images for motion and planning, to guide repeat scans during the exam | From the title and search excerpts: a quality score that prompts a repeat, no agent, no prediction before the scan. **Read in full** |

**So we may not claim** "first LLM with Bayesian experiments" (W1, W2) or "first agent on an instrument" (W3).

**What still looks open**, after 4 searches: an agent that chooses acquisitions within one patient, must commit to a prediction before
each scan, uses a calibrated test of that prediction to decide when to stop trusting its model, finds the cause with the scans it has
left, and refuses when it cannot. A proper search of PubMed, Scopus and ISMRM abstracts is needed before writing "first".
