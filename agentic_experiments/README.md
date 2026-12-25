# Agentic experiments

Experiments where the system decides its own next step and that step changes what it sees. Earlier fixed pipelines, and the debate
board (Exp 19), stay in `metrics_lab6/`.

| File | What it answers |
|---|---|
| `LITERATURE.md` | What 18 recent agent papers do, what they leave open, and the closest prior work outside our field |
| `exp23_predict_then_scan/PLAN.md` | The new experiment: an agent that must predict each scan before taking it |
| `exp23_predict_then_scan/GATES.md` | First checks, run before any LLM is used |
| `exp23_predict_then_scan/CORPUS.md` | Documents for the retrieval index, licences, and what they do not cover |

**When we call something agentic.** We use the definition in the neuroradiology review [17]: repeated reasoning, plus the system's own
choice of tools. We add a test of our own: change what the agent saw, and its next action must change. See section 6 of the plan.
