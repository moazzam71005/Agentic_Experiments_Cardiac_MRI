# Documents for the retrieval index

26 December 2026. Nothing is downloaded yet. Titles and licences were checked in Europe PMC. "Should answer" is based on titles,
abstracts and search excerpts, and must be confirmed when the documents are read.

ADRE indexes four reference documents, not a large library. We follow that: few documents, each with a job.

## Core set, free to index (CC BY)

| # | Document | ID | Should answer |
|---|---|---|---|
| D1 | Kramer 2020, SCMR standard CMR protocols | PMC7038611 | How cine must be acquired; shimming and frequency adjustment at 3T |
| D2 | Schulz-Menger 2020, SCMR image interpretation and post-processing | PMC7066763 | Which structures matter, how the heart wall is divided, how findings are worded |
| D3 | Ferreira 2013, CMR artefacts | PMC3674921 | What each artefact looks like, its cause and its remedy: dark bands, flow, motion |
| D4 | Tang 2013, automatic frequency offset at 3T | PMC3651374 | How an offset is chosen; frequency scouts; breath-hold against free breathing |
| D5 | Wormleighton 2015, CMR at 3T, tips and tricks | PMC4328598 | What technologists do when bands or flow artefacts appear (short abstract) |
| D6 | Rothstein 2013, automatic 3D shimming at 3T | PMC3560008 | When a re-shim helps more than a new offset (short abstract) |
| D7 | Kellman 2013, off-resonance in T1 mapping | PMC3733653 | How large the frequency error is across the heart at 3T, and where |
| D8 | Li 2024, off-resonance correction in cardiac MRI | PMC10968050 | Shim region around the heart; B0 maps |
| D9 | Klinke 2013, EuroCMR quality criteria | PMC3707748 | When a cine image is good enough |
| D10 | Cheung 2024, AI quality control and guided repeat scans | PMC11416635 | When a scan should be repeated. **Also a close paper: compare with it** |
| D11 | Vuorinen 2022, artefacts from cardiac devices | PMC9889467 | Implants: frequency scout, wideband, or change to a gradient-echo cine |

## Needs a copy from the library or the authors

Not marked as open access. Index them locally only if NUST has access, and never put their text in the repo.

| # | Document | DOI | Why |
|---|---|---|---|
| L1 | Schär 2004, Cardiac SSFP at 3T | 10.1002/mrm.20024 | The main source on shimming and frequency for cine at 3T |
| L2 | Wansapura 2006, Frequency scouting at 3T | 10.1007/s00247-006-0255-6 | **The only paper found about the scout itself** |
| L3 | Scheffler 2003, Balanced SSFP principles | 10.1007/s00330-003-1957-x | Where dark bands lie and why |
| L4 | Rajiah 2025, Artifacts at cardiac MRI | 10.1148/rg.230200 | Newest artefact review |
| L5 | Kim 2024, SCMR consensus on cardiac devices | 10.1016/j.jocmr.2024.100995 | Safety. Listed as CC BY, but no full text in Europe PMC; try the journal |
| L6 | Lee 2009, Shimming to limit the largest off-resonance | 10.1002/mrm.21800 | A shim aim made for bSSFP (PMC2729138, free to read) |
| L7 | Graves 2021, 3T: the good, the bad and the ugly | 10.1259/bjr.20210708 | General 3T problems (PMC8822568, free to read) |

## What no paper will tell us: two local documents

| # | Document | Who | Content |
|---|---|---|---|
| R1 | **Rule card, one or two pages** | Dr. Usman | How he chooses: which walls matter, muscle only or blood too, what he does when two images look equal, when he re-shims, when he gives up on bSSFP |
| R2 | Scanner manual, pages on frequency scout, shim and adjustments | Hospital | What the scanner really does after a re-shim or a repeat. Usually confidential: local only |

R1 is the most valuable of all. The papers explain artefacts; none is known to say how to choose between offsets of 25 Hz.
**R1 must be written without looking at the 25 answers,** or it would leak them.

## Left out on purpose

- `freqscout_agent/knowledge/clinical_spec.md`: written by us, so it would be citing ourselves.
- The agent papers in `LITERATURE.md`: they are about methods, not about scanning.
- Any document that contains our own results or the expert's choices.

## Coverage of what the agent must ask

| Question | Documents | Covered? |
|---|---|---|
| Which part of the heart must be free of bands? | D1, D2, R1 | Partly, R1 decides |
| Where will the band move if the offset changes? | L3, D3, D4 | Yes |
| New offset or re-shim? | D6, D8, L1, L6 | Partly |
| Dark area: band, flow or motion? | D3, L4, D5 | Yes |
| Repeat the image or go on? | D9, D10 | Partly |
| Breathing or drifting frequency? | D4 | Weak. Look for one more source |
| Has the scanner applied my request? | R2 | **Only the manual** |
| No good offset exists: what then? | D1, D11, D3 | Yes |
| How should the result be worded? | D2 | Yes |

## Building the index, as in ADRE

1. **Parse with structure:** each paragraph keeps its heading path, page or section, and neighbours. D1 to D11 come as structured XML from
   Europe PMC, which already marks headings and tables. PDFs (L, R) go through MinerU, the tool ADRE used.
2. **Two searches, equal weight:** BM25 (k1 = 1.5, b = 0.75) and `all-MiniLM-L6-v2` embeddings; the best 8, then their neighbours.
3. **Gate G5 before any agent uses it:** 30 questions with a known passage, written from the table above; recall at 5 of at least 80%.
