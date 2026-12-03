# Automated source agreement (Exp11)

Five existing computational outputs were compared on all 26 patients: selector recommendation, neural top-1, minimum myocardial banded fraction (CV), VLM `optimal` verdict, and passband peak. Votes are RF offsets in Hz in [automated_source_votes.csv](automated_source_votes.csv). Hz is used because Patient-KP has 50 Hz steps while the other patients have 25 Hz steps.

- Exact five-source unanimity: 1/26 (3.8%)
- At least three sources select the same offset: 22/26 (84.6%)
- Nominal Fleiss kappa across five sources: 0.413

| Pair | Exact agreement |
| --- | ---: |
| selector vs neural | 21/26 (80.8%) |
| selector vs cv | 20/26 (76.9%) |
| selector vs vlm | 2/26 (7.7%) |
| selector vs passband | 19/26 (73.1%) |
| neural vs cv | 18/26 (69.2%) |
| neural vs vlm | 2/26 (7.7%) |
| neural vs passband | 22/26 (84.6%) |
| cv vs vlm | 2/26 (7.7%) |
| cv vs passband | 19/26 (73.1%) |
| vlm vs passband | 3/26 (11.5%) |

These sources share inputs and some are combined by the selector; they are **not independent annotators or medical practitioners**. This is inter-method consistency, not clinical validation. Kappa treats all different offsets equally and does not account for neighboring acceptable offsets. The VLM vote is extracted from its `optimal` verdict even when the report rejects that offset.
