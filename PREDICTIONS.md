# Pre-registered predictions

Written on 2026-12-08 and committed before the E1–E4 queue started. This file is not edited after that commit; later remarks go under "Post-hoc notes", dated.

## Seen before writing

- The v1 results in `results/v1/`: wd ∈ {0, 0.1, 1, 3} for seed 0, and wd ∈ {0, 1} for seeds 0–2 (6000 steps).
- Pilot runs made while planning, all seed 0, same code path:
  - wd = 0.3: t_train99 = 1000, t_val50 = 5200, t_val99 = 6200.
  - wd = 0.1: t_train99 = 900, t_val50 = 17800, t_val99 = 20300.
  - wd = 0, norm pinned at 0.35 × initial: val 0.939 at step 5999; t_val50 = 2300, before t_train99 = 3300.
  - wd = 0, norm pinned at 1.0 × initial: val 0.022 at step 5999.
  - Total norm at t_val50: 32.6–34.0 (wd = 1, seeds 0–2), 34.9 (wd = 0.3), 37.2 (wd = 0.1).

## Definitions

t_X is the first logged step (every 100 steps) at which the accuracy reaches X. "By step 5999" means within the 6000-step budget. A prediction holds only if every clause holds; if a run it needs is missing, it is "not evaluable". `src/analyze.py` does the scoring.

## Predictions

| ID | Exp | Prediction | Confidence |
|---|---|---|---|
| P1 | E1 | wd = 0: none of the 10 seeds reaches val ≥ 0.5 by step 5999, and all 10 reach train ≥ 0.99 by step 1500. | 90% |
| P2 | E1 | wd = 1: all 10 seeds reach val ≥ 0.99 by step 5999; their mean t_val99 is between 1400 and 2600; t_val99 / t_train99 ≤ 2 for every seed. | 80% |
| P3 | E1 | wd = 3: none of the 5 seeds reaches train ≥ 0.9 by step 5999. | 85% |
| P4 | E1 | wd = 0.1: none of the 5 seeds reaches val ≥ 0.5 by step 5999. | 90% |
| P5 | E1 | wd = 0.3: at most 2 of the 5 seeds reach val ≥ 0.99 by step 5999. | 60% |
| P6 | E2 | Every seed reaches val ≥ 0.99 within its budget (wd = 0.3: 20k steps; wd = 0.1: 40k). | 75% |
| P7 | E2 | The median of t_val99 / t_train99 is larger at wd = 0.1 than at wd = 0.3, larger at wd = 0.3 than at wd = 1 (E1), and at least 10 at wd = 0.1. | 75% |
| P8 | E2 | wd = 0: none of the 3 seeds reaches val ≥ 0.5 within 30k steps. | 80% |
| P9 | E1, E2 | Every run with lr = 1e-3 and wd ∈ {0.1, 0.3, 1} that reaches val ≥ 0.5 has a total norm between 30 and 40 at t_val50. | 70% |
| P10 | E3 | α ∈ {1.0, 0.7}: val < 0.1 at step 5999 in all 10 runs. | 85% |
| P11 | E3 | α = 0.5 (norm ≈ 43): val < 0.5 at step 5999 in all 5 seeds. | 65% |
| P12 | E3 | α = 0.35 and α = 0.25: for each, val ≥ 0.9 at step 5999 in at least 4 of 5 seeds. | 55% |
| P13 | E3 | For α ≤ 0.35, every run that reaches val ≥ 0.5 does so no later than it reaches train ≥ 0.99 (or train never reaches 0.99). | 60% |
| P14 | E3 | α = 0.15 (norm ≈ 13): train < 0.99 at step 5999 in at least 3 of 5 seeds. | 50% |
| P15 | E4 | Over all decay configs in which every run reaches val ≥ 0.99, the OLS slope of ln t_val99 on ln(1/(lr·wd)) is between 0.8 and 1.2. | 65% |
| P16 | E4 | Configs with the same lr·wd and wd ≤ 1 have mean t_val99 within a factor of 1.5 of each other. | 60% |

No prediction for α = 0.42 (norm ≈ 36.5, inside P9's range) or for whether wd = 2 can fit the training set.

## Post-hoc notes

(none yet)
