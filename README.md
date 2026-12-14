# Grokking on Modular Division (mod 97): Generalization Scales as 1/(lr * wd) and Follows Total-Norm Reduction

[![Tests](https://github.com/alinoor4/grokking-repo/actions/workflows/tests.yml/badge.svg)](https://github.com/alinoor4/grokking-repo/actions/workflows/tests.yml)

A multi-seed empirical and interventional study of grokking ([Power et al. 2022](https://arxiv.org/abs/2201.02177)) on modular division `a / b = c (mod 97)`. Across 100 single-thread CPU training runs (experiments E1-E4), generalization time under AdamW scales inversely with `lr * wd`, the memorization-to-generalization gap grows as weight decay weakens, and constraining the total parameter L2 norm without weight decay is sufficient in this setup to induce generalization within a mid-range norm band.

<!-- BEGIN GENERATED: headline -->
- **Baseline grokking (`wd = 1`, E1, n = 10):** `t_train99` = 1620 steps (95% CI [1380, 1860]), `t_val50` = 1750 [1478, 2022], `t_val90` = 2000 [1732, 2268], `t_val99` = 2170 [1884, 2456] (± 100 steps eval resolution).
- **Delay ratio (`t_val99 / t_train99`, median):** 1.290 at `wd = 1` (E1, n = 10), 6.364 at `wd = 0.3` (E2, n = 3), and 22.111 at `wd = 0.1` (E2, n = 3).
- **No-decay control (`wd = 0`):** 0/10 reached `val >= 0.5` within 6000 steps (mean final val acc 0.0163) and 0/3 within 30000 steps (mean final val acc 0.0228).
- **Norm-pinned intervention (`E3`, `wd = 0`, 6000 steps):** validation accuracy at step 5999 peaks at `alpha = 0.35` (mean 0.9470, 4/5 >= 0.9) and `alpha = 0.42` (mean 0.9188, 3/5 >= 0.9), drops to partial generalization at `alpha = 0.5` (mean 0.3338) and `alpha = 0.25` (mean 0.5313, 0/5 >= 0.9), and fails to fit training at `alpha = 0.15` (mean train acc 0.0888) while staying near chance at `alpha = 0.7` (0.0396) and `alpha = 1` (0.0181).
- **Timescale scaling (`E1`/`E2`/`E4`):** OLS slope of `ln t_val99` on `ln(1/(lr * wd))` across 8 complete configs (31 runs) is 0.982 (95% t-CI [0.905, 1.059]; 2,000-sample config-bootstrap 95% CI [0.865, 1.061]).
- **Pre-registered predictions:** 13 of 16 evaluable predictions held (16 total, 0 not evaluable).
<!-- END GENERATED: headline -->

## Setup

- **Task:** predict `c` in `a / b = c (mod 97)` (`97 * 96` equations with `b != 0`) formatted as `[a, OP, b, EQ, c]`, using a random 50% training / 50% validation split.
- **Model:** 2-layer causal decoder transformer (`d_model = 64`, `n_heads = 4`, `dropout = 0.0`), containing 29 parameter tensors partitioned into six groups (`embedding`, `positional`, `layernorm`, `attention`, `mlp`, `head`).
- **Optimizer and schedule:** `AdamW` (`betas = (0.9, 0.98)`), 10-step linear warmup (`lr * min(1, (k + 1) / 10)` for optimizer step `k`) followed by constant `lr`, `batch_size = 512`.
- **Logging and eval resolution:** evaluated every 100 steps (`step % 100 == 0`) and on the final step (`steps - 1`); logged step `s` follows `s + 1` optimizer steps. Records `train_loss`, `train_acc`, `val_loss`, `val_acc`, total `weight_norm`, per-group `group_norms`, `decay_factor`, pre-projection `init` norms, `steps_run`, `stopped_early`, and wall-clock `seconds`. All reported threshold times (`t_train99`, `t_val50`, `t_val90`, `t_val99`) carry `± 100 steps (eval resolution)`.
- **Seeds:** each seed (`0-9`) initializes PyTorch once via `torch.manual_seed(seed)` before dataset generation, the 50/50 train-validation split, model initialization, and batch sampling.
- **CPU execution and v1 reproduction:** all runs execute on CPU with one thread per process (`torch.set_num_threads(1)`). On this CPU, the unified loop in `src/grok.py` is bit-identical to the original v1 training script, and all 8 runs covered by `results/v1/` reproduce v1's event times (`t_train99`, `t_val50`, `t_val90`, `t_val99`) within `± 100 steps` and pass `src/check_v1.py`. However, the late trajectory diverges from the committed v1 JSON files because float32 rounding differs across CPUs and kernel paths.

<!-- BEGIN GENERATED: compute -->
- **Runs completed:** 100 of 100 planned runs across E1-E4 (16.37 total CPU-hours at 1 thread per worker).
- **Environment:** Python 3.14.7, PyTorch 2.15.0+cpu, NumPy 2.5.5, `Windows-11-10.0.26300-SP0`, `AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD` (commits `5565662, 7d4fb49`; `src/` dirty = `[False]`).
<!-- END GENERATED: compute -->

## What changed from v1

<!-- BEGIN GENERATED: v1_changes -->
The earlier README described the `wd = 1` weight-norm trace as "direct evidence for the proposed mechanism" and claimed that total norm "collapses sharply ... at almost exactly the same steps" as generalization. That claim is withdrawn:

1. **Mostly mechanical embedding decay:** Across the 10 initializations, the token embedding starts at mean L2 norm 79.38 out of 86.23 total (84.7% of the initial squared norm, because `nn.Embedding` initializes from N(0, 1)). At `wd = 1`, the embedding tracks AdamW's decoupled decay-only reference closely through step 2000 (ratio 1.006 at step 500, 1.014 at step 1000, 1.029 at step 1500, 1.055 at step 2000) while the output head grows from 5.74 to 22.97 at step 5999. Total norm falls from step 0 rather than collapsing specifically at generalization.
2. **Correlational traces vs causal intervention:** Without decay (`wd = 0`), total norm rises to [96.32, 98.67] at step 5999 with mean `val_acc` = 0.0163; with `wd = 1`, total norm drops to [24.37, 34.53]. A correlation between decay-driven shrinkage and generalization is not causal evidence, so E3 intervenes on total norm directly with `wd = 0`.
3. **Short delay at `wd = 1`:** In E1 (`wd = 1`, n = 10), the median `t_val99 / t_train99` is only 1.290; the long memorization plateau appears at weaker decay in E2 (`6.364` at `wd = 0.3`, `22.111` at `wd = 0.1`).
<!-- END GENERATED: v1_changes -->

## Pre-registered predictions

All 16 predictions were frozen in [PREDICTIONS.md](PREDICTIONS.md) before launching the experiment queue; none were edited after launch.

<!-- BEGIN GENERATED: predictions -->
Scored automatically by `src/analyze.py` (13 held, 3 failed, 0 not evaluable):

| ID | Exp | Prediction | Confidence | Outcome | Measured |
|---|---|---|---|---|---|
| P1 | E1 | wd = 0: none of the 10 seeds reaches val ≥ 0.5 by step 5999, and all 10 reach train ≥ 0.99 by step 1500. | 90% | **held** | val>=0.5: 0/10; train>=0.99 by 1500: 10/10 |
| P2 | E1 | wd = 1: all 10 seeds reach val ≥ 0.99 by step 5999; their mean t_val99 is between 1400 and 2600; t_val99 / t_train99 ≤ 2 for every seed. | 80% | **held** | val>=0.99: 10/10; mean t_val99=2170; max ratio=1.692 |
| P3 | E1 | wd = 3: none of the 5 seeds reaches train ≥ 0.9 by step 5999. | 85% | **held** | train>=0.90: 0/5 |
| P4 | E1 | wd = 0.1: none of the 5 seeds reaches val ≥ 0.5 by step 5999. | 90% | **held** | val>=0.50: 0/5 |
| P5 | E1 | wd = 0.3: at most 2 of the 5 seeds reach val ≥ 0.99 by step 5999. | 60% | **held** | val>=0.99: 0/5 |
| P6 | E2 | Every seed reaches val ≥ 0.99 within its budget (wd = 0.3: 20k steps; wd = 0.1: 40k). | 75% | **held** | val>=0.99: 6/6 |
| P7 | E2 | The median of t_val99 / t_train99 is larger at wd = 0.1 than at wd = 0.3, larger at wd = 0.3 than at wd = 1 (E1), and at least 10 at wd = 0.1. | 75% | **held** | medians: wd=0.1 22.111, wd=0.3 6.364, wd=1 1.29 |
| P8 | E2 | wd = 0: none of the 3 seeds reaches val ≥ 0.5 within 30k steps. | 80% | **held** | val>=0.50: 0/3 |
| P9 | E1, E2 | Every run with lr = 1e-3 and wd ∈ {0.1, 0.3, 1} that reaches val ≥ 0.5 has a total norm between 30 and 40 at t_val50. | 70% | **held** | 16/20 reached; norm [32.21, 37.44] |
| P10 | E3 | α ∈ {1.0, 0.7}: val < 0.1 at step 5999 in all 10 runs. | 85% | **failed** | max final val=0.1254 (n=10) |
| P11 | E3 | α = 0.5 (norm ≈ 43): val < 0.5 at step 5999 in all 5 seeds. | 65% | **failed** | max final val=0.9446 (n=5) |
| P12 | E3 | α = 0.35 and α = 0.25: for each, val ≥ 0.9 at step 5999 in at least 4 of 5 seeds. | 55% | **failed** | val>=0.90: alpha=0.35 (4/5), alpha=0.25 (0/5) |
| P13 | E3 | For α ≤ 0.35, every run that reaches val ≥ 0.5 does so no later than it reaches train ≥ 0.99 (or train never reaches 0.99). | 60% | **held** | 0/9 reached val>=0.5 after train>=0.99 |
| P14 | E3 | α = 0.15 (norm ≈ 13): train < 0.99 at step 5999 in at least 3 of 5 seeds. | 50% | **held** | final train<0.99: 5/5 |
| P15 | E4 | Over all decay configs in which every run reaches val ≥ 0.99, the OLS slope of ln t_val99 on ln(1/(lr·wd)) is between 0.8 and 1.2. | 65% | **held** | slope=0.982 (t-CI [0.905, 1.059]; 8 configs) |
| P16 | E4 | Configs with the same lr·wd and wd ≤ 1 have mean t_val99 within a factor of 1.5 of each other. | 60% | **held** | lr*wd=0.0005: 1.222; lr*wd=0.001: 1.045 |
<!-- END GENERATED: predictions -->

## E1: Weight-decay sweep across seeds

**Question:** Does the non-monotonic effect of weight decay over a 6000-step budget hold consistently across random seeds?

**What was run:** `lr = 1e-3`, `wd in {0, 0.1, 0.3, 1, 3}`, 6000 steps with no early stopping; seeds `0-4` (`n = 5`) for `wd in {0.1, 0.3, 3}` and seeds `0-9` (`n = 10`) for `wd in {0, 1}` (35 runs total, containing all 8 v1 configurations).

![E1 weight decay sweep](figures/fig1_e1_sweep.png)

<!-- BEGIN GENERATED: e1 -->
| wd | n | t_train99 | t_val50 | t_val90 | t_val99 | delay_ratio | Train acc (step 5999) | Val acc (step 5999) |
|---|---|---|---|---|---|---|---|---|
| 0 | 10 | 880 [835, 925] (med 900) | 0/10 | 0/10 | 0/10 | 0/10 | 0.9936 [0.9905, 0.9967] | 0.0163 [0.0148, 0.0178] |
| 0.1 | 5 | 920 [864, 976] (med 900) | 0/5 | 0/5 | 0/5 | 0/5 | 1.0000 [1.0000, 1.0000] | 0.0193 [0.0168, 0.0218] |
| 0.3 | 5 | 1000 [912, 1088] (med 1000) | 1/5 | 1/5 | 0/5 | 0/5 | 1.0000 [1.0000, 1.0000] | 0.3143 [-0.1574, 0.7861] |
| 1 | 10 | 1620 [1380, 1860] (med 1550) | 1750 [1478, 2022] (med 1700) | 2000 [1732, 2268] (med 1950) | 2170 [1884, 2456] (med 2150) | 1.353 [1.232, 1.474] (med 1.290) | 0.9989 [0.9970, 1.0008] | 0.9979 [0.9947, 1.0011] |
| 3 | 5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0.2320 [0.1434, 0.3207] | 0.1799 [0.1022, 0.2575] |

**Results:** All 10 seeds at `wd = 0` and all 5 seeds at `wd = 0.1` memorize the training split by 880 and 920 steps (± 100 steps eval resolution) while validation remains near chance (0.0163 and 0.0193). At `wd = 0.3`, 0/5 seeds reach `val >= 0.99` within 6000 steps (only 1/5 reaches `val >= 0.5`; mean final val 0.3143). At `wd = 1`, all 10 seeds generalize with mean `t_val99` = 2170 steps (95% CI [1884, 2456]) and max `delay_ratio` = 1.692; at `wd = 3`, 0/5 fits the training split (mean final train acc 0.2320, val 0.1799).

**Predictions tested:** P1 (**held**), P2 (**held**), P3 (**held**), P4 (**held**), and P5 (**held**).
<!-- END GENERATED: e1 -->

## E2: Weak weight decay on extended budgets

**Question:** Does weaker weight decay still generalize when given a longer training budget, with a larger delay relative to memorization?

**What was run:** `lr = 1e-3` at `wd = 0.3` (20,000 steps), `wd = 0.1` (40,000 steps), and no-decay control `wd = 0` (30,000 steps), each for seeds `0-2` (`n = 3`, 9 runs total), stopping early after 5 consecutive evaluations with `val_acc >= 0.99`.

![E2 generalization delay](figures/fig2_e2_delay.png)

<!-- BEGIN GENERATED: e2 -->
| Exp | wd | Budget | n | t_train99 | t_val50 | t_val90 | t_val99 | delay_ratio | Train acc at stop / end | Val acc at stop / end |
|---|---|---|---|---|---|---|---|---|---|---|
| E1 | 1 | 6000 | 10 | 1620 [1380, 1860] (med 1550) | 1750 [1478, 2022] (med 1700) | 2000 [1732, 2268] (med 1950) | 2170 [1884, 2456] (med 2150) | 1.353 [1.232, 1.474] (med 1.290) | 0.9989 [0.9970, 1.0008] | 0.9979 [0.9947, 1.0011] |
| E2 | 0.3 | 20000 | 3 | 1000 [752, 1248] (med 1000) | 6367 [3630, 9103] (med 6300) | 6833 [3976, 9691] (med 6800) | 7167 [4534, 9800] (med 7000) | 7.262 [3.040, 11.484] (med 6.364) | 1.0000 [1.0000, 1.0000] | 0.9999 [0.9995, 1.0002] |
| E2 | 0.1 | 40000 | 3 | 933 [790, 1077] (med 900) | 19933 [11320, 28547] (med 18900) | 21367 [12775, 29959] (med 20000) | 22200 [14162, 30238] (med 20800) | 23.896 [13.269, 34.523] (med 22.111) | 1.0000 [1.0000, 1.0000] | 0.9990 [0.9975, 1.0005] |
| E2 | 0 | 30000 | 3 | 900 [652, 1148] (med 900) | 0/3 | 0/3 | 0/3 | 0/3 | 0.9994 [0.9966, 1.0021] | 0.0228 [0.0090, 0.0366] |

Note: for E2 runs that stopped early (5 consecutive evals with `val >= 0.99`), `Train acc at stop / end` and `Val acc at stop / end` report accuracy at the stop step rather than the full budget.

**Results:** All 3 seeds at `wd = 0.3` and all 3 seeds at `wd = 0.1` reach `val >= 0.99` within their extended budgets, with mean `t_val99` = 7167 steps (95% CI [4534, 9800]) at `wd = 0.3` and 22200 [14162, 30238] at `wd = 0.1` (± 100 steps eval resolution). The median `delay_ratio` increases monotonically as decay weakens: 1.290 (`wd = 1`) -> 6.364 (`wd = 0.3`) -> 22.111 (`wd = 0.1`). With `wd = 0`, 0/3 seeds reach `val >= 0.5` within 30000 steps (mean final val acc 0.0228).

**Predictions tested:** P6 (**held**), P7 (**held**), and P8 (**held**).
<!-- END GENERATED: e2 -->

## What the weight norm is made of

**Question:** How much of the total weight-norm drop under AdamW is mechanical decay of the initial parameters versus group-specific changes, and what norm accompanies generalization?

**What was run:** per-group L2 norms and decoupled `decay_factor` across E1 (`wd > 0`), plus parameter-group norms at `t_val50` across all `lr = 1e-3` decay runs reaching `val_acc >= 0.5` (Rule A: keeping the longest-budget run where a seed appears in both E1 and E2). With `lr * wd = 1e-3`, AdamW alone shrinks every weight by a factor of `e` about every 1000 steps, and the embedding follows that curve closely until after generalization.

![E1 per-group weight norms](figures/fig3_norm_groups.png)

![Validation accuracy against total weight norm](figures/fig4_norm_vs_val.png)

<!-- BEGIN GENERATED: mechanics -->
**Initial parameter-group L2 norms** (pre-projection, mean and min-max across seeds `0-9`, n = 10): total 86.23 [85.13, 87.34], embedding 79.38 (84.7% of squared total norm), positional 18.17, layernorm 17.89, attention 15.30, mlp 14.71, head 5.74.

**E1 mechanics across weight decays (`lr = 1e-3`, mean over seeds):**

| wd | n | emb / decay ref (500) | (1000) | (1500) | (2000) | (3000) | (5999) | head (step 0) | head (step 5999) | total norm at t_train99 | total norm at t_val50 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.1 | 5 | 1.004 | 1.005 | 1.007 | 1.008 | 1.009 | 1.013 | 5.75 | 23.02 | 83.58 (5/5) | 0/5 |
| 0.3 | 5 | 1.004 | 1.005 | 1.007 | 1.008 | 1.012 | 1.045 | 5.75 | 18.46 | 69.58 (5/5) | 34.32 (1/5) |
| 1 | 10 | 1.006 | 1.014 | 1.029 | 1.055 | 1.134 | 5.737 | 5.74 | 22.97 | 33.95 (10/10) | 33.30 (10/10) |
| 3 | 5 | 1.017 | 1.086 | 1.527 | 4.710 | 83.965 | 680526.962 | 5.75 | 12.25 | 0/5 | 0/5 |

**Norms at `t_val50` across all `lr = 1e-3` decay runs reaching `val >= 0.5` (Rule A: longest budget per seed):**

| Group | n | total (mean [min, max]) | embedding | head | layernorm | attention | mlp | positional |
|---|---|---|---|---|---|---|---|---|
| wd = 0.1 (E2) | 3 | 37.21 [36.95, 37.44] | 12.34 | 20.52 | 19.10 | 17.96 | 10.49 | 2.28 |
| wd = 0.3 (E2) | 3 | 32.93 [32.21, 34.32] | 12.86 | 18.16 | 14.40 | 17.38 | 7.85 | 2.56 |
| wd = 0.5 (E4) | 3 | 33.39 [31.96, 36.21] | 15.09 | 18.65 | 12.58 | 17.06 | 7.78 | 3.09 |
| wd = 1 (E1) | 10 | 33.30 [32.32, 34.96] | 15.20 | 19.21 | 9.60 | 18.00 | 6.97 | 3.12 |
| wd = 2 (E4) | 3 | 22.46 [21.89, 22.97] | 10.02 | 12.50 | 5.57 | 13.65 | 4.72 | 2.09 |
| Pooled (`lr = 1e-3`) | 22 | 32.32 [21.89, 37.44] | 13.77 | 18.25 | 11.41 | 17.19 | 7.38 | 2.78 |

**Results:** Across the 16 runs in E1 and E2 (`wd in {0.1, 0.3, 1}`, `lr = 1e-3`) that reached `val >= 0.5`, total norm at `t_val50` stayed between 32.21 and 37.44, even though `t_val50` varied across an order of magnitude in step count. Yet the internal composition differs by decay rate: at `t_val50`, embedding mean norm is 15.20 at `wd = 1` versus 12.34 at `wd = 0.1`, while layernorm rises from 9.60 to 19.10. In E4 (`lr = 1e-3`, `wd = 2`, excluded from P9), all 3 runs reach `val >= 0.5` at a lower total norm (22.46 [21.89, 22.97]) before plateauing below `val = 0.99`.

**Prediction tested:** P9 (**held**).
<!-- END GENERATED: mechanics -->

## E3: Norm-pinned intervention without weight decay

**Question:** With weight decay set to zero (`wd = 0`), does pinning the total parameter norm alone determine whether the model generalizes within 6000 steps?

**What was run:** following the constrained-norm setup in Omnigrok ([Liu, Michaud & Tegmark 2023](https://arxiv.org/abs/2210.01117)), 35 runs with `wd = 0`, `lr = 1e-3`, 6000 steps, and `alpha in {1.0, 0.7, 0.5, 0.42, 0.35, 0.25, 0.15}` across seeds `0-4` (`n = 5` each). After initialization and after every optimizer step, all parameters are multiplied by one scalar so that the total L2 norm equals `alpha` times its initial value; weight decay is 0.

![E3 norm intervention](figures/fig5_e3_intervention.png)

<!-- BEGIN GENERATED: e3 -->
| alpha | n | Pinned norm | Val acc (step 5999) | Train acc (step 5999) | val >= 0.9 | train >= 0.99 | t_train99 | t_val50 |
|---|---|---|---|---|---|---|---|---|
| 1 | 5 | 86.45 | 0.0181 [0.0164, 0.0198] | 0.9982 [0.9932, 1.0032] | 0/5 | 5/5 | 900 [812, 988] (med 900) | 0/5 |
| 0.7 | 5 | 60.51 | 0.0396 [-0.0200, 0.0992] | 0.9974 [0.9930, 1.0018] | 0/5 | 5/5 | 1280 [914, 1646] (med 1200) | 0/5 |
| 0.5 | 5 | 43.22 | 0.3338 [-0.1931, 0.8606] | 0.9994 [0.9979, 1.0010] | 1/5 | 5/5 | 2460 [1438, 3482] (med 2200) | 2/5 |
| 0.42 | 5 | 36.31 | 0.9188 [0.8447, 0.9929] | 0.9982 [0.9933, 1.0031] | 3/5 | 5/5 | 2780 [1774, 3786] (med 2600) | 2240 [1968, 2512] (med 2300) |
| 0.35 | 5 | 30.26 | 0.9470 [0.8819, 1.0120] | 0.9950 [0.9870, 1.0030] | 4/5 | 3/5 | 3520 [1531, 5509] (med 3400) | 1700 [1261, 2139] (med 1600) |
| 0.25 | 5 | 21.61 | 0.5313 [0.2421, 0.8204] | 0.6577 [0.3948, 0.9207] | 0/5 | 0/5 | 0/5 | 4/5 (med 2300) |
| 0.15 | 5 | 12.97 | 0.0667 [0.0494, 0.0841] | 0.0888 [0.0665, 0.1110] | 0/5 | 0/5 | 0/5 | 0/5 |

**Results:** In this setup, pinning the total norm at `wd = 0` is sufficient to produce generalization inside a mid-range norm band: `alpha = 0.35` (norm 30.26) reaches mean val acc 0.9470 (4/5 >= 0.9) and `alpha = 0.42` (norm 36.31, unpredicted) reaches 0.9188 (3/5 >= 0.9). Outside that band, `alpha = 1` and `0.7` remain near chance (mean val 0.0181 and 0.0396), `alpha = 0.5` splits across seeds (mean 0.3338, max 0.9446), `alpha = 0.25` stalls midway (mean val 0.5313, 0/5 >= 0.9), and `alpha = 0.15` fails to fit training (mean train 0.0888). In all 9 runs with `alpha <= 0.35` that reached `val >= 0.5`, validation crossed 0.5 no later than training crossed 0.99.

**Predictions tested:** P10 (**failed** -- one `alpha = 0.7` seed ended at 0.1254 >= 0.1), P11 (**failed** -- two `alpha = 0.5` seeds exceeded 0.5, max 0.9446), P12 (**failed** -- `alpha = 0.35` got 4/5 >= 0.9, but `alpha = 0.25` got 0/5), P13 (**held**), and P14 (**held**).
<!-- END GENERATED: e3 -->

## E4: Joint `lr * wd` timescale

**Question:** Does the product `lr * wd` set the number of steps required to generalize across learning rates and weight decays?

**What was run:** seven `(lr, wd)` pairs — `(5e-4, 0.5)`, `(5e-4, 1)`, `(1e-3, 0.5)`, `(5e-4, 2)`, `(2e-3, 0.5)`, `(1e-3, 2)`, `(2e-3, 1)` — for seeds `0-2` (`n = 3`, 21 runs total, 16,000-step budget with early stopping after 5 consecutive evaluations with `val_acc >= 0.99`), combined under Rule B (largest budget per `(lr, wd)`) with E1 (`wd in {1, 3}`) and E2 (`wd in {0.1, 0.3}`).

![E4 timescale scaling](figures/fig6_e4_timescale.png)

<!-- BEGIN GENERATED: e4 -->
| Exp | lr | wd | lr * wd | 1 / (lr * wd) | n | k/n val >= 0.99 | Budget | Mean t_val99 (or LB) | Val acc at stop / end | Fit status |
|---|---|---|---|---|---|---|---|---|---|---|
| E4 | 0.0005 | 0.5 | 0.00025 | 4000 | 3 | 3/3 | 16000 | 7800 | 1.0000 [1.0000, 1.0000] | included |
| E4 | 0.0005 | 1 | 0.0005 | 2000 | 3 | 3/3 | 16000 | 3300 | 0.9994 [0.9966, 1.0021] | included |
| E4 | 0.0005 | 2 | 0.001 | 1000 | 3 | 1/3 | 16000 | >= 11633 | 0.8411 [0.2668, 1.4154] | excluded (only 1 of 3 runs reached val 0.99 within 16000 steps) |
| E2 | 0.001 | 0.1 | 0.0001 | 10000 | 3 | 3/3 | 40000 | 22200 | 0.9990 [0.9975, 1.0005] | included |
| E2 | 0.001 | 0.3 | 0.0003 | 3333 | 3 | 3/3 | 20000 | 7167 | 0.9999 [0.9995, 1.0002] | included |
| E4 | 0.001 | 0.5 | 0.0005 | 2000 | 3 | 3/3 | 16000 | 4033 | 0.9999 [0.9992, 1.0005] | included |
| E1 | 0.001 | 1 | 0.001 | 1000 | 10 | 10/10 | 6000 | 2170 | 0.9979 [0.9947, 1.0011] | included |
| E4 | 0.001 | 2 | 0.002 | 500 | 3 | 0/3 | 16000 | >= 16000 | 0.7182 [0.2321, 1.2043] | excluded (only 0 of 3 runs reached val 0.99 within 16000 steps) |
| E1 | 0.001 | 3 | 0.003 | 333 | 5 | 0/5 | 6000 | >= 6000 | 0.1799 [0.1022, 0.2575] | excluded (only 0 of 5 runs reached val 0.99 within 6000 steps) |
| E4 | 0.002 | 0.5 | 0.001 | 1000 | 3 | 3/3 | 16000 | 2267 | 1.0000 [1.0000, 1.0000] | included |
| E4 | 0.002 | 1 | 0.002 | 500 | 3 | 3/3 | 16000 | 1100 | 0.9992 [0.9958, 1.0026] | included |

**Matched `lr * wd` comparisons (including `wd = 2` alongside `wd <= 1`):**

| lr * wd | Configs | k/n val >= 0.99 | Mean t_val99 | Ratio (wd <= 1) |
|---|---|---|---|---|
| 0.0005 | lr=0.0005,wd=1, lr=0.001,wd=0.5 | 3/3, 3/3 | 3300, 4033 | 1.222 |
| 0.001 | lr=0.0005,wd=2, lr=0.001,wd=1, lr=0.002,wd=0.5 | 1/3, 10/10, 3/3 | --, 2170, 2267 | 1.045 |
| 0.002 | lr=0.001,wd=2, lr=0.002,wd=1 | 0/3, 3/3 | --, 1100 | -- |

Note: `Val acc at stop / end` reports validation accuracy at the early-stop step for converged runs, and at step `budget - 1` otherwise.

**Results:** Across the 8 complete configs (31 runs, one point per run), `t_val99` is consistent with 1 / (lr * wd) scaling: the OLS slope on log-log axes is 0.982 (95% t-CI [0.905, 1.059]; config-bootstrap 95% CI [0.865, 1.061]). Pairs with `wd <= 1` and equal `lr * wd` agree closely: `lr * wd = 0.0005` differs by a factor of 1.222, and `lr * wd = 0.001` by 1.045. In contrast, `wd = 2` breaks this scaling: only 1/3 seeds reaches `val >= 0.99` at `lr = 5e-4` and 0/3 at `lr = 1e-3`, whereas `lr = 2e-3, wd = 1` reaches `val >= 0.99` in 1100 steps.

**Predictions tested:** P15 (**held**) and P16 (**held**).
<!-- END GENERATED: e4 -->

## Limitations

- Single task (`a / b mod 97`), single train/validation split (50%), and single model size (`d_model = 64`, 2 layers, 4 heads).
- Evaluation runs every 100 steps, giving `± 100 steps (eval resolution)` on all threshold crossing times.
- Small sample sizes per condition (`n = 3` in E2 and E4; `n = 5` to `10` in E1 and E3).
- The E3 projection rescales all parameter groups by one uniform scalar and holds the total L2 norm constant, whereas AdamW decay continually shifts the norm and group balance. Thus E3 is consistent with a small total norm being sufficient in this setup, not with total norm being the underlying mechanism.
- Euclidean L2 norm is not a universal proxy for generalization ([Tikeng Notsawo, Dumas & Rabusseau 2025](https://arxiv.org/abs/2506.05718)).
- No mechanistic interpretability analysis (such as Fourier circuit measurements; [Nanda et al. 2023](https://arxiv.org/abs/2301.05217)) was performed.

## Reproduce

```bash
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt -r requirements-dev.txt

# Run the study grid (resumable; --max-tier 1, 2, or 3)
PYTHONUTF8=1 python src/run_grid.py --max-tier 1 --workers 5
PYTHONUTF8=1 python src/run_grid.py --max-tier 2 --workers 5
PYTHONUTF8=1 python src/run_grid.py --max-tier 3 --workers 5

# Verify v1 compatibility, aggregate metrics, regenerate figures, and check README
PYTHONUTF8=1 python src/check_v1.py
PYTHONUTF8=1 python src/analyze.py
PYTHONUTF8=1 python src/plot_results.py
PYTHONUTF8=1 python src/render_readme.py --check

# Run tests (fast suite; add `-m slow` for the v1 training regression check)
PYTHONUTF8=1 python -m pytest -m "not slow"
```

<!-- BEGIN GENERATED: reproduce_times -->
Measured runtime on this CPU (single-thread workers, `--workers 5` for the grid): Tier 1 = 8.52 CPU-h, Tier 2 = 2.99 CPU-h, Tier 3 = 4.87 CPU-h (16.37 total CPU-h across 100 runs).
<!-- END GENERATED: reproduce_times -->

## Repository layout

```
├── .github/workflows/tests.yml
├── PREDICTIONS.md
├── README.md
├── pytest.ini
├── requirements.txt
├── requirements-dev.txt
├── figures/
│   ├── fig1_e1_sweep.png
│   ├── fig2_e2_delay.png
│   ├── fig3_norm_groups.png
│   ├── fig4_norm_vs_val.png
│   ├── fig5_e3_intervention.png
│   └── fig6_e4_timescale.png
├── results/
│   ├── summary.json
│   ├── runs/                  # 100 finished schema-2 JSON records (e1-e4)
│   └── v1/                    # original v1 artifacts (byte-identical)
├── src/
│   ├── grok.py                # dataset, model, and unified single-thread training loop
│   ├── specs.py               # 100 experiment specifications across E1-E4
│   ├── run_grid.py            # resumable multi-worker grid runner
│   ├── check_v1.py            # v1 milestone/final-accuracy verification
│   ├── analyze.py             # aggregates summary.json and scores predictions
│   ├── plot_results.py        # generates figures/*.png from summary.json and runs
│   └── render_readme.py       # renders and checks generated README blocks
└── tests/
```

## References

- Power, A., Burda, Y., Edwards, H., Babuschkin, I., & Misra, V. (2022). *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets.* [arXiv:2201.02177](https://arxiv.org/abs/2201.02177)
- Liu, Z., Michaud, E. J., & Tegmark, M. (2023). *Omnigrok: Grokking Beyond Algorithmic Data.* [arXiv:2210.01117](https://arxiv.org/abs/2210.01117)
- Loshchilov, I., & Hutter, F. (2019). *Decoupled Weight Decay Regularization.* [arXiv:1711.05101](https://arxiv.org/abs/1711.05101)
- Nanda, N., Chan, L., Lieberum, T., Smith, J., & Steinhardt, J. (2023). *Progress measures for grokking via mechanistic interpretability.* [arXiv:2301.05217](https://arxiv.org/abs/2301.05217)
- Tikeng Notsawo, P. J., Dumas, G., & Rabusseau, G. (2025). *Grokking Beyond the Euclidean Norm of Model Parameters.* [arXiv:2506.05718](https://arxiv.org/abs/2506.05718)
