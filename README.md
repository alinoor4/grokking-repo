# Grokking on Modular Division

**Time to generalize scales as 1/(lr·wd), and pinning the weight norm can induce it.**

[Project page](https://alinoor4.github.io/grokking-repo/) · [Predictions](PREDICTIONS.md) · [Prediction scores](https://alinoor4.github.io/grokking-repo/#predictions)

A multi-seed study of grokking ([Power et al. 2022](https://arxiv.org/abs/2201.02177)), where a network memorizes its training data first and generalizes much later. The task is `a / b = c (mod 97)`, learned by a small transformer. The project page has all six figures, the complete tables, an interactive prediction scorecard, the setup and the limitations.

## Results

<!-- BEGIN GENERATED: headline -->
| Finding | Result |
|---|---|
| Time to generalize scales as 1/(lr·wd) | Log-log slope **0.982**, 95% CI [0.905, 1.059] |
| Weaker decay means a longer delay | Median steps to 99% validation ÷ steps to 99% training: **1.290×** at `wd = 1`, 6.364× at `0.3`, **22.111×** at `0.1` |
| Pinning the weight norm can induce it | With no weight decay, mean validation accuracy peaks at **0.9470** when the norm is held at 0.35× its initial value |
| Pre-registered predictions | **13 of 16** held, 3 missed (all in E3), 0 not evaluable |

**Correction to v1:** its "direct evidence" claim is withdrawn. The token embedding is 84.7% of the initial squared norm (79.38 of 86.23) and shrinks mechanically under AdamW, at 1.014× the decay-only curve by step 1000 and 1.055× by step 2000.
<!-- END GENERATED: headline -->

<details>
<summary><b>Exact numbers</b></summary>

**Setup:** 50/50 data split, 2-layer causal transformer, `d_model = 64`, AdamW, CPU only, single thread.

**Terms:** `lr` is the learning rate and `wd` the weight decay. `t_val99` is the first evaluated step with validation accuracy of at least 0.99; `t_train99` and `t_val50` follow the same pattern. `alpha` is the pinned norm as a fraction of the initial norm.

Step counts are mean [95% CI], evaluated every 100 steps. Accuracies are mean (min-max); final means step 5999 in E1 and E3, and the last step run in E2. Delay ratios in the table above are medians of `t_val99 / t_train99`.

<!-- BEGIN GENERATED: overview -->
| Experiment | Runs | What varies | Steps |
|---|---|---|---|
| E1 | 35 | `wd` = 0, 0.1, 0.3, 1, 3 | 6k |
| E2 | 9 | `wd` = 0.3, 0.1, 0 | 20k, 40k, 30k, early stop |
| E3 | 35 | Norm pinned at `alpha * init`, `wd = 0` | 6k |
| E4 | 21 | 7 `(lr, wd)` pairs, fitted with E1 and E2 | 16k, early stop |

| Condition | Measurement | Value |
|---|---|---|
| E1, `wd = 1` (n = 10) | `t_train99` | 1620 [1380, 1860] |
| | `t_val50` | 1750 [1478, 2022] |
| | `t_val99` | 2170 [1884, 2456], reached by 10/10 |
| | Final validation accuracy | 0.9979 (0.9880-1.0000) |
| E1, `wd = 3` | Final validation accuracy | 0.1799 (0.1113-0.2723) |
| E1, `wd = 0` | Runs reaching `val >= 0.5` | 0/10 |
| E2, `wd = 0.3` | `t_val99` | 7167 [4534, 9800] |
| E2, `wd = 0.1` | `t_val99` | 22200 [14162, 30238] |
| E2, `wd = 0` | Runs reaching `val >= 0.5` | 0/3 |
| | Final validation accuracy | 0.0228 (0.0178-0.0288) |
| E3, `alpha = 0.42` | Final validation accuracy | 0.9188 (0.8475-0.9798), `>= 0.9` in 3/5 |
| E3, `alpha = 0.35` | Final validation accuracy | 0.9470 (0.8718-0.9858), `>= 0.9` in 4/5 |
| E3, `alpha = 0.15` | Final training accuracy | 0.0888 (0.0702-0.1168) |
| E4 with E1 and E2 (8 configs, 31 runs) | OLS slope of `ln t_val99` on `ln(1/(lr * wd))` | 0.982 |
| | 95% t-CI | [0.905, 1.059] |
| | 95% bootstrap CI | [0.865, 1.061] |
| E4, `wd = 2` | Scaling | Breaks |
<!-- END GENERATED: overview -->

</details>

## Reproduce

```bash
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt -r requirements-dev.txt
export PYTHONUTF8=1

# Run the study
python src/run_grid.py --max-tier 3 --workers 5   # 100 runs, E1-E4
python src/analyze.py                             # writes results/summary.json
python src/plot_results.py                        # writes figures/*.png

# Verify it
python src/check_v1.py                            # v1 event times
python src/render_readme.py --check               # README numbers
python src/render_pages.py --check                # docs/ site
python -m pytest -m "not slow"                    # fast tests
```

<details>
<summary><b>Compute and v1 reproduction</b></summary>

<!-- BEGIN GENERATED: compute -->
100/100 runs took 16.37 CPU-hours at 1 thread per worker, on Python 3.14.7, PyTorch 2.15.0+cpu and NumPy 2.5.5.

`src/check_v1.py` passes on all 8 runs that v1 covered, with event times within ± 100 steps. Late float32 trajectories diverge across CPUs, but match the original v1 code bit for bit on the machine used here.
<!-- END GENERATED: compute -->

</details>

<details>
<summary><b>Repository layout</b></summary>

| Path | Contents |
|---|---|
| [`src/`](src) | Training loop, grid runner, checks, analysis, plots, renderers |
| [`tests/`](tests) | Unit and regression tests |
| [`results/summary.json`](results/summary.json) | Aggregated metrics and prediction scores |
| [`results/runs/`](results/runs) | 100 finished run records (schema-2 JSON, E1-E4) |
| [`results/v1/`](results/v1) | Archived v1 outputs (byte-identical) |
| [`figures/`](figures) | Six study plots (PNG, 150 dpi) |
| [`docs/`](docs) | Project page, generated by `src/render_pages.py` |
| [`PREDICTIONS.md`](PREDICTIONS.md) | Frozen pre-registered predictions (P1-P16) |
| `requirements*.txt` | Pinned runtime and test dependencies |
| [`tests.yml`](.github/workflows/tests.yml) | CI: fast tests and README freshness check |

</details>

## References

- [Grokking](https://arxiv.org/abs/2201.02177), Power et al. (2022)
- [Omnigrok](https://arxiv.org/abs/2210.01117), Liu, Michaud & Tegmark (2023)
- [AdamW](https://arxiv.org/abs/1711.05101), Loshchilov & Hutter (2019)
- [Progress measures](https://arxiv.org/abs/2301.05217), Nanda et al. (2023)
- [Beyond Euclidean norm](https://arxiv.org/abs/2506.05718), Tikeng Notsawo, Dumas & Rabusseau (2025)
