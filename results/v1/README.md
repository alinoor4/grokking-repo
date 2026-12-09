# v1 results

These four files were produced by `src/sweep_wd.py` and `src/weight_norm_experiment.py`
(both since deleted) at commit a5e8da6. They are kept byte-identical to that commit and
are reproduced by experiment E1 (`results/runs/e1/`); `src/check_v1.py` compares them
run by run.

- `sweep_wd_all.json`, `weight_decay_sweep.png`: wd in {0, 0.1, 1, 3}, seed 0, 6000 steps.
- `weight_norm_results.json`, `weight_norm_mechanism.png`: wd in {0, 1}, seeds 0-2, 6000 steps, total weight norm.
