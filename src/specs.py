"""Experiment grid for the study. Each run is one config and one seed."""
BASE = dict(op="div", p=97, train_frac=0.5, d_model=64, n_layers=2, n_heads=4,
            batch_size=512, lr=1e-3, weight_decay=1.0, steps=6000, eval_every=100,
            norm_alpha=None, early_stop_patience=None, seed=0)


def _g(x):
    return f"{x:g}"  # 0.0 -> '0', 1.0 -> '1', 0.0005 -> '0.0005'


def _run(exp, run_id, tier, **overrides):
    unknown = set(overrides) - set(BASE)
    if unknown:
        raise KeyError(f"unknown config keys {sorted(unknown)}")
    return {"exp": exp, "run_id": run_id, "tier": tier, "config": {**BASE, **overrides}}


def e1():  # multi-seed weight-decay sweep, fixed 6000-step budget (contains every v1 run)
    runs = [_run("e1", f"e1_wd{_g(wd)}_s{s}", 1, weight_decay=wd, seed=s)
            for wd in (0.0, 0.1, 0.3, 1.0, 3.0) for s in range(5)]
    runs += [_run("e1", f"e1_wd{_g(wd)}_s{s}", 2, weight_decay=wd, seed=s)
             for wd in (0.0, 1.0) for s in range(5, 10)]
    return runs


def e2():  # long budgets with early stopping: does weaker decay generalize later?
    runs = [_run("e2", f"e2_wd{_g(wd)}_s{s}", 1, weight_decay=wd, seed=s, steps=budget, early_stop_patience=5)
            for wd, budget in ((0.1, 40_000), (0.3, 20_000)) for s in range(3)]
    runs += [_run("e2", f"e2_wd0_s{s}", 3, weight_decay=0.0, seed=s, steps=30_000, early_stop_patience=5)
             for s in range(3)]
    return runs


ALPHAS = (1.0, 0.7, 0.5, 0.42, 0.35, 0.25, 0.15)


def e3():  # causal test: no weight decay, total norm pinned at alpha x its initial value
    return [_run("e3", f"e3_a{_g(a)}_s{s}", 1 if s < 3 else 2, weight_decay=0.0, norm_alpha=a, seed=s)
            for a in ALPHAS for s in range(5)]


E4_PAIRS = ((5e-4, 0.5), (5e-4, 1.0), (1e-3, 0.5), (5e-4, 2.0), (2e-3, 0.5), (1e-3, 2.0), (2e-3, 1.0))


def e4():  # timescale: does lr*wd set the time to generalize? (lr=1e-3, wd=1 comes from E1)
    return [_run("e4", f"e4_lr{_g(lr)}_wd{_g(wd)}_s{s}", 3, lr=lr, weight_decay=wd, seed=s,
                 steps=16_000, early_stop_patience=5)
            for lr, wd in E4_PAIRS for s in range(3)]


def all_runs():
    runs = e1() + e2() + e3() + e4()
    ids = [r["run_id"] for r in runs]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate run_id")
    return runs
