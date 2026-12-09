import json
from pathlib import Path

import pytest

from grok import run_experiment

V1 = json.loads((Path(__file__).resolve().parents[1] / "results/v1/weight_norm_results.json")
                .read_text(encoding="utf-8"))
E1 = dict(op="div", p=97, train_frac=0.5, d_model=64, n_layers=2, n_heads=4, batch_size=512,
          lr=1e-3, eval_every=100, steps=301, verbose=False)


@pytest.mark.slow
@pytest.mark.parametrize("wd, seed", [(1.0, 0), (0.0, 1)])
def test_matches_v1(wd, seed):
    """The first 301 steps of an E1 run must equal v1's run (the schedule does not depend on the budget)."""
    h = run_experiment(weight_decay=wd, seed=seed, **E1)["history"]
    ref = V1[f"wd_{wd}_seed_{seed}"]
    assert h["step"] == ref["step"][:4] == [0, 100, 200, 300]
    assert h["train_acc"] == ref["train_acc"][:4]
    assert h["val_acc"] == ref["val_acc"][:4]
    assert h["weight_norm"] == pytest.approx(ref["weight_norm"][:4], abs=1e-4)
