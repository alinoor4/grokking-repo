"""
Weight decay sweep for the grokking experiment.
Reuses grok.run_experiment (unmodified) across several weight_decay values,
on the same task (div mod 97, 50% train split) so the curves are directly
comparable.
"""
import json
import time
from grok import run_experiment

WD_VALUES = [0.0, 0.1, 1.0, 3.0]
STEPS = 6000
COMMON = dict(
    op="div", p=97, train_frac=0.5,
    optimizer_name="adamw", lr=1e-3, batch_size=512,
    dropout=0.0, seed=0, eval_every=100,
    d_model=64, n_layers=2, n_heads=4,
)

results = {}
for wd in WD_VALUES:
    print(f"\n=== weight_decay = {wd} ===")
    t0 = time.time()
    history = run_experiment(
        steps=STEPS,
        weight_decay=wd,
        log_path=f"sweep_wd_{wd}.json",
        **COMMON,
    )
    print(f"  done in {time.time()-t0:.1f}s")
    results[str(wd)] = history

with open("sweep_wd_all.json", "w") as f:
    json.dump(results, f)

print("\nSweep complete.")
