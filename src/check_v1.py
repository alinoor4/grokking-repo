"""Check that finished E1 runs agree with the committed v1 results; exit 1 on a mismatch.

    python src/check_v1.py

v1 covers 8 runs: seed 0 at wd 0, 0.1, 1 and 3 (results/v1/sweep_wd_all.json) and seeds 0-2 at wd 0
and 1 (results/v1/weight_norm_results.json).

A run passes if t_train99, t_val50, t_val90 and t_val99 (first logged step with accuracy >= 0.99,
0.5, 0.9, 0.99; None if never) are each within 100 steps (one eval) of v1's, with None matching
None, and -- where v1 reaches train_acc >= 0.99 -- the accuracies at the last logged step are
within 0.01 of v1's (non-converged runs like e1_wd3_s0 bounce noisily, so that clause is skipped).

Why not exact equality: on the machine used for this study, the original v1 code (commit a5e8da6)
reproduces the v1 files exactly until about step 1400 and then drifts, because float32 rounding
differs between CPUs and kernel paths and training amplifies it (mostly in the dips after
generalization). The unified training loop is bit-identical to the original on the same machine,
and runs are deterministic across processes. The first step where an accuracy differs from v1 is
printed as information. Missing runs are reported but do not fail the check, so it also works on
partial results.
"""
import collections
import json
import sys
from pathlib import Path

import specs

REPO = Path(__file__).resolve().parents[1]
V1, RUNS = REPO / "results" / "v1", REPO / "results" / "runs" / "e1"
EVENTS = (("t_train99", "train_acc", 0.99), ("t_val50", "val_acc", 0.5),
          ("t_val90", "val_acc", 0.9), ("t_val99", "val_acc", 0.99))
TOL_STEPS, TOL_ACC = 100, 0.01


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def first_reaching(h, key, threshold):
    return next((s for s, v in zip(h["step"], h[key]) if v >= threshold), None)


def compare(run_id, ref_name, new, ref):
    """Print one line and return True if the run's event times and final accuracies agree with v1."""
    if new["step"] != ref["step"]:
        print(f"FAIL {run_id} vs {ref_name}: logged steps differ")
        return False
    bad, times = [], []
    for name, key, threshold in EVENTS:
        a, b = first_reaching(ref, key, threshold), first_reaching(new, key, threshold)
        times.append(f"{name} {a}/{b}")
        if (a is None) != (b is None) or (a is not None and abs(a - b) > TOL_STEPS):
            bad.append(name)
    v1_converged = first_reaching(ref, "train_acc", 0.99) is not None
    final = {k: abs(new[k][-1] - ref[k][-1]) for k in ("train_acc", "val_acc")}
    if v1_converged:
        bad += [f"final {k}" for k, d in final.items() if d > TOL_ACC]
    first_diff = next((s for i, s in enumerate(new["step"])
                       if new["train_acc"][i] != ref["train_acc"][i] or new["val_acc"][i] != ref["val_acc"][i]), None)
    skip_note = "" if v1_converged else " (skipped: v1 never reached train 0.99)"
    print(f"{'FAIL' if bad else 'PASS'} {run_id} vs {ref_name}: " + (f"mismatch in {bad} | " if bad else "")
          + "v1/new " + ", ".join(times)
          + f" | final acc diff train {final['train_acc']:.4f} val {final['val_acc']:.4f}{skip_note}"
          + f" | first accuracy difference at step {first_diff}")
    return not bad


def main():
    run_id = {(r["config"]["weight_decay"], r["config"]["seed"]): r["run_id"] for r in specs.e1()}
    sweep, wnorm = load(V1 / "sweep_wd_all.json"), load(V1 / "weight_norm_results.json")
    checks = [(run_id[wd, 0], f"sweep_wd_all['{wd}']", sweep[str(wd)]) for wd in (0.0, 0.1, 1.0, 3.0)]
    checks += [(run_id[wd, s], f"weight_norm_results['wd_{wd}_seed_{s}']", wnorm[f"wd_{wd}_seed_{s}"])
               for wd in (0.0, 1.0) for s in range(3)]

    status = {}  # run_id -> pass | fail | missing; a run covered by both v1 files must pass both
    for rid, ref_name, ref in checks:
        path = RUNS / f"{rid}.json"
        if not path.exists():
            status.setdefault(rid, "missing")
            print(f"MISSING {rid} (vs {ref_name})")
            continue
        ok = compare(rid, ref_name, load(path)["result"]["history"], ref)
        status[rid] = "pass" if ok and status.get(rid) != "fail" else "fail"
    n = collections.Counter(status.values())
    print(f"{len(status)} runs covered by v1: {n['pass']} passed, {n['fail']} failed, {n['missing']} missing")
    sys.exit(1 if n["fail"] else 0)


if __name__ == "__main__":
    main()
