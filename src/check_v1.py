"""Check that finished E1 runs reproduce the committed v1 results; exit 1 on any mismatch.

    python src/check_v1.py

v1 covers 8 runs: seed 0 at wd 0, 0.1, 1 and 3 (results/v1/sweep_wd_all.json, which has losses) and
seeds 0-2 at wd 0 and 1 (results/v1/weight_norm_results.json, which has the total weight norm).
Accuracies must be equal at every logged step; losses within 1e-6; weight norm within 1e-4.
Missing runs are reported but do not fail the check, so it also works on partial results.
"""
import collections
import json
import sys
from pathlib import Path

import specs

REPO = Path(__file__).resolve().parents[1]
V1, RUNS = REPO / "results" / "v1", REPO / "results" / "runs" / "e1"
ACC = {"train_acc": 0.0, "val_acc": 0.0}  # allowed max |difference|: zero, i.e. exactly equal


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def first_reaching(h, key, threshold=0.99):
    return next((s for s, v in zip(h["step"], h[key]) if v >= threshold), None)


def compare(run_id, ref_name, new, ref, tol):
    """Print one line and return True if the run's history matches the v1 history within tol."""
    if new["step"] != ref["step"]:
        print(f"FAIL {run_id} vs {ref_name}: logged steps differ")
        return False
    diff = {k: max(abs(a - b) for a, b in zip(new[k], ref[k])) for k in tol}
    ok = all(diff[k] <= tol[k] for k in tol)
    t = [f"{name} {first_reaching(ref, k)}/{first_reaching(new, k)}"
         for name, k in (("t_train99", "train_acc"), ("t_val99", "val_acc"))]
    print(f"{'PASS' if ok else 'FAIL'} {run_id} vs {ref_name}: max|diff| "
          + ", ".join(f"{k} {v:.2g}" for k, v in diff.items()) + " | v1/new " + ", ".join(t))
    return ok


def main():
    run_id = {(r["config"]["weight_decay"], r["config"]["seed"]): r["run_id"] for r in specs.e1()}
    sweep, wnorm = load(V1 / "sweep_wd_all.json"), load(V1 / "weight_norm_results.json")
    checks = [(run_id[wd, 0], f"sweep_wd_all['{wd}']", sweep[str(wd)], {**ACC, "train_loss": 1e-6, "val_loss": 1e-6})
              for wd in (0.0, 0.1, 1.0, 3.0)]
    checks += [(run_id[wd, s], f"weight_norm_results['wd_{wd}_seed_{s}']", wnorm[f"wd_{wd}_seed_{s}"],
                {**ACC, "weight_norm": 1e-4}) for wd in (0.0, 1.0) for s in range(3)]

    status = {}  # run_id -> pass | fail | missing; a run covered by both v1 files must pass both
    for rid, ref_name, ref, tol in checks:
        path = RUNS / f"{rid}.json"
        if not path.exists():
            status.setdefault(rid, "missing")
            print(f"MISSING {rid} (vs {ref_name})")
            continue
        ok = compare(rid, ref_name, load(path)["result"]["history"], ref, tol)
        status[rid] = "pass" if ok and status.get(rid) != "fail" else "fail"
    n = collections.Counter(status.values())
    print(f"{len(status)} runs covered by v1: {n['pass']} passed, {n['fail']} failed, {n['missing']} missing")
    sys.exit(1 if n["fail"] else 0)


if __name__ == "__main__":
    main()
