"""Resumable, parallel runner for the grokking study (experiments E1-E4, see specs.py).

    python src/run_grid.py --dry-run --workers 3     # what is left, and an upper-bound ETA
    python src/run_grid.py --max-tier 3 --workers 3  # run; the same command resumes after Ctrl+C
    python src/run_grid.py --status                  # finished vs planned
    python src/run_grid.py --bench                   # pick --workers

Every run writes results/runs/<exp>/<run_id>.json atomically. A run whose file is finished and
has exactly the planned config is skipped; a different config raises (nothing is overwritten).
CPU only, one thread per training process: v1 ran that way, and other thread counts can change
float summation order, which would break exact reproduction.
"""
import argparse
import collections
import json
import multiprocessing
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

import grok
import specs

REPO = Path(__file__).resolve().parents[1]


def _utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _hms(seconds):
    s = int(seconds)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def _git(*args):
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()


def git_info():
    return {"commit": _git("rev-parse", "HEAD"), "src_dirty": bool(_git("status", "--porcelain", "--", "src"))}


def _init_worker():
    torch.set_num_threads(1)


def _path(out_dir, spec):
    return Path(out_dir) / spec["exp"] / f"{spec['run_id']}.json"


def _finished_record(spec, out_dir):
    """The finished record for this spec, or None. Raises if a record exists with a different config."""
    path = _path(out_dir, spec)
    if not path.exists():
        return None
    rec = json.loads(path.read_text(encoding="utf-8"))
    if rec["config"] != spec["config"]:
        raise ValueError(f"{path} was produced with a different config; refusing to overwrite it.\n"
                         f"  on disk: {rec['config']}\n  planned: {spec['config']}")
    return rec if rec.get("status") == "finished" else None


def order(runs):
    """Tier first, then longest budget first (so a long run does not end up alone at the end)."""
    return sorted(runs, key=lambda r: (r["tier"], -r["config"]["steps"], r["run_id"]))


def run_one(spec, out_dir, git):
    """Train one spec and write its record atomically. Runs in a worker process."""
    started = _utc()
    result = grok.run_experiment(**spec["config"], verbose=False)
    rec = {"schema": 2, "run_id": spec["run_id"], "exp": spec["exp"], "tier": spec["tier"],
           "config": spec["config"], "status": "finished", "result": result,
           "env": {"python": platform.python_version(), "torch": torch.__version__,
                   "numpy": np.__version__, "platform": platform.platform(),
                   "processor": platform.processor(), "threads": torch.get_num_threads()},
           "git": git, "started_utc": started, "finished_utc": _utc()}
    path = _path(out_dir, spec)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(rec), encoding="utf-8")
    os.replace(tmp, path)
    return {"run_id": spec["run_id"], "steps_run": result["steps_run"], "seconds": result["seconds"],
            "val_acc": result["history"]["val_acc"][-1]}


def run_specs(runs, out_dir, workers=1, git=None):
    """Run every spec without a finished record; returns the summaries of the runs done now."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for tmp in out_dir.glob("*/*.json.tmp"):  # left by a run killed mid-write; that run is redone below
        tmp.unlink()
    runs = order(runs)
    todo = [r for r in runs if _finished_record(r, out_dir) is None]
    t0, n_done = time.time(), len(runs) - len(todo)
    steps_left = sum(r["config"]["steps"] for r in todo)
    steps_seen = secs_seen = 0
    results, failed = [], []

    def finish(spec, res):
        nonlocal n_done, steps_left, steps_seen, secs_seen
        if isinstance(res, (KeyboardInterrupt, BrokenProcessPool)):
            raise res
        if isinstance(res, Exception):  # keep the queue going; reported at the end
            failed.append(spec["run_id"])
            print(f"FAILED {spec['run_id']}: {res!r}", flush=True)
            return
        n_done += 1
        steps_left -= spec["config"]["steps"]
        steps_seen += res["steps_run"]
        secs_seen += res["seconds"]
        eta = steps_left * (secs_seen / steps_seen) / workers  # upper bound: early stopping shortens runs
        line = (f"[{n_done}/{len(runs)}] {res['run_id']} {res['steps_run']} steps in {res['seconds']:.0f} s "
                f"({1000 * res['seconds'] / res['steps_run']:.0f} ms/step) val={res['val_acc']:.3f} "
                f"| elapsed {_hms(time.time() - t0)} | left <= {_hms(eta)}")
        print(line, flush=True)
        with open(out_dir / "queue.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")
        results.append(res)

    if workers == 1:
        _init_worker()
        for spec in todo:
            try:
                res = run_one(spec, out_dir, git)
            except Exception as e:
                res = e
            finish(spec, res)
    else:
        ex = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_init_worker)
        try:
            futs = {ex.submit(run_one, spec, out_dir, git): spec for spec in todo}
            for fut in as_completed(futs):
                finish(futs[fut], fut.exception() or fut.result())
            ex.shutdown()
        except (KeyboardInterrupt, BrokenProcessPool):
            ex.shutdown(wait=False, cancel_futures=True)  # no `with`: its exit would wait for in-flight runs
            raise
    if failed:
        raise RuntimeError(f"{len(failed)} run(s) failed: {failed}")
    return results


def show_status(runs, out_dir):
    rows, cpu = collections.defaultdict(lambda: [0, 0]), 0.0
    for r in runs:
        rows[(r["exp"], r["tier"])][1] += 1
        rec = _finished_record(r, out_dir)
        if rec:
            rows[(r["exp"], r["tier"])][0] += 1
            cpu += rec["result"]["seconds"]
    for (exp, tier), (done, n) in sorted(rows.items()):
        print(f"{exp} tier {tier}: {done}/{n} finished")
    print(f"total: {sum(d for d, _ in rows.values())}/{len(runs)} finished, CPU time so far {_hms(cpu)}")


def show_dry_run(runs, out_dir, workers, ms_per_step):
    todo = [r for r in order(runs) if _finished_record(r, out_dir) is None]
    by_exp, by_tier = collections.defaultdict(lambda: [0, 0]), collections.defaultdict(lambda: [0, 0])
    for r in todo:
        for table, key in ((by_exp, (r["exp"], r["tier"])), (by_tier, r["tier"])):
            table[key][0] += 1
            table[key][1] += r["config"]["steps"]

    def eta(steps):
        return _hms(steps * ms_per_step / 1000 / workers)

    for (exp, tier), (n, steps) in sorted(by_exp.items()):
        print(f"{exp} tier {tier}: {n} runs to do, <= {steps:,} steps")
    cum = 0
    for tier, (n, steps) in sorted(by_tier.items()):
        cum += steps
        print(f"tier {tier}: <= {steps:,} steps, ETA <= {eta(steps)}; tiers up to {tier} together: ETA <= {eta(cum)}")
    print(f"TOTAL: {len(todo)} runs, <= {cum:,} steps, ETA <= {eta(cum)} "
          f"at {ms_per_step:g} ms/step on {workers} worker(s); early stopping will make it shorter")


def _bench_child(barrier, q):
    torch.set_num_threads(1)
    barrier.wait()  # spawn and the torch import are done in every child before any of them starts training
    r = grok.run_experiment(**{**specs.BASE, "steps": 300}, verbose=False)  # e1_wd1_s0 config, shortened
    q.put(1000 * r["seconds"] / r["steps_run"])  # seconds covers the training loop only


def bench(max_k=8):
    cores = os.cpu_count() or 1
    ctx = multiprocessing.get_context("spawn")
    print(f"bench: k processes at once, each 300 steps of the e1_wd1_s0 config ({cores} logical cores)")
    rows = []
    for k in range(1, min(cores, max_k) + 1):
        barrier, q = ctx.Barrier(k), ctx.Queue()
        procs = [ctx.Process(target=_bench_child, args=(barrier, q)) for _ in range(k)]
        for p in procs:
            p.start()
        ms = [q.get(timeout=600) for _ in range(k)]
        for p in procs:
            p.join()
        rows.append((k, sum(ms) / k, sum(1000 / m for m in ms)))
        print(f"  k={k}: {rows[-1][1]:5.1f} ms/step per process (slowest {max(ms):.1f}), "
              f"{rows[-1][2]:6.1f} steps/s in total", flush=True)
    usable = [r for r in rows if r[0] <= max(1, cores - 1)]
    best = max(r[2] for r in usable)
    k, ms, rate = next(r for r in usable if r[2] >= 0.95 * best)
    print(f"recommended: --workers {k} ({ms:.1f} ms/step per process, {rate:.1f} steps/s; "
          f"smallest k within 5% of the best throughput, at most {max(1, cores - 1)})")
    print("note: this is a burst of about 15 s; it cannot show sustained thermal or power-plan throttling, "
          "so treat ETAs from it as optimistic.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-tier", type=int, default=3)
    ap.add_argument("--exp", nargs="+", choices=["e1", "e2", "e3", "e4"])
    ap.add_argument("--only", nargs="+", metavar="RUN_ID", help="exactly these runs (ignores --max-tier/--exp)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=str(REPO / "results" / "runs"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--ms-per-step", type=float, default=45.0, help="for ETAs")
    ap.add_argument("--allow-dirty", action="store_true", help="run even with uncommitted changes in src/")
    args = ap.parse_args()

    if args.bench:
        return bench()
    everything = specs.all_runs()
    if args.only:
        unknown = set(args.only) - {r["run_id"] for r in everything}
        if unknown:
            ap.error(f"unknown run ids: {sorted(unknown)}")
        runs = [r for r in everything if r["run_id"] in args.only]
    else:
        runs = [r for r in everything if r["tier"] <= args.max_tier and (not args.exp or r["exp"] in args.exp)]
    if args.status:
        return show_status(runs, args.out)
    if args.dry_run:
        return show_dry_run(runs, args.out, args.workers, args.ms_per_step)

    info = git_info()
    if info["src_dirty"] and not args.allow_dirty:
        sys.exit("Refusing to start: uncommitted changes in src/, so records would not point to the code that "
                 "produced them. Commit them (or pass --allow-dirty).\n" + _git("status", "--porcelain", "--", "src"))
    try:
        run_specs(runs, args.out, args.workers, info)
    except (KeyboardInterrupt, BrokenProcessPool):
        sys.exit("\nStopped. Finished runs are saved; rerun the same command to resume.")


if __name__ == "__main__":
    main()
