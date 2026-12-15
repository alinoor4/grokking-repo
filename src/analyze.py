"""Analysis of the study: reads every finished run record and writes results/summary.json.

    python src/analyze.py

Works with partial results. A time metric is the first logged step at which an accuracy reaches a
threshold; None means "never within the budget" (censored) and is never averaged away. The output has
sorted keys and indent 2; steps are integers, accuracies have 4 decimals, norms 2, slopes and ratios 3,
and NaN becomes null.

Deduplication (a config key is (lr, weight decay, alpha)):
  rule A, per-run analyses: per (config key, seed) keep the run with the largest budget;
  rule B, per-config times: per config key use only the runs of the experiment with the largest
  budget for that key.
"""
import itertools
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

import specs
from check_v1 import first_reaching

REPO = Path(__file__).resolve().parents[1]
GROUPS = ("embedding", "positional", "layernorm", "attention", "mlp", "head")
MECH_STEPS = (500, 1000, 1500, 2000, 3000, 5999)
THRESHOLDS = (("t_train99", "train_acc", 0.99), ("t_train90", "train_acc", 0.9), ("t_val50", "val_acc", 0.5),
              ("t_val90", "val_acc", 0.9), ("t_val99", "val_acc", 0.99))
PLANNED = Counter((r["exp"], (r["config"]["lr"], r["config"]["weight_decay"], r["config"]["norm_alpha"]))
                  for r in specs.all_runs())


# --- loading and per-run metrics ------------------------------------------------------------------

def load_records(runs_dir):
    """Finished records under runs_dir; a record that is not a planned run, or has another config, raises."""
    planned = {r["run_id"]: r for r in specs.all_runs()}
    recs = []
    for path in sorted(Path(runs_dir).glob("*/*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        spec = planned.get(rec["run_id"])
        if spec is None or rec["config"] != spec["config"]:
            raise ValueError(f"{path} is not a planned run, or its config differs from specs.py")
        if rec.get("status") == "finished":
            recs.append(rec)
    return recs


def norms_at(h, i):
    return {"total": h["weight_norm"][i], **{g: v[i] for g, v in h["group_norms"].items()}}


def run_metrics(rec):
    cfg, res = rec["config"], rec["result"]
    h, emb0 = res["history"], res["init"]["group_norms"]["embedding"]
    t = {name: first_reaching(h, key, thr) for name, key, thr in THRESHOLDS}
    at = lambda step: None if step is None else norms_at(h, h["step"].index(step))
    idx = {s: i for i, s in enumerate(h["step"])}
    t99, v99 = t["t_train99"], t["t_val99"]
    return {
        "run_id": rec["run_id"], "exp": rec["exp"], "tier": rec["tier"], "seed": cfg["seed"],
        "budget": cfg["steps"], "lr": cfg["lr"], "wd": cfg["weight_decay"], "alpha": cfg["norm_alpha"],
        "target_norm": res["target_norm"], "steps_run": res["steps_run"], "stopped_early": res["stopped_early"],
        "seconds": res["seconds"], **t,
        "final_train_acc": h["train_acc"][-1], "final_val_acc": h["val_acc"][-1], "final_norms": norms_at(h, -1),
        "norms_at_train99": at(t99), "norms_at_val50": at(t["t_val50"]), "norms_at_val99": at(v99),
        "delay_steps": None if t99 is None or v99 is None else v99 - t99,
        "delay_ratio": None if not t99 or v99 is None else v99 / t99,
        # embedding norm relative to what AdamW's decoupled decay alone would leave of its initial norm
        "embedding_ratio": {str(s): h["group_norms"]["embedding"][idx[s]] / (emb0 * h["decay_factor"][idx[s]])
                            for s in MECH_STEPS if s in idx},
        "decay_factor": {str(s): h["decay_factor"][idx[s]] for s in MECH_STEPS if s in idx},
        "head_norm": {str(s): h["group_norms"]["head"][idx[s]] for s in (0, 5999) if s in idx},
    }


def ckey(m):
    return (m["lr"], m["wd"], m["alpha"])


def label(key):
    lr, wd, alpha = key
    return f"alpha={alpha:g}" if alpha is not None else f"lr={lr:g},wd={wd:g}"


def check_consistency(recs):
    """Same config key and seed in two experiments must give identical accuracies at every shared logged step."""
    by = defaultdict(list)
    for r in recs:
        c = r["config"]
        by[(c["lr"], c["weight_decay"], c["norm_alpha"], c["seed"])].append(r)
    for a, b in (p for rs in by.values() for p in itertools.combinations(rs, 2)):
        ha, hb = a["result"]["history"], b["result"]["history"]
        ia = {s: i for i, s in enumerate(ha["step"])}
        for j, s in enumerate(hb["step"]):
            if s in ia and any(ha[k][ia[s]] != hb[k][j] for k in ("train_acc", "val_acc")):
                raise ValueError(f"{a['run_id']} and {b['run_id']} (same config and seed) differ at logged step {s}")


# --- deduplication ----------------------------------------------------------------------------------

def rule_a(ms):
    """Per (config key, seed): the run with the largest budget."""
    best = {}
    for m in sorted(ms, key=lambda m: m["run_id"]):
        k = (ckey(m), m["seed"])
        if k not in best or m["budget"] > best[k]["budget"]:
            best[k] = m
    return list(best.values())


def rule_b(ms):
    """Per config key: only the runs of the experiment with the largest budget for that key."""
    by = defaultdict(list)
    for m in ms:
        by[ckey(m)].append(m)
    out = {}
    for key, runs in by.items():
        top = max((m["budget"], m["exp"]) for m in runs)
        out[key] = [m for m in runs if (m["budget"], m["exp"]) == top]
    return out


# --- statistics -------------------------------------------------------------------------------------

def t_interval(xs):
    """(mean, low, high) of a two-sided 95% t-interval; low and high are None for fewer than 2 values."""
    n, m = len(xs), float(np.mean(xs))
    if n < 2:
        return m, None, None
    half = stats.t.ppf(0.975, n - 1) * np.std(xs, ddof=1) / math.sqrt(n)
    return m, m - half, m + half


def agg_censored(values, budget):
    """One number per run, None = never reached within the budget."""
    n, got = len(values), sorted(v for v in values if v is not None)
    out = {"n": n, "k": len(got), "budget": budget}
    if len(got) == n >= 2:
        m, lo, hi = t_interval(got)
        out.update(mean=m, ci95=[lo, hi], median=float(np.median(got)), min=got[0], max=got[-1])
    elif n / 2 < len(got) < n:  # the runs that never reached it exceed everything that did, so the median is known
        out["median"] = float(np.median(got + [math.inf] * (n - len(got))))
    return out


def agg_plain(xs):
    if not xs:
        return {"n": 0}
    m, lo, hi = t_interval(xs)
    return {"n": len(xs), "mean": m, "ci95": [lo, hi], "min": min(xs), "max": max(xs)}


def stat_block(xs):
    return agg_plain(xs)


def mean_or_none(xs):
    return float(np.mean(xs)) if xs else None


# --- sections of the summary ---------------------------------------------------------------------------

def coverage(recs):
    planned = Counter((r["exp"], r["tier"]) for r in specs.all_runs())
    done = Counter((r["exp"], r["tier"]) for r in recs)
    return {"by_experiment_tier": {f"{e}/tier{t}": {"planned": n, "finished": done[(e, t)]}
                                   for (e, t), n in planned.items()},
            "planned": sum(planned.values()), "finished": len(recs),
            "cpu_hours": sum(r["result"]["seconds"] for r in recs) / 3600}


def provenance(recs):
    def uniq(f):
        return sorted({f(r) for r in recs}, key=str)
    return {"commits": uniq(lambda r: (r["git"] or {}).get("commit")),
            "src_dirty": uniq(lambda r: (r["git"] or {}).get("src_dirty")),
            **{k: uniq(lambda r, k=k: r["env"][k]) for k in ("python", "torch", "numpy", "platform", "processor", "threads")}}


def init_norms(recs):
    """Initial (pre-projection) total and per-group norms deduplicated by seed, plus embedding's squared-norm share."""
    by_seed = {}
    for r in sorted(recs, key=lambda r: r["run_id"]):
        by_seed.setdefault(r["config"]["seed"], r["result"]["init"])
    inits = [by_seed[s] for s in sorted(by_seed)]
    norms = {"total": stat_block([x["weight_norm"] for x in inits]),
             **{g: stat_block([x["group_norms"][g] for x in inits]) for g in GROUPS}}
    sq_ratio = stat_block([(x["group_norms"]["embedding"] / x["weight_norm"]) ** 2 for x in inits])
    return {"n_seeds": len(inits), "norms": norms, "embedding_sq_ratio": sq_ratio}


def aggregates(ms):
    groups = defaultdict(list)
    for m in ms:
        groups[(m["exp"], ckey(m))].append(m)
    out = defaultdict(dict)
    for (exp, key), runs in groups.items():
        budget = runs[0]["budget"]
        out[exp][label(key)] = {
            "n": len(runs), "n_planned": PLANNED[(exp, key)], "budget": budget,
            **{k: agg_censored([r[k] for r in runs], budget)
               for k in ("t_train99", "t_val50", "t_val90", "t_val99", "delay_ratio")},
            **{k: agg_plain([r[k] for r in runs]) for k in ("final_train_acc", "final_val_acc")}}
    return out


def e3_table(ms):
    groups = defaultdict(list)
    for m in ms:
        if m["exp"] == "e3":
            groups[ckey(m)].append(m)
    return {label(key): {
        "n": len(runs), "n_planned": PLANNED[("e3", key)], "pinned_norm": float(np.mean([r["target_norm"] for r in runs])),
        "final_val_acc": agg_plain([r["final_val_acc"] for r in runs]),
        "final_train_acc": agg_plain([r["final_train_acc"] for r in runs]),
        "n_val_ge_90": sum(r["final_val_acc"] >= 0.9 for r in runs),
        "n_train_ge_99": sum(r["final_train_acc"] >= 0.99 for r in runs),
        "t_train99": agg_censored([r["t_train99"] for r in runs], runs[0]["budget"]),
        "t_val50": agg_censored([r["t_val50"] for r in runs], runs[0]["budget"])}
        for key, runs in groups.items()}


def mechanics(ms):
    """E1 runs with weight decay, mean over seeds."""
    out = {}
    e1 = [m for m in ms if m["exp"] == "e1" and m["wd"] > 0]
    for wd in {m["wd"] for m in e1}:
        runs = [m for m in e1 if m["wd"] == wd]
        at = lambda name: [r[name]["total"] for r in runs if r[name]]
        out[f"wd={wd:g}"] = {
            "n": len(runs),
            "decay_factor": {s: mean_or_none([r["decay_factor"][s] for r in runs if s in r["decay_factor"]])
                             for s in map(str, MECH_STEPS)},
            "embedding_ratio": {s: mean_or_none([r["embedding_ratio"][s] for r in runs if s in r["embedding_ratio"]])
                                for s in map(str, MECH_STEPS)},
            "head_norm": {s: mean_or_none([r["head_norm"][s] for r in runs if s in r["head_norm"]]) for s in ("0", "5999")},
            "total_norm_at_train99": {"k": len(at("norms_at_train99")), "mean": mean_or_none(at("norms_at_train99"))},
            "total_norm_at_val50": {"k": len(at("norms_at_val50")), "mean": mean_or_none(at("norms_at_val50"))}}
    return out


def norm_at_generalization(ms):
    """Decay runs with lr = 1e-3 that reach val >= 0.5 (rule A): norms at t_val50, per wd and pooled."""
    pool = [m for m in rule_a(ms) if m["wd"] > 0 and m["alpha"] is None and m["lr"] == 1e-3 and m["norms_at_val50"]]
    block = lambda runs: {"n": len(runs), "norms": {g: stat_block([r["norms_at_val50"][g] for r in runs])
                                                    for g in ("total",) + GROUPS}}
    return {"pooled": block(pool), **{f"wd={wd:g}": block([r for r in pool if r["wd"] == wd])
                                      for wd in {r["wd"] for r in pool}}}


def bootstrap_slope_ci(per_config, n_boot=2000):
    """95% percentile interval of the slope when whole configs are resampled."""
    rng, slopes = np.random.default_rng(0), []
    for _ in range(n_boot):
        pts = [p for i in rng.integers(0, len(per_config), len(per_config)) for p in per_config[i]]
        x, y = zip(*pts)
        if len(set(x)) > 1:
            slopes.append(np.polyfit(x, y, 1)[0])
    return [float(v) for v in np.percentile(slopes, [2.5, 97.5])] if slopes else None


def pair_ratio(a, b):
    """Larger over smaller mean t_val99 of two configs. exact=False: a config with runs that never reached
    val 0.99 only has a lower bound on its mean, used only when that bound already exceeds the other mean."""
    if a["n"] < a["n_planned"] or b["n"] < b["n_planned"]:
        return None
    if a["mean_t_val99"] is not None and b["mean_t_val99"] is not None:
        return {"ratio": max(a["mean_t_val99"], b["mean_t_val99"]) / min(a["mean_t_val99"], b["mean_t_val99"]), "exact": True}
    for c, other in ((a, b), (b, a)):
        if c["mean_t_val99"] is None and other["mean_t_val99"] is not None \
                and c["mean_t_val99_lower_bound"] >= other["mean_t_val99"]:
            return {"ratio": c["mean_t_val99_lower_bound"] / other["mean_t_val99"], "exact": False}
    return None


def timescale(ms):
    """Does lr * wd set the time to generalize? OLS of ln t_val99 on ln(1 / (lr * wd)), rule B, one point per run."""
    entries, points = [], {}
    for key, runs in rule_b([m for m in ms if m["wd"] > 0 and m["alpha"] is None]).items():
        exp, budget, n = runs[0]["exp"], runs[0]["budget"], len(runs)
        t = [r["t_val99"] for r in runs]
        k, planned = sum(x is not None for x in t), PLANNED[(runs[0]["exp"], key)]
        e = {"config": label(key), "lr": key[0], "wd": key[1], "lr_wd": round(key[0] * key[1], 12),
             "experiment": exp, "n": n, "n_planned": planned, "k_reached": k, "budget": budget,
             "mean_t_val99": float(np.mean(t)) if k == n else None,
             "mean_t_val99_lower_bound": float(np.mean([budget if x is None else x for x in t])),
             "included": n == planned and k == n}
        e["reason"] = None if e["included"] else (f"incomplete: {n} of {planned} runs finished" if n < planned else
                                                  f"only {k} of {n} runs reached val 0.99 within {budget} steps")
        entries.append(e)
        if e["included"]:
            points[e["config"]] = [(-math.log(key[0] * key[1]), math.log(x)) for x in t]
    entries.sort(key=lambda e: (e["lr"], e["wd"]))
    pts = [p for c in sorted(points) for p in points[c]]
    fit = None
    if len(pts) >= 3 and len({x for x, _ in pts}) >= 2:
        r = stats.linregress(*zip(*pts))
        half = stats.t.ppf(0.975, len(pts) - 2) * r.stderr
        fit = {"n_points": len(pts), "n_configs": len(points), "intercept": r.intercept,
               "slope": {"estimate": r.slope, "ci95_t": [r.slope - half, r.slope + half],
                         "ci95_bootstrap": bootstrap_slope_ci([points[c] for c in sorted(points)])}}
    same = []
    for lw in sorted({e["lr_wd"] for e in entries}):
        es = [e for e in entries if e["lr_wd"] == lw]
        if len(es) >= 2:
            small = [e for e in es if e["wd"] <= 1]
            same.append({"lr_wd": lw, "configs": [{k: e[k] for k in ("config", "wd", "n", "k_reached", "mean_t_val99")}
                                                  for e in es],
                         "ratio_wd_le_1": pair_ratio(*small) if len(small) == 2 else None})
    return {"configs": entries, "fit": fit, "same_lr_wd": same}


# --- pre-registered predictions ---------------------------------------------------------------------------

def ids(exp, **cfg):
    return [r["run_id"] for r in specs.all_runs()
            if r["exp"] == exp and all(r["config"][k] == v for k, v in cfg.items())]


def count(m, f):
    return sum(1 for r in m if f(r))


def median_inf(vals):
    """Median where None (never reached) counts as +infinity."""
    return float(np.median([math.inf if v is None else v for v in vals]))


def p1(m, ts):
    n_fast = count(m, lambda r: r["t_train99"] is not None and r["t_train99"] <= 1500)
    return (count(m, lambda r: r["t_val50"] is not None) == 0 and n_fast == len(m),
            {"n": len(m), "n_reached_val50": count(m, lambda r: r["t_val50"] is not None), "n_train99_by_1500": n_fast})


def p2(m, ts):
    t = [r["t_val99"] for r in m]
    n_ok = count(m, lambda r: r["t_val99"] is not None)
    mean = float(np.mean(t)) if n_ok == len(m) else None
    max_ratio = max((r["delay_ratio"] for r in m if r["delay_ratio"] is not None), default=None)
    ok = mean is not None and 1400 <= mean <= 2600 and all(r["delay_ratio"] is not None and r["delay_ratio"] <= 2 for r in m)
    return ok, {"n": len(m), "n_reached_val99": n_ok, "mean_t_val99": mean, "max_delay_ratio": max_ratio}


def p3(m, ts):
    n = count(m, lambda r: r["t_train90"] is not None)
    return n == 0, {"n": len(m), "n_reached_train90": n}


def p4(m, ts):
    n = count(m, lambda r: r["t_val50"] is not None)
    return n == 0, {"n": len(m), "n_reached_val50": n}


def p5(m, ts):
    n = count(m, lambda r: r["t_val99"] is not None)
    return n <= 2, {"n": len(m), "n_reached_val99": n}


def p6(m, ts):
    n = count(m, lambda r: r["t_val99"] is not None)
    return n == len(m), {"n": len(m), "n_reached_val99": n}


def p7(m, ts):
    med = {}
    for name, exp, wd in (("wd0.1", "e2", 0.1), ("wd0.3", "e2", 0.3), ("wd1", "e1", 1.0)):
        med[name] = median_inf([r["delay_ratio"] for r in m if r["exp"] == exp and r["wd"] == wd])
    measured = {"median_delay_ratio": med}
    if (med["wd0.1"] == med["wd0.3"] == math.inf) or (med["wd0.3"] == med["wd1"] == math.inf):
        return None, {**measured, "note": "two medians are both censored, so their order is unknown"}
    return med["wd0.1"] > med["wd0.3"] > med["wd1"] and med["wd0.1"] >= 10, measured


def p8(m, ts):
    n = count(m, lambda r: r["t_val50"] is not None)
    return n == 0, {"n": len(m), "n_reached_val50": n}


def p9(m, ts):
    reached = [r for r in rule_a(m) if r["t_val50"] is not None]
    if not reached:
        return None, {"n_runs": len(rule_a(m)), "note": "no run reached val 0.5"}
    totals = [r["norms_at_val50"]["total"] for r in reached]
    return all(30 <= x <= 40 for x in totals), {"n_runs": len(rule_a(m)), "n_reached_val50": len(reached),
                                                "min_norm": min(totals), "max_norm": max(totals)}


def p10(m, ts):
    return all(r["final_val_acc"] < 0.1 for r in m), {"n": len(m), "max_final_val_acc": max(r["final_val_acc"] for r in m)}


def p11(m, ts):
    return all(r["final_val_acc"] < 0.5 for r in m), {"n": len(m), "max_final_val_acc": max(r["final_val_acc"] for r in m)}


def p12(m, ts):
    n = {f"{a:g}": count(m, lambda r: r["alpha"] == a and r["final_val_acc"] >= 0.9) for a in (0.35, 0.25)}
    return all(v >= 4 for v in n.values()), {"n_val_ge_90_by_alpha": n}


def p13(m, ts):
    reached = [r for r in m if r["t_val50"] is not None]
    late = [r for r in reached if r["t_train99"] is not None and r["t_val50"] > r["t_train99"]]
    if not reached:
        return None, {"n": len(m), "note": "no run reached val 0.5"}
    return not late, {"n": len(m), "n_reached_val50": len(reached), "n_val50_after_train99": len(late)}


def p14(m, ts):
    n = count(m, lambda r: r["final_train_acc"] < 0.99)
    return n >= 3, {"n": len(m), "n_final_train_below_99": n}


def p15(m, ts):
    fit = ts["fit"] if ts else None
    if fit is None:
        return None, {"note": "no fit possible"}
    return 0.8 <= fit["slope"]["estimate"] <= 1.2, {"slope": fit["slope"], "n_configs": fit["n_configs"]}


def p16(m, ts):
    pairs = {g["lr_wd"]: g["ratio_wd_le_1"] for g in (ts["same_lr_wd"] if ts else []) if g["ratio_wd_le_1"]}
    measured = {"ratios": {f"{k:g}": v for k, v in pairs.items()}}
    if any(v["ratio"] > 1.5 for v in pairs.values()):  # a lower bound above 1.5 already settles it
        return False, measured
    n_pairs = sum(1 for g in (ts["same_lr_wd"] if ts else []) if len([c for c in g["configs"] if c["wd"] <= 1]) == 2)
    if not pairs or len(pairs) < n_pairs or not all(v["exact"] for v in pairs.values()):
        return None, {**measured, "note": "a pair is undetermined (a config never reached val 0.99)"}
    return True, measured


E1 = {wd: ids("e1", weight_decay=wd) for wd in (0.0, 0.1, 0.3, 1.0, 3.0)}
E2 = {wd: ids("e2", weight_decay=wd) for wd in (0.0, 0.1, 0.3)}
E3 = {a: ids("e3", norm_alpha=a) for a in specs.ALPHAS}
DECAY = [r["run_id"] for r in specs.all_runs() if r["config"]["weight_decay"] > 0 and r["config"]["norm_alpha"] is None]
PREDICTIONS = {
    "P1": (E1[0.0], p1), "P2": (E1[1.0], p2), "P3": (E1[3.0], p3), "P4": (E1[0.1], p4), "P5": (E1[0.3], p5),
    "P6": (E2[0.1] + E2[0.3], p6), "P7": (E2[0.1] + E2[0.3] + E1[1.0], p7), "P8": (E2[0.0], p8),
    "P9": (E1[0.1] + E1[0.3] + E1[1.0] + E2[0.1] + E2[0.3], p9),
    "P10": (E3[1.0] + E3[0.7], p10), "P11": (E3[0.5], p11), "P12": (E3[0.35] + E3[0.25], p12),
    "P13": (E3[0.35] + E3[0.25] + E3[0.15], p13), "P14": (E3[0.15], p14), "P15": (DECAY, p15), "P16": (DECAY, p16)}


def score(M, ts=None):
    """M: run_id -> metrics of the finished runs. A prediction that needs a run that is missing is not evaluable."""
    out = {}
    for pid, (need, fn) in PREDICTIONS.items():
        missing = [i for i in need if i not in M]
        if missing:
            out[pid] = {"status": "not evaluable", "missing_runs": missing}
            continue
        ok, measured = fn([M[i] for i in need], ts)
        out[pid] = {"status": "not evaluable" if ok is None else "held" if ok else "failed", "measured": measured}
    return out


# --- output -----------------------------------------------------------------------------------------------

RULES = ((re.compile(r"(^|_)t_(train|val)\d+|_steps$"), 0), (re.compile("acc"), 4), (re.compile("norm"), 2),
         (re.compile("ratio|slope|intercept"), 3), (re.compile("hours|seconds"), 2))


def clean(x, nd=6):
    """Plain JSON types: numpy to python, NaN and inf to None, floats rounded by the nearest key that says what they are."""
    if isinstance(x, dict):
        return {str(k): clean(v, next((d for rx, d in RULES if rx.search(str(k))), nd)) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v, nd) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float):
        return None if not math.isfinite(x) else int(round(x)) if nd == 0 else round(x, nd)
    return x


def build_summary(recs):
    check_consistency(recs)
    ms = [run_metrics(r) for r in recs]
    ts = timescale(ms)
    return {"coverage": coverage(recs), "provenance": provenance(recs), "init_norms": init_norms(recs),
            "runs": {m["run_id"]: m for m in ms},
            "aggregates": aggregates(ms), "e3": e3_table(ms), "mechanics": mechanics(ms),
            "norm_at_generalization": norm_at_generalization(ms), "timescale": ts,
            "predictions": score({m["run_id"]: m for m in ms}, ts)}


def main():
    listed = re.findall(r"^\| (P\d+) \|", (REPO / "PREDICTIONS.md").read_text(encoding="utf-8"), re.M)
    if listed != list(PREDICTIONS):
        raise ValueError(f"PREDICTIONS.md lists {listed}, but analyze.py scores {list(PREDICTIONS)}")
    summary = build_summary(load_records(REPO / "results" / "runs"))
    out = REPO / "results" / "summary.json"
    out.write_text(json.dumps(clean(summary), sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    c = summary["coverage"]
    print(f"wrote {out}: {c['finished']} of {c['planned']} runs, {c['cpu_hours']:.2f} CPU hours")


if __name__ == "__main__":
    main()
