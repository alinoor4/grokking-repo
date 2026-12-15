"""Tests for src/analyze.py on synthetic records (no training)."""
import json
import math

import numpy as np
import pytest

import analyze
import specs

SPECS = {r["run_id"]: r for r in specs.all_runs()}


def logged(budget):
    return list(range(0, budget, 100)) + [budget - 1]


def curve(steps, marks, base=0.0):
    """Accuracy at each step: the value of the last (step, value) mark at or before it, else base."""
    return [next((v for s0, v in reversed(marks) if s0 <= s), base) for s in steps]


def make_rec(run_id, train=(), val=(), upto=None, norm=30.0):
    """A finished record shaped like run_grid's; train and val are (step, acc) marks; upto truncates (early stop)."""
    spec = SPECS[run_id]
    steps = logged(spec["config"]["steps"])
    if upto is not None:
        steps = [s for s in steps if s <= upto]
    n = len(steps)
    group_norms = {g: [norm / 6] * n for g in analyze.GROUPS}
    hist = {"step": steps, "train_loss": [1.0] * n, "val_loss": [1.0] * n, "train_acc": curve(steps, list(train)),
            "val_acc": curve(steps, list(val)), "weight_norm": [norm] * n, "group_norms": group_norms,
            "decay_factor": [1.0] * n}
    alpha = spec["config"]["norm_alpha"]
    return {"schema": 2, "run_id": run_id, "exp": spec["exp"], "tier": spec["tier"], "config": dict(spec["config"]),
            "status": "finished",
            "result": {"history": hist, "init": {"weight_norm": 80.0, "group_norms": {g: 10.0 for g in analyze.GROUPS}},
                       "target_norm": None if alpha is None else alpha * 80.0, "steps_run": steps[-1] + 1,
                       "stopped_early": steps[-1] + 1 < spec["config"]["steps"], "seconds": 36.0},
            "env": {k: "x" for k in ("python", "torch", "numpy", "platform", "processor")} | {"threads": 1},
            "git": {"commit": "abc", "src_dirty": False}, "started_utc": "t0", "finished_utc": "t1"}


def metrics(run_id, **kw):
    return analyze.run_metrics(make_rec(run_id, **kw))


# --- per-run metrics ------------------------------------------------------------------------------------

def test_first_crossing_is_kept_after_a_dip():
    m = metrics("e1_wd1_s0", train=[(300, 0.995)], val=[(1000, 0.55), (1100, 0.95), (1200, 0.995), (1500, 0.4)])
    assert (m["t_train99"], m["t_val50"], m["t_val90"], m["t_val99"]) == (300, 1000, 1100, 1200)
    assert (m["delay_steps"], m["delay_ratio"]) == (900, 4.0)
    assert m["final_val_acc"] == 0.4 and m["final_train_acc"] == 0.995
    assert m["norms_at_val50"]["total"] == 30.0 and m["norms_at_val50"]["head"] == 5.0


def test_never_reached_stays_none():
    m = metrics("e1_wd0_s0", train=[(400, 1.0)], val=[(900, 0.3)])
    assert m["t_train99"] == 400 and m["t_val50"] is None and m["t_val99"] is None
    assert m["delay_steps"] is None and m["delay_ratio"] is None and m["norms_at_val99"] is None


def test_embedding_ratio_and_head_norm_use_the_logged_steps():
    rec = make_rec("e1_wd1_s0", train=[(300, 1.0)], val=[(900, 1.0)])
    h = rec["result"]["history"]
    h["decay_factor"] = [0.5] * len(h["step"])
    h["group_norms"]["embedding"] = [10.0] * len(h["step"])  # init 10, decay-only reference 5 -> ratio 2
    m = analyze.run_metrics(rec)
    assert m["embedding_ratio"] == {str(s): 2.0 for s in analyze.MECH_STEPS}
    assert set(m["head_norm"]) == {"0", "5999"}


def test_early_stopped_run_has_shorter_history():
    m = metrics("e2_wd0.3_s0", train=[(300, 1.0)], val=[(900, 1.0)], upto=1500)
    assert m["steps_run"] == 1501 and m["stopped_early"] and m["budget"] == 20000
    assert "5999" not in m["embedding_ratio"]


# --- statistics -------------------------------------------------------------------------------------------

def test_t_interval():
    mean, lo, hi = analyze.t_interval([1, 2, 3])
    assert mean == 2 and lo == pytest.approx(-0.484, abs=1e-3) and hi == pytest.approx(4.484, abs=1e-3)
    assert analyze.t_interval([5]) == (5.0, None, None)


def test_censored_aggregate_reports_only_what_is_known():
    full = analyze.agg_censored([100, 200, 300], 6000)
    assert full["k"] == full["n"] == 3 and full["mean"] == 200 and full["median"] == 200
    assert (full["min"], full["max"], full["budget"]) == (100, 300, 6000) and len(full["ci95"]) == 2
    three_of_five = analyze.agg_censored([100, 200, 300, None, None], 6000)
    assert three_of_five == {"n": 5, "k": 3, "budget": 6000, "median": 300.0}  # no mean over the runs that reached it
    assert analyze.agg_censored([100, 200, 300, 400, None], 6000)["median"] == 300.0
    for values in ([100, 200, None, None, None], [100, 200, None, None], [100], [None, None, None]):
        a = analyze.agg_censored(values, 6000)
        assert set(a) == {"n", "k", "budget"} and a["k"] == sum(v is not None for v in values)


def test_rule_a_keeps_the_largest_budget_per_run():
    ms = [dict(run_id=f"e1_s{s}", exp="e1", lr=1e-3, wd=0.3, alpha=None, seed=s, budget=6000) for s in range(5)] + \
         [dict(run_id=f"e2_s{s}", exp="e2", lr=1e-3, wd=0.3, alpha=None, seed=s, budget=20000) for s in range(3)]
    kept = {m["run_id"] for m in analyze.rule_a(ms)}
    assert kept == {"e2_s0", "e2_s1", "e2_s2", "e1_s3", "e1_s4"}


def test_rule_b_keeps_one_experiment_per_config():
    ms = [dict(run_id=f"e1_s{s}", exp="e1", lr=1e-3, wd=0.3, alpha=None, seed=s, budget=6000) for s in range(5)] + \
         [dict(run_id=f"e2_s{s}", exp="e2", lr=1e-3, wd=0.3, alpha=None, seed=s, budget=20000) for s in range(3)] + \
         [dict(run_id=f"e1_w1_s{s}", exp="e1", lr=1e-3, wd=1.0, alpha=None, seed=s, budget=6000) for s in range(2)]
    by = analyze.rule_b(ms)
    assert {m["run_id"] for m in by[(1e-3, 0.3, None)]} == {"e2_s0", "e2_s1", "e2_s2"}
    assert len(by[(1e-3, 1.0, None)]) == 2


def test_consistency_check_catches_a_mismatch():
    a = make_rec("e1_wd0.3_s0", train=[(300, 1.0)], val=[(900, 1.0)])
    b = make_rec("e2_wd0.3_s0", train=[(300, 1.0)], val=[(900, 1.0)])
    analyze.check_consistency([a, b])  # same config, seed and trajectory: fine
    b["result"]["history"]["val_acc"][3] = 0.5
    with pytest.raises(ValueError, match="differ at logged step 300"):
        analyze.check_consistency([a, b])


def test_load_records_rejects_an_unplanned_or_changed_run(tmp_path):
    (tmp_path / "e1").mkdir()
    rec = make_rec("e1_wd1_s0")
    path = tmp_path / "e1" / "e1_wd1_s0.json"
    path.write_text(json.dumps(rec), encoding="utf-8")
    assert [r["run_id"] for r in analyze.load_records(tmp_path)] == ["e1_wd1_s0"]
    rec["config"]["lr"] = 0.5
    path.write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(ValueError, match="not a planned run"):
        analyze.load_records(tmp_path)


# --- predictions ---------------------------------------------------------------------------------------------

def run_set(ids_, **kw):
    return {i: metrics(i, **kw) for i in ids_}


def test_prediction_held_failed_and_not_evaluable():
    never = run_set(analyze.E1[0.1], train=[(900, 1.0)], val=[(900, 0.2)])  # P4: none reaches val 0.5
    s = analyze.score(never)
    assert s["P4"]["status"] == "held" and s["P4"]["measured"] == {"n": 5, "n_reached_val50": 0}
    assert s["P5"]["status"] == "not evaluable" and s["P5"]["missing_runs"][0].startswith("e1_wd0.3")
    one = {**never, "e1_wd0.1_s2": metrics("e1_wd0.1_s2", train=[(900, 1.0)], val=[(5200, 0.6)])}
    assert analyze.score(one)["P4"]["status"] == "failed"
    assert analyze.score(one)["P4"]["measured"]["n_reached_val50"] == 1
    assert set(s) == {f"P{i}" for i in range(1, 17)}


def test_p2_needs_every_clause():
    ok = run_set(analyze.E1[1.0], train=[(1000, 1.0)], val=[(1900, 1.0)])
    assert analyze.score(ok)["P2"]["status"] == "held"  # mean 1900, ratio 1.9
    slow = run_set(analyze.E1[1.0], train=[(900, 1.0)], val=[(2000, 1.0)])  # ratio 2.22 > 2
    assert analyze.score(slow)["P2"]["status"] == "failed"
    late = run_set(analyze.E1[1.0], train=[(1000, 1.0)], val=[(2800, 1.0)])  # mean above 2600
    assert analyze.score(late)["P2"]["status"] == "failed"
    one_never = {**ok, "e1_wd1_s0": metrics("e1_wd1_s0", train=[(1000, 1.0)], val=[(900, 0.3)])}
    r = analyze.score(one_never)["P2"]
    assert r["status"] == "failed" and r["measured"]["n_reached_val99"] == 9 and r["measured"]["mean_t_val99"] is None


def test_p7_orders_medians_and_refuses_when_two_are_censored():
    def e2(wd, train_step, val_step):
        return run_set(analyze.E2[wd], train=[(train_step, 1.0)], val=[(val_step, 1.0)] if val_step else [])

    need = analyze.PREDICTIONS["P7"][0]
    good = {**e2(0.1, 1000, 20000), **e2(0.3, 1000, 6000), **run_set(analyze.E1[1.0], train=[(1000, 1.0)], val=[(1500, 1.0)])}
    assert set(good) == set(need) and analyze.score(good)["P7"]["status"] == "held"
    flat = {**e2(0.1, 1000, 8000), **e2(0.3, 1000, 6000), **run_set(analyze.E1[1.0], train=[(1000, 1.0)], val=[(1500, 1.0)])}
    assert analyze.score(flat)["P7"]["status"] == "failed"  # 8 is below 10
    both_censored = {**e2(0.1, 1000, None), **e2(0.3, 1000, None), **run_set(analyze.E1[1.0], train=[(1000, 1.0)], val=[(1500, 1.0)])}
    assert analyze.score(both_censored)["P7"]["status"] == "not evaluable"
    only_first = {**e2(0.1, 1000, None), **e2(0.3, 1000, 6000), **run_set(analyze.E1[1.0], train=[(1000, 1.0)], val=[(1500, 1.0)])}
    assert analyze.score(only_first)["P7"]["status"] == "held"  # an unreached threshold is larger than any step count


def test_p9_uses_the_longer_run_and_is_vacuous_without_data():
    ids_ = analyze.PREDICTIONS["P9"][0]
    good = {i: metrics(i, train=[(900, 1.0)], val=[(5000, 0.6)], norm=35.0) for i in ids_}
    assert analyze.score(good)["P9"]["status"] == "held"
    # the E1 run of the same config and seed is replaced by the E2 run, so only the E2 norm counts
    dup = {**good, "e1_wd0.1_s0": metrics("e1_wd0.1_s0", train=[(900, 1.0)], val=[(5000, 0.6)], norm=45.0)}
    assert analyze.score(dup)["P9"]["status"] == "held"
    bad = {**good, "e2_wd0.1_s0": metrics("e2_wd0.1_s0", train=[(900, 1.0)], val=[(5000, 0.6)], norm=45.0)}
    r = analyze.score(bad)["P9"]
    assert r["status"] == "failed" and r["measured"]["max_norm"] == 45.0 and r["measured"]["n_runs"] == 26 - 3 - 3
    none_reached = {i: metrics(i, train=[(900, 1.0)]) for i in ids_}
    assert analyze.score(none_reached)["P9"]["status"] == "not evaluable"


def test_p13_compares_the_two_crossing_times():
    ids_ = analyze.PREDICTIONS["P13"][0]
    early = {i: metrics(i, train=[(3000, 1.0)], val=[(2000, 0.6)]) for i in ids_}
    assert analyze.score(early)["P13"]["status"] == "held"
    early["e3_a0.25_s1"] = metrics("e3_a0.25_s1", train=[(3000, 1.0)], val=[(3100, 0.6)])
    assert analyze.score(early)["P13"]["status"] == "failed"
    never_train = {i: metrics(i, val=[(2000, 0.6)]) for i in ids_}
    assert analyze.score(never_train)["P13"]["status"] == "held"


# --- the pre-registered thresholds, on both sides of each boundary ------------------------------------------------

def status(pid, base, override=None):
    """Status of pid when every needed run gets the kwargs in base, except the runs named in override."""
    override = override or {}
    return analyze.score({i: metrics(i, **override.get(i, base)) for i in analyze.PREDICTIONS[pid][0]})[pid]["status"]


def need(pid):
    return analyze.PREDICTIONS[pid][0]


def test_count_predictions_at_their_boundaries():
    a = need("P1")[0]  # P1: train >= 0.99 by step 1500 for all, val 0.5 for none
    base = dict(train=[(1500, 1.0)])
    assert status("P1", base) == "held"
    assert status("P1", base, {a: dict(train=[(1600, 1.0)])}) == "failed"
    assert status("P1", base, {a: dict(train=[(1500, 1.0)], val=[(5000, 0.5)])}) == "failed"
    assert status("P3", dict(train=[(100, 0.89)])) == "held"  # P3: no run reaches train 0.9
    assert status("P3", dict(train=[(100, 0.89)]), {need("P3")[0]: dict(train=[(5000, 0.9)])}) == "failed"
    two, three = need("P5")[:2], need("P5")[:3]  # P5: at most 2 of 5 reach val 0.99
    never = dict(val=[(100, 0.98)])
    assert status("P5", never, {i: dict(val=[(100, 0.99)]) for i in two}) == "held"
    assert status("P5", never, {i: dict(val=[(100, 0.99)]) for i in three}) == "failed"
    assert status("P6", dict(val=[(1000, 1.0)])) == "held"  # P6: every run reaches val 0.99
    assert status("P6", dict(val=[(1000, 1.0)]), {need("P6")[0]: dict(val=[(1000, 0.98)])}) == "failed"
    assert status("P8", dict(val=[(100, 0.49)])) == "held"  # P8: none reaches val 0.5
    assert status("P8", dict(val=[(100, 0.49)]), {need("P8")[0]: dict(val=[(100, 0.5)])}) == "failed"
    assert status("P10", dict(val=[(100, 0.09)])) == "held"  # P10: val < 0.1 for all
    assert status("P10", dict(val=[(100, 0.09)]), {need("P10")[0]: dict(val=[(100, 0.1)])}) == "failed"
    assert status("P11", dict(val=[(100, 0.49)])) == "held"  # P11: val < 0.5 for all
    assert status("P11", dict(val=[(100, 0.49)]), {need("P11")[0]: dict(val=[(100, 0.5)])}) == "failed"


def test_p2_mean_bounds_are_inclusive():
    assert status("P2", dict(train=[(1300, 1.0)], val=[(2600, 1.0)])) == "held"  # mean 2600, ratio 2.0
    assert status("P2", dict(train=[(1400, 1.0)], val=[(2700, 1.0)])) == "failed"
    assert status("P2", dict(train=[(1000, 1.0)], val=[(1400, 1.0)])) == "held"
    assert status("P2", dict(train=[(1000, 1.0)], val=[(1300, 1.0)])) == "failed"


def test_p7_needs_a_ratio_of_at_least_ten():
    e1 = {i: dict(train=[(1000, 1.0)], val=[(1500, 1.0)]) for i in analyze.E1[1.0]}
    wd3 = {i: dict(train=[(1000, 1.0)], val=[(6000, 1.0)]) for i in analyze.E2[0.3]}
    wd1 = lambda v: {i: dict(train=[(1000, 1.0)], val=[(v, 1.0)]) for i in analyze.E2[0.1]}
    assert status("P7", {}, {**e1, **wd3, **wd1(10000)}) == "held"
    assert status("P7", {}, {**e1, **wd3, **wd1(9900)}) == "failed"


def test_p9_total_norm_bounds_are_inclusive():
    reach = dict(train=[(900, 1.0)], val=[(5000, 0.6)])
    for norm, expected in ((30.0, "held"), (40.0, "held"), (29.9, "failed"), (40.5, "failed")):
        assert status("P9", dict(reach, norm=norm)) == expected, norm


def test_p12_p13_p14_at_their_boundaries():
    low, high = dict(val=[(3000, 0.89)]), dict(val=[(3000, 0.9)])
    four = {i: high for a in (0.35, 0.25) for i in analyze.E3[a][:4]}
    assert status("P12", low, four) == "held"  # 4 of 5 at both alphas
    assert status("P12", low, {**four, analyze.E3[0.25][3]: low}) == "failed"
    assert status("P13", dict(train=[(3000, 1.0)], val=[(3000, 0.6)])) == "held"  # equal times are not "later"
    assert status("P13", dict(train=[(3000, 1.0)], val=[(3100, 0.6)])) == "failed"
    exactly = dict(train=[(100, 0.99)])  # 0.99 is not below 0.99
    below = dict(train=[(100, 0.98)])
    assert status("P14", exactly, {i: below for i in analyze.E3[0.15][:3]}) == "held"
    assert status("P14", exactly, {i: below for i in analyze.E3[0.15][:2]}) == "failed"


def test_p15_fails_outside_the_range():
    for exponent, expected in ((1.3, "failed"), (0.7, "failed"), (1.15, "held")):
        M = decay_metrics(lambda lr, wd: int(round(1200 * (1e-3 / (lr * wd)) ** exponent / 100)) * 100)
        assert analyze.score(M, analyze.timescale(list(M.values())))["P15"]["status"] == expected, exponent


# --- timescale fit and pair ratios --------------------------------------------------------------------------

def power_law(lr, wd):
    """t_val99 proportional to 1 / (lr * wd), rounded to the 100-step logging grid."""
    return int(round(1200 * 1e-3 / (lr * wd) / 100)) * 100


def decay_metrics(t_of):
    """Metrics for all 52 decay runs; t_of(lr, wd) is the step where val reaches 0.99, or None for never."""
    out = {}
    for r in specs.all_runs():
        c = r["config"]
        if c["weight_decay"] > 0 and c["norm_alpha"] is None:
            t = t_of(c["lr"], c["weight_decay"])
            out[r["run_id"]] = metrics(r["run_id"], train=[(500, 1.0)], val=[(t, 1.0)] if t else [])
    return out


def test_timescale_recovers_a_known_exponent():
    M = decay_metrics(power_law)
    assert len(M) == 52
    ts = analyze.timescale(list(M.values()))
    assert len(ts["configs"]) == 11 and all(c["included"] for c in ts["configs"])  # E2 replaces E1 at wd 0.1, 0.3
    slope = ts["fit"]["slope"]
    assert slope["estimate"] == pytest.approx(1.0, abs=1e-6)
    assert slope["ci95_t"][0] <= 1.0 + 1e-6 and slope["ci95_t"][1] >= 1.0 - 1e-6
    assert slope["ci95_bootstrap"] == pytest.approx([1.0, 1.0], abs=1e-6)
    assert analyze.score(M, ts)["P15"]["status"] == "held"


def test_fit_uses_one_point_per_run_of_the_longest_experiment():
    ts = analyze.timescale(list(decay_metrics(power_law).values()))
    # E1 wd 1 (10 runs) + wd 3 (5) + E2 wd 0.1 and 0.3 (3 + 3) + seven E4 configs (21)
    assert ts["fit"]["n_points"] == 10 + 5 + 3 + 3 + 21 and ts["fit"]["n_configs"] == 11


def test_censored_config_is_excluded_not_averaged():
    M = decay_metrics(lambda lr, wd: None if wd == 3.0 else power_law(lr, wd))
    ts = analyze.timescale(list(M.values()))
    wd3 = next(c for c in ts["configs"] if c["wd"] == 3.0)
    assert not wd3["included"] and wd3["k_reached"] == 0
    assert wd3["reason"] == "only 0 of 5 runs reached val 0.99 within 6000 steps"
    assert wd3["mean_t_val99"] is None and wd3["mean_t_val99_lower_bound"] == 6000
    assert ts["fit"]["n_configs"] == 10 and analyze.score(M, ts)["P15"]["status"] == "held"


def test_unfinished_config_is_excluded_with_its_reason():
    M = decay_metrics(power_law)
    del M["e1_wd1_s9"]
    ts = analyze.timescale(list(M.values()))
    c = next(c for c in ts["configs"] if c["wd"] == 1.0 and c["lr"] == 1e-3)
    assert not c["included"] and c["reason"] == "incomplete: 9 of 10 runs finished"
    assert analyze.score(M, ts)["P15"]["status"] == "not evaluable"


def test_same_lr_wd_pairs():
    t = {(5e-4, 1.0): 3000, (1e-3, 0.5): 3000, (1e-3, 1.0): 1200, (2e-3, 0.5): 1500}
    M = decay_metrics(lambda lr, wd: t.get((lr, wd), 2000))
    ts = analyze.timescale(list(M.values()))
    pairs = {g["lr_wd"]: g for g in ts["same_lr_wd"]}
    assert pairs[5e-4]["ratio_wd_le_1"] == {"ratio": 1.0, "exact": True}
    assert pairs[1e-3]["ratio_wd_le_1"]["ratio"] == pytest.approx(1.25)  # wd = 2 (lr 5e-4) is left out of this pair
    assert len(pairs[1e-3]["configs"]) == 3 and pairs[2e-3]["ratio_wd_le_1"] is None
    assert analyze.score(M, ts)["P16"]["status"] == "held"
    t[(2e-3, 0.5)] = 2400  # ratio 2.0
    M = decay_metrics(lambda lr, wd: t.get((lr, wd), 2000))
    assert analyze.score(M, analyze.timescale(list(M.values())))["P16"]["status"] == "failed"


def test_p16_censored_config_gives_a_lower_bound():
    budget = SPECS["e4_lr0.002_wd0.5_s0"]["config"]["steps"]
    # (2e-3, 0.5) never reaches 0.99 while (1e-3, 1) does at 1200: the ratio is at least budget / 1200
    M = decay_metrics(lambda lr, wd: None if (lr, wd) == (2e-3, 0.5) else power_law(lr, wd))
    r = analyze.score(M, analyze.timescale(list(M.values())))["P16"]
    assert r["status"] == "failed"
    assert r["measured"]["ratios"]["0.001"]["exact"] is False
    assert r["measured"]["ratios"]["0.001"]["ratio"] == pytest.approx(budget / 1200)
    # (1e-3, 0.5) never reaches while (5e-4, 1) takes 12000: the bound is only budget / 12000 < 1.5, so undetermined
    M = decay_metrics(lambda lr, wd: None if (lr, wd) == (1e-3, 0.5) else 12000 if (lr, wd) == (5e-4, 1.0) else power_law(lr, wd))
    r = analyze.score(M, analyze.timescale(list(M.values())))["P16"]
    assert r["status"] == "not evaluable" and r["measured"]["ratios"]["0.0005"]["ratio"] == pytest.approx(budget / 12000)


# --- output --------------------------------------------------------------------------------------------------------

def test_clean_rounds_by_key_and_removes_nan():
    out = analyze.clean({"t_val99": 1234.4, "final_val_acc": 0.123456, "norms_at_val50": {"total": 12.3456},
                         "slope": 1.23456, "x": 0.1234567891, "bad": math.nan, "inf": math.inf, "np": np.float32(2.5),
                         "n": np.int64(3), "pair": (1.23456, None), "mean_t_val99": 1500.6, "cpu_hours": 1.23456,
                         "norms_at_train99": {"embedding": 22.23456}, "delay_steps": 301.4})
    assert out == {"t_val99": 1234, "final_val_acc": 0.1235, "norms_at_val50": {"total": 12.35}, "slope": 1.235,
                   "x": 0.123457, "bad": None, "inf": None, "np": 2.5, "n": 3, "pair": [1.23456, None],
                   "mean_t_val99": 1501, "cpu_hours": 1.23, "norms_at_train99": {"embedding": 22.23}, "delay_steps": 301}
    json.dumps(out, allow_nan=False)


def test_empty_summary_is_valid_json_and_everything_is_not_evaluable():
    s = analyze.clean(analyze.build_summary([]))
    text = json.dumps(s, sort_keys=True, indent=2, allow_nan=False)
    assert json.loads(text)["coverage"]["finished"] == 0
    assert {p["status"] for p in s["predictions"].values()} == {"not evaluable"}
    assert s["timescale"]["fit"] is None and s["aggregates"] == {}


def test_summary_of_two_runs_has_the_documented_sections():
    recs = [make_rec("e1_wd1_s0", train=[(300, 1.0)], val=[(900, 0.6), (1100, 1.0)]),
            make_rec("e1_wd1_s1", train=[(300, 1.0)], val=[(900, 0.6), (1300, 1.0)])]
    s = analyze.clean(analyze.build_summary(recs))
    agg = s["aggregates"]["e1"]["lr=0.001,wd=1"]
    assert agg["n"] == 2 and agg["n_planned"] == 10
    assert agg["t_val99"]["k"] == 2 and agg["t_val99"]["mean"] == 1200 and agg["t_val99"]["median"] == 1200
    assert s["mechanics"]["wd=1"]["n"] == 2 and s["coverage"]["finished"] == 2
    assert s["norm_at_generalization"]["pooled"]["n"] == 2
    json.dumps(s, sort_keys=True, allow_nan=False)


def test_predictions_file_and_scorers_list_the_same_ids():
    import re
    text = (analyze.REPO / "PREDICTIONS.md").read_text(encoding="utf-8")
    assert re.findall(r"^\| (P\d+) \|", text, re.M) == list(analyze.PREDICTIONS)


def test_init_norms_deduplicates_by_seed():
    recs = [make_rec("e1_wd0.1_s0"), make_rec("e2_wd0.1_s0"), make_rec("e1_wd0.1_s1")]
    out = analyze.init_norms(recs)
    assert out["n_seeds"] == 2
    assert out["norms"]["total"]["mean"] == 80.0
    assert out["norms"]["embedding"]["mean"] == 10.0
    assert out["embedding_sq_ratio"]["mean"] == pytest.approx((10.0 / 80.0) ** 2)


def test_agg_plain_and_mechanics_include_min_max_and_decay_factor():
    recs = [make_rec("e1_wd1_s0", train=[(300, 1.0)], val=[(900, 0.2), (1100, 0.8)]),
            make_rec("e1_wd1_s1", train=[(300, 1.0)], val=[(900, 0.4), (1300, 1.0)])]
    s = analyze.clean(analyze.build_summary(recs))
    val_agg = s["aggregates"]["e1"]["lr=0.001,wd=1"]["final_val_acc"]
    assert (val_agg["mean"], val_agg["min"], val_agg["max"]) == (0.9, 0.8, 1.0)
    assert set(s["mechanics"]["wd=1"]["decay_factor"]) == {str(step) for step in analyze.MECH_STEPS}
