"""Render generated blocks in README.md from results/summary.json and PREDICTIONS.md.

    python src/render_readme.py           # update README.md in place
    python src/render_readme.py --check   # exit 1 if any generated block is out of date
"""
import argparse
import re
import sys
from pathlib import Path
import json

REPO = Path(__file__).resolve().parents[1]
BLOCK_RE = re.compile(r"(<!-- BEGIN GENERATED: ([a-z0-9_]+) -->\r?\n)(.*?)(<!-- END GENERATED: \2 -->)", re.S)
PRED_ROW_RE = re.compile(r"^\| (P\d+) \| ([^|]+) \| ([^|]+) \| ([^|]+) \|$", re.M)


def _fmt_num(x, dec=0):
    if x is None:
        return "--"
    if dec == 0:
        return str(int(round(x)))
    return f"{x:.{dec}f}"


def _fmt_acc_range(block, dec=4):
    return f"{block['mean']:.{dec}f} ({block['min']:.{dec}f}-{block['max']:.{dec}f})"


def _fmt_emb_ratio(mech_row, step_s):
    df = mech_row.get("decay_factor", {}).get(step_s)
    val = mech_row["embedding_ratio"].get(step_s)
    if val is None or df is None or df < 0.01:
        return "n/a"
    return f"{val:.3f}"


def _fmt_censored(c, dec=0, show_budget=False):
    k, n, budget = c["k"], c["n"], c["budget"]
    if k == n >= 2 and "mean" in c:
        lo, hi = c["ci95"]
        return f"{_fmt_num(c['mean'], dec)} [{_fmt_num(lo, dec)}, {_fmt_num(hi, dec)}] (med {_fmt_num(c['median'], dec)})"
    if "median" in c:
        base = f"{k}/{n} (med {_fmt_num(c['median'], dec)})"
        return f"{base} <= {budget}" if show_budget else base
    return f"{k}/{n} within {budget}" if show_budget else f"{k}/{n}"


def _fmt_measured_pred(pid, status, measured):
    if status == "not evaluable":
        missing = measured.get("missing_runs", []) if isinstance(measured, dict) else []
        return measured.get("note", f"missing {len(missing)} runs") if isinstance(measured, dict) else "missing runs"
    if pid == "P1":
        return f"val>=0.5: {measured['n_reached_val50']}/{measured['n']}; train>=0.99 by 1500: {measured['n_train99_by_1500']}/{measured['n']}"
    if pid == "P2":
        return f"val>=0.99: {measured['n_reached_val99']}/{measured['n']}; mean t_val99={measured['mean_t_val99']}; max ratio={measured['max_delay_ratio']}"
    if pid == "P3":
        return f"train>=0.90: {measured['n_reached_train90']}/{measured['n']}"
    if pid == "P4":
        return f"val>=0.50: {measured['n_reached_val50']}/{measured['n']}"
    if pid == "P5":
        return f"val>=0.99: {measured['n_reached_val99']}/{measured['n']}"
    if pid == "P6":
        return f"val>=0.99: {measured['n_reached_val99']}/{measured['n']}"
    if pid == "P7":
        m = measured["median_delay_ratio"]
        return f"medians: wd=0.1 {m['wd0.1']}, wd=0.3 {m['wd0.3']}, wd=1 {m['wd1']}"
    if pid == "P8":
        return f"val>=0.50: {measured['n_reached_val50']}/{measured['n']}"
    if pid == "P9":
        return f"{measured['n_reached_val50']}/{measured['n_runs']} reached; norm [{measured['min_norm']:.2f}, {measured['max_norm']:.2f}]"
    if pid in ("P10", "P11"):
        return f"max final val={measured['max_final_val_acc']:.4f} (n={measured['n']})"
    if pid == "P12":
        d = measured["n_val_ge_90_by_alpha"]
        return f"val>=0.90: alpha=0.35 ({d['0.35']}/5), alpha=0.25 ({d['0.25']}/5)"
    if pid == "P13":
        return f"{measured['n_val50_after_train99']}/{measured['n_reached_val50']} reached val>=0.5 after train>=0.99"
    if pid == "P14":
        return f"final train<0.99: {measured['n_final_train_below_99']}/{measured['n']}"
    if pid == "P15":
        sl = measured["slope"]
        return f"slope={sl['estimate']:.3f} (t-CI [{sl['ci95_t'][0]:.3f}, {sl['ci95_t'][1]:.3f}]; {measured['n_configs']} configs)"
    if pid == "P16":
        parts = [f"lr*wd={k}: {v['ratio']:.3f}" for k, v in sorted(measured["ratios"].items())]
        return "; ".join(parts)
    return json.dumps(measured, sort_keys=True)


def _pred_rows(predictions_text):
    return {pid: (exp.strip(), desc.strip(), conf.strip())
            for pid, exp, desc, conf in PRED_ROW_RE.findall(predictions_text)}


def _tier_hours(summary):
    by_tier = {}
    for r in summary["runs"].values():
        t = r["tier"]
        by_tier[t] = by_tier.get(t, 0.0) + r["seconds"] / 3600.0
    return by_tier


def _render_headline(s):
    e1_wd1 = s["aggregates"]["e1"]["lr=0.001,wd=1"]
    e1_wd0 = s["aggregates"]["e1"]["lr=0.001,wd=0"]
    e2_wd0 = s["aggregates"]["e2"]["lr=0.001,wd=0"]
    e2_wd03 = s["aggregates"]["e2"]["lr=0.001,wd=0.3"]
    e2_wd01 = s["aggregates"]["e2"]["lr=0.001,wd=0.1"]
    e3 = s["e3"]
    fit = s["timescale"]["fit"]
    preds = s["predictions"]
    held = sum(1 for v in preds.values() if v["status"] == "held")
    evaluable = sum(1 for v in preds.values() if v["status"] != "not evaluable")
    lines = [
        f"- **Baseline grokking (`wd = 1`, E1, n = {e1_wd1['n']}):** `t_train99` = {e1_wd1['t_train99']['mean']} steps (95% CI [{e1_wd1['t_train99']['ci95'][0]}, {e1_wd1['t_train99']['ci95'][1]}]), `t_val50` = {e1_wd1['t_val50']['mean']} [{e1_wd1['t_val50']['ci95'][0]}, {e1_wd1['t_val50']['ci95'][1]}], `t_val90` = {e1_wd1['t_val90']['mean']} [{e1_wd1['t_val90']['ci95'][0]}, {e1_wd1['t_val90']['ci95'][1]}], `t_val99` = {e1_wd1['t_val99']['mean']} [{e1_wd1['t_val99']['ci95'][0]}, {e1_wd1['t_val99']['ci95'][1]}] (± 100 steps eval resolution).",
        f"- **Delay ratio (`t_val99 / t_train99`, median):** {e1_wd1['delay_ratio']['median']:.3f} at `wd = 1` (E1, n = {e1_wd1['n']}), {e2_wd03['delay_ratio']['median']:.3f} at `wd = 0.3` (E2, n = {e2_wd03['n']}), and {e2_wd01['delay_ratio']['median']:.3f} at `wd = 0.1` (E2, n = {e2_wd01['n']}).",
        f"- **No-decay control (`wd = 0`):** {e1_wd0['t_val50']['k']}/{e1_wd0['n']} reached `val >= 0.5` within 6000 steps (mean final val acc {e1_wd0['final_val_acc']['mean']:.4f}) and {e2_wd0['t_val50']['k']}/{e2_wd0['n']} within 30000 steps (mean final val acc {e2_wd0['final_val_acc']['mean']:.4f}).",
        (f"- **Norm-pinned intervention (`E3`, `wd = 0`, 6000 steps):** validation accuracy at step 5999 peaks at `alpha = 0.35` (mean {e3['alpha=0.35']['final_val_acc']['mean']:.4f}, {e3['alpha=0.35']['n_val_ge_90']}/{e3['alpha=0.35']['n']} >= 0.9) and `alpha = 0.42` (mean {e3['alpha=0.42']['final_val_acc']['mean']:.4f}, {e3['alpha=0.42']['n_val_ge_90']}/{e3['alpha=0.42']['n']} >= 0.9), drops to partial generalization at `alpha = 0.5` (mean {e3['alpha=0.5']['final_val_acc']['mean']:.4f}) and `alpha = 0.25` (mean {e3['alpha=0.25']['final_val_acc']['mean']:.4f}, {e3['alpha=0.25']['n_val_ge_90']}/{e3['alpha=0.25']['n']} >= 0.9), and fails to fit training at `alpha = 0.15` (mean train acc {e3['alpha=0.15']['final_train_acc']['mean']:.4f}) while staying near chance at `alpha = 0.7` ({e3['alpha=0.7']['final_val_acc']['mean']:.4f}) and `alpha = 1` ({e3['alpha=1']['final_val_acc']['mean']:.4f})."),
        f"- **Timescale scaling (`E1`/`E2`/`E4`):** OLS slope of `ln t_val99` on `ln(1/(lr * wd))` across {fit['n_configs']} complete configs ({fit['n_points']} runs) is {fit['slope']['estimate']:.3f} (95% t-CI [{fit['slope']['ci95_t'][0]:.3f}, {fit['slope']['ci95_t'][1]:.3f}]; 2,000-sample config-bootstrap 95% CI [{fit['slope']['ci95_bootstrap'][0]:.3f}, {fit['slope']['ci95_bootstrap'][1]:.3f}]).",
        f"- **Pre-registered predictions:** {held} of {evaluable} evaluable predictions held ({len(preds)} total, {len(preds) - evaluable} not evaluable).",
    ]
    return "\n".join(lines)


def _render_compute(s):
    c, p = s["coverage"], s["provenance"]
    commits = ", ".join(h[:7] for h in p["commits"])
    return (
        f"- **Runs completed:** {c['finished']} of {c['planned']} planned runs across E1-E4 "
        f"({c['cpu_hours']:.2f} total CPU-hours at {p['threads'][0]} thread per worker).\n"
        f"- **Environment:** Python {', '.join(p['python'])}, PyTorch {', '.join(p['torch'])}, "
        f"NumPy {', '.join(p['numpy'])}, `{', '.join(p['platform'])}`, `{', '.join(p['processor'])}` "
        f"(commits `{commits}`; `src/` dirty = `{p['src_dirty']}`)."
    )


def _render_v1_changes(s):
    init = s["init_norms"]
    m1 = s["mechanics"]["wd=1"]
    e1_wd0 = s["aggregates"]["e1"]["lr=0.001,wd=0"]
    e1_wd1 = s["aggregates"]["e1"]["lr=0.001,wd=1"]
    e2_wd03 = s["aggregates"]["e2"]["lr=0.001,wd=0.3"]
    e2_wd01 = s["aggregates"]["e2"]["lr=0.001,wd=0.1"]
    wd0_finals = [r["final_norms"]["total"] for r in s["runs"].values() if r["exp"] == "e1" and r["wd"] == 0]
    wd1_finals = [r["final_norms"]["total"] for r in s["runs"].values() if r["exp"] == "e1" and r["wd"] == 1]
    return (
        "The earlier README described the `wd = 1` weight-norm trace as \"direct evidence for the proposed mechanism\" "
        "and claimed that total norm \"collapses sharply ... at almost exactly the same steps\" as generalization. "
        "That claim is withdrawn:\n\n"
        f"1. **Mostly mechanical embedding decay:** Across the {init['n_seeds']} initializations, the token embedding starts at mean L2 norm "
        f"{init['norms']['embedding']['mean']:.2f} out of {init['norms']['total']['mean']:.2f} total "
        f"({100 * init['embedding_sq_ratio']['mean']:.1f}% of the initial squared norm, because `nn.Embedding` initializes from N(0, 1)). "
        f"At `wd = 1`, the embedding tracks AdamW's decoupled decay-only reference closely through step 2000 "
        f"(ratio {m1['embedding_ratio']['500']:.3f} at step 500, {m1['embedding_ratio']['1000']:.3f} at step 1000, "
        f"{m1['embedding_ratio']['1500']:.3f} at step 1500, {m1['embedding_ratio']['2000']:.3f} at step 2000) while the output head grows from "
        f"{m1['head_norm']['0']:.2f} to {m1['head_norm']['5999']:.2f} at step 5999. Total norm falls from step 0 rather than collapsing specifically at generalization.\n"
        f"2. **Correlational traces vs causal intervention:** Without decay (`wd = 0`), total norm rises to "
        f"[{min(wd0_finals):.2f}, {max(wd0_finals):.2f}] at step 5999 with mean `val_acc` = {e1_wd0['final_val_acc']['mean']:.4f}; "
        f"with `wd = 1`, total norm drops to [{min(wd1_finals):.2f}, {max(wd1_finals):.2f}]. A correlation between decay-driven shrinkage and generalization is not causal evidence, so E3 intervenes on total norm directly with `wd = 0`.\n"
        f"3. **Short delay at `wd = 1`:** In E1 (`wd = 1`, n = {e1_wd1['n']}), the median `t_val99 / t_train99` is only {e1_wd1['delay_ratio']['median']:.3f}; "
        f"the long memorization plateau appears at weaker decay in E2 (`{e2_wd03['delay_ratio']['median']:.3f}` at `wd = 0.3`, `{e2_wd01['delay_ratio']['median']:.3f}` at `wd = 0.1`)."
    )


def _render_predictions(s, pred_rows):
    preds = s["predictions"]
    counts = {st: sum(1 for v in preds.values() if v["status"] == st) for st in ("held", "failed", "not evaluable")}
    lines = [
        f"Scored automatically by `src/analyze.py` ({counts['held']} held, {counts['failed']} failed, {counts['not evaluable']} not evaluable):\n",
        "| ID | Exp | Prediction | Confidence | Outcome | Measured |",
        "|---|---|---|---|---|---|",
    ]
    for pid in sorted(preds, key=lambda p: int(p[1:])):
        exp, desc, conf = pred_rows[pid]
        entry = preds[pid]
        measured_raw = entry.get("measured", {"missing_runs": entry.get("missing_runs", [])})
        lines.append(f"| {pid} | {exp} | {desc} | {conf} | **{entry['status']}** | {_fmt_measured_pred(pid, entry['status'], measured_raw)} |")
    return "\n".join(lines)


def _render_e1(s):
    agg = s["aggregates"]["e1"]
    lines = [
        "| wd | n | t_train99 | t_val50 | t_val90 | t_val99 | delay_ratio | Train acc (step 5999) | Val acc (step 5999) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for wd in (0, 0.1, 0.3, 1, 3):
        a = agg[f"lr=0.001,wd={wd:g}"]
        lines.append(
            f"| {wd:g} | {a['n']} | {_fmt_censored(a['t_train99'])} | {_fmt_censored(a['t_val50'])} | "
            f"{_fmt_censored(a['t_val90'])} | {_fmt_censored(a['t_val99'])} | {_fmt_censored(a['delay_ratio'], dec=3)} | "
            f"{_fmt_acc_range(a['final_train_acc'])} | {_fmt_acc_range(a['final_val_acc'])} |"
        )
    a0, a01, a03, a1, a3 = (agg[f"lr=0.001,wd={w:g}"] for w in (0, 0.1, 0.3, 1, 3))
    lines.append("")
    lines.append(
        f"**Results:** All {a0['n']} seeds at `wd = 0` and all {a01['n']} seeds at `wd = 0.1` memorize the training split by "
        f"{a0['t_train99']['mean']} and {a01['t_train99']['mean']} steps (± 100 steps eval resolution) while validation remains near chance "
        f"({a0['final_val_acc']['mean']:.4f} and {a01['final_val_acc']['mean']:.4f}). At `wd = 0.3`, {a03['t_val99']['k']}/{a03['n']} seeds reach "
        f"`val >= 0.99` within 6000 steps (only {a03['t_val50']['k']}/{a03['n']} reaches `val >= 0.5`; mean final val {a03['final_val_acc']['mean']:.4f}). "
        f"At `wd = 1`, all {a1['n']} seeds generalize with mean `t_val99` = {a1['t_val99']['mean']} steps (95% CI [{a1['t_val99']['ci95'][0]}, {a1['t_val99']['ci95'][1]}]) "
        f"and max `delay_ratio` = {a1['delay_ratio']['max']:.3f}; at `wd = 3`, {a3['t_train99']['k']}/{a3['n']} fits the training split "
        f"(mean final train acc {a3['final_train_acc']['mean']:.4f}, val {a3['final_val_acc']['mean']:.4f})."
    )
    lines.append("")
    lines.append(
        f"**Predictions tested:** P1 (**{s['predictions']['P1']['status']}**), P2 (**{s['predictions']['P2']['status']}**), "
        f"P3 (**{s['predictions']['P3']['status']}**), P4 (**{s['predictions']['P4']['status']}**), and P5 (**{s['predictions']['P5']['status']}**)."
    )
    return "\n".join(lines)


def _render_e2(s):
    agg = s["aggregates"]["e2"]
    a1 = s["aggregates"]["e1"]["lr=0.001,wd=1"]
    lines = [
        "| Exp | wd | Budget | n | t_train99 | t_val50 | t_val90 | t_val99 | delay_ratio | Train acc at stop / end | Val acc at stop / end |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    rows = [("E1", 1, a1), ("E2", 0.3, agg["lr=0.001,wd=0.3"]), ("E2", 0.1, agg["lr=0.001,wd=0.1"]), ("E2", 0, agg["lr=0.001,wd=0"])]
    for exp_name, wd, a in rows:
        lines.append(
            f"| {exp_name} | {wd:g} | {a['budget']} | {a['n']} | {_fmt_censored(a['t_train99'])} | {_fmt_censored(a['t_val50'])} | "
            f"{_fmt_censored(a['t_val90'])} | {_fmt_censored(a['t_val99'])} | {_fmt_censored(a['delay_ratio'], dec=3)} | "
            f"{_fmt_acc_range(a['final_train_acc'])} | {_fmt_acc_range(a['final_val_acc'])} |"
        )
    a03, a01, a0 = agg["lr=0.001,wd=0.3"], agg["lr=0.001,wd=0.1"], agg["lr=0.001,wd=0"]
    lines.append("")
    lines.append(
        "Note: for E2 runs that stopped early (5 consecutive evals with `val >= 0.99`), "
        "`Train acc at stop / end` and `Val acc at stop / end` report accuracy at the stop step rather than the full budget.\n\n"
        f"**Results:** All {a03['n']} seeds at `wd = 0.3` and all {a01['n']} seeds at `wd = 0.1` reach `val >= 0.99` within their extended budgets, "
        f"with mean `t_val99` = {a03['t_val99']['mean']} steps (95% CI [{a03['t_val99']['ci95'][0]}, {a03['t_val99']['ci95'][1]}]) at `wd = 0.3` "
        f"and {a01['t_val99']['mean']} [{a01['t_val99']['ci95'][0]}, {a01['t_val99']['ci95'][1]}] at `wd = 0.1` (± 100 steps eval resolution). "
        f"The median `delay_ratio` increases monotonically as decay weakens: {a1['delay_ratio']['median']:.3f} (`wd = 1`) -> "
        f"{a03['delay_ratio']['median']:.3f} (`wd = 0.3`) -> {a01['delay_ratio']['median']:.3f} (`wd = 0.1`). "
        f"With `wd = 0`, {a0['t_val50']['k']}/{a0['n']} seeds reach `val >= 0.5` within 30000 steps (mean final val acc {a0['final_val_acc']['mean']:.4f}).\n\n"
        f"**Predictions tested:** P6 (**{s['predictions']['P6']['status']}**), P7 (**{s['predictions']['P7']['status']}**), and P8 (**{s['predictions']['P8']['status']}**)."
    )
    return "\n".join(lines)


def _render_mechanics(s):
    init, mech, norm_g = s["init_norms"], s["mechanics"], s["norm_at_generalization"]
    lines = [
        "**Initial parameter-group L2 norms** (pre-projection, mean and min-max across seeds `0-9`, n = "
        f"{init['n_seeds']}): total {init['norms']['total']['mean']:.2f} [{init['norms']['total']['min']:.2f}, {init['norms']['total']['max']:.2f}], "
        f"embedding {init['norms']['embedding']['mean']:.2f} ({100 * init['embedding_sq_ratio']['mean']:.1f}% of squared total norm), "
        f"positional {init['norms']['positional']['mean']:.2f}, layernorm {init['norms']['layernorm']['mean']:.2f}, "
        f"attention {init['norms']['attention']['mean']:.2f}, mlp {init['norms']['mlp']['mean']:.2f}, head {init['norms']['head']['mean']:.2f}.\n",
        "**E1 mechanics across weight decays (`lr = 1e-3`, mean over seeds):**\n",
        "| wd | n | emb / decay ref (500) | (1000) | (1500) | (2000) | (3000) | (5999) | head (step 0) | head (step 5999) | total norm at t_train99 | total norm at t_val50 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for wd_key in ("wd=0.1", "wd=0.3", "wd=1", "wd=3"):
        m = mech[wd_key]
        tn = f"{m['total_norm_at_train99']['mean']:.2f} ({m['total_norm_at_train99']['k']}/{m['n']})" if m["total_norm_at_train99"]["k"] else f"0/{m['n']}"
        vn = f"{m['total_norm_at_val50']['mean']:.2f} ({m['total_norm_at_val50']['k']}/{m['n']})" if m["total_norm_at_val50"]["k"] else f"0/{m['n']}"
        lines.append(
            f"| {wd_key.split('=')[1]} | {m['n']} | {_fmt_emb_ratio(m, '500')} | {_fmt_emb_ratio(m, '1000')} | {_fmt_emb_ratio(m, '1500')} | "
            f"{_fmt_emb_ratio(m, '2000')} | {_fmt_emb_ratio(m, '3000')} | {_fmt_emb_ratio(m, '5999')} | {m['head_norm']['0']:.2f} | {m['head_norm']['5999']:.2f} | {tn} | {vn} |"
        )
    lines += [
        "\n**Norms at `t_val50` across all `lr = 1e-3` decay runs reaching `val >= 0.5` (Rule A: longest budget per seed):**\n",
        "| Group | n | total (mean [min, max]) | embedding | head | layernorm | attention | mlp | positional |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for label, key in (("wd = 0.1 (E2)", "wd=0.1"), ("wd = 0.3 (E2)", "wd=0.3"), ("wd = 0.5 (E4)", "wd=0.5"),
                       ("wd = 1 (E1)", "wd=1"), ("wd = 2 (E4)", "wd=2"), ("Pooled (`lr = 1e-3`)", "pooled")):
        b = norm_g[key]
        ns = b["norms"]
        tot = ns["total"]
        lines.append(
            f"| {label} | {b['n']} | {tot['mean']:.2f} [{tot['min']:.2f}, {tot['max']:.2f}] | "
            f"{ns['embedding']['mean']:.2f} | {ns['head']['mean']:.2f} | {ns['layernorm']['mean']:.2f} | "
            f"{ns['attention']['mean']:.2f} | {ns['mlp']['mean']:.2f} | {ns['positional']['mean']:.2f} |"
        )
    p9 = s["predictions"]["P9"]["measured"]
    lines.append("")
    lines.append(
        f"**Results:** Across the {p9['n_reached_val50']} runs in E1 and E2 (`wd in {{0.1, 0.3, 1}}`, `lr = 1e-3`) that reached `val >= 0.5`, "
        f"total norm at `t_val50` stayed between {p9['min_norm']:.2f} and {p9['max_norm']:.2f}, even though `t_val50` varied across an order of magnitude in step count. "
        f"Yet the internal composition differs by decay rate: at `t_val50`, embedding mean norm is {norm_g['wd=1']['norms']['embedding']['mean']:.2f} at `wd = 1` "
        f"versus {norm_g['wd=0.1']['norms']['embedding']['mean']:.2f} at `wd = 0.1`, while layernorm rises from {norm_g['wd=1']['norms']['layernorm']['mean']:.2f} to "
        f"{norm_g['wd=0.1']['norms']['layernorm']['mean']:.2f}. In E4 (`lr = 1e-3`, `wd = 2`, excluded from P9), all {norm_g['wd=2']['n']} runs reach `val >= 0.5` "
        f"at a lower total norm ({norm_g['wd=2']['norms']['total']['mean']:.2f} [{norm_g['wd=2']['norms']['total']['min']:.2f}, {norm_g['wd=2']['norms']['total']['max']:.2f}]) "
        f"before plateauing below `val = 0.99`.\n\n"
        f"**Prediction tested:** P9 (**{s['predictions']['P9']['status']}**)."
    )
    return "\n".join(lines)


def _render_e3(s):
    e3 = s["e3"]
    lines = [
        "| alpha | n | Pinned norm | Val acc (step 5999) | Train acc (step 5999) | val >= 0.9 | train >= 0.99 | t_train99 | t_val50 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for a in (1.0, 0.7, 0.5, 0.42, 0.35, 0.25, 0.15):
        row = e3[f"alpha={a:g}"]
        lines.append(
            f"| {a:g} | {row['n']} | {row['pinned_norm']:.2f} | {_fmt_acc_range(row['final_val_acc'])} | "
            f"{_fmt_acc_range(row['final_train_acc'])} | {row['n_val_ge_90']}/{row['n']} | {row['n_train_ge_99']}/{row['n']} | "
            f"{_fmt_censored(row['t_train99'])} | {_fmt_censored(row['t_val50'])} |"
        )
    lines.append("")
    lines.append(
        f"**Results:** In this setup, pinning the total norm at `wd = 0` is sufficient to produce generalization inside a mid-range norm band: "
        f"`alpha = 0.35` (norm {e3['alpha=0.35']['pinned_norm']:.2f}) reaches mean val acc {e3['alpha=0.35']['final_val_acc']['mean']:.4f} "
        f"({e3['alpha=0.35']['n_val_ge_90']}/{e3['alpha=0.35']['n']} >= 0.9) and `alpha = 0.42` (norm {e3['alpha=0.42']['pinned_norm']:.2f}, unpredicted) reaches {e3['alpha=0.42']['final_val_acc']['mean']:.4f} "
        f"({e3['alpha=0.42']['n_val_ge_90']}/{e3['alpha=0.42']['n']} >= 0.9). Outside that band, `alpha = 1` and `0.7` remain near chance (mean val {e3['alpha=1']['final_val_acc']['mean']:.4f} and "
        f"{e3['alpha=0.7']['final_val_acc']['mean']:.4f}), `alpha = 0.5` splits across seeds (mean {e3['alpha=0.5']['final_val_acc']['mean']:.4f}, max {s['predictions']['P11']['measured']['max_final_val_acc']:.4f}), "
        f"`alpha = 0.25` stalls midway (mean val {e3['alpha=0.25']['final_val_acc']['mean']:.4f}, {e3['alpha=0.25']['n_val_ge_90']}/{e3['alpha=0.25']['n']} >= 0.9), and `alpha = 0.15` fails to fit training (mean train {e3['alpha=0.15']['final_train_acc']['mean']:.4f}). "
        f"In all {s['predictions']['P13']['measured']['n_reached_val50']} runs with `alpha <= 0.35` that reached `val >= 0.5`, validation crossed 0.5 no later than training crossed 0.99.\n\n"
        f"**Predictions tested:** P10 (**{s['predictions']['P10']['status']}** -- one `alpha = 0.7` seed ended at {s['predictions']['P10']['measured']['max_final_val_acc']:.4f} >= 0.1), "
        f"P11 (**{s['predictions']['P11']['status']}** -- two `alpha = 0.5` seeds exceeded 0.5, max {s['predictions']['P11']['measured']['max_final_val_acc']:.4f}), "
        f"P12 (**{s['predictions']['P12']['status']}** -- `alpha = 0.35` got {e3['alpha=0.35']['n_val_ge_90']}/5 >= 0.9, but `alpha = 0.25` got {e3['alpha=0.25']['n_val_ge_90']}/5), "
        f"P13 (**{s['predictions']['P13']['status']}**), and P14 (**{s['predictions']['P14']['status']}**)."
    )
    return "\n".join(lines)


def _render_e4(s):
    ts = s["timescale"]
    lines = [
        "| Exp | lr | wd | lr * wd | 1 / (lr * wd) | n | k/n val >= 0.99 | Budget | Mean t_val99 (or LB) | Val acc at stop / end | Fit status |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in ts["configs"]:
        exp_u = c["experiment"].upper()
        agg = s["aggregates"][c["experiment"]][c["config"]]
        t_str = str(c["mean_t_val99"]) if c["mean_t_val99"] is not None else f">= {c['mean_t_val99_lower_bound']}"
        status = "included" if c["included"] else f"excluded ({c['reason']})"
        lines.append(
            f"| {exp_u} | {c['lr']:g} | {c['wd']:g} | {c['lr_wd']:g} | {round(1 / (c['lr'] * c['wd'])):.0f} | "
            f"{c['n']} | {c['k_reached']}/{c['n']} | {c['budget']} | {t_str} | {_fmt_acc_range(agg['final_val_acc'])} | {status} |"
        )
    lines += [
        "\n**Matched `lr * wd` comparisons (including `wd = 2` alongside `wd <= 1`):**\n",
        "| lr * wd | Configs | k/n val >= 0.99 | Mean t_val99 | Ratio (wd <= 1) |",
        "|---|---|---|---|---|",
    ]
    for g in ts["same_lr_wd"]:
        cfgs = ", ".join(c["config"] for c in g["configs"])
        ks = ", ".join(f"{c['k_reached']}/{c['n']}" for c in g["configs"])
        means = ", ".join("--" if c["mean_t_val99"] is None else str(c["mean_t_val99"]) for c in g["configs"])
        r = g["ratio_wd_le_1"]
        r_str = "--" if r is None else f"{r['ratio']:.3f}" + ("" if r["exact"] else " (lower bound)")
        lines.append(f"| {g['lr_wd']:g} | {cfgs} | {ks} | {means} | {r_str} |")
    sl = ts["fit"]["slope"]
    lines.append("")
    lines.append(
        "Note: `Val acc at stop / end` reports validation accuracy at the early-stop step for converged runs, and at step `budget - 1` otherwise.\n\n"
        f"**Results:** Across the {ts['fit']['n_configs']} complete configs ({ts['fit']['n_points']} runs, one point per run), `t_val99` is consistent with "
        f"1 / (lr * wd) scaling: the OLS slope on log-log axes is {sl['estimate']:.3f} (95% t-CI [{sl['ci95_t'][0]:.3f}, {sl['ci95_t'][1]:.3f}]; "
        f"config-bootstrap 95% CI [{sl['ci95_bootstrap'][0]:.3f}, {sl['ci95_bootstrap'][1]:.3f}]). Pairs with `wd <= 1` and equal `lr * wd` agree closely: "
        f"`lr * wd = 0.0005` differs by a factor of {ts['same_lr_wd'][0]['ratio_wd_le_1']['ratio']:.3f}, and `lr * wd = 0.001` by "
        f"{ts['same_lr_wd'][1]['ratio_wd_le_1']['ratio']:.3f}. In contrast, `wd = 2` breaks this scaling: only 1/3 seeds reaches `val >= 0.99` at `lr = 5e-4` and 0/3 at `lr = 1e-3`, "
        f"whereas `lr = 2e-3, wd = 1` reaches `val >= 0.99` in {next(c for c in ts['configs'] if c['config']=='lr=0.002,wd=1')['mean_t_val99']} steps.\n\n"
        f"**Predictions tested:** P15 (**{s['predictions']['P15']['status']}**) and P16 (**{s['predictions']['P16']['status']}**)."
    )
    return "\n".join(lines)


def _render_reproduce_times(s):
    th = _tier_hours(s)
    c = s["coverage"]
    return (
        f"Measured runtime on this CPU (single-thread workers, `--workers 5` for the grid): "
        f"Tier 1 = {th.get(1, 0):.2f} CPU-h, Tier 2 = {th.get(2, 0):.2f} CPU-h, Tier 3 = {th.get(3, 0):.2f} CPU-h "
        f"({c['cpu_hours']:.2f} total CPU-h across {c['finished']} runs)."
    )


def render_blocks(summary, pred_rows):
    return {
        "headline": _render_headline(summary),
        "compute": _render_compute(summary),
        "v1_changes": _render_v1_changes(summary),
        "predictions": _render_predictions(summary, pred_rows),
        "e1": _render_e1(summary),
        "e2": _render_e2(summary),
        "mechanics": _render_mechanics(summary),
        "e3": _render_e3(summary),
        "e4": _render_e4(summary),
        "reproduce_times": _render_reproduce_times(summary),
    }


def update_readme(readme_text, blocks):
    """Return (updated_text, stale_block_names)."""
    stale = []

    def repl(match):
        start, name, current, end = match.groups()
        if name not in blocks:
            raise KeyError(f"unknown generated block: {name!r}")
        expected = blocks[name].rstrip() + "\n"
        if current.replace("\r\n", "\n") != expected:
            stale.append(name)
        return f"{start}{expected}{end}"

    updated = BLOCK_RE.sub(repl, readme_text)
    return updated, stale


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--readme", default=str(REPO / "README.md"))
    ap.add_argument("--summary", default=str(REPO / "results" / "summary.json"))
    ap.add_argument("--predictions", default=str(REPO / "PREDICTIONS.md"))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    readme_path = Path(args.readme)
    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    pred_rows = _pred_rows(Path(args.predictions).read_text(encoding="utf-8"))
    blocks = render_blocks(summary, pred_rows)
    current = readme_path.read_text(encoding="utf-8")
    updated, stale = update_readme(current, blocks)

    if args.check:
        if stale:
            print("README.md is out of date; stale block(s): " + ", ".join(stale))
            sys.exit(1)
        print("README.md is up to date")
        return

    with open(readme_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(updated)
    print(f"updated {readme_path} ({len(stale)} block(s) changed)")


if __name__ == "__main__":
    main()
