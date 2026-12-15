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


def _render_headline_short(s):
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
    return "\n".join([
        f"- **Baseline (`wd = 1`, E1, n = {e1_wd1['n']}):** `t_train99` = {e1_wd1['t_train99']['mean']} [{e1_wd1['t_train99']['ci95'][0]}, {e1_wd1['t_train99']['ci95'][1]}], `t_val50` = {e1_wd1['t_val50']['mean']} [{e1_wd1['t_val50']['ci95'][0]}, {e1_wd1['t_val50']['ci95'][1]}], `t_val99` = {e1_wd1['t_val99']['mean']} [{e1_wd1['t_val99']['ci95'][0]}, {e1_wd1['t_val99']['ci95'][1]}] (± 100 steps eval resolution).",
        f"- **Delay & no-decay controls:** median `t_val99 / t_train99` increases from {e1_wd1['delay_ratio']['median']:.3f} (`wd = 1`) to {e2_wd03['delay_ratio']['median']:.3f} (`wd = 0.3`) and {e2_wd01['delay_ratio']['median']:.3f} (`wd = 0.1`); `wd = 0` reaches `val >= 0.5` in {e1_wd0['t_val50']['k']}/{e1_wd0['n']} (6k steps) and {e2_wd0['t_val50']['k']}/{e2_wd0['n']} (30k steps).",
        f"- **Norm-pinned intervention (`E3`, `wd = 0`):** step-5999 val acc peaks at `alpha = 0.35` ({e3['alpha=0.35']['final_val_acc']['mean']:.4f}, {e3['alpha=0.35']['n_val_ge_90']}/{e3['alpha=0.35']['n']} >= 0.9) and `alpha = 0.42` ({e3['alpha=0.42']['final_val_acc']['mean']:.4f}, {e3['alpha=0.42']['n_val_ge_90']}/{e3['alpha=0.42']['n']} >= 0.9).",
        f"- **Timescale scaling (`E1`/`E2`/`E4`):** OLS slope of `ln t_val99` on `ln(1/(lr * wd))` is {fit['slope']['estimate']:.3f} (95% t-CI [{fit['slope']['ci95_t'][0]:.3f}, {fit['slope']['ci95_t'][1]:.3f}]; bootstrap [{fit['slope']['ci95_bootstrap'][0]:.3f}, {fit['slope']['ci95_bootstrap'][1]:.3f}]).",
        f"- **Pre-registered predictions:** {held} of {evaluable} evaluable predictions held ({len(preds) - evaluable} not evaluable; 3 misses in E3).",
    ])


def _render_overview_short(s):
    init = s["init_norms"]
    m1 = s["mechanics"]["wd=1"]
    e1 = s["aggregates"]["e1"]
    e2 = s["aggregates"]["e2"]
    e3 = s["e3"]
    fit = s["timescale"]["fit"]
    a1 = e1["lr=0.001,wd=1"]
    a03 = e2["lr=0.001,wd=0.3"]
    a01 = e2["lr=0.001,wd=0.1"]
    a0_e2 = e2["lr=0.001,wd=0"]
    rows = [
        "| Exp | Runs | Setup | Key measured result |",
        "|---|---|---|---|",
        f"| E1 | {sum(a['n'] for a in e1.values())} | `wd in {{0, 0.1, 0.3, 1, 3}}`, 6k steps | `wd = 1`: all {a1['n']} reach `val >= 0.99` (val {_fmt_acc_range(a1['final_val_acc'])}); `wd = 3` val {_fmt_acc_range(e1['lr=0.001,wd=3']['final_val_acc'])} |",
        f"| E2 | {sum(a['n'] for a in e2.values())} | `wd = 0.3` (20k), `0.1` (40k), `0` (30k), early stop | `wd = 0.3`: `t_val99` = {a03['t_val99']['mean']} [{a03['t_val99']['ci95'][0]}, {a03['t_val99']['ci95'][1]}]; `wd = 0.1`: {a01['t_val99']['mean']} [{a01['t_val99']['ci95'][0]}, {a01['t_val99']['ci95'][1]}]; `wd = 0` val {_fmt_acc_range(a0_e2['final_val_acc'])} |",
        f"| E3 | {sum(v['n'] for v in e3.values())} | `wd = 0`, norm pinned at `alpha * init` | Peak val at `alpha = 0.35`: {_fmt_acc_range(e3['alpha=0.35']['final_val_acc'])}; `alpha = 0.15` train {_fmt_acc_range(e3['alpha=0.15']['final_train_acc'])} |",
        f"| E4 | {sum(a['n'] for a in s['aggregates']['e4'].values())} | 7 `(lr, wd)` pairs (16k, early stop) + E1/E2 | Log-log slope {fit['slope']['estimate']:.3f} ({fit['n_configs']} configs, {fit['n_points']} runs); `wd = 2` breaks scaling |",
    ]
    note = (
        f"\nNote: v1's \"direct evidence\" claim was withdrawn -- the token embedding makes up {100 * init['embedding_sq_ratio']['mean']:.1f}% "
        f"of initial squared norm ({init['norms']['embedding']['mean']:.2f} of {init['norms']['total']['mean']:.2f}) and decays mechanically "
        f"under AdamW (ratio {m1['embedding_ratio']['1000']:.3f} at step 1000, {m1['embedding_ratio']['2000']:.3f} at step 2000)."
    )
    return "\n".join(rows) + "\n" + note


def _render_compute_short(s):
    c, p = s["coverage"], s["provenance"]
    return (
        f"- **Compute & environment:** {c['finished']}/{c['planned']} runs ({c['cpu_hours']:.2f} CPU-hours, {p['threads'][0]} thread/worker), "
        f"Python {', '.join(p['python'])}, PyTorch {', '.join(p['torch'])}, NumPy {', '.join(p['numpy'])}.\n"
        f"- **v1 reproduction:** `src/check_v1.py` passes all 8 v1-covered runs (event times within ± 100 steps; late float32 trajectories diverge across CPUs while matching original v1 code bit-for-bit on this machine)."
    )


def render_blocks(summary, pred_rows):
    return {
        "headline": _render_headline_short(summary),
        "overview": _render_overview_short(summary),
        "compute": _render_compute_short(summary),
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
