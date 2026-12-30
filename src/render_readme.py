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


def _fmt_ci(c):
    return f"{c['mean']} [{c['ci95'][0]}, {c['ci95'][1]}]"


def _render_headline_short(s):
    e1_wd1 = s["aggregates"]["e1"]["lr=0.001,wd=1"]
    e2 = s["aggregates"]["e2"]
    peak = s["e3"]["alpha=0.35"]
    slope = s["timescale"]["fit"]["slope"]
    init, ratio = s["init_norms"], s["mechanics"]["wd=1"]["embedding_ratio"]
    status = [v["status"] for v in s["predictions"].values()]
    held, failed, skipped = (status.count(k) for k in ("held", "failed", "not evaluable"))
    return "\n".join([
        "| Finding | Result |",
        "|---|---|",
        f"| Time to generalize scales as 1/(lr·wd) | Log-log slope **{slope['estimate']:.3f}**, 95% CI [{slope['ci95_t'][0]:.3f}, {slope['ci95_t'][1]:.3f}] |",
        f"| Weaker decay means a longer delay | Median steps to 99% validation ÷ steps to 99% training: **{e1_wd1['delay_ratio']['median']:.3f}×** at `wd = 1`, {e2['lr=0.001,wd=0.3']['delay_ratio']['median']:.3f}× at `0.3`, **{e2['lr=0.001,wd=0.1']['delay_ratio']['median']:.3f}×** at `0.1` |",
        f"| Pinning the weight norm can induce it | With no weight decay, mean validation accuracy peaks at **{peak['final_val_acc']['mean']:.4f}** when the norm is held at 0.35× its initial value |",
        f"| Pre-registered predictions | **{held} of {held + failed}** held, {failed} missed (all in E3), {skipped} not evaluable |",
        "",
        f"**Correction to v1:** its \"direct evidence\" claim is withdrawn. The token embedding is {100 * init['embedding_sq_ratio']['mean']:.1f}% "
        f"of the initial squared norm ({init['norms']['embedding']['mean']:.2f} of {init['norms']['total']['mean']:.2f}) and shrinks mechanically under AdamW, "
        f"at {ratio['1000']:.3f}× the decay-only curve by step 1000 and {ratio['2000']:.3f}× by step 2000.",
    ])


def _render_overview_short(s):
    e1, e2, e4 = (s["aggregates"][k] for k in ("e1", "e2", "e4"))
    e3, fit = s["e3"], s["timescale"]["fit"]
    slope = fit["slope"]
    a1, a0 = e1["lr=0.001,wd=1"], e1["lr=0.001,wd=0"]
    b03, b01, b0 = (e2[f"lr=0.001,wd={wd}"] for wd in ("0.3", "0.1", "0"))
    p35, p42 = e3["alpha=0.35"], e3["alpha=0.42"]
    return "\n".join([
        "| Experiment | Runs | What varies | Steps |",
        "|---|---|---|---|",
        f"| E1 | {sum(a['n'] for a in e1.values())} | `wd` = 0, 0.1, 0.3, 1, 3 | 6k |",
        f"| E2 | {sum(a['n'] for a in e2.values())} | `wd` = 0.3, 0.1, 0 | 20k, 40k, 30k, early stop |",
        f"| E3 | {sum(v['n'] for v in e3.values())} | Norm pinned at `alpha * init`, `wd = 0` | 6k |",
        f"| E4 | {sum(a['n'] for a in e4.values())} | 7 `(lr, wd)` pairs, fitted with E1 and E2 | 16k, early stop |",
        "",
        "| Condition | Measurement | Value |",
        "|---|---|---|",
        f"| E1, `wd = 1` (n = {a1['n']}) | `t_train99` | {_fmt_ci(a1['t_train99'])} |",
        f"| | `t_val50` | {_fmt_ci(a1['t_val50'])} |",
        f"| | `t_val99` | {_fmt_ci(a1['t_val99'])}, reached by {a1['t_val99']['k']}/{a1['n']} |",
        f"| | Final validation accuracy | {_fmt_acc_range(a1['final_val_acc'])} |",
        f"| E1, `wd = 3` | Final validation accuracy | {_fmt_acc_range(e1['lr=0.001,wd=3']['final_val_acc'])} |",
        f"| E1, `wd = 0` | Runs reaching `val >= 0.5` | {a0['t_val50']['k']}/{a0['n']} |",
        f"| E2, `wd = 0.3` | `t_val99` | {_fmt_ci(b03['t_val99'])} |",
        f"| E2, `wd = 0.1` | `t_val99` | {_fmt_ci(b01['t_val99'])} |",
        f"| E2, `wd = 0` | Runs reaching `val >= 0.5` | {b0['t_val50']['k']}/{b0['n']} |",
        f"| | Final validation accuracy | {_fmt_acc_range(b0['final_val_acc'])} |",
        f"| E3, `alpha = 0.42` | Final validation accuracy | {_fmt_acc_range(p42['final_val_acc'])}, `>= 0.9` in {p42['n_val_ge_90']}/{p42['n']} |",
        f"| E3, `alpha = 0.35` | Final validation accuracy | {_fmt_acc_range(p35['final_val_acc'])}, `>= 0.9` in {p35['n_val_ge_90']}/{p35['n']} |",
        f"| E3, `alpha = 0.15` | Final training accuracy | {_fmt_acc_range(e3['alpha=0.15']['final_train_acc'])} |",
        f"| E4 with E1 and E2 ({fit['n_configs']} configs, {fit['n_points']} runs) | OLS slope of `ln t_val99` on `ln(1/(lr * wd))` | {slope['estimate']:.3f} |",
        f"| | 95% t-CI | [{slope['ci95_t'][0]:.3f}, {slope['ci95_t'][1]:.3f}] |",
        f"| | 95% bootstrap CI | [{slope['ci95_bootstrap'][0]:.3f}, {slope['ci95_bootstrap'][1]:.3f}] |",
        "| E4, `wd = 2` | Scaling | Breaks |",
    ])


def _render_compute_short(s):
    c, p = s["coverage"], s["provenance"]
    return (
        f"{c['finished']}/{c['planned']} runs took {c['cpu_hours']:.2f} CPU-hours at {p['threads'][0]} thread per worker, on "
        f"Python {', '.join(p['python'])}, PyTorch {', '.join(p['torch'])} and NumPy {', '.join(p['numpy'])}.\n\n"
        f"`src/check_v1.py` passes on all 8 runs that v1 covered, with event times within ± 100 steps. Late float32 trajectories diverge "
        f"across CPUs, but match the original v1 code bit for bit on the machine used here."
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
