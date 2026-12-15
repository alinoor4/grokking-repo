"""Figures for the study, from results/summary.json and the run records.

    python src/plot_results.py [--runs results/runs] [--summary results/summary.json] [--out figures]

Run src/analyze.py first. A series or panel whose runs are missing is skipped with a printed note, and a
series with unfinished runs says so in its label. The x-axis of every training curve is the number of
optimizer steps taken, which is the logged step + 1.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import analyze
import specs

REPO = Path(__file__).resolve().parents[1]
# one colour per weight decay in every figure (Okabe-Ito); groups and alpha use other colour families
WD_COLOR = {0.0: "#000000", 0.1: "#0072B2", 0.3: "#56B4E9", 0.5: "#009E73", 1.0: "#D55E00", 2.0: "#CC79A7", 3.0: "#E69F00"}
LR_MARKER = {5e-4: "o", 1e-3: "s", 2e-3: "^"}
GROUP_COLOR = {g: plt.get_cmap("Dark2")(i) for i, g in enumerate(analyze.GROUPS)}
ALPHA_RANGE = (0.15, 1.0)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25, "axes.titlesize": 10,
                     "figure.titlesize": 12, "legend.fontsize": 8})


def alpha_color(a):
    """Sequential colour for alpha, stopping before the pale end of viridis."""
    lo, hi = ALPHA_RANGE
    return plt.get_cmap("viridis")(0.9 * (a - lo) / (hi - lo))


def sci(x):
    return f"{x:.0e}".replace("e-0", "e-")


def note(msg):
    print("note: " + msg)


def pick(recs, exp, **cfg):
    return [r for r in recs if r["exp"] == exp and all(r["config"][k] == v for k, v in cfg.items())]


def budget(exp, **cfg):
    return next(r["config"]["steps"] for r in specs.all_runs()
                if r["exp"] == exp and all(r["config"][k] == v for k, v in cfg.items()))


def tag(n, exp, **cfg):
    total = len(analyze.ids(exp, **cfg))
    return f"n = {n}" if n == total else f"n = {n} of {total}, unfinished"


def hist(rec, key):
    return np.array(rec["result"]["history"][key])


def xs(rec):
    return np.array(rec["result"]["history"]["step"]) + 1


def group(rec, g):
    return np.array(rec["result"]["history"]["group_norms"][g])


def save(fig, out, name, caption):
    fig.text(0.01, 0.01, caption, fontsize=8, ha="left", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(Path(out) / f"{name}.png", dpi=150)
    plt.close(fig)
    print(f"wrote {name}.png")


def empty(ax, text):
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", color="0.4")
    ax.set_xticks([])
    ax.set_yticks([])


def fig1(recs, summary, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    drawn = 0
    for wd in (0.0, 0.1, 0.3, 1.0, 3.0):
        rs = pick(recs, "e1", weight_decay=wd)
        if not rs:
            note(f"fig1: no E1 runs finished for wd = {wd:g}")
            continue
        drawn += 1
        for ax, key in zip(axes, ("train_acc", "val_acc")):
            y = np.array([hist(r, key) for r in rs])
            ax.fill_between(xs(rs[0]), y.min(0), y.max(0), color=WD_COLOR[wd], alpha=0.2, lw=0)
            ax.plot(xs(rs[0]), y.mean(0), color=WD_COLOR[wd], lw=1.4, label=f"wd = {wd:g} ({tag(len(rs), 'e1', weight_decay=wd)})")
    if not drawn:
        return note("fig1 skipped: no E1 runs")
    for ax, title in zip(axes, ("Training accuracy", "Validation accuracy")):
        ax.set(title=title, xlabel="optimizer steps", ylim=(-0.02, 1.02))
    axes[0].set_ylabel("accuracy (fraction of examples)")
    axes[0].legend(loc="center right", title="E1, lr = 1e-3")
    fig.suptitle("E1: accuracy during training for five weight-decay values (wd)")
    save(fig, out, "fig1_e1_sweep", "Line = mean over seeds; band = min-max over seeds. Accuracy is evaluated every 100 steps on the "
         "training set (train) and on the held-out half of all (a, b) pairs (validation).")


def fig2(recs, summary, out):
    panels = (("e1", 1.0), ("e2", 0.3), ("e2", 0.1), ("e2", 0.0))
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6), sharex=True, sharey=True)
    drawn = 0
    for ax, (exp, wd) in zip(axes, panels):
        rs = pick(recs, exp, weight_decay=wd)
        ax.set_title(f"wd = {wd:g} ({exp.upper()}, {tag(len(rs), exp, weight_decay=wd)}, budget {budget(exp, weight_decay=wd):,})", fontsize=9)
        if not rs:
            note(f"fig2: no {exp.upper()} runs finished for wd = {wd:g}")
            empty(ax, "no finished runs")
            continue
        drawn += 1
        for r in rs:
            ax.plot(xs(r), hist(r, "val_acc"), color=WD_COLOR[wd], lw=0.8)
            ax.plot(xs(r), hist(r, "train_acc"), color=WD_COLOR[wd], lw=0.8, ls="--")
    if not drawn:
        return note("fig2 skipped: no E1 wd = 1 or E2 runs")
    axes[0].set(xscale="log", xlim=(100, None), ylabel="accuracy (fraction of examples)", ylim=(-0.02, 1.02))
    for ax in axes:
        ax.set_xlabel("optimizer steps (log scale)")
    axes[0].legend(handles=[Line2D([], [], color="0.3", lw=1, label="validation"),
                            Line2D([], [], color="0.3", lw=1, ls="--", label="training")], loc="center right")
    fig.suptitle("E1 and E2: training and validation accuracy of every seed, by weight decay")
    save(fig, out, "fig2_e2_delay", "One thin line per seed, no averaging and no bands. E2 runs stop early once validation accuracy has been >= 0.99 "
         "at 5 consecutive evaluations (every 100 steps), so their lines end there. The x-axis starts at 100 steps.")


def fig3(recs, summary, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    drawn = []
    for ax, wd in zip(axes, (1.0, 0.0)):
        rs = pick(recs, "e1", weight_decay=wd)
        ax.set_title(f"wd = {wd:g} (E1, {tag(len(rs), 'e1', weight_decay=wd)})")
        if not rs:
            note(f"fig3: no E1 runs finished for wd = {wd:g}")
            empty(ax, "no finished runs")
            continue
        drawn.append(ax)
        x = xs(rs[0])
        for g in analyze.GROUPS:
            ax.plot(x, np.mean([group(r, g) for r in rs], 0), color=GROUP_COLOR[g], lw=1.3, label=g)
        ref = np.mean([r["result"]["init"]["group_norms"]["embedding"] * hist(r, "decay_factor") for r in rs], 0)
        ax.plot(x, ref, color=GROUP_COLOR["embedding"], ls="--", lw=1.3, label="embedding: decay-only reference")
        agg = summary["aggregates"].get("e1", {}).get(analyze.label((1e-3, wd, None)), {}).get("t_val50", {})
        if "median" in agg:
            ax.axvline(agg["median"] + 1, color="k", ls=":", lw=1.2, label=f"median t_val50 ({agg['median']:g} steps)")
        else:
            note(f"fig3: summary.json has no median t_val50 for wd = {wd:g}, so no dotted line")
        ax.set(xlabel="optimizer steps")
    if not drawn:
        return note("fig3 skipped: no E1 wd = 1 or wd = 0 runs")
    axes[0].set(ylabel="L2 norm of the parameter group (log scale)", yscale="log")
    axes[1].legend(*drawn[0].get_legend_handles_labels(), loc="lower right")
    fig.suptitle("E1: weight norm of each parameter group during training")
    save(fig, out, "fig3_norm_groups", "Lines = mean over seeds, no bands. Dashed = initial embedding norm times the factor by which AdamW's "
         "decoupled decay alone would shrink it. Dotted = median over seeds of t_val50 (first logged step with validation accuracy >= 0.5).")


def fig4(recs, summary, out):
    ms = [m for m in summary["runs"].values() if m["wd"] > 0 and m["alpha"] is None and m["lr"] == 1e-3]
    by_id = {r["run_id"]: r for r in recs}
    e3 = [m for m in summary["runs"].values() if m["exp"] == "e3"]
    if not ms and not e3:
        return note("fig4 skipped: no decay or E3 runs")
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    span = summary["norm_at_generalization"]["pooled"]["norms"]["total"]
    if span["n"]:
        ax.axvspan(span["min"], span["max"], color="0.9", zorder=0, label=f"total norm at t_val50, decay runs (min-max, n = {span['n']})")
    shown = set()
    for m in analyze.rule_a(ms):
        r = by_id[m["run_id"]]
        wd = m["wd"]
        ax.plot(hist(r, "weight_norm"), hist(r, "val_acc"), color=WD_COLOR[wd], lw=0.9, alpha=0.55,
                label=None if wd in shown else f"decay, wd = {wd:g}")
        shown.add(wd)
    if e3:
        sc = ax.scatter([m["target_norm"] for m in e3], [m["final_val_acc"] for m in e3], c=[m["alpha"] for m in e3], marker="s", s=38,
                        cmap=matplotlib.colors.LinearSegmentedColormap.from_list("a", [alpha_color(a) for a in np.linspace(*ALPHA_RANGE, 20)]),
                        vmin=ALPHA_RANGE[0], vmax=ALPHA_RANGE[1], edgecolors="k", linewidths=0.5, zorder=3)
        fig.colorbar(sc, ax=ax, label="E3: alpha (pinned norm / initial norm)")
        ax.scatter([], [], marker="s", color="0.6", edgecolors="k", label="E3 run at step 5999 (wd = 0, norm pinned)")
    else:
        note("fig4: no E3 runs finished")
    ax.invert_xaxis()
    ax.set(xlabel="total weight norm (L2 norm of all parameters; axis reversed)", ylabel="validation accuracy (fraction of examples)",
           ylim=(-0.02, 1.02), title="Validation accuracy against total weight norm, decay runs and norm-pinned runs")
    ax.margins(x=0.04)
    ax.legend(loc="upper left")
    save(fig, out, "fig4_norm_vs_val", "Lines: every logged step of each decay run with lr = 1e-3 (one line per seed; where E1 and E2 share a seed, "
         "the longer E2 run). Squares: E3 runs, wd = 0, at their pinned norm and their validation accuracy at step 5999. No bands.")


def fig5(recs, summary, out):
    runs = [m for m in summary["runs"].values() if m["exp"] == "e3"]
    if not runs:
        return note("fig5 skipped: no E3 runs finished")
    alphas = sorted({m["alpha"] for m in runs})
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for a in alphas:
        ms = sorted([m for m in runs if m["alpha"] == a], key=lambda m: m["seed"])
        x = a + 0.007 * (np.arange(len(ms)) - (len(ms) - 1) / 2)
        ax.scatter(x, [m["final_val_acc"] for m in ms], color=alpha_color(a), s=30, zorder=3)
        ax.scatter(x, [m["final_train_acc"] for m in ms], facecolors="none", edgecolors=alpha_color(a), s=34, zorder=3)
    for key, style, name in (("final_val_acc", "-", "mean validation"), ("final_train_acc", "--", "mean training")):
        ax.plot(alphas, [np.mean([m[key] for m in runs if m["alpha"] == a]) for a in alphas], style, color="0.35", lw=1, label=name)
    for wd in (1.0, 0.0):
        agg = summary["aggregates"].get("e1", {}).get(analyze.label((1e-3, wd, None)), {}).get("final_val_acc")
        if agg:
            ax.axhline(agg["mean"], color=WD_COLOR[wd], ls=":", lw=1.4, label=f"E1 wd = {wd:g}: mean validation at step 5999 (n = {agg['n']})")
        else:
            note(f"fig5: no E1 wd = {wd:g} reference line")
    n0 = np.mean([m["target_norm"] / m["alpha"] for m in runs])
    top = ax.secondary_xaxis("top", functions=(lambda a: a * n0, lambda n: n / n0))
    top.set_xlabel("pinned total norm (L2)")
    ax.set(xlabel="alpha (total norm held at alpha x initial norm, wd = 0)", ylabel="accuracy at step 5999 (fraction of examples)",
           xticks=alphas, ylim=(-0.02, 1.02), title="E3: accuracy at the end of training against the pinned norm")
    ax.legend(handles=ax.get_legend_handles_labels()[0] + [Line2D([], [], marker="o", color="0.35", ls="", label="validation, one seed"),
                                                          Line2D([], [], marker="o", mfc="none", color="0.35", ls="", label="training, one seed")],
              loc="center right")
    save(fig, out, "fig5_e3_intervention", "One point per seed (filled = validation, hollow = training), shifted slightly sideways to avoid overlap. "
         "Grey lines join the means over seeds. No bands.")


def fig6(recs, summary, out):
    ts = summary["timescale"]
    if not ts["configs"]:
        return note("fig6 skipped: no decay configs finished")
    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    for c in ts["configs"]:
        x, color, marker = 1 / (c["lr"] * c["wd"]), WD_COLOR[c["wd"]], LR_MARKER[c["lr"]]
        if c["included"]:
            ys = [m["t_val99"] for m in summary["runs"].values()
                  if (m["exp"], m["lr"], m["wd"], m["alpha"]) == (c["experiment"], c["lr"], c["wd"], None)]
            ax.scatter([x] * len(ys), ys, marker=marker, color=color, s=16, alpha=0.5)
            ax.scatter([x], [c["mean_t_val99"]], marker=marker, color=color, s=70, edgecolors="k", linewidths=0.6, zorder=3)
        else:
            ax.scatter([x], [c["mean_t_val99_lower_bound"]], marker=marker, facecolors="none", edgecolors=color, s=90, linewidths=2, zorder=3)
            note(f"fig6: {c['config']} excluded from the fit ({c['reason']})")
    fit = ts["fit"]
    if fit:
        inc = [1 / (c["lr"] * c["wd"]) for c in ts["configs"] if c["included"]]
        grid = np.geomspace(min(inc), max(inc), 50)
        s = fit["slope"]
        ax.plot(grid, np.exp(fit["intercept"]) * grid ** s["estimate"], color="0.3", lw=1,
                label=f"OLS fit, slope {s['estimate']:.2f} (95% CI {s['ci95_t'][0]:.2f} to {s['ci95_t'][1]:.2f}), {fit['n_points']} runs")
    else:
        note("fig6: no fit (fewer than 3 runs in complete configs)")
    handles = [Line2D([], [], marker="o", ls="", color=WD_COLOR[w], label=f"wd = {w:g}") for w in sorted({c["wd"] for c in ts["configs"]})]
    handles += [Line2D([], [], marker=LR_MARKER[lr], ls="", color="0.4", label=f"lr = {sci(lr)}") for lr in sorted({c["lr"] for c in ts["configs"]})]
    handles += [Line2D([], [], marker="o", ls="", mfc="none", color="0.4", mew=1.5, label="excluded from the fit: unfinished, or not every run\nreached 0.99 (drawn at the lower bound of its mean)")]
    ax.legend(handles=ax.get_legend_handles_labels()[0] + handles, loc="lower right", fontsize=7.5)
    ax.set(xscale="log", yscale="log", xlabel="1 / (lr x wd)  (optimizer steps)", ylabel="t_val99 (optimizer steps)",
           title="E4: time to reach validation accuracy 0.99 against 1 / (lr x wd), AdamW decay runs")
    save(fig, out, "fig6_e4_timescale", "Small points: individual runs; large points with a black edge: mean over seeds of a config (E1, E2 or E4, "
         "whichever ran longest). t_val99 = first logged step with validation accuracy >= 0.99. Fit: OLS of ln t_val99 on ln(1/(lr x wd)) over the "
         "filled configs, one point per run. No bands.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default=REPO / "results" / "runs")
    ap.add_argument("--summary", default=REPO / "results" / "summary.json")
    ap.add_argument("--out", default=REPO / "figures")
    a = ap.parse_args()
    recs = analyze.load_records(a.runs)
    summary = json.loads(Path(a.summary).read_text(encoding="utf-8"))
    if summary["coverage"]["finished"] != len(recs):
        raise SystemExit(f"{a.summary} covers {summary['coverage']['finished']} runs but {a.runs} has {len(recs)}: run src/analyze.py first")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for fig in (fig1, fig2, fig3, fig4, fig5, fig6):
        fig(recs, summary, a.out)


if __name__ == "__main__":
    main()
