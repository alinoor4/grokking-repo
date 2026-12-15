"""Render an uncluttered static GitHub Pages site in docs/ from results/summary.json.

    python src/render_pages.py           # write docs/index.html, docs/.nojekyll, docs/figures/*
    python src/render_pages.py --check   # exit 1 if any file in docs/ is missing or out of date
"""
import argparse
import html
import json
import shutil
import sys
from pathlib import Path

import render_readme

REPO = Path(__file__).resolve().parents[1]
FIGURES = (
    "fig1_e1_sweep.png",
    "fig2_e2_delay.png",
    "fig3_norm_groups.png",
    "fig4_norm_vs_val.png",
    "fig5_e3_intervention.png",
    "fig6_e4_timescale.png",
)
TITLE = "Grokking on Modular Division: Time to Generalize Scales as 1/(lr\u00b7wd), and Pinning the Weight Norm Can Induce It"
REPO_URL = "https://github.com/alinoor4/grokking-repo"

CSS = """
:root {
  --bg: #fafaf8;
  --surface: #ffffff;
  --surface-soft: #f3f4f6;
  --ink: #171b20;
  --muted: #555e6a;
  --border: #e5e7eb;
  --accent: #005a8d;
  --accent-soft: #eef6fb;
  --warn-border: #d97706;
  --held: #166534;
  --held-bg: #ecfdf3;
  --failed: #991b1b;
  --failed-bg: #fef2f2;
  --radius: 10px;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  font-size: 16px;
  line-height: 1.65;
  -webkit-font-smoothing: antialiased;
}
code, pre, .mono {
  font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-variant-numeric: tabular-nums;
}
code {
  background: var(--surface-soft);
  padding: 0.14em 0.38em;
  border-radius: 5px;
  font-size: 0.87em;
}
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
.nav {
  position: sticky;
  top: 0;
  z-index: 20;
  background: rgba(250, 250, 248, 0.92);
  backdrop-filter: blur(8px);
  border-bottom: 1px solid var(--border);
}
.nav-inner {
  max-width: 960px;
  margin: 0 auto;
  padding: 0.75rem 1.25rem;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  flex-wrap: wrap;
}
.nav-brand {
  font-weight: 600;
  font-size: 0.92rem;
  color: var(--ink);
  letter-spacing: -0.01em;
}
.nav-links {
  display: flex;
  flex-wrap: wrap;
  gap: 1.05rem;
  font-size: 0.88rem;
}
.nav-links a { color: var(--muted); font-weight: 500; }
.nav-links a:hover { color: var(--ink); text-decoration: none; }
.container {
  max-width: 960px;
  margin: 0 auto;
  padding: 2.5rem 1.25rem 4.5rem;
}
.hero { margin-bottom: 2.4rem; }
.eyebrow {
  font-size: 0.8rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--accent);
  margin-bottom: 0.65rem;
}
h1 {
  font-family: "Newsreader", Georgia, "Times New Roman", serif;
  font-size: clamp(1.9rem, 3.6vw, 2.65rem);
  line-height: 1.16;
  letter-spacing: -0.02em;
  margin: 0 0 1rem;
  max-width: 24ch;
}
h2 {
  font-family: "Newsreader", Georgia, "Times New Roman", serif;
  font-size: 1.55rem;
  line-height: 1.25;
  margin: 3.1rem 0 0.65rem;
  padding-top: 1.5rem;
  border-top: 1px solid var(--border);
}
h3 {
  font-size: 1.02rem;
  font-weight: 600;
  margin: 1.4rem 0 0.5rem;
}
.lead {
  color: var(--muted);
  font-size: 1.05rem;
  max-width: 66ch;
  margin: 0 0 1.25rem;
}
.prose { max-width: 66ch; color: #2b313a; margin: 0 0 1rem; }
.actions { display: flex; flex-wrap: wrap; gap: 0.65rem; align-items: center; }
.btn {
  display: inline-flex;
  align-items: center;
  padding: 0.48rem 0.9rem;
  border-radius: 7px;
  font-size: 0.88rem;
  font-weight: 500;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--ink);
}
.btn:hover { border-color: #cbd5e1; text-decoration: none; }
.btn-primary { background: var(--ink); color: #ffffff; border-color: var(--ink); }
.btn-primary:hover { background: #2c333d; }
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(205px, 1fr));
  gap: 0.9rem;
  margin: 1.5rem 0 2rem;
}
.kpi {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 1rem 1.05rem;
}
.kpi-label {
  font-size: 0.78rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--muted);
}
.kpi-value {
  font-family: "Newsreader", Georgia, serif;
  font-size: 1.7rem;
  font-weight: 600;
  line-height: 1.2;
  margin: 0.3rem 0 0.25rem;
  font-variant-numeric: tabular-nums;
}
.kpi-sub { font-size: 0.83rem; color: var(--muted); line-height: 1.4; }
.callout {
  background: var(--surface);
  border: 1px solid var(--border);
  border-left: 3px solid var(--warn-border);
  border-radius: var(--radius);
  padding: 1.1rem 1.25rem;
  margin: 1.5rem 0;
}
.callout-title { font-weight: 600; margin: 0 0 0.5rem; font-size: 0.96rem; }
.callout ul { margin: 0; padding-left: 1.15rem; color: #2b313a; }
.callout li { margin-bottom: 0.35rem; font-size: 0.93rem; }
.fig-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 0.9rem;
  margin: 1.15rem 0;
}
.fig-card img {
  width: 100%;
  height: auto;
  display: block;
  border-radius: 6px;
  cursor: zoom-in;
}
.fig-cap {
  font-size: 0.85rem;
  color: var(--muted);
  margin: 0.65rem 0.2rem 0.1rem;
  line-height: 1.45;
}
details {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 0.75rem 1rem;
  margin: 1rem 0 1.35rem;
}
summary {
  cursor: pointer;
  font-weight: 500;
  font-size: 0.92rem;
  color: var(--accent);
  user-select: none;
}
details[open] summary { margin-bottom: 0.85rem; }
.table-wrap { overflow-x: auto; margin: 0.65rem 0; }
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.85rem;
  font-variant-numeric: tabular-nums;
  background: var(--surface);
}
th, td {
  text-align: left;
  padding: 0.52rem 0.65rem;
  border-bottom: 1px solid var(--border);
  vertical-align: top;
}
th {
  font-size: 0.77rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--muted);
  background: var(--surface-soft);
  white-space: nowrap;
}
tr:last-child td { border-bottom: 0; }
.card-table {
  border: 1px solid var(--border);
  border-radius: var(--radius);
  overflow: hidden;
  margin: 1rem 0;
}
.pill {
  display: inline-block;
  padding: 0.12rem 0.52rem;
  border-radius: 999px;
  font-size: 0.76rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.03em;
}
.pill-held { background: var(--held-bg); color: var(--held); }
.pill-failed { background: var(--failed-bg); color: var(--failed); }
.filters { display: flex; flex-wrap: wrap; gap: 0.45rem; margin: 0.8rem 0 0.9rem; }
.filter-btn {
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--muted);
  padding: 0.34rem 0.78rem;
  border-radius: 999px;
  font-size: 0.83rem;
  font-weight: 500;
  cursor: pointer;
}
.filter-btn.active {
  background: var(--ink);
  color: #ffffff;
  border-color: var(--ink);
}
.two-col {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
  gap: 1rem;
  margin: 1rem 0;
}
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 1.05rem 1.2rem;
}
.card ul { margin: 0.4rem 0 0; padding-left: 1.15rem; font-size: 0.91rem; color: #2b313a; }
.card li { margin-bottom: 0.4rem; }
pre {
  background: #171b20;
  color: #f3f4f6;
  padding: 1rem 1.15rem;
  border-radius: var(--radius);
  overflow-x: auto;
  font-size: 0.84rem;
  line-height: 1.55;
}
.note { font-size: 0.84rem; color: var(--muted); margin: 0.4rem 0 0.8rem; }
.refs { padding-left: 1.2rem; font-size: 0.92rem; color: #2b313a; }
.refs li { margin-bottom: 0.45rem; }
footer {
  margin-top: 3rem;
  padding-top: 1.25rem;
  border-top: 1px solid var(--border);
  font-size: 0.84rem;
  color: var(--muted);
}
.lightbox {
  position: fixed;
  inset: 0;
  z-index: 50;
  background: rgba(15, 18, 22, 0.82);
  display: none;
  align-items: center;
  justify-content: center;
  padding: 1.5rem;
}
.lightbox.open { display: flex; }
.lightbox-inner {
  max-width: 1120px;
  max-height: 92vh;
  background: #ffffff;
  border-radius: 10px;
  padding: 0.9rem;
  display: flex;
  flex-direction: column;
  gap: 0.55rem;
}
.lightbox-inner img { max-width: 100%; max-height: 80vh; object-fit: contain; }
.lightbox-bar { display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem; }
.lightbox-cap { font-size: 0.85rem; color: var(--muted); }
.lightbox-close {
  border: 1px solid var(--border);
  background: var(--surface-soft);
  color: var(--ink);
  border-radius: 6px;
  padding: 0.25rem 0.65rem;
  cursor: pointer;
  font-size: 0.84rem;
}
.hidden { display: none; }
"""

JS = """
(function () {
  var buttons = document.querySelectorAll(".filter-btn");
  var rows = document.querySelectorAll("tr[data-status]");
  buttons.forEach(function (btn) {
    btn.addEventListener("click", function () {
      var want = btn.getAttribute("data-filter");
      buttons.forEach(function (b) { b.classList.toggle("active", b === btn); });
      rows.forEach(function (r) {
        var show = want === "all" || r.getAttribute("data-status") === want;
        r.classList.toggle("hidden", !show);
      });
    });
  });

  var box = document.getElementById("lightbox");
  var boxImg = document.getElementById("lightbox-img");
  var boxCap = document.getElementById("lightbox-cap");
  var closeBtn = document.getElementById("lightbox-close");
  function closeBox() { box.classList.remove("open"); }
  document.querySelectorAll(".fig-card img").forEach(function (img) {
    img.addEventListener("click", function () {
      boxImg.src = img.src;
      boxImg.alt = img.alt;
      var cap = img.parentElement.querySelector(".fig-cap");
      boxCap.textContent = cap ? cap.textContent : img.alt;
      box.classList.add("open");
    });
  });
  closeBtn.addEventListener("click", closeBox);
  box.addEventListener("click", function (e) { if (e.target === box) closeBox(); });
  document.addEventListener("keydown", function (e) { if (e.key === "Escape") closeBox(); });
})();
"""


def _esc(s):
    return html.escape(str(s), quote=True)


def _table(headers, rows, card=False):
    th = "".join(f"<th>{_esc(h)}</th>" for h in headers)
    trs = []
    for row in rows:
        if isinstance(row, dict):
            attrs = " ".join(f'{k}="{_esc(v)}"' for k, v in row.get("attrs", {}).items())
            cells = row["cells"]
            trs.append(f"<tr {attrs}>{''.join(cells)}</tr>")
        else:
            trs.append(f"<tr>{''.join(f'<td>{_esc(c)}</td>' for c in row)}</tr>")
    cls = 'table-wrap card-table' if card else 'table-wrap'
    return f'<div class="{cls}"><table><thead><tr>{th}</tr></thead><tbody>{"".join(trs)}</tbody></table></div>'


def _fig(name, alt, caption):
    return (
        f'<figure class="fig-card">'
        f'<img src="figures/{_esc(name)}" alt="{_esc(alt)}" loading="lazy">'
        f'<figcaption class="fig-cap">{_esc(caption)}</figcaption>'
        f'</figure>'
    )


def render_html(s, pred_rows):
    c, p = s["coverage"], s["provenance"]
    init = s["init_norms"]
    m1 = s["mechanics"]["wd=1"]
    e1 = s["aggregates"]["e1"]
    e2 = s["aggregates"]["e2"]
    e3 = s["e3"]
    ts = s["timescale"]
    fit = ts["fit"]
    preds = s["predictions"]
    held = sum(1 for v in preds.values() if v["status"] == "held")
    failed = sum(1 for v in preds.values() if v["status"] == "failed")
    evaluable = sum(1 for v in preds.values() if v["status"] != "not evaluable")
    th = render_readme._tier_hours(s)

    wd0_finals = [r["final_norms"]["total"] for r in s["runs"].values() if r["exp"] == "e1" and r["wd"] == 0]
    wd1_finals = [r["final_norms"]["total"] for r in s["runs"].values() if r["exp"] == "e1" and r["wd"] == 1]

    e1_rows = []
    for wd in (0, 0.1, 0.3, 1, 3):
        a = e1[f"lr=0.001,wd={wd:g}"]
        e1_rows.append([
            f"{wd:g}", str(a["n"]), render_readme._fmt_censored(a["t_train99"]),
            render_readme._fmt_censored(a["t_val50"]), render_readme._fmt_censored(a["t_val90"]),
            render_readme._fmt_censored(a["t_val99"]), render_readme._fmt_censored(a["delay_ratio"], dec=3),
            render_readme._fmt_acc_range(a["final_train_acc"]), render_readme._fmt_acc_range(a["final_val_acc"]),
        ])

    e2_rows = []
    for exp_name, wd, a in (("E1", 1, e1["lr=0.001,wd=1"]), ("E2", 0.3, e2["lr=0.001,wd=0.3"]),
                            ("E2", 0.1, e2["lr=0.001,wd=0.1"]), ("E2", 0, e2["lr=0.001,wd=0"])):
        e2_rows.append([
            exp_name, f"{wd:g}", str(a["budget"]), str(a["n"]),
            render_readme._fmt_censored(a["t_train99"]), render_readme._fmt_censored(a["t_val50"]),
            render_readme._fmt_censored(a["t_val90"]), render_readme._fmt_censored(a["t_val99"]),
            render_readme._fmt_censored(a["delay_ratio"], dec=3),
            render_readme._fmt_acc_range(a["final_train_acc"]), render_readme._fmt_acc_range(a["final_val_acc"]),
        ])

    e3_rows = []
    for alpha in (1.0, 0.7, 0.5, 0.42, 0.35, 0.25, 0.15):
        row = e3[f"alpha={alpha:g}"]
        e3_rows.append([
            f"{alpha:g}", str(row["n"]), f"{row['pinned_norm']:.2f}",
            render_readme._fmt_acc_range(row["final_val_acc"]), render_readme._fmt_acc_range(row["final_train_acc"]),
            f"{row['n_val_ge_90']}/{row['n']}", f"{row['n_train_ge_99']}/{row['n']}",
            render_readme._fmt_censored(row["t_train99"]), render_readme._fmt_censored(row["t_val50"]),
        ])

    mech_rows = []
    for wd_key in ("wd=0.1", "wd=0.3", "wd=1", "wd=3"):
        m = s["mechanics"][wd_key]
        tn = f"{m['total_norm_at_train99']['mean']:.2f} ({m['total_norm_at_train99']['k']}/{m['n']})" if m["total_norm_at_train99"]["k"] else f"0/{m['n']}"
        vn = f"{m['total_norm_at_val50']['mean']:.2f} ({m['total_norm_at_val50']['k']}/{m['n']})" if m["total_norm_at_val50"]["k"] else f"0/{m['n']}"
        mech_rows.append([
            wd_key.split("=")[1], str(m["n"]),
            *(render_readme._fmt_emb_ratio(m, step_s) for step_s in ("500", "1000", "1500", "2000", "3000", "5999")),
            f"{m['head_norm']['0']:.2f}", f"{m['head_norm']['5999']:.2f}", tn, vn,
        ])

    norm_g = s["norm_at_generalization"]
    ng_rows = []
    for lbl, key in (("wd = 0.1 (E2)", "wd=0.1"), ("wd = 0.3 (E2)", "wd=0.3"), ("wd = 0.5 (E4)", "wd=0.5"),
                     ("wd = 1 (E1)", "wd=1"), ("wd = 2 (E4)", "wd=2"), ("Pooled (lr = 1e-3)", "pooled")):
        b = norm_g[key]
        ns = b["norms"]
        tot = ns["total"]
        ng_rows.append([
            lbl, str(b["n"]), f"{tot['mean']:.2f} ({tot['min']:.2f}-{tot['max']:.2f})",
            f"{ns['embedding']['mean']:.2f}", f"{ns['head']['mean']:.2f}", f"{ns['layernorm']['mean']:.2f}",
            f"{ns['attention']['mean']:.2f}", f"{ns['mlp']['mean']:.2f}", f"{ns['positional']['mean']:.2f}",
        ])

    pair_rows = []
    for g in ts["same_lr_wd"]:
        cfgs = ", ".join(cfg["config"] for cfg in g["configs"])
        ks = ", ".join(f"{cfg['k_reached']}/{cfg['n']}" for cfg in g["configs"])
        means = ", ".join("--" if cfg["mean_t_val99"] is None else str(cfg["mean_t_val99"]) for cfg in g["configs"])
        r = g["ratio_wd_le_1"]
        r_str = "--" if r is None else f"{r['ratio']:.3f}" + ("" if r["exact"] else " (lower bound)")
        pair_rows.append([f"{g['lr_wd']:g}", cfgs, ks, means, r_str])

    e4_rows = []
    for cfg in ts["configs"]:
        agg = s["aggregates"][cfg["experiment"]][cfg["config"]]
        t_str = str(cfg["mean_t_val99"]) if cfg["mean_t_val99"] is not None else f">= {cfg['mean_t_val99_lower_bound']}"
        status = "included" if cfg["included"] else f"excluded ({cfg['reason']})"
        e4_rows.append([
            cfg["experiment"].upper(), f"{cfg['lr']:g}", f"{cfg['wd']:g}", f"{cfg['lr_wd']:g}",
            f"{round(1 / (cfg['lr'] * cfg['wd'])):.0f}", str(cfg["n"]), f"{cfg['k_reached']}/{cfg['n']}",
            str(cfg["budget"]), t_str, render_readme._fmt_acc_range(agg["final_val_acc"]), status,
        ])

    pred_table_rows = []
    for pid in sorted(preds, key=lambda x: int(x[1:])):
        exp, desc, conf = pred_rows[pid]
        entry = preds[pid]
        st = entry["status"]
        measured_raw = entry.get("measured", {"missing_runs": entry.get("missing_runs", [])})
        measured = render_readme._fmt_measured_pred(pid, st, measured_raw)
        pill_cls = "pill-held" if st == "held" else "pill-failed"
        pred_table_rows.append({
            "attrs": {"data-status": st},
            "cells": [
                f"<td><strong>{_esc(pid)}</strong></td>",
                f"<td>{_esc(exp)}</td>",
                f"<td>{_esc(desc)}</td>",
                f"<td>{_esc(conf)}</td>",
                f'<td><span class="pill {pill_cls}">{_esc(st)}</span></td>',
                f'<td class="mono">{_esc(measured)}</td>',
            ],
        })

    e1_wd1 = e1["lr=0.001,wd=1"]
    e2_wd03, e2_wd01, e2_wd0 = e2["lr=0.001,wd=0.3"], e2["lr=0.001,wd=0.1"], e2["lr=0.001,wd=0"]
    sl = fit["slope"]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{_esc(TITLE)}</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&family=Newsreader:opsz,wght@6..72,500;6..72,600&display=swap" rel="stylesheet">
  <style>{CSS}</style>
</head>
<body>
  <nav class="nav">
    <div class="nav-inner">
      <a class="nav-brand" href="#top">Grokking Study &middot; mod 97</a>
      <div class="nav-links">
        <a href="#overview">Overview</a>
        <a href="#sweep">Sweep &amp; Delay</a>
        <a href="#norm">Norm &amp; E3</a>
        <a href="#timescale">Timescale</a>
        <a href="#predictions">Predictions</a>
        <a href="#reproduce">Reproduce</a>
        <a href="{_esc(REPO_URL)}">GitHub &#8599;</a>
      </div>
    </div>
  </nav>

  <main class="container" id="top">
    <header class="hero">
      <div class="eyebrow">Empirical &amp; Interventional Study &middot; a / b mod 97 &middot; {c['finished']} CPU Runs ({c['cpu_hours']:.2f}h)</div>
      <h1>{_esc(TITLE)}</h1>
      <p class="lead">
        A multi-seed study of grokking (<a href="https://arxiv.org/abs/2201.02177">Power et al. 2022</a>) on modular division
        <code>a / b = c (mod 97)</code> across {c['finished']} single-thread CPU runs. Under AdamW, generalization time scales inversely
        with <code>lr &middot; wd</code>, while removing weight decay and pinning the total L2 norm induces generalization inside a narrow norm band.
      </p>
      <div class="actions">
        <a class="btn btn-primary" href="{_esc(REPO_URL)}">View repository on GitHub</a>
        <a class="btn" href="{_esc(REPO_URL)}/blob/main/PREDICTIONS.md">Pre-registered PREDICTIONS.md</a>
        <a class="btn" href="{_esc(REPO_URL)}/blob/main/results/summary.json">summary.json</a>
      </div>
    </header>

    <section id="overview">
      <div class="kpi-grid">
        <div class="kpi">
          <div class="kpi-label">Timescale slope (E4)</div>
          <div class="kpi-value">{sl['estimate']:.3f}</div>
          <div class="kpi-sub">95% t-CI [{sl['ci95_t'][0]:.3f}, {sl['ci95_t'][1]:.3f}] across {fit['n_configs']} complete configs ({fit['n_points']} runs)</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Median delay ratio</div>
          <div class="kpi-value">{e1_wd1['delay_ratio']['median']:.3f}&times; &rarr; {e2_wd01['delay_ratio']['median']:.3f}&times;</div>
          <div class="kpi-sub"><code>t_val99 / t_train99</code> grows from <code>wd = 1</code> ({e1_wd1['n']} seeds) to <code>wd = 0.1</code> ({e2_wd01['n']} seeds)</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">E3 norm-pinned peak</div>
          <div class="kpi-value">{e3['alpha=0.35']['final_val_acc']['mean']:.4f}</div>
          <div class="kpi-sub">mean val acc at <code>alpha = 0.35</code>, <code>wd = 0</code> ({e3['alpha=0.35']['n_val_ge_90']}/{e3['alpha=0.35']['n']} &ge; 0.90)</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Pre-registered</div>
          <div class="kpi-value">{held} / {evaluable} held</div>
          <div class="kpi-sub">{failed} failed in E3 (P10&ndash;P12); 0 dropped or un-evaluable</div>
        </div>
      </div>

      <div class="callout">
        <div class="callout-title">Why v1&rsquo;s &ldquo;direct evidence&rdquo; claim was withdrawn</div>
        <ul>
          <li><strong>Mostly mechanical embedding decay:</strong> Across {init['n_seeds']} initializations, the token embedding starts at mean L2 norm {init['norms']['embedding']['mean']:.2f} of {init['norms']['total']['mean']:.2f} total ({100 * init['embedding_sq_ratio']['mean']:.1f}% of initial squared norm). At <code>wd = 1</code>, it tracks AdamW&rsquo;s decay-only reference closely through step 2000 ({m1['embedding_ratio']['1000']:.3f} at 1000, {m1['embedding_ratio']['2000']:.3f} at 2000) while the output head grows from {m1['head_norm']['0']:.2f} to {m1['head_norm']['5999']:.2f}.</li>
          <li><strong>Correlation is not mechanism:</strong> At <code>wd = 0</code>, total norm rises to [{min(wd0_finals):.2f}, {max(wd0_finals):.2f}] with mean val acc {e1['lr=0.001,wd=0']['final_val_acc']['mean']:.4f}; at <code>wd = 1</code>, it drops to [{min(wd1_finals):.2f}, {max(wd1_finals):.2f}]. E3 tests total norm directly at <code>wd = 0</code>.</li>
          <li><strong>Short plateau at <code>wd = 1</code>:</strong> Median delay ratio in E1 is only {e1_wd1['delay_ratio']['median']:.3f}; the long memorization plateau emerges at weaker decay in E2 ({e2_wd03['delay_ratio']['median']:.3f} at <code>wd = 0.3</code>, {e2_wd01['delay_ratio']['median']:.3f} at <code>wd = 0.1</code>).</li>
        </ul>
      </div>
    </section>

    <section id="sweep">
      <h2>Weight decay &amp; generalization delay (E1 &amp; E2)</h2>
      <p class="prose">
        In E1 (6000 steps, 35 runs), all {e1_wd1['n']} seeds at <code>wd = 1</code> generalize with mean <code>t_val99 = {e1_wd1['t_val99']['mean']}</code> steps
        (95% CI [{e1_wd1['t_val99']['ci95'][0]}, {e1_wd1['t_val99']['ci95'][1]}], &plusmn; 100 steps eval resolution), whereas <code>wd = 0</code> ({e1['lr=0.001,wd=0']['t_val50']['k']}/{e1['lr=0.001,wd=0']['n']})
        and <code>wd = 0.1</code> ({e1['lr=0.001,wd=0.1']['t_val50']['k']}/{e1['lr=0.001,wd=0.1']['n']}) memorize without generalizing and <code>wd = 3</code> fails to fit training
        (mean final train acc {e1['lr=0.001,wd=3']['final_train_acc']['mean']:.4f}). Given longer budgets in E2 (9 runs, early stopping after 5 consecutive evals &ge; 0.99),
        all seeds at <code>wd = 0.3</code> ({e2_wd03['t_val99']['mean']} steps) and <code>wd = 0.1</code> ({e2_wd01['t_val99']['mean']} steps) generalize while <code>wd = 0</code> remains near chance through 30000 steps (mean val acc {e2_wd0['final_val_acc']['mean']:.4f}).
      </p>
      {_fig("fig1_e1_sweep.png", "E1 training and validation accuracy curves", "E1 (lr = 1e-3, 6000 steps): lines show mean over seeds and shaded bands show min-max over seeds.")}
      {_fig("fig2_e2_delay.png", "E1 and E2 per-seed trajectories on log steps", "One thin line per seed (no averaging, no bands). E2 runs stop early after 5 consecutive evals >= 0.99.")}
      <details>
        <summary>Show E1 &amp; E2 summary tables (step times with 95% t-CIs; accuracies as mean and min-max)</summary>
        <h3>E1: 6000-step weight-decay sweep</h3>
        {_table(["wd", "n", "t_train99", "t_val50", "t_val90", "t_val99", "delay_ratio", "Train acc (5999)", "Val acc (5999)"], e1_rows)}
        <h3>E2: Extended budgets with early stopping</h3>
        {_table(["Exp", "wd", "Budget", "n", "t_train99", "t_val50", "t_val90", "t_val99", "delay_ratio", "Train acc at stop / end", "Val acc at stop / end"], e2_rows)}
        <p class="note">For E2 runs that stopped early (5 consecutive evals &ge; 0.99), final accuracy is the value at the stop step.</p>
      </details>
    </section>

    <section id="norm">
      <h2>Weight-norm composition &amp; E3 norm-pinning intervention</h2>
      <p class="prose">
        With <code>lr &middot; wd = 1e-3</code>, AdamW alone shrinks every weight by a factor of <code>e</code> about every 1000 steps, and the token embedding tracks that curve closely until after generalization.
        All {s['predictions']['P9']['measured']['n_reached_val50']} qualifying E1/E2 runs cross <code>val &ge; 0.5</code> with total norm in [{s['predictions']['P9']['measured']['min_norm']:.2f}, {s['predictions']['P9']['measured']['max_norm']:.2f}], though group composition shifts across <code>wd</code>.
        To test causality in E3 (35 runs, following <a href="https://arxiv.org/abs/2210.01117">Omnigrok</a>), weight decay is set to 0 and after initialization and every optimizer step all parameters are multiplied by one scalar so the total L2 norm equals <code>alpha &times; initial norm</code>.
      </p>
      {_fig("fig3_norm_groups.png", "Per-group weight norms for wd=1 and wd=0", "Group L2 norms (mean over 10 seeds, no bands). Dashed = embedding decay-only reference; dotted = median t_val50 (1700 steps for wd = 1).")}
      {_fig("fig4_norm_vs_val.png", "Validation accuracy against total weight norm", "Decay trajectories (lr = 1e-3, Rule A) plotted against reversed total norm alongside E3 step-5999 endpoints (squares).")}
      {_fig("fig5_e3_intervention.png", "E3 final accuracies vs pinned norm ratio alpha", "Step-5999 accuracy per seed (filled = validation, hollow = training) across alpha values, with E1 wd = 1 and wd = 0 references.")}
      <h3>E3 results by pinned norm ratio (6000 steps, wd = 0)</h3>
      {_table(["alpha", "n", "Pinned norm", "Val acc (5999)", "Train acc (5999)", "val >= 0.9", "train >= 0.99", "t_train99", "t_val50"], e3_rows, card=True)}
      <details>
        <summary>Show parameter-group mechanics &amp; norms at t_val50 tables</summary>
        <h3>E1 embedding / decay-reference ratio and head norm</h3>
        {_table(["wd", "n", "500", "1000", "1500", "2000", "3000", "5999", "head (0)", "head (5999)", "norm @ train99", "norm @ val50"], mech_rows)}
        <p class="note">Cells with decay-only reference below 1% of initial embedding norm are shown as <code>n/a</code>.</p>
        <h3>Group norms at t_val50 across lr = 1e-3 decay runs (Rule A)</h3>
        {_table(["Group", "n", "total (min-max)", "embedding", "head", "layernorm", "attention", "mlp", "positional"], ng_rows)}
      </details>
    </section>

    <section id="timescale">
      <h2>Joint lr &middot; wd timescale (E4)</h2>
      <p class="prose">
        Across the {fit['n_configs']} decay configs where all seeds reach <code>val &ge; 0.99</code> ({fit['n_points']} runs, one point per run under Rule B), log&ndash;log OLS slope of <code>t_val99</code> on
        <code>1 / (lr &middot; wd)</code> is {sl['estimate']:.3f} (95% t-CI [{sl['ci95_t'][0]:.3f}, {sl['ci95_t'][1]:.3f}]; 2,000-sample config-bootstrap 95% CI [{sl['ci95_bootstrap'][0]:.3f}, {sl['ci95_bootstrap'][1]:.3f}]).
        Matched <code>lr &middot; wd</code> pairs with <code>wd &le; 1</code> agree within {ts['same_lr_wd'][0]['ratio_wd_le_1']['ratio']:.3f}&times; and {ts['same_lr_wd'][1]['ratio_wd_le_1']['ratio']:.3f}&times;, while <code>wd = 2</code> breaks the scaling.
      </p>
      {_fig("fig6_e4_timescale.png", "t_val99 vs 1/(lr*wd) on log-log axes", "Small markers = individual runs; large markers = config means. Excluded configs (wd = 2, wd = 3) are hollow at their lower-bound mean.")}
      <h3>Matched lr &middot; wd comparisons (with wd = 2 shown alongside wd &le; 1)</h3>
      {_table(["lr * wd", "Configs", "k/n val >= 0.99", "Mean t_val99", "Ratio (wd <= 1)"], pair_rows, card=True)}
      <details>
        <summary>Show all 11 decay configurations (Rule B)</summary>
        {_table(["Exp", "lr", "wd", "lr * wd", "1 / (lr * wd)", "n", "k/n val >= 0.99", "Budget", "Mean t_val99 (or LB)", "Val acc at stop / end", "Status"], e4_rows)}
        <p class="note">For early-stopped runs, Val acc at stop / end is measured at the stop step rather than the full budget.</p>
      </details>
    </section>

    <section id="predictions">
      <h2>Pre-registered predictions</h2>
      <p class="prose">
        All {len(preds)} predictions were frozen in <a href="{_esc(REPO_URL)}/blob/main/PREDICTIONS.md">PREDICTIONS.md</a> before launching the queue: {held} held and {failed} failed (all three misses occurred in E3, where generalization began earlier at <code>alpha = 0.5</code> and broke down sooner at <code>alpha = 0.25</code> than expected).
      </p>
      <div class="filters">
        <button class="filter-btn active" type="button" data-filter="all">All ({len(preds)})</button>
        <button class="filter-btn" type="button" data-filter="held">Held ({held})</button>
        <button class="filter-btn" type="button" data-filter="failed">Failed ({failed})</button>
      </div>
      {_table(["ID", "Exp", "Prediction", "Confidence", "Outcome", "Measured"], pred_table_rows, card=True)}
    </section>

    <section id="reproduce">
      <h2>Setup, limitations &amp; reproduction</h2>
      <div class="two-col">
        <div class="card">
          <h3>Experimental setup</h3>
          <ul>
            <li><strong>Task &amp; model:</strong> <code>a / b = c (mod 97)</code>, 50/50 split; 2-layer causal transformer (<code>d_model = 64</code>, 4 heads, 29 parameter tensors).</li>
            <li><strong>Optimizer:</strong> AdamW (<code>betas = (0.9, 0.98)</code>), 10-step linear warmup, batch size 512, evaluated every 100 steps (&plusmn; 100 steps eval resolution).</li>
            <li><strong>Compute:</strong> {c['finished']}/{c['planned']} runs ({c['cpu_hours']:.2f} CPU-hours total; Tier 1 {th.get(1, 0):.2f}h, Tier 2 {th.get(2, 0):.2f}h, Tier 3 {th.get(3, 0):.2f}h) on Python {', '.join(p['python'])}, PyTorch {', '.join(p['torch'])}.</li>
            <li><strong>v1 reproduction:</strong> Event times match all 8 v1 runs within &plusmn; 100 steps via <code>check_v1.py</code>; late float32 trajectories diverge across CPUs while matching original v1 code bit-for-bit on this machine.</li>
          </ul>
        </div>
        <div class="card">
          <h3>Limitations</h3>
          <ul>
            <li>Single task (<code>div mod 97</code>), single 50% train split, and single model size (<code>d_model = 64</code>).</li>
            <li>100-step evaluation resolution on all threshold times.</li>
            <li>Small sample sizes per condition (3&ndash;10 seeds).</li>
            <li>Uniform norm projection holds total norm fixed, whereas AdamW decays parameter groups differentially; E3 is consistent with small norm being sufficient in this setup, not the mechanism.</li>
            <li>Euclidean L2 norm is not a universal proxy (<a href="https://arxiv.org/abs/2506.05718">Tikeng Notsawo et al. 2025</a>).</li>
            <li>No mechanistic interpretability analysis (<a href="https://arxiv.org/abs/2301.05217">Nanda et al. 2023</a>).</li>
          </ul>
        </div>
      </div>

      <h3>Reproduce locally</h3>
      <pre>pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt -r requirements-dev.txt

PYTHONUTF8=1 python src/run_grid.py --max-tier 3 --workers 5
PYTHONUTF8=1 python src/check_v1.py
PYTHONUTF8=1 python src/analyze.py
PYTHONUTF8=1 python src/plot_results.py
PYTHONUTF8=1 python src/render_readme.py --check
PYTHONUTF8=1 python src/render_pages.py --check
PYTHONUTF8=1 python -m pytest -m "not slow"</pre>

      <h3>References</h3>
      <ol class="refs">
        <li>Power, A., Burda, Y., Edwards, H., Babuschkin, I., &amp; Misra, V. (2022). <em>Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets.</em> <a href="https://arxiv.org/abs/2201.02177">arXiv:2201.02177</a></li>
        <li>Liu, Z., Michaud, E. J., &amp; Tegmark, M. (2023). <em>Omnigrok: Grokking Beyond Algorithmic Data.</em> <a href="https://arxiv.org/abs/2210.01117">arXiv:2210.01117</a></li>
        <li>Loshchilov, I., &amp; Hutter, F. (2019). <em>Decoupled Weight Decay Regularization.</em> <a href="https://arxiv.org/abs/1711.05101">arXiv:1711.05101</a></li>
        <li>Nanda, N., Chan, L., Lieberum, T., Smith, J., &amp; Steinhardt, J. (2023). <em>Progress measures for grokking via mechanistic interpretability.</em> <a href="https://arxiv.org/abs/2301.05217">arXiv:2301.05217</a></li>
        <li>Tikeng Notsawo, P. J., Dumas, G., &amp; Rabusseau, G. (2025). <em>Grokking Beyond the Euclidean Norm of Model Parameters.</em> <a href="https://arxiv.org/abs/2506.05718">arXiv:2506.05718</a></li>
      </ol>
    </section>

    <footer>
      Generated from <code>results/summary.json</code> and <code>PREDICTIONS.md</code> by <code>src/render_pages.py</code>.
    </footer>
  </main>

  <div class="lightbox" id="lightbox" role="dialog" aria-modal="true">
    <div class="lightbox-inner">
      <div class="lightbox-bar">
        <div class="lightbox-cap" id="lightbox-cap"></div>
        <button class="lightbox-close" id="lightbox-close" type="button">Close</button>
      </div>
      <img id="lightbox-img" src="" alt="">
    </div>
  </div>
  <script>{JS}</script>
</body>
</html>
"""


def check_docs(out_dir, figures_dir, expected_html):
    stale = []
    index_path = out_dir / "index.html"
    if not index_path.exists() or index_path.read_text(encoding="utf-8").replace("\r\n", "\n") != expected_html:
        stale.append("index.html")
    nojekyll = out_dir / ".nojekyll"
    if not nojekyll.exists() or nojekyll.read_bytes() != b"":
        stale.append(".nojekyll")
    for name in FIGURES:
        src, dst = figures_dir / name, out_dir / "figures" / name
        if not dst.exists() or dst.read_bytes() != src.read_bytes():
            stale.append(f"figures/{name}")
    return stale


def write_docs(out_dir, figures_dir, expected_html):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    with open(out_dir / "index.html", "w", encoding="utf-8", newline="\n") as f:
        f.write(expected_html)
    (out_dir / ".nojekyll").write_bytes(b"")
    for name in FIGURES:
        shutil.copyfile(figures_dir / name, out_dir / "figures" / name)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(REPO / "docs"))
    ap.add_argument("--summary", default=str(REPO / "results" / "summary.json"))
    ap.add_argument("--predictions", default=str(REPO / "PREDICTIONS.md"))
    ap.add_argument("--figures", default=str(REPO / "figures"))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    out_dir, figures_dir = Path(args.out), Path(args.figures)
    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    pred_rows = render_readme._pred_rows(Path(args.predictions).read_text(encoding="utf-8"))
    expected_html = render_html(summary, pred_rows)

    if args.check:
        stale = check_docs(out_dir, figures_dir, expected_html)
        if stale:
            print("GitHub Pages docs/ is out of date; stale file(s): " + ", ".join(stale))
            sys.exit(1)
        print("GitHub Pages docs/ is up to date")
        return

    write_docs(out_dir, figures_dir, expected_html)
    print(f"wrote {out_dir / 'index.html'} and {len(FIGURES)} figure(s)")


if __name__ == "__main__":
    main()
