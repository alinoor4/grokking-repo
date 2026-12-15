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
  --bg: #fcfcfc;
  --surface: #ffffff;
  --inset: #f7f7f5;
  --ink: #111111;
  --secondary: #5c6370;
  --muted: #8a9099;
  --line: rgba(0, 0, 0, 0.08);
  --line-strong: rgba(0, 0, 0, 0.14);
  --shadow-card: 0 0 0 1px rgba(0, 0, 0, 0.06), 0 1px 2px rgba(0, 0, 0, 0.03), 0 6px 16px -4px rgba(0, 0, 0, 0.04);
  --shadow-soft: 0 1px 2px rgba(0, 0, 0, 0.04);
  --held: #15803d;
  --held-dot: #16a34a;
  --held-bg: rgba(22, 163, 74, 0.09);
  --failed: #b91c1c;
  --failed-dot: #dc2626;
  --failed-bg: rgba(220, 38, 38, 0.09);
  --ease-out: cubic-bezier(0.23, 1, 0.32, 1);
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  font-size: 15.5px;
  line-height: 1.65;
  -webkit-font-smoothing: antialiased;
  -moz-osx-font-smoothing: grayscale;
  text-rendering: optimizeLegibility;
}
code, pre, .mono {
  font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-variant-numeric: tabular-nums;
}
code {
  background: var(--inset);
  border: 1px solid var(--line);
  padding: 0.12em 0.36em;
  border-radius: 5px;
  font-size: 0.85em;
}
a { color: var(--ink); text-decoration: underline; text-decoration-color: rgba(0, 0, 0, 0.24); text-underline-offset: 3px; }
button, a, summary {
  -webkit-tap-highlight-color: transparent;
  touch-action: manipulation;
}
.nav {
  position: sticky;
  top: 0;
  z-index: 20;
  background: rgba(252, 252, 252, 0.86);
  backdrop-filter: blur(12px);
  -webkit-backdrop-filter: blur(12px);
  border-bottom: 1px solid var(--line);
}
.nav-inner {
  max-width: 820px;
  margin: 0 auto;
  padding: 0.72rem 1.25rem;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  flex-wrap: wrap;
}
.nav-brand {
  font-weight: 600;
  font-size: 0.88rem;
  letter-spacing: -0.015em;
  text-decoration: none;
}
.nav-links { display: flex; flex-wrap: wrap; gap: 1.05rem; font-size: 0.84rem; }
.nav-links a { color: var(--secondary); font-weight: 500; text-decoration: none; transition: color 150ms var(--ease-out); }
.container { max-width: 820px; margin: 0 auto; padding: 3rem 1.25rem 5rem; }
.eyebrow {
  font-size: 0.77rem;
  font-weight: 500;
  letter-spacing: 0.02em;
  color: var(--muted);
  margin-bottom: 0.85rem;
  font-variant-numeric: tabular-nums;
}
h1 {
  font-size: clamp(1.75rem, 3.4vw, 2.35rem);
  font-weight: 600;
  line-height: 1.15;
  letter-spacing: -0.03em;
  text-wrap: balance;
  margin: 0 0 1.05rem;
}
h2 {
  font-size: 1.32rem;
  font-weight: 600;
  line-height: 1.25;
  letter-spacing: -0.02em;
  text-wrap: balance;
  margin: 4rem 0 0.7rem;
  padding-top: 2rem;
  border-top: 1px solid var(--line);
}
h3 {
  font-size: 0.94rem;
  font-weight: 600;
  letter-spacing: -0.01em;
  margin: 1.5rem 0 0.55rem;
}
.lead {
  color: var(--secondary);
  font-size: 1.03rem;
  line-height: 1.62;
  max-width: 64ch;
  text-wrap: pretty;
  margin: 0 0 1.4rem;
}
.prose {
  max-width: 64ch;
  color: #2f353d;
  text-wrap: pretty;
  margin: 0 0 1.15rem;
}
.actions { display: flex; flex-wrap: wrap; gap: 0.55rem; align-items: center; }
.btn {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  padding: 0.44rem 0.85rem;
  border-radius: 8px;
  font-size: 0.84rem;
  font-weight: 500;
  text-decoration: none;
  border: 1px solid var(--line-strong);
  background: var(--surface);
  color: var(--ink);
  box-shadow: var(--shadow-soft);
  transition: transform 150ms var(--ease-out), border-color 150ms var(--ease-out), background 150ms var(--ease-out);
}
.btn-primary { background: var(--ink); color: #ffffff; border-color: var(--ink); }
.btn:active, .copy-btn:active, .seg-btn:active, .lightbox-close:active { transform: scale(0.97); }
.kpi-strip {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  border-top: 1px solid var(--line);
  border-bottom: 1px solid var(--line);
  margin: 2.35rem 0 2rem;
  font-variant-numeric: tabular-nums;
}
.kpi { padding: 1.05rem 1rem 1.05rem 0; }
.kpi + .kpi { padding-left: 1rem; border-left: 1px solid var(--line); }
.kpi-label { font-size: 0.76rem; font-weight: 500; color: var(--muted); }
.kpi-value { font-size: 1.45rem; font-weight: 600; letter-spacing: -0.025em; line-height: 1.25; margin: 0.28rem 0 0.22rem; }
.kpi-sub { font-size: 0.79rem; color: var(--secondary); line-height: 1.4; }
.callout {
  background: var(--inset);
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 1.15rem 1.3rem;
  margin: 1.5rem 0;
}
.callout-title { font-weight: 600; font-size: 0.92rem; letter-spacing: -0.01em; margin: 0 0 0.5rem; }
.callout ul { margin: 0; padding-left: 1.1rem; color: #363c45; }
.callout li { margin-bottom: 0.38rem; font-size: 0.9rem; line-height: 1.55; }
.callout li:last-child { margin-bottom: 0; }
.fig-card {
  background: var(--surface);
  border-radius: 14px;
  padding: 8px;
  box-shadow: var(--shadow-card);
  margin: 1.35rem 0;
}
.fig-card img {
  width: 100%;
  height: auto;
  display: block;
  border-radius: 6px;
  cursor: zoom-in;
}
.fig-cap {
  font-size: 0.82rem;
  color: var(--secondary);
  padding: 0.55rem 0.45rem 0.25rem;
  line-height: 1.45;
}
details {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 0.65rem 1rem;
  margin: 1.1rem 0 1.4rem;
}
summary {
  list-style: none;
  cursor: pointer;
  display: flex;
  align-items: center;
  gap: 0.5rem;
  font-size: 0.87rem;
  font-weight: 500;
  color: var(--ink);
  user-select: none;
}
summary::-webkit-details-marker { display: none; }
.chev { width: 15px; height: 15px; color: var(--muted); transition: transform 180ms var(--ease-out); flex-shrink: 0; }
details[open] .chev { transform: rotate(90deg); }
details[open] summary { margin-bottom: 0.8rem; }
.table-wrap { overflow-x: auto; margin: 0.55rem 0; }
.card-table {
  background: var(--surface);
  border-radius: 12px;
  box-shadow: var(--shadow-card);
  overflow-x: auto;
  margin: 1rem 0;
}
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.83rem;
  font-variant-numeric: tabular-nums;
}
th, td {
  text-align: left;
  padding: 0.54rem 0.7rem;
  border-bottom: 1px solid var(--line);
  vertical-align: top;
}
th {
  font-size: 0.74rem;
  font-weight: 600;
  color: var(--muted);
  background: var(--inset);
  white-space: nowrap;
}
tr:last-child td { border-bottom: 0; }
.pill {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.12rem 0.52rem;
  border-radius: 999px;
  font-size: 0.74rem;
  font-weight: 600;
  white-space: nowrap;
}
.pill::before { content: ""; width: 6px; height: 6px; border-radius: 50%; }
.pill-held { background: var(--held-bg); color: var(--held); }
.pill-held::before { background: var(--held-dot); }
.pill-failed { background: var(--failed-bg); color: var(--failed); }
.pill-failed::before { background: var(--failed-dot); }
.seg {
  position: relative;
  display: inline-flex;
  align-items: center;
  padding: 3px;
  border-radius: 9px;
  background: var(--inset);
  border: 1px solid var(--line);
  margin: 0.5rem 0 0.85rem;
}
.seg-indicator {
  position: absolute;
  top: 3px;
  left: 0;
  height: calc(100% - 6px);
  border-radius: 6px;
  background: var(--surface);
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.08), 0 0 0 1px rgba(0, 0, 0, 0.04);
  transition: transform 200ms var(--ease-out), width 200ms var(--ease-out);
  pointer-events: none;
}
.seg-btn {
  position: relative;
  z-index: 1;
  border: 0;
  background: transparent;
  color: var(--secondary);
  padding: 0.3rem 0.78rem;
  border-radius: 6px;
  font-size: 0.82rem;
  font-weight: 500;
  cursor: pointer;
  transition: color 150ms var(--ease-out), transform 150ms var(--ease-out);
}
.seg-btn.active { color: var(--ink); }
.two-col { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 1rem; margin: 1rem 0 1.4rem; }
.card {
  background: var(--surface);
  border-radius: 12px;
  box-shadow: var(--shadow-card);
  padding: 1.05rem 1.2rem;
}
.card h3 { margin-top: 0; }
.card ul { margin: 0.4rem 0 0; padding-left: 1.1rem; font-size: 0.88rem; color: #363c45; }
.card li { margin-bottom: 0.42rem; }
.code-wrap {
  background: #14171a;
  color: #ebedf0;
  border-radius: 12px;
  box-shadow: var(--shadow-card);
  overflow: hidden;
  margin: 0.75rem 0 1.4rem;
}
.code-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0.5rem 0.75rem 0.5rem 1rem;
  border-bottom: 1px solid rgba(255, 255, 255, 0.08);
  font-size: 0.77rem;
  color: #9ca3af;
}
.copy-btn {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  border: 1px solid rgba(255, 255, 255, 0.14);
  background: rgba(255, 255, 255, 0.05);
  color: #e5e7eb;
  border-radius: 6px;
  padding: 0.24rem 0.55rem;
  font-size: 0.76rem;
  font-weight: 500;
  cursor: pointer;
  transition: background 150ms var(--ease-out), transform 150ms var(--ease-out);
}
.copy-btn svg { width: 13px; height: 13px; transition: transform 150ms var(--ease-out); }
pre {
  margin: 0;
  padding: 0.95rem 1rem;
  overflow-x: auto;
  font-size: 0.81rem;
  line-height: 1.58;
}
.note { font-size: 0.81rem; color: var(--muted); margin: 0.45rem 0 0.7rem; }
.refs { padding-left: 1.15rem; font-size: 0.89rem; color: #2f353d; }
.refs li { margin-bottom: 0.45rem; }
footer { margin-top: 3.5rem; padding-top: 1.25rem; border-top: 1px solid var(--line); font-size: 0.81rem; color: var(--muted); }
.lightbox {
  position: fixed;
  inset: 0;
  z-index: 50;
  background: rgba(15, 17, 20, 0.78);
  backdrop-filter: blur(4px);
  -webkit-backdrop-filter: blur(4px);
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 1.5rem;
  opacity: 0;
  pointer-events: none;
  transition: opacity 180ms var(--ease-out);
}
.lightbox.open { opacity: 1; pointer-events: auto; }
.lightbox-inner {
  max-width: 1080px;
  max-height: 92vh;
  background: var(--surface);
  border-radius: 14px;
  padding: 10px;
  box-shadow: 0 24px 48px rgba(0, 0, 0, 0.28);
  display: flex;
  flex-direction: column;
  gap: 0.55rem;
  transform: scale(0.96);
  transition: transform 180ms var(--ease-out);
}
.lightbox.open .lightbox-inner { transform: scale(1); }
.lightbox-inner img { max-width: 100%; max-height: 80vh; object-fit: contain; border-radius: 6px; }
.lightbox-bar { display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem; padding: 0.2rem 0.35rem; }
.lightbox-cap { font-size: 0.82rem; color: var(--secondary); }
.lightbox-close {
  border: 1px solid var(--line-strong);
  background: var(--inset);
  color: var(--ink);
  border-radius: 6px;
  padding: 0.25rem 0.65rem;
  cursor: pointer;
  font-size: 0.8rem;
  font-weight: 500;
  flex-shrink: 0;
}
.hidden { display: none; }
@media (max-width: 720px) {
  .kpi-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .kpi { padding: 0.9rem 0.75rem; border-bottom: 1px solid var(--line); }
  .kpi:nth-child(odd) { padding-left: 0; border-left: 0; }
  .kpi:nth-child(n+3) { border-bottom: 0; }
}
@media (hover: hover) and (pointer: fine) {
  a:hover { text-decoration-color: var(--ink); }
  .nav-links a:hover { color: var(--ink); }
  .btn:hover { border-color: rgba(0, 0, 0, 0.28); }
  .btn-primary:hover { background: #26292e; border-color: #26292e; }
  .copy-btn:hover { background: rgba(255, 255, 255, 0.12); }
  .seg-btn:hover { color: var(--ink); }
}
@media (prefers-reduced-motion: reduce) {
  html { scroll-behavior: auto; }
  *, *::before, *::after {
    transition-duration: 0.01ms !important;
    animation-duration: 0.01ms !important;
  }
}
"""

JS = """
(function () {
  var seg = document.querySelector(".seg");
  var indicator = document.querySelector(".seg-indicator");
  var buttons = Array.prototype.slice.call(document.querySelectorAll(".seg-btn"));
  var rows = document.querySelectorAll("tr[data-status]");

  function moveIndicator(btn) {
    if (!seg || !indicator || !btn) return;
    var left = btn.offsetLeft;
    indicator.style.width = btn.offsetWidth + "px";
    indicator.style.transform = "translateX(" + left + "px)";
  }

  function applyFilter(want) {
    buttons.forEach(function (b) {
      var active = b.getAttribute("data-filter") === want;
      b.classList.toggle("active", active);
      b.setAttribute("aria-pressed", active ? "true" : "false");
      if (active) moveIndicator(b);
    });
    rows.forEach(function (r) {
      var show = want === "all" || r.getAttribute("data-status") === want;
      r.classList.toggle("hidden", !show);
    });
  }

  buttons.forEach(function (btn) {
    btn.addEventListener("click", function () {
      applyFilter(btn.getAttribute("data-filter"));
    });
  });
  window.addEventListener("resize", function () {
    var active = document.querySelector(".seg-btn.active");
    if (active) moveIndicator(active);
  });
  if (buttons.length) {
    requestAnimationFrame(function () { moveIndicator(buttons[0]); });
  }

  var copyBtn = document.getElementById("copy-cmd");
  var copyText = document.getElementById("repro-code");
  var copyIcon = document.getElementById("copy-icon");
  var checkIcon = document.getElementById("check-icon");
  var copyLabel = document.getElementById("copy-label");
  var copyTimer = 0;

  if (copyBtn && copyText) {
    copyBtn.addEventListener("click", function () {
      var raw = copyText.textContent || "";
      function showCopied() {
        copyIcon.classList.add("hidden");
        checkIcon.classList.remove("hidden");
        copyLabel.textContent = "Copied";
        clearTimeout(copyTimer);
        copyTimer = setTimeout(function () {
          checkIcon.classList.add("hidden");
          copyIcon.classList.remove("hidden");
          copyLabel.textContent = "Copy";
        }, 1800);
      }
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(raw).then(showCopied).catch(showCopied);
      } else {
        var ta = document.createElement("textarea");
        ta.value = raw;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        try { document.execCommand("copy"); } catch (e) {}
        document.body.removeChild(ta);
        showCopied();
      }
    });
  }

  var box = document.getElementById("lightbox");
  var boxImg = document.getElementById("lightbox-img");
  var boxCap = document.getElementById("lightbox-cap");
  var closeBtn = document.getElementById("lightbox-close");
  function closeBox() {
    box.classList.remove("open");
    box.setAttribute("aria-hidden", "true");
  }
  document.querySelectorAll(".fig-card img").forEach(function (img) {
    img.addEventListener("click", function () {
      boxImg.src = img.src;
      boxImg.alt = img.alt;
      var cap = img.parentElement.querySelector(".fig-cap");
      boxCap.textContent = cap ? cap.textContent : img.alt;
      box.classList.add("open");
      box.setAttribute("aria-hidden", "false");
    });
  });
  closeBtn.addEventListener("click", closeBox);
  box.addEventListener("click", function (e) { if (e.target === box) closeBox(); });
  document.addEventListener("keydown", function (e) { if (e.key === "Escape") closeBox(); });
})();
"""

CHEVRON_SVG = '<svg class="chev" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6 3.5l4.5 4.5L6 12.5"/></svg>'
COPY_SVG = '<svg id="copy-icon" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="5.5" y="5.5" width="8" height="8" rx="1.5"/><path d="M3.5 10.5H3a1.5 1.5 0 01-1.5-1.5V3A1.5 1.5 0 013 1.5h6A1.5 1.5 0 0110.5 3v.5"/></svg>'
CHECK_SVG = '<svg id="check-icon" class="hidden" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3.5 8.5l3 3 6-6.5"/></svg>'


def _esc(s):
    return html.escape(str(s), quote=True)


def _table(headers, rows, card=False):
    th = "".join(f"<th>{_esc(h)}</th>" for h in headers)
    trs = []
    for row in rows:
        if isinstance(row, dict):
            attrs = " ".join(f'{k}="{_esc(v)}"' for k, v in row.get("attrs", {}).items())
            trs.append(f"<tr {attrs}>{''.join(row['cells'])}</tr>")
        else:
            trs.append(f"<tr>{''.join(f'<td>{_esc(c)}</td>' for c in row)}</tr>")
    cls = "card-table" if card else "table-wrap"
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
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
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
      <div class="eyebrow">a / b mod 97 &middot; 2-layer transformer &middot; {c['finished']} CPU runs &middot; {c['cpu_hours']:.2f}h</div>
      <h1>{_esc(TITLE)}</h1>
      <p class="lead">
        A multi-seed study of grokking (<a href="https://arxiv.org/abs/2201.02177">Power et al. 2022</a>) on modular division:
        how generalization delay depends on AdamW weight decay, why total parameter norm drops during training,
        and whether constraining that norm alone induces generalization.
      </p>
      <div class="actions">
        <a class="btn btn-primary" href="{_esc(REPO_URL)}">GitHub repository</a>
        <a class="btn" href="{_esc(REPO_URL)}/blob/main/PREDICTIONS.md">Pre-registered predictions</a>
        <a class="btn" href="{_esc(REPO_URL)}/blob/main/results/summary.json">summary.json</a>
      </div>
    </header>

    <section id="overview">
      <div class="kpi-strip">
        <div class="kpi">
          <div class="kpi-label">Timescale slope (E4)</div>
          <div class="kpi-value">{sl['estimate']:.3f}</div>
          <div class="kpi-sub">95% t-CI [{sl['ci95_t'][0]:.3f}, {sl['ci95_t'][1]:.3f}] across {fit['n_configs']} configs ({fit['n_points']} runs)</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Median delay ratio</div>
          <div class="kpi-value">{e1_wd1['delay_ratio']['median']:.3f}&times; &rarr; {e2_wd01['delay_ratio']['median']:.3f}&times;</div>
          <div class="kpi-sub"><code>t_val99 / t_train99</code> from <code>wd = 1</code> ({e1_wd1['n']} seeds) to <code>wd = 0.1</code> ({e2_wd01['n']} seeds)</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">E3 norm-pinned peak</div>
          <div class="kpi-value">{e3['alpha=0.35']['final_val_acc']['mean']:.4f}</div>
          <div class="kpi-sub">mean val acc at <code>alpha = 0.35</code>, <code>wd = 0</code> ({e3['alpha=0.35']['n_val_ge_90']}/{e3['alpha=0.35']['n']} &ge; 0.90)</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Pre-registered</div>
          <div class="kpi-value">{held} / {evaluable} held</div>
          <div class="kpi-sub">{failed} failed in E3 (P10&ndash;P12); 0 dropped</div>
        </div>
      </div>

      <div class="callout">
        <div class="callout-title">Why v1&rsquo;s &ldquo;direct evidence&rdquo; claim was withdrawn</div>
        <ul>
          <li><strong>Mostly mechanical embedding decay:</strong> Across {init['n_seeds']} initializations, the token embedding starts at mean L2 norm {init['norms']['embedding']['mean']:.2f} of {init['norms']['total']['mean']:.2f} total ({100 * init['embedding_sq_ratio']['mean']:.1f}% of initial squared norm). At <code>wd = 1</code>, it tracks AdamW&rsquo;s decay-only reference through step 2000 ({m1['embedding_ratio']['1000']:.3f} at 1000, {m1['embedding_ratio']['2000']:.3f} at 2000) while the output head grows from {m1['head_norm']['0']:.2f} to {m1['head_norm']['5999']:.2f}.</li>
          <li><strong>Correlation is not mechanism:</strong> At <code>wd = 0</code>, total norm rises to [{min(wd0_finals):.2f}, {max(wd0_finals):.2f}] with mean val acc {e1['lr=0.001,wd=0']['final_val_acc']['mean']:.4f}; at <code>wd = 1</code>, it falls to [{min(wd1_finals):.2f}, {max(wd1_finals):.2f}]. E3 tests total norm directly at <code>wd = 0</code>.</li>
          <li><strong>Short plateau at <code>wd = 1</code>:</strong> Median delay ratio in E1 is only {e1_wd1['delay_ratio']['median']:.3f}; the long memorization plateau appears at weaker decay in E2 ({e2_wd03['delay_ratio']['median']:.3f} at <code>wd = 0.3</code>, {e2_wd01['delay_ratio']['median']:.3f} at <code>wd = 0.1</code>).</li>
        </ul>
      </div>
    </section>

    <section id="sweep">
      <h2>Weight decay &amp; generalization delay (E1 &amp; E2)</h2>
      <p class="prose">
        In E1 (6000 steps, 35 runs), all {e1_wd1['n']} seeds at <code>wd = 1</code> generalize with mean <code>t_val99 = {e1_wd1['t_val99']['mean']}</code> steps
        (95% CI [{e1_wd1['t_val99']['ci95'][0]}, {e1_wd1['t_val99']['ci95'][1]}], &plusmn; 100 steps eval resolution), whereas <code>wd = 0</code> ({e1['lr=0.001,wd=0']['t_val50']['k']}/{e1['lr=0.001,wd=0']['n']})
        and <code>wd = 0.1</code> ({e1['lr=0.001,wd=0.1']['t_val50']['k']}/{e1['lr=0.001,wd=0.1']['n']}) memorize without generalizing and <code>wd = 3</code> fails to fit training
        (mean final train acc {e1['lr=0.001,wd=3']['final_train_acc']['mean']:.4f}). With longer budgets in E2 (9 runs, early stopping after 5 consecutive evals &ge; 0.99),
        all seeds at <code>wd = 0.3</code> ({e2_wd03['t_val99']['mean']} steps) and <code>wd = 0.1</code> ({e2_wd01['t_val99']['mean']} steps) generalize while <code>wd = 0</code> stays near chance through 30000 steps (mean val acc {e2_wd0['final_val_acc']['mean']:.4f}).
      </p>
      {_fig("fig1_e1_sweep.png", "E1 training and validation accuracy curves", "E1 (lr = 1e-3, 6000 steps): lines show mean over seeds and shaded bands show min-max over seeds. Click any figure to zoom.")}
      {_fig("fig2_e2_delay.png", "E1 and E2 per-seed trajectories on log steps", "One thin line per seed (no averaging, no bands). E2 runs stop early after 5 consecutive evals >= 0.99.")}
      <details>
        <summary>{CHEVRON_SVG}<span>E1 &amp; E2 summary tables (step times with 95% t-CIs; accuracies as mean and min-max)</span></summary>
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
        With <code>lr &middot; wd = 1e-3</code>, AdamW alone shrinks every weight by a factor of <code>e</code> about every 1000 steps, and the token embedding follows that curve closely until after generalization.
        All {s['predictions']['P9']['measured']['n_reached_val50']} qualifying E1/E2 runs cross <code>val &ge; 0.5</code> with total norm in [{s['predictions']['P9']['measured']['min_norm']:.2f}, {s['predictions']['P9']['measured']['max_norm']:.2f}], though group composition shifts across <code>wd</code>.
        In E3 (35 runs, following <a href="https://arxiv.org/abs/2210.01117">Omnigrok</a>), weight decay is set to 0 and after initialization and every optimizer step all parameters are multiplied by one scalar so the total L2 norm equals <code>alpha &times; initial norm</code>.
      </p>
      {_fig("fig3_norm_groups.png", "Per-group weight norms for wd=1 and wd=0", "Group L2 norms (mean over 10 seeds, no bands). Dashed = embedding decay-only reference; dotted = median t_val50 (1700 steps for wd = 1).")}
      {_fig("fig4_norm_vs_val.png", "Validation accuracy against total weight norm", "Decay trajectories (lr = 1e-3, Rule A) plotted against reversed total norm alongside E3 step-5999 endpoints (squares).")}
      {_fig("fig5_e3_intervention.png", "E3 final accuracies vs pinned norm ratio alpha", "Step-5999 accuracy per seed (filled = validation, hollow = training) across alpha values, with E1 wd = 1 and wd = 0 references.")}
      <h3>E3 results by pinned norm ratio (6000 steps, wd = 0)</h3>
      {_table(["alpha", "n", "Pinned norm", "Val acc (5999)", "Train acc (5999)", "val >= 0.9", "train >= 0.99", "t_train99", "t_val50"], e3_rows, card=True)}
      <details>
        <summary>{CHEVRON_SVG}<span>Parameter-group mechanics &amp; norms at t_val50 tables</span></summary>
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
        <summary>{CHEVRON_SVG}<span>All 11 decay configurations (Rule B)</span></summary>
        {_table(["Exp", "lr", "wd", "lr * wd", "1 / (lr * wd)", "n", "k/n val >= 0.99", "Budget", "Mean t_val99 (or LB)", "Val acc at stop / end", "Status"], e4_rows)}
        <p class="note">For early-stopped runs, Val acc at stop / end is measured at the stop step rather than the full budget.</p>
      </details>
    </section>

    <section id="predictions">
      <h2>Pre-registered predictions</h2>
      <p class="prose">
        All {len(preds)} predictions were frozen in <a href="{_esc(REPO_URL)}/blob/main/PREDICTIONS.md">PREDICTIONS.md</a> before launching the queue: {held} held and {failed} failed (all three misses occurred in E3, where generalization began earlier at <code>alpha = 0.5</code> and broke down sooner at <code>alpha = 0.25</code> than expected).
      </p>
      <div class="seg" role="group" aria-label="Filter predictions by outcome">
        <span class="seg-indicator" aria-hidden="true"></span>
        <button class="seg-btn active" type="button" data-filter="all" aria-pressed="true">All ({len(preds)})</button>
        <button class="seg-btn" type="button" data-filter="held" aria-pressed="false">Held ({held})</button>
        <button class="seg-btn" type="button" data-filter="failed" aria-pressed="false">Failed ({failed})</button>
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

      <div class="code-wrap">
        <div class="code-head">
          <span>Reproduce locally (CPU-only, single-thread workers)</span>
          <button class="copy-btn" id="copy-cmd" type="button">{COPY_SVG}{CHECK_SVG}<span id="copy-label">Copy</span></button>
        </div>
        <pre id="repro-code">pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt -r requirements-dev.txt

PYTHONUTF8=1 python src/run_grid.py --max-tier 3 --workers 5
PYTHONUTF8=1 python src/check_v1.py
PYTHONUTF8=1 python src/analyze.py
PYTHONUTF8=1 python src/plot_results.py
PYTHONUTF8=1 python src/render_readme.py --check
PYTHONUTF8=1 python src/render_pages.py --check
PYTHONUTF8=1 python -m pytest -m "not slow"</pre>
      </div>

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

  <div class="lightbox" id="lightbox" role="dialog" aria-modal="true" aria-hidden="true">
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
