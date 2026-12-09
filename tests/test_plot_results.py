"""Smoke tests for src/plot_results.py on synthetic records: partial results must give notes, not crashes."""
import json
import sys

import pytest

import analyze
import plot_results
from test_analyze import make_rec

FIGURES = ("fig1_e1_sweep", "fig2_e2_delay", "fig3_norm_groups", "fig4_norm_vs_val", "fig5_e3_intervention", "fig6_e4_timescale")


def render(tmp_path, monkeypatch, capsys, recs, summary_of=None):
    for r in recs:
        (tmp_path / "runs" / r["exp"]).mkdir(parents=True, exist_ok=True)
        (tmp_path / "runs" / r["exp"] / f"{r['run_id']}.json").write_text(json.dumps(r), encoding="utf-8")
    (tmp_path / "runs").mkdir(exist_ok=True)
    summary = analyze.clean(analyze.build_summary(recs if summary_of is None else summary_of))
    (tmp_path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["plot_results.py", "--runs", str(tmp_path / "runs"), "--summary", str(tmp_path / "summary.json"),
                                      "--out", str(tmp_path / "figures")])
    plot_results.main()
    return capsys.readouterr().out


def test_partial_results_draw_what_they_can_and_print_notes(tmp_path, monkeypatch, capsys):
    recs = [make_rec(f"e1_wd1_s{s}", train=[(300, 1.0)], val=[(900, 0.6), (1100, 1.0)]) for s in range(3)]
    recs += [make_rec("e1_wd0_s0", train=[(300, 1.0)], val=[(100, 0.02)])]
    recs += [make_rec(f"e3_a{a:g}_s0", train=[(300, 1.0)], val=[(900, 0.95 if a < 0.4 else 0.03)]) for a in (0.35, 0.5)]
    out = render(tmp_path, monkeypatch, capsys, recs)
    for name in FIGURES:
        assert (tmp_path / "figures" / f"{name}.png").stat().st_size > 5000, name
    assert "note: fig1: no E1 runs finished for wd = 0.1" in out
    assert "note: fig2: no E2 runs finished for wd = 0.3" in out
    assert "excluded from the fit (incomplete: 3 of 10 runs finished)" in out
    assert out.isascii()


def test_no_runs_skips_every_figure(tmp_path, monkeypatch, capsys):
    out = render(tmp_path, monkeypatch, capsys, [])
    assert not list((tmp_path / "figures").glob("*.png"))
    for n in range(1, 7):
        assert f"fig{n} skipped" in out


def test_a_stale_summary_is_refused(tmp_path, monkeypatch, capsys):
    recs = [make_rec("e1_wd1_s0"), make_rec("e1_wd1_s1")]
    with pytest.raises(SystemExit, match="run src/analyze.py first"):
        render(tmp_path, monkeypatch, capsys, recs, summary_of=recs[:1])
