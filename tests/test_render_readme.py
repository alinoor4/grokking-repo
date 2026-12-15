"""Tests for src/render_readme.py."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import render_readme


def test_readme_is_up_to_date():
    proc = subprocess.run(
        [sys.executable, str(render_readme.REPO / "src" / "render_readme.py"), "--check"],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_check_detects_stale_block_and_render_fixes_it(tmp_path):
    readme = tmp_path / "README.md"
    shutil.copyfile(render_readme.REPO / "README.md", readme)
    text = readme.read_text(encoding="utf-8")
    corrupted = text.replace("<!-- BEGIN GENERATED: headline -->\n", "<!-- BEGIN GENERATED: headline -->\nstale!\n", 1)
    assert corrupted != text
    readme.write_text(corrupted, encoding="utf-8")

    check_cmd = [sys.executable, str(render_readme.REPO / "src" / "render_readme.py"), "--readme", str(readme), "--check"]
    bad = subprocess.run(check_cmd, capture_output=True, text=True, check=False)
    assert bad.returncode == 1
    assert "headline" in bad.stdout

    fix = subprocess.run(check_cmd[:-1], capture_output=True, text=True, check=False)
    assert fix.returncode == 0
    ok = subprocess.run(check_cmd, capture_output=True, text=True, check=False)
    assert ok.returncode == 0


def test_unknown_block_raises():
    with pytest.raises(KeyError, match="unknown generated block"):
        render_readme.update_readme("<!-- BEGIN GENERATED: bogus -->\nhi\n<!-- END GENERATED: bogus -->", {"headline": "x"})


def test_fmt_acc_range_uses_min_max():
    assert render_readme._fmt_acc_range({"mean": 0.3143, "min": 0.0751, "max": 0.9751}) == "0.3143 (0.0751-0.9751)"


def test_emb_ratio_masks_below_one_percent():
    row = {
        "decay_factor": {"500": 0.225, "1500": 0.011151, "2000": 0.002482, "5999": 0.0},
        "embedding_ratio": {"500": 1.017, "1500": 1.527, "2000": 4.710, "5999": 680526.962},
    }
    assert render_readme._fmt_emb_ratio(row, "500") == "1.017"
    assert render_readme._fmt_emb_ratio(row, "1500") == "1.527"
    assert render_readme._fmt_emb_ratio(row, "2000") == "n/a"
    assert render_readme._fmt_emb_ratio(row, "5999") == "n/a"
