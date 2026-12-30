"""Tests for src/render_pages.py."""
import re
import subprocess
import sys

import render_pages


def test_pages_are_up_to_date():
    proc = subprocess.run(
        [sys.executable, str(render_pages.REPO / "src" / "render_pages.py"), "--check"],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_pages_html_integrity():
    docs = render_pages.REPO / "docs"
    text = (docs / "index.html").read_text(encoding="utf-8")
    assert render_pages.TITLE in text
    assert "n/a" in text
    assert "NaN" not in text and "None" not in text
    assert "prefers-reduced-motion" in text
    assert "@media (hover: hover)" in text
    assert "tabular-nums" in text
    assert "text-wrap: balance" in text
    assert not re.search(r"\b(proves|clearly|dramatic)\b", text, re.I)
    assert 'href="logo.svg"' in text and (docs / "logo.svg").exists()
    srcs = re.findall(r'src="(figures/[^"]+)"', text)
    assert len(srcs) == len(render_pages.FIGURES)
    for rel in srcs:
        assert (docs / rel).stat().st_size > 5000, rel


def test_pages_check_detects_stale_html(tmp_path):
    docs = tmp_path / "docs"
    cmd = [sys.executable, str(render_pages.REPO / "src" / "render_pages.py"), "--out", str(docs)]
    assert subprocess.run(cmd, capture_output=True, text=True, check=False).returncode == 0
    index = docs / "index.html"
    index.write_text(index.read_text(encoding="utf-8") + "\n<!-- stale -->\n", encoding="utf-8")

    bad = subprocess.run(cmd + ["--check"], capture_output=True, text=True, check=False)
    assert bad.returncode == 1
    assert "index.html" in bad.stdout

    assert subprocess.run(cmd, capture_output=True, text=True, check=False).returncode == 0
    assert subprocess.run(cmd + ["--check"], capture_output=True, text=True, check=False).returncode == 0
