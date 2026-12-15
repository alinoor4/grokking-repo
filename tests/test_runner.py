import json

import pytest

import run_grid
from specs import BASE

TINY = {**BASE, "p": 11, "d_model": 16, "steps": 40, "eval_every": 20}


def spec(run_id, **overrides):
    return {"exp": "t", "run_id": run_id, "tier": 1, "config": {**TINY, **overrides}}


def test_first_call_writes_second_call_skips(tmp_path):
    runs = [spec("t_a"), spec("t_b", seed=1)]
    assert len(run_grid.run_specs(runs, tmp_path)) == 2
    files = sorted(tmp_path.glob("t/*.json"))
    assert [f.name for f in files] == ["t_a.json", "t_b.json"]
    rec = json.loads(files[0].read_text(encoding="utf-8"))
    assert rec["status"] == "finished" and rec["schema"] == 2 and rec["env"]["threads"] == 1
    assert rec["config"] == runs[0]["config"] and rec["result"]["steps_run"] == 40
    before = [f.stat().st_mtime_ns for f in files]
    assert run_grid.run_specs(runs, tmp_path) == []
    assert [f.stat().st_mtime_ns for f in files] == before


def test_changed_config_raises_and_keeps_the_file(tmp_path):
    run_grid.run_specs([spec("t_a")], tmp_path)
    before = (tmp_path / "t" / "t_a.json").read_bytes()
    with pytest.raises(ValueError, match="different config"):
        run_grid.run_specs([spec("t_a", seed=7)], tmp_path)
    assert (tmp_path / "t" / "t_a.json").read_bytes() == before


def test_stale_tmp_is_removed_and_the_run_redone(tmp_path):
    (tmp_path / "t").mkdir()
    (tmp_path / "t" / "t_a.json.tmp").write_text("{broken", encoding="utf-8")
    assert len(run_grid.run_specs([spec("t_a")], tmp_path)) == 1
    assert not list(tmp_path.glob("t/*.tmp")) and (tmp_path / "t" / "t_a.json").exists()


def test_two_workers_use_the_spawn_path(tmp_path):
    runs = [spec("t_a"), spec("t_b", seed=1)]
    assert len(run_grid.run_specs(runs, tmp_path, workers=2)) == 2
    assert sorted(p.name for p in tmp_path.glob("t/*.json")) == ["t_a.json", "t_b.json"]
    assert (tmp_path / "queue.log").read_text(encoding="utf-8").count("\n") == 2
    rec = json.loads((tmp_path / "t" / "t_a.json").read_text(encoding="utf-8"))
    assert rec["env"]["threads"] == 1  # the worker initializer pinned one thread


def test_order_is_tier_then_longest_budget_then_id():
    runs = [spec("b", steps=10), spec("a", steps=10), spec("c", steps=99)]
    runs.append({**spec("z", steps=5), "tier": 0})
    assert [r["run_id"] for r in run_grid.order(runs)] == ["z", "c", "a", "b"]
