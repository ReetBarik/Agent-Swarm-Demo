"""Checks for the event log and the progress report (agent_swarm.eventlog / report).

These tests know nothing about any particular problem: runs are built from plain numbers.
No agents, no GPU. Run:  python -m pytest tests/test_eventlog.py -q
"""

import json
import multiprocessing as mp
import random

import numpy as np
import pytest

from agent_swarm.eventlog import EventLog, find_runs, load_run, write_run_meta
from agent_swarm.report import (
    Wording, arm_stats, conflict_curve, group_by_arm, main as report_main, plot_progress, progress_curve,
    time_to_target, time_to_target_table,
)


def _make_run(tmp_path, name, arm, results, synthetic=False, end=None):
    """A run whose ``result`` events are ``[(seconds, ok, score, n_violations), ...]`` after a start at t=1000."""
    d = tmp_path / name
    write_run_meta(d, arm=arm, synthetic=synthetic)
    with EventLog(d, "orchestrator") as log:
        log.emit("run_start", t=1000.0)
        for t, ok, score, n_violations in results:
            log.emit("result", t=1000.0 + t, ok=ok, score=score, n_violations=n_violations)
        if end is not None:
            log.emit("run_end", t=1000.0 + end, reason="finished")
    return load_run(d)


# ------------------------------------------------------------------------------ the log

def test_round_trip_and_ordering_across_writers(tmp_path):
    write_run_meta(tmp_path, arm="x", seed=3)
    a, b = EventLog(tmp_path, "agent-a"), EventLog(tmp_path, "agent-b")
    a.emit("agent_state", "a", t=5.0, state="working")
    b.emit("agent_state", "b", t=2.0, state="working")
    a.emit("agent_state", "a", t=2.0, state="waiting")          # same time as b's: writer name breaks the tie
    b.emit("note", "b", t=9.5, file="notes.md", bytes=12)
    a.close(); b.close()
    run = load_run(tmp_path)
    assert run.meta["arm"] == "x" and run.meta["seed"] == 3
    assert [(e["t"], e["writer"]) for e in run.events] == [(2.0, "agent-a"), (2.0, "agent-b"), (5.0, "agent-a"), (9.5, "agent-b")]
    assert run.events[0]["data"] == {"state": "waiting"} and run.bad_lines == 0
    seqs = {w: sorted(e["seq"] for e in run.events if e["writer"] == w) for w in ("agent-a", "agent-b")}
    assert seqs == {"agent-a": [0, 1], "agent-b": [0, 1]}


def test_bad_inputs_are_rejected_or_skipped(tmp_path):
    with pytest.raises(ValueError):
        EventLog(tmp_path, "../evil")
    log = EventLog(tmp_path, "w")
    with pytest.raises(ValueError):
        log.emit("resutl", t=1.0)                                # a typo must not pass silently
    with pytest.raises(TypeError):
        log.emit("note", t=1.0, thing=object())
    log.emit("note", t=1.0, file="a")
    log.close()
    with open(log.path, "a") as fh:                              # a crash can cut the last line short
        fh.write('{"v":1,"t":2.0,"writer":"w","seq":1,"type":"no')
        fh.write("\nnot json at all\n{\"t\": 3}\n")
    run = load_run(tmp_path)
    assert len(run.events) == 1 and run.bad_lines == 3


def test_restarted_writer_continues_sequence(tmp_path):
    with EventLog(tmp_path, "w") as log:
        log.emit("note", t=1.0); log.emit("note", t=2.0)
    with EventLog(tmp_path, "w") as log:
        log.emit("note", t=3.0)
    assert [e["seq"] for e in load_run(tmp_path).events] == [0, 1, 2]


def _writer_process(run_dir, name, n):
    with EventLog(run_dir, name) as log:
        for i in range(n):
            log.emit("agent_state", name, t=float(i), state="working")


def test_many_processes_writing_at_once(tmp_path):
    procs = [mp.Process(target=_writer_process, args=(str(tmp_path), f"agent-{i}", 300)) for i in range(6)]
    for p in procs: p.start()
    for p in procs: p.join()
    assert all(p.exitcode == 0 for p in procs)
    run = load_run(tmp_path)
    assert len(run.events) == 1800 and run.bad_lines == 0
    for i in range(6):
        assert [e["seq"] for e in run.events if e["writer"] == f"agent-{i}"] == list(range(300))
    times = [e["t"] for e in run.events]
    assert times == sorted(times)


def test_find_runs_discovers_runs_by_run_json(tmp_path):
    _make_run(tmp_path, "a/r1", "A", [(1, True, 3, 0)])
    _make_run(tmp_path, "b/r2", "B", [(1, True, 3, 0)])
    (tmp_path / "other").mkdir()
    assert sorted(r.arm for r in find_runs(tmp_path)) == ["A", "B"]


# ---------------------------------------------------------------------------- the numbers

def test_progress_curve_and_time_to_target(tmp_path):
    run = _make_run(tmp_path, "r", "A", [
        (5, False, 12, 3),      # big but invalid: must not count
        (10, True, 8, 0),
        (20, True, 6, 0),       # smaller than the best so far: no new point
        (30, True, 14, 0),
        (40, False, 99, 2),
        (50, True, 16, 0),
    ], end=60)
    assert progress_curve(run) == [(10.0, 8), (30.0, 14), (50.0, 16)]
    assert time_to_target(run, 14) == 30.0
    assert time_to_target(run, 16) == 50.0
    assert time_to_target(run, 17) is None
    assert conflict_curve(run) == [(5.0, 3), (10.0, 0), (20.0, 0), (30.0, 0), (40.0, 2), (50.0, 0)]
    assert run.duration == 60.0


def test_arm_stats_on_known_curves(tmp_path):
    runs = [
        _make_run(tmp_path, "r1", "A", [(10, True, 4, 0), (30, True, 10, 0)], end=40),
        _make_run(tmp_path, "r2", "A", [(20, True, 6, 0)], end=40),
        _make_run(tmp_path, "r3", "A", [(10, True, 8, 0), (20, True, 10, 0)], end=40),
    ]
    grid = np.array([0.0, 10.0, 20.0, 30.0, 40.0])
    s = arm_stats(runs, grid, target=10)
    assert s["median"].tolist() == [0, 4, 6, 10, 10]
    assert s["q25"].tolist() == [0, 2, 5, 8, 8]                    # e.g. at t=10: sizes [4,0,8] -> 25th pct = 2
    assert s["reached"].round(3).tolist() == [0, 0, round(1 / 3, 3), round(2 / 3, 3), round(2 / 3, 3)]
    assert s["time_to_target"] == [30.0, None, 20.0]


def test_table_counts_unreached_runs_as_slow(tmp_path):
    fast = [_make_run(tmp_path, f"f{i}", "fast", [(10 + i, True, 16, 0)], end=100) for i in range(3)]
    mixed = [_make_run(tmp_path, "m0", "mixed", [(50, True, 16, 0)], end=100),
             _make_run(tmp_path, "m1", "mixed", [(5, True, 3, 0)], end=100),
             _make_run(tmp_path, "m2", "mixed", [(5, True, 3, 0)], end=100)]
    text = time_to_target_table({"fast": fast, "mixed": mixed}, 16)
    fast_row = next(l for l in text.splitlines() if l.startswith("fast"))
    mixed_row = next(l for l in text.splitlines() if l.startswith("mixed"))
    assert fast_row.split() == ["fast", "3", "3", "11.0", "10.0", "12.0"]
    assert mixed_row.split()[:4] == ["mixed", "3", "1", ">100"]    # only 1 of 3 reached: median unknown


# ------------------------------------------------------------------ the chart and the command line

def _fake_arms(tmp_path, n_seeds=4):
    """Two arms of made-up runs: 'fast' reaches score 10 around 15 s, 'slow' around 40 s."""
    for arm, base in (("slow", 40), ("fast", 15)):
        for seed in range(n_seeds):
            reach = base + 2 * seed
            _make_run(tmp_path, f"{arm}/seed{seed}", arm,
                      [(reach / 3, False, 0, 6), (reach / 2, True, 4, 0), (reach, True, 10, 0), (reach + 20, True, 11, 0)],
                      synthetic=True, end=reach + 25)
    return tmp_path


def test_chart_and_cli_produce_an_image(tmp_path, capsys):
    root = _fake_arms(tmp_path / "runs")
    out = tmp_path / "progress.png"
    assert report_main([str(root), "--target", "10", "--out", str(out), "--arms", "fast,slow"]) == 0
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and out.stat().st_size > 10_000
    text = capsys.readouterr().out
    assert "Time to reach a valid result scoring at least 10 (seconds)" in text
    rows = {l.split()[0]: l.split() for l in text.splitlines() if l.startswith(("fast", "slow"))}
    assert rows["fast"][1:3] == ["4", "4"] and float(rows["fast"][3]) < float(rows["slow"][3])


def test_the_words_on_the_chart_are_the_callers(tmp_path, capsys):
    root = _fake_arms(tmp_path / "runs")
    out = tmp_path / "progress.png"
    assert report_main([str(root), "--target", "10", "--out", str(out), "--unit", " widgets",
                        "--score-label", "best widgets so far", "--violations-label", "broken rules"]) == 0
    assert "at least 10 widgets (seconds)" in capsys.readouterr().out
    assert "pile" not in Wording.score and "card" not in Wording.score          # neutral by default
    groups = group_by_arm(find_runs(root))
    plot_progress(groups, 10, tmp_path / "w.png", words=Wording(score="x", violations="y", unit=" u"))


def test_chart_limits_and_ordering(tmp_path):
    groups = group_by_arm(find_runs(_fake_arms(tmp_path / "runs")), ["slow", "fast"])
    assert list(groups) == ["slow", "fast"]
    with pytest.raises(SystemExit):
        group_by_arm(find_runs(tmp_path / "runs"), ["no_such_arm"])
    too_many = {f"arm{i}": groups["fast"] for i in range(5)}
    with pytest.raises(ValueError):
        plot_progress(too_many, 10, tmp_path / "x.png")


def test_non_integer_scores_work(tmp_path):
    runs = [_make_run(tmp_path, f"r{i}", "A", [(5, True, 0.5, 0), (9, True, 2.75, 0)], end=20) for i in range(3)]
    assert progress_curve(runs[0]) == [(5.0, 0.5), (9.0, 2.75)] and time_to_target(runs[0], 2.5) == 9.0
    plot_progress({"A": runs}, 2.5, tmp_path / "f.png")
