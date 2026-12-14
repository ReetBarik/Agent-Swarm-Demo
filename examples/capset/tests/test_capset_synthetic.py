"""Checks for the cap-set demo's synthetic runs (capset_synthetic) and for how the framework's
tools handle this demo's logs. No agents, no GPU.

Run:  python -m pytest examples/capset/tests/test_capset_synthetic.py -q
"""

import pytest

from agent_swarm.eventlog import find_runs
from agent_swarm.report import main as report_main
from capset_problem import SlicedCapSetProblem, card_to_str
from capset_synthetic import ARMS, simulate_run


@pytest.fixture(scope="module")
def synthetic_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic")
    for arm in ARMS:
        for seed in range(4):
            simulate_run(root / arm / f"seed{seed}", arm, n=4, k=2, seed=seed, target=16)
    return root


def test_logged_results_match_a_fresh_check_of_the_logged_piles(synthetic_root):
    """The log must carry real data: re-checking each logged result reproduces what was logged."""
    problem = SlicedCapSetProblem(4, 2)
    checked = {}
    for run in find_runs(synthetic_root):
        assert run.meta["synthetic"] is True and run.bad_lines == 0
        for e in run.events:
            if e["type"] != "result":
                continue
            d = e["data"]
            fresh = problem.evaluate(d["piles"])
            assert fresh.ok == d["ok"] and fresh.score == d["score"] and fresh.size == d["size"]
            assert len(fresh.sets) == d["n_violations"]
            assert d["sets"] == [[card_to_str(c) for c in line] for line in fresh.sets]
            checked[run.arm] = checked.get(run.arm, 0) + 1
    assert set(checked) == set(ARMS) and all(v >= 8 for v in checked.values())


def test_synthetic_runs_have_expected_shape(synthetic_root):
    for run in find_runs(synthetic_root):
        types = {e["type"] for e in run.events}
        assert {"run_start", "run_end", "result", "contribution", "llm_call"} <= types
        assert run.events[0]["type"] == "run_start" and run.events[-1]["type"] == "run_end"
        writers = {e["writer"] for e in run.events}
        assert "orchestrator" in writers and sum(w.startswith("agent-") for w in writers) == 9
        results = [e["data"] for e in run.events if e["type"] == "result"]
        if run.arm == "sequential_sharing":
            assert all(r["ok"] for r in results) and len(results) == 9     # valid after every agent, by construction


def test_framework_chart_and_table_work_on_this_demos_logs(synthetic_root, tmp_path, capsys):
    out = tmp_path / "progress.png"
    assert report_main([str(synthetic_root), "--target", "16", "--out", str(out), "--unit", " cards",
                        "--score-label", "best valid pile size so far (cards)",
                        "--violations-label", "Sets in the latest candidate (median)"]) == 0
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and out.stat().st_size > 10_000
    text = capsys.readouterr().out
    assert "stitch_then_repair" in text and "sequential_sharing" in text and "at least 16 cards" in text
