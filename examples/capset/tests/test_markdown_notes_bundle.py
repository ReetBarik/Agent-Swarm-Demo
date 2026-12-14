"""Checks for the markdown-notes baseline bundle (examples/capset/bundles/markdown_notes).

Dry runs use the bundle's stand-in model, so no GPU is needed. These tests start real processes.

Run:  python -m pytest examples/capset/tests/test_markdown_notes_bundle.py -q
"""

import random
import shutil
import sys
from pathlib import Path

import pytest

from agent_swarm.eventlog import load_run
from agent_swarm.runner import main as runner_main, run_bundle
from agent_swarm.swarm import load_bundle
from capset_problem import SlicedCapSetProblem, all_cards, card_to_str, completes_set

BUNDLE = Path(__file__).resolve().parents[1] / "bundles" / "markdown_notes"
sys.path.insert(0, str(BUNDLE))
import tools  # noqa: E402  (the bundle's own module)


def copy_bundle(tmp_path, swarm_line):
    dst = tmp_path / "bundle"
    shutil.copytree(BUNDLE, dst, ignore=shutil.ignore_patterns("__pycache__"))
    with open(dst / "swarm.py", "a") as fh:
        fh.write("\n" + swarm_line + "\n")
    return dst


# ------------------------------------------------------------------------------ the bundle

def test_shipped_bundle_is_valid():
    b = load_bundle(BUNDLE)
    assert len(b.agents()) == 9 + 1 and b.swarm.params["k"] == 2
    assert runner_main([str(BUNDLE), "--check"]) == 0


# --------------------------------------------------------------------------------- tools

def test_parse_pile_reads_the_last_pile_line_and_skips_junk():
    text = "thinking 0000 0001\nPILE: 0120 0210 0120 x01 01201 0000\nthanks"
    assert tools.parse_pile(text, 4) == ["0120", "0210", "0000"]                 # repeat and wrong-length tokens dropped
    assert tools.parse_pile("PILE: 0000\nPILE: 1111", 4) == ["1111"]
    assert tools.parse_pile("no marker 0101 here", 4) == ["0101"]
    assert tools.parse_pile("no marker 0101 here", 4, require_marker=True) == []
    assert tools.parse_pile("PILE: 3000 0009 abcd", 4) == []


def test_notes_round_trip_and_partial_files(tmp_path):
    path = tools.notes_path(tmp_path, "worker-00")
    assert tools.latest_pile(path, 4) == []                                      # no file yet
    tools.append_note(path, "worker-00", "0", 1, ["0000", "0001"], [])
    tools.append_note(path, "worker-00", "0", 2, ["0000", "0002"], [("0010", "not in your slice")])
    text = path.read_text()
    assert text.startswith("# worker-00 (slice 0)") and text.count("## entry") == 2 and "dropped: 0010" in text
    assert tools.latest_pile(path, 4) == ["0000", "0002"]
    with open(path, "a") as fh:
        fh.write("## entry 3\nPILE: 0000 00")                                     # a half-written line
    assert tools.latest_pile(path, 4) == ["0000"]                                 # the unfinished card is ignored


def test_accept_keeps_only_valid_cards():
    prob = SlicedCapSetProblem(4, 1)
    others = ["1000", "2000"]                                                     # with 0000 these three form a Set
    acc, dropped = tools.accept(prob, "0", ["0000", "0001", "1111", "0001", "0002"], others)
    assert "0000" not in acc and ("0000", "forms a Set with cards already chosen") in dropped
    assert ("1111", "not in your slice") in dropped and acc.count("0001") == 1
    assert all(prob.slice_of(tuple(int(ch) for ch in c)) == "0" for c in acc)
    # held cards stay unless they now clash
    acc2, _ = tools.accept(prob, "0", ["0010"], [], keep=["0001", "0002"])
    assert acc2 == ["0001", "0002", "0010"]
    acc3, dropped3 = tools.accept(prob, "0", [], others, keep=["0000", "0001"])
    assert acc3 == ["0001"] and dropped3 == [("0000", "forms a Set with cards already chosen")]


def test_accepted_piles_never_contain_a_set_with_the_others():
    rng = random.Random(1)
    prob = SlicedCapSetProblem(4, 1)
    for _ in range(100):
        others = rng.sample([card_to_str(c) for c in all_cards(4) if c[0] != 0], 8)
        proposed = rng.sample([card_to_str(c) for c in prob.slice_cards("0")], 12)
        acc, _ = tools.accept(prob, "0", proposed, others)
        combined = [tuple(int(ch) for ch in c) for c in acc + others]
        mine = [tuple(int(ch) for ch in c) for c in acc]
        # no Set may use an accepted card (the others' own cards may already clash among themselves)
        assert not any(completes_set(card, [c for c in combined if c != card]) for card in mine)


def test_blocked_cards_and_prompt():
    prob = SlicedCapSetProblem(4, 1)
    assert tools.blocked_in_slice(prob, "0", [], ["1000", "2000"]) == ["0000"]
    prompt = tools.build_prompt(prob, "0", ["0001"], {"worker-01": ["1000"], "worker-02": []}, [("0007", "oops")])
    assert "Your slice is 0" in prompt and "choose from these 27 cards" in prompt
    assert "worker-01: 1000" in prompt and "worker-02: empty" in prompt and "0007 (oops)" in prompt
    assert prompt.rstrip().endswith("add more if you can).") and len(prompt) < 1500


# ------------------------------------------------------------------------------ dry runs

def check_run(run_dir, k=1):
    run = load_run(run_dir)
    prob = SlicedCapSetProblem(4, k)
    results = [e["data"] for e in run.events if e["type"] == "result"]
    assert results, "the orchestrator logged no results"
    for d in results:                                             # every logged result matches a fresh check of its piles
        fresh = prob.evaluate(d["piles"])
        assert (fresh.ok, fresh.score, len(fresh.sets)) == (d["ok"], d["score"], d["n_violations"])
    notes = sorted((Path(run_dir) / "shared" / "notes").glob("worker-*.md"))
    assert len(notes) == 3 ** k
    assert all(e["data"]["state"] in ("done", "terminated") for e in run.events if e["type"] == "agent_state" and e["data"]["state"] != "working")
    contributions = [e for e in run.events if e["type"] == "contribution"]
    assert contributions and all(set(e["data"]) >= {"slice", "cards"} for e in contributions)
    return run, results


def test_dry_run_stops_when_the_target_is_reached(tmp_path):
    b = copy_bundle(tmp_path, "SWARM = make_swarm(k=1, target=3, seconds=60, pause=0.05)")
    s = run_bundle(b, tmp_path / "run", use_fake=True)
    assert s.reason == "stopped" and s.n_failed == 0
    run, results = check_run(tmp_path / "run")
    assert results[-1]["ok"] and results[-1]["score"] >= 3
    assert load_run(tmp_path / "run").meta["arm"] == "markdown_notes"


def test_dry_run_that_cannot_reach_the_target_ends_at_the_time_limit(tmp_path):
    b = copy_bundle(tmp_path, "SWARM = make_swarm(k=1, target=99, seconds=6, pause=0.05)")
    s = run_bundle(b, tmp_path / "run", use_fake=True, grace=3.0)
    assert s.reason == "time_budget" and s.n_failed == 0
    run, results = check_run(tmp_path / "run")
    assert s.llm_calls > 3 and all(d["score"] < 99 for d in results)


def test_every_iteration_records_its_timings(tmp_path):
    b = copy_bundle(tmp_path, "SWARM = make_swarm(n=4, parts=4, target=99, seconds=5, pause=0.05, locked=True, hints=False)")
    s = run_bundle(b, tmp_path / "run", use_fake=True, grace=3.0)
    assert s.n_failed == 0 and len(load_bundle(b).agents()) == 4 + 1       # parts=4: four workers and the orchestrator
    contribs = [e["data"] for e in load_run(tmp_path / "run").events if e["type"] == "contribution"]
    assert len(contribs) > 8
    for d in contribs:
        parts = d["it_read"] + d["it_llm"] + d["it_lock_wait"] + d["it_lock_held"]
        assert d["it_total"] >= parts - 0.002 and d["it_llm"] > 0 and d["it_lock_held"] > 0 and d["prompt_chars"] > 0
    notes = [e["data"] for e in load_run(tmp_path / "run").events if e["type"] == "note" and "lock_wait" in e["data"]]
    assert len(notes) == len(contribs)                                    # one lock take per iteration


def test_unlocked_iterations_have_zero_lock_times(tmp_path):
    b = copy_bundle(tmp_path, "SWARM = make_swarm(k=1, target=99, seconds=4, pause=0.05)")
    run_bundle(b, tmp_path / "run", use_fake=True, grace=3.0)
    contribs = [e["data"] for e in load_run(tmp_path / "run").events if e["type"] == "contribution"]
    assert contribs and all(d["it_lock_wait"] == d["it_lock_held"] == 0.0 for d in contribs)


def test_run_can_continue_past_the_target(tmp_path):
    b = copy_bundle(tmp_path, "SWARM = make_swarm(k=1, target=3, seconds=6, pause=0.05, stop_at_target=False)")
    s = run_bundle(b, tmp_path / "run", use_fake=True, grace=3.0)
    assert s.reason == "time_budget" and s.n_failed == 0                  # it did not stop when the target was reached
    results = [e["data"] for e in load_run(tmp_path / "run").events if e["type"] == "result"]
    assert any(d["ok"] and d["score"] >= 3 for d in results)               # but the first hit is still on record
