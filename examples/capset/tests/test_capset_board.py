"""Checks for the board view (capset_board). No agents, no GPU, no browser.

The page's JavaScript cannot be run here (no JS engine or browser on the login node), so the
logic that matters (layout, the pile at each moment, the Sets) is computed in Python and
tested here; the script only draws it and is checked for balanced brackets and for the
things it looks up in the page.

Run:  python -m pytest examples/capset/tests/test_capset_board.py -q
"""

import json
import re

import pytest
from lxml import html as lxml_html

from capset_board import (
    MAX_FRAMES, board_frames, frame_at, grid_layout, main as board_main, page_data, render_board_html, _thin,
)
from agent_swarm.eventlog import EventLog, find_runs, load_run, write_run_meta
from capset_problem import all_cards, card_to_str, find_sets
from capset_synthetic import ARMS, simulate_run


# ------------------------------------------------------------------------------- layout

@pytest.mark.parametrize("n,k", [(1, 0), (2, 1), (3, 1), (3, 2), (4, 0), (4, 1), (4, 2), (4, 3), (5, 2), (5, 3), (5, 4), (6, 3)])
def test_layout_puts_every_card_on_its_own_square(n, k):
    lay = grid_layout(n, k)
    assert lay["rows"] * lay["cols"] == 3 ** n and len(lay["cells"]) == 3 ** n
    assert len({tuple(c) for c in lay["cells"]}) == 3 ** n                      # no two cards share a square
    assert all(0 <= r < lay["rows"] and 0 <= c < lay["cols"] for r, c in lay["cells"])
    assert lay["codes"] == [card_to_str(c) for c in all_cards(n)]


def test_layout_of_the_real_game_is_nine_by_nine():
    lay = grid_layout(4, 2)
    assert (lay["rows"], lay["cols"]) == (9, 9)
    assert lay["cells"][0] == [0, 0] and lay["cells"][80] == [8, 8]
    # first two features choose the row, last two the column
    assert lay["cells"][lay["codes"].index("1201")] == [1 * 3 + 2, 0 * 3 + 1]


@pytest.mark.parametrize("n,k", [(2, 1), (3, 1), (3, 2), (4, 1), (4, 2), (4, 3), (5, 2), (5, 3), (5, 4), (6, 3)])
def test_every_slice_is_a_rectangle_and_slices_tile_the_grid(n, k):
    lay = grid_layout(n, k)
    assert len(lay["slices"]) == 3 ** k
    covered = set()
    for s in lay["slices"]:
        rect = {(r, c) for r in range(s["r0"], s["r0"] + s["nr"]) for c in range(s["c0"], s["c0"] + s["nc"])}
        assert len(rect) == 3 ** (n - k)                                         # the box holds exactly the slice's cards
        mine = {tuple(lay["cells"][i]) for i, code in enumerate(lay["codes"]) if code[:k] == s["id"]}
        assert mine == rect
        assert not (covered & rect)
        covered |= rect
    assert len(covered) == 3 ** n


def test_slice_labels_go_on_the_left_only_when_slices_are_full_rows():
    assert grid_layout(4, 2)["label_left"] and grid_layout(4, 1)["label_left"] and grid_layout(5, 3)["label_left"]
    assert not grid_layout(5, 4)["label_left"]
    assert grid_layout(4, 0)["slices"] == [] and not grid_layout(4, 0)["label_left"]


# ------------------------------------------------------------------------------- frames

@pytest.fixture(scope="module")
def synthetic_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("board_synth")
    for arm in ARMS:
        simulate_run(root / arm / "seed0", arm, n=4, k=2, seed=0, target=16)
    return root


def test_frames_reproduce_every_official_result(synthetic_root):
    """At the time of each logged ``result``, the board must show the same pile and the same Sets."""
    for run in find_runs(synthetic_root):
        frames = board_frames(run)
        t0 = run.t0
        checked = 0
        for e in run.events:
            if e["type"] != "result":
                continue
            f = frame_at(frames, e["t"] - t0)
            d = e["data"]
            assert f["ok"] == d["ok"] and len(f["cards"]) == d["size"] and len(f["sets"]) == d["n_violations"], (run.arm, e["t"])
            codes = grid_layout(4, 2)["codes"]
            assert sorted(sorted(codes[i] for i in line) for line in f["sets"]) == sorted(sorted(line) for line in d["sets"])
            assert sorted(codes[i] for i in f["cards"]) == sorted(c for p in d["piles"].values() for c in p)
            checked += 1
        assert checked >= 2


def test_frames_are_ordered_start_empty_and_sets_are_real(synthetic_root):
    codes = grid_layout(4, 2)["codes"]
    for run in find_runs(synthetic_root):
        frames = board_frames(run)
        assert frames[0]["t"] == 0.0 and frames[0]["cards"] == [] and frames[0]["sets"] == []
        assert [f["t"] for f in frames] == sorted(f["t"] for f in frames)
        for f in frames[1:]:
            assert f["changed"] in {sl["id"] for sl in grid_layout(4, 2)["slices"]}
            assert f["ok"] == (not f["sets"])
            pile = [tuple(int(ch) for ch in codes[i]) for i in f["cards"]]
            assert sorted(sorted(codes[i] for i in s) for s in f["sets"]) == \
                sorted(sorted(card_to_str(c) for c in line) for line in find_sets(pile))


def test_frame_at_picks_the_last_frame_at_or_before_the_time():
    frames = [{"t": 0.0, "id": "a"}, {"t": 5.0, "id": "b"}, {"t": 5.0, "id": "c"}, {"t": 9.0, "id": "d"}]
    assert [frame_at(frames, t)["id"] for t in (0, 4.9, 5.0, 8.99, 9.0, 100)] == ["a", "a", "c", "c", "d", "d"]


def test_results_only_runs_use_the_logged_cards(tmp_path):
    """A run without per-slice piles (for example Version A) is drawn from its ``result`` events."""
    write_run_meta(tmp_path, arm="solo", n=2, k=0, target=4)
    with EventLog(tmp_path, "orchestrator") as log:
        log.emit("run_start", t=100.0)
        log.emit("result", t=110.0, ok=True, score=2, size=2, cards=["00", "01"], sets=[], n_violations=0)
        log.emit("result", t=120.0, ok=False, score=0, size=3, cards=["00", "11", "22"], sets=[["00", "11", "22"]], n_violations=1)
    frames = board_frames(load_run(tmp_path))
    assert [(f["t"], len(f["cards"]), len(f["sets"]), f["ok"]) for f in frames] == \
        [(0.0, 0, 0, True), (10.0, 2, 0, True), (20.0, 3, 1, False)]
    assert frames[2]["sets"] == [[0, 4, 8]]                                    # 00 -> 0, 11 -> 4, 22 -> 8


def test_thinning_keeps_first_and_last_and_the_limit():
    frames = [{"t": float(i)} for i in range(5000)]
    thin = _thin(frames, 1500)
    assert len(thin) <= 1500 and thin[0] is frames[0] and thin[-1] is frames[-1]
    assert _thin(frames[:10], 1500) == frames[:10]


# ------------------------------------------------------------------------------- the page

@pytest.fixture(scope="module")
def page(synthetic_root):
    runs = find_runs(synthetic_root)
    names = {"stitch_then_repair": "Stitch, then repair", "sequential_sharing": "Sequential sharing"}
    data = page_data(runs, labels=[names[r.arm] for r in runs])
    return data, render_board_html(data, standalone=True), render_board_html(data, standalone=False)


def test_page_data_and_mismatched_decks(synthetic_root, tmp_path):
    runs = find_runs(synthetic_root)
    data = page_data(runs, target=16)
    assert data["synthetic"] and len(data["boards"]) == 2 and data["duration"] == max(r.duration for r in runs)
    assert all(b["target"] == 16 for b in data["boards"])
    assert {b["arm"] for b in data["boards"]} == set(ARMS)
    seq = next(b for b in data["boards"] if b["arm"] == "sequential_sharing")
    assert seq["target_time"] is not None and seq["best"][-1][1] >= 16
    write_run_meta(tmp_path, arm="other", n=3, k=1)
    with pytest.raises(ValueError):
        page_data(runs + [load_run(tmp_path)])
    with pytest.raises(ValueError):
        page_data([])


def test_standalone_page_is_well_formed_and_carries_the_data(page):
    data, standalone, fragment = page
    assert standalone.startswith("<!doctype html>") and "<html" in standalone
    assert "<html" not in fragment and "<body" not in fragment and fragment.lstrip().startswith("<title>")
    doc = lxml_html.fromstring(standalone)
    ids = {e.get("id") for e in doc.iter() if e.get("id")}
    for needed in ("boards", "slider", "readout", "play", "back", "fwd", "length", "synthetic", "board-data"):
        assert needed in ids
    embedded = json.loads(doc.get_element_by_id("board-data").text_content())
    assert embedded == data                                                  # round-trips exactly
    assert "SYNTHETIC DATA" in standalone
    assert standalone.count("</script>") == 2                                # data and code; nothing in the data ends a script early
    assert doc.find(".//title").text == "Set board replay"
    assert '<meta name="claude:search"' in standalone and "viewport-fit-sides" in standalone


def test_data_containing_script_end_tag_cannot_break_the_page(synthetic_root):
    data = page_data(find_runs(synthetic_root))
    data["boards"][0]["label"] = "</script><b>x</b>"
    out = render_board_html(data)
    assert out.count("</script>") == 2 and "<b>x</b>" not in out.split('id="board-data">')[1].split("</script>")[0]


def _script_without_strings_and_comments(src):
    """The script with string contents and // comments removed (the script uses no regex or template literals)."""
    out, i, n = [], 0, len(src)
    while i < n:
        ch = src[i]
        if ch == "/" and src[i:i + 2] == "//":
            while i < n and src[i] != "\n":
                i += 1
        elif ch in "\"'":
            quote = ch
            i += 1
            while src[i] != quote:
                assert src[i] != "\n", "unterminated string"
                i += 2 if src[i] == "\\" else 1
            i += 1
            out.append('""')
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def test_script_brackets_balance_and_ids_it_uses_exist(page):
    _, standalone, _ = page
    script = re.findall(r"<script>(.*?)</script>", standalone, flags=re.S)[0]
    assert "`" not in script and not re.search(r"[=(,:]\s*/[^/*\s][^/\n]*/[gimsuy]*[.,;)]", script)  # no regex/template literals
    clean = _script_without_strings_and_comments(script)
    stack, pairs = [], {")": "(", "]": "[", "}": "{"}
    for ch in clean:
        if ch in "([{":
            stack.append(ch)
        elif ch in ")]}":
            assert stack and stack.pop() == pairs[ch], f"unbalanced {ch}"
    assert not stack
    used = set(re.findall(r'getElementById\("([^"]+)"\)', script))
    html_ids = set(re.findall(r'id="([^"]+)"', standalone))
    assert used <= html_ids, used - html_ids
    # every name the script calls as a function on itself is defined
    for fn in ("svgEl", "htmlEl", "fmt", "frameIndex", "buildBoard", "buildSpark", "setTime", "setPlaying", "tick", "stepTo"):
        assert re.search(rf"function {fn}\(", script), fn


def test_theme_tokens_are_declared_before_they_are_overridden(page):
    _, standalone, _ = page
    css = re.search(r"<style>(.*?)</style>", standalone, flags=re.S).group(1)
    root = css.split("@media (prefers-color-scheme: dark)")[0]
    tokens = set(re.findall(r"(--[a-z0-9-]+):", css))
    declared_in_light = set(re.findall(r"(--[a-z0-9-]+):", root))
    assert tokens <= declared_in_light                                       # nothing defined only in a dark block
    used = set(re.findall(r"var\((--[a-z0-9-]+)\)", standalone))
    assert used <= tokens
    assert "background: var(--bg)" in css and ":root[data-theme=\"dark\"]" in css


def test_command_line(synthetic_root, tmp_path, capsys):
    out = tmp_path / "board.html"
    assert board_main([str(synthetic_root), "--out", str(out)]) == 0
    assert out.read_text().startswith("<!doctype html>") and "board(s)" in capsys.readouterr().out
    frag = tmp_path / "frag.html"
    assert board_main([str(synthetic_root), "--out", str(frag), "--fragment", "--labels", "A,B"]) == 0
    assert frag.read_text().startswith("<title>")
    with pytest.raises(SystemExit):
        board_main([str(synthetic_root), "--out", str(frag), "--labels", "only-one"])
