"""Board view: replay the card deck of one or more runs on a shared clock, as one web page.

    python examples/capset/capset_board.py RUN_DIR [RUN_DIR ...] --out board.html [--fragment]

Each run gets a board: the whole deck as a grid, the cards in the current pile filled in, and
any card that is part of a Set ringed in red with a cross. A slider and play button move all
boards through time together, so two approaches can be watched side by side.

All the thinking is done here, in Python, when the page is built: the grid layout, the pile at
each moment, and the Sets in it. The page only draws what it is given. (Tested in
``tests/test_capset_board.py``. The page's own script cannot be run in the test environment, so it
is kept small and only checked for balanced brackets.)

Where the frames come from
    * Runs with ``contribution`` events that name a slice (Version B): the pile at any moment is the
      latest pile of every slice, put together. Sets are found in that combined pile.
    * Otherwise: the cards in each ``result`` event (the official check).
"""

from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

from agent_swarm.eventlog import Run, find_runs, load_run
from capset_problem import all_cards, card_from_str, card_to_str, find_sets
from agent_swarm.report import progress_curve, time_to_target

MAX_FRAMES = 1500


# ---------------------------------------------------------------------------------- layout


def _setting(run, key):
    """A run setting: a top-level run.json key, else the swarm's params (where the runner records them)."""
    if key in run.meta:
        return run.meta[key]
    return (run.meta.get("params") or {}).get(key)


def _base3(values: Sequence[int]) -> int:
    out = 0
    for v in values:
        out = out * 3 + v
    return out


def grid_layout(n: int, k: int | None = None) -> dict:
    """Where each card goes on the grid.

    The first ``ceil(n/2)`` features pick the row and the rest pick the column, so n=4 gives a
    9 by 9 grid. Card number ``i`` (its base-3 value) sits at ``cells[i] = [row, col]``.
    ``slices`` holds the rectangle each slice occupies (a slice is all cards sharing the first
    ``k`` features, which is always a rectangle on this grid).
    """
    r = (n + 1) // 2
    cards = all_cards(n)
    cells = [[_base3(c[:r]), _base3(c[r:])] for c in cards]
    layout: dict[str, Any] = {"n": n, "rows": 3 ** r, "cols": 3 ** (n - r), "cells": cells,
                              "codes": [card_to_str(c) for c in cards], "slices": [], "label_left": False}
    if k:
        by_slice: dict[str, list[list[int]]] = {}
        for card, (row, col) in zip(cards, cells):
            by_slice.setdefault("".join(map(str, card[:k])), []).append([row, col])
        for sid, pos in sorted(by_slice.items()):
            rows = [p[0] for p in pos]
            cols = [p[1] for p in pos]
            layout["slices"].append({"id": sid, "r0": min(rows), "c0": min(cols),
                                     "nr": max(rows) - min(rows) + 1, "nc": max(cols) - min(cols) + 1})
        # slice names fit in the left margin when every slice spans the full width of the grid
        layout["label_left"] = all(s["c0"] == 0 and s["nc"] == layout["cols"] for s in layout["slices"])
    return layout


# ---------------------------------------------------------------------------------- frames

def _index(card_text: str) -> int:
    return _base3(card_from_str(card_text))


@lru_cache(maxsize=None)
def _deck(n: int) -> tuple:
    return tuple(all_cards(n))


def _sets_as_indices(cards: Sequence[int], n: int) -> list[list[int]]:
    all_ = _deck(n)
    return [[_base3(c) for c in line] for line in find_sets(all_[i] for i in cards)]


def board_frames(run: Run) -> list[dict]:
    """The state of the pile at each moment something changed, as small dicts.

    Frame: ``t`` seconds since start, ``cards`` (card numbers in the pile), ``sets`` (triples of
    card numbers), ``ok`` (no Sets), ``changed`` (slice that just acted, or None), ``msg``.
    """
    n = int(_setting(run, "n"))
    t0 = run.t0
    frames = [{"t": 0.0, "cards": [], "sets": [], "ok": True, "changed": None, "msg": "start"}]
    pile_events = [e for e in run.events if e["type"] == "contribution" and "slice" in e["data"]]
    if _setting(run, "k") and pile_events:
        piles: dict[str, list[int]] = {}
        for e in run.events:
            if e["type"] != "contribution" or "slice" not in e["data"]:
                continue
            sid = str(e["data"]["slice"])
            piles[sid] = sorted(_index(c) for c in e["data"]["cards"])
            union = sorted(i for p in piles.values() for i in p)
            sets = _sets_as_indices(union, n)
            who = e.get("agent") or e["writer"]
            frames.append({"t": max(0.0, e["t"] - t0), "cards": union, "sets": sets, "ok": not sets,
                           "changed": sid, "msg": f"{who} chose {len(piles[sid])} cards in slice {sid}"})
    else:
        for e in run.events:
            if e["type"] != "result":
                continue
            d = e["data"]
            if "cards" in d:
                cards = [_index(c) for c in d["cards"]]
            elif "piles" in d:
                cards = [_index(c) for p in d["piles"].values() for c in p]
            else:
                continue
            frames.append({"t": max(0.0, e["t"] - t0), "cards": sorted(cards),
                           "sets": [[_index(c) for c in line] for line in d.get("sets", [])],
                           "ok": bool(d.get("ok")), "changed": None,
                           "msg": f"official check: {len(cards)} cards, {len(d.get('sets', []))} Sets"})
    return frames


def _thin(frames: list[dict], limit: int) -> list[dict]:
    """Keep at most ``limit`` frames, evenly spread, always keeping the first and last."""
    if len(frames) <= limit:
        return frames
    keep = {round(i * (len(frames) - 1) / (limit - 1)) for i in range(limit)}
    return [f for i, f in enumerate(frames) if i in keep]


def frame_at(frames: Sequence[dict], t: float) -> dict:
    """The frame shown at time ``t``: the last one at or before it. Mirrors the page's lookup."""
    chosen = frames[0]
    for f in frames:
        if f["t"] <= t:
            chosen = f
        else:
            break
    return chosen


def board_data(run: Run, label: str | None = None, target: int | None = None,
               max_frames: int = MAX_FRAMES) -> dict:
    target = target if target is not None else _setting(run, "target")
    frames = _thin(board_frames(run), max_frames)
    ttt = time_to_target(run, int(target)) if target else None
    meta_bits = [f"{run.meta.get('n_agents')} agents" if run.meta.get("n_agents") else None,
                 f"seed {run.meta['seed']}" if "seed" in run.meta else None]
    return {
        "label": label or run.arm,
        "arm": run.arm,
        "meta": " · ".join(b for b in meta_bits if b),
        "duration": run.duration,
        "frames": frames,
        "best": [[t, s] for t, s in progress_curve(run)],
        "target": int(target) if target else None,
        "target_time": ttt,
        "synthetic": bool(run.meta.get("synthetic")),
    }


def page_data(runs: Sequence[Run], labels: Sequence[str] | None = None, target: int | None = None,
              max_frames: int = MAX_FRAMES) -> dict:
    if not runs:
        raise ValueError("need at least one run")
    ns = {(int(_setting(r, "n")), int(_setting(r, "k") or 0)) for r in runs}
    if len(ns) != 1:
        raise ValueError(f"all runs must use the same deck (n, k); got {sorted(ns)}")
    n, k = next(iter(ns))
    boards = [board_data(r, labels[i] if labels else None, target, max_frames) for i, r in enumerate(runs)]
    return {
        "layout": grid_layout(n, k),
        "boards": boards,
        "duration": max(b["duration"] for b in boards),
        "synthetic": any(b["synthetic"] for b in boards),
    }


# ------------------------------------------------------------------------------------ page

HEAD = r"""<title>__TITLE__</title>
<meta name="claude:search" content="A replay of the Set card game as a grid of cards. Several runs of agents building a pile with no Set in it are shown side by side on one clock. Press play or drag the slider; cards that form a Set are ringed in red. Also called a board view, a run replay or a cap set visualisation.">
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap">
<style>
/* Layout: a control strip over a row of boards, one board per run, all on one shared clock. */
:root {
  --bg: #f3f5f8;
  --panel: #ffffff;
  --ink: #14181f;
  --ink-2: #566170;
  --ink-3: #7b8696;
  --hair: #dde2e9;
  --card: #eef1f5;
  --card-edge: #d3dae3;
  --pile: #257de0;
  --crit: #dc3c3d;
  --good: #006c10;
  --good-bg: #e3f3e6;
  --bad-bg: #fbe5e5;
  --focus: #14181f;
  --font-ui: "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif;
  --font-mono: "IBM Plex Mono", ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
  color-scheme: light;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #0e1217; --panel: #151b22; --ink: #e8ecf1; --ink-2: #9aa5b3; --ink-3: #75808f;
    --hair: #28313b; --card: #1c242d; --card-edge: #2d3844; --pile: #338ced; --crit: #e85d5e;
    --good: #53c556; --good-bg: #16301b; --bad-bg: #3a1c1d; --focus: #e8ecf1;
    color-scheme: dark;
  }
}
:root[data-theme="dark"] {
  --bg: #0e1217; --panel: #151b22; --ink: #e8ecf1; --ink-2: #9aa5b3; --ink-3: #75808f;
  --hair: #28313b; --card: #1c242d; --card-edge: #2d3844; --pile: #338ced; --crit: #e85d5e;
  --good: #53c556; --good-bg: #16301b; --bad-bg: #3a1c1d; --focus: #e8ecf1;
  color-scheme: dark;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink); font: 14px/1.5 var(--font-ui); }
.page { max-width: 1240px; margin: 0 auto; display: flex; flex-direction: column; gap: 20px;
  padding-block: 24px 40px; padding-left: max(16px, env(safe-area-inset-left, 0px));
  padding-right: max(16px, env(safe-area-inset-right, 0px)); }
h1 { margin: 0; font-size: 22px; font-weight: 600; letter-spacing: -0.01em; text-wrap: balance; }
h2 { margin: 0; font-size: 16px; font-weight: 600; }
.sub { margin: 6px 0 0; color: var(--ink-2); max-width: 66ch; }
.synthetic { margin: 12px 0 0; padding: 8px 12px; border: 1px solid var(--ink-2); border-radius: 6px;
  font-weight: 600; max-width: 80ch; }
.controls { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 14px; padding: 12px 14px;
  background: var(--panel); border: 1px solid var(--hair); border-radius: 8px; }
.controls .group { display: flex; align-items: center; gap: 8px; }
button, select { font: inherit; color: var(--ink); background: var(--panel); border: 1px solid var(--card-edge);
  border-radius: 6px; padding: 6px 12px; cursor: pointer; }
button:hover, select:hover { border-color: var(--ink-3); }
button.primary { background: var(--ink); color: var(--bg); border-color: var(--ink); font-weight: 500; min-width: 84px; }
button:focus-visible, select:focus-visible, input:focus-visible { outline: 2px solid var(--focus); outline-offset: 2px; }
input[type=range] { flex: 1 1 220px; min-width: 140px; accent-color: var(--pile); }
.readout { font-family: var(--font-mono); font-variant-numeric: tabular-nums; color: var(--ink-2); white-space: nowrap; }
label.small { color: var(--ink-2); font-size: 13px; }
.boards { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 420px), 1fr)); gap: 16px; }
.board { background: var(--panel); border: 1px solid var(--hair); border-radius: 8px; padding: 14px;
  display: flex; flex-direction: column; gap: 10px; min-width: 0; }
.board .meta { margin: -6px 0 0; color: var(--ink-3); font-size: 13px; }
svg { display: block; }
.grid { width: 100%; height: auto; max-width: 560px; align-self: center; }
.cell rect { fill: var(--card); stroke: var(--card-edge); stroke-width: 1; }
.cell text.code { fill: var(--ink-3); font: 500 10.5px var(--font-mono); text-anchor: middle; dominant-baseline: central; pointer-events: none; }
.cell.in rect { fill: var(--pile); stroke: var(--pile); }
.cell.in text.code { fill: #ffffff; }
.cell.bad rect { stroke: var(--crit); stroke-width: 3.5; }
.cell .badge { display: none; }
.cell.bad .badge { display: inline; }
.badge circle { fill: var(--crit); }
.badge text { fill: #ffffff; font: 600 11px var(--font-ui); text-anchor: middle; dominant-baseline: central; }
.slice { fill: none; stroke: var(--ink-3); stroke-width: 1.5; }
.slice.changed { stroke: var(--focus); stroke-width: 3; }
.slicename { fill: var(--ink-2); font: 500 11px var(--font-mono); text-anchor: end; dominant-baseline: central; }
.link { fill: none; stroke: var(--ink); stroke-width: 2; stroke-linejoin: round; pointer-events: none; }
@media (prefers-reduced-motion: no-preference) { .cell rect { transition: fill 120ms, stroke 120ms; } }
.stats { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 22px; }
.stat { display: flex; flex-direction: column; }
.stat .k { color: var(--ink-3); font-size: 12px; letter-spacing: 0.03em; text-transform: uppercase; }
.stat .v { font: 500 22px/1.2 var(--font-mono); font-variant-numeric: tabular-nums; }
.pill { padding: 3px 10px; border-radius: 999px; font-weight: 500; font-size: 13px; background: var(--card); color: var(--ink-2); }
.pill.ok { background: var(--good-bg); color: var(--good); }
.pill.bad { background: var(--bad-bg); color: var(--crit); }
.event, .reach { margin: 0; color: var(--ink-2); font-size: 13px; min-height: 1.5em; }
.event .mono, .reach .mono { font-family: var(--font-mono); font-variant-numeric: tabular-nums; }
.spark { width: 100%; height: auto; }
.spark text { fill: var(--ink-3); font: 11px var(--font-mono); }
.spark .axis { stroke: var(--hair); stroke-width: 1; }
.spark .target { stroke: var(--ink-2); stroke-width: 1.5; stroke-dasharray: 5 3.5; }
.spark .best { fill: none; stroke: var(--pile); stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
.spark .cursor { stroke: var(--ink); stroke-width: 1.5; }
.legend { display: flex; flex-wrap: wrap; gap: 8px 22px; margin: 0; padding: 0; list-style: none; color: var(--ink-2); font-size: 13px; }
.legend li { display: flex; align-items: center; gap: 8px; }
.legend svg { flex: none; }
</style>"""

BODY = r"""<main class="page">
  <header>
    <h1>__TITLE__</h1>
    <p class="sub">__SUBTITLE__</p>
    <p class="synthetic" id="synthetic" hidden>SYNTHETIC DATA: plain-code stand-ins with made-up timings, no LLM agents. This shows how the page works. It is not a result.</p>
  </header>
  <section class="controls" aria-label="Playback">
    <div class="group">
      <button type="button" class="primary" id="play">Replay</button>
      <button type="button" id="back" aria-label="Previous change">&larr; Step</button>
      <button type="button" id="fwd" aria-label="Next change">Step &rarr;</button>
    </div>
    <input type="range" id="slider" min="0" max="1000" value="1000" step="1" aria-label="Time in the run">
    <span class="readout" id="readout">0.0 s</span>
    <div class="group">
      <label class="small" for="length">Whole run plays in</label>
      <select id="length">
        <option value="15">15 s</option>
        <option value="30" selected>30 s</option>
        <option value="60">60 s</option>
      </select>
    </div>
  </section>
  <section class="boards" id="boards" aria-label="Boards"></section>
  <ul class="legend" aria-label="Legend">
    <li><svg width="26" height="26" viewBox="0 0 26 26" aria-hidden="true"><rect x="2" y="2" width="22" height="22" rx="3" fill="var(--pile)"/></svg>In the pile</li>
    <li><svg width="26" height="26" viewBox="0 0 26 26" aria-hidden="true"><rect x="2" y="2" width="22" height="22" rx="3" fill="var(--card)" stroke="var(--card-edge)"/></svg>Not chosen</li>
    <li><svg width="26" height="26" viewBox="0 0 26 26" aria-hidden="true"><rect x="3" y="3" width="20" height="20" rx="3" fill="var(--pile)" stroke="var(--crit)" stroke-width="3.5"/><circle cx="22" cy="4" r="4.5" fill="var(--crit)"/><text x="22" y="4.4" font-size="8" font-weight="600" fill="#fff" text-anchor="middle" dominant-baseline="central">&times;</text></svg>Part of a Set (hover a card to see the Set)</li>
    <li><svg width="26" height="26" viewBox="0 0 26 26" aria-hidden="true"><rect x="2" y="2" width="22" height="22" rx="2" fill="none" stroke="var(--focus)" stroke-width="3"/></svg>Slice that changed last</li>
  </ul>
</main>
<script type="application/json" id="board-data">__DATA__</script>
<script>
(function () {
  "use strict";
  var DATA = JSON.parse(document.getElementById("board-data").textContent);
  var SVGNS = "http://www.w3.org/2000/svg";
  var CS = 40, GAP = 3, PAD = 8;
  var T = DATA.duration > 0 ? DATA.duration : 1;
  var L = DATA.layout;
  var PADL = L.label_left ? 58 : PAD;

  function svgEl(tag, attrs, parent) {
    var e = document.createElementNS(SVGNS, tag);
    if (attrs) {
      for (var k in attrs) {
        if (Object.prototype.hasOwnProperty.call(attrs, k)) { e.setAttribute(k, attrs[k]); }
      }
    }
    if (parent) { parent.appendChild(e); }
    return e;
  }
  function htmlEl(tag, cls, text, parent) {
    var e = document.createElement(tag);
    if (cls) { e.className = cls; }
    if (text !== undefined && text !== null) { e.textContent = text; }
    if (parent) { parent.appendChild(e); }
    return e;
  }
  function fmt(t) {
    var m = Math.floor(t / 60);
    var s = t - 60 * m;
    if (m === 0) { return s.toFixed(1) + " s"; }
    return m + ":" + (s < 10 ? "0" : "") + s.toFixed(1);
  }
  function frameIndex(frames, t) {
    var lo = 0, hi = frames.length - 1;
    while (lo < hi) {
      var mid = (lo + hi + 1) >> 1;
      if (frames[mid].t <= t) { lo = mid; } else { hi = mid - 1; }
    }
    return lo;
  }
  function cx(i) { return PADL + L.cells[i][1] * (CS + GAP) + CS / 2; }
  function cy(i) { return PAD + L.cells[i][0] * (CS + GAP) + CS / 2; }

  function buildBoard(board, host) {
    var art = htmlEl("article", "board", null, host);
    htmlEl("h2", null, board.label, art);
    if (board.meta) { htmlEl("p", "meta", board.meta, art); }

    var gw = PADL + L.cols * (CS + GAP) - GAP + PAD;
    var gh = PAD + L.rows * (CS + GAP) - GAP + PAD;
    var svg = svgEl("svg", { "class": "grid", viewBox: "0 0 " + gw + " " + gh, role: "img",
      "aria-label": board.label + ": the deck as a grid of cards" }, art);

    var sliceRects = [];
    var si;
    for (si = 0; si < L.slices.length; si++) {
      var sl = L.slices[si];
      var sx = PADL + sl.c0 * (CS + GAP) - 2;
      var sy = PAD + sl.r0 * (CS + GAP) - 2;
      var sw = sl.nc * (CS + GAP) - GAP + 4;
      var sh = sl.nr * (CS + GAP) - GAP + 4;
      var rect = svgEl("rect", { "class": "slice", x: sx, y: sy, width: sw, height: sh, rx: 4 }, svg);
      sliceRects.push({ id: sl.id, el: rect });
      if (L.label_left) {
        var lab = svgEl("text", { "class": "slicename", x: PADL - 10, y: sy + sh / 2 }, svg);
        lab.textContent = sl.id;
      }
    }

    var cells = [];
    var i;
    for (i = 0; i < L.cells.length; i++) {
      var g = svgEl("g", { "class": "cell" }, svg);
      var x = PADL + L.cells[i][1] * (CS + GAP);
      var y = PAD + L.cells[i][0] * (CS + GAP);
      svgEl("rect", { x: x, y: y, width: CS, height: CS, rx: 4 }, g);
      var code = svgEl("text", { "class": "code", x: x + CS / 2, y: y + CS / 2 }, g);
      code.textContent = L.codes[i];
      var badge = svgEl("g", { "class": "badge" }, g);
      svgEl("circle", { cx: x + CS - 4, cy: y + 4, r: 8 }, badge);
      var cross = svgEl("text", { x: x + CS - 4, y: y + 4.5 }, badge);
      cross.textContent = "×";
      cells.push({ g: g, cls: "cell" });
    }
    var links = svgEl("g", null, svg);

    var stats = htmlEl("div", "stats", null, art);
    var sPile = stat(stats, "Cards in pile");
    var sSets = stat(stats, "Sets in pile");
    var pill = htmlEl("span", "pill", "", stats);
    var eventLine = htmlEl("p", "event", "", art);

    var spark = buildSpark(board, art);
    var reach = htmlEl("p", "reach", "", art);
    if (board.target) {
      reach.textContent = "Target " + board.target + " cards: " +
        (board.target_time === null ? "not reached in this run." : "reached at " + fmt(board.target_time) + ".");
    }

    var state = { frame: board.frames[0], inPile: new Uint8Array(L.cells.length), bad: new Uint8Array(L.cells.length) };

    function stat(parent, name) {
      var box = htmlEl("div", "stat", null, parent);
      htmlEl("span", "k", name, box);
      return htmlEl("span", "v", "0", box);
    }

    function showLinks(i) {
      while (links.firstChild) { links.removeChild(links.firstChild); }
      var sets = state.frame.sets;
      var n = 0;
      var j;
      for (j = 0; j < sets.length; j++) {
        var s = sets[j];
        if (s[0] === i || s[1] === i || s[2] === i) {
          n += 1;
          var pts = cx(s[0]) + "," + cy(s[0]) + " " + cx(s[1]) + "," + cy(s[1]) + " " + cx(s[2]) + "," + cy(s[2]);
          svgEl("polygon", { "class": "link", points: pts }, links);
        }
      }
      var where = state.inPile[i] ? "in the pile" : "not in the pile";
      eventLine.textContent = "Card " + L.codes[i] + " is " + where + (n > 0 ? " and is part of " + n + (n === 1 ? " Set." : " Sets.") : ".");
    }
    function hideLinks() {
      while (links.firstChild) { links.removeChild(links.firstChild); }
      eventLine.textContent = state.frame.msg;
    }
    function wire(i) {
      cells[i].g.addEventListener("mouseenter", function () { showLinks(i); });
      cells[i].g.addEventListener("mouseleave", hideLinks);
    }
    for (i = 0; i < cells.length; i++) { wire(i); }

    function update(t) {
      var f = board.frames[frameIndex(board.frames, t)];
      state.frame = f;
      state.inPile.fill(0);
      state.bad.fill(0);
      var a;
      for (a = 0; a < f.cards.length; a++) { state.inPile[f.cards[a]] = 1; }
      for (a = 0; a < f.sets.length; a++) {
        state.bad[f.sets[a][0]] = 1;
        state.bad[f.sets[a][1]] = 1;
        state.bad[f.sets[a][2]] = 1;
      }
      var b;
      for (b = 0; b < cells.length; b++) {
        var cls = "cell" + (state.inPile[b] ? " in" : "") + (state.bad[b] ? " bad" : "");
        if (cells[b].cls !== cls) { cells[b].g.setAttribute("class", cls); cells[b].cls = cls; }
      }
      for (b = 0; b < sliceRects.length; b++) {
        sliceRects[b].el.setAttribute("class", "slice" + (f.changed === sliceRects[b].id ? " changed" : ""));
      }
      sPile.textContent = String(f.cards.length);
      sSets.textContent = String(f.sets.length);
      if (f.cards.length === 0) {
        pill.className = "pill"; pill.textContent = "Empty";
      } else if (f.sets.length === 0) {
        pill.className = "pill ok"; pill.textContent = "✓ Valid, no Sets";
      } else {
        pill.className = "pill bad"; pill.textContent = "× " + f.sets.length + (f.sets.length === 1 ? " Set to fix" : " Sets to fix");
      }
      eventLine.textContent = f.msg;
      spark.setCursor(t);
    }
    return { update: update, board: board };
  }

  function buildSpark(board, parent) {
    var W = 360, H = 96, ML = 30, MR = 10, MT = 10, MB = 20;
    var best = board.best;
    var top = board.target || 1;
    var j;
    for (j = 0; j < best.length; j++) { if (best[j][1] > top) { top = best[j][1]; } }
    top = top * 1.1;
    function sx(t) { return ML + (W - ML - MR) * Math.min(t, T) / T; }
    function sy(v) { return H - MB - (H - MT - MB) * v / top; }
    var svg = svgEl("svg", { "class": "spark", viewBox: "0 0 " + W + " " + H, role: "img",
      "aria-label": board.label + ": best valid pile size over time" }, parent);
    svgEl("line", { "class": "axis", x1: ML, y1: sy(0), x2: W - MR, y2: sy(0) }, svg);
    var t0 = svgEl("text", { x: ML, y: H - 5 }, svg); t0.textContent = "0 s";
    var t1 = svgEl("text", { x: W - MR, y: H - 5, "text-anchor": "end" }, svg); t1.textContent = fmt(T);
    var y0 = svgEl("text", { x: ML - 6, y: sy(0) + 4, "text-anchor": "end" }, svg); y0.textContent = "0";
    if (board.target) {
      svgEl("line", { "class": "target", x1: ML, y1: sy(board.target), x2: W - MR, y2: sy(board.target) }, svg);
      var yt = svgEl("text", { x: ML - 6, y: sy(board.target) + 4, "text-anchor": "end" }, svg);
      yt.textContent = String(board.target);
    }
    var d = "M " + sx(0) + " " + sy(0);
    var cur = 0;
    for (j = 0; j < best.length; j++) {
      d += " L " + sx(best[j][0]) + " " + sy(cur) + " L " + sx(best[j][0]) + " " + sy(best[j][1]);
      cur = best[j][1];
    }
    d += " L " + sx(T) + " " + sy(cur);
    svgEl("path", { "class": "best", d: d }, svg);
    var cursor = svgEl("line", { "class": "cursor", x1: sx(0), y1: MT, x2: sx(0), y2: sy(0) }, svg);
    return {
      setCursor: function (t) {
        var x = sx(t);
        cursor.setAttribute("x1", x);
        cursor.setAttribute("x2", x);
      }
    };
  }

  var host = document.getElementById("boards");
  var views = DATA.boards.map(function (b) { return buildBoard(b, host); });
  if (DATA.synthetic) { document.getElementById("synthetic").hidden = false; }

  var times = [];
  DATA.boards.forEach(function (b) { b.frames.forEach(function (f) { times.push(f.t); }); });
  times.sort(function (a, b) { return a - b; });

  var slider = document.getElementById("slider");
  var readout = document.getElementById("readout");
  var playBtn = document.getElementById("play");
  var lengthSel = document.getElementById("length");
  var cur = T;
  var playing = false;
  var last = 0;

  function setTime(t) {
    cur = Math.max(0, Math.min(T, t));
    slider.value = String(Math.round(cur / T * 1000));
    readout.textContent = fmt(cur) + " / " + fmt(T);
    views.forEach(function (v) { v.update(cur); });
  }
  function setPlaying(p) {
    playing = p;
    if (p) {
      if (cur >= T) { setTime(0); }
      last = performance.now();
      window.requestAnimationFrame(tick);
    }
    playBtn.textContent = p ? "Pause" : (cur >= T ? "Replay" : "Play");
  }
  function tick(now) {
    if (!playing) { return; }
    var dt = (now - last) / 1000;
    last = now;
    setTime(cur + dt * T / Number(lengthSel.value));
    if (cur >= T) { setPlaying(false); return; }
    window.requestAnimationFrame(tick);
  }
  function stepTo(direction) {
    var k;
    if (direction > 0) {
      for (k = 0; k < times.length; k++) { if (times[k] > cur + 1e-9) { setTime(times[k]); return; } }
      setTime(T);
    } else {
      for (k = times.length - 1; k >= 0; k--) { if (times[k] < cur - 1e-9) { setTime(times[k]); return; } }
      setTime(0);
    }
  }
  playBtn.addEventListener("click", function () { setPlaying(!playing); });
  document.getElementById("fwd").addEventListener("click", function () { setPlaying(false); stepTo(1); });
  document.getElementById("back").addEventListener("click", function () { setPlaying(false); stepTo(-1); });
  slider.addEventListener("input", function () { setPlaying(false); setTime(Number(slider.value) / 1000 * T); playBtn.textContent = cur >= T ? "Replay" : "Play"; });
  document.addEventListener("keydown", function (ev) {
    var tag = ev.target && ev.target.tagName;
    if (tag === "INPUT" || tag === "SELECT" || tag === "BUTTON" || tag === "TEXTAREA") { return; }
    if (ev.key === " ") { ev.preventDefault(); setPlaying(!playing); }
    else if (ev.key === "ArrowRight") { setPlaying(false); stepTo(1); }
    else if (ev.key === "ArrowLeft") { setPlaying(false); stepTo(-1); }
  });
  setTime(T);
  playBtn.textContent = "Replay";
})();
</script>"""


def _json_for_script(data: Any) -> str:
    return json.dumps(data, separators=(",", ":")).replace("</", "<\\/")


def _esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_board_html(data: dict, title: str = "Set board replay", standalone: bool = True) -> str:
    """The finished page. ``standalone=False`` gives the fragment the Artifact tool wants."""
    lay = data["layout"]
    blocks = "Outlined blocks are slices, one per agent." if lay["slices"] else ""
    subtitle = (f"The {3 ** lay['n']}-card deck as a {lay['rows']} by {lay['cols']} grid. "
                f"A filled card is in the pile. {blocks} A red ring and cross mark a card that is part of a Set.").replace("  ", " ")
    head = HEAD.replace("__TITLE__", _esc(title))
    body = (BODY.replace("__TITLE__", _esc(title)).replace("__SUBTITLE__", _esc(subtitle))
            .replace("__DATA__", _json_for_script(data)))
    if not standalone:
        return head + "\n" + body
    return ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
            + head + "\n</head>\n<body>\n" + body + "\n</body>\n</html>\n")


# ---------------------------------------------------------------------------------- command line

def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="run directories (or a directory holding several runs)")
    p.add_argument("--out", default="board.html")
    p.add_argument("--target", type=int, help="target pile size (default: the one in run.json)")
    p.add_argument("--labels", help="comma-separated board titles, in the order the runs are given")
    p.add_argument("--title", default="Set board replay")
    p.add_argument("--fragment", action="store_true", help="write a page fragment (for the Artifact tool)")
    args = p.parse_args(argv)
    runs: list[Run] = []
    for path in args.runs:
        found = [load_run(path)] if (Path(path) / "run.json").exists() else find_runs(path)
        runs.extend(found)
    if not runs:
        print("no runs found", file=sys.stderr)
        return 1
    labels = args.labels.split(",") if args.labels else None
    if labels and len(labels) != len(runs):
        raise SystemExit(f"{len(labels)} labels for {len(runs)} runs")
    html = render_board_html(page_data(runs, labels, args.target), args.title, standalone=not args.fragment)
    Path(args.out).write_text(html, encoding="utf-8")
    print(f"wrote {args.out}: {len(runs)} board(s), {len(html) // 1024} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
