"""Turn run logs into the progress chart and a table.

    python -m agent_swarm.report RUNS_ROOT --target 16 --out progress.png [--arms a,b,c]

``RUNS_ROOT`` holds run directories (see ``agent_swarm.eventlog``); runs are grouped by the
``arm`` in each ``run.json``. The chart has up to three panels:

  1. best valid score so far (median over runs, shaded band = middle half of the runs)
  2. share of runs that have reached the target score
  3. constraint violations in the latest candidate (only if the logs carry ``n_violations``)

Wording is neutral by default. A problem can pass its own words (``--score-label`` and so on),
for example "best valid pile size so far (cards)".

If any run is marked ``synthetic`` the chart says so on its face.
"""

from __future__ import annotations

import argparse
import math
import sys
import warnings
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from agent_swarm.eventlog import Run, find_runs

# Categorical colors in fixed slot order (validated: see the dataviz palette check, light surface).
# The same arm always gets the same slot, in the order the arms are given.
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK_SECONDARY, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"


@dataclass(frozen=True)
class Wording:
    """The words on the chart. Neutral by default; a problem passes its own (see the CLI flags)."""

    score: str = "best valid score so far"
    score_title: str = "Best valid score (median, band = middle half of runs)"
    violations: str = "violations in the latest candidate (median)"
    violations_title: str = "Violations left to fix"
    unit: str = ""                       # appended to the target, e.g. " cards"


# ------------------------------------------------------------------------ per-run numbers

def _results(run: Run) -> list[tuple[float, dict]]:
    t0 = run.t0
    return [(e["t"] - t0, e["data"]) for e in run.events if e["type"] == "result"]


def progress_curve(run: Run) -> list[tuple[float, float]]:
    """Points ``(seconds, best valid score so far)``, one for each improvement. Invalid results are ignored."""
    best, points = 0, []
    for t, data in _results(run):
        if data.get("ok") and data.get("score", 0) > best:
            best = data["score"]
            points.append((t, best))
    return points


def conflict_curve(run: Run) -> list[tuple[float, int]]:
    """Points ``(seconds, violations in the latest candidate)`` for every result that reports ``n_violations``."""
    return [(t, int(d["n_violations"])) for t, d in _results(run) if "n_violations" in d]


def time_to_target(run: Run, target: float) -> float | None:
    """Seconds until a valid result scoring at least ``target`` appeared; None if it never did."""
    for t, data in _results(run):
        if data.get("ok") and data.get("score", 0) >= target:
            return t
    return None


def _value_at(points: Sequence[tuple[float, float]], g: float, default: float) -> float:
    """Value of a step function (last point with time <= g)."""
    value = default
    for t, v in points:
        if t > g:
            break
        value = v
    return value


# ------------------------------------------------------------------------ per-arm numbers

def arm_stats(runs: Sequence[Run], grid: np.ndarray, target: int) -> dict:
    """Numbers for one arm on a common time grid. A run that has ended keeps its last value."""
    sizes = np.array([[_value_at(progress_curve(r), g, 0) for g in grid] for r in runs], dtype=float)
    ttt = [time_to_target(r, target) for r in runs]
    reached = np.array([[(x is not None and x <= g) for g in grid] for x in ttt], dtype=float)
    conflicts = np.array([[_value_at(conflict_curve(r), g, math.nan) for g in grid] for r in runs], dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)           # all-NaN columns are expected
        conflicts_median = np.nanmedian(conflicts, axis=0)
    return {
        "median": np.median(sizes, axis=0),
        "q25": np.percentile(sizes, 25, axis=0),
        "q75": np.percentile(sizes, 75, axis=0),
        "reached": reached.mean(axis=0),
        "conflicts": conflicts_median,
        "time_to_target": ttt,
    }


def time_to_target_table(runs_by_arm: dict[str, list[Run]], target: float, words: Wording = Wording()) -> str:
    """A plain-text table: how many runs reached the target and how fast."""
    lines = [f"Time to reach a valid result scoring at least {target:g}{words.unit} (seconds)",
             f"{'arm':<28}{'runs':>5}{'reached':>9}{'median':>10}{'fastest':>10}{'slowest':>10}"]
    for arm, runs in runs_by_arm.items():
        ttt = [time_to_target(r, target) for r in runs]
        done = sorted(x for x in ttt if x is not None)
        # runs that never reached the target count as "slower than any finished run"
        if len(done) * 2 > len(runs):
            median = f"{np.median(done + [math.inf] * (len(runs) - len(done))):.1f}"
        else:
            longest = max((r.duration for r in runs), default=0.0)
            median = f">{longest:.0f}"
        fast = f"{done[0]:.1f}" if done else "-"
        slow = f"{done[-1]:.1f}" if done else "-"
        lines.append(f"{arm:<28}{len(runs):>5}{len(done):>9}{median:>10}{fast:>10}{slow:>10}")
    lines.append("(median counts runs that never reached the target as slower than all that did)")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- the chart

def plot_progress(runs_by_arm: dict[str, list[Run]], target: float, out_png: str | Path,
                  title: str = "Progress toward the target", words: Wording = Wording()) -> Path:
    """Draw the progress chart. Arms get colors in the order given (max 4)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    arms = list(runs_by_arm)
    if not 1 <= len(arms) <= len(SERIES_COLORS):
        raise ValueError(f"need 1 to {len(SERIES_COLORS)} arms, got {len(arms)}")
    all_runs = [r for runs in runs_by_arm.values() for r in runs]
    synthetic = any(r.meta.get("synthetic") for r in all_runs)
    horizon = max((r.duration for r in all_runs), default=1.0) or 1.0
    grid = np.linspace(0, horizon, 300)
    stats = {arm: arm_stats(runs, grid, target) for arm, runs in runs_by_arm.items()}
    show_conflicts = any(np.isfinite(s["conflicts"]).any() for s in stats.values())

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS,
                         "axes.labelcolor": INK_SECONDARY, "xtick.color": INK_SECONDARY,
                         "ytick.color": INK_SECONDARY, "text.color": INK})
    ncols = 3 if show_conflicts else 2
    fig, axes = plt.subplots(1, ncols, figsize=(5.2 * ncols, 4.6), facecolor=SURFACE)
    axes = np.atleast_1d(axes)
    for ax in axes:
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_xlabel("time since start (s)")
        ax.set_xlim(0, horizon)

    def label_ends(ax, items, span):
        # Direct labels at the right ends of the lines, but only when every end is clearly apart.
        # If any two ends are close, label none: a label next to two overlapping lines would
        # read as naming only one of them. The legend always carries the names.
        ys = sorted(y for y, _ in items)
        if len(items) < 2 or all(b - a > 0.07 * span for a, b in zip(ys, ys[1:])):
            for y, text in items:
                ax.annotate(text, (horizon, y), xytext=(6, 0), textcoords="offset points",
                            va="center", ha="left", fontsize=9, color=INK, annotation_clip=False)

    ax1, ax2 = axes[0], axes[1]
    ymax = max(float(s["q75"].max()) for s in stats.values())
    ends1, ends2 = [], []
    for i, arm in enumerate(arms):
        c, s = SERIES_COLORS[i], stats[arm]
        ax1.fill_between(grid, s["q25"], s["q75"], color=c, alpha=0.12, linewidth=0)
        ax1.plot(grid, s["median"], color=c, linewidth=2.2, solid_capstyle="round", label=f"{arm} (n={len(runs_by_arm[arm])})")
        ax2.plot(grid, 100 * s["reached"], color=c, linewidth=2.2, solid_capstyle="round")
        ends1.append((float(s["median"][-1]), arm))
        ends2.append((100 * float(s["reached"][-1]), arm))
    label_ends(ax1, ends1, max(ymax, target))
    label_ends(ax2, ends2, 100)
    ax1.axhline(target, color=INK_SECONDARY, linewidth=1.5, linestyle=(0, (4, 2.7)), zorder=1)
    ax1.annotate(f"target {target:g}", (0, target), xytext=(4, 4), textcoords="offset points",
                 fontsize=8.5, color=INK_SECONDARY)
    top1 = max(ymax, target) * 1.12
    ax1.set_ylim(-0.03 * top1, top1)                       # room below 0 so lines at 0 stay visible
    if float(target).is_integer() and all(float(v).is_integer() for r in all_runs for _, v in progress_curve(r)):
        ax1.yaxis.set_major_locator(MaxNLocator(integer=True))     # whole-number scores get whole-number ticks
    ax1.set_ylabel(words.score)
    ax1.set_title(words.score_title, loc="left", fontsize=10, color=INK)
    ax2.set_ylim(-3, 105)
    ax2.set_ylabel(f"% of runs that reached {target:g}{words.unit}")
    ax2.set_title("Runs that reached the target", loc="left", fontsize=10, color=INK)

    if show_conflicts:
        ax3 = axes[2]
        ends3 = []
        ymax3 = max(float(np.nanmax(s["conflicts"])) for s in stats.values() if np.isfinite(s["conflicts"]).any())
        for i, arm in enumerate(arms):
            s = stats[arm]
            if np.isfinite(s["conflicts"]).any():
                ax3.plot(grid, s["conflicts"], color=SERIES_COLORS[i], linewidth=2.2, solid_capstyle="round")
                last = s["conflicts"][np.isfinite(s["conflicts"])][-1]
                ends3.append((float(last), arm))
        label_ends(ax3, ends3, max(ymax3, 1))
        top3 = max(ymax3, 1) * 1.12
        ax3.set_ylim(-0.03 * top3, top3)
        ax3.set_ylabel(words.violations)
        ax3.set_title(words.violations_title, loc="left", fontsize=10, color=INK)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(arms), frameon=False, fontsize=9.5,
               bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK, y=0.995)
    if synthetic:
        fig.text(0.01, 0.015, "SYNTHETIC DATA: made-up numbers, not from real agents. "
                 "This tests the chart, it is not a result.", fontsize=9.5, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0.04 if synthetic else 0, 0.93, 0.92))
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return out_png


# ------------------------------------------------------------------------------- command line

def group_by_arm(runs: Sequence[Run], order: Sequence[str] | None = None) -> dict[str, list[Run]]:
    groups: dict[str, list[Run]] = defaultdict(list)
    for r in runs:
        groups[r.arm].append(r)
    names = list(order) if order else sorted(groups)
    missing = [a for a in names if a not in groups]
    if missing:
        raise SystemExit(f"no runs found for arm(s): {missing}; found: {sorted(groups)}")
    return {a: groups[a] for a in names}


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", help="directory containing run directories")
    p.add_argument("--target", type=float, required=True, help="score that counts as success")
    p.add_argument("--out", default="progress.png")
    p.add_argument("--arms", help="comma-separated arm names, in the order (and colors) to use")
    p.add_argument("--title", default="Progress toward the target")
    p.add_argument("--score-label", default=Wording.score, help="y-axis text of the first panel")
    p.add_argument("--violations-label", default=Wording.violations, help="y-axis text of the third panel")
    p.add_argument("--unit", default="", help="word after the target, for example ' cards'")
    args = p.parse_args(argv)
    words = Wording(score=args.score_label, violations=args.violations_label, unit=args.unit)
    runs = find_runs(args.root)
    if not runs:
        print(f"no runs (run.json files) under {args.root}", file=sys.stderr)
        return 1
    groups = group_by_arm(runs, args.arms.split(",") if args.arms else None)
    bad = sum(r.bad_lines for r in runs)
    if bad:
        print(f"warning: skipped {bad} unreadable log line(s)", file=sys.stderr)
    print(time_to_target_table(groups, args.target, words))
    print(f"chart: {plot_progress(groups, args.target, args.out, args.title, words)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
