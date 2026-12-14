"""Event log: a record of what happened in a run, for charts and replays made afterwards.

Layout of one run directory::

    <run_dir>/run.json              what was run: arm, problem, sizes, seed, target, ...
    <run_dir>/events/<writer>.jsonl one file per writer (agent, orchestrator, ...)

Every writer appends only to its own file, so processes on different nodes never write to the
same file (appends to a shared file are unreliable on a parallel file system). ``load_run``
merges all the files into one list ordered by time.

One line = one event::

    {"v": 1, "t": 1765700000.12, "writer": "agent-01", "seq": 7,
     "type": "contribution", "agent": "agent-01", "data": {...}}

``t`` is wall-clock seconds (``time.time()``; clocks on different nodes agree to well under a
second, which is fine for charts). ``seq`` counts a writer's events and breaks ties.
Simulated runs pass their own ``t``.

Event types (``data`` fields are suggestions; ``result`` is the one the progress chart reads):

    run_start, run_end    start and end of the run (``run_end`` data: ``reason``)
    result                the official check of the *whole* candidate solution at this moment.
                          The problem's own checker produces it. The framework's chart reads
                          three fields and ignores the rest: ``ok`` (bool, the candidate is
                          valid), ``score`` (number, higher is better, counted only if ``ok``)
                          and, optionally, ``n_violations`` (how many constraints are broken).
                          Anything else is the problem's own detail.
    contribution          what one agent currently holds toward the shared solution (contents are the problem's own)
    message_sent          data: ``msg_id``, ``to``, ``channel``, ``bytes``
    message_received      data: ``msg_id``, ``sender``
    note                  an entry written to the shared markdown notes (data: ``file``, ``bytes``)
    llm_call              one model request (data: ``t_start``, ``t_end``, ``tokens_in``, ``tokens_out``)
    agent_state           data: ``state`` = working | waiting | done   (for the timeline view)
"""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

SCHEMA_VERSION = 1

EVENT_TYPES = frozenset({
    "run_start", "run_end", "result", "contribution",
    "message_sent", "message_received", "note", "llm_call", "agent_state",
})

_WRITER_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def _jsonable(obj: Any) -> Any:
    """Fallback for values json cannot write (e.g. numpy numbers); anything else is an error."""
    if hasattr(obj, "item"):
        return obj.item()
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    raise TypeError(f"cannot write {type(obj).__name__} to the event log")


def write_run_meta(run_dir: str | Path, *, arm: str, **meta: Any) -> Path:
    """Write ``run.json``. ``arm`` names the approach being measured (it groups runs in charts).

    Useful keys: problem, n_agents, seed, target (score that counts as success), synthetic
    (True for simulated data). Anything else the problem wants to record can go in too.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "run.json"
    path.write_text(json.dumps({"v": SCHEMA_VERSION, "arm": arm, **meta}, indent=2, default=_jsonable))
    return path


class EventLog:
    """Appends events to ``<run_dir>/events/<writer>.jsonl``. One instance per writer."""

    def __init__(self, run_dir: str | Path, writer: str, clock: Callable[[], float] = time.time):
        if not _WRITER_RE.match(writer):
            raise ValueError(f"writer name {writer!r} may only contain letters, digits, _ . -")
        self.writer = writer
        self.clock = clock
        events_dir = Path(run_dir) / "events"
        events_dir.mkdir(parents=True, exist_ok=True)
        self.path = events_dir / f"{writer}.jsonl"
        # continue the sequence numbers if this writer already has a file (a restarted agent)
        self._seq = sum(1 for _ in open(self.path, "rb")) if self.path.exists() else 0
        self._fh = open(self.path, "a", buffering=1, encoding="utf-8")
        self._lock = threading.Lock()

    def emit(self, type: str, agent: str | None = None, *, t: float | None = None, **data: Any) -> dict:
        """Record one event and return it. ``t`` defaults to the clock; simulations pass their own."""
        if type not in EVENT_TYPES:
            raise ValueError(f"unknown event type {type!r}; known: {sorted(EVENT_TYPES)}")
        with self._lock:
            event = {
                "v": SCHEMA_VERSION,
                "t": float(self.clock() if t is None else t),
                "writer": self.writer,
                "seq": self._seq,
                "type": type,
                "agent": agent,
                "data": data,
            }
            self._fh.write(json.dumps(event, separators=(",", ":"), default=_jsonable) + "\n")
            self._seq += 1
        return event

    def close(self) -> None:
        with self._lock:
            if not self._fh.closed:
                self._fh.close()

    def __enter__(self) -> "EventLog":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


@dataclass
class Run:
    run_dir: Path
    meta: dict
    events: list[dict]
    bad_lines: int = 0          # lines that could not be read (for example a write cut short by a crash)

    @property
    def arm(self) -> str:
        return str(self.meta.get("arm", "unknown"))

    @property
    def t0(self) -> float:
        """Start time: the ``run_start`` event if there is one, else the first event."""
        for e in self.events:
            if e["type"] == "run_start":
                return e["t"]
        return self.events[0]["t"] if self.events else 0.0

    @property
    def duration(self) -> float:
        """Seconds from start to the last event."""
        return (self.events[-1]["t"] - self.t0) if self.events else 0.0


def load_run(run_dir: str | Path) -> Run:
    """Read ``run.json`` and every writer's file; events come back ordered by time."""
    run_dir = Path(run_dir)
    meta_path = run_dir / "run.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    events: list[dict] = []
    bad = 0
    for path in sorted((run_dir / "events").glob("*.jsonl")):
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                    if not isinstance(event, dict) or not {"t", "writer", "seq", "type"} <= event.keys():
                        raise ValueError("missing fields")
                    float(event["t"])
                except (ValueError, TypeError):
                    bad += 1
                    continue
                event.setdefault("data", {})
                events.append(event)
    events.sort(key=lambda e: (e["t"], e["writer"], e["seq"]))
    return Run(run_dir=run_dir, meta=meta, events=events, bad_lines=bad)


def find_runs(root: str | Path) -> list[Run]:
    """Every run under ``root`` (any directory containing a ``run.json``)."""
    return [load_run(p.parent) for p in sorted(Path(root).rglob("run.json"))]
