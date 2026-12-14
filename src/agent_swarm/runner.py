"""Start a bundle's agents, enforce its limits, and log the run.

    python -m agent_swarm.runner BUNDLE_DIR RUN_DIR [--base-url URL | --fake] [--check]
                                 [--set KEY=VALUE]... [--arm NAME]

``--check`` only validates the bundle (no processes started, no compute spent).
``--set KEY=VALUE`` (repeatable) builds the swarm with the bundle's own ``make_swarm(**settings)``, so one
bundle serves a whole sweep; the settings are recorded in ``run.json``. ``--arm`` names the run's arm.
``--fake`` uses the bundle's stand-in model (``ModelSpec.fake``) instead of a server: a dry run.

This runner starts agents as processes on the machine it runs on. To spread a run over M nodes, start
the same command on every node (same bundle, run folder and ``--set`` values) with ``--node-rank R
--node-count M``, R = 0 .. M-1. Agent number n (as listed by the bundle) runs on node ``n % M``; each node
sends its agents, in turn, to the servers in the ``--base-url`` it was given (so give each node its own
servers to keep model calls on the node). Rank 0 owns the run: it writes ``run.json`` and the final
``run_end`` (after the other nodes report in), and the other ranks wait for it. Nodes share only the run
folder: a ``STOP`` file there carries a stop request from one node to all, the deadline is a wall-clock time in
``run.json``, and call/token limits (``max_llm_calls``, ``max_tokens``) apply per node. The bundle and
``ctx`` do not change.

How a run ends (``reason`` in the ``run_end`` event):
    finished      every agent returned on its own
    stopped       an agent called ``ctx.request_stop()`` and the agents then returned
    time_budget   the time limit passed (agents still running after ``grace`` seconds are terminated)
    agent_error   no limit or stop was involved, and at least one agent raised an error
                  (an error never stops the other agents; failed agents are always listed in
                  ``run_end`` and logged as ``agent_state`` = failed, whatever the reason)
"""

from __future__ import annotations

import argparse
import json
import os
import importlib.util
import multiprocessing as mp
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from agent_swarm.context import AgentContext, BudgetExceeded, Limits
from agent_swarm.eventlog import EventLog, write_run_meta
from agent_swarm.model import FunctionClient, ModelClient, ModelError, OpenAICompatClient
from agent_swarm.swarm import Bundle, BundleError, bundle_hash, load_bundle, split_entry


@dataclass
class RunSummary:
    run_dir: Path
    reason: str
    n_agents: int
    n_failed: int
    llm_calls: int
    tokens: int


def load_entry(root: Path, entry: str) -> Callable:
    """Import the scientist's file and return the function named in ``entry``."""
    file, func = split_entry(entry)
    path = (Path(root) / file).resolve()
    name = f"_bundle_{path.stem}"
    module = sys.modules.get(name)
    if module is None or getattr(module, "__file__", None) != str(path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module                     # dataclasses and pickling need the module registered
        spec.loader.exec_module(module)
    return getattr(module, func)


def pick_url(base_url: str, agent_no: int) -> str:
    """``base_url`` may list several servers separated by commas; agents are spread over them in turn."""
    urls = [u.strip() for u in base_url.split(",") if u.strip()]
    return urls[agent_no % len(urls)]


def make_client(bundle: Bundle, base_url: str | None, use_fake: bool, agent_no: int = 0) -> ModelClient:
    spec = bundle.swarm.model
    if use_fake:
        if not spec.fake:
            raise BundleError("--fake needs ModelSpec(fake='file.py:function') in swarm.py")
        return FunctionClient(load_entry(bundle.dir, spec.fake))
    url = base_url or spec.base_url
    if not url:
        raise BundleError("no model server address: pass base_url (or --base-url), or set ModelSpec.base_url, or use --fake")
    return OpenAICompatClient(pick_url(url, agent_no), spec.name)


def _read(root: Path, rel: str | None) -> str | None:
    return (root / rel).read_text(encoding="utf-8") if rel else None


def _agent_main(bundle_dir: str, role_name: str, index: int, run_dir: str, limits: Limits,
                base_url: str | None, use_fake: bool, agent_no: int = 0,
                settings: dict[str, Any] | None = None) -> None:
    """Body of one agent process."""
    bundle = load_bundle(bundle_dir, settings)
    role = next(r for r in bundle.swarm.roles if r.name == role_name)
    name = f"{role.name}-{index:02d}"
    sys.path.insert(0, str(bundle.dir))                # the agent's code may import its sibling files
    log = EventLog(run_dir, name)
    code = 0
    try:
        ctx = AgentContext(name=name, role=role.name, index=index, group=role.group,
                           task=_read(bundle.dir, bundle.swarm.task), prompt=_read(bundle.dir, role.prompt),
                           params=bundle.swarm.params, run_dir=Path(run_dir), log=log,
                           client=make_client(bundle, base_url, use_fake, agent_no), limits=limits)
        fn = load_entry(bundle.dir, role.entry)
        log.emit("agent_state", name, state="working")
        try:
            fn(ctx)
            log.emit("agent_state", name, state="done")
        except BudgetExceeded as exc:
            log.emit("agent_state", name, state="out_of_budget", budget=str(exc))
    except BaseException as exc:                       # the scientist's code failed: record it, carry on with the run
        log.emit("agent_state", name, state="failed", error=f"{type(exc).__name__}: {exc}",
                 traceback=traceback.format_exc()[-3000:])
        code = 1
    finally:
        log.close()
    sys.exit(code)


def _wait_for_meta(run_dir: Path, timeout: float, poll: float = 0.2) -> dict:
    """Follower nodes: wait for rank 0 to write ``run.json`` (it may be half-written when first seen)."""
    end = time.time() + timeout
    while time.time() < end:
        try:
            meta = json.loads((run_dir / "run.json").read_text())
            if "t_deadline" in meta:
                return meta
        except (OSError, ValueError):
            pass
        time.sleep(poll)
    raise BundleError(f"node waited {timeout:g} s and rank 0 never wrote {run_dir}/run.json")


def _end_reason(terminated: bool, stop: bool, past_deadline: bool, failed: bool) -> str:
    if terminated:
        return "stopped" if stop else "time_budget"
    if past_deadline:
        return "time_budget"
    if stop:
        return "stopped"
    return "agent_error" if failed else "finished"


def run_bundle(bundle_dir: str | Path, run_dir: str | Path, *, base_url: str | None = None,
               use_fake: bool = False, extra_meta: dict[str, Any] | None = None,
               settings: dict[str, Any] | None = None, arm: str | None = None,
               grace: float = 10.0, poll: float = 0.2,
               node_rank: int = 0, node_count: int = 1, node_wait: float = 120.0) -> RunSummary:
    """Run a bundle to the end. Raises ``BundleError`` before starting anything if it is unusable.

    With ``node_count`` > 1 this call runs only this node's share of the agents (see the module doc).
    """
    if not 0 <= node_rank < node_count:
        raise BundleError(f"node rank {node_rank} is not in 0..{node_count - 1}")
    bundle = load_bundle(bundle_dir, settings)
    make_client(bundle, base_url, use_fake)            # fail now, not inside every agent
    swarm = bundle.swarm
    run_dir = Path(run_dir)
    multi = node_count > 1
    agents = bundle.agents()
    if node_rank == 0:
        if (run_dir / "run.json").exists():
            raise BundleError(f"{run_dir} already holds a run; choose a new folder")
        deadline = time.time() + swarm.budget.max_seconds
        meta = {"arm": arm or swarm.name, "n_agents": len(agents), "roles": {r.name: r.count for r in swarm.roles},
                "params": swarm.params, "model": swarm.model.name, "budget": asdict(swarm.budget),
                "bundle_sha256": bundle_hash(bundle.dir), "settings": settings or {}, "fake_model": use_fake,
                "synthetic": False, "t_deadline": deadline}
        if multi:
            meta["node_count"] = node_count
        meta.update(extra_meta or {})
        (run_dir / "shared").mkdir(parents=True, exist_ok=True)
        (run_dir / "nodes").mkdir(exist_ok=True)
        write_run_meta(run_dir, **meta)
    else:
        deadline = float(_wait_for_meta(run_dir, node_wait)["t_deadline"])
    mine = [a for n, a in enumerate(agents) if n % node_count == node_rank]
    stop_file = run_dir / "STOP"

    mpc = mp.get_context("spawn")
    limits = Limits(deadline=deadline, calls=mpc.Value("q", 0), tokens=mpc.Value("q", 0), stop=mpc.Event(),
                    max_calls=swarm.budget.max_llm_calls, max_tokens=swarm.budget.max_tokens)
    runner_log = EventLog(run_dir, "runner" if node_rank == 0 else f"runner-{node_rank:02d}")
    if node_rank == 0:
        runner_log.emit("run_start", arm=swarm.name, n_agents=len(agents))
    # the position among THIS node's agents picks the model server, so a node's agents use its own servers
    procs = [mpc.Process(target=_agent_main, name=name,
                         args=(str(bundle.dir), role.name, i, str(run_dir), limits, base_url, use_fake, j, settings))
             for j, (role, i, name) in enumerate(mine)]
    for p in procs:
        p.start()

    terminated: set[str] = set()
    stop_seen_at: float | None = None
    stop_sent = False
    while any(p.is_alive() for p in procs):
        now = time.time()
        if multi:                                      # carry a stop request between nodes through the run folder
            if limits.stop.is_set() and not stop_sent:
                stop_file.touch()
                stop_sent = True
            elif not limits.stop.is_set() and stop_file.exists():
                limits.stop.set()
        if limits.stop.is_set() and stop_seen_at is None:
            stop_seen_at = now
        overdue = now > deadline + grace or (stop_seen_at is not None and now > stop_seen_at + grace)
        if overdue:
            for p in procs:
                if p.is_alive():
                    terminated.add(p.name)
                    p.terminate()
            for p in procs:
                p.join(5.0)
                if p.is_alive():
                    p.kill()
            break
        time.sleep(poll)
    for p in procs:
        p.join()

    failed = [p.name for p in procs if p.exitcode not in (0, None) and p.name not in terminated]
    over = time.time() >= deadline                     # judged now: waiting for other nodes below must not change it
    if multi and limits.stop.is_set() and not stop_sent:
        stop_file.touch()                              # an agent asked to stop right at the end
    for name in sorted(terminated):
        runner_log.emit("agent_state", name, state="terminated", why="still running after the limit")
    calls, tokens = int(limits.calls.value), int(limits.tokens.value)
    node = {"rank": node_rank, "terminated": sorted(terminated), "failed": failed, "stop": limits.stop.is_set(),
            "calls": calls, "tokens": tokens, "n_agents": len(procs)}
    if node_rank != 0:                                 # report to rank 0 (write then rename: never half-read)
        tmp = run_dir / "nodes" / f".rank-{node_rank:02d}.tmp"
        tmp.write_text(json.dumps(node))
        os.replace(tmp, run_dir / "nodes" / f"rank-{node_rank:02d}.json")
        runner_log.close()
        return RunSummary(run_dir, _end_reason(bool(terminated), node["stop"], over, bool(failed)),
                          len(procs), len(failed), calls, tokens)

    nodes, missing = [node], []
    if multi:                                          # wait for the other nodes to report in
        give_up = time.time() + min(node_wait, grace + 30.0)
        for r in range(1, node_count):
            f = run_dir / "nodes" / f"rank-{r:02d}.json"
            while not f.exists() and time.time() < give_up:
                time.sleep(poll)
            if f.exists():
                nodes.append(json.loads(f.read_text()))
            else:
                missing.append(r)
    terminated_all = any(n["terminated"] for n in nodes)
    failed_all = [x for n in nodes for x in n["failed"]]
    stop_all = any(n["stop"] for n in nodes)
    reason = _end_reason(terminated_all, stop_all, over, bool(failed_all) or bool(missing))
    calls, tokens = sum(n["calls"] for n in nodes), sum(n["tokens"] for n in nodes)
    extra = {"nodes": node_count, "missing_nodes": missing} if multi else {}
    runner_log.emit("run_end", reason=reason, n_failed=len(failed_all), failed=failed_all,
                    llm_calls=calls, tokens=tokens, **extra)
    runner_log.close()
    return RunSummary(run_dir, reason, len(agents), len(failed_all), calls, tokens)


def parse_settings(items: Sequence[str]) -> dict[str, Any]:
    """``["k=3", "name=abc"]`` -> ``{"k": 3, "name": "abc"}``. Raises ``BundleError`` on a malformed item."""
    out: dict[str, Any] = {}
    for item in items:
        key, eq, raw = item.partition("=")
        if not eq or not key.isidentifier():
            raise BundleError(f"--set wants KEY=VALUE with KEY a plain name, got {item!r}")
        try:
            out[key] = json.loads(raw)
        except ValueError:
            out[key] = raw
    return out


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bundle")
    p.add_argument("run_dir", nargs="?")
    p.add_argument("--base-url", help="model server address, e.g. http://nodename:8000/v1 (several, comma-separated: agents are spread over them)")
    p.add_argument("--fake", action="store_true", help="use the bundle's stand-in model (dry run)")
    p.add_argument("--check", action="store_true", help="only validate the bundle")
    p.add_argument("--set", dest="settings", action="append", default=[], metavar="KEY=VALUE",
                   help="a setting for the bundle's make_swarm(**settings), repeatable; VALUE is JSON "
                        "when it parses (3, 0.5, true, \"text\"), else plain text")
    p.add_argument("--node-rank", type=int, default=0, help="this node's number, 0 .. node-count-1 (rank 0 owns the run)")
    p.add_argument("--node-count", type=int, default=1, help="how many nodes share the run (the same command runs on each)")
    p.add_argument("--arm", help="name this run's arm in run.json (default: the swarm's name); charts group runs by it")
    args = p.parse_args(argv)
    try:
        settings = parse_settings(args.settings)
        bundle = load_bundle(args.bundle, settings)
        if args.check:
            n = len(bundle.agents())
            print(f"bundle ok: {bundle.swarm.name!r}, {n} agent(s) in {len(bundle.swarm.roles)} role(s), "
                  f"budget {bundle.swarm.budget.max_seconds:g} s")
            return 0
        if not args.run_dir:
            p.error("run_dir is required unless --check is given")
        summary = run_bundle(args.bundle, args.run_dir, base_url=args.base_url, use_fake=args.fake,
                             settings=settings, arm=args.arm,
                             node_rank=args.node_rank, node_count=args.node_count)
    except BundleError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"run ended: {summary.reason}; {summary.n_agents} agents, {summary.n_failed} failed, "
          f"{summary.llm_calls} model calls, {summary.tokens} tokens; log in {summary.run_dir}")
    return 0 if summary.n_failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
