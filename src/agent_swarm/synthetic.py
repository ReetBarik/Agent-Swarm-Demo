"""SYNTHETIC runs, to test the event log and charts before any real agents exist.

The "agents" here are plain code (random greedy pile building) and the timings are made up.
The evaluations ARE real (they come from ``agent_swarm.problems.capset``), but nothing here
says anything about how LLM agents behave. Every run is marked ``synthetic`` in ``run.json``
and the charts say so on their face.

Two stand-in arms on Version B (deck split into 3**k slices, one agent per slice):

``stitch_then_repair``  Agents build piles alone, in parallel. An orchestrator combines them,
                        finds the Sets, and tells the owner of one card in each Set to drop
                        it; those agents refill at the same time, using the piles as they were
                        at the start of the round, so new clashes can appear.
``sequential_sharing``  Agents go one after another and see everything chosen before them.

    python -m agent_swarm.synthetic OUT_DIR [--n 4 --k 2 --seeds 5]
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from agent_swarm.eventlog import EventLog, evaluation_payload, write_run_meta
from agent_swarm.problems.capset import SlicedCapSetProblem, card_to_str, completes_set

ARMS = ("stitch_then_repair", "sequential_sharing")


def _build(problem, rng, sid, others):
    """An agent's pile for slice ``sid``: random greedy, avoiding Sets with ``others``."""
    order = problem.slice_cards(sid)
    rng.shuffle(order)
    pile = []
    for card in order:
        if card in others:                       # already kept by this agent (or not its to take)
            continue
        if not completes_set(card, others + pile):
            pile.append(card)
    return pile


def simulate_run(run_dir, arm: str, n: int, k: int, seed: int, target: int, max_rounds: int = 12) -> None:
    rng = random.Random(seed)
    problem = SlicedCapSetProblem(n, k)
    ids = problem.slice_ids
    write_run_meta(run_dir, arm=arm, problem="capset_sliced", n=n, k=k, n_agents=len(ids),
                   seed=seed, target=target, synthetic=True)
    orch = EventLog(run_dir, "orchestrator")
    agents = {sid: EventLog(run_dir, f"agent-{sid}") for sid in ids}
    t = 1_700_000_000.0                       # virtual clock; only differences matter
    orch.emit("run_start", t=t, arm=arm)

    def agent_pile(sid, pile, t_end, t_start):
        agents[sid].emit("llm_call", f"agent-{sid}", t=t_end, t_start=t_start, t_end=t_end)
        agents[sid].emit("pile", f"agent-{sid}", t=t_end, slice=sid, cards=[card_to_str(c) for c in pile])

    piles: dict[str, list] = {}
    if arm == "sequential_sharing":
        for sid in ids:
            start = t
            earlier = [c for p in piles.values() for c in p]
            t += rng.uniform(4, 12)
            piles[sid] = _build(problem, rng, sid, earlier)
            agent_pile(sid, piles[sid], t, start)
            orch.emit("result", t=t, **evaluation_payload(problem.evaluate(piles)))
    elif arm == "stitch_then_repair":
        t_round = t
        finish = {}
        for sid in ids:                                  # first pass: everyone alone, in parallel
            finish[sid] = t_round + rng.uniform(4, 12)
            piles[sid] = _build(problem, rng, sid, [])
            agent_pile(sid, piles[sid], finish[sid], t_round)
        t = max(finish.values())
        for round_no in range(max_rounds):
            result = problem.evaluate(piles)
            orch.emit("result", t=t, **evaluation_payload(result))
            if result.ok:
                break
            drop = {}                                    # one card per Set, from the last slice involved
            for line in result.sets:
                victim = max(line, key=lambda c: problem.slice_of(c))
                drop.setdefault(problem.slice_of(victim), set()).add(victim)
            snapshot = {s: list(p) for s, p in piles.items()}
            t_start = t + 1.0                            # orchestrator checks, then messages the owners
            ends = []
            for sid, cards in drop.items():
                orch.emit("message_sent", t=t_start, msg_id=f"r{round_no}-{sid}", to=f"agent-{sid}",
                          channel="repair", bytes=20 * len(cards))
                agents[sid].emit("message_received", f"agent-{sid}", t=t_start + 0.1,
                                 msg_id=f"r{round_no}-{sid}", sender="orchestrator")
                kept = [c for c in snapshot[sid] if c not in cards]
                others = [c for s, p in snapshot.items() if s != sid for c in p]
                t_end = t_start + rng.uniform(3, 8)
                refill = _build(problem, rng, sid, others + kept)
                piles[sid] = sorted(kept + refill)
                agent_pile(sid, piles[sid], t_end, t_start)
                ends.append(t_end)
            t = max(ends)
    else:
        raise ValueError(f"unknown arm {arm!r}; known: {ARMS}")
    orch.emit("run_end", t=t + 0.5, reason="finished")
    for log in [orch, *agents.values()]:
        log.close()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out_dir")
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--k", type=int, default=2)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--target", type=int, default=16)
    args = p.parse_args(argv)
    for arm in ARMS:
        for seed in range(args.seeds):
            simulate_run(Path(args.out_dir) / arm / f"seed{seed:02d}", arm, args.n, args.k, seed, args.target)
    print(f"wrote {len(ARMS) * args.seeds} synthetic runs under {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
