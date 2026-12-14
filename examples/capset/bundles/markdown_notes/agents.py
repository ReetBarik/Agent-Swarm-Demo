"""The two roles of the markdown-notes baseline."""

import time

import tools
from agent_swarm.model import ModelError
from capset_problem import result_payload


def worker(ctx):
    prob = tools.problem(ctx.params)
    sid = prob.slice_ids[ctx.index]
    path = tools.notes_path(ctx.shared_dir, ctx.name)
    own, dropped_last, entry = [], [], 0
    while not ctx.should_stop():
        others = tools.other_piles(ctx.shared_dir, ctx.params, ctx.name)
        prompt = tools.build_prompt(prob, sid, own, others, dropped_last)
        try:
            text = ctx.ask(prompt, system=ctx.prompt, max_tokens=200, temperature=0.7)
        except ModelError as exc:                       # our policy: note it, wait, try again
            ctx.emit("note", file=path.name, error=str(exc)[:200])
            time.sleep(2.0)
            continue
        others_cards = [c for pile in others.values() for c in pile]
        proposed = tools.parse_pile(text, ctx.params["n"])
        own, dropped_last = tools.accept(prob, sid, proposed, others_cards, keep=own)
        entry += 1
        tools.append_note(path, ctx.name, sid, entry, own, dropped_last)
        ctx.emit("contribution", slice=sid, cards=own)
        time.sleep(ctx.params.get("pause_seconds", 0.0))


def orchestrator(ctx):
    prob = tools.problem(ctx.params)
    last = None
    while not ctx.should_stop():
        piles = {sid: tools.latest_pile(tools.notes_path(ctx.shared_dir, f"worker-{i:02d}"), ctx.params["n"])
                 for i, sid in enumerate(prob.slice_ids)}
        ev = prob.evaluate(piles)
        key = (ev.ok, ev.score, len(ev.sets))
        if key != last:
            ctx.emit("result", **result_payload(ev))
            last = key
        if ev.ok and ev.score >= ctx.params["target"]:
            ctx.request_stop()
            break
        time.sleep(ctx.params.get("poll_seconds", 1.0))
