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
        t_start = time.time()                           # per-iteration timings go on the contribution event
        others = tools.other_piles(ctx.shared_dir, ctx.params, ctx.name)
        prompt = tools.build_prompt(prob, sid, own, others, dropped_last, hints=ctx.params.get('hints', True))
        t_read = time.time() - t_start                  # read everyone's notes and build the prompt
        t_ask = time.time()
        try:
            text = ctx.ask(prompt, system=ctx.prompt, max_tokens=200, temperature=0.7)
        except ModelError as exc:                       # our policy: note it, wait, try again
            ctx.emit("note", file=path.name, error=str(exc)[:200])
            time.sleep(2.0)
            continue
        t_llm = time.time() - t_ask
        proposed = tools.parse_pile(text, ctx.params["n"])
        waited = held = 0.0
        if ctx.params.get("locked"):
            # Competent variant: re-read the others and write under one short lock, so the check
            # and the write see the same state. The model call above is outside the lock.
            t0 = time.time()
            with tools.write_lock(ctx.shared_dir):
                waited = time.time() - t0
                others = tools.other_piles(ctx.shared_dir, ctx.params, ctx.name)
                others_cards = [c for pile in others.values() for c in pile]
                own, dropped_last = tools.accept(prob, sid, proposed, others_cards, keep=own)
                entry += 1
                tools.append_note(path, ctx.name, sid, entry, own, dropped_last)
            held = time.time() - t0 - waited
            ctx.emit("note", lock_wait=round(waited, 4), lock_held=round(held, 4))
        else:
            others_cards = [c for pile in others.values() for c in pile]
            own, dropped_last = tools.accept(prob, sid, proposed, others_cards, keep=own)
            entry += 1
            tools.append_note(path, ctx.name, sid, entry, own, dropped_last)
        # it_total = whole iteration (read + model + lock wait + lock held + the rest: parse, check, append);
        # the pause below is not counted
        ctx.emit("contribution", slice=sid, cards=own, it_total=round(time.time() - t_start, 4),
                 it_read=round(t_read, 4), it_llm=round(t_llm, 4), it_lock_wait=round(waited, 4),
                 it_lock_held=round(held, 4), prompt_chars=len(prompt))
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
        if ev.ok and ev.score >= ctx.params["target"] and ctx.params.get("stop_at_target", True):
            ctx.request_stop()
            break
        time.sleep(ctx.params.get("poll_seconds", 1.0))
