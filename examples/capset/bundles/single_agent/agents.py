"""Control: ONE agent sees the whole deck and builds the pile alone (no slices, no other agents).
Same prompt style, same checks as the markdown-notes workers, so any difference is the split."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # examples/capset
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "markdown_notes"))   # its parse_pile helper
from agent_swarm.model import ModelError
from capset_problem import CapSetProblem, all_cards, card_from_str, card_to_str, completes_set, result_payload
from tools import parse_pile


def solver(ctx):
    n, target = ctx.params["n"], ctx.params["target"]
    prob = CapSetProblem(n)
    deck = [card_to_str(c) for c in all_cards(n)]
    own, dropped, last = [], [], None
    while not ctx.should_stop():
        held = [card_from_str(c) for c in own]
        blocked = [c for c in deck if c not in own and completes_set(card_from_str(c), held)]
        lines = [f"You may choose from these {len(deck)} cards: {' '.join(deck)}",
                 f"Your current pile ({len(own)} cards): {' '.join(own) if own else 'empty'}",
                 f"Cards you cannot add now (they would form a Set): {' '.join(blocked) if blocked else 'none'}"]
        if dropped:
            lines.append("Your last answer had cards that were dropped: " + "; ".join(f"{c} ({w})" for c, w in dropped))
        lines.append("Reply with one line: PILE: followed by your cards (keep the ones you hold, add more if you can).")
        try:
            text = ctx.ask("\n".join(lines), system=ctx.prompt, max_tokens=400, temperature=0.7)
        except ModelError as exc:
            ctx.emit("note", error=str(exc)[:200])
            time.sleep(2.0)
            continue
        accepted, dropped = [], []
        for c in own + [c for c in parse_pile(text, n) if c not in own]:
            if c not in deck:
                dropped.append((c, "not a card of the deck"))
            elif c in accepted:
                continue
            elif completes_set(card_from_str(c), [card_from_str(a) for a in accepted]):
                dropped.append((c, "forms a Set with cards already chosen"))
            else:
                accepted.append(c)
        own = accepted
        ev = prob.evaluate(own)
        key = (ev.ok, ev.score)
        if key != last:
            ctx.emit("result", **result_payload(ev))
            last = key
        if ev.ok and ev.score >= target:
            ctx.request_stop()
            break
