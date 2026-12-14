"""This swarm's tools and conventions: how notes look, how a pile is read, how a proposal is checked.

Written the way a scientist would write it. Nothing here is part of the framework.
"""

import contextlib
import fcntl
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # examples/capset, where the problem lives
from capset_problem import PartitionedCapSetProblem, SlicedCapSetProblem, card_from_str, completes_set  # noqa: E402

_PILE_LINE = re.compile(r"^PILE:(.*)$", re.M)


def problem(params):
    if params.get("parts"):
        return PartitionedCapSetProblem(params["n"], params["parts"])
    return SlicedCapSetProblem(params["n"], params["k"])


def n_workers(params):
    return params["parts"] if params.get("parts") else 3 ** params["k"]


def parse_pile(text, n, require_marker=False):
    """Card strings after the last 'PILE:' line, in order, without repeats. Unreadable tokens are skipped."""
    found = _PILE_LINE.findall(text)
    if not found and require_marker:
        return []
    body = found[-1] if found else text
    cards = []
    for tok in re.findall(r"(?<![0-2])[0-2]{%d}(?![0-2])" % n, body):
        if tok not in cards:
            cards.append(tok)
    return cards


def notes_path(shared_dir, agent_name):
    return Path(shared_dir) / "notes" / f"{agent_name}.md"


def latest_pile(path, n):
    """The pile an agent last wrote in its notes ([] if it has written none)."""
    try:
        return parse_pile(Path(path).read_text(encoding="utf-8"), n, require_marker=True)
    except FileNotFoundError:
        return []


def other_piles(shared_dir, params, me):
    """{agent name: its latest pile} for every worker except ``me``."""
    return {f"worker-{i:02d}": latest_pile(notes_path(shared_dir, f"worker-{i:02d}"), params["n"])
            for i in range(n_workers(params)) if f"worker-{i:02d}" != me}


def accept(prob, sid, proposed, others_cards, keep=()):
    """Keep the proposed cards that are in the slice and form no Set with ``others_cards`` or each
    other. Returns (accepted card strings, [(card, reason), ...] for the dropped ones)."""
    base = [card_from_str(c) for c in others_cards]
    accepted, dropped = [], []
    for c in list(keep) + [c for c in proposed if c not in keep]:
        card = card_from_str(c)
        if prob.slice_of(card) != sid:
            dropped.append((c, "not in your slice"))
        elif c in accepted:
            continue
        elif completes_set(card, base + [card_from_str(a) for a in accepted]):
            dropped.append((c, "forms a Set with cards already chosen"))
        else:
            accepted.append(c)
    return accepted, dropped


def blocked_in_slice(prob, sid, own, others_cards):
    """Cards of the slice that cannot be added now (they would form a Set with chosen cards)."""
    chosen = [card_from_str(c) for c in list(own) + list(others_cards)]
    return [c for c in (_s(card) for card in prob.slice_cards(sid))
            if c not in own and completes_set(card_from_str(c), chosen)]


def _s(card):
    return "".join(str(v) for v in card)


def build_prompt(prob, sid, own, others, dropped_last, hints=True):
    mine = [_s(c) for c in prob.slice_cards(sid)]
    others_cards = [c for pile in others.values() for c in pile]
    blocked = blocked_in_slice(prob, sid, own, others_cards) if hints else None
    lines = [f"Your slice is {sid}. You may only choose from these {len(mine)} cards: {' '.join(mine)}",
             f"Your current pile ({len(own)} cards): {' '.join(own) if own else 'empty'}"]
    lines.append("Other workers' current piles:")
    for name, pile in sorted(others.items()):
        lines.append(f"  {name}: {' '.join(pile) if pile else 'empty'}")
    if hints:
        lines.append(f"Cards in your slice you cannot add now (they would form a Set): {' '.join(blocked) if blocked else 'none'}")
    if dropped_last:
        lines.append("Your last answer had cards that were dropped: " + "; ".join(f"{c} ({why})" for c, why in dropped_last))
    lines.append("Reply with one line: PILE: followed by your cards (keep the ones you hold, add more if you can).")
    return "\n".join(lines)


def append_note(path, name, sid, entry_no, pile, dropped):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    head = "" if path.exists() else f"# {name} (slice {sid})\n\n"
    lines = [f"## entry {entry_no} at {time.strftime('%H:%M:%S')}", f"PILE: {' '.join(pile)}"]
    if dropped:
        lines.append("dropped: " + "; ".join(f"{c} ({why})" for c, why in dropped))
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(head + "\n".join(lines) + "\n\n")      # one write per entry, so a reader never sees half of one


@contextlib.contextmanager
def write_lock(shared_dir):
    """One exclusive lock for the whole swarm (flock on shared/notes.lock). Whether flock is
    reliable on Aurora's shared filesystems is unverified; it is fine on one node's /tmp or home."""
    path = Path(shared_dir) / "notes.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
