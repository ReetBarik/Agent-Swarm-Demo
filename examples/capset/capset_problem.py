"""The card game "Set" as an optimisation problem (cap sets in F_3^n), in two versions.

Cards and Sets
--------------
A card has ``n`` features and each feature has 3 values (0, 1, 2), so the deck has 3**n
cards (81 for n=4). A **Set** is three different cards where, in every feature, the three
values are all the same or all different. Equivalently: the three values of every feature
add up to 0 modulo 3. (The code uses the second form; the tests check it against the first.)
A **cap** is a pile of cards that contains no Set. The goal is a cap that is as large as
possible. The true maximum is 2, 4, 9, 20, 45, 112 for n = 1..6 (n=1..4 are re-derived
exactly in the tests).

Version A  (``CapSetProblem``)
    Every agent sees the whole deck and builds one pile.

Version B  (``SlicedCapSetProblem``)
    The deck is split into ``3**k`` slices by the first ``k`` features of each card; each
    agent owns one slice and may only pick cards from it. The slices are put together at
    the end. A Set can use cards from several slices, so piles that are fine on their own
    can contain Sets once combined. The agents have to find out what the others chose.

Everything returned by the ``evaluate`` methods has a ``to_dict()`` so it can go straight
into an event log.

This file belongs to the cap-set demo, which plays the part of a scientist's own problem
definition. The framework (``agent_swarm``) does not import it.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

Card = tuple[int, ...]
Line = tuple[Card, Card, Card]  # a Set, with cards in sorted order


# --------------------------------------------------------------------------- cards

def all_cards(n: int) -> list[Card]:
    """Every card of the n-feature deck, in sorted order."""
    return list(itertools.product(range(3), repeat=n))


def card_to_str(card: Card) -> str:
    """(0, 1, 2) -> '012'. This is the form agents will read and write."""
    return "".join(str(v) for v in card)


def card_from_str(text: str) -> Card:
    return tuple(int(ch) for ch in text)


def third_card(a: Card, b: Card) -> Card:
    """The unique card that completes a Set with a and b (for a != b it differs from both)."""
    return tuple((-x - y) % 3 for x, y in zip(a, b))


def is_set(a: Card, b: Card, c: Card) -> bool:
    """True if the three cards are different and form a Set."""
    if a == b or a == c or b == c:
        return False
    return all((x + y + z) % 3 == 0 for x, y, z in zip(a, b, c))


def find_sets(pile: Iterable[Card]) -> list[Line]:
    """Every Set inside ``pile`` (each reported once, cards sorted). Pile cards must be valid."""
    cards = sorted(set(pile))
    present = set(cards)
    found: list[Line] = []
    for i, a in enumerate(cards):
        for b in cards[i + 1:]:
            c = third_card(a, b)
            # a < b and c differs from both, so requiring c > b reports each Set exactly once
            if c > b and c in present:
                found.append((a, b, c))
    return found


def completes_set(card: Card, pile: Iterable[Card]) -> bool:
    """True if adding ``card`` to ``pile`` would create a Set (``card`` itself is ignored if present)."""
    others = set(pile)
    others.discard(card)
    for a in others:
        if third_card(card, a) in others:
            return True
    return False


def blocked_cards(candidates: Iterable[Card], pile: Iterable[Card]) -> list[Card]:
    """The candidates that cannot be added to ``pile`` without creating a Set."""
    pile = set(pile)
    return [c for c in candidates if c not in pile and completes_set(c, pile)]


def random_greedy_cap(n: int, rng: random.Random, allowed: Sequence[Card] | None = None,
                      start: Iterable[Card] = ()) -> list[Card]:
    """A maximal cap built by trying cards in random order. ``start`` must already be a cap.

    This is a trivial reference algorithm (and a way to produce valid test piles), not a
    good solver.
    """
    pile = set(start)
    order = list(allowed if allowed is not None else all_cards(n))
    rng.shuffle(order)
    for card in order:
        if card not in pile and not completes_set(card, pile):
            pile.add(card)
    return sorted(pile)


# ------------------------------------------------------------------ reading agent output

def normalize_pile(raw: Any, n: int) -> tuple[list[Card], list[str]]:
    """Turn whatever an agent produced into a list of valid, distinct cards plus error messages.

    Accepts a list whose items are strings like '0120' or sequences like [0, 1, 2, 0].
    Bad items and repeats are dropped and reported, never raised.
    """
    errors: list[str] = []
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Iterable):
        return [], [f"pile must be a list of cards, got {type(raw).__name__}"]
    cards: list[Card] = []
    seen: set[Card] = set()
    for item in raw:
        try:
            if isinstance(item, str):
                card = tuple(int(ch) for ch in item.strip())
                if len(item.strip()) != n:
                    raise ValueError("wrong length")
            else:
                card = tuple(int(v) for v in item)
                if any(isinstance(v, bool) or v != int(v) for v in item):
                    raise ValueError("not integers")
        except (TypeError, ValueError):
            errors.append(f"unreadable card {item!r}")
            continue
        if len(card) != n:
            errors.append(f"card {item!r} has {len(card)} features, expected {n}")
        elif any(v not in (0, 1, 2) for v in card):
            errors.append(f"card {item!r} has a value outside 0, 1, 2")
        elif card in seen:
            errors.append(f"card {card_to_str(card)} listed more than once")
        else:
            seen.add(card)
            cards.append(card)
    return cards, errors


# ------------------------------------------------------------------------- Version A

@dataclass
class Evaluation:
    """Result of checking one pile on the whole deck."""

    cards: list[Card]
    sets: list[Line]
    errors: list[str] = field(default_factory=list)

    @property
    def size(self) -> int:
        return len(self.cards)

    @property
    def ok(self) -> bool:
        """True when the pile was read without problems and contains no Set."""
        return not self.errors and not self.sets

    @property
    def score(self) -> int:
        """Pile size if ``ok`` else 0."""
        return self.size if self.ok else 0

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "size": self.size,
            "score": self.score,
            "cards": [card_to_str(c) for c in self.cards],
            "sets": [[card_to_str(c) for c in line] for line in self.sets],
            "errors": list(self.errors),
        }


class CapSetProblem:
    """Version A: one pile built from the whole deck."""

    def __init__(self, n: int):
        if n < 1:
            raise ValueError("n must be at least 1")
        self.n = n
        self.deck = all_cards(n)

    def evaluate(self, raw_pile: Any) -> Evaluation:
        cards, errors = normalize_pile(raw_pile, self.n)
        return Evaluation(cards=sorted(cards), sets=find_sets(cards), errors=errors)


# ------------------------------------------------------------------------- Version B

@dataclass
class SlicedEvaluation:
    """Result of checking the combined piles of all slices."""

    piles: dict[str, list[Card]]           # cleaned pile of each slice
    sets: list[Line]                       # every Set in the combined pile
    set_slices: list[tuple[str, ...]]      # for each Set, the sorted slice ids its cards belong to
    errors: dict[str, list[str]]           # per-slice problems (unreadable or out-of-slice cards)

    @property
    def combined(self) -> list[Card]:
        return sorted(c for pile in self.piles.values() for c in pile)

    @property
    def size(self) -> int:
        return len(self.combined)

    @property
    def ok(self) -> bool:
        return not any(self.errors.values()) and not self.sets

    @property
    def score(self) -> int:
        return self.size if self.ok else 0

    @property
    def local_sets(self) -> list[Line]:
        """Sets whose three cards all lie in one slice (that agent could have seen them)."""
        return [s for s, ids in zip(self.sets, self.set_slices) if len(ids) == 1]

    @property
    def cross_sets(self) -> list[Line]:
        """Sets using cards of several slices (only visible once piles are combined)."""
        return [s for s, ids in zip(self.sets, self.set_slices) if len(ids) > 1]

    @property
    def sets_by_slice(self) -> dict[str, int]:
        """How many Sets each slice's cards take part in."""
        counts = {sid: 0 for sid in self.piles}
        for ids in self.set_slices:
            for sid in ids:
                counts[sid] += 1
        return counts

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "size": self.size,
            "score": self.score,
            "piles": {sid: [card_to_str(c) for c in pile] for sid, pile in self.piles.items()},
            "sets": [[card_to_str(c) for c in line] for line in self.sets],
            "set_slices": [list(ids) for ids in self.set_slices],
            "n_local_sets": len(self.local_sets),
            "n_cross_sets": len(self.cross_sets),
            "sets_by_slice": self.sets_by_slice,
            "errors": {sid: list(e) for sid, e in self.errors.items() if e},
        }


class SlicedCapSetProblem:
    """Version B: the deck is cut into 3**k slices by the first k features of each card.

    A slice id is the string of those k feature values, e.g. '01' for k=2.
    """

    def __init__(self, n: int, k: int):
        if not 1 <= k < n:
            raise ValueError("need 1 <= k < n")
        self.n = n
        self.k = k
        self.deck = all_cards(n)
        self.slice_ids = ["".join(str(v) for v in p) for p in itertools.product(range(3), repeat=k)]
        self._slices: dict[str, list[Card]] = {sid: [] for sid in self.slice_ids}
        for card in self.deck:
            self._slices[self.slice_of(card)].append(card)

    def slice_of(self, card: Card) -> str:
        return "".join(str(v) for v in card[: self.k])

    def slice_cards(self, slice_id: str) -> list[Card]:
        """The cards agent ``slice_id`` is allowed to choose from."""
        return list(self._slices[slice_id])

    def evaluate(self, raw_piles: Mapping[str, Any]) -> SlicedEvaluation:
        """Check the combined result. Slices missing from ``raw_piles`` count as empty piles."""
        unknown = set(raw_piles) - set(self.slice_ids)
        if unknown:
            raise KeyError(f"unknown slice ids: {sorted(unknown)}")
        piles: dict[str, list[Card]] = {}
        errors: dict[str, list[str]] = {}
        for sid in self.slice_ids:
            cards, errs = normalize_pile(raw_piles.get(sid, []), self.n)
            mine = [c for c in cards if self.slice_of(c) == sid]
            for c in cards:
                if self.slice_of(c) != sid:
                    errs.append(f"card {card_to_str(c)} does not belong to slice {sid}")
            piles[sid] = sorted(mine)
            errors[sid] = errs
        combined = [c for pile in piles.values() for c in pile]
        sets = find_sets(combined)
        set_slices = [tuple(sorted({self.slice_of(c) for c in line})) for line in sets]
        return SlicedEvaluation(piles=piles, sets=sets, set_slices=set_slices, errors=errors)

    def blocked_in_slice(self, slice_id: str, all_piles: Mapping[str, Iterable[Card]]) -> list[Card]:
        """Cards of ``slice_id`` that cannot be added without creating a Set, given every pile.

        This is what an agent could work out if it knew the other piles (and its own).
        """
        combined = [c for pile in all_piles.values() for c in pile]
        return blocked_cards(self._slices[slice_id], combined)


class PartitionedCapSetProblem(SlicedCapSetProblem):
    """Like SlicedCapSetProblem, but the deck is dealt into ``parts`` groups of near-equal size
    (card number modulo ``parts``), so the worker count can be any number, e.g. a power of 2.

    Group ids are zero-padded numbers ('000', '001', ...). Sets can span groups, as with slices.
    """

    def __init__(self, n: int, parts: int):
        if not 2 <= parts <= 3 ** n:
            raise ValueError("need 2 <= parts <= 3**n")
        self.n = n
        self.k = None
        self.parts = parts
        self.deck = all_cards(n)
        self.slice_ids = [f"{i:03d}" for i in range(parts)]
        self._slices = {sid: [] for sid in self.slice_ids}
        for card in self.deck:
            self._slices[self.slice_of(card)].append(card)

    def slice_of(self, card: Card) -> str:
        number = 0
        for v in card:
            number = number * 3 + v
        return f"{number % self.parts:03d}"


# ----------------------------------------------------------------------------- event logging

def result_payload(evaluation: Any) -> dict:
    """The ``data`` of a ``result`` event: what the framework's chart reads (``ok``, ``score``,
    ``n_violations``) plus this problem's own detail (cards, Sets)."""
    payload = evaluation.to_dict()
    payload["n_violations"] = len(payload["sets"])
    return payload
