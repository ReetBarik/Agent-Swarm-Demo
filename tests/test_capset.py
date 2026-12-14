"""Verification of the cap-set problem code (agent_swarm.problems.capset). No agents, no GPU.

The code under test finds Sets with the "values add up to 0 mod 3" form. These tests check it
against independent formulations: the literal card-game rule, brute force over all triples,
and an exact integer-programming solver for the known maximum pile sizes.

Run:  python -m pytest tests/test_capset.py -q
"""

import itertools
import random

import numpy as np
import pytest
from scipy.optimize import LinearConstraint, milp

from agent_swarm.problems.capset import (
    CapSetProblem,
    SlicedCapSetProblem,
    all_cards,
    blocked_cards,
    card_from_str,
    card_to_str,
    completes_set,
    find_sets,
    is_set,
    normalize_pile,
    random_greedy_cap,
    third_card,
)


# ---- independent reference implementations (written from the game rule, not the code) ----

def game_rule_is_set(a, b, c):
    """Literal rule of the game: three different cards; each feature all-same or all-different."""
    if len({a, b, c}) != 3:
        return False
    return all(len({x, y, z}) in (1, 3) for x, y, z in zip(a, b, c))


def brute_force_sets(pile):
    """All Sets in the pile by testing every triple with the literal rule."""
    return sorted(tuple(sorted(t)) for t in itertools.combinations(set(pile), 3) if game_rule_is_set(*t))


def all_lines(n):
    return [t for t in itertools.combinations(all_cards(n), 3) if game_rule_is_set(*t)]


def exact_max_cap(n):
    """Largest pile with no Set, by integer programming over the literal-rule lines."""
    cards = all_cards(n)
    index = {c: i for i, c in enumerate(cards)}
    lines = all_lines(n)
    A = np.zeros((len(lines), len(cards)))
    for row, line in enumerate(lines):
        for card in line:
            A[row, index[card]] = 1
    res = milp(
        c=-np.ones(len(cards)),
        constraints=LinearConstraint(A, ub=2),  # at most 2 of the 3 cards of any Set
        integrality=np.ones(len(cards)),
        bounds=(0, 1),
    )
    assert res.status == 0, res.message
    chosen = [cards[i] for i, v in enumerate(res.x) if v > 0.5]
    return len(chosen), chosen


# ------------------------------------------------------------------------------ rules

@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_is_set_matches_game_rule_on_every_triple(n):
    cards = all_cards(n)
    for a, b, c in itertools.combinations(cards, 3):
        assert is_set(a, b, c) == game_rule_is_set(a, b, c), (a, b, c)


def test_is_set_examples():
    assert is_set((0, 0, 0, 0), (1, 1, 1, 1), (2, 2, 2, 2))      # all different everywhere
    assert is_set((0, 1, 2, 0), (0, 2, 1, 0), (0, 0, 0, 0))      # same, different, same, ...
    assert not is_set((0, 0), (0, 1), (1, 0))
    assert not is_set((0, 0), (0, 0), (0, 0))                    # repeated cards are never a Set
    assert not is_set((0, 0), (1, 1), (1, 1))


def test_third_card_completes_a_set_and_is_unique():
    for n in (2, 3):
        for a, b in itertools.combinations(all_cards(n), 2):
            c = third_card(a, b)
            assert is_set(a, b, c)
            others = [x for x in all_cards(n) if is_set(a, b, x)]
            assert others == [c]                                  # exactly one completing card


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_number_of_sets_in_whole_deck(n):
    total = 3 ** n
    expected = total * (total - 1) // 6      # every pair of cards lies in exactly one Set
    assert len(find_sets(all_cards(n))) == expected
    assert len(all_lines(n)) == expected     # the literal rule gives the same count
    if n == 4:
        assert expected == 1080              # the real game: 81 cards, 1080 possible Sets


@pytest.mark.parametrize("n", [2, 3, 4])
def test_find_sets_equals_brute_force_on_random_piles(n):
    rng = random.Random(n)
    cards = all_cards(n)
    for _ in range(300):
        pile = rng.sample(cards, rng.randint(0, min(len(cards), 20)))
        assert sorted(find_sets(pile)) == brute_force_sets(pile)


def test_find_sets_reports_each_set_once_and_ignores_order_and_repeats():
    pile = [(0, 0), (1, 1), (2, 2), (0, 1)]
    assert find_sets(pile) == [((0, 0), (1, 1), (2, 2))]
    assert find_sets(pile + pile[::-1]) == find_sets(pile)
    assert find_sets([]) == [] and find_sets([(0, 0)]) == []


def test_completes_set_and_blocked_cards_match_brute_force():
    rng = random.Random(7)
    cards = all_cards(4)
    for _ in range(100):
        pile = random_greedy_cap(4, rng)[: rng.randint(0, 12)]    # a valid pile of random size
        blocked = set(blocked_cards(cards, pile))
        for card in cards:
            expected = card not in pile and bool(brute_force_sets(pile + [card]))
            assert (card in blocked) == expected, (card, pile)
            if card not in pile:
                assert completes_set(card, pile) == expected


# ------------------------------------------------------------------- known true answers

@pytest.mark.parametrize("n,expected", [(1, 2), (2, 4), (3, 9), (4, 20)])
def test_exact_solver_gives_known_maximum_and_our_checker_agrees(n, expected):
    size, best = exact_max_cap(n)
    assert size == expected
    result = CapSetProblem(n).evaluate([card_to_str(c) for c in best])
    assert result.ok and result.size == expected and result.score == expected
    # a largest pile is maximal: every other card must complete a Set
    others = [c for c in all_cards(n) if c not in best]
    assert set(blocked_cards(others, best)) == set(others)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_random_greedy_piles_are_valid_and_maximal(n):
    rng = random.Random(100 + n)
    problem = CapSetProblem(n)
    optimum = {2: 4, 3: 9, 4: 20}[n]
    for _ in range(50):
        pile = random_greedy_cap(n, rng)
        assert problem.evaluate(pile).ok
        rest = [c for c in all_cards(n) if c not in pile]
        assert set(blocked_cards(rest, pile)) == set(rest)    # cannot add any card
        assert len(pile) <= optimum


# ----------------------------------------------------------------- reading agent output

def test_normalize_pile_accepts_strings_and_lists_and_reports_bad_items():
    cards, errors = normalize_pile(["012", [1, 0, 2], (2, 2, 2)], 3)
    assert cards == [(0, 1, 2), (1, 0, 2), (2, 2, 2)] and errors == []

    cards, errors = normalize_pile(["012", "012", "01", "0123", "013", "abc", [0, 1], 5, None, [0.5, 1, 1]], 3)
    assert cards == [(0, 1, 2)]
    assert len(errors) == 9                                     # every bad item, and the repeat, reported

    assert normalize_pile("012", 3)[0] == []                    # a bare string is not a list of cards
    assert normalize_pile(None, 3)[0] == []
    assert normalize_pile([], 3) == ([], [])


def test_card_string_round_trip():
    for card in all_cards(4):
        assert card_from_str(card_to_str(card)) == card


def test_evaluate_version_a_scoring():
    problem = CapSetProblem(2)
    good = problem.evaluate(["00", "01", "10", "11"])
    assert good.ok and good.size == 4 and good.score == 4 and good.sets == []
    bad = problem.evaluate(["00", "11", "22"])
    assert not bad.ok and bad.size == 3 and bad.score == 0 and len(bad.sets) == 1
    sloppy = problem.evaluate(["00", "zz"])
    assert not sloppy.ok and sloppy.score == 0 and sloppy.errors
    empty = problem.evaluate([])
    assert empty.ok and empty.size == 0
    assert good.to_dict()["cards"] == ["00", "01", "10", "11"]


# ------------------------------------------------------------------------ Version B

@pytest.mark.parametrize("n,k", [(2, 1), (3, 1), (3, 2), (4, 1), (4, 2), (4, 3)])
def test_slices_partition_the_deck(n, k):
    problem = SlicedCapSetProblem(n, k)
    assert len(problem.slice_ids) == 3 ** k
    seen = []
    for sid in problem.slice_ids:
        cards = problem.slice_cards(sid)
        assert len(cards) == 3 ** (n - k)
        assert all(problem.slice_of(c) == sid for c in cards)
        seen.extend(cards)
    assert sorted(seen) == all_cards(n)                        # every card in exactly one slice


def test_invalid_slicing_rejected():
    for n, k in [(3, 0), (3, 3), (3, 4)]:
        with pytest.raises(ValueError):
            SlicedCapSetProblem(n, k)


@pytest.mark.parametrize("n,k", [(3, 1), (4, 1), (4, 2)])
def test_sliced_verdict_equals_whole_deck_verdict(n, k):
    """The sliced checker must agree exactly with checking the union as one pile."""
    rng = random.Random(n * 10 + k)
    sliced, whole = SlicedCapSetProblem(n, k), CapSetProblem(n)
    for _ in range(200):
        piles = {}
        for sid in sliced.slice_ids:
            cards = sliced.slice_cards(sid)
            piles[sid] = rng.sample(cards, rng.randint(0, min(len(cards), 6)))
        union = [c for p in piles.values() for c in p]
        a, b = sliced.evaluate(piles), whole.evaluate(union)
        assert a.sets == b.sets and a.ok == b.ok and a.size == b.size
        assert len(a.local_sets) + len(a.cross_sets) == len(a.sets)
        assert sum(a.sets_by_slice.values()) >= len(a.sets)    # each Set counted for each slice it touches


def test_cross_sets_touch_slices_whose_prefixes_add_to_zero():
    """For k=1 a Set is inside one slice or uses one card from each of the 3 slices."""
    rng = random.Random(3)
    sliced = SlicedCapSetProblem(4, 1)
    for _ in range(100):
        piles = {sid: rng.sample(sliced.slice_cards(sid), 10) for sid in sliced.slice_ids}
        result = sliced.evaluate(piles)
        for line, ids in zip(result.sets, result.set_slices):
            assert len(ids) in (1, 3)
            if len(ids) == 3:
                assert ids == ("0", "1", "2")
                assert sorted(sliced.slice_of(c) for c in line) == ["0", "1", "2"]


def test_good_piles_alone_can_fail_once_combined():
    """The reason Version B needs communication: independent valid piles often clash."""
    rng = random.Random(11)
    problem = SlicedCapSetProblem(4, 1)
    trials, clashes = 200, 0
    for _ in range(trials):
        piles = {sid: random_greedy_cap(4, rng, allowed=problem.slice_cards(sid))
                 for sid in problem.slice_ids}
        result = problem.evaluate(piles)
        assert not result.local_sets                           # each slice alone is fine ...
        if not result.ok:
            clashes += 1
            assert result.cross_sets                           # ... the Sets only appear across slices
    assert clashes > 0
    print(f"\nindependent maximal piles, n=4 k=1: {clashes}/{trials} combined results contain a Set")


def test_sharing_piles_in_turn_always_gives_a_valid_result():
    """With full information the problem is solvable: choose slice by slice, seeing earlier piles."""
    rng = random.Random(5)
    for n, k in [(3, 1), (4, 1), (4, 2)]:
        problem = SlicedCapSetProblem(n, k)
        sizes = []
        for _ in range(40):
            piles = {}
            for sid in problem.slice_ids:
                earlier = [c for p in piles.values() for c in p]
                mine = list(problem.slice_cards(sid))
                rng.shuffle(mine)
                chosen = []
                for card in mine:
                    if not completes_set(card, earlier + chosen):
                        chosen.append(card)
                piles[sid] = chosen
            result = problem.evaluate(piles)
            assert result.ok and not result.errors.get("0")
            # nothing more can be added anywhere
            for sid in problem.slice_ids:
                free = [c for c in problem.slice_cards(sid) if c not in piles[sid]]
                assert set(problem.blocked_in_slice(sid, piles)) >= set(free)
            sizes.append(result.size)
        assert max(sizes) <= {(3, 1): 9, (4, 1): 20, (4, 2): 20}[(n, k)]
        print(f"\nsequential sharing n={n} k={k}: sizes min={min(sizes)} max={max(sizes)}")


def test_blocked_in_slice_matches_brute_force():
    rng = random.Random(9)
    problem = SlicedCapSetProblem(4, 1)
    for _ in range(50):
        piles = {sid: random_greedy_cap(4, rng, allowed=problem.slice_cards(sid))[: rng.randint(0, 5)]
                 for sid in problem.slice_ids}
        union = [c for p in piles.values() for c in p]
        for sid in problem.slice_ids:
            blocked = set(problem.blocked_in_slice(sid, piles))
            for card in problem.slice_cards(sid):
                # "blocked" means adding the card creates a Set that contains it. The piles here
                # may already hold Sets of their own, so look only at Sets through the card.
                expected = card not in union and any(card in s for s in brute_force_sets(union + [card]))
                assert (card in blocked) == expected


def test_sliced_evaluate_handles_bad_input():
    problem = SlicedCapSetProblem(3, 1)
    result = problem.evaluate({"0": ["000", "100", "zz"], "1": ["100"]})   # '100' is in slice 1, not 0
    assert not result.ok
    assert any("does not belong" in e for e in result.errors["0"])
    assert any("unreadable" in e for e in result.errors["0"])
    assert result.piles["0"] == [(0, 0, 0)] and result.piles["1"] == [(1, 0, 0)]
    assert problem.evaluate({}).ok and problem.evaluate({}).size == 0
    with pytest.raises(KeyError):
        problem.evaluate({"7": []})
    assert "n_cross_sets" in result.to_dict()
