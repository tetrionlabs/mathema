# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""`regular.find_member` returns a member only when the string it found
is held by every inside node and by no outside node, as `contains`
reads them; a string that fails that check is unknown with a reason.
Each call asks its question in its own z3 context. A deterministic
budget, counted in z3's resource units, bounds the solver's work, and a wall-clock
backstop stops it on any machine; the two give different reasons, and
the backstop firing under a budget also warns, naming the question and
the budget."""
import warnings

import pytest

from mathema import regular

z3 = pytest.importorskip("z3")
ALL = [[0, regular.MAX_CODE_POINT]]

LOWER = {"op": "chars", "ranges": [[ord("a"), ord("z")]]}
DASH = {"op": "literal", "codes": [ord("-")]}


def _rep(node, lo, hi):
    return {"op": "repeat", "arg": node, "min": lo, "max": hi}


def _cat(*args):
    return {"op": "concat", "args": list(args)}


#: (?:[a-z]{1,40}-){1,40}[a-z]{1,40}, and the wider [a-z-]{2,80}[a-z]?
#: it is not inside: a member of the first outside the second exists,
#: and the solver needs real work to find it
WORDS = _cat(_rep(_cat(_rep(LOWER, 1, 40), DASH), 1, 40), _rep(LOWER, 1, 40))
WIDE = _cat(_rep({"op": "union", "args": [LOWER, DASH]}, 2, 80), _rep(LOWER, 0, 1))


def test_a_member_found_is_held_by_every_inside_node_and_no_outside_node():
    found = regular.find_member(ALL, [WORDS], [WIDE])
    assert found.status == "member", found
    assert regular.contains(WORDS, found.member)
    assert not regular.contains(WIDE, found.member)


def test_a_string_the_nodes_do_not_confirm_is_unknown_never_a_member(monkeypatch):
    monkeypatch.setattr(regular._Lowering, "decode", lambda self, text: "-")
    found = regular.find_member(ALL, [WORDS], [WIDE])
    assert found.status == "unknown" and found.member is None, found
    assert "confirm" in found.reason and "'-'" in found.reason


def test_a_string_outside_the_alphabet_is_unknown_never_a_member(monkeypatch):
    monkeypatch.setattr(regular._Lowering, "decode", lambda self, text: "A")
    found = regular.find_member([[ord("a"), ord("z")]], [_rep(LOWER, 1, 3)], [])
    assert found.status == "unknown" and found.member is None, found


def test_each_call_asks_in_its_own_context(monkeypatch):
    contexts = []
    real = z3.Solver

    def recording(*args, **kwargs):
        solver = real(*args, **kwargs)
        contexts.append(solver.ctx)
        return solver

    monkeypatch.setattr(z3, "Solver", recording)
    regular.find_member(ALL, [WORDS], [WIDE])
    regular.find_member(ALL, [WORDS], [WIDE])
    assert len(contexts) == 2
    assert all(c is not z3.main_ctx() for c in contexts)
    assert contexts[0] is not contexts[1]


def test_a_budget_that_runs_out_is_unknown_with_the_budget_named():
    first = regular.find_member(ALL, [WORDS], [WIDE], budget=300)
    again = regular.find_member(ALL, [WORDS], [WIDE], budget=300)
    assert first == again
    assert first.status == "unknown" and first.member is None
    assert "budget of 300 resource units" in first.reason
    assert "backstop" not in first.reason


#: (?:[a-z]{1,12}-){1,12}[a-z]{1,12} inside (?:[a-z-]{2,24}){1,13}[a-z]?: a
#: proof that spends about 40,000 resource units
NESTED = _cat(_rep(_cat(_rep(LOWER, 1, 12), DASH), 1, 12), _rep(LOWER, 1, 12))
NESTED_WIDE = _cat(_rep(_rep({"op": "union", "args": [LOWER, DASH]}, 2, 24), 1, 13), _rep(LOWER, 0, 1))


def test_a_budget_spent_partway_through_real_work_stops_at_the_same_place_each_time():
    answers = {regular.find_member(ALL, [NESTED], [NESTED_WIDE], budget=10_000) for _ in range(3)}
    assert len(answers) == 1
    (found,) = answers
    assert found.status == "unknown" and "budget of 10000 resource units" in found.reason


def test_a_budget_large_enough_answers_as_without_one():
    found = regular.find_member(ALL, [WORDS], [WIDE], budget=10_000_000)
    assert found.status == "member" and regular.contains(WORDS, found.member)


def test_the_backstop_firing_under_a_budget_names_the_backstop_and_warns():
    with pytest.warns(RuntimeWarning) as caught:
        found = regular.find_member(ALL, [WORDS], [WIDE], budget=10_000_000, timeout_ms=1)
    assert found.status == "unknown" and found.member is None
    assert "backstop" in found.reason and "1 ms" in found.reason
    assert "budget" not in found.reason
    message = str(caught[0].message)
    assert "find_member" in message and "budget of 10000000 resource units" in message
    assert "question sha256:" in message


def test_the_backstop_without_a_budget_names_the_backstop_and_stays_quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = regular.find_member(ALL, [WORDS], [WIDE], timeout_ms=1)
    assert found.status == "unknown" and "backstop" in found.reason
