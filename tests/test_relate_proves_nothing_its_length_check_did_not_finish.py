# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A relation between languages whose terms are stated beside their
code is never proven on how far the length check reached. The length
check holds each term to its language at a text of every length from
zero, within its share of the budget; where that share runs out before
the check finishes, the relation reads `holds`, its reason says the
length check ran out of its share and the longest length checked, and
the record's length check carries `unfinished`. A value that breaks the
relation by both languages' own membership still falsifies it, and no
other stop of the solver (the whole budget, the backstop, a solver that
gives no answer) reads `proven`."""
import warnings

import pytest

from mathema import relate
from tests._relate_corpus import TEXT, CorpusLanguage, choice, exact

#: a budget whose length share (a quarter) the length check runs out of
#: within a few lengths, while the questions before it finish
SMALL_BUDGET = 100_000


def _lang(name, test, term, pool=(), every=None):
    return CorpusLanguage(name, test, term, pool=tuple(pool),
                          every=None if every is None else tuple(every))


def _every_text():
    return _lang("s", lambda v: isinstance(v, str), exact(TEXT), ["", "a"])


def _at_most(k):
    """Texts of length at most `k`, whose term states every text."""
    return _lang(f"m{k}", lambda v, k=k: isinstance(v, str) and len(v) <= k, exact(TEXT), [])


def _breaks_subset(left, right, value) -> bool:
    return left.contains(value) and not right.contains(value)


def _assert_unfinished(decided):
    assert decided.verdict == "holds", (decided.verdict, decided.reason)
    lengths = decided.budget["length check"]
    assert lengths["unfinished"]
    assert "length check" in decided.reason and "share" in decided.reason
    if lengths["longest"] >= 0:
        assert f"length {lengths['longest']}" in decided.reason
    else:
        assert "before it checked a text of any length" in decided.reason
    assert {a["status"] for a in decided.assumptions} == {"assumed"}


# ---- a length check its share cuts short -------------------------------

@pytest.mark.parametrize("k, budget", [(24, None), (12, SMALL_BUDGET)])
def test_a_subset_its_length_check_did_not_reach_holds_naming_the_length_reached(k, budget):
    pytest.importorskip("z3")
    left, right = _every_text(), _at_most(k)
    # plain membership: a text one longer than k is in the left language
    # and outside the right one, so the relation does not hold
    assert _breaks_subset(left, right, "a" * (k + 1))
    decided = relate.relate("subset", left, right, budget=budget)
    _assert_unfinished(decided)
    assert decided.budget["length check"]["longest"] <= k


def test_a_length_check_cut_short_at_its_first_step_holds(monkeypatch):
    pytest.importorskip("z3")
    check = relate._Solving.check

    def spent_in_the_length_check(self, *constraints):
        if self.d.ceiling is not None:
            raise relate._Spent(self.d.spent_reason())
        return check(self, *constraints)
    monkeypatch.setattr(relate._Solving, "check", spent_in_the_length_check)
    decided = relate.relate("subset", _every_text(), _every_text())
    _assert_unfinished(decided)
    assert decided.budget["length check"]["longest"] == -1


def test_a_true_relation_whose_length_check_is_cut_short_holds():
    pytest.importorskip("z3")
    decided = relate.relate("subset", _every_text(), _every_text(), budget=SMALL_BUDGET)
    _assert_unfinished(decided)


# ---- what the length check does reach ----------------------------------

@pytest.mark.parametrize("k, budget", [(8, None), (4, 200_000)])
def test_a_subset_broken_at_a_length_the_check_reaches_is_falsified_by_its_witness(k, budget):
    pytest.importorskip("z3")
    # no probe text is longer than 3 code points, so only the length
    # check reaches a text of length k + 1
    left, right = _every_text(), _at_most(k)
    decided = relate.relate("subset", left, right, budget=budget)
    assert decided.verdict == "falsified", decided.reason
    member = decided.witness["member"]
    assert len(member) == k + 1 and _breaks_subset(left, right, member)
    assert "unfinished" not in decided.budget["length check"]


# ---- verdicts that do not rest on the length check ---------------------

def test_a_drawn_breaking_value_falsifies_whatever_the_budget():
    pytest.importorskip("z3")
    left = _lang("s4", lambda v: isinstance(v, str), exact(TEXT), ["", "a", "aaaaa"])
    right = _at_most(4)
    decided = relate.relate("subset", left, right, budget=0)
    assert decided.verdict == "falsified", decided.reason
    assert _breaks_subset(left, right, decided.witness["member"])


def test_a_drawn_breaking_value_proves_not_subset_whatever_the_budget():
    pytest.importorskip("z3")
    left = _lang("s5", lambda v: isinstance(v, str), exact(TEXT), ["", "a", "aaaaaa"])
    right = _at_most(5)
    decided = relate.relate("not subset", left, right, budget=0)
    assert decided.verdict == "proven", decided.reason
    assert _breaks_subset(left, right, decided.witness["member"])


def test_a_value_the_solver_finds_between_the_terms_falsifies_before_the_length_check():
    pytest.importorskip("z3")
    left = _lang("ab", lambda v: v in ("a", "b"), exact(choice("a", "b")), [])
    right = _lang("a", lambda v: v == "a", exact(choice("a")), ["a"], ["a"])
    decided = relate.relate("subset", left, right, budget=SMALL_BUDGET)
    assert decided.verdict == "falsified", decided.reason
    assert decided.witness["member"] == "b"
    assert "length check" not in decided.budget


# ---- every other stop reads unknown ------------------------------------

def test_a_budget_spent_before_the_length_check_is_unknown():
    pytest.importorskip("z3")
    decided = relate.relate("subset", _every_text(), _every_text(), budget=1)
    assert decided.verdict == "unknown"
    assert "spent its budget of 1 resource units" in decided.reason


def test_the_backstop_reads_unknown_for_a_true_relation():
    pytest.importorskip("z3")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        decided = relate.relate("subset", _every_text(), _every_text(), backstop_seconds=0.0)
    assert decided.verdict == "unknown"
    assert "backstop" in decided.reason


def test_the_backstop_firing_inside_the_length_check_reads_unknown(monkeypatch):
    pytest.importorskip("z3")
    check = relate._Solving.check

    def backstop_in_the_length_check(self, *constraints):
        if self.d.ceiling is not None:
            self.d.backstop_fired()
        return check(self, *constraints)
    monkeypatch.setattr(relate._Solving, "check", backstop_in_the_length_check)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        decided = relate.relate("subset", _every_text(), _every_text())
    assert decided.verdict == "unknown"
    assert "backstop" in decided.reason


def test_a_solver_with_no_answer_inside_the_length_check_reads_unknown(monkeypatch):
    pytest.importorskip("z3")
    check = relate._Solving.check

    def no_answer_in_the_length_check(self, *constraints):
        if self.d.ceiling is not None:
            raise relate._Unknown("the solver gave no answer (incomplete)")
        return check(self, *constraints)
    monkeypatch.setattr(relate._Solving, "check", no_answer_in_the_length_check)
    decided = relate.relate("subset", _every_text(), _every_text())
    assert decided.verdict == "unknown"
    assert "no answer" in decided.reason


def test_a_length_check_with_nothing_to_ask_has_not_finished():
    assert relate._enumerate_lengths([], {}, []) == (None, False)
