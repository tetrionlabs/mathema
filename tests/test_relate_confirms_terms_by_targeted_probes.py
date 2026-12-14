# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A relation `mathema.relate` proves rests on the solver and on each
term agreeing with its language at targeted probes: lone surrogates, a
member of each Unicode class, the boundary values of every term and of
the schema a language's persisted form states, texts of every length the
budget reaches, and every member a language lists. A term that disagrees
with its language at any probe leaves the relation unknown, or falsified
by a value both languages place so; what the probes leave unchecked is
recorded on the proof as an assumption on the language. A finite set in
claim text keeps a truth value apart from a number. The wall-clock
backstop bounds the whole decision, and no input makes relate raise."""
import os
import re
import subprocess
import sys
import time

import pytest

from mathema import claim, relate
from mathema.conjecture import check_conjectures
from mathema.languages import register_language, unregister_language
from tests import _relate_corpus as corpus
from tests._relate_corpus import TEXT, CorpusLanguage, chars, choice, exact, rec, rep, text


def _f(x):
    return x


def _lang(name, test, term, pool=(), every=None, schema=None):
    language = CorpusLanguage(name, test, term, pool=tuple(pool),
                              every=None if every is None else tuple(every))
    if schema is not None:
        language.schema = schema
    return language


def _probe(text_, *languages):
    for language in languages:
        register_language(language.name, language)
    try:
        (probe,) = check_conjectures(_f, [claim(text_)])
    finally:
        for language in languages:
            unregister_language(language.name)
    return probe


# ---- JSON kinds in a finite set ----------------------------------------

TRUE_A = _lang("tru", lambda v: any(corpus.same(v, x) for x in (True, "a")),
               exact(choice(True, "a")), [True, "a", 1, None], [True, "a"])
ONE_A = _lang("one", lambda v: any(corpus.same(v, x) for x in (1, "a")),
              exact(choice(1, "a")), [1, 1.0, "a", True, None], [1, 1.0, "a"])


@pytest.mark.parametrize("text_", ['{"a", True, 1} = L[tru]', '{"a", True, 1} subset L[tru]',
                                   'L[tru] = {"a", True, 1}'])
def test_a_finite_set_keeps_a_truth_value_apart_from_the_number_one(text_):
    pytest.importorskip("z3")
    probe = _probe(text_, TRUE_A)
    assert probe.verdict == "falsified", (probe.verdict, probe.sketch, probe.note)
    witness = probe.meta["mathema.domain_relation"]["witness"]
    assert witness["member"] == 1 and not isinstance(witness["member"], bool)
    assert '{"a", True, 1}' in probe.counterexample


def test_a_language_holding_one_is_not_inside_a_set_holding_true():
    pytest.importorskip("z3")
    probe = _probe('L[one] subset {"a", True}', ONE_A)
    assert probe.verdict == "falsified", (probe.verdict, probe.note)
    member = probe.meta["mathema.domain_relation"]["witness"]["member"]
    assert member == 1 and not isinstance(member, bool)


# ---- targeted probes ---------------------------------------------------

DIGIT = re.compile(r"\d")


def _digit(v):
    return isinstance(v, str) and len(v) == 1 and DIGIT.fullmatch(v) is not None


def test_a_term_reading_a_unicode_class_as_ascii_is_caught_at_a_non_ascii_member():
    pytest.importorskip("z3")
    ten = [str(i) for i in range(10)]
    decided = relate.relate(
        "subset",
        _lang("d", _digit, exact(text(chars((48, 57)))), ten + ["a", ""]),
        _lang("a10", lambda v: v in ten, exact(choice(*ten)), ten))
    assert decided.verdict != "proven", decided.reason
    if decided.verdict == "falsified":
        assert not decided.witness["member"].isascii()


def test_a_dropped_length_bound_is_caught_though_the_language_draws_nothing():
    pytest.importorskip("z3")
    decided = relate.relate(
        "subset", _lang("s", lambda v: isinstance(v, str), exact(TEXT), ["", "a", "ab"]),
        _lang("m3", lambda v: isinstance(v, str) and len(v) <= 3, exact(TEXT), []))
    assert decided.verdict != "proven", decided.reason


def test_a_schema_keyword_the_term_drops_is_probed_from_the_persisted_form():
    pytest.importorskip("z3")
    schema = {"type": "object", "properties": {"x": {"type": "string", "not": {"const": "zq"}}},
              "required": ["x"], "additionalProperties": False}
    decided = relate.relate(
        "subset",
        _lang("a5", corpus.closed({"x": corpus.is_text}), exact(rec(("x", TEXT))),
              [{"x": ""}, {"x": "a"}]),
        _lang("b5", corpus.closed({"x": lambda v: isinstance(v, str) and v != "zq"}),
              exact(rec(("x", TEXT))), [{"x": ""}], schema=schema))
    assert decided.verdict == "falsified", decided.reason
    assert decided.witness["member"] == {"x": "zq"}


def _constrained_str(v):
    return isinstance(v, str) and not any("\ud800" <= c <= "\udfff" for c in v)


def test_a_validator_refusing_lone_surrogates_is_caught_at_one():
    pytest.importorskip("z3")
    pool = [{"x": ""}, {"x": "a"}, {"x": "hello"}, {"x": 1}, {}]
    for word in ("subset", "="):
        decided = relate.relate(
            word, _lang("pa", corpus.closed({"x": corpus.is_text}), exact(rec(("x", TEXT))), pool),
            _lang("pb", corpus.closed({"x": _constrained_str}), exact(rec(("x", TEXT))), pool))
        assert decided.verdict == "falsified", (word, decided.reason)
        assert any("\ud800" <= c <= "\udfff" for c in decided.witness["member"]["x"])


def _without(language, witness):
    pool = tuple(v for v in language.pool if not corpus.same(v, witness))
    every = (None if language.every is None
             else tuple(v for v in language.every if not corpus.same(v, witness)))
    return CorpusLanguage(language.name + "_w", language.test, language.term, language.declined,
                          pool, every, language.draws_any, language.kind)


@pytest.mark.parametrize("row", [r for r in corpus.ROWS if r.misdescribed
                                 and r.witness is not corpus.NO_WITNESS], ids=lambda r: r.id)
def test_a_misdescribed_term_is_caught_without_its_breaking_value_in_any_pool(row):
    pytest.importorskip("z3")
    left, right = _without(row.left, row.witness), _without(row.right, row.witness)
    decided = relate.relate(row.word, left, right)
    assert decided.verdict != "proven", decided.reason
    if decided.verdict == "falsified":
        assert corpus.breaks(row, decided.witness["member"])


def test_the_not_inside_an_arm_twin_is_caught_without_its_witness():
    pytest.importorskip("z3")
    row = corpus.BY_ID["pr53_not_inside_arm_misdescribed"]
    decided = relate.relate(row.word, _without(row.left, row.witness),
                            _without(row.right, row.witness))
    assert decided.verdict == "falsified", decided.reason
    assert corpus.breaks(row, decided.witness["member"])


def test_a_proof_records_the_term_as_an_assumption_on_the_language():
    pytest.importorskip("z3")
    row = corpus.BY_ID["kinds_one_is_one_point_zero"]
    decided = relate.relate(row.word, row.left, row.right)
    assert decided.verdict == "proven"
    for entry in decided.assumptions:
        assert entry["kind"] == "definition"
        assert entry["statement"].endswith("== its stated term beyond the probes")
        assert entry["artefact"]["probes"] > 0
    probe = _probe(row.claim, row.left, row.right)
    assert "beyond the probes" in probe.sketch


# ---- every member a language lists, within the wall clock ---------------

def _enumerated(n_members):
    inside = [f"{i:04d}" for i in range(3000)]
    members = inside[:n_members - 1] + ["9999"]
    held = frozenset(members)
    term = exact(text(corpus.cat(chars((48, 50)), *[chars((48, 57))] * 3)))
    a = _lang(f"ea{n_members}", lambda v: v in held, term, members, members)
    b = _lang(f"eb{n_members}", lambda v: isinstance(v, str) and re.fullmatch("[0-2][0-9]{3}", v)
              is not None, term, inside[:40])
    return a, b


@pytest.mark.parametrize("n", [3000, 3001, 6000])
def test_every_member_a_language_lists_is_checked_however_many(n):
    pytest.importorskip("z3")
    decided = relate.relate("subset", *_enumerated(n))
    assert decided.verdict == "falsified", decided.reason
    assert decided.witness["member"] == "9999"


def test_the_backstop_bounds_the_listing_and_the_membership_checks():
    import warnings
    slow_members = [f"{i:04d}" for i in range(3000)]

    def slow(v):
        time.sleep(0.002)
        return v in slow_members
    a = _lang("slow", slow, exact(text(rep(chars((48, 57)), 4, 4))), slow_members[:5],
              slow_members)
    b = _lang("fast", lambda v: isinstance(v, str), exact(TEXT), ["a"])
    started = time.monotonic()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        decided = relate.relate("subset", a, b, backstop_seconds=0.2)
    elapsed = time.monotonic() - started
    assert decided.verdict == "unknown"
    assert "backstop" in decided.reason
    assert elapsed < 2.0, elapsed


# ---- no input makes relate raise ---------------------------------------

class _ListsBadly(CorpusLanguage):
    def members(self, limit):
        return 5


@pytest.mark.parametrize("kw", [{"budget": "x"}, {"budget": -5}, {"budget": 2.5},
                                {"backstop_seconds": float("nan")},
                                {"backstop_seconds": -1.0}, {"backstop_seconds": "1"}])
def test_a_budget_or_backstop_that_is_no_amount_is_unknown_rather_than_raising(kw):
    side = relate.Side("L[a]", lambda v: True, (1,))
    decided = relate.decide(relate.Question("subset", exact(corpus.ANY), exact(corpus.ANY)),
                            side, side, **kw)
    assert decided.verdict == "unknown"
    assert decided.reason


@pytest.mark.parametrize("reading", [[], None, {"a": 1}])
def test_a_text_reading_that_is_no_name_is_unknown_rather_than_raising(reading):
    side = relate.Side("L[a]", lambda v: True, (1,))
    decided = relate.decide(relate.Question("subset", exact(corpus.ANY), exact(corpus.ANY),
                                            reading), side, side)
    assert decided.verdict == "unknown"
    assert "text reading" in decided.reason


def test_a_language_whose_members_are_no_listing_is_read_as_listing_none():
    weird = _ListsBadly("weird", lambda v: True, exact(corpus.ANY), pool=(1, "a"))
    decided = relate.relate("subset", weird, weird)
    assert decided.verdict in ("proven", "unknown")


# ---- the same decision in every process --------------------------------

_DIGEST = """
import hashlib, sys, warnings
sys.path.insert(0, {root!r})
from tests import _relate_corpus as c
from mathema import relate
out = []
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for row in c.ROWS:
        d = relate.relate(row.word, row.left, row.right)
        out.append(repr((row.id, d.verdict, d.budget and d.budget["spent"],
                         d.witness and d.witness["value"], d.reason)))
print(hashlib.sha256("\\n".join(out).encode("utf-8", "surrogatepass")).hexdigest())
"""


def test_two_processes_with_different_hash_seeds_decide_the_corpus_alike():
    pytest.importorskip("z3")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    digests = []
    for seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": seed,
               "PYTHONPATH": os.pathsep.join([root, os.environ.get("PYTHONPATH", "")])}
        done = subprocess.run([sys.executable, "-c", _DIGEST.format(root=root)], env=env,
                              capture_output=True, text=True, timeout=600)
        assert done.returncode == 0, done.stderr[-2000:]
        digests.append(done.stdout.strip())
    assert digests[0] == digests[1]
    assert len(digests[0]) == 64


# ---- the shares of the budget -------------------------------------------

def test_the_length_check_spends_only_its_share_of_the_budget():
    pytest.importorskip("z3")
    row = corpus.BY_ID["kinds_one_is_one_point_zero"]
    decided = relate.relate(row.word, row.left, row.right)
    assert decided.verdict == "proven"
    lengths = decided.budget["length check"]
    assert lengths["share"] == int(relate.LENGTH_SHARE * relate.DEFAULT_BUDGET)
    # z3 stops at the first step past its resource limit, so the share
    # can be passed by that one step
    assert lengths["spent"] < lengths["share"] + lengths["share"] // 100
    assert lengths["longest"] > 0
    assert decided.budget["spent"] < relate.DEFAULT_BUDGET // 2


def test_a_bound_the_term_drops_is_still_reached_within_the_length_share():
    pytest.importorskip("z3")
    decided = relate.relate(
        "subset", _lang("s12", lambda v: isinstance(v, str), exact(TEXT), ["", "a"]),
        _lang("m12", lambda v: isinstance(v, str) and len(v) <= 12, exact(TEXT), []))
    assert decided.verdict == "falsified", decided.reason
    assert len(decided.witness["member"]) == 13


def test_each_language_samples_within_its_obol_budget():
    row = corpus.BY_ID["kinds_true_is_not_one"]
    decided = relate.relate(row.word, row.left, row.right)
    sampling = decided.budget["sampling"]
    assert sampling["unit"] == "obols"
    assert sampling["budget"] == relate.SAMPLING_BUDGET == 48
    assert 0 < sampling["spent"][f"L[{row.left.name}]"] <= relate.SAMPLING_BUDGET


# ---- the backstop stops what would run on ---------------------------------

def _word_ranges() -> list:
    """The code points Python's `re` reads as `\\w`, as ranges, lone
    surrogates left out."""
    word = re.compile(r"\w")
    ranges, start = [], None
    for code in range(0x110000):
        held = not 0xD800 <= code <= 0xDFFF and word.match(chr(code)) is not None
        if held and start is None:
            start = code
        if not held and start is not None:
            ranges.append([start, code - 1])
            start = None
    if start is not None:
        ranges.append([start, 0x10FFFF])
    return ranges


def _own_membership(node):
    from mathema import regular
    matches = regular.matcher({"kind": "regular_language", "version": 1,
                               "alphabet": [[0, 0x10FFFF]], "exact": True, "language": node})

    def test(v) -> bool:
        try:
            return isinstance(v, str) and bool(matches(v))
        except Exception:
            return False
    return test


def _stopped_within(decided, elapsed: float, backstop: float) -> None:
    assert elapsed < backstop + 3.0, elapsed
    if decided.verdict == "unknown" and "backstop" in decided.reason:
        assert f"backstop of {backstop} s" in decided.reason


def test_the_backstop_stops_a_question_over_unicode_word_classes():
    import warnings
    pytest.importorskip("z3")
    word = chars(*_word_ranges())
    not_word = {"op": "inter", "args": [chars((0, 0x10FFFF)), {"op": "complement", "arg": word}]}
    every = rep(chars((0, 0x10FFFF)), 0, None)
    edge = {"op": "union", "args": [{"op": "epsilon"}, corpus.cat(every, not_word)]}
    after = {"op": "union", "args": [{"op": "epsilon"}, corpus.cat(not_word, every)]}
    bounded = corpus.cat(edge, corpus.lit("x"), rep(word, 1, None), after)
    within = {"op": "inter", "args": [bounded, corpus.cat(every, corpus.lit("x"), every)]}
    left = relate.Side("L[b]", _own_membership(bounded), ("xa", " xab "))
    right = relate.Side("L[c]", _own_membership(within), ("xa",))
    started = time.monotonic()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        decided = relate.decide(relate.Question("=", exact(text(bounded)), exact(text(within))),
                                left, right, budget=3_000_000, backstop_seconds=1.0)
    _stopped_within(decided, time.monotonic() - started, 1.0)


def test_the_backstop_stops_a_language_call_that_backtracks():
    import warnings
    backtracks = re.compile(r"(a+)+$")
    slow = _lang("slow", lambda v: isinstance(v, str) and backtracks.match(v) is not None,
                 exact(TEXT), ["a" * 30 + "b"])
    started = time.monotonic()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        decided = relate.relate("subset", slow, _lang("any", lambda v: True, exact(TEXT), ["a"]),
                                backstop_seconds=1.0)
    _stopped_within(decided, time.monotonic() - started, 1.0)
    assert decided.verdict == "unknown" and "backstop" in decided.reason


def test_the_backstop_stops_a_solver_check_far_under_its_budget():
    import warnings
    pytest.importorskip("z3")
    ab = chars((97, 98))
    k = 16
    tail = corpus.cat(rep(ab, 0, None), corpus.lit("a"), rep(ab, k, k))
    other = {"op": "inter", "args": [tail, corpus.cat(rep(ab, 0, None), rep(ab, k, None))]}
    pattern = re.compile("[ab]*a[ab]{%d}" % k)

    def member(v) -> bool:
        return isinstance(v, str) and pattern.fullmatch(v) is not None
    draws = ("a" + "b" * k,)
    started = time.monotonic()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        decided = relate.decide(relate.Question("=", exact(text(tail)), exact(text(other))),
                                relate.Side("L[a]", member, draws),
                                relate.Side("L[b]", member, draws),
                                budget=10 ** 9, backstop_seconds=2.0)
    _stopped_within(decided, time.monotonic() - started, 2.0)
