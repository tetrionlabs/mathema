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
    # can be passed by that one step and no more
    assert lengths["spent"] <= lengths["share"] + _one_step(row)
    assert lengths["longest"] > 0
    assert decided.budget["spent"] < relate.DEFAULT_BUDGET // 2


def _one_step(row) -> int:
    """The most a z3 check over the row's terms, of the kind the length
    check asks, spends past the resource limit it is given, counted as
    relate counts it: from before its constraints are asserted, since
    asserting them is work the limit does not bound, to the step at which
    it stops."""
    import z3

    from mathema.koine import record_membership, solver_question
    documents = [record_membership.membership_documents(language.term)[0]
                 for language in (row.left, row.right)]
    ctx = z3.Context()
    reading = solver_question._Reading(z3, documents, ctx=ctx)
    place = reading.root
    solver = z3.Solver(ctx=ctx)
    solver.add(*reading.shape())

    def count() -> int:
        return int(solver.statistics().get_key_value("rlimit count"))
    largest = 0
    formulas = [f for truth in reading.truths for f in (truth.formula, z3.Not(truth.formula))]
    for formula in formulas:
        for n in (0, 3, 9, 17):
            for limit in range(50, 6000, 211):
                before = count()
                solver.push()
                solver.add(formula, place.is_("kind::string"),
                           z3.Length(place.text) == n)
                solver.set("rlimit", limit)
                if solver.check() == z3.unknown:
                    largest = max(largest, count() - before - limit)
                solver.pop()
    return largest


def test_one_z3_step_past_a_resource_limit_is_measured_and_small():
    pytest.importorskip("z3")
    step = _one_step(corpus.BY_ID["kinds_one_is_one_point_zero"])
    assert 0 <= step < relate.DEFAULT_BUDGET * relate.LENGTH_SHARE


def test_a_proof_spends_its_budget_to_within_one_z3_step():
    pytest.importorskip("z3")
    row = corpus.BY_ID["kinds_one_is_one_point_zero"]
    decided = relate.relate(row.word, row.left, row.right, budget=150_000)
    assert decided.budget["spent"] <= 150_000 + _one_step(row)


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


# ---- round three probes: numbers, flags, lookarounds, objects -----------

def _not_five(v) -> bool:
    return not (corpus.is_number(v) and v == 5)


def _multiple_of_half(v) -> bool:
    if not corpus.is_number(v):
        return True
    quotient = v / 0.5
    return int(quotient) == quotient


def test_a_dropped_multiple_of_is_caught_at_a_fraction_no_small_step_divides():
    pytest.importorskip("z3")
    term = exact(corpus.complement(choice(5)))
    pool = [None, "a", 1, {}, True]
    decided = relate.relate(
        "subset", _lang("r4a", _not_five, term, pool, schema={"not": {"const": 5}}),
        _lang("r4b", corpus.both(_not_five, _multiple_of_half), term, pool,
              schema={"not": {"const": 5}, "multipleOf": 0.5}))
    assert decided.verdict == "falsified", decided.reason
    assert not _multiple_of_half(decided.witness["member"])


def _search(pattern):
    compiled = re.compile(pattern)
    return lambda v: isinstance(v, str) and compiled.search(v) is not None


def test_a_case_insensitive_pattern_read_as_case_sensitive_is_caught():
    pytest.importorskip("z3")
    decided = relate.relate(
        "subset", _lang("r1a", _search("(?i)^abc$"), exact(text(corpus.lit("abc"))), ["abc"],
                        schema={"type": "string", "pattern": "(?i)^abc$"}),
        _lang("r1b", lambda v: v == "abc", exact(choice("abc")), ["abc"],
              schema={"const": "abc"}))
    assert decided.verdict == "falsified", decided.reason
    assert decided.witness["member"].lower() == "abc" and decided.witness["member"] != "abc"


def test_a_case_insensitive_field_pattern_read_as_case_sensitive_is_caught():
    pytest.importorskip("z3")
    schema = {"type": "object", "properties": {"x": {"type": "string", "pattern": "(?i)^abc$"}},
              "required": ["x"], "additionalProperties": False}
    decided = relate.relate(
        "subset", _lang("p1a", corpus.closed({"x": _search("(?i)^abc$")}),
                        exact(rec(("x", text(corpus.lit("abc"))))), [{"x": "abc"}], schema=schema),
        _lang("p1b", corpus.closed({"x": lambda v: v == "abc"}), exact(rec(("x", choice("abc")))),
              [{"x": "abc"}]))
    assert decided.verdict == "falsified", decided.reason


def test_a_proof_over_a_pattern_with_a_flag_a_term_does_not_state_is_unknown():
    pytest.importorskip("z3")
    decided = relate.relate(
        "subset", _lang("fa", _search("(?i)^abc\\Z"), exact(text(corpus.case_free("abc"))),
                        ["abc", "ABC"], schema={"type": "string", "pattern": "(?i)^abc\\Z"}),
        _lang("fb", lambda v: isinstance(v, str), exact(TEXT), ["a"]))
    assert decided.verdict == "unknown", decided.reason
    assert "(?i)^abc\\\\Z" in decided.reason and "flag" in decided.reason


def test_a_dropped_lookahead_is_caught_at_the_patterns_own_literal():
    pytest.importorskip("z3")
    pool = ["", "a", "hello"]
    decided = relate.relate(
        "subset", _lang("r3a", corpus.is_text, exact(TEXT), pool, schema={"type": "string"}),
        _lang("r3b", _search("^(?!zq)"), exact(TEXT), pool,
              schema={"type": "string", "pattern": "^(?!zq)"}))
    assert decided.verdict == "falsified", decided.reason
    assert decided.witness["member"].startswith("zq")


def test_an_object_value_inside_a_not_is_probed():
    pytest.importorskip("z3")
    base = {"type": "object", "properties": {"x": {"type": "string"}},
            "additionalProperties": False}
    shape = corpus.closed({"x": corpus.is_text}, required=())
    term = exact(rec(("x", TEXT, False)))
    decided = relate.relate(
        "subset", _lang("r5a", shape, term, [{}, {"x": "a"}], schema=base),
        _lang("r5b", corpus.both(shape, lambda v: v != {"x": "zz"}), term, [{}, {"x": "a"}],
              schema={**base, "not": {"const": {"x": "zz"}}}))
    assert decided.verdict == "falsified", decided.reason
    assert decided.witness["member"] == {"x": "zz"}


def test_the_length_record_names_the_longest_length_completed_at_each_side_and_place():
    pytest.importorskip("z3")
    row = corpus.BY_ID["kinds_one_is_one_point_zero"]
    decided = relate.relate(row.word, row.left, row.right)
    completed = decided.budget["length check"]["completed"]
    assert set(completed) == {"L[ko_a]", "L[ko_b]"}
    for places in completed.values():
        assert places and all(isinstance(n, int) for n in places.values())
    longest = decided.budget["length check"]["longest"]
    assert longest == max(n for places in completed.values() for n in places.values())


# ---- the backstop off the main thread, and its name ----------------------

def test_a_backstop_off_the_main_thread_is_said_not_guaranteed_and_a_run_past_it_is_unknown():
    import threading
    import warnings
    backtracks = re.compile(r"(a+)+$")
    slow = _lang("tslow", lambda v: isinstance(v, str) and backtracks.match(v) is not None,
                 exact(TEXT), ["a" * 25 + "b"])
    out: dict = {}

    def run() -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out["d"] = relate.relate("subset", slow,
                                     _lang("tany", lambda v: True, exact(TEXT), ["a"]),
                                     backstop_seconds=0.2)
    worker = threading.Thread(target=run)
    worker.start()
    worker.join()
    decided = out["d"]
    assert decided.verdict == "unknown"
    assert "backstop of 0.2 s" in decided.reason
    assert "not a hard stop off the main thread" in decided.reason


def test_the_backstop_reason_names_the_backstop_given_not_the_time_left():
    import warnings

    class Many(CorpusLanguage):
        def members(self, limit):
            return tuple(str(i) for i in range(10 ** 6))

    many = Many("many", corpus.is_text, exact(TEXT), pool=("a",))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        decided = relate.relate("subset", many, _lang("anyt", corpus.is_text, exact(TEXT), ["a"]),
                                backstop_seconds=0.3)
    assert decided.verdict == "unknown"
    assert "backstop of 0.3 s" in decided.reason


def _not_ipv4(v) -> bool:
    import ipaddress
    if not isinstance(v, str):
        return True
    try:
        ipaddress.IPv4Address(v)
    except ValueError:
        return True
    return False


def test_a_dropped_format_is_caught_at_a_member_of_the_format():
    pytest.importorskip("z3")
    decided = relate.relate(
        "subset", _lang("r11a", corpus.is_text, exact(TEXT), ["a", ""], schema={"type": "string"}),
        _lang("r11b", corpus.both(corpus.is_text, _not_ipv4), exact(TEXT), ["a", ""],
              schema={"type": "string", "not": {"format": "ipv4"}}))
    assert decided.verdict == "falsified", decided.reason
    assert not _not_ipv4(decided.witness["member"])


# ---- round four probes: newline, class case, split literals, joints ------

def _string_lang(name, pattern, term, pool):
    return _lang(name, _search(pattern), term, pool, schema={"type": "string", "pattern": pattern})


@pytest.mark.parametrize("pattern,term", [
    ("^abc$", text(corpus.lit("abc"))),
])
def test_a_dollar_read_as_the_end_of_the_text_is_caught_before_a_final_newline(pattern, term):
    pytest.importorskip("z3")
    decided = relate.relate("subset", _string_lang("q11a", pattern, exact(term), ["abc"]),
                            _lang("q11b", lambda v: v == "abc", exact(choice("abc")), ["abc"]))
    assert decided.verdict == "falsified", decided.reason
    assert decided.witness["member"] == "abc\n"


def test_a_slug_pattern_with_a_dollar_is_caught_against_one_ending_at_the_text():
    pytest.importorskip("z3")
    slug = exact(text(rep(chars((97, 122)), 1, None)))
    decided = relate.relate("subset", _string_lang("q11c", "^[a-z]+$", slug, ["abc", "z"]),
                            _string_lang("q11d", "^[a-z]+\\Z", slug, ["abc", "z"]))
    assert decided.verdict == "falsified", decided.reason
    assert decided.witness["member"].endswith("\n")


def test_a_proof_over_a_pattern_ending_at_a_dollar_is_unknown():
    pytest.importorskip("z3")
    faithful = exact(text(corpus.cat(rep(chars((97, 122)), 1, None),
                                     rep(corpus.lit("\n"), 0, 1))))
    decided = relate.relate("subset", _string_lang("da", "^[a-z]+$", faithful, ["abc", "abc\n"]),
                            _lang("db", corpus.is_text, exact(TEXT), ["a"]))
    assert decided.verdict == "unknown", decided.reason
    assert "'^[a-z]+$'" in decided.reason and "$" in decided.reason


def test_case_through_a_class_on_one_letter_is_caught():
    pytest.importorskip("z3")
    decided = relate.relate("subset", _string_lang("q1a", "^[aA]bc$", exact(text(corpus.lit("abc"))),
                                                   ["abc"]),
                            _lang("q1b", lambda v: v == "abc", exact(choice("abc")), ["abc"]))
    assert decided.verdict == "falsified", decided.reason
    assert decided.witness["member"] == "Abc"


@pytest.mark.parametrize("pattern,starts", [("^(?!z.q)", "z"), ("^(?!z[q])", "zq")])
def test_literals_a_dropped_lookahead_splits_are_probed_joined(pattern, starts):
    pytest.importorskip("z3")
    pool = ["", "a", "hello"]
    decided = relate.relate("subset", _lang("q2a", corpus.is_text, exact(TEXT), pool,
                                            schema={"type": "string"}),
                            _string_lang("q2b", pattern, exact(TEXT), pool))
    assert decided.verdict == "falsified", decided.reason
    member = decided.witness["member"]
    assert member.startswith(starts) and re.search(pattern, member) is None


def test_values_a_dropped_not_names_at_two_places_are_probed_together():
    pytest.importorskip("z3")
    shape = corpus.closed({"x": corpus.is_text, "y": corpus.is_text}, required=())
    record = {"type": "object", "properties": {"x": {"type": "string"}, "y": {"type": "string"}},
              "additionalProperties": False}
    term = exact(rec(("x", TEXT, False), ("y", TEXT, False)))
    decided = relate.relate(
        "subset", _lang("q3a", shape, term, [{}, {"x": "a"}], schema=record),
        _lang("q3b", corpus.both(shape, lambda v: v != {"x": "p", "y": "q"}), term, [{}, {"x": "a"}],
              schema={**record, "not": {"properties": {"x": {"const": "p"}, "y": {"const": "q"}},
                                        "required": ["x", "y"]}}))
    assert decided.verdict == "falsified", decided.reason
    assert decided.witness["member"] == {"x": "p", "y": "q"}


def test_a_repeat_bound_a_dropped_pattern_names_is_probed_as_a_length():
    pytest.importorskip("z3")
    pool = ["", "a", "hello"]
    lower = exact(text(rep(chars((97, 122)), 0, None)))

    def lowercase(v) -> bool:
        return isinstance(v, str) and re.fullmatch("[a-z]*", v) is not None
    decided = relate.relate("subset", _lang("lra", lowercase, lower, pool,
                                            schema={"type": "string", "pattern": "^[a-z]*\\Z"}),
                            _lang("lrb", corpus.both(lowercase, _search("^[a-z]{0,17}\\Z")), lower,
                                  pool, schema={"type": "string",
                                                "pattern": "^[a-z]{0,17}\\Z"}))
    assert decided.verdict == "falsified", decided.reason
    assert len(decided.witness["member"]) > 17


# ---- amounts no probe can be built from ----------------------------------

@pytest.mark.parametrize("schema", [{"maximum": 10 ** 400}, {"multipleOf": 10 ** 400},
                                    {"minimum": -(10 ** 400)}, {"multipleOf": 0},
                                    {"multipleOf": float("inf")}, {"maximum": 1e308},
                                    {"enum": [float("nan"), float("inf")]}])
def test_a_number_no_neighbour_can_be_taken_of_never_raises(schema):
    side = _lang("big", corpus.is_text, exact(TEXT), ["a"], schema=schema)
    decided = relate.relate("=", side, _lang("bigb", corpus.is_text, exact(TEXT), ["a"]))
    assert decided.verdict in ("proven", "unknown", "falsified")


def test_a_length_past_the_longest_probe_text_is_not_built_and_a_proof_is_unknown():
    pytest.importorskip("z3")
    huge = _lang("huge", corpus.is_text, exact(TEXT), ["a"],
                 schema={"type": "string", "maxLength": 300_000_000})
    started = time.monotonic()
    decided = relate.relate("=", huge, _lang("hugeb", corpus.is_text, exact(TEXT), ["a"]))
    assert time.monotonic() - started < 30
    assert decided.verdict == "unknown", decided.reason
    assert str(relate.LONGEST_PROBE) in decided.reason and "300000000" in decided.reason


# ---- a decision stopped while its languages are read ---------------------

def test_a_decision_stopped_reading_its_languages_carries_the_whole_budget_record():
    import warnings

    class SlowDraw(CorpusLanguage):
        def sample(self, rng):
            time.sleep(0.05)
            return "a"
    slow = SlowDraw("slowdraw", corpus.is_text, exact(TEXT), pool=("a",))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        decided = relate.relate("subset", slow, _lang("anyr", corpus.is_text, exact(TEXT), ["a"]),
                                backstop_seconds=0.3)
    assert decided.verdict == "unknown"
    assert decided.budget["backstop seconds"] == 0.3
    assert decided.budget["backstop guaranteed"] is True
    assert decided.budget["budget"] == relate.DEFAULT_BUDGET


def test_off_the_main_thread_a_run_past_the_backstop_is_not_said_to_be_stopped():
    import threading
    import warnings
    backtracks = re.compile(r"(a+)+$")
    slow = _lang("tslow2", lambda v: isinstance(v, str) and backtracks.match(v) is not None,
                 exact(TEXT), ["a" * 24 + "b"])
    out: dict = {}

    def run() -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out["d"] = relate.relate("subset", slow,
                                     _lang("tany2", lambda v: True, exact(TEXT), ["a"]),
                                     backstop_seconds=0.2)
    worker = threading.Thread(target=run)
    worker.start()
    worker.join()
    decided = out["d"]
    assert decided.verdict == "unknown"
    assert "before it was made" not in decided.reason
    assert "past its wall-clock backstop of 0.2 s" in decided.reason
    assert decided.budget["backstop guaranteed"] is False


def test_a_pattern_with_a_literal_past_the_longest_probe_builds_no_probe_from_it():
    started = time.monotonic()
    texts = relate.pattern_texts("a" * 100_000)
    assert time.monotonic() - started < 5
    assert all(len(t) <= relate.LONGEST_PROBE for t in texts)
    assert sum(len(t) for t in texts) <= 20 * relate.LONGEST_PROBE
