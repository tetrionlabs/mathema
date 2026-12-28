# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A float64 failure a finite sweep finds is never lost. Where the exact
reading holds and the float64 computation fails past rounding, the claim
shows its mathematics line and a falsified computation line `[float]`
on every path that decides it by a sweep: a ground claim, a claim that
passes None as written, and a sweep over a function whose purity is not
shown. On the probe route the float run is the result, so such a ground
claim is falsified. A side that is infinite or not a number fails only
through the same reading: the exact reading first, then a run in a
fresh child process that gives the same values. `!=` is never falsified
by a float64 equality. A tolerance declared on a strict ordering is read
as ε, as for the other relations. A tolerance that is not a finite,
non-negative number is refused. A premise proven within float64 caps
what rests on it, along a chain and under a ground claim, and the
record line of such a proof states its points and largest delta.

Each body runs a `while` loop so derive cannot read it."""
import functools
import operator
import re

import pytest

import mathema
from mathema.conjecture import InvalidConjecture, check_conjectures, claim

#: read from outside a body: no exact reading
TENTH = 0.1
HALF = 0.5
BIG = 1e308
TEN = 10.0
OFFSET = 5e-10
ONE = 1.0


def _spin():
    i = 0
    while i < 3:
        i += 1


def cancel(x: float) -> float:
    # read exactly (x + 1e16) - 1e16 is x; float64 gives 0.0 at x = 1
    _spin()
    return (x + 1e16) - 1e16


def cancel_flag(x: float, flag=None) -> float:
    _spin()
    if flag is None:
        return (x + 1e16) - 1e16
    return x


def huge(x: float) -> float:
    _spin()
    return x * BIG * TEN


def huge_lit(x: float) -> float:
    # read exactly 1e309 * x, finite; float64 overflows to inf
    _spin()
    return x * 1e308 * 10.0


def big_nan(x: float) -> float:
    # read exactly y*y - y*y is 0; float64 gives inf - inf = nan
    _spin()
    y = x * 1e200
    return y * y - y * y


def half_more(x: float) -> float:
    _spin()
    return x + HALF


def guarded_tenth(x: float) -> float:
    # x = 0 returns the literal 0.0, read exactly; elsewhere x * 0.1 read
    # from outside the body
    _spin()
    if x == 0:
        return 0.0
    return x * TENTH


def tenth(x: float) -> float:
    _spin()
    return x * TENTH


def offset(n: int) -> float:
    _spin()
    return n + OFFSET


def unread_cancel(x: float) -> float:
    # a call the examination has no purity entry for; at x = 1 the body
    # is read exactly and float64 cancels, at x = 2 it reads a module
    # constant
    _spin()
    y = functools.reduce(operator.add, [x])
    if y == 1:
        return (y + 1e16) - 1e16
    return y * ONE


def _rows(fn, *claims, **kw):
    return {p.name: p for p in check_conjectures(fn, list(claims), **kw)}


def test_a_ground_claim_on_the_probe_route_takes_the_float_run_as_its_result():
    rows = _rows(cancel, claim("f(1) == 1", name="c", route="probe"))
    assert rows["c"].verdict == "falsified", (rows["c"].verdict, rows["c"].note)
    assert rows["c"].route == "probe", rows["c"].route


@pytest.mark.parametrize("text", [
    "for x in {1}, f(x, None) == x",
    "f(1, None) == 1",
], ids=["sweep", "ground"])
def test_a_claim_passing_none_as_written_keeps_its_computation_line(text):
    rows = _rows(cancel_flag, claim(text, name="c"))
    assert rows["c"].verdict == "proven", (rows["c"].verdict, rows["c"].note)
    assert rows["c[float]"].verdict == "falsified", rows
    assert rows["c[float]"].meta.get("mathema.reproduced_in") == "a child process"


@pytest.mark.parametrize("route", ["derive", "best"])
def test_a_sweep_over_an_unexamined_function_keeps_its_computation_line(route):
    rows = _rows(unread_cancel, claim("for x in {1, 2}, f(x) == x", name="c",
                                      route=route))
    assert rows["c"].verdict != "proven", (rows["c"].verdict, rows["c"].note)
    assert rows["c[float]"].verdict == "falsified", rows


@pytest.mark.parametrize("text", [
    "for x in {1}, f(x) != f(x + 1)",
    "for x in {1}, f(x) < f(x + 1)",
], ids=["not equal", "less"])
def test_an_overflow_where_the_exact_reading_holds_shows_both_lines(text):
    rows = _rows(huge_lit, claim(text, name="c"))
    assert rows["c"].verdict == "proven", (rows["c"].verdict, rows["c"].note)
    assert rows["c"].route == "derive:brute_force", rows["c"].route
    assert rows["c[float]"].verdict == "falsified", rows
    assert rows["c[float]"].meta.get("mathema.reproduced_in") == "a child process"


def test_a_nan_where_the_exact_reading_holds_shows_both_lines():
    rows = _rows(big_nan, claim("for x in {1.5}, f(x) == 0", name="c"))
    assert rows["c"].verdict == "proven", (rows["c"].verdict, rows["c"].note)
    assert rows["c[float]"].verdict == "falsified", rows


@pytest.mark.parametrize("text", [
    "for x in {1}, f(x) < f(x + 1)",
], ids=["less"])
def test_an_overflow_with_no_exact_reading_falsifies_only_once_reproduced(text):
    rows = _rows(huge, claim(text, name="c"))
    assert rows["c"].verdict == "falsified", (rows["c"].verdict, rows["c"].note)
    assert rows["c"].meta.get("mathema.reproduced_in") == "a child process", \
        rows["c"].meta


def test_a_declared_tolerance_on_a_strict_ordering_is_read_as_epsilon():
    rows = _rows(half_more, claim("for x in {1, 2}, f(x) < x", name="c",
                                  tolerance=1.0))
    row = rows["c"]
    assert row.verdict == "proven", (row.verdict, row.note)
    assert row.route == "derive:brute_force:within_float64", row.route
    used = row.meta["mathema.sweep_precision"]["tolerance"]
    assert (used["source"], used["value"]) == ("declared", 1.0), used
    assert "no more than float64's precision" not in (row.note or ""), row.note


@pytest.mark.parametrize("tolerance", [float("inf"), float("nan"), -1.0])
def test_a_tolerance_that_is_not_finite_and_non_negative_is_refused(tolerance):
    with pytest.raises(InvalidConjecture, match="tolerance"):
        claim("for x in {1, 2}, f(x) ~= x / 10", tolerance=tolerance)


def test_a_child_run_giving_other_values_reproduces_nothing(monkeypatch):
    from mathema import _contained

    def other_values(*_a, **_k):
        return {"verdict": False, "gap": 2.0, "sides": ["-1.0", "1.0"],
                "identity": _contained.object_identity(cancel)}
    monkeypatch.setattr(_contained, "reproduce_gap", other_values)
    rows = _rows(cancel, claim("for x in {1, 3}, f(x) == x", name="c"))
    assert "c[float]" not in rows, rows
    assert rows["c"].verdict == "unknown", (rows["c"].verdict, rows["c"].note)
    assert "did not reproduce" in (rows["c"].note or ""), rows["c"].note


def test_a_ground_note_names_its_call():
    rows = _rows(cancel, claim("f(1) == 1", name="c"))
    note = rows["c[float]"].note or ""
    assert "at ," not in note, note
    assert "x = 1" in note, note
    landed = _rows(tenth, claim("f(2) == 0.2", name="g"))["g"]
    assert landed.verdict == "proven", (landed.verdict, landed.note)
    assert "tenth()" not in (landed.note or ""), landed.note
    assert "tenth(2)" in (landed.note or ""), landed.note


def test_a_premise_proven_within_float64_caps_a_chain_and_a_ground_claim():
    rows = _rows(guarded_tenth,
                 claim("for x in {1, 2}, f(x) == x / 10", name="a"),
                 claim("assuming a is proven, for x in {0}, f(x) == 0", name="b"),
                 claim("assuming b is proven, for x in {0}, f(x) <= 0", name="c"),
                 claim("assuming a is proven, f(0) == 0", name="g"))
    assert (rows["a"].verdict, rows["a"].route) == (
        "proven", "derive:brute_force:within_float64"), rows["a"].note
    for name, rests_on in (("b", "a"), ("c", "b"), ("g", "a")):
        row = rows[name]
        assert row.verdict == "proven", (name, row.verdict, row.note)
        assert row.route.endswith(":within_float64"), (name, row.route)
        assert row.meta["mathema.capped_by"] == rests_on, (name, row.meta)


def test_a_declared_tolerance_premise_caps_what_rests_on_it():
    rows = _rows(offset,
                 claim("for n in {1, 2}, f(n) == n", name="a", tolerance=1e-9),
                 claim("assuming a is proven, for n in {0}, f(n) >= 0", name="b"))
    assert (rows["a"].verdict, rows["a"].route) == (
        "proven", "derive:brute_force:within_float64"), rows["a"].note
    assert rows["b"].route.endswith(":within_float64"), rows["b"].route


def test_the_record_line_states_the_points_and_the_largest_delta():
    text = repr(mathema.check(offset, claims=[mathema.claim(
        "for n in {0, 1, 2, 3}, f(n) == n", name="offsets", tolerance=1e-9)]))
    assert re.search(r"proven +offsets: .*\(all 4 points in float64, "
                     r"largest delta 5e-10\)", text), text


@pytest.mark.parametrize("module", [
    "test_within_float64_means_float64_precision_at_the_point",
    "test_a_finite_sweep_proves_only_what_holds_exactly",
])
def test_the_drift_approx_falsification_was_reproduced_in_a_child(module):
    import importlib
    drift_global = importlib.import_module(module).drift_global
    (p,) = check_conjectures(drift_global, [claim("for x in {1, 2}, f(x) ~= x")])
    assert p.verdict == "falsified", (p.verdict, p.note)
    assert p.meta.get("mathema.reproduced_in") == "a child process", p.meta


TINY = 1e-310
SEVEN_TENTHS = 0.7


def tiny_seven(x: float) -> float:
    # x * TINY is subnormal: its rounding is an absolute 2^-1074
    _spin()
    return (x * TINY) * SEVEN_TENTHS


@pytest.mark.parametrize("text", [
    "for x in {15}, f(x) ~= x * 1e-310 * 7 / 10",
    "for x in {15}, f(x) == x * 1e-310 * 7 / 10",
], ids=["approx", "equality"])
def test_rounding_at_a_subnormal_value_is_never_a_counterexample(text):
    (p,) = check_conjectures(tiny_seven, [claim(text, tolerance=0.0)])
    assert p.verdict != "falsified", (p.verdict, p.route, p.note)
    assert p.verdict == "unknown", (p.verdict, p.route, p.note)


#: read from outside a body: no exact reading
K = 1.0

#: a lambda the module holds under no name of its own: no child
#: process imports it
OFF_LAMBDAS = [lambda x: (_spin(), x * K + 1.0)[1]]

_IN_MAIN = """
import json, warnings
warnings.simplefilter("ignore")
from mathema.conjecture import check_conjectures, claim

K = 1.0


def _spin():
    i = 0
    while i < 3:
        i += 1


def off(x: int):
    _spin()
    return x * K + 1.0


(p,) = check_conjectures(off, [claim("for x in {1, 2, 3}, f(x) == x")])
print(json.dumps({"verdict": p.verdict, "note": p.note or "",
                  "not_reproduced": (p.meta or {}).get("mathema.not_reproduced")}))
"""


def test_a_miss_past_the_allowance_in_main_is_falsified_uncorroborated(tmp_path):
    import json
    import os
    import subprocess
    import sys
    script = tmp_path / "in_main.py"
    script.write_text(_IN_MAIN)
    env = dict(os.environ)
    done = subprocess.run([sys.executable, str(script)], capture_output=True,
                          text=True, env=env, cwd=str(tmp_path), timeout=300)
    assert done.returncode == 0, done.stderr
    found = json.loads(done.stdout.strip().splitlines()[-1])
    assert found["verdict"] == "falsified", found
    said = "not re-run in a fresh process: it is defined in `__main__`"
    assert found["not_reproduced"] == said, found
    assert "uncorroborated" in found["note"] and said in found["note"], found


def test_a_lambda_or_local_function_miss_is_falsified_uncorroborated():
    def local_off(x: int):
        _spin()
        return x * K + 1.0
    for fn, why in ((local_off, "it is defined inside another function"),
                    (OFF_LAMBDAS[0], "it is a lambda")):
        (p,) = check_conjectures(fn, [claim("for x in {1, 2, 3}, f(x) == x")])
        assert p.verdict == "falsified", (why, p.verdict, p.note)
        said = f"not re-run in a fresh process: {why}"
        assert (p.meta or {}).get("mathema.not_reproduced") == said, p.meta
        assert "uncorroborated" in (p.note or ""), p.note


def test_a_both_lines_miss_in_a_local_function_marks_its_computation_line():
    def local_cancel(x: float) -> float:
        _spin()
        return (x + 1e16) - 1e16
    rows = {p.name: p for p in check_conjectures(local_cancel, [claim(
        "for x in {1, 3}, f(x) == x", name="c")])}
    assert rows["c"].verdict == "proven", rows["c"].note
    line = rows["c[float]"]
    assert line.verdict == "falsified", line.note
    assert (line.meta or {}).get("mathema.not_reproduced") == (
        "not re-run in a fresh process: it is defined inside another function")


def test_a_claim_resting_on_a_premise_whose_lines_split_splits_the_same_way():
    rows = _rows(cancel,
                 claim("for x in {1}, f(x) == x", name="a"),
                 claim("assuming a is proven, for x in {2}, f(x) == x", name="b"))
    assert rows["a"].verdict == "proven" and rows["a[float]"].verdict == "falsified"
    assert rows["b"].verdict == "proven", (rows["b"].verdict, rows["b"].note)
    line = rows["b[float]"]
    assert line.verdict == "unknown", (line.verdict, line.note)
    assert "a[float]" in (line.note or ""), line.note
    text = repr(mathema.check(cancel, claims=[
        mathema.claim("for x in {1}, f(x) == x", name="a"),
        mathema.claim("assuming a is proven, for x in {2}, f(x) == x", name="b")]))
    head = [ln for ln in text.splitlines() if ln.lstrip().startswith("b ")]
    assert head and head[0].rstrip().endswith("unknown"), text


def huge_complex(x: float) -> complex:
    _spin()
    return complex(x * BIG * TEN, 0.0)


def huge_mixed(x: float) -> list:
    _spin()
    return [x * BIG * TEN, "a"]


@pytest.mark.parametrize("fn", [huge, huge_complex, huge_mixed],
                         ids=["float", "complex", "mixed list"])
def test_not_equal_at_a_float_equality_with_no_exact_reading_is_unknown(fn):
    rows = _rows(fn, claim("for x in {1}, f(x) != f(x + 1)", name="c"))
    assert rows["c"].verdict == "unknown", (rows["c"].verdict, rows["c"].note)


@pytest.mark.parametrize("fn, text", [
    (huge_complex, "for x in {1}, f(x) == 0"),
    (huge, "for x in {1}, f(x) == 0"),
], ids=["complex", "float"])
def test_a_float_falsification_is_reproduced_only_where_a_child_ran(fn, text):
    rows = _rows(fn, claim(text, name="c"))
    row = rows["c"]
    assert row.verdict == "falsified", (row.verdict, row.note)
    assert row.meta.get("mathema.reproduced_in") == "a child process", row.meta


def test_a_declared_tolerance_on_a_strict_ordering_is_read_by_the_probe_too():
    for law in ("for x in [1, 2], f(x) < x", "f(1) < 1"):
        rows = _rows(half_more, claim(law, name="c", tolerance=1.0, route="probe"))
        assert rows["c"].verdict == "holds", (law, rows["c"].verdict, rows["c"].note)
    row = _rows(half_more, claim("for x in {1, 2}, f(x) < x", name="c",
                                 tolerance=1.0))["c"]
    found = row.meta["mathema.sweep_precision"]
    assert (found["largest_delta"], found["allowance"]) == (0.5, 1.0), found


def _deco(fn):
    def inner(x: float) -> float:
        return fn(x)
    return inner


@_deco
def decorated_off(x: float) -> float:
    # a module-level name whose function's qualname is `_deco.<locals>.inner`
    _spin()
    return x * K + 1.0


def test_a_module_level_function_under_another_qualname_is_re_run():
    rows = _rows(decorated_off, claim("for x in {1, 3}, f(x) == x", name="c"))
    assert rows["c"].verdict == "falsified", rows["c"].note
    assert rows["c"].meta.get("mathema.reproduced_in") == "a child process", \
        rows["c"].meta


def test_the_record_line_marks_an_uncorroborated_falsification():
    def local_off(x: int):
        _spin()
        return x * K + 1.0
    text = repr(mathema.check(local_off, claims=[mathema.claim(
        "for x in {1, 2, 3}, f(x) == x", name="offs")]))
    line = next(ln for ln in text.splitlines() if "offs" in ln)
    assert "falsified" in line and "uncorroborated" in line, text


def test_a_non_finite_computation_line_says_so():
    rows = _rows(huge_lit, claim("for x in {1}, f(x) < f(x + 1)", name="c"))
    note = rows["c[float]"].note or ""
    assert "precision there (0)" not in note, note
    assert "an infinity or a NaN" in note, note


def _heads(fn, claims):
    text = repr(mathema.check(fn, claims=claims))
    return {ln.split()[0]: ln.rstrip().split()[-1] for ln in text.splitlines()
            if ln.startswith("  ") and not ln.startswith("    ")
            and len(ln.split()) > 1}, text


def test_a_split_carries_through_a_chain_to_its_root_cause():
    claims = [claim("for x in {1}, f(x) == x", name="a"),
              claim("assuming a is proven, for x in {2}, f(x) == x", name="b"),
              claim("assuming b is proven, for x in {2}, f(x) == x", name="c"),
              claim("assuming b holds, for x in {2}, f(x) == x", name="c2"),
              claim("assuming c is proven, for x in {2}, f(x) == x", name="d"),
              claim("assuming c is proven, f(2) == 2", name="g")]
    rows = _rows(cancel, *claims)
    for name in ("b", "c", "c2", "d", "g"):
        assert rows[name].verdict == "proven", (name, rows[name].verdict)
        line = rows[f"{name}[float]"]
        assert line.verdict == "unknown", (name, line.verdict, line.note)
        assert line.meta.get("mathema.rests_on_computation") == "a[float]", \
            (name, line.meta)
    heads, text = _heads(cancel, claims)
    for name in ("b", "c", "c2", "d", "g"):
        assert heads.get(name) == "unknown", (name, text)


def test_a_probe_claim_on_a_split_premise_reads_unknown_on_its_own_row():
    rows = _rows(cancel,
                 claim("for x in {1}, f(x) == x", name="a"),
                 claim("assuming a is proven, for x in [2, 2.5], f(x) >= 0",
                       name="p", route="probe"))
    assert rows["p"].verdict == "unknown", (rows["p"].verdict, rows["p"].note)
    assert "a[float]" in (rows["p"].note or ""), rows["p"].note
    assert "p[float]" not in rows, rows


class Pair:
    def __init__(self, v):
        self.v = v

    def __eq__(self, other):
        return isinstance(other, Pair) and other.v == self.v

    def __hash__(self):
        return hash(self.v)


def gives_none(x: int):
    _spin()
    return None


def gives_tuple(x: int) -> tuple:
    _spin()
    return ("a", x)


def gives_pair(x: int):
    _spin()
    return Pair(x)


@pytest.mark.parametrize("fn, text", [
    (gives_none, "for x in {1}, f(x) != None"),
    (gives_tuple, 'for x in {1}, f(x) != ("a", x)'),
    (gives_pair, "for x in {1}, f(x) != f(x)"),
], ids=["None", "tuple", "custom equality"])
def test_not_equal_on_sides_holding_no_float_falsifies_as_before(fn, text):
    rows = _rows(fn, claim(text, name="c"))
    assert rows["c"].verdict == "falsified", (rows["c"].verdict, rows["c"].note)


def add_one(x: float) -> float:
    _spin()
    return x * K + 1.0


def make_adder(c):
    def inner(x: float) -> float:
        _spin()
        return x * K + c
    return inner


def test_a_child_running_another_object_under_the_name_reproduces_nothing(
        monkeypatch):
    import sys
    module = sys.modules[__name__]
    other = make_adder(1.0)
    monkeypatch.setattr(module, "add_one", other)
    rows = _rows(other, claim("for x in {1, 3}, f(x) == x", name="c"))
    row = rows["c"]
    assert row.verdict == "falsified", (row.verdict, row.note)
    assert row.meta.get("mathema.reproduced_in") is None, row.meta
    assert row.meta.get("mathema.not_reproduced") == (
        "not re-run in a fresh process: its module now holds another object "
        "under that name"), row.meta


def test_an_uncorroborated_non_finite_computation_line_says_so():
    def local_huge(x: float) -> float:
        _spin()
        return x * 1e308 * 10.0
    rows = _rows(local_huge, claim("for x in {1}, f(x) < f(x + 1)", name="c"))
    note = rows["c[float]"].note or ""
    assert "an infinity or a NaN" in note and "uncorroborated" in note, note
    assert not note.rstrip().endswith(";"), note


def as_dict(x: float) -> dict:
    _spin()
    return {"v": x * K}


def as_set(x: float) -> frozenset:
    _spin()
    return frozenset({x * K})


def as_nested(x: float):
    _spin()
    return [("k", {"v": x * K})]


@pytest.mark.parametrize("fn, text", [
    (as_dict, 'for x in {1, 3}, f(x) != {"v": x + 1e-17}'),
    (as_set, "for x in {1, 3}, f(x) != f(x + 1e-17)"),
    (as_nested, 'for x in {1, 3}, f(x) != [("k", {"v": x + 1e-17})]'),
], ids=["dict", "frozenset", "nested"])
def test_not_equal_on_a_container_holding_a_float_is_never_a_float_equality(fn, text):
    rows = _rows(fn, claim(text, name="c"))
    assert rows["c"].verdict == "unknown", (rows["c"].verdict, rows["c"].note)


SCALE = 1.0


def _tagged(fn):
    tags = {"alpha", "beta", "gamma", "delta", "epsilon", "zeta"}

    def inner(x: float) -> float:
        if not tags:
            return 0.0
        return fn(x)
    return inner


@_tagged
def tagged_scaled(x: float) -> float:
    _spin()
    return x * SCALE


def test_a_child_giving_other_values_from_the_same_code_reproduces_nothing(
        monkeypatch):
    import sys
    # a fresh child has SCALE = 1.0 and so gives other values; its code is
    # the same, whatever the set the decorator closes over hashes to
    monkeypatch.setattr(sys.modules[__name__], "SCALE", 2.0)
    rows = _rows(tagged_scaled, claim("for x in {1, 3}, f(x) == x", name="c"))
    row = rows["c"]
    assert row.verdict == "unknown", (row.verdict, row.note)
    assert row.meta.get("mathema.not_reproduced") is None, row.meta
    assert "other values" in (row.note or ""), row.note


_IDENTITY = """
import json, sys
sys.path.insert(0, {tests!r})
import test_a_float64_sweep_keeps_its_computation_line_on_every_path as t
from mathema import _contained
print(json.dumps(_contained.object_identity(t.tagged_scaled)))
"""


def test_a_function_reads_as_itself_under_any_hash_seed(tmp_path):
    import json
    import os
    import subprocess
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    script = tmp_path / "identity.py"
    script.write_text(_IDENTITY.format(tests=here))
    seen = []
    for seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        done = subprocess.run([sys.executable, str(script)], capture_output=True,
                              text=True, env=env, timeout=300)
        assert done.returncode == 0, done.stderr
        seen.append(json.loads(done.stdout.strip().splitlines()[-1]))
    assert seen[0] == seen[1], seen


def as_chain(x: float):
    import collections
    _spin()
    return collections.ChainMap({"v": x * K})


def as_proxy(x: float):
    import types
    _spin()
    return types.MappingProxyType({"v": x * K})


def as_deque(x: float):
    import collections
    _spin()
    return collections.deque([x * K])


@pytest.mark.parametrize("fn", [as_chain, as_proxy, as_deque],
                         ids=["ChainMap", "MappingProxyType", "deque"])
def test_not_equal_on_any_collection_holding_a_float_is_never_a_float_equality(fn):
    rows = _rows(fn, claim("for x in {1, 3}, f(x) != f(x + 1e-17)", name="c"))
    assert rows["c"].verdict == "unknown", (rows["c"].verdict, rows["c"].note)


def test_a_self_referencing_container_is_read_once():
    from mathema._brute_force import _holds_float
    looped = {"v": 1}
    looped["me"] = looped
    assert _holds_float(looped) is False
    listed = ["a"]
    listed.append(listed)
    assert _holds_float(listed) is False
    floats = [1.0]
    floats.append(floats)
    assert _holds_float(floats) is True
