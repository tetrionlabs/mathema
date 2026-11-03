# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A witness py/1 has no word for is recorded as a call: a dotted path and
arguments in py/1, nested where the arguments need it, resolved and called
on replay and never evaluated. Where that call does not rebuild the value
the witness is opaque: its type and repr are kept and shown and it is
never replayed. Text is never replayed as a value, and an entry that does
not read is refused by name. A recorded witness counts only as a member
of the domain the claim states, with the claim's type."""
from __future__ import annotations

import collections
import dataclasses
import datetime
import decimal
import enum
import fractions
from types import SimpleNamespace

import pytest

from mathema.conjecture import (UnreadableWitness, _inside_the_claim,
                                _pinned_arg_sets, _yaml_safe_args,
                                check_conjectures, claim)
from mathema.spec import dump_yaml

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")

ENCODED = "mathema.encoded"


class Colour(enum.Enum):
    RED = 1


@dataclasses.dataclass
class Point:
    x: float = 1.5
    tags: tuple = ("a",)


Pair = collections.namedtuple("Pair", "a b")


class Sublist(list):
    pass


def bdays(n: int):
    return pd.bdate_range("2020-01-01", periods=n)


VALUES = {
    "set": lambda: {1, 2},
    "a set of strings": lambda: {"b", "a"},
    "frozenset": lambda: frozenset({1.5}),
    "Decimal": lambda: decimal.Decimal("1.50"),
    "Fraction": lambda: fractions.Fraction(1, 3),
    "bytes": lambda: b"ab\x00",
    "bytearray": lambda: bytearray(b"ab"),
    "np.float64": lambda: np.float64(1.5),
    "np.float32": lambda: np.float32(1.5),
    "np.int64": lambda: np.int64(3),
    "np.bool_": lambda: np.True_,
    "np.complex128": lambda: np.complex128(1 + 2j),
    "ndarray": lambda: np.array([1.0, 2.0]),
    "an int matrix": lambda: np.array([[1, 2], [3, 4]], dtype=np.int32),
    "Series": lambda: pd.Series([0.0, 1.5], index=bdays(2)),
    "a named Series": lambda: pd.Series([1, 2], name="s"),
    "a Series on labels": lambda: pd.Series([1.0], index=["a"]),
    "DataFrame": lambda: pd.DataFrame({"a": [0.0, 1.0], "b": [2, 3]},
                                      index=bdays(2)),
    "a dataclass": lambda: Point(2.5, ("b", "c")),
    "an enum": lambda: Colour.RED,
    "a namedtuple": lambda: Pair(1, 2.0),
    "a list subclass": lambda: Sublist([1, 2]),
    "an OrderedDict": lambda: collections.OrderedDict(a=1),
    "a datetime": lambda: datetime.datetime(2026, 1, 1, 12),
    "a date": lambda: datetime.date(2026, 1, 1),
    "a range": lambda: range(3),
    "a set in a list": lambda: [{1}, (2, frozenset({3}))],
    "a dict holding a Decimal": lambda: {"a": decimal.Decimal("1")},
    "deep around a Decimal": lambda: _nest(decimal.Decimal("1"), 40),
    "a dataclass holding a set": lambda: Point(1.0, ({1},)),
}


def _nest(leaf, depth: int):
    for _ in range(depth):
        leaf = [leaf]
    return leaf


def _replayed(value):
    stored = _yaml_safe_args([value])
    import yaml
    text = dump_yaml({"args": stored})
    back = yaml.safe_load(text)["args"]
    ((got,),) = _pinned_arg_sets(SimpleNamespace(pins=[{"args": back}]), 1)
    return got


def _exactly(want, got):
    assert type(got) is type(want)
    if isinstance(want, (set, frozenset)):
        # a set's repr follows the order its elements went in, which the
        # hash seed sets; its elements are what it holds
        assert sorted(map(repr, got)) == sorted(map(repr, want))
        assert got == want
        return
    assert repr(got) == repr(want)


@pytest.mark.parametrize("name", VALUES)
def test_a_value_py1_cannot_state_replays_as_itself(name):
    value = VALUES[name]()
    _exactly(value, _replayed(value))


def test_a_series_keeps_its_business_day_index():
    value = pd.Series([0.0, 1.5], index=bdays(2))
    got = _replayed(value)
    assert got.index.equals(value.index) and got.index.freqstr == "B"
    frame = pd.DataFrame({"a": [0.0, 1.0]}, index=bdays(2))
    got = _replayed(frame)
    assert got.index.equals(frame.index) and got.index.freqstr == "B"
    assert list(got.columns) == ["a"]


def test_the_recorded_call_is_data():
    (entry,) = _yaml_safe_args([decimal.Decimal("1.5")])
    assert entry == {ENCODED: "tagged", "value": {
        "construct": "decimal.Decimal", "args": ["1.5"]}}
    (entry,) = _yaml_safe_args([{2, 1}])
    assert entry["value"]["construct"] == "builtins.set"
    assert entry["value"]["args"] == [[1, 2]]


def test_a_set_of_strings_is_recorded_in_one_order():
    (entry,) = _yaml_safe_args([{"b", "a", "c"}])
    assert entry["value"]["args"] == [["a", "b", "c"]]


class Unbuildable:
    def __init__(self, x):
        self.x = x

    def __reduce_ex__(self, protocol):
        raise TypeError("no recipe")

    def __repr__(self):
        return f"Unbuildable({self.x})"


class ReprShiftsOnRebuild:
    def __init__(self, x=0):
        self.x = id(self)

    def __repr__(self):
        return f"at {self.x}"


def _local_value():
    class Local:
        pass
    return Local()


@pytest.mark.parametrize("make, type_name", [
    (lambda: Unbuildable(1), "Unbuildable"),
    (ReprShiftsOnRebuild, "ReprShiftsOnRebuild"),
    (_local_value, "Local"),
    (lambda: "\ud800", "str"),
    (lambda: [1, Unbuildable(2)], "list"),
], ids=["no recipe", "rebuilt unlike itself", "a local class",
        "a lone surrogate", "held inside a list"])
def test_what_no_call_rebuilds_is_opaque_and_never_replayed(make, type_name):
    (entry,) = _yaml_safe_args([make()])
    assert entry[ENCODED] == "opaque"
    assert type_name in entry["type"]
    assert isinstance(entry["repr"], str)
    dump_yaml({"args": [entry]})
    assert _pinned_arg_sets(SimpleNamespace(pins=[{"args": [entry]}]), 1) == []


def test_a_dict_like_a_construct_is_itself_tagged():
    value = {"construct": "os.system", "args": ["true"]}
    _exactly(value, _replayed(value))
    value = [{"opaque": 1}]
    _exactly(value, _replayed(value))


@pytest.mark.parametrize("entry, named", [
    ({"construct": "os.system", "args": ["true"]}, "os.system"),
    ({"construct": "no.such.module.Thing"}, "no.such.module"),
    ({"construct": "builtins.nosuchname"}, "nosuchname"),
    ({"construct": "builtins.int", "args": ["x"]}, "builtins.int"),
    ({"construct": 5}, "5"),
    ({"construct": "builtins.set", "args": 1}, "args"),
    ({"construct": "builtins.set", "kwargs": [1]}, "kwargs"),
], ids=["reaches the system", "no module", "no name", "the call fails",
        "a path that is no text", "args not a list", "kwargs not a mapping"])
def test_a_recorded_call_that_does_not_read_is_refused(entry, named):
    pin = {"args": [{ENCODED: "tagged", "value": entry}]}
    with pytest.raises(UnreadableWitness, match=named):
        _pinned_arg_sets(SimpleNamespace(pins=[pin]), 1)


def test_opening_a_record_runs_nothing_it_names(tmp_path):
    canary = tmp_path / "ran"
    pin = {"args": [{ENCODED: "tagged", "value": {
        "construct": "os.system", "args": [f"touch {canary}"]}}]}
    with pytest.raises(UnreadableWitness):
        _pinned_arg_sets(SimpleNamespace(pins=[pin]), 1)
    assert not canary.exists()


@pytest.mark.parametrize("entry", [
    {ENCODED: "tagged", "value": {"dict": [1]}},
    {ENCODED: "tagged", "value": {"dict": [[1]]}},
    {ENCODED: "tagged", "value": {"dict": [[1, 2, 3]]}},
    {ENCODED: "tagged", "value": {"dict": [[[1], 2]]}},
    {ENCODED: "tagged", "value": {"complex": 5}},
    {ENCODED: "tagged", "value": {"tuple": 5}},
    {ENCODED: "nodes", "nodes": [{"dict": [1]}]},
    {ENCODED: "nodes", "nodes": [{"dict": [[1]]}]},
    {ENCODED: "nodes", "nodes": [{"dict": [[1, 2, 3]]}]},
    {ENCODED: "nodes", "nodes": [{"repeat": 10 ** 12,
                                  "row": {"list": [{"at": -1}]}}]},
    {"complex": "two"},
    {"complex": 5},
], ids=repr)
def test_a_malformed_entry_is_refused(entry):
    with pytest.raises(UnreadableWitness):
        _pinned_arg_sets(SimpleNamespace(pins=[{"args": [entry]}]), 1)


@pytest.mark.parametrize("text, kind", [
    ("{0.0}", "sequence"), ("1.5", "scalar"), ("3", "int"), ("[1. 2.]", "vec"),
])
def test_a_recorded_string_is_no_value_of_another_kind(text, kind):
    pin = SimpleNamespace(pins=[{"args": [text]}])
    assert _pinned_arg_sets(pin, 1, kinds=[kind]) == []


def keeps_floats(x: float) -> float:
    return float(len(x)) * -1.0 if isinstance(x, list) else 1.0


def keeps_ints(n: int) -> float:
    return -1.0 if isinstance(n, float) else 1.0


def keeps_lists(x: list) -> float:
    return -1.0 if not isinstance(x, list) else 1.0


@pytest.mark.parametrize("fn, statement, witness", [
    (keeps_floats, "for x in [0, 5], f(x) >= 0", [1.0, 2.0]),
    (keeps_ints, "for n in {0, 1, 2, 3}, f(n) >= 0", 2.0),
    (keeps_lists, "for x in [0, 5]^n, f(x) >= 0", 2.0),
    (keeps_lists, "for x in R, f(x) >= 0", 2.0),
], ids=["a list under a number", "a float under ints",
        "a number under a list", "a number under a list by element"])
def test_a_witness_of_another_type_is_no_member(fn, statement, witness):
    cj = claim(statement, route="probe")
    cj.pins = [{"args": [witness]}]
    (row,) = check_conjectures(fn, [cj])
    assert row.verdict == "holds", (row.verdict, row.counterexample)


@pytest.mark.parametrize("value, kind, bound, inside", [
    ([1.0, 2.0], "scalar", "[0, 5]", False),
    (2.0, "int", "{0, 1, 2, 3}", False),
    (2, "int", "{0, 1, 2, 3}", True),
    (2.0, "unknown", "{0, 1, 2, 3}", False),
    (2, "unknown", "{0, 1, 2, 3}", True),
    (2.0, "scalar", "{0, 1, 2, 3}", True),
    (7.0, "scalar", "[0, 5]", False),
    (1.0, "scalar", "[0, 5]", True),
    ([7.0], "sequence", "[0, 5]", False),
    ([1.0], "sequence", "[0, 5]", True),
    ([[1.0]], "sequence", "R", True),
    (1.0, "sequence", "R", False),
])
def test_membership_reads_the_claim_s_type(value, kind, bound, inside):
    domain = claim(f"for x in {bound}, f(x) >= 0").domain
    assert _inside_the_claim([value], {"x": kind}, domain) is inside


@pytest.mark.parametrize("value, kind, bound, inside", [
    (decimal.Decimal("1.5"), "scalar", "[0, 5]", False),
    (decimal.Decimal("1.5"), "scalar", None, False),
    (fractions.Fraction(3, 2), "scalar", "[0, 5]", False),
    (decimal.Decimal("2"), "int", "{0, 1, 2, 3}", False),
    (decimal.Decimal("2"), "unknown", "{0, 1, 2, 3}", False),
    (3.0, "dict", None, False),
    ("3", "dict", None, False),
    ({"a": 1}, "dict", None, True),
    (3.0, "table", None, False),
    (1, "bool", None, False),
    (True, "bool", None, True),
    ("x", "scalar", None, False),
    (1.5, "string", None, False),
    (decimal.Decimal("1.5"), "sequence", None, False),
    (1.5, "complex", None, True),
    (None, "scalar", None, True),
    (float("nan"), "int", None, True),
    (np.float64(1.5), "scalar", "[0, 5]", True),
    (np.int64(2), "int", "{0, 1, 2, 3}", True),
    (decimal.Decimal("1.5"), "unknown", "[0, 5]", True),
])
def test_a_witness_is_a_member_only_in_the_parameter_s_type(
        value, kind, bound, inside):
    domain = claim(f"for x in {bound}, f(x) >= 0").domain if bound else {}
    assert _inside_the_claim([value], {"x": kind}, domain) is inside


def keeps_floats(x: float) -> float:
    return float(x * 0.0) + 1.0


def keeps_dicts(x: dict) -> float:
    return float(len(x))


@pytest.mark.parametrize("fn, statement, witness", [
    (keeps_floats, "for x in [0, 5], f(x) >= 0", [[1.0, 2.0]]),
    (keeps_floats, "for x in [0, 5], f(x) >= 0",
     {ENCODED: "tagged", "value": {"construct": "decimal.Decimal",
                                   "args": ["1.5"]}}),
    (keeps_floats, "f(x) >= 0",
     {ENCODED: "tagged", "value": {"construct": "decimal.Decimal",
                                   "args": ["1.5"]}}),
    (keeps_dicts, "f(x) >= 0", 3.0),
], ids=["a list under a float", "a Decimal under a float range",
        "a Decimal under a float", "a number under a dict"])
def test_a_witness_of_another_type_leaves_the_claim_as_it_is(
        fn, statement, witness):
    cj = claim(statement, route="probe")
    cj.pins = [{"args": [witness]}]
    (row,) = check_conjectures(fn, [cj])
    assert row.verdict == "holds", (row.verdict, row.counterexample,
                                    row.note)
