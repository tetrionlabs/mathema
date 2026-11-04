# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A witness is py/1 data: numbers, text, booleans, null, lists, tuples,
sets, frozensets and dicts, nested. A value that needed building is its
plain draw plus `adaptor: <key>`, the key of the adaptor that built it,
resolved only through mathema's own registries: a runtime type adapter's
registered name, `language:<name>` for a language's member, `receiver`
for an instance the claim's own class builds. Replay runs the same
adaptor over the same data. A value no draw produces (a Decimal, a path,
a compiled pattern, a date) and a value from outside the claim's
arguments are kept as type and repr and never replayed; the verdict's
note says so. A recorded witness counts only as a member of the domain
the claim states, with the claim's type."""
from __future__ import annotations

import collections
import dataclasses
import datetime
import decimal
import enum
import fractions
import pathlib
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest

from mathema.conjecture import (UnreadableWitness, _inside_the_claim,
                                _pinned_arg_sets, _yaml_safe_args,
                                check_conjectures, claim)
from mathema.spec import dump_yaml
from mathema._witness import (is_opaque, recorded_args, replayed_argument,
                              witness_id)
from tests.test_acceptance import _env

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pl = pytest.importorskip("polars")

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


def _replayed(value, cls=None):
    stored = _yaml_safe_args([value])
    import yaml
    text = dump_yaml({"args": stored})
    back = yaml.safe_load(text)["args"]
    ((got,),) = _pinned_arg_sets(SimpleNamespace(pins=[{"args": back}]), 1,
                                 classes=[cls])
    return got


def _exactly(want, got):
    assert type(got) is type(want)
    if isinstance(want, (set, frozenset)):
        assert got == want
        return
    assert repr(got) == repr(want)


PLAIN = {
    "set": lambda: {1, 2},
    "a set of strings": lambda: {"b", "a"},
    "frozenset": lambda: frozenset({1.5}),
    "a set in a list": lambda: [{1}, (2, frozenset({3}))],
    "a tuple of sets": lambda: ({1, 2}, frozenset()),
    "a set of tuples": lambda: {(1, 2), (3,)},
    "a dict holding a set": lambda: {"a": {1}},
    "deep around a set": lambda: _nest({1}, 40),
}


def _nest(leaf, depth: int):
    for _ in range(depth):
        leaf = [leaf]
    return leaf


@pytest.mark.parametrize("name", PLAIN)
def test_a_set_a_frozenset_and_a_tuple_are_plain_containers(name):
    value = PLAIN[name]()
    (entry,) = _yaml_safe_args([value])
    assert not isinstance(entry, dict) or entry.get(ENCODED) in ("tagged",
                                                                   "nodes")
    _exactly(value, _replayed(value))


def test_a_set_is_written_in_one_order_and_has_one_id():
    script = ("from mathema._witness import recorded_args, witness_id\n"
              "v = set(['b', 'a', 'c'])\n"
              "print(witness_id(recorded_args([v, {8, 0}, {1, 9, 17}]), "
              "'py/1'))")
    ids = set()
    for seed in range(1, 25):
        out = subprocess.run([sys.executable, "-c", script],
                             capture_output=True, text=True,
                             env={**_env(), "PYTHONHASHSEED": str(seed)})
        assert out.returncode == 0, out.stderr
        ids.add(out.stdout.strip())
    assert len(ids) == 1
    (entry,) = _yaml_safe_args([{"b", "a", "c"}])
    assert entry == {ENCODED: "tagged", "value": {"set": ["a", "b", "c"]}}


ADAPTED = {
    "ndarray": lambda: np.array([1.0, 2.0]),
    "an int matrix": lambda: np.array([[1, 2], [3, 4]], dtype=np.int32),
    "Series": lambda: pd.Series([0.0, 1.5], index=bdays(2)),
    "a named Series": lambda: pd.Series([1, 2], name="s"),
    "a Series on labels": lambda: pd.Series([1.0], index=["a"]),
    "DataFrame": lambda: pd.DataFrame({"a": [0.0, 1.0], "b": [2, 3]},
                                      index=bdays(2)),
    "a polars Series": lambda: pl.Series("s", [1.0, 2.0]),
    "a polars DataFrame": lambda: pl.DataFrame({"a": [1.0, 2.0]}),
}


@pytest.mark.parametrize("name", ADAPTED)
def test_a_value_an_adapter_built_replays_through_that_adapter(name):
    value = ADAPTED[name]()
    (entry,) = _yaml_safe_args([value])
    assert entry[ENCODED] == "adaptor"
    assert entry["adaptor"] in ("numpy.ndarray", "pandas.Series",
                                "pandas.DataFrame", "polars.Series",
                                "polars.DataFrame")
    assert entry["adaptor"].split(".")[0] == type(value).__module__.split(".")[0]
    # the adapter builds the replay from the data as it builds a draw:
    # the same values, on the index and in the dtype it gives a draw
    got = _replayed(value)
    assert type(got) is type(value)
    if isinstance(value, pd.DataFrame):
        assert got.to_dict("list") == value.to_dict("list")
    elif isinstance(value, pl.DataFrame):
        assert got.to_dict(as_series=False) == value.to_dict(as_series=False)
    elif hasattr(value, "to_list"):
        assert got.to_list() == value.to_list()
    else:
        assert np.array_equal(got, value) and got.dtype.kind == value.dtype.kind
    if name == "a Series on labels":
        assert entry["labels"] == ["a"]


def test_a_series_keeps_its_business_day_index():
    value = pd.Series([0.0, 1.5], index=bdays(2))
    got = _replayed(value)
    assert got.index.equals(value.index) and got.index.freqstr == "B"
    frame = pd.DataFrame({"a": [0.0, 1.0]}, index=bdays(2))
    got = _replayed(frame)
    assert got.index.equals(frame.index) and got.index.freqstr == "B"
    assert list(got.columns) == ["a"]


def test_a_numpy_scalar_is_the_number_it_equals():
    for value, plain in ((np.float64(1.5), 1.5), (np.int64(3), 3),
                         (np.True_, True), (np.complex128(1 + 2j), 1 + 2j)):
        (entry,) = _yaml_safe_args([value])
        got = _replayed(value)
        assert got == plain and type(got) is type(plain), (entry, got)


def test_the_id_covers_the_adaptor_key():
    entry = {ENCODED: "adaptor", "adaptor": "pandas.Series", "value": [1.0]}
    other = {**entry, "adaptor": "polars.Series"}
    assert witness_id([entry], "py/1") != witness_id([other], "py/1")
    assert witness_id([entry], "py/1") != witness_id([[1.0]], "py/1")


NOT_REPLAYABLE = {
    "Decimal": lambda: decimal.Decimal("1.50"),
    "Fraction": lambda: fractions.Fraction(1, 3),
    "bytes": lambda: b"ab",
    "a date": lambda: datetime.date(2026, 1, 1),
    "a datetime": lambda: datetime.datetime(2026, 1, 1, 12),
    "a path": lambda: pathlib.PurePosixPath("a/b"),
    "a compiled pattern": lambda: re.compile("a+"),
    "an enum": lambda: Colour.RED,
    "a namedtuple": lambda: Pair(1, 2.0),
    "a list subclass": lambda: Sublist([1, 2]),
    "an OrderedDict": lambda: collections.OrderedDict(a=1),
    "a range": lambda: range(3),
    "a dataclass with no class to build it": lambda: Point(2.5, ("b",)),
    "a lone surrogate": lambda: "\ud800",
    "a Decimal inside a list": lambda: [1, decimal.Decimal("2")],
    "a dict holding a Decimal": lambda: {"a": decimal.Decimal("1")},
}


@pytest.mark.parametrize("name", NOT_REPLAYABLE)
def test_what_no_draw_produces_is_kept_as_text_and_never_replayed(name):
    value = NOT_REPLAYABLE[name]()
    (entry,) = _yaml_safe_args([value])
    assert is_opaque(entry), entry
    assert isinstance(entry["type"], str) and isinstance(entry["repr"], str)
    dump_yaml({"args": [entry]})
    assert _pinned_arg_sets(SimpleNamespace(pins=[{"args": [entry]}]), 1) == []


@dataclasses.dataclass
class Order:
    qty: int
    price: float


def test_a_receiver_replays_through_the_claim_s_own_class():
    value = Order(3, 2.5)
    (entry,) = recorded_args([value], origins=[("receiver",)])
    assert entry == {ENCODED: "adaptor", "adaptor": "receiver",
                     "value": {"qty": 3, "price": 2.5}}
    got = _replayed_entry(entry, cls=Order)
    assert got == value and type(got) is Order
    with pytest.raises(UnreadableWitness, match="receiver"):
        _replayed_entry(entry, cls=None)


def _replayed_entry(entry, cls=None):
    ((got,),) = _pinned_arg_sets(SimpleNamespace(pins=[{"args": [entry]}]), 1,
                                 classes=[cls])
    return got


class Member:
    def __init__(self, n: int):
        self.n = n

    def __eq__(self, other):
        return isinstance(other, Member) and other.n == self.n


class Members:
    name = "members_for_witness_test"
    kind = "object"
    level = "schema"

    def contains(self, value):
        return isinstance(value, Member)

    def explain(self, value):
        return None

    def sample(self, rng):
        return Member(rng.randint(0, 9))

    def members(self, limit):
        return None

    def hazards(self):
        return ()

    def outside(self, rng):
        return 11

    def shrink(self, value):
        return ()

    def fields(self):
        return None

    def render(self):
        return "L[members_for_witness_test]"

    def to_json(self):
        return {"name": self.name}

    def to_plain(self, member):
        return {"n": member.n}

    def from_plain(self, data):
        return Member(data["n"])


def test_a_language_member_replays_through_its_language(monkeypatch):
    from mathema import languages
    languages.register_language(Members.name, Members())
    value = Member(4)
    (entry,) = recorded_args([value], origins=[("language", Members.name)])
    assert entry == {ENCODED: "adaptor", "adaptor": f"language:{Members.name}",
                     "value": {"n": 4}}
    assert _replayed_entry(entry) == value
    with pytest.raises(UnreadableWitness, match="language"):
        replayed_argument({**entry, "adaptor": "language:no_such_language"})


def test_a_language_without_a_plain_form_is_not_replayable():
    class Opaque(Members):
        name = "opaque_members_for_witness_test"
        to_plain = None
        from_plain = None
    from mathema import languages
    languages.register_language(Opaque.name, Opaque())
    (entry,) = recorded_args([Member(1)], origins=[("language", Opaque.name)])
    assert is_opaque(entry) and "Member" in entry["type"]
    with pytest.raises(UnreadableWitness, match="builds no member"):
        replayed_argument({ENCODED: "adaptor",
                           "adaptor": f"language:{Opaque.name}",
                           "value": {"n": 1}})


def test_a_value_from_outside_the_arguments_says_so():
    (entry,) = recorded_args([Point(1.0)], origins=[("outside",)])
    assert is_opaque(entry)
    assert "state outside" in entry["note"]
    (entry,) = recorded_args([2.5], origins=[("outside",)])
    assert entry == 2.5


def test_an_outside_value_s_note_names_the_depends_on_clause(tmp_path):
    from mathema._witness import unreplayed_note
    (entry,) = recorded_args([Point(1.0)], origins=[("outside",)])
    said = unreplayed_note(None, [entry])
    assert "state outside its arguments" in said and "depends on" in said


def _witnessed(fn):
    cj = claim("f(x) >= 0", route="probe")
    return next(r for r in check_conjectures(fn, [cj]) if r.name == cj.name)


def series_body(x: pd.Series) -> float:
    return -1.0


def frame_body(x: pd.DataFrame) -> float:
    return -1.0


def array_body(x: np.ndarray) -> float:
    return -1.0


@pytest.mark.parametrize("fn, key, made", [
    (series_body, "pandas.Series", pd.Series),
    (frame_body, "pandas.DataFrame", pd.DataFrame),
    (array_body, "numpy.ndarray", np.ndarray),
], ids=lambda v: v if isinstance(v, str) else "")
def test_a_draw_an_adapter_built_is_filed_with_its_key_and_replays(
        fn, key, made):
    row = _witnessed(fn)
    (entry,) = row.meta["mathema.counterexample_args"]
    assert entry[ENCODED] == "adaptor" and entry["adaptor"] == key, entry
    assert isinstance(entry["value"], (list, dict))
    cj = claim("f(x) >= 0", route="probe")
    cj.pins = [{"args": [entry]}]
    again = next(r for r in check_conjectures(fn, [cj])
                 if r.name == cj.name)
    assert again.verdict == "falsified"
    assert again.meta["mathema.counterexample_args"] == [entry], again.meta


@pytest.mark.parametrize("key, draw, made", [
    ("polars.Series", [1.0, 2.0], pl.Series),
    ("polars.DataFrame", {"a": [1.0, 2.0]}, pl.DataFrame),
])
def test_a_polars_draw_is_filed_with_its_key(key, draw, made):
    (entry,) = recorded_args([draw], origins=[("adapter", key)])
    assert entry["adaptor"] == key and entry["value"] == draw
    assert _replayed_entry_as_draw(entry, key) == draw
    assert isinstance(replayed_argument(entry), made)


def test_a_hole_no_yaml_spells_keeps_its_word():
    value = [1.0, pd.NA]
    (entry,) = recorded_args([value], origins=[("adapter", "pandas.Series")])
    assert entry["adaptor"] == "pandas.Series"
    assert entry["holes"] == [[[1], "NA"]]
    assert entry["value"] == [1.0, None]
    got = replayed_argument(entry)
    assert isinstance(got, pd.Series) and got.iloc[1] is pd.NA
    draw = _replayed_entry_as_draw(entry, "pandas.Series")
    assert draw[0] == 1.0 and draw[1] is pd.NA


def _replayed_entry_as_draw(entry, adapter):
    ((got,),) = _pinned_arg_sets(SimpleNamespace(pins=[{"args": [entry]}]), 1,
                                 adapters=[adapter])
    return got


def test_an_entry_of_the_parameter_s_own_adapter_replays_as_its_draw():
    entry = {ENCODED: "adaptor", "adaptor": "pandas.Series",
             "value": [1.0, 2.0]}
    assert _replayed_entry_as_draw(entry, "pandas.Series") == [1.0, 2.0]
    other = _replayed_entry_as_draw(entry, "numpy.ndarray")
    assert isinstance(other, pd.Series)


def test_a_scalar_draw_under_an_adapter_is_plain():
    assert recorded_args([1.5], origins=[("adapter", "pandas.Series")]) == [1.5]


@dataclasses.dataclass
class Account:
    balance: float

    def net(self) -> float:
        return -1.0


def test_a_receiver_drawn_by_the_probe_replays_through_its_class():
    law = "f(self) >= 0"
    row = next(r for r in check_conjectures(Account.net,
                                            [claim(law, route="probe")]))
    (entry,) = row.meta["mathema.counterexample_args"]
    assert entry["adaptor"] == "receiver", entry
    assert set(entry["value"]) == {"balance"}
    cj = claim(law, route="probe")
    cj.pins = [{"args": [entry]}]
    (again, *_) = check_conjectures(Account.net, [cj])
    assert again.verdict == "falsified"
    assert "not replayable" not in (again.note or ""), again.note
    assert again.meta["mathema.counterexample_args"] == [entry]


def test_a_language_member_drawn_by_the_probe_replays_through_its_language():
    from mathema import languages
    languages.register_language(Members.name, Members())
    law = f"for x in L[{Members.name}], f(x) >= 0"
    (row, *_) = check_conjectures(member_body, [claim(law, route="probe")])
    assert row.verdict == "falsified", (row.verdict, row.note)
    (entry,) = row.meta["mathema.counterexample_args"]
    assert entry["adaptor"] == f"language:{Members.name}", entry
    cj = claim(law, route="probe")
    cj.pins = [{"args": [entry]}]
    (again, *_) = check_conjectures(member_body, [cj])
    assert again.verdict == "falsified"
    assert "not replayable" not in (again.note or ""), again.note
    assert again.meta["mathema.counterexample_args"] == [entry]


def member_body(x) -> float:
    return -1.0


def test_a_dict_like_an_entry_is_itself_tagged():
    value = {"adaptor": "os.system", "value": ["true"]}
    _exactly(value, _replayed(value))
    value = {ENCODED: "adaptor"}
    _exactly(value, _replayed(value))
    value = [{"opaque": 1}, {"set": [1]}]
    _exactly(value, _replayed(value))


@pytest.mark.parametrize("entry", [
    {ENCODED: "tagged", "value": {"dict": [1]}},
    {ENCODED: "tagged", "value": {"dict": [[1]]}},
    {ENCODED: "tagged", "value": {"dict": [[1, 2, 3]]}},
    {ENCODED: "tagged", "value": {"dict": [[[1], 2]]}},
    {ENCODED: "tagged", "value": {"complex": 5}},
    {ENCODED: "tagged", "value": {"tuple": 5}},
    {ENCODED: "tagged", "value": {"set": 5}},
    {ENCODED: "tagged", "value": {"set": [[1]]}},
    {ENCODED: "adaptor", "adaptor": 5, "value": [1.0]},
    {ENCODED: "adaptor", "adaptor": "pandas.Series"},
    {ENCODED: "adaptor", "adaptor": "pandas.Series", "value": "text"},
    {ENCODED: "adaptor", "adaptor": "receiver", "value": [1]},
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


def keeps_floats_only(x: float) -> float:
    return float(x * 0.0) + 1.0


def keeps_dicts(x: dict) -> float:
    return float(len(x))


@pytest.mark.parametrize("fn, statement, witness", [
    (keeps_floats_only, "for x in [0, 5], f(x) >= 0", [[1.0, 2.0]]),
    (keeps_floats_only, "for x in [0, 5], f(x) >= 0", {"x": 1.0}),
    (keeps_floats_only, "f(x) >= 0", "1.5"),
    (keeps_dicts, "f(x) >= 0", 3.0),
], ids=["a list under a float", "a dict under a float range",
        "text under a float", "a number under a dict"])
def test_a_witness_of_another_type_leaves_the_claim_as_it_is(
        fn, statement, witness):
    cj = claim(statement, route="probe")
    cj.pins = [{"args": [witness]}]
    (row,) = check_conjectures(fn, [cj])
    assert row.verdict == "holds", (row.verdict, row.counterexample,
                                    row.note)
