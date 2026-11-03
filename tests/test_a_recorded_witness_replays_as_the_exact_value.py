# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A falsifying witness goes into the record and comes back as the value
that broke the claim: list against tuple, int against float, -0.0, NaN,
dict key order, nested complex numbers, a value holding itself and
sub-values it shares, at any depth. Each argument is plain where plain
yaml replays it exactly, otherwise tagged or a table of nodes. A record
names the type vocabulary its witness is read in, and one that names
none is read in `py/1`."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import yaml

from mathema.conjecture import (UnreadableWitness, _pinned_arg_sets,
                                _yaml_safe_args, check_conjectures, claim)
from mathema.spec import (attach_recorded_pins, load_witnesses,
                          read_verified_file, save_verified_entry, write_yaml)
from tests.test_acceptance import _claim_named, _record, _seed, _verify

KEY = "funcs.keep"


def assert_exact(want, got) -> None:
    """The two values agree in type and repr at every node, and in which
    containers are one object: read with a stack, so at any depth."""
    pairs = [(want, got)]
    forward: dict = {}
    backward: dict = {}
    while pairs:
        a, b = pairs.pop()
        assert type(a) is type(b), (type(a), type(b))
        if type(a) not in (list, tuple, dict):
            assert repr(a) == repr(b)
            continue
        if id(a) in forward or id(b) in backward:
            assert forward.get(id(a)) == id(b) \
                and backward.get(id(b)) == id(a), "sharing differs"
            continue
        forward[id(a)], backward[id(b)] = id(b), id(a)
        assert len(a) == len(b)
        if type(a) is dict:
            pairs.extend(zip(a, b))
            pairs.extend(zip(a.values(), b.values()))
        else:
            pairs.extend(zip(a, b))


def stored_through_the_writer(value, tmp_path) -> list:
    """`value`'s recorded form, written by the record writer and read
    back as a verified file."""
    entry = {"claims": [{"name": "c", "meta": {
        "mathema.counterexample_args": _yaml_safe_args([value])}}]}
    path = write_yaml(str(tmp_path / "r.yaml"), {KEY: entry})
    data, why = read_verified_file(path)
    assert why is None, why
    return data[KEY]["claims"][0]["meta"]["mathema.counterexample_args"]


def replayed(value, tmp_path):
    entry = {"claims": [{"name": "c", "meta": {
        "mathema.counterexample_args": stored_through_the_writer(
            value, tmp_path)}}]}
    cj = SimpleNamespace(name="c", pins=None)
    attach_recorded_pins([cj], entry)
    ((back,),) = _pinned_arg_sets(cj, 1)
    return back


def nest(leaf, depth: int, kind=list):
    value = leaf
    for _ in range(depth):
        value = {"k": value} if kind is dict else kind([value])
    return value


def mixed_chain(depth: int):
    value: object = 1.5
    for level in range(depth):
        value = ([value], (value,), {"k": value})[level % 3]
    return value


def holding_itself_in_a_list():
    value: list = [1.5]
    value.append(value)
    return value


def holding_itself_in_a_dict():
    value: dict = {"a": 1}
    value["self"] = value
    return value


def holding_itself_through_a_tuple():
    value: list = [1]
    value.append((value, 2))
    return value


def holding_itself_through_two_tuples():
    inner: list = []
    second = (inner, 1)
    first = (second, 2)
    inner.append(first)
    return first


def holding_itself_from_a_list_through_two_tuples():
    return [holding_itself_through_two_tuples()]


def shared_rows():
    row = [1.0, 2.0]
    return [row, row]


def shared_tuple():
    pair = (1, 2.0)
    return {"a": pair, "b": [pair, pair]}


def shared_many_levels():
    value: list = [0.5]
    for _ in range(40):
        value = [value, value]
    return value


EXACT = {
    "a float": lambda: 1.5,
    "negative zero": lambda: -0.0,
    "nan": lambda: math.nan,
    "infinities": lambda: [math.inf, -math.inf],
    "the extreme floats": lambda: [5e-324, 1.7976931348623157e308, 1e22,
                                   1e-5, 0.1],
    "an int and a float": lambda: [1, 1.0, True, None],
    "a huge int": lambda: 10 ** 400,
    "strings that read as something else": lambda: [
        "", "null", "true", "1.5", "~", "a\nb", "ǆ", "\x85", "1+2j", "j"],
    "a string reading as complex": lambda: "1+2j",
    "a tuple": lambda: (1, 2.0),
    "an empty tuple": lambda: [(), [], {}],
    "a tuple in a list": lambda: [(1, 2.0), [3]],
    "a nested complex": lambda: [[1 + 2j]],
    "a complex": lambda: 1 + 2j,
    "an exact complex": lambda: complex(0.1, -1e-300),
    "signed zero complex parts": lambda: [complex(-0.0, 0.0),
                                          complex(0.0, -0.0),
                                          complex(-0.0, -0.0)],
    "complex nan and infinity": lambda: [complex(math.nan, 1.0),
                                         complex(1.0, math.inf)],
    "dict key order": lambda: {"b": 1, "a": 2},
    "dict keys that read as words": lambda: {"null": 1, "true": 2, "<<": 3,
                                             "1": 4},
    "non-string keys": lambda: {1: "a", 1.5: "b", (2, 3): "c", None: "d",
                                1 + 2j: "f"},
    "a boolean key": lambda: {True: "e"},
    "a key longer than a reader takes": lambda: {"k" * 2000: 1},
    "a dict like a tuple tag": lambda: {"tuple": [1]},
    "a dict like a complex tag": lambda: {"complex": "1+2j"},
    "a dict like a dict tag": lambda: {"dict": [["a", 1]]},
    "a dict like a reference": lambda: [{"at": -1}],
    "a dict like an encoded record": lambda: {
        "mathema.encoded": "nodes", "nodes": []},
    "a nested dict like an encoded record": lambda: [
        {"mathema.encoded": "tagged", "value": 1}],
    "the settled example": lambda: [(1, 2.0), [1 + 2j], {"b": 1, "a": 2}],
    "sixteen levels": lambda: nest((1,), 15),
    "seventeen levels": lambda: nest((1,), 16),
    "deep list": lambda: nest(1.5, 1500),
    "deep dict": lambda: nest(2, 1500, dict),
    "deep tuple": lambda: nest(-0.0, 1500, tuple),
    "deep mixed": lambda: mixed_chain(1500),
    "deep with two kinds of leaf": lambda: [nest(1, 300), nest(1.0, 300)],
    "deep complex leaf": lambda: nest(1 + 2j, 40),
    "holding itself in a list": holding_itself_in_a_list,
    "holding itself in a dict": holding_itself_in_a_dict,
    "holding itself through a tuple": holding_itself_through_a_tuple,
    "holding itself through two tuples": holding_itself_through_two_tuples,
    "from a list through two tuples":
        holding_itself_from_a_list_through_two_tuples,
    "shared rows": shared_rows,
    "a shared tuple": shared_tuple,
    "shared through forty levels": shared_many_levels,
}


@pytest.mark.parametrize("name", EXACT)
def test_a_witness_replays_exactly(name, tmp_path):
    value = EXACT[name]()
    assert_exact(value, replayed(value, tmp_path))


def test_a_shared_row_is_one_object_after_replay(tmp_path):
    back = replayed(shared_rows(), tmp_path)
    assert back[0] is back[1]
    looped = replayed(holding_itself_in_a_list(), tmp_path)
    assert looped[1] is looped


@pytest.mark.parametrize("value", [
    [1.5, 2.5], {"b": 1, "a": 2}, 1.5, 3, "x", True, None, [[1, 2], [3, 4]],
    {"a": [1.0, {"b": 2}]}, nest(1.0, 15),
], ids=repr)
def test_a_value_plain_yaml_replays_exactly_stays_plain(value):
    assert _yaml_safe_args([value]) == [value]


def test_tagged_keeps_the_value_s_own_nesting_and_tags_what_plain_loses():
    value = [(1, 2.0), [1 + 2j], {"b": 1, "a": 2}]
    assert _yaml_safe_args([value]) == [{
        "mathema.encoded": "tagged",
        "value": [{"tuple": [1, 2.0]}, [{"complex": "1+2j"}],
                  {"b": 1, "a": 2}]}]


@pytest.mark.parametrize("value, tagged", [
    ({1: "a"}, {"dict": [[1, "a"]]}),
    ({"tuple": [1]}, {"dict": [["tuple", [1]]]}),
    ({"mathema.encoded": "x"}, {"dict": [["mathema.encoded", "x"]]}),
    (nest((1,), 15), nest({"tuple": [1]}, 15)),
], ids=["int key", "like a tag", "like an encoded record", "sixteen levels"])
def test_what_tagged_writes(value, tagged):
    assert _yaml_safe_args([value]) == [
        {"mathema.encoded": "tagged", "value": tagged}]


@pytest.mark.parametrize("value", [
    nest(1.0, 17), nest((1,), 16), holding_itself_in_a_list(), shared_rows(),
], ids=["past sixteen", "a tuple past sixteen", "holding itself", "shared"])
def test_past_sixteen_levels_or_with_sharing_a_witness_is_a_node_table(value):
    (entry,) = _yaml_safe_args([value])
    assert entry["mathema.encoded"] == "nodes"
    assert isinstance(entry["nodes"], list)


def test_a_long_chain_writes_a_few_rows():
    (entry,) = _yaml_safe_args([nest(1.5, 1500)])
    assert entry == {"mathema.encoded": "nodes", "nodes": [
        {"list": [1.5]}, {"repeat": 1499, "row": {"list": [{"at": -1}]}}]}


def test_rows_of_values_equal_in_python_are_not_merged(tmp_path):
    value = [[[1], 2], [[1.0], 2], [[True], 2], [[1], 2]]
    deep = nest(value, 20)
    assert_exact(deep, replayed(deep, tmp_path))


def _replay(args, types=None, kinds=None):
    pin = {"args": args}
    if types is not None:
        pin["types"] = types
    return _pinned_arg_sets(SimpleNamespace(pins=[pin]), len(args),
                            kinds=kinds)


def test_an_older_record_still_reads():
    assert _replay([1.5, [1.0, 2.0]]) == [[1.5, [1.0, 2.0]]]
    assert _replay([{"a": 1}]) == [[{"a": 1}]]
    assert _replay([{"complex": "1+2j"}]) == [[1 + 2j]]
    assert _replay(["1+2j"], kinds=["complex"]) == [[1 + 2j]]
    assert _replay(["1+2j"], kinds=["string"]) == [["1+2j"]]


def test_a_record_naming_no_vocabulary_reads_as_py_1():
    cj = SimpleNamespace(name="c", pins=None)
    attach_recorded_pins([cj], {"claims": [{"name": "c", "meta": {
        "mathema.counterexample_args": [1.5]}}]})
    assert _pinned_arg_sets(cj, 1) == [[1.5]]
    assert _replay([1.5], types="py/1") == [[1.5]]


def test_a_vocabulary_nobody_knows_is_refused():
    with pytest.raises(UnreadableWitness, match="py/2"):
        _replay([1.5], types="py/2")
    cj = SimpleNamespace(name="c", pins=None)
    attach_recorded_pins([cj], {"claims": [{"name": "c", "meta": {
        "mathema.counterexample_args": [1.5],
        "mathema.counterexample_types": "rust/1"}}]})
    with pytest.raises(UnreadableWitness, match="rust/1"):
        _pinned_arg_sets(cj, 1)


@pytest.mark.parametrize("entry, named", [
    ({"mathema.encoded": "zipped", "value": 1}, "zipped"),
    ({"mathema.encoded": "tagged"}, "value"),
    ({"mathema.encoded": "nodes"}, "nodes"),
    ({"mathema.encoded": "nodes", "nodes": []}, "nodes"),
    ({"mathema.encoded": "nodes", "nodes": [{"bag": [1]}]}, "bag"),
    ({"mathema.encoded": "nodes", "nodes": [{"list": [{"at": 5}]}]}, "5"),
    ({"mathema.encoded": "nodes", "nodes": [{"list": [{"at": -5}]}]}, "-5"),
    ({"mathema.encoded": "nodes", "nodes": [{"tuple": [{"at": 0}]}]}, "tuple"),
    ({"mathema.encoded": "nodes",
      "nodes": [{"repeat": "many", "row": {"list": []}}]}, "many"),
    ({"mathema.encoded": "tagged", "value": {"complex": "two"}}, "two"),
], ids=["unknown kind", "tagged without a value", "no table", "empty table",
        "unknown row", "reference past the end", "reference before the start",
        "a tuple holding only itself", "a bad repeat", "a bad complex"])
def test_a_form_nobody_can_read_is_refused_by_name(entry, named):
    with pytest.raises(UnreadableWitness, match=named):
        _replay([entry])


def _project(root, body: str) -> None:
    (root / "funcs.py").write_text(
        "def keep(x: list) -> float:\n" + body)
    (root / "claims").mkdir(exist_ok=True)
    (root / "claims" / "keep.yaml").write_text(
        f"{KEY}:\n  claims:\n    - name: shallow\n"
        "      statement: \"for x in R, f(x) <= 3\"\n"
        "      route: probe\n")


DEPTH_OF = ("    d = 0\n    while isinstance(x, list) and x:\n"
            "        x = x[0]\n        d += {step}\n    return float(d)\n")


def _inject(root, encoded: list, types=None) -> None:
    entry = _record(root, KEY)
    row = _claim_named(entry, "shallow")
    row["verdict"] = "falsified"
    meta = row.setdefault("meta", {})
    meta["mathema.counterexample_args"] = encoded
    if types is not None:
        meta["mathema.counterexample_types"] = types
    save_verified_entry(KEY, entry, root=str(root))


def _next_form(root, step: int) -> None:
    (root / "funcs.py").write_text(
        "def keep(x: list) -> float:\n" + DEPTH_OF.format(step=step))


def test_a_deep_witness_survives_the_record_and_verify_replays_it(tmp_path):
    _project(tmp_path, DEPTH_OF.format(step=1))
    _seed(tmp_path, tmp_path / "funcs.py", ["keep"])
    _verify(tmp_path)
    witness = nest(1.5, 1500)
    assert _claim_named(_record(tmp_path, KEY), "shallow")["verdict"] == \
        "holds"
    _inject(tmp_path, _yaml_safe_args([witness]))

    for step in (2, 3):
        # each changed body re-adjudicates the claim from what the record
        # holds, and each run writes the witness back through the writer
        _next_form(tmp_path, step)
        run = _verify(tmp_path)
        row = _claim_named(_record(tmp_path, KEY), "shallow")
        assert row["verdict"] == "falsified", (row, run.stdout, run.stderr)
        assert "levels deep" in row["counterexample"]
        (wid,) = row["meta"]["mathema.witnesses"]
        filed = load_witnesses(KEY, str(tmp_path))[wid]
        assert filed["types"] == "py/1"
        (entry,) = filed["args"]
        assert entry["mathema.encoded"] == "nodes"
        ((back,),) = _pinned_arg_sets(SimpleNamespace(pins=[
            {"args": [entry]}]), 1)
        assert_exact(witness, back)

    with open(tmp_path / ".mathema" / "verified" / f"{KEY}.yaml") as fh:
        assert len(fh.read().splitlines()) < 400
    yaml.safe_load((tmp_path / ".mathema" / "verified"
                    / f"{KEY}.yaml").read_text())


@pytest.mark.parametrize("encoded, types, named", [
    ([{"mathema.encoded": "zipped"}], None, "zipped"),
    ([1.5], "py/2", "py/2"),
], ids=["an encoding", "a vocabulary"])
def test_verify_keeps_a_claim_s_verdict_on_a_witness_it_cannot_read(
        tmp_path, encoded, types, named):
    _project(tmp_path, DEPTH_OF.format(step=1))
    _seed(tmp_path, tmp_path / "funcs.py", ["keep"])
    _verify(tmp_path)
    _inject(tmp_path, encoded, types)
    _next_form(tmp_path, 2)
    run = _verify(tmp_path)
    row = _claim_named(_record(tmp_path, KEY), "shallow")
    assert row["verdict"] == "falsified", (row, run.stdout, run.stderr)
    assert named in row["note"]


def identity(x: float) -> float:
    return x


def test_a_witness_outside_the_claim_s_domain_is_no_witness():
    # a list the probe's own draw check does not read: only the claim's
    # domain keeps this list out
    cj = claim("for x in [0, 1]^n, f(x) <= 1", route="probe")
    cj.pins = [{"args": [[2.5]]}]
    (row,) = check_conjectures(largest, [cj])
    assert row.verdict == "holds", (row.verdict, row.counterexample)
    cj = claim("for x in [0, 5], f(x) >= 0", route="probe")
    cj.pins = [{"args": [-5.0]}]
    (row,) = check_conjectures(identity, [cj])
    assert row.verdict == "holds", (row.verdict, row.counterexample)


def test_a_witness_inside_the_claim_s_domain_falsifies_it():
    cj = claim("for x in [-5, 0], f(x) >= 0", route="probe")
    cj.pins = [{"args": [-3.25]}]
    (row,) = check_conjectures(identity, [cj])
    assert row.verdict == "falsified"
    assert row.meta["mathema.counterexample_args"] == [-3.25]


def largest(x: list) -> float:
    return float(max(x))


def nesting(x: list) -> float:
    depth = 0
    while isinstance(x, list) and x:
        x = x[0]
        depth += 1
    return float(depth)


def test_a_shape_outside_the_claim_s_domain_is_no_witness():
    cj = claim("for x in [0, 1]^n, f(x) <= 1", route="probe")
    cj.pins = [{"args": [[[1.5]]]}]
    (row,) = check_conjectures(nesting, [cj])
    assert row.verdict == "holds", (row.verdict, row.counterexample)
