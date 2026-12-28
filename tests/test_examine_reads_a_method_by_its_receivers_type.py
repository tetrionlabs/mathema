# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A method is read by the type of the object it is called on, never by
its name alone. On an object whose type is known (by the parameter's
annotation, by the module-level value itself, by the literal that made
it), a method that type lists as pure changes nothing, a method with an
effect entry has that effect, and any other is unknown. On an object
whose type is not known (an unannotated parameter, an attribute of
one), a method that would change the object is a write to it as before,
and every other method is unknown: `client.get(url)` may be a dict
lookup or a network request. A method that takes a callable (`map` on a
pool, `apply` and `pipe` on a frame) is not pure while the callable is
not read."""
from collections import UserList
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

from mathema._examine import examine

OUT = Path("out_dir")
POOL = ProcessPoolExecutor(1)
TABLE = {"a": 1}


def injected_client(client, url):
    return client.get(url)


def method_on_self(self):
    return self.session.get(self.url)


def param_path_rename(p: Path):
    p.rename(p.with_suffix(".bak"))


def param_path_replace(p: Path, q: str):
    p.replace(q)


def param_path_unlink(p: Path):
    p.unlink()


def module_path_rename(x):
    OUT.rename("elsewhere")
    return x


def module_path_replace(x):
    OUT.replace("elsewhere")
    return x


def pool_map(x):
    return list(POOL.map(abs, [x]))


def apply_cb(df, cb):
    return df.apply(cb)


def pipe_cb(df, cb):
    return df.pipe(cb)


def text_methods(s: str) -> str:
    return s.strip().lower().replace("a", "b") + "x".join(s.split(","))


def dict_get(d: dict, k: str) -> int:
    return d.get(k, 0) + len(d.keys())


def module_dict_get(k: str) -> int:
    return TABLE.get(k, 0)


def literal_methods(x: str) -> str:
    return "a,b".split(",")[0] + {"k": x}.get("k", "") + [x].copy()[0]


def unknown_append(xs):
    xs.append(1)


def _found(fn) -> list:
    e = examine(fn)
    return [s.text for s in (*e.writes, *e.unknown_writes, *e.hidden_reads,
                             *e.unknowns)]


@pytest.mark.parametrize("fn", [injected_client, method_on_self],
                         ids=lambda f: f.__name__)
def test_a_method_on_an_object_of_unknown_type_is_unknown(fn):
    e = examine(fn)
    assert any("get" in s.text for s in e.unknowns), _found(fn)


@pytest.mark.parametrize("fn", [param_path_rename, param_path_replace,
                                param_path_unlink, module_path_rename,
                                module_path_replace],
                         ids=lambda f: f.__name__)
def test_a_path_moved_or_deleted_is_a_file_write(fn):
    e = examine(fn)
    files = [s for s in e.writes if s.effect.startswith("files.")]
    assert files, _found(fn)
    assert not e.hidden_reads, e.hidden_reads


@pytest.mark.parametrize("fn, method", [(pool_map, "POOL.map"),
                                        (apply_cb, "df.apply"),
                                        (pipe_cb, "df.pipe")],
                         ids=lambda v: getattr(v, "__name__", v))
def test_a_method_taking_a_callable_is_not_pure(fn, method):
    assert any(method in t for t in _found(fn)), _found(fn)


@pytest.mark.parametrize("fn", [text_methods, dict_get, literal_methods],
                         ids=lambda f: f.__name__)
def test_a_pure_method_of_a_known_type_is_pure(fn):
    assert _found(fn) == []


def test_a_pure_method_of_a_module_level_dict_reads_only_that_value():
    assert _found(module_dict_get) == [
        "module_dict_get reads the module-level TABLE, a value other code "
        "can change"]


def test_a_mutating_method_on_an_unknown_object_is_still_a_write():
    e = examine(unknown_append)
    assert any("changes its argument xs" in s.text for s in e.writes), \
        _found(unknown_append)


CALLS: list = []


class _Ticks:
    def __get__(self, obj, owner=None):
        CALLS.append(1)
        return len(CALLS) > 40


class _WithDescriptor:
    d = _Ticks()

    def go(self, x):
        return x + self.d


class _Meter:
    @property
    def ticks(self):
        CALLS.append(1)
        return len(CALLS)

    def offset(self, x):
        return x + (self.ticks > 40)


class _Counted:
    def __init__(self, v):
        self.v = v

    def __mul__(self, other):
        CALLS.append(1)
        return len(CALLS) < 40


WITH_DESCRIPTOR = _WithDescriptor()
METER = _Meter()


def descriptor_on_self_of_a_module_object(x: int) -> int:
    return WITH_DESCRIPTOR.go(x)


def property_on_self_of_a_module_object(x: int) -> int:
    return METER.offset(x)


def operator_on_a_made_instance(x: int) -> bool:
    return _Counted(x) * 2


def operator_on_a_typed_parameter(d: _Counted) -> bool:
    return d * 2


@pytest.mark.parametrize("fn", [descriptor_on_self_of_a_module_object,
                                property_on_self_of_a_module_object],
                         ids=lambda f: f.__name__)
def test_a_read_on_self_of_a_module_level_object_is_not_proven(fn):
    # the descriptor and the property count every read, and the method
    # reads them on the one object every call shares
    from mathema.conjecture import check_conjectures, claim
    CALLS.clear()
    (p,) = check_conjectures(fn, [claim("for x in {1, 2, 3}, f(x) == x")])
    assert p.verdict != "proven", (p.verdict, p.route, p.sketch)


@pytest.mark.parametrize("fn", [operator_on_a_made_instance,
                                operator_on_a_typed_parameter],
                         ids=lambda f: f.__name__)
def test_an_operator_on_a_project_instance_reads_its_dunder(fn):
    # `*` runs _Counted.__mul__, which changes the module-level CALLS
    e = examine(fn)
    assert e.writes or e.unknowns or e.unknown_writes, _found(fn)


def test_an_operator_whose_dunder_has_effects_is_not_proven():
    from mathema.conjecture import check_conjectures, claim
    CALLS.clear()
    (p,) = check_conjectures(operator_on_a_made_instance, [
        claim("for x in {1, 2, 3}, f(x) == True")])
    assert p.verdict != "proven", (p.verdict, p.route, p.sketch)


class _TrackedList(UserList):
    def __init__(self, data=None):
        CALLS.append(1)
        super().__init__(data)


TRACKED = _TrackedList([0])


class _Base:
    def __mul__(self, other):
        return other


class _Sub(_Base):
    def __mul__(self, other):
        CALLS.append(1)
        return other + (len(CALLS) > 40)


def _made() -> _Base:
    return _Sub()


def operator_inherited_from_a_library_base(x: int) -> int:
    # UserList.__add__ builds its result through _TrackedList.__init__
    return len(TRACKED + [x]) + int(len(CALLS) > 40)


def operator_on_a_declared_base(x: int) -> int:
    # _made is declared to return _Base, and returns a _Sub
    return _made() * x


@pytest.mark.parametrize("fn,law", [
    (operator_inherited_from_a_library_base, "for x in {1, 2, 3}, f(x) == 2"),
    (operator_on_a_declared_base, "for x in {1, 2, 3}, f(x) == x"),
], ids=lambda v: getattr(v, "__name__", None))
def test_an_operator_the_reading_cannot_pin_down_is_not_proven(fn, law):
    from mathema.conjecture import check_conjectures, claim
    e = examine(fn)
    assert e.writes or e.unknowns or e.unknown_writes, _found(fn)
    CALLS.clear()
    (p,) = check_conjectures(fn, [claim(law)])
    assert p.verdict != "proven", (p.verdict, p.route, p.sketch)
