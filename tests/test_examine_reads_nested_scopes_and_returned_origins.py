# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A nested function's defaults, keyword defaults, annotations and
decorators run in the enclosing scope, so a walrus there rebinds the
enclosing name and a type test made before it no longer holds. A
local function or lambda returns whatever its body returns, and
`next(...)` returns an element of what it is given, so a method called
on either result is read by what the argument may hold. A local
result whose free name the enclosing body rebinds, a local generator's
call, and `next` over anything other than `iter(x)` of a known
container are unknown."""
import importlib
import sys

import pytest

from mathema._examine import examine


def n_lambda_walrus_default(x, z):
    if type(x) is str:
        f = lambda y=(x := z): y  # noqa: E731, F841
        return x.upper()
    return None


def n_def_default_walrus(x, z):
    if type(x) is str:
        def f(y=(x := z)):
            return y
        return x.upper()
    return None


def n_kwdefault_walrus(x, z):
    if type(x) is str:
        def f(*, y=(x := z)):
            return y
        return x.upper()
    return None


def n_decorator_walrus(x, z):
    if type(x) is str:
        @(lambda fn, _=(x := z): fn)
        def f():
            return 1
        return x.upper()
    return None


def n_while_walrus(x, zs):
    it = iter(zs)
    if type(x) is str:
        while (x := next(it, None)) is not None:
            return x.upper()
    return None


def n_lambda_result_rebinds(x, z):
    if type(x) is str:
        f = lambda: z  # noqa: E731
        x = f()
        return x.upper()
    return None


def o_lambda_result(z):
    f = lambda: z  # noqa: E731
    return f().upper()


def o_def_result(z):
    def f():
        return z
    return f().upper()


def o_next_iter(zs):
    return next(iter(zs)).upper()


def o_next_iter_default(zs):
    return next(iter(zs), None).upper()


def o_walrus_next(zs):
    it = iter(zs)
    if (x := next(it, None)) is not None:
        return x.upper()
    return None


def o_lambda_append(xs):
    f = lambda: xs  # noqa: E731
    f().append(1)


def o_def_append(xs):
    def f():
        return xs
    f().append(1)


def o_lambda_list_append(xs):
    f = lambda: xs  # noqa: E731
    y = f()
    y.append(1)


def ok_narrowed(x):
    if type(x) is str:
        def f(y=1):
            return y
        return x.upper() + str(f())
    return None


def ok_local_result():
    def f():
        return "abc"
    return f().upper()


def _state(fn) -> str:
    e = examine(fn)
    if e.writes or e.unknown_writes:
        return "write"
    return "unknown" if e.unknowns else "proven"


REBOUND = ["n_lambda_walrus_default", "n_def_default_walrus",
           "n_kwdefault_walrus", "n_decorator_walrus",
           "n_while_walrus", "n_lambda_result_rebinds"]
RETURNED = ["o_lambda_result", "o_def_result", "o_next_iter",
            "o_next_iter_default", "o_walrus_next", "o_lambda_append",
            "o_def_append", "o_lambda_list_append"]


@pytest.mark.parametrize("name", REBOUND)
def test_a_name_a_nested_definition_rebinds_is_not_narrowed(name):
    assert _state(globals()[name]) != "proven", name


# a walrus in an annotation, which Python 3.14 rejects: annotations are
# evaluated lazily there, so the function is built from its text
_ANNOTATION_WALRUS = """
def n_annotation_walrus(x, z):
    if type(x) is str:
        def f(y: (x := z)):
            return y
        return x.upper()
    return None
"""


def test_a_walrus_in_a_nested_annotation_rebinds_the_enclosing_name(
        tmp_path, monkeypatch):
    try:
        compile(_ANNOTATION_WALRUS, "<annotation walrus>", "exec")
    except SyntaxError:
        assert sys.version_info >= (3, 14)
        return
    (tmp_path / "annotation_walrus_mod.py").write_text(_ANNOTATION_WALRUS)
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop("annotation_walrus_mod", None)
    importlib.invalidate_caches()
    mod = importlib.import_module("annotation_walrus_mod")
    try:
        assert _state(mod.n_annotation_walrus) != "proven"
        # the reading is of the body, not a function it could not read
        found = examine(mod.n_annotation_walrus).unknowns
        assert any("x.upper" in site.text for site in found), found
    finally:
        sys.modules.pop("annotation_walrus_mod", None)


@pytest.mark.parametrize("name", RETURNED)
def test_a_local_result_or_next_holds_what_its_argument_may_hold(name):
    assert _state(globals()[name]) != "proven", name


@pytest.mark.parametrize("name", ["ok_narrowed", "ok_local_result"])
def test_a_narrowing_or_local_result_left_alone_is_still_read(name):
    fn = globals()[name]
    assert _state(fn) == "proven", (name, examine(fn).unknowns)


# a local result whose free name the body rebinds later, a local
# generator's call, and next over anything but iter() of a known
# container are unknown

def s_late_binding(z):
    y = "a"
    f = lambda: y  # noqa: E731
    y = z
    return f().upper()


def s_local_gen(z):
    def g():
        yield z
    return next(g()).upper()


def s_next_map(zs):
    return next(map(lambda v: v, zs)).upper()


def s_next_zip(xs: list):
    next(zip(xs))[0].append(1)


def s_next_enumerate(xs: list):
    next(enumerate(xs))[1].append(1)


def s_next_chain(xs: list):
    import itertools
    next(itertools.chain(xs)).append(1)


def s_next_reversed(xs: list):
    next(reversed(xs)).append(1)


def ok_next_of_a_known_list():
    return next(iter(["a", "b"])).upper()


LATE = ["s_late_binding", "s_local_gen", "s_next_map", "s_next_zip",
        "s_next_enumerate", "s_next_chain", "s_next_reversed"]


@pytest.mark.parametrize("name", LATE)
def test_a_late_bound_local_result_or_an_untracked_next_is_not_pure(name):
    assert _state(globals()[name]) != "proven", name


def test_next_of_iter_over_a_known_list_is_still_read():
    e = examine(ok_next_of_a_known_list)
    assert not (e.writes or e.unknowns or e.unknown_writes), e
