# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A body runs a project class's special methods and properties without
naming them: comparing (`__eq__`), testing truth (`__bool__`),
iterating (`__iter__`), `len` (`__len__`), indexing (`__getitem__`),
printing and formatting (`__repr__`, `__str__`, `__format__`), reading
an attribute the instance lacks (`__getattr__`), a descriptor
(`__get__`) or a property, entering a `with` (`__enter__`), and defining
a subclass (`__init_subclass__`). The gate reads each as a call of that
method: one that writes a file is refused naming the write, and one that
computes only is admitted."""
import pytest

from mathema._examine import call_refusal

PATH = "special_method_wrote.txt"


def _w():
    with open(PATH, "w") as fh:
        fh.write("x")


class E:
    def __eq__(self, o):
        _w()
        return True
    __hash__ = object.__hash__


class B:
    def __bool__(self):
        _w()
        return True


class It:
    def __iter__(self):
        _w()
        return iter([1])


class Ln:
    def __len__(self):
        _w()
        return 1


class G:
    def __getitem__(self, k):
        _w()
        return 1


class R:
    def __repr__(self):
        _w()
        return "r"


class GA:
    def __getattr__(self, k):
        _w()
        return 1


class Fmt:
    def __format__(self, spec):
        _w()
        return ""


class Desc:
    def __get__(self, obj, owner=None):
        _w()
        return 1


class HasDesc:
    d = Desc()


class P:
    @property
    def v(self):
        _w()
        return 1


class Sub(P):
    pass


class Ctx:
    def __enter__(self):
        _w()
        return self

    def __exit__(self, *exc):
        return False


class Over:
    def __init_subclass__(cls, **kw):
        _w()


class Str:
    def __str__(self):
        _w()
        return ""


def j_eq(x: int) -> int:
    return x if E() == x else 0


def j_bool(x: int) -> int:
    return x if B() else 0


def j_iter(x: int) -> int:
    for _ in It():
        pass
    return x


def j_len(x: int) -> int:
    return x + len(Ln())


def j_getitem(x: int) -> int:
    return x + G()[0]


def j_print_repr(x: int) -> int:
    print(R())
    return x


def j_getattr(x: int) -> int:
    return x + GA().anything


def j_desc(x: int) -> int:
    return x + HasDesc().d


def j_format(x: int) -> int:
    "{}".format(Fmt())
    return x


def j_prop(x: int) -> int:
    return x + P().v


def j_sub_prop(x: int) -> int:
    return x + Sub().v


def j_ctx(x: int) -> int:
    with Ctx():
        return x


def j_subclass(x: int) -> int:
    class Q(Over):
        pass
    return x


def j_fstr(x: int) -> int:
    f"{Str()}"
    return x


WRITERS = [j_eq, j_bool, j_iter, j_len, j_getitem, j_print_repr, j_getattr,
           j_desc, j_format, j_prop, j_sub_prop, j_ctx, j_subclass, j_fstr]


@pytest.mark.parametrize("fn", WRITERS, ids=[f.__name__ for f in WRITERS])
def test_a_special_method_that_writes_is_refused(fn):
    refusal = call_refusal(fn)

    assert refusal is not None, fn.__name__
    assert refusal["effect"] == "files.write", refusal


class PureE:
    def __eq__(self, o):
        return o == 1
    __hash__ = object.__hash__


class PureBox:
    def __init__(self):
        self.items = [1, 2]

    def __bool__(self):
        return True

    def __iter__(self):
        return iter(self.items)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        return self.items[k]

    def __repr__(self):
        return "PureBox"

    @property
    def first(self):
        return self.items[0]


class PureCtx:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def p_eq(x: int) -> int:
    return x if PureE() == x else 0


def p_box(x: int) -> int:
    box = PureBox()
    total = len(box) + box[0] + box.first
    for item in box:
        total += item
    return x + total if box else x


def p_repr(x: int) -> int:
    print(PureBox())
    return x


def p_ctx(x: int) -> int:
    with PureCtx():
        return x


PURE = [p_eq, p_box, p_repr, p_ctx]


@pytest.mark.parametrize("fn", PURE, ids=[f.__name__ for f in PURE])
def test_a_special_method_that_computes_only_is_admitted(fn):
    assert call_refusal(fn) is None, call_refusal(fn)
