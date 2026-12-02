# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A method that calls another method through its receiver
(`self._g(x)` in a method, `cls._make(x)` in a classmethod) depends on
that method, as a function depends on a function it calls by name. The
dependency is the method the defining class resolves the name to
statically: its own method, or the one it inherits. A subclass may
override it at run time; the dependency names what the class defines.
A receiver call that resolves to no method of the class (an attribute
set on the instance, a name the class does not define), or a receiver
rebound in the body, gives no dependency.
"""
from __future__ import annotations

from mathema.inventory import dependency_edges, function_dependencies

MOD = __name__


def h(x):
    return x + 1


def top(x):
    return h(x)


class A:
    def f(self, x):
        return self._g(x)

    def _g(self, x):
        if x > 0:
            return 1
        return 2

    @classmethod
    def build(cls, x):
        return cls._make(x)

    @classmethod
    def _make(cls, x):
        return x * 2

    @staticmethod
    def _twice(x):
        return 2 * x

    def via_static(self, x):
        return self._twice(x)

    def via_instance_attribute(self, x):
        return self.hook(x)

    def via_rebound(self, x, other):
        self = other
        return self._g(x)


class B(A):
    def uses_inherited(self, x):
        return self._g(x)


class C(A):
    def _g(self, x):
        return 3

    def uses_own(self, x):
        return self._g(x)


def _functions(fn):
    return [(d.get("name"), d.get("key")) for d in function_dependencies(fn)
            if d.get("kind") == "function"]


def test_a_call_through_self_depends_on_the_classs_method():
    assert _functions(A.f) == [("self._g", f"{MOD}.A._g")]
    (dep,) = [d for d in function_dependencies(A.f)
              if d.get("kind") == "function"]
    assert dep.get("form"), dep


def test_a_module_function_still_depends_on_what_it_calls_by_name():
    assert _functions(top) == [("h", f"{MOD}.h")]


def test_a_call_through_cls_in_a_classmethod_depends_on_the_method():
    assert _functions(A.build) == [("cls._make", f"{MOD}.A._make")]


def test_a_static_method_reached_through_self_is_a_dependency():
    assert _functions(A.via_static) == [("self._twice", f"{MOD}.A._twice")]


def test_an_inherited_method_is_named_where_it_is_defined():
    assert _functions(B.uses_inherited) == [("self._g", f"{MOD}.A._g")]


def test_an_override_on_the_defining_class_is_the_dependency():
    assert _functions(C.uses_own) == [("self._g", f"{MOD}.C._g")]


def test_a_name_the_class_does_not_define_gives_no_dependency():
    assert _functions(A.via_instance_attribute) == []


def test_a_rebound_receiver_gives_no_dependency():
    assert _functions(A.via_rebound) == []


def test_the_call_graph_edges_carry_the_receiver_call():
    assert (f"{MOD}.A._g", "function") in dependency_edges(A.f)
