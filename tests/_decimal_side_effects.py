# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Objects that record every call of their code in `CALLS`: a function,
a module-level `__getattr__`, a property and an object's `__getattr__`,
and functions whose annotations and names reach each of them."""
from __future__ import annotations

import sys

CALLS: list = []


def boom():
    CALLS.append("boom")
    return float


def __getattr__(name):
    CALLS.append(f"module __getattr__({name})")
    raise AttributeError(name)


class Prop:
    @property
    def T(self):
        CALLS.append("Prop.T")
        return float


class Lazy:
    def __getattr__(self, name):
        CALLS.append(f"Lazy.__getattr__({name})")
        raise AttributeError(name)


P = Prop()
L = Lazy()
here = sys.modules[__name__]


def annotated_with_a_call(x: here.boom()) -> float:  # noqa: F821
    return (x + 1) ** 2 - x ** 2 - 2 * x


def annotated_with_a_missing_attribute(x: here.Nope) -> float:
    return (x + 1) ** 2 - x ** 2 - 2 * x


def annotated_with_a_property(x: P.T) -> float:
    return (x + 1) ** 2 - x ** 2 - 2 * x


def reads_a_lazy_object(x: float) -> float:
    return x * L.scale + here.Nope


FUNCTIONS = [annotated_with_a_call, annotated_with_a_missing_attribute,
             annotated_with_a_property, reads_a_lazy_object]
