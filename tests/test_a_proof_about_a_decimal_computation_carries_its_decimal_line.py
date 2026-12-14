# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A `Decimal` operation rounds its result to the decimal context's
precision, so `x / 3 * 3 - x` is -1E-28 at `Decimal(1)` in the default
context, and a `Decimal` NaN is a value of the type with no real
reading. The symbolic reading of a body reads each operation as exact
real arithmetic, which a computation in `Decimal` is not: derive neither
proves nor holds a claim about one, however its annotation names the
type, and whatever the body reaches it through. A name is judged by the
object it stands for, so a float computation whose names merely spell a
decimal name keeps its proof, and a `Fraction` computes exactly."""
import functools
import types
from decimal import Decimal
from decimal import Decimal as D
from fractions import Fraction
from typing import Annotated, NewType, Optional, TypeVar

import pytest

from mathema._decimal_reach import computes_in_decimal
from mathema.conjecture import check_conjectures, claim

from tests import _decimal_annotation_forms as forms
from tests import _decimal_consts_holder as holder
from tests import _decimal_helper
from tests import _decimal_side_effects as sidefx
from tests import _decimal_type_checking as checked
from tests import _decimal_unresolved_annotations as unresolved

THREE = Decimal(3)
Bounded = TypeVar("Bounded", bound=Decimal)
Either = TypeVar("Either", Decimal, int)
Money = NewType("Money", Decimal)


def thirds(x: Decimal) -> Decimal:
    return x / 3 * 3 - x


def thirds_text(x: "Decimal") -> "Decimal":
    return x / 3 * 3 - x


def thirds_text_alias(x: "D") -> "D":
    return x / 3 * 3 - x


def thirds_optional(x: Optional[Decimal]):
    return x / 3 * 3 - x


def thirds_union(x: "Decimal | None"):
    return x / 3 * 3 - x


def thirds_annotated(x: Annotated[Decimal, "money"]):
    return x / 3 * 3 - x


def thirds_bounded(x: Bounded) -> Bounded:
    return x / 3 * 3 - x


def thirds_constrained(x: Either) -> Either:
    return x / 3 * 3 - x


def thirds_newtype(x: Money) -> Money:
    return x / 3 * 3 - x


def thirds_built(x: int):
    return Decimal(x) / 3 * 3 - x


def thirds_of_constant(x):
    return x / THREE * THREE - x


def thirds_of_default(x, three=Decimal(3)):
    return x / three * three - x


def thirds_through(x: Decimal) -> Decimal:
    return thirds(x)


def unannotated_thirds(x):
    return x / 3 * 3 - x


def fraction_thirds(x: Fraction) -> Fraction:
    return x / 3 * 3 - x


def float_square(x: float) -> float:
    return (x + 1) ** 2 - x ** 2 - 2 * x


def decimal(x: float) -> float:
    return 2 * x


def float_through_a_function_named_decimal(x: float) -> float:
    return decimal(x) - 2 * x


def _derived(fn, law, **kw):
    (p,) = check_conjectures(fn, [claim(law, route="derive")], **kw)
    return p


def _neither_proven_nor_held(p):
    assert p.verdict not in ("proven", "holds"), \
        (p.verdict, p.route, p.sketch, p.note)


@pytest.mark.parametrize("fn", [
    thirds, thirds_text, thirds_text_alias, thirds_optional, thirds_union,
    thirds_annotated, thirds_bounded, thirds_constrained, thirds_newtype,
    thirds_through,
    forms.as_alias, forms.as_named_alias, forms.as_optional_alias,
    forms.as_subclass, unresolved.names_decimal,
    checked.as_checked_alias, checked.as_checked_subclass,
], ids=lambda fn: fn.__name__)
def test_a_claim_over_a_parameter_annotated_decimal_is_not_derived(fn):
    _neither_proven_nor_held(_derived(fn, "f(x) == 0"))


def test_a_claim_over_a_decimal_parameter_in_a_domain_is_not_derived():
    _neither_proven_nor_held(_derived(thirds, "for x in [-10, 10], f(x) == 0"))


@pytest.mark.parametrize("fn", [thirds_built, thirds_of_constant,
                                thirds_of_default],
                         ids=lambda fn: fn.__name__)
def test_a_body_that_reaches_a_decimal_is_not_derived(fn):
    _neither_proven_nor_held(_derived(fn, "for x in [1, 10], f(x) == 0"))


def test_a_domain_of_decimal_values_is_not_derived():
    _neither_proven_nor_held(_derived(
        unannotated_thirds, "f(x) == 0",
        domain={"x": [Decimal(1), Decimal(2), Decimal(7)]}))


def test_the_record_says_why_derive_left_a_decimal_claim_undecided():
    p = _derived(thirds, "f(x) == 0")
    assert "computes in Decimal" in (p.note or ""), (p.verdict, p.note)


def test_a_finite_sweep_of_a_decimal_division_is_not_derived():
    # 1/3 * 3 rounds to 0.9999999999999999999999999999 in the default
    # context, so the sweep reads no exact point
    _neither_proven_nor_held(_derived(thirds_built,
                                      "for x in {1, 2, 4}, f(x) == 0"))


def test_a_fraction_computation_is_still_proven_exactly():
    p = _derived(fraction_thirds, "f(x) == 0")
    assert p.verdict == "proven", (p.verdict, p.route, p.note)


def test_a_float_body_beside_decimal_code_keeps_its_proof():
    p = _derived(float_square, "f(x) == 1")
    assert p.verdict == "proven", (p.verdict, p.route, p.note)


def test_a_float_body_calling_a_function_named_decimal_keeps_its_proof():
    p = _derived(float_through_a_function_named_decimal, "f(x) == 0")
    assert p.verdict == "proven", (p.verdict, p.route, p.note)


def test_an_annotation_naming_what_does_not_resolve_may_be_decimal():
    _neither_proven_nor_held(_derived(unresolved.names_unknown, "f(x) == 1"))


def float_with_decimal_metadata(x: Annotated[float, Decimal]) -> float:
    return (x + 1) ** 2 - x ** 2 - 2 * x


def test_the_metadata_of_an_annotated_float_is_not_its_type():
    p = _derived(float_with_decimal_metadata, "f(x) == 1")
    assert p.verdict == "proven", (p.verdict, p.route, p.note)


def thirds_unannotated_at_run_time(x: Decimal) -> Decimal:
    return x / 3 * 3 - x


thirds_unannotated_at_run_time.__annotations__ = {}


def test_an_annotation_the_source_writes_counts_when_the_function_drops_it():
    _neither_proven_nor_held(_derived(thirds_unannotated_at_run_time,
                                      "f(x) == 0"))


# the readings below are of what the computation reaches, whether or not
# derive's lift reads the same construct

Cfg = type("Cfg", (), {"ctor": Decimal, "scale": 2.0})
spaced = types.SimpleNamespace(ctor=Decimal)
partial_ctor = functools.partial(Decimal)
Context = type("Context", (), {"k": 2.0})
getcontext = 2.0


def via_class_attribute(x):
    return Cfg.ctor(x) / 3 * 3 - x


def via_object_attribute(x):
    return spaced.ctor(x) / 3 * 3 - x


def via_partial(x):
    return partial_ctor(x) / 3 * 3 - x


def via_module_attribute(x):
    return _decimal_helper.root_squared(x) - x


def via_a_module_two_attributes_deep(x):
    return x / holder.consts.SEVENTH * holder.consts.SEVENTH - x


def via_local_import(x):
    from decimal import Decimal as Local
    return Local(x) / 3 * 3 - x


def float_class_attribute(x: float) -> float:
    return x * Cfg.scale - 2 * x


def float_named_context(x: float) -> float:
    return x * Context.k - 2 * x


def float_named_getcontext(x: float) -> float:
    return x * getcontext - 2 * x


def float_named_decimal(x: float) -> float:
    return decimal(x) - 2 * x


@pytest.mark.parametrize("fn", [via_class_attribute, via_object_attribute,
                                via_partial, via_module_attribute,
                                via_a_module_two_attributes_deep,
                                via_local_import],
                         ids=lambda fn: fn.__name__)
def test_a_decimal_reached_through_an_attribute_partial_or_import_is_seen(fn):
    assert computes_in_decimal(fn)


@pytest.mark.parametrize("fn", [float_class_attribute, float_named_context,
                                float_named_getcontext, float_named_decimal,
                                float_square, fraction_thirds],
                         ids=lambda fn: fn.__name__)
def test_a_name_that_only_spells_a_decimal_name_is_not_a_decimal(fn):
    assert not computes_in_decimal(fn)


def _float_chain(depth):
    """A function reaching a float constant through `depth` calls, each
    to a function its module holds by name."""
    source = "".join(f"def g{i}(x):\n    return g{i + 1}(x)\n"
                     for i in range(depth))
    source += f"def g{depth}(x):\n    return x * K\n"
    namespace = {"K": 2.0}
    exec(compile(source, "<float chain>", "exec"), namespace)
    return namespace["g0"]


def test_a_computation_past_the_calls_the_reading_enters_is_assumed_decimal():
    assert not computes_in_decimal(_float_chain(3))
    assert computes_in_decimal(_float_chain(12))


@pytest.mark.parametrize("fn", sidefx.FUNCTIONS, ids=lambda fn: fn.__name__)
def test_reading_a_function_for_decimal_runs_none_of_its_code(fn):
    sidefx.CALLS.clear()
    computes_in_decimal(fn)
    assert sidefx.CALLS == []
