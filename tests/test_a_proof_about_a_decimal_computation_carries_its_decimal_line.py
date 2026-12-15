# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A claim about a computation in `Decimal` reads on two lines, as a
claim about a float computation does. The mathematics line is the claim
in exact arithmetic, where `x / 3 * 3 - x == 0` is true and derive
proves it. The `[decimal]` computation line runs the real code with
`Decimal` arguments, where `x / 3 * 3 - x` is -1E-28 at `Decimal(1)` in
the default context, and is falsified there with a `Decimal` witness: a
`Decimal` operation that rounds counts against the computation line. A
computation is in `Decimal` however its annotation names the type and
whatever the body reaches it through; a name is judged by the object it
stands for, so a float computation whose names merely spell a decimal
name has no `[decimal]` line, and neither does a `Fraction` one, which
computes exactly."""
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


def _lines(fn, law, route="best", **kw):
    """The claim's rows by name: the mathematics line under the claim's
    own name, each computation line under `<name>[...]`."""
    rows = check_conjectures(fn, [claim(law, route=route)],
                             float_companions=True, **kw)
    return {r.name: r for r in rows}


def _main(rows):
    return next(r for name, r in rows.items() if "[" not in name)


def _decimal_line(rows):
    return next((r for name, r in rows.items() if name.endswith("[decimal]")),
                None)


def _float_line(rows):
    return next((r for name, r in rows.items() if name.endswith("[float]")),
                None)


def _proven_with_a_falsified_decimal_line(rows):
    main, line = _main(rows), _decimal_line(rows)
    assert main.verdict == "proven", (main.verdict, main.route, main.note)
    assert line is not None, sorted(rows)
    assert line.verdict == "falsified", (line.verdict, line.note)
    assert "Decimal(" in (line.counterexample or ""), line.counterexample


def _no_proof_without_a_failing_decimal_line(rows):
    """Neither a proof nor a hold of the main row stands without a
    computation line that falsifies it."""
    main, line = _main(rows), _decimal_line(rows)
    if main.verdict in ("proven", "holds"):
        assert line is not None and line.verdict == "falsified", \
            (main.verdict, main.route, line and line.verdict, main.note)


@pytest.mark.parametrize("fn", [
    thirds, thirds_text, thirds_text_alias, thirds_optional, thirds_union,
    thirds_annotated, thirds_bounded, thirds_constrained, thirds_newtype,
    thirds_through,
    forms.as_alias, forms.as_named_alias, forms.as_optional_alias,
    forms.as_subclass, unresolved.names_decimal,
    checked.as_checked_alias, checked.as_checked_subclass,
], ids=lambda fn: fn.__name__)
def test_a_parameter_annotated_decimal_gets_a_falsified_decimal_line(fn):
    _proven_with_a_falsified_decimal_line(_lines(fn, "f(x) == 0"))


def test_the_headline_claim_is_proven_and_its_decimal_line_falsified_at_one():
    rows = _lines(thirds, "f(x) == 0")
    _proven_with_a_falsified_decimal_line(rows)
    assert _decimal_line(rows).counterexample == "x = Decimal('1')"


def test_an_interval_claim_is_falsified_on_its_line_at_a_decimal_inside_it():
    rows = _lines(thirds, "for x in [0, 1], f(x) == 0")
    _proven_with_a_falsified_decimal_line(rows)
    text = _decimal_line(rows).counterexample
    assert text.startswith("x = Decimal('") and text.endswith("')"), text
    witness = Decimal(text[len("x = Decimal('"):-2])
    assert witness.is_finite() and 0 <= witness <= 1, witness


def test_the_derive_route_keeps_its_proof_beside_the_decimal_line():
    _proven_with_a_falsified_decimal_line(
        _lines(thirds, "f(x) == 0", route="derive"))


@pytest.mark.parametrize("fn", [thirds_built, thirds_of_constant,
                                thirds_of_default],
                         ids=lambda fn: fn.__name__)
def test_a_body_that_reaches_a_decimal_has_no_proof_without_its_line(fn):
    _no_proof_without_a_failing_decimal_line(
        _lines(fn, "for x in [1, 10], f(x) == 0"))


def test_a_domain_of_decimal_values_gets_a_falsified_decimal_line():
    rows = _lines(unannotated_thirds, "f(x) == 0",
                  domain={"x": [Decimal(1), Decimal(2), Decimal(7)]})
    _no_proof_without_a_failing_decimal_line(rows)
    line = _decimal_line(rows)
    assert line is not None and line.verdict == "falsified", \
        (sorted(rows), line and line.verdict)


def test_the_proof_names_its_decimal_line():
    rows = _lines(thirds, "f(x) == 0")
    assert (_main(rows).meta or {}).get("mathema.decimal_companion") \
        == "f_x_eq_0[decimal]", _main(rows).meta


def exact_in_decimal(x: Decimal) -> Decimal:
    return x + x - 2 * x


def test_a_decimal_computation_that_agrees_holds_on_its_decimal_line():
    rows = _lines(exact_in_decimal, "f(x) == 0")
    assert _main(rows).verdict == "proven"
    line = _decimal_line(rows)
    assert line is not None and line.verdict == "holds", \
        (line and line.verdict, line and line.note)


def test_a_finite_sweep_of_a_decimal_division_is_not_proven():
    # 1/3 * 3 rounds to 0.9999999999999999999999999999 in the default
    # context, so the sweep reads no exact point
    main = _main(_lines(thirds_built, "for x in {1, 2, 4}, f(x) == 0",
                        route="derive"))
    assert main.verdict not in ("proven", "holds"), (main.verdict, main.note)


def test_a_fraction_computation_has_no_decimal_line():
    rows = _lines(fraction_thirds, "f(x) == 0")
    assert _main(rows).verdict == "proven"
    assert _decimal_line(rows) is None, sorted(rows)


def test_a_float_body_beside_decimal_code_keeps_its_float_line_only():
    rows = _lines(float_square, "f(x) == 1")
    assert _main(rows).verdict == "proven"
    assert _float_line(rows) is not None, sorted(rows)
    assert _decimal_line(rows) is None, sorted(rows)


def test_a_float_body_calling_a_function_named_decimal_has_no_decimal_line():
    rows = _lines(float_through_a_function_named_decimal, "f(x) == 0")
    assert _main(rows).verdict == "proven"
    assert _decimal_line(rows) is None, sorted(rows)


def test_an_annotation_naming_what_does_not_resolve_gets_a_decimal_line():
    # (x + 1) ** 2 rounds to 28 digits at x = 1E+2000, where the
    # computed value is -2E+2000, not 1
    rows = _lines(unresolved.names_unknown, "f(x) == 1")
    line = _decimal_line(rows)
    assert line is not None and line.verdict == "falsified", \
        (sorted(rows), line and line.verdict)
    assert "Decimal(" in (line.counterexample or ""), line.counterexample


def float_with_decimal_metadata(x: Annotated[float, Decimal]) -> float:
    return (x + 1) ** 2 - x ** 2 - 2 * x


def test_the_metadata_of_an_annotated_float_is_not_its_type():
    rows = _lines(float_with_decimal_metadata, "f(x) == 1")
    assert _main(rows).verdict == "proven"
    assert _decimal_line(rows) is None, sorted(rows)


def thirds_unannotated_at_run_time(x: Decimal) -> Decimal:
    return x / 3 * 3 - x


thirds_unannotated_at_run_time.__annotations__ = {}


def test_an_annotation_the_source_writes_counts_when_the_function_drops_it():
    _proven_with_a_falsified_decimal_line(
        _lines(thirds_unannotated_at_run_time, "f(x) == 0"))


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


# a computation in Decimal with no parameter annotated Decimal

def scale(y: Decimal):
    return y / 2 ** 61 * 2 ** 61


def through_a_decimal_helper(x):
    return scale(x) - x


def returns_a_decimal(x) -> Decimal:
    return x / 3 * 3 - x


@pytest.mark.parametrize("fn", [through_a_decimal_helper, returns_a_decimal],
                         ids=lambda fn: fn.__name__)
def test_an_unannotated_parameter_of_a_decimal_computation_is_passed_a_decimal(fn):
    rows = _lines(fn, "f(x) == 0")
    _proven_with_a_falsified_decimal_line(rows)
    line = _decimal_line(rows)
    assert "x passed a Decimal" in (line.note or ""), line.note


def float_typed_with_a_decimal_result(x: float) -> Decimal:
    return x * 2 - x - x


def test_a_decimal_computation_no_parameter_of_can_take_a_decimal_has_no_line():
    rows = _lines(float_typed_with_a_decimal_result, "f(x) == 0")
    main = _main(rows)
    assert main.verdict == "proven", (main.verdict, main.note)
    assert _decimal_line(rows) is None, sorted(rows)
    said = (main.meta or {}).get("mathema.decimal_companion", "")
    assert said.startswith("none ("), main.meta


def test_no_decimal_line_says_a_parameter_was_passed_a_decimal_it_was_not():
    rows = _lines(thirds, "f(x) == 0")
    assert "each Decimal parameter" not in (_decimal_line(rows).note or "")


# witnesses inside interval ends written as decimals

def plus_one_minus_one(x: Decimal):
    return (x + 1) - 1 - x


@pytest.mark.parametrize("fn, law, lo, hi", [
    (thirds, "for x in [0, 0.1], f(x) == 0", "0", "0.1"),
    (plus_one_minus_one, "for x in [0, 1e-30], f(x) == 0", "0", "1E-30"),
], ids=["a tenth", "1e-30"])
def test_the_witness_lies_within_the_ends_as_written(fn, law, lo, hi):
    rows = _lines(fn, law)
    _proven_with_a_falsified_decimal_line(rows)
    text = _decimal_line(rows).counterexample
    witness = Decimal(text[len("x = Decimal('"):-2])
    assert Decimal(lo) <= witness <= Decimal(hi), witness


# where derive cannot read the body, the probe row is the computation

def built_inside(x):
    d = Decimal(x)
    return d / 3 * 3 - d


def test_a_rounded_draw_counts_against_a_decimal_computation_on_the_probe():
    main = _main(_lines(built_inside, "for x in [0, 1], f(x) == 0"))
    assert main.verdict == "falsified", (main.verdict, main.route, main.note)
    assert main.counterexample, main
