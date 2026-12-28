# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A number given as text is built by sympy only when its size is
bounded before it is built: the exponents a power is raised through
multiply, so `((10**999)**999)**999` is as large as one power with the
product of its exponents, and `gamma` is the factorial one place along,
so its argument is capped as the factorial's is. An exponent sympy
itself writes as a constant expression (`2**pi`, `2**(sqrt(2)/2)`) is
read where its value is a number of bounded size."""
import math

import pytest
import sympy

from mathema._number_text import number_text_problem, read_number


@pytest.mark.parametrize("text", [
    "((10**999)**999)**999",
    "(10**999)**999",
    "(-(10**999))**999",
    "sqrt(10**999)**999",
    "gamma(10**8)",
    "gamma(factorial(20))",
    "gamma(1001)",
    "2**(2**(2**10))",
    "2**(10**4)",
    "2**x",
])
def test_a_number_too_large_to_build_is_not_read(text):
    assert number_text_problem(text) is not None


@pytest.mark.parametrize("text, value", [
    ("2**pi", 2 ** math.pi),
    ("2**(sqrt(2)/2)", 2 ** (math.sqrt(2) / 2)),
    ("sqrt(2)**sqrt(2)", math.sqrt(2) ** math.sqrt(2)),
    ("gamma(5)", 24.0),
    ("gamma(1/3)", math.gamma(1 / 3)),
    ("(2**10)**100", 2.0 ** 1000),
    ("2**(10**3)", 2.0 ** 1000),
])
def test_a_bounded_number_sympy_writes_is_read(text, value):
    assert number_text_problem(text) is None, number_text_problem(text)
    assert float(read_number(text)) == pytest.approx(value, rel=1e-12)


def test_the_printed_spelling_of_a_power_reads_back():
    for number in (2 ** sympy.pi, 2 ** (sympy.sqrt(2) / 2)):
        assert number_text_problem(str(number)) is None, str(number)
        assert read_number(str(number)) == number


@pytest.mark.parametrize("text", [
    "Float(pi, 1e8)",
    "sqrt(Float(2, 5e7))",
    "Integer(2, 10)",
    "CRootOf(x**999 - x - 1, 0)",
    "RootOf(x**51 - 1, 0)",
    "sin(factorial(1000)**1000)",
    "sin(10**999)",
    "exp(1e16)",
])
def test_an_argument_too_large_to_build_is_not_read(text):
    assert number_text_problem(text) is not None


@pytest.mark.parametrize("text", [
    "2**-1074", "Float(1.5)", "Integer(7)", "CRootOf(x**5 - x - 1, 0)",
    "asin(1/2)", "root(8, 3)", "erf(1/2)", "Max(1, 2)", "sin(1000)",
])
def test_a_bounded_argument_is_read(text):
    assert number_text_problem(text) is None, number_text_problem(text)
    read_number(text)


@pytest.mark.parametrize("text", [
    "CRootOf(x**25*x**26 - 1, 0)",
    "CRootOf((x**5 + 1)*(x**25)*(x**25) - 1, 0)",
    "sin(y**(10**3))",
    "sin(exp(y))",
    "sin(sec(y))",
])
def test_a_degree_by_expansion_and_an_unestimated_power_are_not_read(text):
    assert number_text_problem(text) is not None


def test_cot_is_estimated():
    assert number_text_problem("cot(1/2)") is None
    assert number_text_problem("sin(cot(1e-300))") is not None


@pytest.mark.parametrize("text", [
    "sin(1/erfc(10000000))",
    "floor(1/erfc(10000000))",
    "cos(1/erfc(100000))",
    "sin(atan2(1, 1e-300)/erfc(1000000))",
])
def test_a_division_by_a_number_with_no_estimate_is_not_read(text):
    assert number_text_problem(text) is not None
