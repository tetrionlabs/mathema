# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A float read as the exact number it holds is read the same whatever
mpmath's working precision is: the exact value of a function's
mathematics at float arguments, the exact difference of two sides at a
float point, the condition number and the correct-rounding verdict taken
from them, and, where numpy is installed, a matrix's spectral norm and
condition number. Each
reading is taken in a child process at mpmath's own precision and again
in one where the precision was lowered by hand first."""
import json
import os
import subprocess
import sys
from fractions import Fraction

import pytest

_READINGS = r"""
import json, sys
import mpmath, sympy
if sys.argv[1] != "default":
    mpmath.mp.prec = int(sys.argv[1])
from mathema import _conditioning, _linalg_eval, f
from mathema.analysis import effective_facts
from mathema.symbolic import _proof_support


def double(x):
    return 2 * x


def reciprocal(x):
    return 1 / x


def scaled(x):
    return 10 ** 308 * (1 + 10 * x)


x = sympy.Symbol("x")
matrix = [[1.0, 2.0], [3.0, 4.1]]
out = dict(
    exact_value=[str(f.exact_value(fn, v)) for fn, v in (
        (double, -8.767334983247743), (reciprocal, -0.8767334983247743),
        (scaled, 0.06163325083761284))],
    value_at=repr(_proof_support._value_at(10 * x - 1, {x: 0.1})),
    kappa=repr(_conditioning._kappa_derivative(
        scaled, effective_facts(scaled), {"x": -0.1 + 1e-9})),
    rounded=[_conditioning.f_correctly_rounded(fn, effective_facts(fn), [(fn(v), {"x": v})])
             for fn, v in ((double, 0.1), (reciprocal, 0.3))],
    nonfinite=[repr(_conditioning._kappa_derivative(
        reciprocal, effective_facts(reciprocal), {"x": v}))
        for v in (float("inf"), float("-inf"), float("nan"))])
try:
    import numpy
except ImportError:
    numpy = None
if numpy is not None:
    out.update(
        norm=[repr(_linalg_eval._norm(matrix, 2)), repr(_linalg_eval._norm(matrix, -2))],
        cond=repr(_linalg_eval._cond(matrix)))
print("END", json.dumps(out))
"""


def _readings(tmp_path, precision):
    """The readings a child process took with mpmath's working precision
    left alone ("default") or set to `precision` bits beforehand."""
    script = tmp_path / "readings.py"
    script.write_text(_READINGS)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    done = subprocess.run([sys.executable, str(script), str(precision)], capture_output=True,
                          text=True, timeout=300, env={**os.environ, "PYTHONPATH": root})
    assert done.returncode == 0, done.stdout + done.stderr
    return json.loads(done.stdout.split("END", 1)[1])


@pytest.fixture(scope="module")
def at_default(tmp_path_factory):
    return _readings(tmp_path_factory.mktemp("default"), "default")


@pytest.mark.parametrize("precision", [13, 30])
def test_every_exact_reading_is_the_same_with_the_working_precision_lowered(
        tmp_path, at_default, precision):
    assert _readings(tmp_path, precision) == at_default


def test_the_exact_value_is_the_value_of_the_float_it_was_given(at_default):
    exact = 2 * Fraction(-8.767334983247743)
    read = Fraction(at_default["exact_value"][0])
    assert abs(read - exact) < Fraction(1, 10 ** 38)
    assert at_default["rounded"] == [True, True]


def test_an_infinite_or_nan_float_is_read_without_error(at_default):
    """An infinity or a nan has no integer ratio: the condition number at
    such a point is read as before, the same at every precision."""
    assert len(at_default["nonfinite"]) == 3
