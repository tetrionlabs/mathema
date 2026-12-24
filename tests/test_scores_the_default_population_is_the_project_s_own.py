# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The default population of a measurement.

With no targets, the population is every function defined under the
project root, claimed or not: a key the stores hold whose function is
defined outside the root, such as a record of `math.exp`, is not scored.
"""
import pytest
from mathema import spec
from mathema.scores import measure


@pytest.fixture
def project(tmp_path, monkeypatch):
    pkg = tmp_path / "shoplib"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "prices.py").write_text(
        "def with_vat(net: float) -> float:\n"
        "    \"\"\"The net price with 20% added.\"\"\"\n"
        "    return net * 1.2\n\n\n"
        "def rounded(x: float) -> float:\n"
        "    \"\"\"x to two places.\"\"\"\n"
        "    return round(x, 2)\n")
    keys = {"shoplib.prices.with_vat": {}, "math.exp": {}}
    monkeypatch.setattr(spec, "load_declared", lambda root: dict(keys))
    monkeypatch.setattr(spec, "load_verified", lambda root: {})
    return str(tmp_path)


def test_a_library_key_in_the_stores_is_not_in_the_population(project):
    assert "math.exp" not in measure._population(None, project)


def test_every_function_under_the_root_is_in_the_population(project):
    assert set(measure._population(None, project)) == {
        "shoplib.prices.with_vat", "shoplib.prices.rounded"}
