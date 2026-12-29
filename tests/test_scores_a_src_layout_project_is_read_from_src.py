# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A project in the src layout is read without being installed:
`root/src` is on the import path while the measurement reads it, so its
functions are in the population, claimed or not. A top-level module that
fails to import is not dropped silently: the measurement's population
lists it under `could not import`, with the error."""
from mathema import spec
from mathema.scores import measure


def _src_project(tmp_path, name):
    pkg = tmp_path / "src" / name
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(
        "def period(a: float) -> float:\n"
        "    \"\"\"The orbital period at semi-major axis a.\"\"\"\n"
        "    return a ** 1.5\n")
    return str(tmp_path)


def test_a_claimed_key_under_src_resolves(tmp_path, monkeypatch):
    root = _src_project(tmp_path, "orbitlib")
    monkeypatch.setattr(spec, "load_declared",
                        lambda root: {"orbitlib.period": {}})
    monkeypatch.setattr(spec, "load_verified", lambda root: {})
    assert set(measure._population(None, root)) == {"orbitlib.period"}


def test_an_unclaimed_function_under_src_is_in_the_population(tmp_path):
    root = _src_project(tmp_path, "orbitlib_open")
    assert set(measure._population(None, root)) == {"orbitlib_open.period"}


def test_a_module_that_fails_to_import_is_listed_with_its_error(tmp_path):
    (tmp_path / "brokenlib.py").write_text(
        "raise RuntimeError('needs a licence server')\n")
    m = measure.measure(str(tmp_path), ignore_current=True, cache=False)
    failed = m.population.excluded["could not import"]
    assert "brokenlib" in failed
    assert "RuntimeError" in failed["brokenlib"]
    assert "needs a licence server" in failed["brokenlib"]
