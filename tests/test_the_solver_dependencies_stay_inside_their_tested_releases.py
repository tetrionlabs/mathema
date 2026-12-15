# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""sympy and z3-solver are admitted only at the releases the test suite
and the verdict families have been run on: sympy 1.12 to 1.14, and
z3-solver 4.12 to 5.4 through the `smt` extra. A later release is
admitted by raising the bound here and in `pyproject.toml` together."""
import pathlib

try:
    import tomllib
except ModuleNotFoundError:      # Python 3.10 predates tomllib
    import tomli as tomllib

import pytest
from packaging.requirements import Requirement

_ROOT = pathlib.Path(__file__).resolve().parent.parent

# (where the requirement is stated, package, admitted, excluded)
_BOUNDS = [
    ("dependencies", "sympy", ["1.12", "1.13.3", "1.14.0"],
     ["1.11.1", "1.15.0", "2.0"]),
    ("smt", "z3-solver", ["4.12.1.0", "5.4.1.0", "5.4.2.0"],
     ["4.11.2.0", "5.5.0.0", "6.0.0.0"]),
]


def _requirement(section: str, package: str) -> Requirement:
    with open(_ROOT / "pyproject.toml", "rb") as fh:
        project = tomllib.load(fh)["project"]
    specs = (project["dependencies"] if section == "dependencies"
             else project["optional-dependencies"][section])
    found = [Requirement(s) for s in specs
             if Requirement(s).name == package]
    assert len(found) == 1, (section, package, specs)
    return found[0]


@pytest.mark.parametrize("section, package, admitted, excluded", _BOUNDS)
def test_a_solver_dependency_admits_only_its_tested_releases(
        section, package, admitted, excluded):
    specifier = _requirement(section, package).specifier
    for version in admitted:
        assert specifier.contains(version), (package, version, specifier)
    for version in excluded:
        assert not specifier.contains(version), (package, version, specifier)
