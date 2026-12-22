# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""sympy and z3-solver are each admitted at exactly one release, the one
the test suite and the verdict families are run on: sympy 1.13.3, and
z3-solver 5.5.0.0 through the `smt` extra. Every other release, earlier
or later, is excluded. A new release is admitted by changing the pin
here and in `pyproject.toml` together."""
import pathlib

try:
    import tomllib
except ModuleNotFoundError:      # Python 3.10 predates tomllib
    import tomli as tomllib

import pytest
from packaging.requirements import Requirement

_ROOT = pathlib.Path(__file__).resolve().parent.parent

# (where the requirement is stated, package, the one admitted release,
#  excluded releases)
_PINS = [
    ("dependencies", "sympy", "1.13.3",
     ["1.12", "1.13.2", "1.14.0", "1.15.0"]),
    ("smt", "z3-solver", "5.5.0.0",
     ["5.4.1.0", "5.4.2.0", "5.5.1.0", "6.0.0.0"]),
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


@pytest.mark.parametrize("section, package, pinned, excluded", _PINS)
def test_a_solver_dependency_admits_only_its_pinned_release(
        section, package, pinned, excluded):
    specifier = _requirement(section, package).specifier
    assert specifier.contains(pinned), (package, pinned, specifier)
    for version in excluded:
        assert not specifier.contains(version), (package, version, specifier)
