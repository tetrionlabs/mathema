# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The distribution metadata is part of the product.

A wheel's metadata is the first thing anyone sees on PyPI and the last
thing anyone checks, which is how a literal `TODO(human)` placeholder
reached built metadata and stayed there. These tests read
`pyproject.toml` directly, so they fail in the working tree rather
than after a publish.
"""
import pathlib

try:
    import tomllib
except ModuleNotFoundError:      # Python 3.10 predates tomllib
    import tomli as tomllib

import mathema

_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _pyproject() -> dict:
    with open(_ROOT / "pyproject.toml", "rb") as fh:
        return tomllib.load(fh)


def test_the_package_ships_its_typing_marker():
    """PEP 561: without this file a type checker ignores every
    annotation in the installed package and resolves imported names to
    Any, however carefully the source is typed."""
    assert (_ROOT / "mathema" / "py.typed").is_file()
    data = _pyproject()["tool"]["setuptools"]["package-data"]
    assert "py.typed" in data.get("mathema", [])


def test_no_project_url_is_a_placeholder():
    urls = _pyproject()["project"].get("urls", {})
    assert urls, "the project declares no URLs at all"
    for name, value in urls.items():
        assert "TODO" not in value, f"{name} is still a placeholder: {value}"
        assert value.startswith("https://"), f"{name} is not an https URL"


def test_the_declared_python_range_is_covered_by_classifiers():
    project = _pyproject()["project"]
    classifiers = project.get("classifiers", [])
    assert classifiers, "no classifiers: PyPI cannot categorise the project"
    versions = {c.rsplit(" :: ", 1)[1] for c in classifiers
                if c.startswith("Programming Language :: Python :: ")
                and c.rsplit(" :: ", 1)[1][0].isdigit()}
    # every version the CI matrix tests must be advertised
    assert {"3.10", "3.11", "3.12", "3.13"} <= versions, versions
    assert "Typing :: Typed" in classifiers


def test_the_version_is_single_sourced_from_the_package():
    project = _pyproject()["project"]
    assert "version" in project.get("dynamic", []), \
        "a literal version in pyproject can drift from mathema.__version__"
    attr = _pyproject()["tool"]["setuptools"]["dynamic"]["version"]["attr"]
    assert attr == "mathema.__version__"
    assert mathema.__version__


def test_the_development_version_is_a_pre_release_below_0_7():
    """The development line carries a PEP 440 pre-release of 0.7: an
    installer resolving `mathema<0.7` never selects it, and it sorts
    above every 0.6 release."""
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    version = Version(mathema.__version__)
    assert str(version) == mathema.__version__
    assert version.is_prerelease
    assert version.release[:2] == (0, 7)
    assert not SpecifierSet("<0.7").contains(version, prereleases=True)
    assert version > Version("0.6.6.7")


def test_repo_tooling_stays_out_of_the_distribution():
    """`_devtools` shells out to `git ls-files`; it is meaningless in
    an installed wheel."""
    find = _pyproject()["tool"]["setuptools"]["packages"]["find"]
    assert any("_devtools" in pattern for pattern in find.get("exclude", []))


def test_every_bundled_compendium_file_is_declared_package_data():
    """Each `mathema/compendium/**/*.yaml` file matches a declared
    package-data pattern, expanded the way setuptools expands it
    (`glob` relative to the package directory, recursive), so the
    wheel carries every bundled compendium file."""
    import glob
    import os
    pkg_dir = str(_ROOT / "mathema" / "compendium")
    patterns = _pyproject()["tool"]["setuptools"]["package-data"].get(
        "mathema.compendium", [])
    declared: set = set()
    for pattern in patterns:
        declared.update(
            os.path.normpath(p) for p in glob.glob(
                os.path.join(glob.escape(pkg_dir), pattern), recursive=True))
    bundled = {os.path.normpath(p) for p in glob.glob(
        os.path.join(glob.escape(pkg_dir), "**", "*.yaml"), recursive=True)}
    assert bundled, "no bundled compendium files found"
    missing = sorted(os.path.relpath(p, pkg_dir) for p in bundled - declared)
    assert not missing, f"not shipped in the wheel: {missing}"
