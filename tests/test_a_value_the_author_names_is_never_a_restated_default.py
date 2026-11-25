# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A missing value the author writes in braces beside an interval or a
named type (`[0, 3] | {None}`, `Z | {None}`) is named, even where the
parameter's annotation admits it anyway. A type clause or a bare word
after a named type (`[0, 3] : int|absent`, `Z|absent`) that admits
exactly what the annotation admits names nothing: it is the default,
restated. Beside `y: Optional[int]`, `[0, 3] | {None}` is a different
claim from `[0, 3]`, with its own canonical text and fingerprint, and
`Z | {None}` is judged at None on every route."""
import importlib
import subprocess
import sys
import textwrap
from typing import Optional

import pytest
import yaml

from mathema.conjecture import check_conjectures, claim
from mathema.domain import ABSENT, named_missing
from mathema.spec import canonical_claim_text, claims_fingerprint
from mathema.sync import _completed
from mathema.types import missing_policy_from_signature


def sq(y: Optional[int]) -> int:
    if y is None:
        return -1
    return y * y


def _law(domain: str) -> str:
    return f"for y in {domain}, f(y) >= 0"


def _fingerprint(domain: str) -> str:
    return claims_fingerprint([{"name": "c", "statement": _law(domain)}], fn=sq)


def _canonical(domain: str) -> str:
    return canonical_claim_text(_completed(claim(_law(domain)), sq))


def _named(domain: str) -> tuple:
    (bound,) = claim(_law(domain)).domain.values()
    return named_missing(bound, missing_policy_from_signature(sq)["y"])


def _route(route):
    return {"route": route} if route else {}


@pytest.mark.parametrize("domain", ["[0, 3] | {None}", "Z | {None}", "N | {None}",
                                    "R | {None}", "{0, 1, None}", "[0, 3]|None"])
def test_a_value_written_beside_the_values_is_named(domain):
    assert _named(domain) == (ABSENT,), domain


@pytest.mark.parametrize("domain", ["[0, 3]", "Z", "Z|absent", "[0, 3] : int|absent"])
def test_the_default_restated_names_nothing(domain):
    assert _named(domain) == (), domain


@pytest.mark.parametrize("named, plain", [("[0, 3] | {None}", "[0, 3]"),
                                          ("Z | {None}", "Z"),
                                          ("Z | {None}", "Z|absent")])
def test_the_named_claim_has_its_own_fingerprint(named, plain):
    assert _fingerprint(named) != _fingerprint(plain)
    assert _canonical(named) != _canonical(plain)


@pytest.mark.parametrize("domain", ["[0, 3] | {None}", "Z | {None}", "R | {None}"])
def test_the_canonical_text_reads_back_naming_the_value(domain):
    text = _canonical(domain)
    assert canonical_claim_text(_completed(claim(text), sq)) == text
    (bound,) = claim(text).domain.values()
    assert named_missing(bound, missing_policy_from_signature(sq)["y"]) == (ABSENT,), text
    assert _fingerprint(domain) == claims_fingerprint(
        [{"name": "c", "statement": text}], fn=sq)


@pytest.mark.parametrize("route", [None, "probe"])
@pytest.mark.parametrize("domain", ["Z | {None}", "N | {None}"])
def test_a_named_none_beside_an_integer_type_is_judged(domain, route):
    (row,) = check_conjectures(sq, [claim(_law(domain), **_route(route))])
    assert row.verdict == "falsified", (row.verdict, row.route, row.note)
    assert row.counterexample == "y = None", row.counterexample


_MOD = '''
from typing import Optional


def sq(y: Optional[int]) -> int:
    """y squared, -1 where y is not there."""
    if y is None:
        return -1
    return y * y
'''
KEY = "rdpkg.mod.sq"


def _forget():
    for name in [m for m in sys.modules if m == "rdpkg" or m.startswith("rdpkg.")]:
        sys.modules.pop(name, None)
    importlib.invalidate_caches()


def _write(root, statement):
    (root / "claims" / "r.claims.yaml").write_text(yaml.safe_dump(
        {KEY: {"claims": [{"name": "non_negative", "statement": statement}]}}))


@pytest.fixture
def project(tmp_path, monkeypatch):
    _forget()
    pkg = tmp_path / "rdpkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "mod.py").write_text(textwrap.dedent(_MOD))
    (tmp_path / "claims").mkdir()
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    monkeypatch.syspath_prepend(str(tmp_path))
    yield tmp_path
    _forget()


def test_naming_none_after_a_plain_record_is_not_unchanged(project):
    from mathema.verify import verify_project
    _write(project, "for y in [0, 3], f(y) >= 0")
    first = verify_project(root=str(project))
    assert not first.problems, first.problems
    _write(project, "for y in [0, 3] | {None}, f(y) >= 0")
    out = verify_project(root=str(project))
    assert any(KEY in p and "re-authored" in p for p in out.problems), out.lines
    assert not any("unchanged since the last run" in ln and "1 unchanged" in ln
                   for ln in out.lines), out.lines
