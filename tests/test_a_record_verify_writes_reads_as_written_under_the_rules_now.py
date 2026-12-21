# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A record `verify` has just written reads as written under the rules in
force now: the claims fingerprint rebuilt from its rows is the one it
stores. That holds for a claim stamped with a dialect of the grammar (a
language claim is `mathema/language`, a matrix claim `mathema/linalg`),
and for a claim that calls the function by its own name beside a
premise. A record written under an earlier rules number reads as that,
not as claims changed, and the next sweep finds it fresh. A claim that
names its dialect is read under the base grammar too, so a record whose
stored fingerprint took the dialect by name is checked again once, as
a change of rules."""
import importlib
import subprocess
import sys
import textwrap

import pytest
import yaml

from mathema import _rules
from mathema.languages import StringLanguage, register_language, unregister_language

_MOD = '''
def g(x: float) -> float:
    return x + 1.0


def size(s: str) -> int:
    return len(s)


def same(A):
    return A
'''

_LANGUAGE = {"rwpkg.mod.size": {"claims": [
    {"name": "nonneg", "statement": "for s in L[letters], f(s) >= 0"}]}}
_MATRIX = {"rwpkg.mod.same": {"claims": [
    {"name": "keeps_det",
     "statement": "for A in R^(2*2), det(f(A)) == det(A)"}]}}
_OWN_NAME = {"rwpkg.mod.g": {"claims": [
    {"name": "above_two",
     "statement": "for x in [0, 10], assuming x >= 1, g(x) >= 2"}]}}


def _forget():
    for name in [m for m in sys.modules if m == "rwpkg" or m.startswith("rwpkg.")]:
        sys.modules.pop(name, None)
    importlib.invalidate_caches()


@pytest.fixture(autouse=True)
def letters():
    register_language("letters", StringLanguage("letters", char_ok=str.isalpha,
                                                pool="abcXYZ"))
    yield
    unregister_language("letters")


def _project(tmp_path, monkeypatch, claims: dict):
    _forget()
    pkg = tmp_path / "rwpkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "mod.py").write_text(textwrap.dedent(_MOD))
    (tmp_path / "claims").mkdir()
    (tmp_path / "claims" / "r.claims.yaml").write_text(yaml.safe_dump(claims))
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    monkeypatch.syspath_prepend(str(tmp_path))
    return tmp_path


@pytest.fixture
def cleanup():
    yield
    _forget()


def _why(out):
    return {r["key"]: r["why"] for r in out.keys}


def _entry(root, key):
    return yaml.safe_load((root / ".mathema" / "verified"
                           / f"{key}.yaml").read_text())[key]


def _fn(key):
    return getattr(importlib.import_module("rwpkg.mod"), key.rsplit(".", 1)[1])


@pytest.mark.parametrize("which", ["language", "matrix"])
def test_a_dialect_record_reads_as_written_under_the_rules_now(
        tmp_path, monkeypatch, cleanup, which):
    from mathema.spec import recorded_claims, written_under_earlier_rules
    from mathema.verify import verify_project
    if which == "matrix":
        pytest.importorskip("numpy")
    claims, grammar = {"language": (_LANGUAGE, "mathema/language"),
                       "matrix": (_MATRIX, "mathema/linalg")}[which]
    root = _project(tmp_path, monkeypatch, claims)
    (key,) = claims
    out = verify_project(root=str(root))
    assert _why(out)[key] != "internal-error", out.problems
    entry = _entry(root, key)
    assert [c.get("grammar") for c in recorded_claims(entry)] == [grammar]
    assert not written_under_earlier_rules(entry, _fn(key))


@pytest.mark.parametrize("which", ["language", "matrix"])
def test_a_dialect_record_from_an_earlier_rules_number_reads_as_that(
        tmp_path, monkeypatch, cleanup, which):
    from mathema.verify import verify_project
    if which == "matrix":
        pytest.importorskip("numpy")
    claims = {"language": _LANGUAGE, "matrix": _MATRIX}[which]
    root = _project(tmp_path, monkeypatch, claims)
    with monkeypatch.context() as m:
        m.setattr(_rules, "REASONING_VERSION", 0)
        verify_project(root=str(root))
    out = verify_project(root=str(root))
    assert set(_why(out).values()) == {"mathema's claim rules changed"}, _why(out)
    again = verify_project(root=str(root))
    assert set(_why(again).values()) == {"fresh"}, _why(again)


def test_an_own_name_claim_with_a_premise_is_written_and_reads_current(
        tmp_path, monkeypatch, cleanup):
    from mathema.spec import written_under_earlier_rules
    from mathema.verify import verify_project
    root = _project(tmp_path, monkeypatch, _OWN_NAME)
    out = verify_project(root=str(root))
    assert _why(out) == {"rwpkg.mod.g": "no baseline record"}, (_why(out),
                                                               out.problems)
    rows = {r["name"]: r for r in _entry(root, "rwpkg.mod.g")["claims"]}
    assert rows["above_two"]["verdict"] == "proven", rows["above_two"]
    assert not written_under_earlier_rules(_entry(root, "rwpkg.mod.g"),
                                           _fn("rwpkg.mod.g"))
    again = verify_project(root=str(root))
    assert _why(again) == {"rwpkg.mod.g": "fresh"}, _why(again)


def test_a_record_naming_its_dialect_by_name_is_checked_again_once(
        tmp_path, monkeypatch, cleanup):
    from mathema import spec
    from mathema.verify import verify_project
    named = {"rwpkg.mod.size": {"claims": [
        {**_LANGUAGE["rwpkg.mod.size"]["claims"][0],
         "grammar": "mathema/language"}]}}
    root = _project(tmp_path, monkeypatch, named)
    with monkeypatch.context() as m:
        m.setattr(spec, "_identity_grammar", lambda grammar: grammar)
        verify_project(root=str(root))
    out = verify_project(root=str(root))
    assert _why(out) == {"rwpkg.mod.size": "mathema's claim rules changed"}, \
        _why(out)
    again = verify_project(root=str(root))
    assert _why(again) == {"rwpkg.mod.size": "fresh"}, _why(again)
