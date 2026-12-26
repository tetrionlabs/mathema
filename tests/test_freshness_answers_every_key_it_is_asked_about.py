# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The freshness reader answers for every key it is asked about.

A key that is not a claimed key under the root (a misspelt key, or a
name a package re-exports a claimed function under) is in the answer as
not claimed, so a reader of the answer never takes a missing key for a
current one. A single string passed as the keys is refused: it would
otherwise be read as one key per character.
"""
import shutil
import sys
import textwrap

import pytest

import mathema.compendium as comp
from mathema._freshness import CURRENT, NOT_CLAIMED, UNRESOLVABLE, read_freshness


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text))
    shutil.rmtree(path.parent / "__pycache__", ignore_errors=True)


def _forget():
    for name in [m for m in sys.modules if m.split(".")[0] == "askedpkg"]:
        del sys.modules[name]
    comp.uninstall()


@pytest.fixture
def project(tmp_path, monkeypatch):
    _write(tmp_path / "askedpkg" / "__init__.py", """
        from .mod import f
    """)
    _write(tmp_path / "askedpkg" / "mod.py", """
        def f(x: float) -> float:
            return x
    """)
    _write(tmp_path / "claims" / "askedpkg.claims.yaml", """
        askedpkg.mod.f:
          claims:
            - name: identity
              statement: 'for x in [0, 5], f(x) = x'
    """)
    monkeypatch.syspath_prepend(str(tmp_path))
    _forget()
    yield tmp_path
    _forget()


def test_a_misspelt_key_and_a_re_exported_name_are_answered_not_claimed(project):
    asked = ["askedpkg.mod.f", "askedpkg.mod.g", "askedpkg.f"]
    found = read_freshness(str(project), asked)
    assert set(found) == set(asked)
    assert found["askedpkg.mod.f"].state not in (NOT_CLAIMED, UNRESOLVABLE)
    for key in ("askedpkg.mod.g", "askedpkg.f"):
        assert found[key].key == key
        assert found[key].state == NOT_CLAIMED == "not claimed"
        assert found[key].state != CURRENT
        assert found[key].detail


def test_the_detail_says_whether_an_unknown_key_names_a_live_function(project):
    found = read_freshness(str(project), ["askedpkg.mod.g", "askedpkg.f"])
    assert "no live function" in found["askedpkg.mod.g"].detail
    assert "no live function" not in found["askedpkg.f"].detail


def test_reading_every_key_returns_only_the_claimed_keys(project):
    assert set(read_freshness(str(project))) == {"askedpkg.mod.f"}


@pytest.mark.parametrize("keys", ["askedpkg.mod.f", b"askedpkg.mod.f"])
def test_a_single_string_for_the_keys_is_refused(project, keys):
    with pytest.raises(TypeError):
        read_freshness(str(project), keys)
