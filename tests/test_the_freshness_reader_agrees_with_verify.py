# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The freshness reader reads a key as `mathema verify` then treats it.

For each way a record stops being current, the reader is asked first,
then verify runs on the same project: a key verify checks again is not
read as current, its `why` is the one verify gives, and its triggers
are the ones verify writes into the record. The ways covered: a
definition row of a library function the key calls, whose verdict
verify writes first; a library version; a library default; a lock;
mathema's claim rules; a stored text that does not read; a record from
an earlier form scheme. A run forced with `all` or naming its keys
checks current keys again, and the reader, which has no such run,
still reads them current.
Reading leaves the installed compendium and the defining-key cache as
they were.
"""
import shutil
import sys
import textwrap

import pytest
import yaml

import mathema.compendium as comp
from mathema._freshness import read_freshness
from mathema.verify import verify_project


def _write(path, text):
    """Write `text` to `path`, leaving no compiled copy of the module
    beside it to be imported in its place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text))
    shutil.rmtree(path.parent / "__pycache__", ignore_errors=True)


def _forget():
    for name in [m for m in sys.modules
                 if m.split(".")[0] in ("extlib", "rfpkg")]:
        del sys.modules[name]
    comp.uninstall()


@pytest.fixture
def extlib_version(monkeypatch):
    """The installed version of `extlib`, read through a dict a test
    can change."""
    version = {"extlib": "1.0"}
    real = comp._installed_version
    monkeypatch.setattr(
        comp, "_installed_version",
        lambda lib, aliases=(): version.get(lib) or real(lib, aliases))
    _forget()
    yield version
    _forget()


def read(root) -> dict:
    _forget()
    return read_freshness(str(root))


def verify(root, **kw) -> dict:
    _forget()
    return {r["key"]: r["why"] for r in verify_project(str(root), **kw).keys}


def written_triggers(root, key):
    entry = yaml.safe_load((root / ".mathema" / "verified"
                            / f"{key}.yaml").read_text())[key]
    return (entry.get("meta") or {}).get("mathema.invalidated_by")


def assert_reads_as_verify_does(root, found: dict, whys: dict, key: str):
    """`key` read as verify then treated it: its `why`, and the triggers
    verify wrote, which leave out `reasoning-version` once the record's
    history is written."""
    record = found[key]
    assert record.state != "current", record
    assert record.why == whys[key], (record, whys[key])
    assert [t for t in record.triggers if t != "reasoning-version"] \
        == written_triggers(root, key), record


_SCALE = """
SCALE = {s}


def g(x: float) -> float:
    return SCALE * x
"""


def test_a_definition_row_verify_writes_first_keeps_a_caller_from_reading_current(
        tmp_path, extlib_version, monkeypatch):
    site, proj = tmp_path / "site", tmp_path / "proj"
    _write(site / "extlib" / "__init__.py", _SCALE.format(s="2.0"))
    _write(proj / "rfpkg" / "__init__.py", "")
    _write(proj / "rfpkg" / "mod.py", """
        import extlib


        def k(x: float) -> float:
            return extlib.g(x) + 1.0
    """)
    _write(proj / "claims" / "extlib.claims.yaml", """
        compendium: extlib
        versions: ">=1.0"
        extlib.g:
          claims:
            - name: definition
              statement: 'for x in [-5.0, 5.0] : float|missing, f(x) = 2*x'
    """)
    _write(proj / "claims" / "rfpkg.claims.yaml", """
        rfpkg.mod.k:
          claims:
            - name: above
              statement: 'for x in [0, 5], f(x) >= 1'
    """)
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.syspath_prepend(str(proj))
    verify(proj)
    assert {k: r.state for k, r in read(proj).items()} == {
        "extlib.g": "current", "rfpkg.mod.k": "current"}
    _write(site / "extlib" / "__init__.py", _SCALE.format(s="3.25"))
    found = read(proj)
    whys = verify(proj)
    assert whys["rfpkg.mod.k"] == "definition rows changed"
    assert_reads_as_verify_does(proj, found, whys, "rfpkg.mod.k")
    assert "extlib.g" in found["rfpkg.mod.k"].detail


def _library_project(tmp_path, monkeypatch, source: str):
    site, proj = tmp_path / "site", tmp_path / "proj"
    _write(site / "extlib" / "__init__.py", source)
    _write(proj / "claims" / "extlib.claims.yaml", """
        compendium: extlib
        versions: ">=1.0"
        extlib.scaled:
          claims:
            - name: nonneg
              statement: 'for x in [0, 4], f(x) >= 0'
    """)
    _write(proj / "claims" / "use.claims.yaml", """
        extlib.scaled:
          claims: []
    """)
    monkeypatch.syspath_prepend(str(site))
    return site, proj


def test_a_library_version_moved_reads_as_verify_does(
        tmp_path, extlib_version, monkeypatch):
    _site, proj = _library_project(tmp_path, monkeypatch, """
        def scaled(x: float) -> float:
            return 2.0 * x
    """)
    verify(proj)
    assert read(proj)["extlib.scaled"].state == "current"
    extlib_version["extlib"] = "1.1"
    found = read(proj)
    whys = verify(proj)
    assert whys["extlib.scaled"] == \
        "library version changed (extlib-1.0 to extlib-1.1)"
    assert_reads_as_verify_does(proj, found, whys, "extlib.scaled")


_DEFAULT = """
K = {k}


def scaled(x: float, k: float = K) -> float:
    return x * k
"""


def test_a_library_default_moved_reads_as_verify_does(
        tmp_path, extlib_version, monkeypatch):
    site, proj = _library_project(tmp_path, monkeypatch,
                                  _DEFAULT.format(k="2.0"))
    verify(proj)
    assert read(proj)["extlib.scaled"].state == "current"
    _write(site / "extlib" / "__init__.py", _DEFAULT.format(k="-2.0"))
    found = read(proj)
    whys = verify(proj)
    assert whys["extlib.scaled"] == "defaults changed"
    assert_reads_as_verify_does(proj, found, whys, "extlib.scaled")


_DOUBLE = """
def double(x: float) -> float:
    return 2.0 * x
"""

_KEY = "rfpkg.mod.double"


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A recorded project of one function, `rfpkg.mod.double`."""
    _write(tmp_path / "rfpkg" / "__init__.py", "")
    _write(tmp_path / "rfpkg" / "mod.py", _DOUBLE)
    _write(tmp_path / "claims" / "rfpkg.claims.yaml", f"""
        {_KEY}:
          claims:
            - name: doubles
              statement: 'for x in [0,5], f(x) == 2*x'
    """)
    monkeypatch.syspath_prepend(str(tmp_path))
    _forget()
    verify(tmp_path)
    yield tmp_path
    _forget()


def _edit_record(root, change) -> None:
    from mathema.spec import integrity_checksum
    path = root / ".mathema" / "verified" / f"{_KEY}.yaml"
    doc = yaml.safe_load(path.read_text())
    change(doc[_KEY])
    doc[_KEY]["identity"]["integrity"] = integrity_checksum(doc[_KEY])
    path.write_text(yaml.safe_dump(doc, sort_keys=False))


def test_a_locked_function_edited_reads_as_verify_does(project):
    from mathema.locks import lock
    form = yaml.safe_load((project / ".mathema" / "verified"
                           / f"{_KEY}.yaml").read_text())[_KEY]["identity"]["form"]
    lock(str(project), _KEY, form, by="tester")
    assert read(project)[_KEY].state == "current"
    _write(project / "rfpkg" / "mod.py", _DOUBLE.replace("2.0 * x", "x + x"))
    found = read(project)
    whys = verify(project)
    assert whys[_KEY] == "locked-changed"
    assert (found[_KEY].state, found[_KEY].why) == ("locked changed",
                                                    "locked-changed")


def test_a_lock_removed_outside_unlock_reads_as_verify_does(project):
    from mathema.locks import lock, locks_path
    form = yaml.safe_load((project / ".mathema" / "verified"
                           / f"{_KEY}.yaml").read_text())[_KEY]["identity"]["form"]
    lock(str(project), _KEY, form, by="tester")
    verify(project)
    import os
    os.remove(locks_path(str(project)))
    found = read(project)
    whys = verify(project)
    assert whys[_KEY] == "lock-removed-outside"
    assert (found[_KEY].state, found[_KEY].why) == ("lock out of step",
                                                    "lock-removed-outside")


def test_a_record_under_earlier_claim_rules_reads_as_verify_does(
        tmp_path, monkeypatch):
    from mathema import _rules
    _write(tmp_path / "rfpkg" / "__init__.py", "")
    _write(tmp_path / "rfpkg" / "mod.py", _DOUBLE)
    _write(tmp_path / "claims" / "rfpkg.claims.yaml", f"""
        {_KEY}:
          claims:
            - name: doubles
              statement: 'for x in [0,5], f(x) == 2*x'
    """)
    monkeypatch.syspath_prepend(str(tmp_path))
    with monkeypatch.context() as m:
        m.setattr(_rules, "REASONING_VERSION", 0)
        verify(tmp_path)
    found = read(tmp_path)
    whys = verify(tmp_path)
    _forget()
    assert whys[_KEY] == "mathema's claim rules changed"
    assert found[_KEY].triggers == ("reasoning-version",)
    assert_reads_as_verify_does(tmp_path, found, whys, _KEY)


def test_a_stored_text_that_does_not_read_reads_as_verify_does(project):
    def unreadable(entry):
        for row in entry["claims"]:
            if row.get("name") == "doubles":
                row["statement"] = "for x in [0,5], f(x) =="
    _edit_record(project, unreadable)
    found = read(project)
    whys = verify(project)
    assert whys[_KEY] == "stored text unreadable"
    assert_reads_as_verify_does(project, found, whys, _KEY)


def test_a_record_from_an_earlier_form_scheme_reads_as_verify_does(project):
    from mathema.transitions import REVERIFY_CAUSE

    def older(entry):
        entry["schema_version"] = "0.2.0"
        entry["identity"]["form"] = "py:0123456789ab"
    _edit_record(project, older)
    found = read(project)
    whys = verify(project)
    assert whys[_KEY] == REVERIFY_CAUSE
    assert_reads_as_verify_does(project, found, whys, _KEY)


@pytest.mark.parametrize("run, why", [
    ({"all": True}, "forced (--all)"),
    ({"only": [_KEY]}, "targeted re-verify"),
])
def test_a_forced_or_targeted_run_checks_a_key_the_reader_reads_current(
        project, run, why):
    found = read(project)
    assert (found[_KEY].state, found[_KEY].why, found[_KEY].triggers) == (
        "current", "fresh", ())
    assert verify(project, **run)[_KEY] == why
    assert written_triggers(project, _KEY) == []


def test_reading_leaves_the_installed_compendium_and_key_cache_as_they_were(
        project):
    from mathema.spec import _CANONICAL
    comp.install(str(project / "claims"))
    installed = comp._INSTALLED["root"]
    _CANONICAL[("elsewhere", "a.b")] = "a.b"
    cached = dict(_CANONICAL)
    read_freshness(str(project))
    assert comp._INSTALLED["root"] == installed
    assert _CANONICAL == cached


def _keyed_project(tmp_path, monkeypatch):
    """A recorded project where `rfpkg.mod.h` calls the library function
    `extlib.g`, which reads the module-level constant `SCALE`, and
    `rfpkg.mod.q` rests on a claim of `h` as a premise without calling
    it."""
    site, proj = tmp_path / "site", tmp_path / "proj"
    _write(site / "extlib" / "__init__.py", _SCALE.format(s="2.0"))
    _write(proj / "rfpkg" / "__init__.py", "")
    _write(proj / "rfpkg" / "mod.py", """
        import extlib


        def h(x: float) -> float:
            return extlib.g(x) + 1.0


        def q(x: float) -> float:
            return x
    """)
    _write(proj / "claims" / "extlib.claims.yaml", """
        compendium: extlib
        versions: ">=1.0"
        extlib.g:
          claims:
            - name: definition
              statement: 'for x in [-5.0, 5.0] : float|missing, f(x) = 2*x'
    """)
    _write(proj / "claims" / "rfpkg.claims.yaml", """
        rfpkg.mod.h:
          claims:
            - name: bounded
              statement: 'for x in [0, 5], f(x) <= 12'
        rfpkg.mod.q:
          claims:
            - name: nonneg
              statement: 'assuming rfpkg.mod.h.bounded holds, for x in [0, 5], f(x) >= 0'
    """)
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.syspath_prepend(str(proj))
    verify(proj)
    return site, proj


@pytest.mark.parametrize("key", ["rfpkg.mod.h", "rfpkg.mod.q"])
def test_reading_named_keys_after_a_constant_edit_agrees_with_verify(
        tmp_path, extlib_version, monkeypatch, key):
    site, proj = _keyed_project(tmp_path, monkeypatch)
    _write(site / "extlib" / "__init__.py", _SCALE.format(s="3.25"))
    _forget()
    found = read_freshness(str(proj), [key])
    whole = read(proj)
    whys = verify(proj)
    assert set(found) == {key}
    assert whys[key] != "fresh"
    assert (found[key].state, found[key].why, found[key].triggers) == (
        whole[key].state, whole[key].why, whole[key].triggers)
    assert_reads_as_verify_does(proj, found, whys, key)
