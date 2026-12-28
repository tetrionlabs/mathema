# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A claim family whose package fails to load is a fault in the
environment (a missing dependency, an API mismatch, a broken install),
not in any claim. `check` and `verify` load every family once before
any claim runs; when one fails they stop with one import error naming
the package, the entry point, the exception and its message, and saying
how to resolve it. No claim is adjudicated, and a working family beside
the broken one does not change that. Outside a check, `families()`
still skips a family that fails to load."""
import pytest

from mathema import families
from mathema.cli import main
from mathema.conjecture import check_conjectures, claim
from mathema.symbolic import ProofResult

CALLS = {"n": 0}


def gain(x: float) -> float:
    CALLS["n"] += 1
    return x + 1


class _BrokenEntryPoint:
    name = "cost"
    value = "brokenpkg.family:FAMILY"
    group = families.FAMILY_GROUP

    class dist:
        name = "brokenpkg"
        metadata = {"Name": "brokenpkg"}

    def __init__(self):
        self.loads = 0

    def load(self):
        self.loads += 1
        raise ImportError("brokenpkg needs a module that is not installed")


class _Steps:
    supplied_names = frozenset({"steps"})

    def can_handle(self, fn, facts, claim_name):
        return str(claim_name).split("[", 1)[0] == "steps"

    def routes(self):
        return {"derive": lambda *a, **k: ProofResult("proven", sketch="steps")}


class _WorkingEntryPoint:
    name = "steps"
    value = "workingpkg.family:FAMILY"
    group = families.FAMILY_GROUP

    class dist:
        name = "workingpkg"
        metadata = {"Name": "workingpkg"}

    def load(self):
        return _Steps()


@pytest.fixture(params=[False, True], ids=["alone", "beside-a-working-family"])
def broken(request, monkeypatch):
    ep = _BrokenEntryPoint()
    installed = [ep, _WorkingEntryPoint()] if request.param else [ep]
    real = families.entry_points

    def entry_points(**kwargs):
        if kwargs.get("group") == families.FAMILY_GROUP:
            return list(installed)
        return real(**kwargs)

    monkeypatch.setattr(families, "entry_points", entry_points)
    families._reset_discovery()
    CALLS["n"] = 0
    try:
        yield ep
    finally:
        monkeypatch.undo()
        families._reset_discovery()


def _names_everything(text):
    assert "brokenpkg" in text, text
    assert "'cost'" in text, text
    assert "ImportError" in text, text
    assert "brokenpkg needs a module that is not installed" in text, text
    assert "uninstall" in text, text


def test_check_stops_with_one_import_error_and_runs_no_claim(broken):
    claims = [claim(f"for x in [1, 5], f(x) >= {i}", name=f"c{i}") for i in range(5)]
    with pytest.raises(ImportError) as raised:
        check_conjectures(gain, claims)
    _names_everything(str(raised.value))
    assert CALLS["n"] == 0
    assert broken.loads == 1
    with pytest.raises(ImportError):
        check_conjectures(gain, claims[:1])
    assert broken.loads == 2


def test_families_outside_a_check_still_skips_it(broken):
    with pytest.warns(UserWarning, match="failed to load"):
        assert "cost" not in families.families()


_MODULE = "def gain(x: float) -> float:\n    open(__file__ + '.ran', 'w').close()\n" \
          "    return x + 1\n"


def test_the_check_command_exits_nonzero_naming_everything(broken, tmp_path, monkeypatch,
                                                            capsys):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    source = tmp_path / "loadmod.py"
    source.write_text(_MODULE)
    rc = main(["check", f"{source}:gain", "--claim", "for x in [1, 5], f(x) >= 2",
               "--root", str(tmp_path)])
    assert rc != 0
    _names_everything(capsys.readouterr().err)
    assert not (tmp_path / "loadmod.py.ran").exists()


def test_the_verify_command_exits_nonzero_naming_everything(broken, tmp_path, monkeypatch,
                                                             capsys):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    (tmp_path / "loadmod.py").write_text(_MODULE)
    (tmp_path / "claims").mkdir()
    (tmp_path / "claims" / "load.claims.yaml").write_text(
        "loadmod.gain:\n  claims:\n    - name: above\n"
        "      statement: \"for x in [1, 5], f(x) >= 2\"\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    rc = main(["verify", "--root", str(tmp_path)])
    assert rc != 0
    _names_everything(capsys.readouterr().err)
    assert not (tmp_path / "loadmod.py.ran").exists()
