# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A family whose package fails to load skips the claims the family
would have been offered had it loaded: a claim under the family's name,
or one stating the family's relation. A claim that only calls a function
of the same name, which the function's own module defines, is checked
as it is with no package installed."""
import pytest

from mathema import families
from mathema.conjecture import check_conjectures, claim


def helper(x):
    return 2 * x


def f(x):
    return helper(x) + 1


class _FailingEntryPoint:
    """An entry point registered as `name` whose load raises."""

    value = "brokenpkg.family:FAMILY"
    group = families.FAMILY_GROUP

    class dist:
        name = "brokenpkg"
        metadata = {"Name": "brokenpkg"}

    def __init__(self, name):
        self.name = name

    def load(self):
        raise ImportError("brokenpkg needs a module that is not installed")


@pytest.fixture
def failing(monkeypatch):
    real = families.entry_points

    def install(*names):
        def entry_points(**kwargs):
            if kwargs.get("group") == families.FAMILY_GROUP:
                return [_FailingEntryPoint(n) for n in names]
            return real(**kwargs)
        monkeypatch.setattr(families, "entry_points", entry_points)
        families._reset_discovery()

    try:
        yield install
    finally:
        monkeypatch.undo()
        families._reset_discovery()


def test_a_called_name_the_functions_module_defines_is_checked(failing):
    statement = "for x in [1, 5], f(x) == helper(x) + 1"
    (alone,) = check_conjectures(f, [claim(statement)])
    failing("helper")
    with pytest.warns(UserWarning, match="failed to load"):
        (p,) = check_conjectures(f, [claim(statement)])
    assert alone.verdict == "proven", alone.note
    assert p.verdict == alone.verdict, p.note
    assert "brokenpkg" not in (p.note or ""), p.note


def test_a_claim_under_the_failed_familys_name_is_skipped(failing):
    failing("cost")
    with pytest.warns(UserWarning, match="failed to load"):
        rows = {p.name: p for p in check_conjectures(f, [
            claim("for x in [1, 5], f(x) == 2*x + 1", name="cost"),
            claim("for x in [1, 5], f(x) >= 3", name="ordinary")])}
    assert rows["cost"].verdict == "skipped", rows["cost"].note
    assert "brokenpkg" in rows["cost"].note and "ImportError" in rows["cost"].note, \
        rows["cost"].note
    assert rows["ordinary"].verdict == "proven", rows["ordinary"].note
