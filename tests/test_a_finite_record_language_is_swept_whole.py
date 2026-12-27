# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A claim over a record language that lists every member
(`members(limit)` answers a tuple) is decided by visiting each member,
also when there are some twelve thousand of them and a field holds a
tuple. The sweep finds a bug that only a few members expose (a part
named twice is not counted, 56 of the members), which the probe's draws
miss, and proves the claim where the function is right.

The record here is an acceptance meeting a job's need for one part:
three scopes, two ids it covers, two providers, any sequence of up to
two parts, expired or not, the part needed, three job providers, three
job subjects and three templates or none: 12,096 members.
"""
import itertools
import sys
import textwrap

import pytest

import mathema.languages as languages
from mathema.conjecture import check_conjectures, claim
from mathema.domain import Domain, LanguageRef, finite_members

CASES = '''
    from dataclasses import dataclass


    @dataclass(frozen=True)
    class Case:
        scope: str
        covers: str
        provider: str
        parts: tuple
        expired: bool
        part: str
        job_provider: str
        job_subject: str
        job_template: object


    def excused(c: Case) -> bool:
        if c.expired or c.provider != c.job_provider or c.part not in c.parts:
            return False
        if c.scope == "job":
            return c.covers == c.job_subject
        if c.scope == "template":
            return c.job_template is not None and c.covers == c.job_template
        return False


    def counted_once(c: Case) -> bool:
        if c.expired or c.provider != c.job_provider or c.parts.count(c.part) != 1:
            return False
        if c.scope == "job":
            return c.covers == c.job_subject
        if c.scope == "template":
            return c.job_template is not None and c.covers == c.job_template
        return False


    def reading(c: Case) -> bool:
        live = not c.expired
        same_provider = c.provider == c.job_provider
        named = c.part in c.parts
        covers_job = (c.scope == "job" and c.covers == c.job_subject) or (
            c.scope == "template" and c.job_template is not None
            and c.covers == c.job_template)
        return live and same_provider and named and covers_job
'''

PARTS = ("network", "files")
LEVELS = {
    "scope": ("job", "template", "other"),
    "covers": ("s1", "t1"),
    "provider": ("local", "azure-vm"),
    "parts": tuple(s for n in range(3) for s in itertools.product(PARTS, repeat=n)),
    "expired": (False, True),
    "part": PARTS,
    "job_provider": ("local", "azure-vm", "local-sandbox"),
    "job_subject": ("s1", "s2", "t1"),
    "job_template": ("t1", "t2", "s1", None),
}


class _Cases:
    kind = "row"
    level = "schema"

    def __init__(self, cls, listed: bool):
        self.cls, self.listed = cls, listed
        self.name = f"{cls.__module__}.{cls.__qualname__}"

    def contains(self, v):
        return isinstance(v, self.cls) and all(
            getattr(v, k) in levels for k, levels in LEVELS.items())

    def explain(self, v):
        return None if self.contains(v) else ["not a case"]

    def sample(self, rng):
        return self.cls(**{k: rng.choice(levels) for k, levels in LEVELS.items()})

    def members(self, limit):
        if not self.listed:
            return None
        names = list(LEVELS)
        total = 1
        for levels in LEVELS.values():
            total *= len(levels)
        if total > limit:
            return None
        return tuple(self.cls(**dict(zip(names, combo)))
                     for combo in itertools.product(*LEVELS.values()))

    def hazards(self):
        return ()

    def outside(self, rng):
        return None

    def shrink(self, v):
        return ()

    def fields(self):
        return None

    def render(self, ascii_mode=True):
        return f"L[{self.name}]"

    def to_json(self):
        return {"type": "object"}


class _Entry:
    def __init__(self, name, obj):
        self.name, self.value, self._obj = name, f"pkg.mod:{name}", obj

    def load(self):
        return self._obj


@pytest.fixture
def cases(monkeypatch, tmp_path):
    import importlib.util
    path = tmp_path / "acceptance_cases.py"
    path.write_text(textwrap.dedent(CASES))
    spec = importlib.util.spec_from_file_location("acceptance_cases", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["acceptance_cases"] = mod
    spec.loader.exec_module(mod)
    listed = {"on": True}

    def adapt(obj):
        if obj is mod.Case:
            return _Cases(obj, listed["on"])
        return None

    monkeypatch.setattr(languages, "_discovered_adaptors", lambda: (_Entry("cases", adapt),))
    languages._loaded_adaptors.cache_clear()
    mod.listed = listed
    yield mod
    sys.modules.pop("acceptance_cases", None)
    languages._loaded_adaptors.cache_clear()


LAW = "let r = acceptance_cases.reading, for c in L[acceptance_cases.Case], f(c) == r(c)"


def _one(fn, law=LAW):
    (p,) = check_conjectures(fn, [claim(law)])
    return p


class _Counted:
    """A hashable member that counts how often it is compared."""
    compared = 0

    def __init__(self, n):
        self.n = n

    def __eq__(self, other):
        _Counted.compared += 1
        return isinstance(other, _Counted) and other.n == self.n

    def __hash__(self):
        return hash(self.n)


class _Many(_Cases):
    def __init__(self):
        self.name = "counted"

    def contains(self, v):
        return isinstance(v, _Counted)

    def members(self, limit):
        return tuple(_Counted(n) for n in range(12_096))


def test_listing_members_compares_each_a_bounded_number_of_times():
    languages.register_language("counted", _Many())
    try:
        _Counted.compared = 0
        dom = Domain(base_type="L", pieces=(LanguageRef("counted"),))
        members = finite_members(dom, 100_000)
        assert members is not None and len(members) == 12_096
        assert _Counted.compared < 10 * 12_096, _Counted.compared
    finally:
        languages.unregister_language("counted")


@pytest.mark.needs_full_proof_budget
def test_the_sweep_proves_the_right_function(cases):
    p = _one(cases.excused)
    assert p.verdict == "proven", (p.verdict, p.route, p.sketch, p.note)
    assert p.route.startswith("derive:brute_force"), (p.route, p.note)


@pytest.mark.needs_full_proof_budget
def test_the_sweep_finds_a_bug_the_probe_misses(cases):
    cases.listed["on"] = False
    sampled = _one(cases.counted_once)
    assert sampled.verdict == "falsified", (sampled.verdict, sampled.route, sampled.note)
    assert ("at c.job_template = null (absent) f returned False, so it drops "
            "the absence") in sampled.note, sampled.note
    cases.listed["on"] = True
    languages._loaded_adaptors.cache_clear()
    swept = _one(cases.counted_once)
    assert swept.verdict == "falsified", (swept.verdict, swept.route, swept.note)
    assert swept.route.startswith("derive:brute_force"), (swept.route, swept.note)
    assert "parts=('network', 'network'), expired=False, part='network'" \
        in swept.counterexample or "parts=('files', 'files'), expired=False, part='files'" \
        in swept.counterexample, swept.counterexample


class _CountedList(_Counted):
    """An unhashable member, as a record holding a list field is."""
    __hash__ = None


class _ManyLists(_Many):
    def __init__(self):
        self.name = "counted_lists"

    def contains(self, v):
        return isinstance(v, _CountedList)

    def members(self, limit):
        return tuple(_CountedList(n) for n in range(12_096))


def test_one_languages_unhashable_members_are_listed_without_comparing_them():
    languages.register_language("counted_lists", _ManyLists())
    try:
        _Counted.compared = 0
        dom = Domain(base_type="L", pieces=(LanguageRef("counted_lists"),))
        members = finite_members(dom, 100_000)
        assert members is not None and len(members) == 12_096
        assert _Counted.compared < 10 * 12_096, _Counted.compared
    finally:
        languages.unregister_language("counted_lists")


def test_the_sweep_estimate_leaves_out_the_first_points_start_up():
    from mathema._brute_force import _point_cost
    import time
    calls = []

    def run(point):
        if not calls:
            time.sleep(0.5)
        calls.append(point)

    cost = _point_cost([1, 2, 3, 4, 5], run)
    assert cost < 0.05, cost
    assert calls[0] == 1 and sorted(set(calls)) == [1, 2, 3, 4, 5]
