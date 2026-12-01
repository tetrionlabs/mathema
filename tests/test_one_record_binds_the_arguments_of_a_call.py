# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A claim may bind one record and pass its fields to a function of
many parameters, `let c be L[Case], f(c.scope, ..., c.job_template) ==
r(c)`, so the function is claimed over the record without an adapter.
The claim draws `c`, never the function's own parameters, so a
parameter that takes a sequence (`parts`) is filled from `c.parts`
rather than drawn as a sequence, and a record language listing every
member is swept whole: the right function is proven, and a bug only a
few members expose is found by the sweep.
"""
import sys
import textwrap

import pytest

import mathema.languages as languages
from mathema.conjecture import check_conjectures, claim
from tests.test_a_finite_record_language_is_swept_whole import CASES, _Cases, _Entry

CALLS = '''
    def excuses(scope: str, covers: str, provider: str, parts: tuple[str, ...],
                expired: bool, part: str, job_provider: str, job_subject: str,
                job_template: "str | None") -> bool:
        if expired or provider != job_provider or part not in parts:
            return False
        if scope == "job":
            return covers == job_subject
        if scope == "template":
            return job_template is not None and covers == job_template
        return False


    def excuses_counted_once(scope: str, covers: str, provider: str,
                             parts: tuple[str, ...], expired: bool, part: str,
                             job_provider: str, job_subject: str,
                             job_template: "str | None") -> bool:
        if expired or provider != job_provider or parts.count(part) != 1:
            return False
        if scope == "job":
            return covers == job_subject
        if scope == "template":
            return job_template is not None and covers == job_template
        return False
'''

LAW = ("let r = record_calls.reading, let c be L[record_calls.Case], "
       "f(c.scope, c.covers, c.provider, c.parts, c.expired, c.part, "
       "c.job_provider, c.job_subject, c.job_template) == r(c)")


@pytest.fixture
def calls(monkeypatch, tmp_path):
    import importlib.util
    path = tmp_path / "record_calls.py"
    path.write_text(textwrap.dedent(CASES) + textwrap.dedent(CALLS))
    spec = importlib.util.spec_from_file_location("record_calls", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["record_calls"] = mod
    spec.loader.exec_module(mod)

    def adapt(obj):
        return _Cases(obj, True) if obj is mod.Case else None

    monkeypatch.setattr(languages, "_discovered_adaptors", lambda: (_Entry("cases", adapt),))
    languages._loaded_adaptors.cache_clear()
    yield mod
    sys.modules.pop("record_calls", None)
    languages._loaded_adaptors.cache_clear()


def _one(fn):
    (p,) = check_conjectures(fn, [claim(LAW)])
    return p


@pytest.mark.needs_full_proof_budget
def test_the_record_fed_call_is_proven_by_the_sweep(calls):
    p = _one(calls.excuses)
    assert p.verdict == "proven", (p.verdict, p.route, p.sketch, p.note)
    assert p.route.startswith("derive:brute_force"), (p.route, p.note)


@pytest.mark.needs_full_proof_budget
def test_the_sweep_finds_the_member_a_wrong_body_fails_at(calls):
    p = _one(calls.excuses_counted_once)
    assert p.verdict == "falsified", (p.verdict, p.route, p.note)
    assert p.route.startswith("derive:brute_force"), (p.route, p.note)
