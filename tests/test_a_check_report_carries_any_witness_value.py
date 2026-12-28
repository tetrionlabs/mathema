# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""`mathema check --format json` and `--format compact` write the report
whatever values a falsification's witness holds. A counterexample
argument that JSON has no spelling for (an instance of a dataclass or
any other class, as a claim over `L[Model]` finds) is written as its
text, the same text the plain report shows, and the rest of the report
is unchanged.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import pytest

from mathema.cli import _format_check


@dataclass(frozen=True)
class Settings:
    name: str = ""
    count: int = 0


def _row(witness):
    claim = {"name": "same", "statement": "f(s) = s",
             "verdict": "falsified",
             "counterexample": f"s = {witness!r}",
             "meta": {"mathema.counterexample_args": [witness]}}
    return {"name": "m.bump", "tier": 0, "effects": None,
            "identity": {"form": "", "sig": ""},
            "proven": 0, "holds": 0, "falsified": 1,
            "verified": 1, "total": 1, "coverage": "1/1",
            "claims": [claim],
            "claim_rows": [{"name": "same", "stance": "refuted",
                            "witness": witness}],
            "problems": ["1 falsified claim(s)"], "policy": []}


@pytest.mark.parametrize("witness", [Settings(), Settings("Aß", 2),
                                     object()])
def test_the_json_report_writes_a_witness_json_cannot_spell(witness):
    out = json.loads(_format_check([_row(witness)], "json"))
    (fn,) = out["functions"]
    (args,) = [c["meta"]["mathema.counterexample_args"] for c in fn["claims"]]
    assert args == [str(witness)], args
    assert fn["claims"][0]["counterexample"] == f"s = {witness!r}"
    assert out["totals"] == {"functions": 1, "verified": 1, "total": 1,
                             "failed": 1}


@pytest.mark.parametrize("witness", [Settings(), object()])
def test_the_compact_report_writes_a_witness_json_cannot_spell(witness):
    (row,) = json.loads(_format_check([_row(witness)], "compact"))
    assert row["claims"][0]["witness"] == str(witness), row
    assert row["passed"] is False


def test_a_witness_json_spells_is_written_as_itself():
    out = json.loads(_format_check([_row([1, "a", None])], "json"))
    (fn,) = out["functions"]
    assert fn["claims"][0]["meta"]["mathema.counterexample_args"] == [
        [1, "a", None]]
