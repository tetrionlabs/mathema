# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""`L[mod.Name]` names the object `Name` in `mod`, matched as a whole
dotted segment. A module holding an alias `Destination` beside a record
`DestinationSets` resolves `L[mod.DestinationSets]` to the record, never
to the alias its name starts with, and the record's parameter is drawn
as the record it is: a claim true of every record is proven, and no
value of another type (an empty list) is offered as a counterexample.
"""
import importlib.util
import sys
import textwrap

import pytest

from mathema.analysis import annotation_kind
from mathema.conjecture import check_conjectures, claim
from mathema.languages import UnknownLanguage, resolve

pytest.importorskip("mathema_language")

MODULE = "alias_beside_record"

SOURCE = '''
    from dataclasses import dataclass
    from typing import Literal

    Destination = Literal["storage", "internet"]


    @dataclass(frozen=True)
    class DestinationSets:
        a: bool
        b: bool


    def always_true(sets: DestinationSets) -> bool:
        return sets.a or not sets.a
'''


@pytest.fixture
def mod(tmp_path):
    path = tmp_path / f"{MODULE}.py"
    path.write_text(textwrap.dedent(SOURCE))
    spec = importlib.util.spec_from_file_location(MODULE, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[MODULE] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(MODULE, None)


def test_the_record_name_resolves_to_the_record(mod):
    language, _source = resolve(f"{MODULE}.DestinationSets")
    assert language.to_json().get("title") == "DestinationSets"


def test_a_name_that_only_prefixes_a_record_is_not_the_record(mod):
    with pytest.raises(UnknownLanguage):
        resolve(f"{MODULE}.DestinationSet")


def test_a_record_name_holding_a_container_word_states_no_kind():
    assert annotation_kind("destinationsets") is None


def test_a_claim_true_of_every_record_is_proven(mod):
    law = f"for sets in L[{MODULE}.DestinationSets], f(sets) == True"
    results = check_conjectures(mod.always_true, [claim(law)])
    verdicts = [(r.verdict, r.note) for r in results]
    assert all(v == "proven" for v, _ in verdicts), verdicts
    assert not any("[]" in (n or "") for _, n in verdicts), verdicts
