# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A claim's identity is taken under the grammar that reads it. A claim
with no grammar, a null one, the base grammar or one of its dialects
(`mathema/linalg`, `mathema/language`) is read by mathema and has one
identity; a foreign grammar (`mathema.data`, `mathemax`) is hashed
under its own name, so two foreign grammars, or a foreign one and the
base grammar, never share an identity."""
import pytest

from mathema.spec import claims_fingerprint

_CLAIM = {"name": "nonneg", "statement": "for x in [0, 1], f(x) >= 0"}


def _with(grammar):
    return [{**_CLAIM, "grammar": grammar}]


@pytest.mark.parametrize("grammar", [None, "mathema", "mathema/linalg",
                                     "mathema/language"])
def test_a_grammar_mathema_reads_shares_the_claims_identity(grammar):
    assert claims_fingerprint(_with(grammar)) == claims_fingerprint([_CLAIM])


def test_a_null_set_grammar_reads_as_none_given():
    assert claims_fingerprint([_CLAIM], None) == claims_fingerprint([_CLAIM])


def test_a_foreign_grammar_is_hashed_under_its_own_name():
    base = claims_fingerprint([_CLAIM])
    data = claims_fingerprint(_with("mathema.data"))
    other = claims_fingerprint(_with("mathemax"))
    assert len({base, data, other}) == 3, (base, data, other)
    assert claims_fingerprint([_CLAIM], "mathema.data") != base
