# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Each corpus language's membership test (`tests/_relate_corpus.py`)
decides as the library it stands for: JSON Schema's validator for a
schema, pydantic's model validation for a model. Compared on every value
the corpus draws, on each row's witness, and on values that tell kinds,
lengths and surrogates apart. Runs where jsonschema and pydantic are
installed."""
import pytest

from tests import _relate_corpus as corpus

jsonschema = pytest.importorskip("jsonschema")
pydantic = pytest.importorskip("pydantic")

SEPARATING = [None, True, False, 0, 1, 1.0, 0.0, -0.0, 2, -1, 1.5, 2 ** 53, 2.0 ** 54, 2 ** 53 + 1,
              "", "a", "b", "c", "d", "1", "0", "yes", "TRUE", " true", "on", "\U0001f600", "\ud800",
              "\udc00x", "a\ud800", "aaaa", "aaaaaa", "٣", [], [1], [1, 2, 3], ["aaa"], {},
              {"y": 1}]


def _model(source: str):
    from decimal import Decimal
    from typing import Annotated, Literal, Optional

    from annotated_types import Ge, MinLen
    from pydantic import ConfigDict, Field, StringConstraints, create_model
    names = dict(create_model=create_model, ConfigDict=ConfigDict, Field=Field,
                 Annotated=Annotated, Optional=Optional, Literal=Literal, Decimal=Decimal,
                 StringConstraints=StringConstraints, MinLen=MinLen, Ge=Ge,
                 __name__="relate_corpus_models")
    return eval(source, names)


def _admits(spec):
    if isinstance(spec, dict):
        validator = jsonschema.validators.validator_for(spec)(spec)
        return validator.is_valid
    model = _model(spec)

    def admits(value) -> bool:
        try:
            model.model_validate(value)
        except pydantic.ValidationError:
            return False
        return True
    return admits


def _values(row) -> list:
    values = [*row.left.pool, *row.right.pool, *(row.left.every or ()), *(row.right.every or ())]
    if row.witness is not corpus.NO_WITNESS:
        values.append(row.witness)
    keys = sorted({k for v in values if isinstance(v, dict) for k in v}) or ["x"]
    values += SEPARATING + [{k: v} for k in keys for v in SEPARATING]
    values += [{"x": v, "y": 1} for v in SEPARATING[:6]]
    return values


@pytest.mark.parametrize("row", [r for r in corpus.ROWS if r.ml and not r.misdescribed],
                         ids=lambda r: r.id)
def test_each_corpus_language_decides_as_its_library(row):
    for language, spec in zip((row.left, row.right), row.ml[1:]):
        admits = _admits(spec)
        wrong = [v for v in _values(row) if admits(v) != language.contains(v)]
        assert not wrong, (language.name, wrong[:5])


@pytest.mark.parametrize("row", [r for r in corpus.ROWS if r.ml
                                 and r.witness is not corpus.NO_WITNESS], ids=lambda r: r.id)
def test_each_known_witness_breaks_the_relation_in_the_libraries(row):
    older, newer = (_admits(spec) for spec in row.ml[1:])
    if row.expect == "falsified":
        assert older(row.witness) and not newer(row.witness)
