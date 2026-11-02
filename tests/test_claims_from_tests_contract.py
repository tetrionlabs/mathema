# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The public shape of claims read from tests, which other packages build against."""
import dataclasses
import inspect

from mathema import claims_from_tests


def test_the_reading_types_carry_the_fields_other_packages_read():
    fields = {cls.__name__: [f.name for f in dataclasses.fields(cls)]
              for cls in (claims_from_tests.InferredClaim, claims_from_tests.Refusal, claims_from_tests.Reading,
                          claims_from_tests.Finding, claims_from_tests.Staging)}
    assert fields == {
        "InferredClaim": ["key", "name", "law", "inferred_from", "after"],
        "Refusal": ["nodeid", "line", "reason"],
        "Reading": ["claims", "refusals"],
        "Finding": ["claim", "witness", "accept_command"],
        "Staging": ["staged", "findings", "path"],
    }


def test_reading_and_staging_take_paths_and_a_root():
    assert list(inspect.signature(claims_from_tests.read_tests).parameters) == ["paths", "root"]
    assert list(inspect.signature(claims_from_tests.stage).parameters) == ["reading", "root"]
