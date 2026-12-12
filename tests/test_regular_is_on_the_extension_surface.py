# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The public names of `mathema.regular` are on the extension surface,
under the `language_terms` seam, as the very objects `regular` defines,
so a language package reaches the term algebra through the contract and
not by importing `regular` itself. Its private calls are not there."""
from mathema import regular
from mathema.interfaces import extension


def test_every_public_regular_name_is_on_the_language_terms_seam():
    assert set(extension.SURFACE["language_terms"]) == set(regular.__all__)


def test_each_seam_name_is_regulars_own_object():
    for name in extension.SURFACE["language_terms"]:
        assert getattr(extension, name) is getattr(regular, name), name


def test_no_private_regular_call_is_on_the_surface():
    flat = {n for names in extension.SURFACE.values() for n in names}
    assert not flat & {"_lower_into", "_places", "_representatives", "lower_into",
                       "places", "representatives"}
