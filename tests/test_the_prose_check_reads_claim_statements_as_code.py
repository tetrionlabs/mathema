# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A claim statement in a claims file is code, so a dash pair inside one
(a sample string such as `"a -- > b"`) is not read as a dash standing in
for an em-dash; the same pair in a description line still is."""
from mathema._devtools.check_prose import check_prose


def _findings(tmp_path, body):
    path = tmp_path / "sample.claims.yaml"
    path.write_text(body, encoding="utf-8")
    return [kind for _, _, kind, _ in check_prose([str(path)])]


def test_a_dash_pair_inside_a_statement_is_not_flagged(tmp_path):
    body = ("f:\n  claims:\n    - name: near_miss\n"
            "      statement: 'for part in {\"a -- > b\"}, f(part) == part'\n")
    assert _findings(tmp_path, body) == []


def test_a_dash_pair_in_a_description_is_still_flagged(tmp_path):
    body = ("f:\n  claims:\n    - name: near_miss\n"
            "      description: the cut -- as written\n")
    assert _findings(tmp_path, body) == ["double-hyphen"]
