# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A claim's own literal argument near the largest float (`1e308`) is
inferred as that parameter's domain, a single point. The value filled in
for a missing input there is a point of that domain: the middle of the
interval from 1e308 to 1e308 is 1e308, not the overflow of their sum.
The check reads the claim and decides it, with no OverflowError.
"""
from __future__ import annotations

from typing import Optional

import pytest

from mathema.claims import check_conjectures, claim


def number_declared(literal, k, how) -> Optional[int]:
    if not isinstance(literal, int):
        return None
    return literal + k


@pytest.mark.parametrize("law", [
    'f(1e308, 1e308, "add") == None',
    'f(1e308, 10, "mul") == None',
    'f(-1e308, -1e308, "add") == None',
])
def test_a_literal_near_the_largest_float_is_decided(law):
    (p,) = check_conjectures(number_declared, [claim(law)])
    assert p.verdict in ("proven", "holds"), (p.verdict, p.counterexample,
                                              p.note)
