# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A claim whose call passes `None` or nan as written is run at that
value, and a premise beside it is read as the premise of the same claim
written with `f`: the call by the function's own name gives the
verdict and the route the `f` spelling gives, for a plain premise,
several, an `or`, a chain, a premise calling the function, and one
calling it with other arguments. A claim true under its premise is
never falsified, and one false under it is never proven."""
import pytest

from mathema.conjecture import check_conjectures, claim


def h(x, y=None):
    if y is None:
        return x
    return -x


_X = "for x in {{0, 1, 2, 3}}"

SHAPES = [
    (f"{_X}, {{c}}(x, None) >= 1", False),
    (f"{_X}, assuming x >= 1, {{c}}(x, None) >= 1", True),
    (f"{_X}, assuming x >= 1, {{c}}(x, None) >= 2", False),
    (f"{_X}, assuming x >= 1 and x <= 2, {{c}}(x, None) <= 2", True),
    (f"{_X}, assuming x >= 1 and x <= 2, {{c}}(x, None) <= 1", False),
    (f"{_X}, assuming {{c}}(x, None) >= 2, {{c}}(x, None) >= 2", True),
    (f"{_X}, assuming {{c}}(x, None) >= 2, {{c}}(x, None) >= 3", False),
    (f"{_X}, assuming {{c}}(x, 1) <= -2, {{c}}(x, None) >= 2", True),
    (f"{_X}, assuming {{c}}(x, 1) <= -2, {{c}}(x, None) >= 3", False),
    (f"{_X}, assuming x <= 0 or x >= 2, {{c}}(x, None) != 1", True),
    (f"{_X}, assuming x <= 0 or x >= 2, {{c}}(x, None) != 2", False),
    (f"{_X}, assuming {{c}}(x, None) <= 0 or {{c}}(x, None) >= 2, "
     f"{{c}}(x, None) != 1", True),
    (f"{_X}, assuming {{c}}(x, None) <= 0 or {{c}}(x, None) >= 2, "
     f"{{c}}(x, None) != 3", False),
    (f"{_X}, assuming x <= 0 or (x >= 2 and {{c}}(x, None) <= 2), "
     f"{{c}}(x, None) != 3", True),
    (f"{_X}, assuming x <= 0 or (x >= 2 and {{c}}(x, None) <= 2), "
     f"{{c}}(x, None) != 2", False),
    (f"{_X}, assuming 1 <= {{c}}(x, None) <= 2, {{c}}(x, None) >= 1", True),
    (f"{_X}, assuming 1 <= {{c}}(x, None) <= 2, {{c}}(x, None) >= 2", False),
    (f"{_X}, assuming {{c}}(x, None) ~= 2, {{c}}(x, None) >= 2", None),
    (f"{_X}, assuming x >= 1, {{c}}(x, nan) <= -1", True),
    (f"{_X}, assuming x >= 1, {{c}}(x, nan) <= -2", False),
    (f"{_X}, assuming {{c}}(x, nan) <= -2, {{c}}(x, nan) <= -2", True),
    (f"{_X}, assuming {{c}}(x, nan) <= -2, {{c}}(x, nan) <= -3", False),
    (f"{_X}, for y in {{{{0, 1}}}}, assuming x >= 1 and y >= 1, "
     f"{{c}}(x, None) >= y", True),
    (f"{_X}, for y in {{{{0, 1, 2}}}}, assuming x >= 1 and y >= 1, "
     f"{{c}}(x, None) >= y", False),
]


def _rows(statement: str) -> list:
    return [(r.verdict, r.route)
            for r in check_conjectures(h, [claim(statement)])]


@pytest.mark.parametrize("template,true", SHAPES,
                         ids=[t.format(c="h") for t, _ in SHAPES])
def test_a_premised_claim_passing_none_reads_as_its_f_spelling(template,
                                                               true):
    as_f = _rows(template.format(c="f"))
    as_h = _rows(template.format(c="h"))
    assert as_h == as_f, (as_h, as_f)
    verdicts = {v for v, _route in as_f}
    if true is True:
        assert "falsified" not in verdicts, as_f
    elif true is False:
        assert "proven" not in verdicts, as_f
