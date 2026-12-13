# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Whether Python records the column of the operation that raised.

Python 3.10 records only the line, so a raise there is never placed on a
drawn value and is never a draw defect: the claim reads as develop reads
it, falsified at the raise, and `wrong_shape_use` names no parameter.
"""
import sys

NO_COLUMNS = sys.version_info < (3, 11)


def assert_a_finding(p, raised: str) -> None:
    """Intent:
        `p` is falsified at a raise of `raised`, with no draw defect on
        the row.
    """
    assert p.verdict == "falsified", (p.verdict, p.note, p.counterexample)
    assert f"raised {raised}" in str(p.counterexample), p.counterexample
    assert "mathema.draw_defect" not in (p.meta or {}), p.meta
