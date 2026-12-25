# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Raising the exception an `except ... as e` clause caught re-raises it,
as a bare `raise` does, so it names no exception of the function's own:
the raises item does not ask for the variable `e` in a `Raises:` block."""
import ast
import textwrap

from mathema.scores import intent as score


def _fn(source: str) -> ast.FunctionDef:
    node = ast.parse(textwrap.dedent(source)).body[0]
    assert isinstance(node, ast.FunctionDef)
    return node


def test_raise_of_the_caught_name_gives_no_raised_name():
    node = _fn("""
        def f(x):
            try:
                return int(x)
            except ValueError as e:
                raise e
        """)
    assert score.raised_names(node) == []
    assert not score.raises_item(node).applies


def test_raise_of_the_caught_name_with_a_cause_or_traceback_gives_none():
    node = _fn("""
        def f(x, tb):
            try:
                return int(x)
            except ValueError as e:
                if tb:
                    raise e.with_traceback(tb)
                raise e from None
        """)
    assert score.raised_names(node) == []


def test_a_new_exception_raised_in_the_handler_is_still_named():
    node = _fn("""
        def f(x):
            try:
                return int(x)
            except ValueError as e:
                raise TypeError(str(e)) from e
        """)
    assert score.raised_names(node) == ["TypeError"]


def test_a_name_the_handler_does_not_bind_is_still_read():
    node = _fn("""
        def f(x):
            try:
                return int(x)
            except ValueError as e:
                raise Invalid
        """)
    assert score.raised_names(node) == ["Invalid"]
