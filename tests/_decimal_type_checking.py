# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Functions annotated with names this module imports only under `if
TYPE_CHECKING:`, so the names hold nothing at run time."""
from __future__ import annotations

import typing
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from decimal import Decimal as D

if typing.TYPE_CHECKING:
    from tests._decimal_money import Money


def as_checked_alias(x: D) -> D:
    return x / 3 * 3 - x


def as_checked_subclass(x: Money):
    return x / 3 * 3 - x
