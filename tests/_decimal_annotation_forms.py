# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Functions computing in `Decimal` whose annotations are kept as text
(`from __future__ import annotations`), each naming `Decimal` through
an alias, a type built from one or a subclass."""
from __future__ import annotations

from decimal import Decimal
from decimal import Decimal as D
from typing import Optional

Num = Decimal


class Money(Decimal):
    pass


def as_alias(x: D) -> D:
    return x / 3 * 3 - x


def as_named_alias(x: Num) -> Num:
    return x / 3 * 3 - x


def as_optional_alias(x: Optional[D]):
    return x / 3 * 3 - x


def as_subclass(x: Money):
    return x / 3 * 3 - x
