# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Functions whose annotations are text naming nothing this module
holds: one names the decimal module, the other an unknown type."""


def names_decimal(x: "decimal.Decimal"):  # noqa: F821
    return x / 3 * 3 - x


def names_unknown(x: "Quantity"):  # noqa: F821
    return (x + 1) ** 2 - x ** 2 - 2 * x
