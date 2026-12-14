# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A subclass of `Decimal`, named by another module only for type
checking."""
from decimal import Decimal


class Money(Decimal):
    pass
