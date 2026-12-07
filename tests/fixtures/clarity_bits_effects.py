# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Five functions with different footprints outside their arguments:
none, a module-level constant read, the environment read, a module list
written, standard output written."""
import os

RATE = 0.2
_LOG = []


def pure(x: float) -> float:
    return x * 2 + 1


def reads_constant(x: float) -> float:
    return x * RATE


def reads_env(name: str) -> str:
    return os.environ.get(name, "")


def appends(x: float) -> float:
    _LOG.append(x)
    return x


def prints(x: float) -> float:
    print(x)
    return x
