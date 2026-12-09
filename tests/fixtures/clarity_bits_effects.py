# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Functions with different footprints outside their arguments: none, a
module-level constant read, the environment read, a module list written,
standard output written; and the last three again, made only when a
parameter that defaults to False is passed True."""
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


def prints_when_asked(x: float, log: bool = False) -> float:
    if log:
        print(x)
    return x


def reads_env_when_asked(name: str, look: bool = False) -> str:
    if look:
        return os.environ.get(name, "")
    return name


def appends_when_asked(x: float, keep: bool = False) -> float:
    if keep:
        _LOG.append(x)
    return x
