# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The probe's random stream, counted, and the seed of a claim's stream.

`Counted` is a `random.Random` that counts the 32-bit words of the
Mersenne Twister it uses. `random()` takes two words and
`getrandbits(k)` takes `ceil(k / 32)`; every other method the probe
draws with (`uniform`, `randint`, `randrange`, `choice`, `choices`,
`sample`, `shuffle`) is built on those two, so the count is the
stream's position and the values are the plain stream's own.

`claim_seed` gives each claim its own stream: the seed is read off
sha256 of the base seed and the claim's canonical text, so it is the
same in every process and on every machine.
"""
from __future__ import annotations

import hashlib
import random


class Counted(random.Random):
    """Intent:
        A seeded `random.Random` that counts the words it uses in `words`.
    """

    def __init__(self, seed: int):
        self.words = 0
        super().__init__(seed)

    def seed(self, *args, **kwargs) -> None:
        super().seed(*args, **kwargs)
        self.words = 0

    def random(self) -> float:
        self.words += 2
        return super().random()

    def getrandbits(self, k: int) -> int:
        self.words += (k + 31) // 32
        return super().getrandbits(k)

    def gauss(self, mu: float = 0.0, sigma: float = 1.0) -> float:
        """Intent:
            Refused: `gauss` keeps a second value between calls, which
            the word count does not see.

        Raises:
            NotImplementedError: always.
        """
        raise NotImplementedError("a counted stream does not draw gauss")


def claim_seed(seed: int, text: str) -> int:
    """Intent:
        The seed of one claim's stream: the first eight bytes of
        sha256 of the base seed, a zero byte and the claim's text, read
        big-endian.
    """
    digest = hashlib.sha256(f"{seed}\x00{text}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")
