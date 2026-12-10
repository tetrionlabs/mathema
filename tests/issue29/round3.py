# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Issue #29 review functions, round3."""
import threading

def closure_thread_slow(x: float) -> int:
    out: list = []
    def work():
        s = 0
        for i in range(20000):
            s += i
        out.append(x)
    t = threading.Thread(target=work)
    t.start()
    n = len(out)
    t.join()
    return n
