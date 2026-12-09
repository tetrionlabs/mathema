# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Issue #29 review functions, round2."""
import functools
import threading

LOG: list = []
STATE = {"n": 0}

@functools.lru_cache(maxsize=None)
def _table(n):
    return [0] * n

@functools.lru_cache(maxsize=None)
def _cfg():
    return {"rows": [1, 2]}

@functools.lru_cache(maxsize=None)
def _pair(n):
    return ([0], [1])

def _get(n):
    return _table(n)

def _get2(n):
    return _get(n)

def _get_rows():
    return _cfg()["rows"]

def _bump_cached(n):
    _table(n).append(1)

class Box:
    pass

_BOX = Box()

class Holder:
    def __init__(self, n):
        self.t = _table(n)

# --- cached chains
def two_level_helper(n: int) -> int:
    t = _get2(n)
    t.append(1)
    return len(t)

def nested_in_cached_dict(n: int) -> int:
    r = _cfg()["rows"]
    r.append(n)
    return len(r)

def helper_returns_nested(n: int) -> int:
    r = _get_rows()
    r.append(n)
    return len(r)

def tuple_unpack(n: int) -> int:
    a, b = _pair(n)
    a.append(1)
    return len(a)

def for_over_cached(n: int) -> int:
    for row in [_table(n)]:
        row.append(1)
    return len(_table(n))

def stored_on_local_dict(n: int) -> int:
    d = {"t": _table(n)}
    d["t"].append(1)
    return len(d["t"])

def stored_on_object(n: int) -> int:
    h = Holder(n)
    h.t.append(1)
    return len(h.t)

def stored_on_fresh_box(n: int) -> int:
    b = Box()
    b.t = _table(n)
    b.t.append(1)
    return len(b.t)

def or_default(n: int) -> int:
    t = _table(n) or []
    t.append(1)
    return len(t)

def conditional(n: int) -> int:
    t = _table(n) if n > 0 else []
    t.append(1)
    return len(t)

def callee_mutates_cached(n: int) -> int:
    _bump_cached(n)
    return len(_table(n))

def via_list_wrap(n: int) -> int:
    ts = [_table(n)]
    ts[0].append(1)
    return len(ts[0])

def extend_via_iadd(n: int) -> int:
    t = _table(n)
    t += [1]
    return len(t)

def setitem_slice(n: int) -> int:
    t = _table(n)
    t[:] = [1] * (len(t) + 1)
    return len(t)

# --- joins
def _fill(out, x):
    out.append(x)

def try_finally_join(x: float) -> int:
    out: list = []
    t = threading.Thread(target=_fill, args=(out, x))
    t.start()
    try:
        n = len(out)
    finally:
        t.join()
    return n

def _wait(t):
    t.join()

def join_in_helper(x: float) -> int:
    out: list = []
    t = threading.Thread(target=_fill, args=(out, x))
    t.start()
    n = len(out)
    _wait(t)
    return n

def join_in_loop(x: float) -> int:
    out: list = []
    ts = []  # noqa: F841
    t = threading.Thread(target=_fill, args=(out, x))
    t.start()
    n = len(out)
    for u in [t]:
        u.join()
    return n

def raise_before_join(x: float) -> int:
    out: list = []
    t = threading.Thread(target=_fill, args=(out, x))
    t.start()
    if x < 0:
        raise ValueError("neg")
    t.join()
    return len(out)

def rebinding_join(x: float) -> list:
    out: list = []
    t = threading.Thread(target=_fill, args=(out, x))
    t.start()
    t = threading.Thread(target=len, args=((),))
    t.start()
    t.join()
    return out

# --- literal-args thread reading shared state
def _set_state():
    STATE["n"] += 1

def _read_state_into_log():
    LOG.append(STATE["n"])

def closure_thread(x: float) -> int:
    out: list = []
    def work():
        out.append(x)
    t = threading.Thread(target=work)
    t.start()
    n = len(out)
    t.join()
    return n

def lambda_thread(x: float) -> int:
    out: list = []
    t = threading.Thread(target=lambda: out.append(x))
    t.start()
    n = len(out)
    t.join()
    return n

def literal_args_global(x: float) -> int:
    t = threading.Thread(target=_set_state)
    t.start()
    n = STATE["n"]
    t.join()
    return n

def literal_arg_const(x: float) -> int:
    t = threading.Thread(target=_fill, args=(LOG, 1))
    t.start()
    n = len(LOG)
    t.join()
    return n

def default_arg_target(x: float) -> int:
    out: list = []
    def work(o=out):
        o.append(1)
    t = threading.Thread(target=work)
    t.start()
    n = len(out)
    t.join()
    return n

class Acc:
    def __init__(self):
        self.items = []
    def add(self):
        self.items.append(1)

def bound_method_thread(x: float) -> int:
    a = Acc()
    t = threading.Thread(target=a.add)
    t.start()
    n = len(a.items)
    t.join()
    return n
