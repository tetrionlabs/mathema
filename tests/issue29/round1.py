# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Issue #29 review functions, round1."""
import asyncio
import concurrent.futures
import functools
import random
import threading

LOG: list = []

def _record(x):
    LOG.append(x)

def _double(x):
    return x * 2

def _fill(out, x):
    out.append(x)

# 1 conditional join; target writes LOG
def cond_join_writer(x: float, flag: bool) -> float:
    t = threading.Thread(target=_record, args=(x,))
    t.start()
    if flag:
        t.join()
    return x

# 1b conditional join, target pure-ish but writes a fresh local read before join (race)
def reads_before_join(x: float) -> int:
    out: list = []
    t = threading.Thread(target=_fill, args=(out, x))
    t.start()
    n = len(out)
    t.join()
    return n

# 1c join under a never-taken branch, pure target
def join_dead_branch(x: float) -> float:
    t = threading.Thread(target=_double, args=(x,))
    t.start()
    if False:
        t.join()
    return x

# 2 subclass with run
class Writer(threading.Thread):
    def __init__(self, x):
        super().__init__()
        self.x = x
    def run(self):
        LOG.append(self.x)

def subclass_thread(x: float) -> float:
    w = Writer(x)
    w.start()
    w.join()
    return x

# 3 target by variable
def target_by_var(x: float) -> float:
    fn = _record
    t = threading.Thread(target=fn, args=(x,))
    t.start()
    t.join()
    return x

# 3b target lambda
def target_lambda(x: float) -> float:
    t = threading.Thread(target=lambda: LOG.append(x))
    t.start()
    t.join()
    return x

# 3c threads in a list
def threads_in_list(x: float) -> float:
    ts = [threading.Thread(target=_record, args=(x,)) for _ in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return x

# 3d alias
def alias_thread(x: float) -> float:
    t = threading.Thread(target=_record, args=(x,))
    u = t
    u.start()
    u.join()
    return x

# 4 daemon
def daemon_writer(x: float) -> float:
    t = threading.Thread(target=_record, args=(x,), daemon=True)
    t.start()
    t.join()
    return x

def daemon_pure_unjoined(x: float) -> float:
    t = threading.Thread(target=_double, args=(x,), daemon=True)
    t.start()
    return x

# 5 futures
def pool_submit(x: float) -> float:
    with concurrent.futures.ThreadPoolExecutor() as ex:
        ex.submit(_record, x).result()
    return x

def pool_map(x: float) -> float:
    with concurrent.futures.ThreadPoolExecutor() as ex:
        list(ex.map(_record, [x]))
    return x

def timer_writer(x: float) -> float:
    t = threading.Timer(0.0, _record, args=(x,))
    t.start()
    t.join()
    return x

# 6 gather / create_task
async def _rec_async(v):
    LOG.append(v)

async def _gathers(v):
    await asyncio.gather(_rec_async(v))
    return v

async def _creates_task(v):
    t = asyncio.create_task(_rec_async(v))
    await t
    return v

async def _schedules_by_name(v):
    loop = asyncio.get_running_loop()
    loop.call_soon(_record, v)
    await asyncio.sleep(0)
    return v

async def _executor(v):
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, _record, v)
    return v

def run_gather(v: float) -> float:
    return asyncio.run(_gathers(v))

def run_create_task(v: float) -> float:
    return asyncio.run(_creates_task(v))

def run_call_soon(v: float) -> float:
    return asyncio.run(_schedules_by_name(v))

def run_executor(v: float) -> float:
    return asyncio.run(_executor(v))

async def _racy(v):
    out = []
    async def put():
        await asyncio.sleep(random.random() / 1000)
        out.append(1)
    t = asyncio.ensure_future(put())
    await asyncio.sleep(random.random() / 1000)
    n = len(out)
    await t
    return n

def run_racy(v: float) -> float:
    return asyncio.run(_racy(v))

# coroutine created but never run
def builds_never_runs(v: float) -> float:
    c = _rec_async(v)
    c.close()
    return v

# 7 lru_cache across functions
@functools.lru_cache(maxsize=None)
def _table(n):
    return [0] * n

def _get(n):
    return _table(n)

def mutates_via_helper(n: int) -> int:
    t = _get(n)
    t.append(1)
    return len(t)

def _bump(t):
    t.append(1)

def passes_cached_to_mutator(n: int) -> int:
    t = _table(n)
    _bump(t)
    return len(t)

def copies_then_mutates(n: int) -> int:
    t = list(_table(n))
    t.append(1)
    return len(t)

def copy_method_then_mutates(n: int) -> int:
    t = _table(n).copy()
    t.append(1)
    return len(t)

@functools.lru_cache(maxsize=None)
def _cached_int(n):
    return n * 2

def rebinds_cached_int(n: int) -> int:
    t = _cached_int(n)
    t += 1
    return t

# 8 functools.cache on a method
class Holder:
    @functools.cache
    def rows(self, n):
        return [0] * n
    @functools.lru_cache(maxsize=None)
    def rows2(self, n):
        return [0] * n

_H = Holder()

def method_cache_mutated(n: int) -> int:
    r = _H.rows(n)
    r.append(1)
    return len(r)

def method_lru_mutated(n: int) -> int:
    r = _H.rows2(n)
    r.append(1)
    return len(r)

def cached_by_attribute(n: int) -> int:
    r = _table.__wrapped__(n)
    r.append(1)
    return len(r)

def cache_clear_called(n: int) -> int:
    _table.cache_clear()
    return n

def changes_a_cached_list(n: int) -> int:
    t = _table(n)
    t.append(1)
    return len(t)

def _fill_slow(out, x):
    s = 0
    for i in range(200000):
        s += i
    out.append(x)

def _fill_slower(out, x):
    s = 0
    for i in range(3000000):
        s += i
    out.append(x)

def reads_before_join_slow(x: float) -> int:
    out: list = []
    t = threading.Thread(target=_fill_slower, args=(out, x))
    t.start()
    n = len(out)
    t.join()
    return n
