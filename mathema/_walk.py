# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Walks over a runtime value with an explicit stack.

A value the code under test builds or returns can nest deeper than
Python's recursion limit (a parsed JSON document, a tree a parser
builds), and can hold itself. These walks read any depth: each keeps
its own stack of iterators rather than recursing. Nothing is
allocated for a value that is not a container.

A walk that collects or rebuilds records the containers on its
current path (by `id`, holding a reference so no id is reused while
the walk runs) from the first nested container it enters, so a
container that holds itself is not entered again inside itself. A
walk that only asks whether something is there (`any_node`,
`leaf_pairs`) records nothing for its first `SHALLOW` levels, where a
container reached twice gives the same answer twice; deeper, it
records each container it enters and enters none twice, so a value
that holds itself, which always drives a walk that deep, ends.
"""
from __future__ import annotations

from itertools import chain, repeat
from typing import Callable, Iterable, Iterator

__all__ = ["CYCLE", "MISMATCH", "Node", "SHALLOW", "STOP", "any_node",
           "equal", "flatten", "leaf_pairs", "leaves_of", "rebuild"]


class _Mark:
    """Intent:
        A sentinel a walk returns or yields, shown by its name.
    """

    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        self.name = name

    def __repr__(self) -> str:
        return self.name


#: how many levels `any_node` and `leaf_pairs` descend before they
#: record the containers they enter
SHALLOW = 32

#: returned by a `rebuild` step to end the whole walk with `STOP`
STOP = _Mark("STOP")
#: a `rebuild` cycle policy: the walk ends with `STOP` at a container
#: that holds itself
CYCLE = _Mark("CYCLE")
#: yielded by `leaf_pairs` where the two values' shapes differ
MISMATCH = _Mark("MISMATCH")


class Node:
    """Intent:
        A container met by `rebuild`: the values to walk into, and how
        to build the container's result from theirs, in the same order.
    """

    __slots__ = ("children", "build")

    def __init__(self, children: Iterable, build: Callable) -> None:
        self.children = children
        self.build = build


def any_node(value, visit: Callable) -> bool:
    """Intent:
        Whether some node of `value` is a hit, depth first and in order,
        stopping at the first. `visit(v)` answers for one node: an
        iterable of the values to look into for a container, otherwise
        whether the node is a hit, as anything with a truth value (a
        numpy bool included). Past `SHALLOW` levels a container is
        looked into once, however often it is reached.
    """
    got = visit(value)
    if got is True or got is False or got is None \
            or not hasattr(got, "__iter__"):
        return bool(got)
    stack: list = [iter(got)]
    seen: "dict | None" = None
    while stack:
        for v in stack[-1]:
            got = visit(v)
            if got is True:
                return True
            if got is False or got is None:
                continue
            if not hasattr(got, "__iter__"):
                if got:
                    return True
                continue
            if seen is not None and id(v) in seen:
                continue
            if len(stack) > SHALLOW:
                if seen is None:
                    seen = {}
                seen[id(v)] = v
            stack.append(iter(got))
            break
        else:
            stack.pop()
    return False


def flatten(value, kinds: tuple = (list, tuple)) -> list:
    """Intent:
        The leaves of `value` in order, through every container of
        `kinds`; `[value]` for a value that is not one. A container that
        holds itself contributes nothing where it recurs inside itself.
    """
    if not isinstance(value, kinds):
        return [value]
    out: list = []
    stack: list = [(iter(value), value)]
    path: "set | None" = None
    while stack:
        it, node = stack[-1]
        for v in it:
            if isinstance(v, kinds):
                if path is None:
                    path = {id(value)}
                if id(v) in path:
                    continue
                path.add(id(v))
                stack.append((iter(v), v))
                break
            out.append(v)
        else:
            stack.pop()
            if path is not None:
                path.discard(id(node))
    return out


def leaves_of(value, opened: Callable) -> list:
    """Intent:
        The leaves of `value` in order: `opened(v)` gives the values a
        container holds, None for a leaf. A container that holds itself
        contributes nothing where it recurs inside itself.
    """
    top = opened(value)
    if top is None:
        return [value]
    out: list = []
    stack: list = [(iter(top), value)]
    path: "dict | None" = None
    while stack:
        it, node = stack[-1]
        for v in it:
            inner = opened(v)
            if inner is None:
                out.append(v)
                continue
            if path is None:
                path = {id(value): value}
            if id(v) in path:
                continue
            path[id(v)] = v
            stack.append((iter(inner), v))
            break
        else:
            stack.pop()
            if path is not None:
                path.pop(id(node), None)
    return out


def rebuild(value, step: Callable, cycle=None,
            limit: "int | None" = None):
    """Intent:
        `value` rebuilt bottom up, in order: `step(v)` gives a `Node`
        for a container (its children are rebuilt, then passed as a
        list to its `build`), `STOP` to end the walk with `STOP`, or the
        result for a leaf. A container that holds itself is, where it
        recurs inside itself, kept as it is, or ends the walk with
        `STOP` when `cycle` is `CYCLE`, or is what `cycle(v)` gives
        when `cycle` is a function. With `limit`, a value nested
        deeper than `limit` levels ends the walk with `STOP`.
    """
    got = step(value)
    if type(got) is not Node:
        return got
    stack: list = [(iter(got.children), got.build, [], value)]
    path: "dict | None" = None
    while True:
        it, build, done, node = stack[-1]
        for v in it:
            got = step(v)
            if type(got) is Node:
                if path is None:
                    path = {id(value): value}
                if id(v) in path:
                    if cycle is CYCLE:
                        return STOP
                    done.append(v if cycle is None else cycle(v))
                    continue
                path[id(v)] = v
                if limit is not None and len(stack) >= limit:
                    return STOP
                stack.append((iter(got.children), got.build, [], v))
                break
            if got is STOP:
                return STOP
            done.append(got)
        else:
            stack.pop()
            if path is not None:
                path.pop(id(node), None)
            built = build(done)
            if not stack:
                return built
            stack[-1][2].append(built)


def leaf_pairs(x, y, kinds: tuple = (list, tuple), one_sided: str =
               "broadcast", strict: bool = True,
               dicts: bool = False) -> Iterator:
    """Intent:
        The pairs of leaves two values hold slot by slot, depth first
        and in order. Two containers of `kinds` are walked in step:
        `MISMATCH` stands in for a pair of different lengths when
        `strict` (otherwise the longer is cut to the shorter). A
        container against a leaf is, by `one_sided`, walked against
        that leaf at each element (`"broadcast"`), `MISMATCH`
        (`"mismatch"`), or itself a pair of leaves (`"leaf"`). With
        `dicts`, two dicts with the same keys are walked in step in the
        first's key order, and two dicts with different keys are
        `MISMATCH`. Past `SHALLOW` levels a pair of containers already
        walked is not walked again.
    """
    stack: list = [iter(((x, y),))]
    seen: "set | None" = None
    while stack:
        for a, b in stack[-1]:
            ca, cb = isinstance(a, kinds), isinstance(b, kinds)
            if dicts and not (ca or cb) and isinstance(a, dict) \
                    and isinstance(b, dict):
                if a.keys() != b.keys():
                    yield MISMATCH
                    continue
                inner = iter([(a[k], b[k]) for k in a])
            elif ca and cb:
                if strict and len(a) != len(b):
                    yield MISMATCH
                    continue
                inner = zip(a, b)
            elif ca or cb:
                if one_sided == "leaf":
                    yield a, b
                    continue
                if one_sided == "mismatch":
                    yield MISMATCH
                    continue
                inner = zip(a, repeat(b)) if ca else zip(repeat(a), b)
            else:
                yield a, b
                continue
            if seen is not None and (id(a), id(b)) in seen:
                continue
            if len(stack) > SHALLOW:
                if seen is None:
                    seen = set()
                seen.add((id(a), id(b)))
            stack.append(inner)
            break
        else:
            stack.pop()


#: the containers `equal` reads itself, by exact type
_CONTAINERS = (list, tuple, dict)
#: a key one dict holds and the other does not
_ABSENT = _Mark("ABSENT")


def equal(a, b) -> bool:
    """Intent:
        `bool(a == b)` as Python answers it, at any depth. Python's own
        `==` answers first; where it reaches the recursion limit inside
        two lists, tuples or dicts (by exact type), the two are read
        again with an explicit stack: two lists (or two tuples) of one
        length element by element, two dicts by the same keys and each
        key's values, two containers of different types unequal; two
        elements are equal when they are the same object (as Python's
        own container comparison reads them) or compare equal. Any other
        pair (a number, an array, an object of the code's own class) is
        compared by its own `==`.

    Raises:
        Whatever an element's own `==`, or the truth of its result (an
        array's), raises, at the element Python would reach first.
    """
    if type(a) not in _CONTAINERS or type(b) not in _CONTAINERS:
        return bool(a == b)
    try:
        return bool(a == b)
    except RecursionError:
        return _walked_equal(a, b)


def _walked_equal(a, b) -> bool:
    """Intent:
        `equal` read with an explicit stack, for two values Python's own
        `==` could not read to the bottom. Two lists or two dicts of
        different lengths are unequal at once; two tuples of different
        lengths compare their shared elements first, as Python's own
        tuple comparison does, and are unequal only once those agree.

    Notes:
        Past the first `SHALLOW` containers, every pair that takes a
        frame is recorded and is entered once. A pair of one-element
        containers takes no frame and only every 64th is recorded: a
        run of them that returns to itself comes round to a recorded
        pair, and the walk passes it.
    """
    stack: list = [iter(((a, b),))]
    push, pop = stack.append, stack.pop
    containers = _CONTAINERS
    seen: "set | None" = None
    depth = 1
    steps = 0
    while depth:
        for x, y in stack[-1]:
            pushed = False
            # a container of one element is followed into without a
            # frame of its own: nothing is left to come back to
            while True:
                if y is _ABSENT:
                    return False
                if x is y:
                    break
                tx = type(x)
                ty = type(y)
                if tx not in containers or ty not in containers:
                    if not (x == y):
                        return False
                    break
                if tx is not ty:
                    return False
                n = len(x)
                steps += 1
                if steps > SHALLOW and (
                        n != 1 or len(y) != 1 or not steps & 63):
                    key = (id(x), id(y))
                    if seen is None:
                        seen = set()
                    elif key in seen:
                        break
                    seen.add(key)
                if n != len(y):
                    if tx is not tuple:
                        return False
                    push(chain(zip(x, y), _SHORTER))
                elif n == 1:
                    if tx is dict:
                        (k, x), = x.items()
                        y = y.get(k, _ABSENT)
                    else:
                        x, y = x[0], y[0]
                    continue
                else:
                    push(_dict_pairs(x, y) if tx is dict else zip(x, y))
                pushed = True
                break
            if pushed:
                depth += 1
                break
        else:
            pop()
            depth -= 1
    return True


#: the pair a tuple's shared elements end with when the other tuple is
#: longer or shorter: unequal once they all agree
_SHORTER = ((None, _ABSENT),)


def _dict_pairs(x: dict, y: dict) -> Iterator:
    """Intent:
        Each value of `x` with the value `y` holds at the same key,
        `_ABSENT` where `y` holds none, in `x`'s key order.
    """
    for k, v in x.items():
        yield v, y.get(k, _ABSENT)
