# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""mathema's reasoning version: one integer, raised when a release fixes
something that could have given a wrong verdict, or changes how claim
text is stored. It is combined with the claims fingerprint in
the value a record stores for freshness (`spec.stored_claims_fingerprint`),
so a record written under an earlier value no longer matches its claims
and is checked again on the next sweep.

=====  ==========================================================
value  what it changed
=====  ==========================================================
0      the fingerprint before the reasoning version existed
1      canonical statement text: each string literal respelled from
       its value, and a negated relation in its parentheses
2      the named missing value reading: a None or nan the claim
       names in a set or a union is judged at that point; where the
       function returns None or nan there its return annotation
       judges it, and a listed value is run at every value of the
       other parameters the premises admit. A value a type clause
       admits is run there too and reported on its policy row
2      the canonical text reading: a missing value named beside an
       interval or a named type stays in the canonical text
2      the missing argument reading: a call that passes `None` or
       nan as written is run at that value, or read exactly, never
       derived as a real number
2      the listed missing value reading: `is_defined` runs f at each
       missing value the domain lists
2      the negation reading: a negated claim is proven only from a
       disproof whose witness was run
2      the contained witness: the call that witnesses a negated
       safety claim is made in a child process
2      the empty input reading: `is_empty_safe` runs every empty
       input the parameter admits
2      the enforced domain reading: `excluded_outside_domain` is
       proven only for mathema's own wrapper, enforcing no more than
       the claim's domain
2      the claim side reading: a failure only the float evaluation
       of the claim's own side makes is no counterexample
2      the weakest row reading: a safety gate is no stronger than
       its weakest row
2      the unreachable code reading: a write is in unreachable code
       only under a constant test, or a test of one parameter that
       nothing binds again against numeric literals
2      the source reading of a write: where no call is run, a
       negated `is_state_safe` is proven from a statement the source
       shows changing state on every call that reaches it; a file
       opened for writing and an environment item assigned are not
       such statements
2      the shown change: a witness is a change shown by comparing
       what two values hold, described by type and size, never shown
2      the number reading: a parameter the claim binds to numbers is
       drawn and derived as a number, whatever marker its annotation
       carries
2      the named point reading: an infinite point the claim names,
       where the function's own guard refuses, falsifies a value
       claim; a `raises` claim is run there too, and a return or
       another exception falsifies it
2      the listed missing value of a value claim: a value claim is
       run at each missing value its domain lists, and a failure
       there falsifies it
2      the let argument: a `let`-bound function passed as an
       argument is the function itself
2      the raise reading: a `raises` claim is proven only where the
       path to the raise, the building of the exception, the wrappers
       around the function and the arguments of the claim's call are
       each read as unable to do anything else
2      a parameter's annotation is read by the whole name of its type:
       a type whose name only contains a container or scalar word
       (`Settings`, `Offset`, `IntList`) states no kind by its name,
       and an alias or a container subclass is read as the type it
       resolves to (`IntList = list[int]` is a sequence)
2      a claim that states None as a compared side (`f(x) == None`)
       declares the absence, so a None f returns from present inputs
       is the value claimed, whatever its return type says
2      a sequence parameter the claim fills from an expression over its
       own variables (`f(c.parts)`) is not drawn, so the sweep decides
       the claim; a claim with no variable of its own keeps its call
2      a tuple in a set binding a parameter that takes one value is
       refused, where it was compared with the function's result
2      an `assuming` clause reads `and` and `or` as Python does: only
       a top-level `and` splits it into conjuncts, an `or` holds where
       any of its parts holds, and a clause whose outermost operator is
       not a comparison is not read as a relation (`k == 2 or k == 1`
       is not `k == (2 or k == 1)`)
2      library-row-reading: a missing-value policy row taken from a
       library function's own row is proven only where the body is
       read as handing the parameter to that one call on every path,
       and holds otherwise
2      strongest-evidence-per-premise: a safety gate takes, for each
       premise, the strongest row that states it (a stated row or the
       library's own row) and is no stronger than its weakest premise
2      within-float64-tolerance: at a point of a sweep with no exact
       reading, ==, <= and >= with no tolerance are met only where the
       float64 result lands on them exactly, and a miss within the
       default allowance leaves the claim unknown, offering ~=; ~= and
       a declared tolerance are met within ε, unknown past it by no
       more than float64's precision (at least one ulp and 2^-1074);
       < and > with no tolerance, and !=, failing by no more than that
       precision are unknown, and != on sides holding a float is
       falsified only by the exact reading; a counterexample found in
       float64 stands
       where a child process gives the same values, is unknown where it
       gives others, and stands uncorroborated where no child process
       can import the function; a point with
       an exact reading is decided by it, and one that holds where the
       float64 run fails is a falsified computation line beside a
       proven mathematics line, and a claim resting on such a split
       premise splits the same way through every chain, its
       computation line unknown, naming the root cause; only
       a sweep read exactly at every point is brute_force
2      examine reads a method by the receiver's known type, so a
       method on an object of unknown type from outside the call is
       unknown; reads library calls by their definitions in one table,
       a numpy function with none as unknown; reads a body import only
       through a loaded module on its list of import-pure modules, any
       other as unknown; reads attributes statically, a property,
       descriptor or attribute hook as unknown, and annotation text
       without evaluating it; reads a construction
       by its `__init__` only when no metaclass `__call__`, `__new__`,
       `__del__`, `__setattr__`, `__getattr__` or storing descriptor
       runs, and a copy that may run code as unknown; reads `copy` and
       `out` by position, data by keyword, and arguments handed
       through `*` or `**` to numpy or pandas as unknown; reads a
       nested function's defaults, annotations and decorators in the
       enclosing scope, and a late-bound or generator local result and
       an untracked `next` as unknown; reads text that may reach sympy
       as unknown, "now" given to a date type as a clock read, and
       Decimal arithmetic or comparison with a float as a write to the
       context flags; examines the callables a call is given
=====  ==========================================================

A release raises the number once. Each fix in that release that could
change a verdict adds its own entry under the release's value.
"""
from __future__ import annotations

# :draft the wording of the value-2 rows of the table above
REASONING_VERSION = 2
RULES = REASONING_VERSION  # :draft alias, kept for one release: the old name of REASONING_VERSION


def reasoning_version_in_force() -> int:
    """Intent:
        The reasoning version a fingerprint is made under now: `REASONING_VERSION`, or 0
        while an earlier release's rendering of claim text is
        reproduced (`_scan.uses_legacy_rendering`), so a record written
        that way is the record such a release left.
    """
    from ._scan import uses_legacy_rendering
    return 0 if uses_legacy_rendering() else REASONING_VERSION


rules_in_force = reasoning_version_in_force  # :draft alias, kept for one release: the old name of reasoning_version_in_force
