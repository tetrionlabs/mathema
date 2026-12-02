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
=====  ==========================================================

A release raises the number once. Each fix in that release that could
change a verdict adds its own entry under the release's value.
"""
from __future__ import annotations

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
