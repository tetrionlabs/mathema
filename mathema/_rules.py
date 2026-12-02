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
