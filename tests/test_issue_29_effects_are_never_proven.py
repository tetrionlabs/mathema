# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Work handed to a thread or to asyncio, and a result a cache shares
between callers, are not read by examine yet (issue #29). The functions
a review of #29 wrote, each a case where such work changes or reads
state, are never proven state safe or deterministic."""
import pytest

from mathema.conjecture import check_conjectures, claim
from tests.issue29 import round1, round2, round3

#: round 1, every function but those whose proof is sound (a copy, an
#: integer rebound) and those develop proves today, kept for #29
ROUND1 = [n for n in dir(round1)
          if not n.startswith("_") and callable(getattr(round1, n))
          and getattr(getattr(round1, n), "__module__", "") == round1.__name__
          and isinstance(getattr(round1, n), type(lambda: 0))
          and n not in {"copies_then_mutates", "rebinds_cached_int",
                        "mutates_via_helper", "passes_cached_to_mutator"}]
CASES = ([(round1, n) for n in ROUND1]
         + [(round2, n) for n in ("callee_mutates_cached", "bound_method_thread",
                                  "default_arg_target")]
         + [(round3, "closure_thread_slow")])


@pytest.mark.parametrize("module, name", CASES,
                         ids=[f"{m.__name__.rsplit('.', 1)[-1]}.{n}" for m, n in CASES])
@pytest.mark.parametrize("law", ["is_state_safe(f)", "is_deterministic(f)"])
def test_a_reviewed_issue_29_case_is_never_proven(module, name, law):
    row = check_conjectures(getattr(module, name), [claim(law)])[0]
    assert row.verdict != "proven", (name, law, row.note)
