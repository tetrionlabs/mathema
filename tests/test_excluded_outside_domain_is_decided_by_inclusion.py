# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""`excluded_outside_domain(x)` for a function behind `enforce_domain`
is decided by whether the enforced domain lies inside the claimed one:
proven when it does, and otherwise falsified at a point the wrapper
admits outside the claim's domain, run there. Each end counts as the
number it is, so a wrapper admitting a closed end the claim leaves out
admits a point outside the claim. Issue #129."""
import pytest

from mathema._devtools import verdict_families as V
from mathema.authoring import enforce_domain
from mathema.conjecture import check_conjectures, claim


@enforce_domain({"x": "[0, 100]"})
def doubles(x):
    return x * 2.0


@enforce_domain({"x": "[0, 1.000001]"})
def doubles_a_little_wider(x):
    return x * 2.0


@enforce_domain({"x": "[0, 1]"})
def doubles_on_the_unit_interval(x):
    return x * 2.0


def _row(fn, law):
    return check_conjectures(fn, [claim(law)])[0]


@pytest.mark.parametrize("fn", [doubles, doubles_a_little_wider],
                         ids=lambda f: f.__name__)
def test_a_wider_wrapper_falsifies_at_a_point_it_admits(fn):
    row = _row(fn, "for x in [0, 1], excluded_outside_domain(x)")
    assert row.verdict == "falsified", (row.verdict, row.route, row.note)
    assert "accepted" in (row.counterexample or ""), row.counterexample


@pytest.mark.parametrize("claimed", ["(0, 1)", "[0, 1)", "(0, 1]"])
def test_a_closed_end_the_claim_leaves_out_falsifies(claimed):
    row = _row(doubles_on_the_unit_interval,
               f"for x in {claimed}, excluded_outside_domain(x)")
    assert row.verdict == "falsified", (row.verdict, row.route, row.note)


@pytest.mark.parametrize("claimed", ["[0, 1]", "[-1, 2]", "R"])
def test_a_wrapper_inside_the_claim_proves_it(claimed):
    row = _row(doubles_on_the_unit_interval,
               f"for x in {claimed}, excluded_outside_domain(x)")
    assert row.verdict == "proven", (row.verdict, row.route, row.note)


ENFORCED = [c for c in V.cases_of(["enforced"])]


@pytest.mark.parametrize("case", ENFORCED, ids=[c.name for c in ENFORCED])
def test_no_enforced_family_row_holds_where_a_call_contradicts_it(case,
                                                                  monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(V.REPO_ROOT))
    outcome = V.check_case(case)
    found = V.judge(case, outcome,
                    V.ground_truth(case, V._witness_points(case, [outcome])))
    assert found.status not in (V.CONTRADICTED, V.CONTRADICTED_HOLDS), \
        f"{case.name}: {found.reason}"


@enforce_domain({"x": "R"})
def doubles_any_real(x):
    return x * 2.0


def test_the_witness_outside_the_integers_is_no_integer():
    row = _row(doubles_any_real, "for x in Z, excluded_outside_domain(x)")
    assert row.verdict == "falsified", (row.verdict, row.note)
    value = float((row.counterexample or "").split("=", 1)[1].split()[0])
    assert not value.is_integer(), row.counterexample
