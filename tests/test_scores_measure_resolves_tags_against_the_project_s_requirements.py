# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A measurement resolves a function's tags against the project's
requirements documents: a `reqs.md` or `policy.md` at the project root or
in the directory of a measured module. A tag whose heading is in one of
them resolves, so its function's tags item earns full credit."""
from mathema.scores import measure


def test_tags_named_in_reqs_and_policy_documents_resolve(tmp_path):
    pkg = tmp_path / "tagshop"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "prices.py").write_text(
        "def with_vat(net: float) -> float:\n"
        "    \"\"\"The net price with the shop's tax added, per #inv-01\n"
        "    and #pricing-rule.\"\"\"\n"
        "    return net * 1.2\n")
    (pkg / "reqs.md").write_text(
        "# Requirements\n\n## INV-01: totals never negative\n")
    (tmp_path / "policy.md").write_text(
        "# Policy\n\n## pricing-rule: tax is added once\n")

    m = measure.measure(str(tmp_path), ignore_current=True, cache=False)

    intent = m.functions["tagshop.prices.with_vat"].scores["intent"]
    # statement, signature and tags each earn 1 and raises does not apply;
    # the module and package state nothing, at weights 1/4 and 1/16
    assert intent.state == "measured"
    assert intent.value == 1.0 / (1 + 0.25 + 0.0625)
