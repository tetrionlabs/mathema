# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A function wrapped by a decorator defined in another file, such as
`@enforce_domain`, is read from the module that defines it: its module's
source file is that module's own, so intent scores the module's own
functions and nothing from the decorator's file."""
import importlib
import os

from mathema.scores import measure


def test_a_wrapped_function_maps_its_module_to_the_module_s_own_file(
        tmp_path, monkeypatch):
    pkg = tmp_path / "wrapshop"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "terms.py").write_text(
        "from mathema import enforce_domain\n\n\n"
        "@enforce_domain({\"term\": {\"1m\", \"3m\"}})\n"
        "def months(term: str) -> int:\n"
        "    \"\"\"The number of months in a deposit term.\"\"\"\n"
        "    return int(term[:-1])\n\n\n"
        "def plain(x: int) -> int:\n"
        "    \"\"\"One more than the number given.\"\"\"\n"
        "    return x + 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    terms = importlib.import_module("wrapshop.terms")
    population = {"wrapshop.terms.months": terms.months,
                  "wrapshop.terms.plain": terms.plain}

    modules = measure._module_files(population)

    assert os.path.realpath(modules["wrapshop.terms"]) == os.path.realpath(
        pkg / "terms.py")
    figures = measure._intent_figures(modules, None)
    assert set(figures) == {"wrapshop.terms.months", "wrapshop.terms.plain"}
