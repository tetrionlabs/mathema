# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""When a key's module does not import, verify says why. A module the
key's own path names that is missing is passed over for a shorter
prefix, matched by whole dotted segments. A missing module the code
imports whose name only starts the key's module name (`aliasprefix_pk`
missing while importing `aliasprefix_pkg.mod`) is the real failure and
is reported.
"""
import sys

from mathema.verify import _import_failure


def _clear(prefix: str) -> None:
    for name in [n for n in sys.modules if n.startswith(prefix)]:
        sys.modules.pop(name, None)


def test_a_missing_import_that_prefixes_the_module_is_reported(tmp_path):
    pkg = tmp_path / "aliasprefix_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "mod.py").write_text("import aliasprefix_pk\n\n\ndef f(x):\n    return x\n")
    try:
        failure = _import_failure("aliasprefix_pkg.mod.f", str(tmp_path))
    finally:
        _clear("aliasprefix_pk")
        sys.path.remove(str(tmp_path))
    assert failure is not None
    assert "aliasprefix_pkg.mod" in failure and "aliasprefix_pk'" in failure, failure


def test_a_missing_module_named_by_the_key_is_passed_over(tmp_path):
    pkg = tmp_path / "aliasprefix_whole"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    try:
        failure = _import_failure("aliasprefix_whole.absent.f", str(tmp_path))
    finally:
        _clear("aliasprefix_whole")
        sys.path.remove(str(tmp_path))
    assert failure is None, failure
