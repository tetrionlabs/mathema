# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A library directory is read both as the interpreter writes it and
with its symbolic links resolved: an interpreter can name its standard
library through a link (`/opt/homebrew/opt/...`) while its modules'
files carry the resolved path (`/opt/homebrew/Cellar/...`), and a
module of that standard library is no project source. A file is read by
its own path as written, never resolved: a project module reached
through a link into a library directory is project source, and its
effects are read as a project's are. A file under no library directory
is project source."""
import importlib
import os
import sys

import pytest

from mathema import _examine
from mathema.conjecture import check_conjectures, claim


@pytest.fixture
def layout(tmp_path):
    real = tmp_path / "Cellar" / "lib"
    (real / "pkg").mkdir(parents=True)
    module = real / "pkg" / "mod.py"
    module.write_text("x = 1\n")
    link = tmp_path / "opt"
    try:
        os.symlink(tmp_path / "Cellar", link)
    except (OSError, NotImplementedError):
        pytest.skip("this file system makes no symbolic links")
    project = tmp_path / "project"
    project.mkdir()
    (project / "own.py").write_text("y = 2\n")
    return {"real_root": str(real), "link_root": str(link / "lib"),
            "real_file": str(module),
            "link_file": str(link / "lib" / "pkg" / "mod.py"),
            "project_file": str(project / "own.py")}


@pytest.mark.parametrize("root, file, library", [
    ("real_root", "real_file", True),
    ("link_root", "real_file", True),
    ("link_root", "link_file", True),
    # the file's path as written lies under no spelling of the root
    ("real_root", "link_file", False),
])
def test_a_file_is_a_library_file_by_its_path_as_written(layout, root, file,
                                                         library):
    roots = _examine._library_roots([layout[root]])
    assert _examine._library_file(layout[file], roots) is library


@pytest.mark.parametrize("root", ["real_root", "link_root"])
def test_a_file_under_no_library_directory_is_project_source(layout, root):
    roots = _examine._library_roots([layout[root]])
    assert not _examine._library_file(layout["project_file"], roots)


def test_a_standard_library_module_is_not_project_source():
    import random
    assert not _examine._project_module(random)


_LINKED = '''
SEEN = []


class V:
    def __init__(self, n):
        self.n = n

    def __add__(self, other):
        SEEN.append(other)
        return self.n
'''

_CALLER = '''
import linkedpkg

ONE = linkedpkg.V(1)


def adds_held(x: int):
    return ONE + x
'''


def test_a_project_module_linked_into_a_library_directory_is_read_as_project(
        tmp_path, monkeypatch):
    site = tmp_path / "site"
    (site / "realpkg").mkdir(parents=True)
    (site / "realpkg" / "__init__.py").write_text(_LINKED)
    project = tmp_path / "proj"
    project.mkdir()
    try:
        os.symlink(site / "realpkg", project / "linkedpkg")
    except (OSError, NotImplementedError):
        pytest.skip("this file system makes no symbolic links")
    (project / "linked_caller.py").write_text(_CALLER)
    monkeypatch.setattr(_examine, "_INSTALLED",
                        _examine._library_roots([str(site)]))
    monkeypatch.syspath_prepend(str(project))
    for name in ("linkedpkg", "linked_caller"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    importlib.invalidate_caches()
    try:
        caller = importlib.import_module("linked_caller")
        # V.__add__ writes to the module-level SEEN of its own module
        (p,) = check_conjectures(caller.adds_held,
                                 [claim("is_state_safe(f)")])
        assert p.verdict == "falsified", (p.verdict, p.note, p.sketch)
    finally:
        for name in ("linkedpkg", "linked_caller"):
            sys.modules.pop(name, None)
