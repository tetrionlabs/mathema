# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A file of the standard library or an installed package is read as a
library file whether its path and the interpreter's library directory
are written through a symbolic link or resolved: an interpreter can
name its standard library through a link (`/opt/homebrew/opt/...`)
while its modules' files carry the resolved path
(`/opt/homebrew/Cellar/...`), and a module of that standard library is
no project source. A file under no library directory, however its path
is written, is project source."""
import os

import pytest

from mathema import _examine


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


@pytest.mark.parametrize("root", ["real_root", "link_root"])
@pytest.mark.parametrize("file", ["real_file", "link_file"])
def test_a_library_file_is_one_however_its_path_is_written(layout, root,
                                                           file):
    roots = _examine._library_roots([layout[root]])
    assert _examine._library_file(layout[file], roots)


@pytest.mark.parametrize("root", ["real_root", "link_root"])
def test_a_file_under_no_library_directory_is_project_source(layout, root):
    roots = _examine._library_roots([layout[root]])
    assert not _examine._library_file(layout["project_file"], roots)


def test_a_standard_library_module_is_not_project_source():
    import random
    assert not _examine._project_module(random)
