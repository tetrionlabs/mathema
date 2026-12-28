# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A language an adaptor made from an object a dotted path names
(`L[pkg.mod.Case]`) is made once and served again while nothing it
depends on changes: the object the path names, the adaptors loaded,
and the languages registered. A sweep asks for the language at every
point, so making it again each time costs more than the function under
test. When the object, the adaptors or a registration change, it is
made again."""
import sys
import types

import mathema.languages as languages


class _Made:
    kind = "row"
    level = "schema"

    def __init__(self, obj):
        self.obj = obj
        self.name = "made"

    def contains(self, v):
        return True

    def explain(self, v):
        return None

    def sample(self, rng):
        return 0

    def members(self, limit):
        return None

    def hazards(self):
        return ()

    def outside(self, rng):
        return None

    def shrink(self, v):
        return ()

    def fields(self):
        return None

    def render(self, ascii_mode=True):
        return "L[made]"

    def to_json(self):
        return {}


class _Entry:
    def __init__(self, name, obj):
        self.name, self.value, self._obj = name, f"pkg.mod:{name}", obj

    def load(self):
        return self._obj


def _install(monkeypatch):
    mod = types.ModuleType("made_once_mod")

    class Case:
        pass

    mod.Case = Case
    sys.modules["made_once_mod"] = mod
    calls = []

    def adapt(obj):
        if isinstance(obj, type) and obj.__name__ == "Case":
            calls.append(obj)
            return _Made(obj)
        return None

    monkeypatch.setattr(languages, "_discovered_adaptors", lambda: (_Entry("made", adapt),))
    languages._loaded_adaptors.cache_clear()
    return mod, calls


def test_the_language_is_made_once_for_many_asks(monkeypatch):
    mod, calls = _install(monkeypatch)
    try:
        first = languages.resolve_language("made_once_mod.Case")
        for _ in range(50):
            assert languages.resolve_language("made_once_mod.Case") is first
        assert len(calls) == 1
    finally:
        sys.modules.pop("made_once_mod", None)
        languages._loaded_adaptors.cache_clear()


def test_a_new_object_under_the_path_is_made_again(monkeypatch):
    mod, calls = _install(monkeypatch)
    try:
        first = languages.resolve_language("made_once_mod.Case")

        class Case:
            pass

        mod.Case = Case
        second = languages.resolve_language("made_once_mod.Case")
        assert second is not first and second.obj is Case
        assert len(calls) == 2
    finally:
        sys.modules.pop("made_once_mod", None)
        languages._loaded_adaptors.cache_clear()


def test_new_adaptors_or_a_registration_make_it_again(monkeypatch):
    mod, calls = _install(monkeypatch)
    try:
        languages.resolve_language("made_once_mod.Case")
        languages._loaded_adaptors.cache_clear()
        languages.resolve_language("made_once_mod.Case")
        assert len(calls) == 2
        languages.register_language("made_once_other", _Made(None))
        languages.unregister_language("made_once_other")
        languages.resolve_language("made_once_mod.Case")
        assert len(calls) == 3
    finally:
        sys.modules.pop("made_once_mod", None)
        languages._loaded_adaptors.cache_clear()
