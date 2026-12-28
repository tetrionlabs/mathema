# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A numpy function is read as pure only when mathema lists it as pure
(a ufunc, or a function on its list of array builders, reductions and
reshapes). numpy's file writers (`save`, `savez`, `savez_compressed`,
`savetxt`, `ndarray.tofile`, `ndarray.dump`, a `memmap` opened for
writing) are writes, its loaders are reads, `numpy.ctypeslib.load_library`
loads native code it cannot read, and any numpy function it has no entry
for is unknown, never pure."""
import pytest

from mathema._examine import examine

np = pytest.importorskip("numpy")


def savez(x):
    np.savez("x.npz", a=np.zeros(3))
    return x


def savez_compressed(x):
    np.savez_compressed("x.npz", a=np.zeros(3))
    return x


def save(x):
    np.save("x.npy", np.zeros(3))
    return x


def tofile(x):
    a = np.zeros(3)
    a.tofile("x.bin")
    return x


def dump(x):
    np.zeros(3).dump("x.pkl")
    return x


def memmap_write(x):
    m = np.memmap("m.bin", dtype="float64", mode="w+", shape=(3,))
    m[:] = 1.0
    m.flush()
    return x


def memmap_default(x):
    np.memmap("m.bin", dtype="float64", shape=(3,))
    return x


def memmap_read(x):
    return np.memmap("m.bin", dtype="float64", mode="r", shape=(3,))[0] + x


def fromfile(x):
    return np.fromfile("x.bin")[0] + x


def load_library(x):
    np.ctypeslib.load_library("libm", ".")
    return x


def no_entry(x):
    return np.show_config()


def pure_numpy(x: float) -> float:
    a = np.linspace(0.0, 1.0, 5)
    b = np.sqrt(np.abs(a)) + np.exp(a)
    return float(np.mean(b) + np.std(b) + np.sum(np.sort(b)) + x)


def _writes(fn) -> list:
    effects = examine(fn)
    return [s.text for s in (*effects.writes, *effects.unknown_writes)]


@pytest.mark.parametrize("fn, said", [
    (savez, "numpy.savez"),
    (savez_compressed, "numpy.savez_compressed"),
    (save, "numpy.save"),
    (tofile, "tofile"),
    (dump, "dump"),
    (memmap_write, "numpy.memmap"),
    (memmap_default, "numpy.memmap"),
], ids=lambda v: getattr(v, "__name__", v))
def test_a_numpy_file_writer_is_a_write(fn, said):
    writes = _writes(fn)
    assert any(said in w for w in writes), writes


@pytest.mark.parametrize("fn", [savez, save, tofile, memmap_write],
                         ids=lambda f: f.__name__)
def test_a_numpy_file_write_names_the_file_kind_and_path(fn):
    effects = examine(fn)
    files = [s for s in effects.writes if s.effect.startswith("files.")]
    assert files, effects.writes
    assert files[0].path, files[0]


@pytest.mark.parametrize("fn", [memmap_read, fromfile],
                         ids=lambda f: f.__name__)
def test_a_numpy_file_reader_is_a_hidden_read(fn):
    effects = examine(fn)
    assert effects.hidden_reads, (effects.writes, effects.unknowns)
    assert not effects.writes


@pytest.mark.parametrize("fn", [load_library, no_entry],
                         ids=lambda f: f.__name__)
def test_a_numpy_function_without_an_entry_is_unknown(fn):
    effects = examine(fn)
    assert effects.unknowns or effects.writes, effects


def test_numpy_functions_on_the_pure_list_stay_pure():
    effects = examine(pure_numpy)
    assert not (effects.writes or effects.hidden_reads or effects.unknowns
                or effects.unknown_writes), effects
