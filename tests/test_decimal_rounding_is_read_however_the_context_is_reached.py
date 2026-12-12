# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""A watched point reads the rounding of every decimal context the
computation installs, however the body reaches `localcontext` and
`setcontext`: through the decimal module (`decimal.localcontext`), by a
name bound when the module was imported (`from decimal import
localcontext`, under any alias), or held where no global name reaches
it. A body that clears or writes a context's flags may hide a rounding,
so such a point is not counted. Both hold with the C decimal module and
with the pure-Python one."""
import json
import os
import subprocess
import sys
import textwrap

import pytest

_BODIES = '''
import decimal
from decimal import Context, Decimal, localcontext, setcontext
from decimal import localcontext as entered


def late_bound(x: int):
    with decimal.localcontext(Context(prec=10)):
        return float(Decimal(x) / Decimal(3) * 3)


def early_bound(x: int):
    with localcontext(Context(prec=10)):
        return float(Decimal(x) / Decimal(3) * 3)


def early_bound_alias(x: int):
    with entered(Context(prec=10)):
        return float(Decimal(x) / Decimal(3) * 3)


def early_bound_in_a_list(x: int):
    managers = [localcontext]
    with managers[0](Context(prec=10)):
        return float(Decimal(x) / Decimal(3) * 3)


def early_bound_default(x: int, manager=localcontext):
    with manager(Context(prec=10)):
        return float(Decimal(x) / Decimal(3) * 3)


def early_setcontext(x: int):
    setcontext(Context(prec=10))
    return float(Decimal(x) / Decimal(3) * 3)


def late_bound_exact(x: int):
    with decimal.localcontext(Context(prec=50)):
        return float(Decimal(x) + 1)


def early_bound_exact(x: int):
    with localcontext(Context(prec=50)):
        return float(Decimal(x) + 1)


def clears_flags(x: int):
    r = 1 if Decimal(x) / Decimal(3) * 3 < x else 0
    decimal.getcontext().clear_flags()
    return r


def stores_flags(x: int):
    c = decimal.getcontext()
    r = 1 if Decimal(x) / Decimal(3) * 3 < x else 0
    c.__setattr__("flags", {s: 0 for s in c.flags})
    return r


def writes_flag_items(x: int):
    c = decimal.getcontext()
    r = 1 if Decimal(x) / Decimal(3) * 3 < x else 0
    c.flags[decimal.Inexact] = 0
    c.flags[decimal.Rounded] = 0
    return r


def clears_its_flags_dict(x: int):
    c = decimal.getcontext()
    r = 1 if Decimal(x) / Decimal(3) * 3 < x else 0
    flags = getattr(c, "fl" + "ags")
    for signal in list(flags):
        flags[signal] = 0
    return r


def plain(x: int):
    return 1 if Decimal(x) / Decimal(3) * 3 < x else 0
'''

_CLAIMS = {
    "late_bound": "for x in {1, 4}, f(x) < x",
    "early_bound": "for x in {1, 4}, f(x) < x",
    "early_bound_alias": "for x in {1, 4}, f(x) < x",
    "early_bound_in_a_list": "for x in {1, 4}, f(x) < x",
    "early_bound_default": "for x in {1, 4}, f(x) < x",
    "early_setcontext": "for x in {1, 4}, f(x) < x",
    "late_bound_exact": "for x in {1, 4}, f(x) > x",
    "early_bound_exact": "for x in {1, 4}, f(x) > x",
    "clears_flags": "for x in {1, 4}, f(x) == 1",
    "stores_flags": "for x in {1, 4}, f(x) == 1",
    "writes_flag_items": "for x in {1, 4}, f(x) == 1",
    "clears_its_flags_dict": "for x in {1, 4}, f(x) == 1",
    "plain": "for x in {1, 4}, f(x) == 1",
}

_READ = '''
import decimal
import json
import warnings

import decimal_context_bodies as bodies
from mathema.conjecture import check_conjectures, claim

warnings.simplefilter("ignore")
out = {"pure": "_sign" in vars(decimal.Decimal), "verdicts": {}}
for name, text in json.loads(CLAIMS).items():
    (row,) = check_conjectures(getattr(bodies, name), [claim(text, route="probe")])
    out["verdicts"][name] = row.verdict
    decimal.setcontext(decimal.Context())
print(json.dumps(out))
'''


def _read(directory, pure: bool) -> dict:
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    prelude = "import sys\nsys.modules['_decimal'] = None\n" if pure else ""
    prelude += f"CLAIMS = {json.dumps(json.dumps(_CLAIMS))}\n"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [repo, str(directory), *filter(None, [env.get("PYTHONPATH")])])
    done = subprocess.run([sys.executable, "-c", prelude + _READ],
                          capture_output=True, text=True, env=env, cwd=repo)
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(done.stdout.splitlines()[-1])


@pytest.fixture(scope="module", params=["c", "pure"])
def verdicts(request, tmp_path_factory):
    directory = tmp_path_factory.mktemp("decimal_context")
    (directory / "decimal_context_bodies.py").write_text(textwrap.dedent(_BODIES))
    found = _read(directory, pure=request.param == "pure")
    assert found["pure"] is (request.param == "pure")
    return found["verdicts"]


@pytest.mark.parametrize("name", ["early_bound", "early_bound_alias",
                                  "early_bound_in_a_list", "early_bound_default",
                                  "early_setcontext"])
def test_a_context_installed_through_an_early_bound_name_is_watched(verdicts, name):
    assert verdicts["late_bound"] == "unknown"
    assert verdicts[name] == "unknown", verdicts


def test_an_early_bound_context_that_does_not_round_reads_as_the_late_bound_one(verdicts):
    assert verdicts["late_bound_exact"] in ("holds", "proven"), verdicts
    assert verdicts["early_bound_exact"] == verdicts["late_bound_exact"], verdicts


@pytest.mark.parametrize("name", ["clears_flags", "stores_flags", "writes_flag_items",
                                  "clears_its_flags_dict"])
def test_a_body_that_writes_its_contexts_flags_is_not_held(verdicts, name):
    assert verdicts["plain"] == "unknown"
    assert verdicts[name] not in ("holds", "proven"), verdicts
