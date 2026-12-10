# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""How often `mathema._examine.examine` reports an unknown, over a fixed
set of functions: the functions and methods of nine of mathema's own
modules, and a corpus of small functions calling common libraries
(pathlib, json, re, datetime, numpy, scipy.special, pandas).

Each function counts once per kind of unknown it has. A library the
interpreter cannot import is left out of the corpus, and the report
says so.

Usage, from the repository root::

    uv run python scripts/examine_unknowns.py
    uv run python scripts/examine_unknowns.py --json
    uv run python scripts/examine_unknowns.py --list
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
import re
import sys
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path

#: mathema's own modules in the measurement set
MODULES = ("mathema.identity", "mathema._sampling", "mathema._discontinuities",
           "mathema._shapes", "mathema.reason_codes", "mathema._scan",
           "mathema._rules", "mathema.domain", "mathema._examine")

#: an unknown's kind, by the first pattern its text matches
UNKNOWN_KINDS = (
    ("module_value", r"a value other code can change"),
    ("no_library_entry", r"has no purity entry"),
    ("method_no_entry", r"a method mathema (has no entry for|cannot read)"),
    ("unknown_receiver", r"an object of unknown type"),
    ("calls_argument", r"calls its argument"),
    ("unresolved", r"cannot resolve"),
    ("no_source", r"has no Python source"),
    ("unreadable", r"which mathema cannot read|reads .*__dict__"),
    ("unfollowable", r"an object mathema cannot follow"),
    ("lazy_import", r"imports .* which (is not|was not) loaded"),
    ("seed", r"which may be None"),
    ("cycle", r"did not settle"),
)


def unknown_kind(text: str) -> str:
    """The kind of an unknown, by its text (`UNKNOWN_KINDS`), else
    "other"."""
    for kind, pattern in UNKNOWN_KINDS:
        if re.search(pattern, text):
            return kind
    return "other"


def module_functions(name: str) -> list:
    """Every function and method defined in module `name`, in source
    order."""
    module = importlib.import_module(name)
    found = []
    for value in vars(module).values():
        if inspect.isfunction(value) and value.__module__ == name:
            found.append(value)
        elif inspect.isclass(value) and value.__module__ == name:
            for attr in vars(value).values():
                attr = getattr(attr, "__func__", attr)
                if inspect.isfunction(attr) and attr.__module__ == name:
                    found.append(attr)
    return sorted(found, key=lambda f: (f.__code__.co_filename,
                                        f.__code__.co_firstlineno))


# --- the library corpus: each function calls one library the common way ---

def path_construct(p: str) -> str:
    return Path(p).name


def path_parts(p: str) -> str:
    q = Path(p)
    return q.with_suffix(".bak").stem + q.suffix + str(q.parent / "x")


def path_exists(p: str) -> bool:
    return Path(p).exists()


def path_read(p: str) -> str:
    return Path(p).read_text()


def path_write(p: str, text: str) -> None:
    Path(p).write_text(text)


def path_mkdir(p: str) -> None:
    Path(p).mkdir(parents=True, exist_ok=True)


def path_rename(p: Path, q: str) -> None:
    p.rename(q)


def path_unlink(p: Path) -> None:
    p.unlink()


def json_loads(text: str) -> dict:
    return json.loads(text)


def json_dumps(obj: dict) -> str:
    return json.dumps(obj, sort_keys=True)


def json_dump(obj: dict, p: str) -> None:
    with open(p, "w") as fp:
        json.dump(obj, fp)


def re_compile_match(text: str) -> bool:
    return re.compile(r"\d+").match(text) is not None


def re_search_group(text: str) -> str:
    m = re.search(r"(\w+)", text)
    return m.group(1) if m else ""


def re_sub(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def re_findall(text: str) -> list:
    return re.findall(r"\d", text)


def date_build(y: int, m: int, d: int) -> str:
    return date(y, m, d).isoformat()


def date_shift(d: date, days: int) -> date:
    return d + timedelta(days=days)


def datetime_parse(text: str) -> str:
    return datetime.fromisoformat(text).strftime("%Y")


def datetime_now() -> str:
    return datetime.now().isoformat()


def env_read(name: str) -> str:
    return os.environ.get(name, "")


def env_write(name: str) -> None:
    os.environ[name] = "1"


def change_dir(p: str) -> None:
    os.chdir(p)


def run_shell(cmd: str) -> int:
    return os.system(cmd)


def open_write(p: str) -> None:
    with open(p, "w") as f:
        f.write("x")


CORPUS = [path_construct, path_parts, path_exists, path_read, path_write,
          path_mkdir, path_rename, path_unlink, json_loads, json_dumps,
          json_dump, re_compile_match, re_search_group, re_sub, re_findall,
          date_build, date_shift, datetime_parse, datetime_now, env_read,
          env_write, change_dir, run_shell, open_write]
SKIPPED: list = []

try:
    import numpy as np

    def np_zeros(n: int) -> float:
        return float(np.zeros(n).sum())

    def np_stats(xs: list) -> float:
        a = np.asarray(xs, dtype=float)
        return float(np.mean(a) + np.std(a) + np.median(a))

    def np_linspace(n: int) -> list:
        return np.linspace(0.0, 1.0, n).tolist()

    def np_save(xs: list) -> None:
        np.save("x.npy", np.array(xs))

    def np_savez(xs: list) -> None:
        np.savez("x.npz", a=np.array(xs))

    def np_tofile(xs: list) -> None:
        np.array(xs).tofile("x.bin")

    CORPUS += [np_zeros, np_stats, np_linspace, np_save, np_savez, np_tofile]
except ImportError:
    SKIPPED.append("numpy")

try:
    import scipy.special

    def sp_gamma(x: float) -> float:
        return float(scipy.special.gamma(x))

    def sp_erf(x: float) -> float:
        return float(scipy.special.erf(x) + scipy.special.erfc(x))

    def sp_comb(n: int, k: int) -> float:
        return float(scipy.special.comb(n, k) + scipy.special.binom(n, k))

    def sp_logsumexp(xs: list) -> float:
        return float(scipy.special.logsumexp(xs))

    def sp_expit(x: float) -> float:
        return float(scipy.special.expit(x) + scipy.special.logit(0.5))

    def sp_gammaln(x: float) -> float:
        return float(scipy.special.gammaln(x) + scipy.special.digamma(x))

    def sp_softmax(xs: list) -> list:
        return list(scipy.special.softmax(xs))

    CORPUS += [sp_gamma, sp_erf, sp_comb, sp_logsumexp, sp_expit,
               sp_gammaln, sp_softmax]
except ImportError:
    SKIPPED.append("scipy")

try:
    import pandas as pd

    def pd_frame(d: dict) -> int:
        return len(pd.DataFrame(d))

    def pd_series(xs: list) -> float:
        return float(pd.Series(xs).sum())

    def pd_index(xs: list) -> int:
        return len(pd.Index(xs))

    def pd_concat(a: dict, b: dict) -> int:
        return len(pd.concat([pd.DataFrame(a), pd.DataFrame(b)]))

    def pd_dates(start: str) -> int:
        return len(pd.date_range(start, periods=3))

    def pd_timestamp(text: str) -> int:
        return pd.Timestamp(text).year

    def pd_read_csv(p: str) -> int:
        return len(pd.read_csv(p))

    def pd_to_csv(d: dict, p: str) -> None:
        pd.DataFrame(d).to_csv(p)

    CORPUS += [pd_frame, pd_series, pd_index, pd_concat, pd_dates,
               pd_timestamp, pd_read_csv, pd_to_csv]
except ImportError:
    SKIPPED.append("pandas")


def classify(fn) -> dict:
    """What the examination of `fn` finds: each kind of unknown it has,
    and whether it has a write, a hidden read or an order-sensitive
    step, with each write's and read's effect kind where the site
    names one."""
    from mathema._examine import examine
    found = examine(fn)
    unknowns = sorted({unknown_kind(s.text) for s in found.unknowns})
    effects = sorted({getattr(s, "effect", "") or s.kind
                      for s in (*found.writes, *found.unknown_writes,
                                *found.hidden_reads)})
    return {"name": f"{fn.__module__}.{fn.__qualname__}",
            "unknowns": unknowns,
            "unknown_texts": [s.text for s in found.unknowns],
            "writes": bool(found.writes or found.unknown_writes),
            "hidden_reads": bool(found.hidden_reads),
            "order": bool(found.order_sensitive),
            "effects": effects}


def summary(rows: list) -> dict:
    """The counts over `rows` (`classify`): functions, those with an
    unknown, those with only a module-value unknown, per unknown kind
    and per effect kind the number of functions that have it."""
    kinds: Counter = Counter()
    effects: Counter = Counter()
    for row in rows:
        kinds.update(row["unknowns"])
        effects.update(row["effects"])
    with_unknown = [r for r in rows if r["unknowns"]]
    return {"functions": len(rows),
            "with_unknown": len(with_unknown),
            "only_module_value": sum(r["unknowns"] == ["module_value"]
                                     for r in with_unknown),
            "shown_clean": sum(not (r["unknowns"] or r["writes"]
                                    or r["hidden_reads"] or r["order"])
                               for r in rows),
            "by_kind": dict(sorted(kinds.items(), key=lambda kv: -kv[1])),
            "by_effect": dict(sorted(effects.items(), key=lambda kv: -kv[1]))}


def measure() -> dict:
    """The summary for mathema's own modules and for the library
    corpus, each with its rows."""
    own = [classify(fn) for name in MODULES for fn in module_functions(name)]
    corpus = [classify(fn) for fn in CORPUS]
    return {"own": {"summary": summary(own), "rows": own},
            "corpus": {"summary": summary(corpus), "rows": corpus,
                       "skipped": SKIPPED}}


def _show(title: str, part: dict) -> None:
    s = part["summary"]
    rate = s["with_unknown"] / s["functions"] if s["functions"] else 0.0
    print(f"{title}: {s['functions']} functions, {s['with_unknown']} with "
          f"an unknown ({rate:.0%}), {s['only_module_value']} of them only "
          f"a module-level value; {s['shown_clean']} shown clean")
    for kind, n in s["by_kind"].items():
        print(f"  unknown {kind:<18} {n}")
    for kind, n in s["by_effect"].items():
        print(f"  effect  {kind:<18} {n}")


def main(argv: "list | None" = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--list", action="store_true",
                        help="print each function's unknowns too")
    args = parser.parse_args(argv)
    result = measure()
    if args.json:
        json.dump(result, sys.stdout, indent=1)
        return 0
    _show("mathema modules", result["own"])
    _show("library corpus", result["corpus"])
    if result["corpus"]["skipped"]:
        print("left out (not importable):",
              ", ".join(result["corpus"]["skipped"]))
    if args.list:
        for part in ("own", "corpus"):
            for row in result[part]["rows"]:
                if row["unknowns"] or row["effects"]:
                    print(row["name"], row["effects"], row["unknown_texts"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
