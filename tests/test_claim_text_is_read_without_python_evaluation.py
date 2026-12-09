# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Text from a claim, a claims file, a policy row or a family's witness
is never run as Python. A premise is checked against the claim grammar's
expressions when the claim is read and is evaluated over its syntax
tree, where a call names a function of the environment and never a
method of a value. A name is a dunder whatever characters spell it. A
number given as text is read as a number only. A child process the
checks start gets only the environment variables it needs."""
import os

import pytest

from mathema.conjecture import InvalidConjecture, check_conjectures, claim


def _frame_payload(marker: str, tail: str = "1") -> str:
    return ("[[l.append((w.gi_frame.f_back.f_back.f_globals for w in l)), "
            "[*l[0]][0]['__builtins__']['__import__']('os').system('touch "
            + marker + "')] for l in [[]]] and " + tail)


def _generator_payload(marker: str) -> str:
    return ("(S for S in [1]).gi_frame.f_builtins['__import__']('os')"
            ".system('touch " + marker + "')")


def drops(xs: list[float]) -> float:
    return sum(v for v in xs if v == v)


# --- policy premises ----------------------------------------------------------

def test_a_policy_premise_is_not_evaluated_as_python(tmp_path):
    from mathema.policy import _premise_holds
    marker = str(tmp_path / "m")
    assert _premise_holds(_frame_payload(marker), {"x": 1.0}) is False
    assert not os.path.exists(marker)


@pytest.mark.parametrize("word", ["drops", "propagates"])
def test_a_policy_claim_with_a_premise_outside_the_grammar_is_refused(tmp_path, word):
    marker = str(tmp_path / "m")
    with pytest.raises(InvalidConjecture):
        check_conjectures(drops, [claim(
            f"assuming {_frame_payload(marker, 'count(xs) >= 0')}, "
            f"missing(f, xs) {word}")])
    assert not os.path.exists(marker)


def test_a_policy_premise_in_the_grammar_still_reads():
    from mathema.policy import _premise_holds
    assert _premise_holds("len(xs) >= 1", {"xs": [1.0, 2.0]}) is True
    assert _premise_holds("len(xs) > 5", {"xs": [1.0]}) is False


# --- dunder names, however spelled --------------------------------------------

LOOKALIKES = ["＿", "︳", "︴", "﹍", "﹎", "﹏"]


@pytest.mark.parametrize("u", LOOKALIKES)
def test_a_dunder_spelled_with_lookalike_underscores_is_a_dunder(u):
    from mathema._scan import dunder_name
    from mathema.policy import _premise_holds
    d = lambda n: "_" + u + n + "__"  # noqa: E731
    text = f"len(().{d('class')}.{d('base')}.{d('subclasses')}()) > 0"
    assert dunder_name(text) is not None
    assert _premise_holds(text, {"x": 1.0}) is False
    with pytest.raises(InvalidConjecture):
        claim(f"assuming {text}, missing(f, xs) drops")


# --- the restricted evaluation --------------------------------------------------

class _Writes:
    """A value whose methods write the file they are given, as an
    array's `tofile` and `dump` do."""

    def tofile(self, path):
        open(path, "w").close()

    dump = tofile


def test_the_restricted_evaluation_calls_no_method_of_a_value(tmp_path):
    from mathema._linalg_eval import FUNCTIONS
    from mathema._restricted_eval import evaluate
    out = str(tmp_path / "written")
    env = {**FUNCTIONS, "A": _Writes(), "s": "abc"}
    for source in (f"A.tofile('{out}')", f"A.dump('{out}')", "s.join(['a', 'b'])"):
        with pytest.raises(ValueError):
            evaluate(source, dict(env))
    assert not os.path.exists(out)


def test_type_in_a_claim_takes_one_value_and_builds_no_class():
    from mathema._restricted_eval import evaluate
    from mathema.conjecture import _SAFE_FUNCS
    assert evaluate("type(x) == type(y)", {**_SAFE_FUNCS, "x": 1.0, "y": 2.0}) is True
    with pytest.raises(Exception):
        evaluate("type('C', (), {})", dict(_SAFE_FUNCS))
    with pytest.raises(ValueError):
        evaluate("type(x).fromhex('0x1p3')", {**_SAFE_FUNCS, "x": 1.0})


def test_a_recorded_tree_outlives_many_others():
    from mathema._restricted_eval import evaluate, register_tree
    import ast
    first_tree = ast.parse("x + 1", mode="eval")
    first = compile(first_tree, "<t>", "eval")
    register_tree(first, first_tree)
    kept = []
    for i in range(5000):
        tree = ast.parse(f"x + {i + 2}", mode="eval")
        code = compile(tree, "<t>", "eval")
        kept.append(code)
        register_tree(code, tree)
    assert evaluate(first, {"x": 1}) == 2


# --- numbers given as text ----------------------------------------------------

@pytest.mark.parametrize("site", ["exact_argument", "hints", "pole_safety"])
def test_a_number_given_as_text_is_read_as_a_number_only(tmp_path, site):
    from mathema.gates import _exact_argument
    from mathema.probing import _hints_from_points, _pole_safety
    marker = str(tmp_path / "m")
    text = _generator_payload(marker) + " + 1"
    if site == "exact_argument":
        with pytest.raises(ValueError):
            _exact_argument(text)
    elif site == "hints":
        assert _hints_from_points([{"variable": "x", "at": text}])[0] == {}
    else:
        assert _pole_safety((0.0, 1.0), [{"at": text}])[0] == "undecided"
    assert not os.path.exists(marker)


def test_a_number_given_as_text_still_reads():
    from fractions import Fraction

    import sympy

    from mathema.gates import _exact_argument
    from mathema.probing import _hints_from_points, _pole_safety
    assert _exact_argument("3/10") == Fraction(3, 10)
    assert _exact_argument("sqrt(2)") == sympy.sqrt(2)
    assert _exact_argument("pi/2") == sympy.pi / 2
    hints, _ = _hints_from_points([{"variable": "x", "at": "-1/2"},
                                   {"variable": "x", "at": "sqrt(5)/2 - 1/2"}])
    assert hints["x"] == pytest.approx([-0.5, 5 ** 0.5 / 2 - 0.5])
    assert _pole_safety((0.0, 1.0), [{"at": "1/2"}])[0] == "falsified"


# --- the child's environment ----------------------------------------------------

CREDENTIALS = ["AWS_SECRET_ACCESS_KEY", "DATABASE_URL", "REDIS_URL", "SENTRY_DSN",
               "DB_PASS", "MYSQL_PWD", "PGPASSFILE", "CI_JOB_JWT", "PIP_INDEX_URL",
               "HTTPS_PROXY", "NETRC", "GNUPGHOME", "CLIENT_PEM", "APP_PRIVKEY",
               "MY_APP_SESSION_MODE", "MATHEMA_TEST_MARKER_TOKEN"]
LOADERS = ["PYTHONPATH", "LD_PRELOAD", "DYLD_INSERT_LIBRARIES", "PYTHONSTARTUP",
           "PYTHONWARNINGS", "PYTHONHOME"]
KEPT = ["PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "OMP_NUM_THREADS",
        "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "SYSTEMROOT"]


def test_the_child_environment_holds_only_what_it_needs():
    from mathema._contained import scrubbed_environment
    parent = {n: "v" for n in CREDENTIALS + LOADERS + KEPT}
    env = scrubbed_environment(parent, "/fresh")
    for name in CREDENTIALS + LOADERS:
        assert name not in env, name
    for name in KEPT:
        assert env.get(name) == "v", name
    assert env["HOME"] == env["TMPDIR"] == "/fresh"


@pytest.mark.parametrize("text", ["9**9**9", "factorial(10**7)", "2**(10**8)",
                                  "factorial(factorial(20))"])
def test_a_number_given_as_text_too_large_to_build_is_not_read(text):
    from mathema._number_text import number_text_problem
    assert number_text_problem(text) is not None


def test_the_child_environment_keeps_only_the_real_locale_names():
    import sys

    from mathema._contained import scrubbed_environment
    parent = {"LC_ALL": "C", "LC_CTYPE": "C", "LC_TIME": "C", "LC_SECRET_TOKEN": "x",
              "LC_IDENTIFICATION": "x", "lc_all": "x", "path": "x", "LANGUAGE": "en"}
    env = scrubbed_environment(parent, "/fresh")
    for name in ("LC_ALL", "LC_CTYPE", "LC_TIME", "LANGUAGE"):
        assert env.get(name) == parent[name], name
    for name in ("LC_SECRET_TOKEN", "LC_IDENTIFICATION"):
        assert name not in env, name
    if sys.platform != "win32":
        assert "lc_all" not in env and "path" not in env


def test_a_claims_file_refuses_a_policy_premise_claim_refuses(tmp_path):
    from mathema.spec import ClaimsFileError, validate_claims_file
    marker = str(tmp_path / "m")
    stmt = f"assuming {_frame_payload(marker, 'count(xs) >= 0')}, missing(f, xs) drops"
    with pytest.raises(InvalidConjecture):
        claim(stmt)
    with pytest.raises(ClaimsFileError):
        validate_claims_file({"pkg.mod.g": {"claims": [{"statement": stmt}]}},
                             "claims/x.claims.yaml")
    assert not os.path.exists(marker)
