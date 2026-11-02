# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Reading a project's pytest assertions as claims about its functions."""
import sys
import textwrap

import pytest

from mathema.claims_from_tests import InferredClaim, Refusal, earlier_statement_notes, read_tests
from mathema.conjecture import claim

PRICES = '''
import math


class BillingError(ValueError):
    pass


def discounted(price: float, rate: float) -> float:
    if not 0 <= rate <= 1:
        raise BillingError("rate out of range")
    return price * (1 - rate)


def mean(xs: list) -> float:
    return sum(xs) / len(xs)


def safe_sqrt(x: float) -> float:
    if x < 0:
        raise ValueError("negative")
    return math.sqrt(x)


class Account:
    def __init__(self, balance):
        self.balance = balance

    def withdraw(self, amount):
        return self.balance - amount
'''


@pytest.fixture
def project(tmp_path):
    """A project with one package of pure functions and a tests folder;
    returns a writer for one test file's source and the project root."""
    before = set(sys.modules)
    pkg = tmp_path / "billing"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("from .prices import discounted as discounted\n")
    (pkg / "prices.py").write_text(PRICES)
    (tmp_path / "tests").mkdir()

    def write(source: str, name: str = "test_prices.py") -> str:
        path = tmp_path / "tests" / name
        path.write_text(textwrap.dedent(source))
        return str(tmp_path)

    yield write
    for name in set(sys.modules) - before:
        if name == "billing" or name.startswith("billing."):
            del sys.modules[name]


def read(root: str):
    return read_tests(["tests"], root=root)


def laws(reading) -> list:
    return [(c.key, c.name, c.law) for c in reading.claims]


def reasons(reading) -> list:
    return [(r.nodeid, r.line, r.reason) for r in reading.refusals]


def test_a_ground_assertion_reads_as_a_ground_claim_about_the_called_function(project):
    root = project('''\
        from billing.prices import discounted


        def test_discounted():
            assert discounted(100.0, 0.25) == 75.0
        ''')
    reading = read(root)
    assert reading.claims == (InferredClaim(
        key="billing.prices.discounted", name="test_discounted_1",
        law="f(100.0, 0.25) == 75.0",
        inferred_from=("tests/test_prices.py::test_discounted:5",)),)
    assert reading.refusals == ()


def test_the_function_resolves_through_every_import_spelling_to_its_defining_key(project):
    root = project('''\
        import billing
        import billing.prices
        import billing.prices as bp
        from billing import discounted
        from billing import prices
        from billing.prices import discounted as cut


        def test_spellings():
            assert discounted(10.0, 0.5) == 5.0
            assert cut(10.0, 0.5) == 5.0
            assert bp.discounted(8.0, 0.5) == 4.0
            assert prices.discounted(6.0, 0.5) == 3.0
            assert billing.prices.discounted(4.0, 0.5) == 2.0
            assert billing.discounted(2.0, 0.5) == 1.0
        ''')
    reading = read(root)
    assert {c.key for c in reading.claims} == {"billing.prices.discounted"}
    assert [c.law for c in reading.claims] == [
        "f(10.0, 0.5) == 5.0", "f(8.0, 0.5) == 4.0", "f(6.0, 0.5) == 3.0",
        "f(4.0, 0.5) == 2.0", "f(2.0, 0.5) == 1.0"]
    assert reading.refusals == ()


def test_an_import_inside_the_test_function_binds_the_name_too(project):
    root = project('''\
        def test_local_import():
            from billing.prices import mean
            assert mean([1, 2, 3]) == 2
        ''')
    assert laws(read(root)) == [("billing.prices.mean", "test_local_import_1", "f([1, 2, 3]) == 2")]


def test_the_expected_value_on_the_left_is_written_call_first_and_merges_with_its_mirror(project):
    root = project('''\
        from billing.prices import discounted


        def test_left():
            assert 75.0 == discounted(100.0, 0.25)
            assert discounted(100.0, 0.25) == 75.0
        ''')
    assert [(c.name, c.law, c.inferred_from) for c in read(root).claims] == [
        ("test_left_1", "f(100.0, 0.25) == 75.0",
         ("tests/test_prices.py::test_left:5", "tests/test_prices.py::test_left:6"))]


def test_keyword_arguments_negative_and_container_literals_are_kept_as_written(project):
    root = project('''\
        from billing.prices import discounted, mean


        def test_literals():
            assert discounted(price=-4.0, rate=0.5) == -2.0
            assert mean((1, 2, 3, 4)) == 2.5
            assert mean([-1e-3, 1e-3]) == 0
        ''')
    assert [c.law for c in read(root).claims] == [
        "f(price=-4.0, rate=0.5) == -2.0", "f((1, 2, 3, 4)) == 2.5", "f([-1e-3, 1e-3]) == 0"]


def test_an_ordering_against_a_literal_reads_with_its_relation(project):
    root = project('''\
        from billing.prices import discounted, safe_sqrt


        def test_orderings():
            assert safe_sqrt(4.0) > 0
            assert safe_sqrt(4.0) >= 2
            assert discounted(10.0, 0.1) < 10.0
            assert discounted(10.0, 0.1) <= 9.0
            assert 0 < safe_sqrt(2.0)
            assert 9.0 >= discounted(10.0, 0.2)
        ''')
    assert [c.law for c in read(root).claims] == [
        "f(4.0) > 0", "f(4.0) >= 2", "f(10.0, 0.1) < 10.0", "f(10.0, 0.1) <= 9.0", "f(2.0) > 0",
        "f(10.0, 0.2) <= 9.0"]


def test_not_equal_reads_call_first_and_merges_with_its_mirror(project):
    root = project('''\
        from billing.prices import safe_sqrt


        def test_differs():
            assert safe_sqrt(4.0) != 3.0
            assert 3.0 != safe_sqrt(4.0)
        ''')
    assert [(c.law, c.inferred_from) for c in read(root).claims] == [
        ("f(4.0) != 3.0", ("tests/test_prices.py::test_differs:5", "tests/test_prices.py::test_differs:6"))]


def test_a_chain_against_literals_reads_ascending_and_merges_with_its_descending_mirror(project):
    root = project('''\
        from billing.prices import discounted, safe_sqrt


        def test_between():
            assert 0 <= discounted(5.0, 0.5) <= 5.0
            assert 5.0 >= discounted(5.0, 0.5) >= 0
            assert 1 < safe_sqrt(4.0) < 3 <= 3
            assert safe_sqrt(9.0) < 4 < 5
            assert 0 < safe_sqrt(4.0) > 1
            assert 0 < safe_sqrt(4.0) == 2.0
            assert 0 < safe_sqrt(4.0) < safe_sqrt(16.0)
        ''')
    reading = read(root)
    assert [(c.law, c.inferred_from) for c in reading.claims] == [
        ("0 <= f(5.0, 0.5) <= 5.0",
         ("tests/test_prices.py::test_between:5", "tests/test_prices.py::test_between:6")),
        ("1 < f(4.0) < 3 <= 3", ("tests/test_prices.py::test_between:7",)),
        ("f(9.0) < 4 < 5", ("tests/test_prices.py::test_between:8",)),
    ]
    assert reasons(reading) == [
        ("tests/test_prices.py::test_between", 9, "a chain that changes direction is not read"),
        ("tests/test_prices.py::test_between", 10, "a chain with `==` or `!=` is not read"),
        ("tests/test_prices.py::test_between", 11, "a chain with more than one call is not read"),
    ]


def test_approx_reads_as_pytests_own_absolute_allowance_at_the_expected_value(project):
    root = project('''\
        import pytest
        from pytest import approx
        from billing.prices import discounted, safe_sqrt


        def test_close():
            assert safe_sqrt(2.0) == pytest.approx(1.4142135)
            assert discounted(1.0, 0.3) == approx(0.7, rel=1e-9)
            assert discounted(1.0, 0.3) == approx(0.7, abs=1e-3)
            assert approx(0.0) == discounted(0.0, 0.3)
            assert discounted(-1.0, 0.5) == pytest.approx(-0.5)
        ''')
    assert [c.law for c in read(root).claims] == [
        "abs(f(2.0) - 1.4142135) <= 1.4142135e-6",
        "abs(f(1.0, 0.3) - 0.7) <= 7e-10",
        "abs(f(1.0, 0.3) - 0.7) <= 1e-3",
        "abs(f(0.0, 0.3) - 0.0) <= 1e-12",
        "abs(f(-1.0, 0.5) - (-0.5)) <= 5e-7"]


def test_approx_with_both_rel_and_abs_allows_the_larger_at_the_expected_value(project):
    root = project('''\
        from pytest import approx
        from billing.prices import discounted


        def test_both():
            assert discounted(1.0, 0.3) == approx(0.7, rel=1e-6, abs=1e-9)
            assert discounted(2.0, 0.3) == approx(1.4, rel=1e-12, abs=1e-9)
        ''')
    reading = read(root)
    assert [c.law for c in reading.claims] == [
        "abs(f(1.0, 0.3) - 0.7) <= 7e-7", "abs(f(2.0, 0.3) - 1.4) <= 1e-9"]
    assert reading.refusals == ()


def test_pytest_raises_around_one_statement_reads_as_a_raises_claim(project):
    root = project('''\
        import pytest
        from billing.prices import BillingError, discounted, safe_sqrt


        def test_raises():
            with pytest.raises(ValueError):
                safe_sqrt(-1.0)
            with pytest.raises(BillingError):
                discounted(100.0, 2.0)
            pytest.raises(ValueError, safe_sqrt, -4.0)
        ''')
    reading = read(root)
    assert laws(reading) == [
        ("billing.prices.safe_sqrt", "test_raises_1", "raises(f(-1.0), ValueError)"),
        ("billing.prices.discounted", "test_raises_2", "raises(f(100.0, 2.0), BillingError)"),
        ("billing.prices.safe_sqrt", "test_raises_3", "raises(f(-4.0), ValueError)")]
    assert [c.inferred_from for c in reading.claims] == [
        ("tests/test_prices.py::test_raises:6",), ("tests/test_prices.py::test_raises:8",),
        ("tests/test_prices.py::test_raises:10",)]


def test_an_exception_the_functions_module_does_not_bind_is_named_by_its_dotted_path(project, tmp_path):
    (tmp_path / "billing" / "errors.py").write_text("class LedgerError(Exception):\n    pass\n")
    (tmp_path / "billing" / "ledger.py").write_text(
        "from billing import errors\n\n\ndef post(amount: float) -> float:\n"
        "    if amount < 0:\n        raise errors.LedgerError(amount)\n    return amount\n")
    root = project('''\
        import pytest
        from billing.errors import LedgerError
        from billing.ledger import post
        from billing.prices import mean


        def test_raises():
            with pytest.raises(LedgerError):
                post(-1.0)
            with pytest.raises(ZeroDivisionError):
                mean([])
        ''')
    assert [(c.key, c.law) for c in read(root).claims] == [
        ("billing.ledger.post", "raises(f(-1.0), billing.errors.LedgerError)"),
        ("billing.prices.mean", "raises(f([]), ZeroDivisionError)")]


def test_raises_with_match_reads_without_the_message_and_other_raises_shapes_are_refused(project):
    root = project('''\
        import pytest
        from billing.prices import safe_sqrt


        def test_raises():
            with pytest.raises(ValueError, match="negative"):
                safe_sqrt(-1.0)
            with pytest.raises(ValueError):
                safe_sqrt(4.0)
                safe_sqrt(-1.0)
            with pytest.raises((ValueError, TypeError)):
                safe_sqrt(-1.0)
            with pytest.raises(ValueError) as info:
                safe_sqrt(-1.0)
        ''')
    reading = read(root)
    assert [(c.law, c.inferred_from) for c in reading.claims] == [
        ("raises(f(-1.0), ValueError)",
         ("tests/test_prices.py::test_raises:6", "tests/test_prices.py::test_raises:13"))]
    assert reasons(reading) == [
        ("tests/test_prices.py::test_raises", 8,
         "pytest.raises around more than one statement"),
        ("tests/test_prices.py::test_raises", 11,
         "pytest.raises with more than one exception type"),
    ]


def test_each_literal_parametrize_row_reads_as_its_own_claim(project):
    root = project('''\
        import pytest
        from billing.prices import discounted


        @pytest.mark.parametrize("price, rate, expected", [
            (100.0, 0.25, 75.0),
            (10.0, 0.5, 5.0),
            pytest.param(8.0, 0.5, 4.0, id="eight"),
        ])
        def test_rows(price, rate, expected):
            assert discounted(price, rate) == expected
            assert discounted(price, rate) <= price


        @pytest.mark.parametrize(("x",), [(1.0,), (2.0,)])
        def test_single(x):
            assert discounted(x, 0.0) == x


        @pytest.mark.parametrize("x", [3.0, -3.0])
        def test_scalar_rows(x):
            assert discounted(x, 1.0) == 0.0
        ''')
    reading = read(root)
    assert [(c.name, c.law) for c in reading.claims] == [
        ("test_rows_1_r1", "f(100.0, 0.25) == 75.0"),
        ("test_rows_1_r2", "f(10.0, 0.5) == 5.0"),
        ("test_rows_1_r3", "f(8.0, 0.5) == 4.0"),
        ("test_rows_2_r1", "f(100.0, 0.25) <= 100.0"),
        ("test_rows_2_r2", "f(10.0, 0.5) <= 10.0"),
        ("test_rows_2_r3", "f(8.0, 0.5) <= 8.0"),
        ("test_single_1_r1", "f(1.0, 0.0) == 1.0"),
        ("test_single_1_r2", "f(2.0, 0.0) == 2.0"),
        ("test_scalar_rows_1_r1", "f(3.0, 1.0) == 0.0"),
        ("test_scalar_rows_1_r2", "f(-3.0, 1.0) == 0.0"),
    ]
    assert reading.claims[0].inferred_from == ("tests/test_prices.py::test_rows:11",)
    assert reading.refusals == ()


def test_a_parametrize_row_that_is_not_literal_is_refused_alone(project):
    root = project('''\
        import math
        import pytest
        from billing.prices import safe_sqrt


        @pytest.mark.parametrize("x, root", [
            (4.0, 2.0),
            (math.pi, 1.7724538509055159),
            pytest.param(-1.0, 0.0, marks=pytest.mark.xfail),
        ])
        def test_roots(x, root):
            assert safe_sqrt(x) == root
        ''')
    reading = read(root)
    assert [(c.name, c.law) for c in reading.claims] == [("test_roots_1_r1", "f(4.0) == 2.0")]
    assert reasons(reading) == [
        ("tests/test_prices.py::test_roots", 12, "parametrize row 2 (line 8): `math.pi` is not a literal"),
        ("tests/test_prices.py::test_roots", 12, "parametrize row 3 (line 9): the row carries marks"),
    ]


def test_two_assertions_reading_as_one_sentence_give_one_claim_naming_both(project):
    project('''\
        from billing.prices import discounted


        def test_second():
            assert discounted(100.0, 0.25) == 75.0
        ''', name="test_b.py")
    root = project('''\
        from billing.prices import discounted


        def test_first():
            assert discounted(10.0, 0.5) == 5.0
            assert discounted(100.0, 0.25) == 75.0
        ''', name="test_a.py")
    reading = read(root)
    assert reading.claims == (
        InferredClaim("billing.prices.discounted", "test_first_1", "f(10.0, 0.5) == 5.0",
                      ("tests/test_a.py::test_first:5",)),
        InferredClaim("billing.prices.discounted", "test_first_2", "f(100.0, 0.25) == 75.0",
                      ("tests/test_a.py::test_first:6", "tests/test_b.py::test_second:5")),
    )


def test_the_same_sentence_about_different_functions_stays_two_claims(project):
    root = project('''\
        from billing.prices import discounted, safe_sqrt


        def test_one():
            assert discounted(4.0, 0.0) > 0
            assert safe_sqrt(4.0) > 0
        ''')
    assert [(c.key, c.name) for c in read(root).claims] == [
        ("billing.prices.discounted", "test_one_1"), ("billing.prices.safe_sqrt", "test_one_2")]


def test_a_name_already_used_by_another_sentence_on_the_function_gets_a_suffix(project):
    project('''\
        from billing.prices import safe_sqrt


        def test_basic():
            assert safe_sqrt(9.0) == 3.0
        ''', name="test_b.py")
    root = project('''\
        from billing.prices import safe_sqrt


        def test_basic():
            assert safe_sqrt(4.0) == 2.0
        ''', name="test_a.py")
    assert [(c.name, c.law) for c in read(root).claims] == [
        ("test_basic_1", "f(4.0) == 2.0"), ("test_basic_1_2", "f(9.0) == 3.0")]


def test_methods_of_a_test_class_read_with_the_class_in_their_node_id(project):
    root = project('''\
        from billing.prices import safe_sqrt


        class TestRoots:
            def test_four(self):
                assert safe_sqrt(4.0) == 2.0
        ''')
    reading = read(root)
    assert [(c.name, c.inferred_from) for c in reading.claims] == [
        ("test_four_1", ("tests/test_prices.py::TestRoots::test_four:6",))]


def test_numbering_counts_every_assertion_so_names_survive_a_refusal_being_lifted(project):
    root = project('''\
        from billing.prices import safe_sqrt


        def test_numbering():
            assert safe_sqrt(4.0) in (2.0,)
            assert safe_sqrt(4.0) == 2.0
        ''')
    reading = read(root)
    assert [c.name for c in reading.claims] == ["test_numbering_2"]
    assert reasons(reading) == [
        ("tests/test_prices.py::test_numbering", 5, "`in` is not read yet")]


def test_assertions_a_claim_cannot_state_are_refused_each_with_its_reason(project):
    root = project('''\
        import numpy
        from billing.prices import Account, discounted, mean, safe_sqrt


        def helper(x):
            return x


        def test_shapes():
            assert safe_sqrt(4.0)
            assert safe_sqrt(4.0) not in (3.0,)
            assert safe_sqrt(4.0) is not None
            assert len([mean([1.0])]) == 1
            assert abs(safe_sqrt(4.0)) == 2.0
            assert safe_sqrt(4.0) == safe_sqrt(4.0)
            assert helper(1) == 1
            assert unknown(1) == 1
            assert numpy.sqrt(4.0) == 2.0
            assert Account(5).withdraw(1) == 4
            assert discounted(100.0, 0.25) == 100.0 * 0.75
            assert discounted(*(1.0, 0.0)) == 1.0
            assert mean(b"ab") == 1
            numpy.testing.assert_allclose(safe_sqrt(4.0), 2.0)
            for x in [4.0]:
                assert safe_sqrt(x) == 2.0
        ''')
    reading = read(root)
    assert reading.claims == ()
    assert reasons(reading) == [
        ("tests/test_prices.py::test_shapes", 10, "the assertion is not a comparison"),
        ("tests/test_prices.py::test_shapes", 11, "`not in` is not read yet"),
        ("tests/test_prices.py::test_shapes", 12, "`is not` is not read yet"),
        ("tests/test_prices.py::test_shapes", 13, "the asserted value is an expression around the call"),
        ("tests/test_prices.py::test_shapes", 14, "the asserted value is an expression around the call"),
        ("tests/test_prices.py::test_shapes", 15, "both sides call a function"),
        ("tests/test_prices.py::test_shapes", 16, "`helper` is defined in the test module"),
        ("tests/test_prices.py::test_shapes", 17, "`unknown` is not imported by the test module"),
        ("tests/test_prices.py::test_shapes", 18, "`numpy.sqrt` is not a function of the project"),
        ("tests/test_prices.py::test_shapes", 19, "`Account(5).withdraw` is a method of a value the test builds"),
        ("tests/test_prices.py::test_shapes", 20, "the expected value `100.0 * 0.75` is not a literal"),
        ("tests/test_prices.py::test_shapes", 21, "a starred argument is not read"),
        ("tests/test_prices.py::test_shapes", 22,
         "the sentence `f(b\"ab\") == 1` does not parse: the literal b'ab' is not claim syntax "
         "(in 'f(b\"ab\")', claim 'f(b\"ab\") == 1')"),
        ("tests/test_prices.py::test_shapes", 23,
         "`numpy.testing.assert_allclose` is an assertion helper; only assert statements are read"),
        ("tests/test_prices.py::test_shapes", 25, "the assertion is inside a for block"),
    ]


def test_a_value_bound_once_from_a_literal_call_reads_as_that_call(project):
    root = project('''\
        import pytest
        from billing.prices import discounted, safe_sqrt


        def test_bound():
            result = discounted(100.0, 0.25)
            assert result == 75.0
            assert result > 0
            root = safe_sqrt(4.0)
            assert 2.0 == root


        @pytest.mark.parametrize("price", [10.0, 20.0])
        def test_bound_rows(price):
            cut = discounted(price, 0.5)
            assert cut < price
        ''')
    reading = read(root)
    assert [(c.key, c.name, c.law, c.inferred_from) for c in reading.claims] == [
        ("billing.prices.discounted", "test_bound_1", "f(100.0, 0.25) == 75.0",
         ("tests/test_prices.py::test_bound:7",)),
        ("billing.prices.discounted", "test_bound_2", "f(100.0, 0.25) > 0",
         ("tests/test_prices.py::test_bound:8",)),
        ("billing.prices.safe_sqrt", "test_bound_3", "f(4.0) == 2.0",
         ("tests/test_prices.py::test_bound:10",)),
        ("billing.prices.discounted", "test_bound_rows_1_r1", "f(10.0, 0.5) < 10.0",
         ("tests/test_prices.py::test_bound_rows:16",)),
        ("billing.prices.discounted", "test_bound_rows_1_r2", "f(20.0, 0.5) < 20.0",
         ("tests/test_prices.py::test_bound_rows:16",)),
    ]
    assert reading.refusals == ()


def test_a_bound_value_the_reader_cannot_trace_to_one_literal_call_is_refused_naming_it(project):
    root = project('''\
        from billing.prices import discounted, safe_sqrt


        def test_local():
            price = 100.0
            result = discounted(price, 0.25)
            assert result == 75.0
            assert discounted(price, 0.25) == 75.0
            total = discounted(1.0, 0.5)
            total = discounted(2.0, 0.5)
            assert total == 1.0
            if price:
                late = safe_sqrt(4.0)
            assert late == 2.0
            pair = (safe_sqrt(4.0), 1)
            assert pair == (2.0, 1)
            assert early == 3.0
            early = safe_sqrt(9.0)
            a = safe_sqrt(4.0)
            b = safe_sqrt(4.0)
            assert a == b
        ''')
    assert reasons(read(root)) == [
        ("tests/test_prices.py::test_local", 11, "`total` is bound more than once in the test"),
        ("tests/test_prices.py::test_local", 14, "`late` is bound inside an if block"),
        ("tests/test_prices.py::test_local", 16, "the asserted value is `pair`, a name the test binds"),
        ("tests/test_prices.py::test_local", 17, "`early` is used before the test binds it"),
        ("tests/test_prices.py::test_local", 21, "both sides call a function"),
    ]


def test_tests_the_reader_cannot_isolate_are_refused_with_their_reason(project):
    root = project('''\
        import pytest
        from hypothesis import given, strategies as st
        from billing.prices import safe_sqrt


        def test_fixture(tmp_path):
            assert safe_sqrt(4.0) == 2.0


        @pytest.mark.usefixtures("db")
        def test_usefixtures():
            assert safe_sqrt(4.0) == 2.0


        @pytest.mark.xfail
        def test_xfail():
            assert safe_sqrt(4.0) == 3.0


        @pytest.mark.skip(reason="slow")
        def test_skip():
            assert safe_sqrt(4.0) == 2.0


        @given(st.floats(0, 1))
        def test_given(x):
            assert safe_sqrt(x * x) == x


        async def test_async():
            assert safe_sqrt(4.0) == 2.0


        ''')
    reading = read(root)
    assert reading.claims == ()
    assert reasons(reading) == [
        ("tests/test_prices.py::test_fixture", 7,
         "the test takes fixtures (tmp_path); test-backed claims are not read yet"),
        ("tests/test_prices.py::test_usefixtures", 12,
         "the test uses fixtures (db); test-backed claims are not read yet"),
        ("tests/test_prices.py::test_xfail", 17, "the test is marked xfail"),
        ("tests/test_prices.py::test_skip", 22, "the test is marked skip"),
        ("tests/test_prices.py::test_given", 27, "hypothesis @given strategies are not read yet"),
        ("tests/test_prices.py::test_async", 31, "an async test is not read"),
    ]


def test_a_value_bound_once_to_a_literal_reads_in_its_place(project):
    root = project('''\
        import pytest
        from billing.prices import discounted


        def test_literals():
            price = 100.0
            expected = 75.0
            result = discounted(price, 0.25)
            assert result == expected
            assert discounted(price, 0.25) == pytest.approx(expected)
            assert discounted(price, 0.25) == 75.0
            assert discounted(later, 0.5) == 1.0
            later = 2.0
            twice = 1.0
            twice = 2.0
            assert discounted(twice, 0.5) == 1.0
            for rate in [0.5]:
                pass
            assert discounted(10.0, rate) == 5.0
        ''')
    reading = read(root)
    assert [(c.name, c.law, c.inferred_from) for c in reading.claims] == [
        ("test_literals_1", "f(100.0, 0.25) == 75.0",
         ("tests/test_prices.py::test_literals:9", "tests/test_prices.py::test_literals:11")),
        ("test_literals_2", "abs(f(100.0, 0.25) - 75.0) <= 7.5e-5",
         ("tests/test_prices.py::test_literals:10",)),
    ]
    assert reasons(reading) == [
        ("tests/test_prices.py::test_literals", 12, "`later` is used before the test binds it"),
        ("tests/test_prices.py::test_literals", 16, "`twice` is bound more than once in the test"),
        ("tests/test_prices.py::test_literals", 19, "`rate` is bound inside a for block"),
    ]


def test_a_call_made_for_its_effect_earlier_in_the_test_does_not_refuse_what_follows(project):
    root = project('''\
        import random
        import billing.prices
        from billing.prices import safe_sqrt


        def test_state():
            random.seed(0)
            billing.prices.RATE = 0.5
            assert safe_sqrt(4.0) == 2.0
        ''')
    reading = read(root)
    assert [c.law for c in reading.claims] == ["f(4.0) == 2.0"]
    assert reading.refusals == ()


def test_an_autouse_fixture_or_module_state_does_not_keep_a_test_from_being_read(project, tmp_path):
    root = project('''\
        import billing.prices
        import pytest
        from billing.prices import safe_sqrt

        billing.prices.RATE = 0.5


        @pytest.fixture(autouse=True)
        def quiet():
            yield


        def setup_module():
            pass


        def test_one():
            assert safe_sqrt(4.0) == 2.0


        class TestRoots:
            @pytest.fixture(autouse=True)
            def seed(self):
                yield

            def test_nine(self):
                assert safe_sqrt(9.0) == 3.0
        ''')
    (tmp_path / "tests" / "conftest.py").write_text(textwrap.dedent('''\
        import pytest


        @pytest.fixture(autouse=True)
        def seed():
            yield
        '''))
    reading = read(root)
    assert [c.law for c in reading.claims] == ["f(4.0) == 2.0", "f(9.0) == 3.0"]
    assert reading.refusals == ()


def test_reading_never_imports_or_runs_the_test_module(project, tmp_path):
    root = project('''\
        from billing.prices import safe_sqrt


        def test_one():
            assert safe_sqrt(4.0) == 2.0
        ''', name="test_never_imported.py")
    reading = read(root)
    assert [c.law for c in reading.claims] == ["f(4.0) == 2.0"]
    assert not any(name.endswith("test_never_imported") for name in sys.modules)


def test_a_test_file_that_does_not_parse_is_one_refusal(project):
    root = project('''\
        def test_broken(:
            assert True
        ''')
    assert reasons(read(root)) == [("tests/test_prices.py", 1, "the file does not parse: invalid syntax")]


def test_a_directory_reads_its_test_files_and_a_named_file_reads_alone(project):
    project('''\
        from billing.prices import safe_sqrt


        def test_helper_file():
            assert safe_sqrt(1.0) == 1.0
        ''', name="helpers.py")
    root = project('''\
        from billing.prices import safe_sqrt


        def test_one():
            assert safe_sqrt(4.0) == 2.0
        ''', name="roots_test.py")
    assert [c.law for c in read(root).claims] == ["f(4.0) == 2.0"]
    assert [c.law for c in read_tests(["tests/helpers.py"], root=root).claims] == ["f(1.0) == 1.0"]


def test_every_inferred_sentence_parses_as_a_claim(project):
    root = project('''\
        import pytest
        from billing.prices import discounted, mean, safe_sqrt


        @pytest.mark.parametrize("x", [1.0, 4.0])
        def test_all(x):
            assert discounted(x, 0.0) == pytest.approx(x)
            assert mean([x, x]) >= 0
            with pytest.raises(ValueError):
                safe_sqrt(-x)
        ''')
    reading = read(root)
    assert len(reading.claims) == 6
    for c in reading.claims:
        assert claim(c.law, name=c.name).lhs


def test_a_refusal_carries_the_node_id_line_and_reason_for_printing():
    r = Refusal("tests/test_x.py::test_y", 3, "the assertion is not a comparison")
    assert (f"not read: {r.nodeid}:{r.line}: {r.reason}"
            == "not read: tests/test_x.py::test_y:3: the assertion is not a comparison")


def test_a_call_wrapped_in_a_library_function_or_fed_by_another_call_is_refused(project):
    root = project('''\
        import math
        from billing.prices import discounted, mean, safe_sqrt


        def test_wrapped():
            assert math.floor(safe_sqrt(10.0)) == 3
            assert discounted(mean([1.0, 3.0]), 0.5) == 1.0
        ''')
    assert reasons(read(root)) == [
        ("tests/test_prices.py::test_wrapped", 6, "the asserted value is an expression around the call"),
        ("tests/test_prices.py::test_wrapped", 7, "argument `mean([1.0, 3.0])` calls a function"),
    ]


def test_every_lexicon_row_read_from_a_test_is_what_the_reader_writes(tmp_path):
    from mathema import lexicon

    assert set(lexicon.SECTIONS["from_tests"]) == set(lexicon.ORIGINS)
    for key, origin in lexicon.ORIGINS.items():
        lines = origin.splitlines()
        body = "\n".join(lines) if lines[0].startswith("@") else (
            "def test_row():\n" + "\n".join("    " + line for line in lines))
        (tmp_path / f"test_{key}.py").write_text(
            "import pytest\nfrom mathema.lexicon import BillingError, average, compound, "
            "discounted, safe_sqrt, slug\n\n\n" + body + "\n")
        reading = read_tests([str(tmp_path / f"test_{key}.py")], root=".")
        assert reading.refusals == (), key
        (claim_read,) = reading.claims
        assert claim_read.law == lexicon.LEXICON[key], key
        fn_name = claim_read.key.rsplit(".", 1)[-1]
        demonstrated = {k for fn, keys in lexicon.EXAMPLE_FUNCTIONS.values()
                        if fn.__name__ == fn_name for k in keys}
        assert key in demonstrated, key


def test_a_claim_read_after_an_effect_statement_names_every_such_statement_per_source(project):
    root = project('''\
        import random
        import pytest
        import billing.prices
        from billing.prices import discounted, safe_sqrt


        def test_clean():
            assert safe_sqrt(9.0) == 3.0


        def test_state():
            np = pytest.importorskip("numpy")
            assert safe_sqrt(1.0) == 1.0
            random.seed(0)
            billing.prices.CONFIG["rate"] = {"tier": [1, 2]}
            if np:
                random.shuffle([1, 2])
            result = discounted(10.0, 0.5)
            with pytest.raises(ValueError):
                safe_sqrt(-1.0)
            assert safe_sqrt(9.0) == 3.0
            assert result == 5.0
        ''')
    assert [(c.law, c.inferred_from, c.after) for c in read(root).claims] == [
        ("f(9.0) == 3.0",
         ("tests/test_prices.py::test_clean:8", "tests/test_prices.py::test_state:21"),
         (("tests/test_prices.py::test_state:21",
           ("random.seed(0)", "billing.prices.CONFIG['rate'] = {...}", "random.shuffle([...])")),)),
        ("f(1.0) == 1.0", ("tests/test_prices.py::test_state:13",), ()),
        ("raises(f(-1.0), ValueError)", ("tests/test_prices.py::test_state:19",),
         (("tests/test_prices.py::test_state:19",
           ("random.seed(0)", "billing.prices.CONFIG['rate'] = {...}", "random.shuffle([...])")),)),
        ("f(10.0, 0.5) == 5.0", ("tests/test_prices.py::test_state:22",),
         (("tests/test_prices.py::test_state:22",
           ("random.seed(0)", "billing.prices.CONFIG['rate'] = {...}", "random.shuffle([...])")),)),
    ]


def test_the_notes_for_a_claim_name_the_assertion_and_what_ran_before_it():
    plain = InferredClaim("m.f", "test_a_1", "f(1) == 1", ("tests/test_m.py::test_a:3",))
    assert plain.after == ()
    assert earlier_statement_notes(plain) == ()
    after = InferredClaim(
        "m.f", "test_a_1", "f(1) == 1",
        ("tests/test_m.py::test_a:3", "tests/test_m.py::TestB::test_b:9"),
        after=(("tests/test_m.py::TestB::test_b:9", ("auth._write_config({...})", "uninstall()")),))
    assert earlier_statement_notes(after) == (
        "read from: tests/test_m.py:9, after: auth._write_config({...}); uninstall()",
        "the test's earlier statement may be what makes the claim true",
    )


def test_a_long_effect_statement_is_cut_to_one_short_line(project):
    root = project('''\
        import random
        from billing.prices import safe_sqrt


        def test_long():
            random.seed("%s")
            assert safe_sqrt(4.0) == 2.0
        ''' % ("a" * 200))
    (_source, (statement,)), = read(root).claims[0].after
    assert statement == "random.seed('" + "a" * 64 + "..."
    assert len(statement) == 80
