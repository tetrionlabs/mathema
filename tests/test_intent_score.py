# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The intent score read from source alone: the statement, signature,
raises and tags items of a function, the statements of its module,
package and project, how those combine into one figure per function,
and the codebase figure over every function."""
import ast
import textwrap
from fractions import Fraction

import pytest

from mathema.scores import intent as score


def _words(n: int) -> str:
    """`n` plain words, the last ending in a full stop."""
    return " ".join(["word"] * n) + "."


def _fn(source: str) -> ast.FunctionDef:
    tree = ast.parse(textwrap.dedent(source))
    node = tree.body[0]
    assert isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    return node


def _doc_fn(doc: str, signature: str = "(x: int) -> int") -> str:
    body = textwrap.indent(doc, "    ")
    return f'def f{signature}:\n    """\n{body}\n    """\n    return x\n'


def _item(profile, name):
    return next(i for i in profile.items if i.name == name)


# --- words -------------------------------------------------------------

def test_words_are_whitespace_tokens_holding_a_letter_or_digit():
    assert score.count_words("Adds `x` to y - z, then 2 more.") == 8


def test_inline_tags_and_links_are_not_counted_as_words():
    text = "Totals an invoice #inv-01, see https://example.com/rules today."
    assert score.count_words(text) == 5


# --- the statement: what is read --------------------------------------

def test_the_opening_paragraph_is_the_inferred_statement():
    st = score.read_statement("Adds two numbers together.\n\nArgs:\n    x: one.")
    assert st.text == "Adds two numbers together."
    assert st.words == 4
    assert st.source == "prose"
    assert st.status == "inferred"


def test_the_opening_paragraph_stops_at_a_section_header():
    st = score.read_statement("Adds two numbers together.\nArgs:\n    x: one.")
    assert st.text == "Adds two numbers together."


def test_an_intent_block_is_the_declared_statement_and_wins_over_prose():
    doc = ("Short summary line here.\n\nIntent:\n"
           "    Returns the sum of the two given numbers.\n\n"
           "Notes:\n    unrelated.")
    st = score.read_statement(doc)
    assert st.text == "Returns the sum of the two given numbers."
    assert st.source == "block"
    assert st.status == "declared"


def test_a_docstring_that_opens_with_a_section_has_no_prose_statement():
    assert score.read_statement("Args:\n    x: the input value here.") is None


def test_no_docstring_has_no_statement():
    assert score.read_statement(None) is None
    assert score.read_statement("   ") is None


def test_a_title_and_underline_is_skipped():
    doc = ("Statistics\n==========\n\n"
           "Basic descriptive statistics for numeric data in pure Python.")
    st = score.read_statement(doc)
    assert st.text == ("Basic descriptive statistics for numeric data in "
                       "pure Python.")


def test_a_title_with_overline_and_underline_is_skipped():
    doc = ("==========\nStatistics\n==========\n\n"
           "Basic descriptive statistics for numeric data.")
    st = score.read_statement(doc)
    assert st.text == "Basic descriptive statistics for numeric data."


def test_a_docstring_with_only_a_title_has_no_statement():
    assert score.read_statement("Statistics\n----------\n") is None


def test_a_block_only_reader_ignores_prose():
    assert score.read_statement("Adds two numbers together.",
                                block_only=True) is None


# --- the statement item: function budget -------------------------------

@pytest.mark.parametrize("words, credit", [
    (3, 0.0), (4, 1.0), (30, 1.0), (31, 0.975), (50, 0.5), (51, 0.5)])
def test_function_statement_budget_at_its_boundaries(words, credit):
    item = score.statement_item(_words(words), score.DEFAULTS.function)
    assert item.applies
    assert item.credit == pytest.approx(credit)


def test_a_function_statement_earns_the_same_from_prose_or_a_block():
    prose = score.statement_item(_words(12), score.DEFAULTS.function)
    block = score.statement_item("Intent:\n    " + _words(12),
                                 score.DEFAULTS.function)
    assert prose.credit == block.credit == 1.0


def test_a_missing_statement_applies_and_earns_nothing():
    item = score.statement_item(None, score.DEFAULTS.function)
    assert item.applies and item.credit == 0.0


# --- the statement item: module and package budget ---------------------

@pytest.mark.parametrize("words, credit", [
    (3, 0.0), (4, 0.0), (7, 0.5), (10, 1.0), (50, 1.0),
    (160, 0.5), (161, 0.5)])
def test_module_statement_budget_at_its_boundaries(words, credit):
    item = score.statement_item(_words(words), score.DEFAULTS.scope)
    assert item.credit == pytest.approx(credit)


def test_module_statement_falls_linearly_between_full_and_half():
    item = score.statement_item(_words(105), score.DEFAULTS.scope)
    assert item.credit == pytest.approx(0.75)


# --- the statement item: README ----------------------------------------

@pytest.mark.parametrize("words, credit", [
    (19, 0.0), (20, 1.0), (200, 1.0), (400, 0.5)])
def test_readme_intent_block_budget_at_its_boundaries(words, credit):
    readme = f"# Project\n\nIntent:\n    {_words(words)}\n\n## Install\n"
    scope = score.project_scope(readme, "proj")
    assert scope.figure == pytest.approx(credit)


def test_readme_prose_without_an_intent_block_earns_nothing():
    readme = f"# Project\n\n{_words(40)}\n"
    scope = score.project_scope(readme, "proj")
    assert scope.figure == 0.0
    assert scope.status is None


def test_readme_intent_heading_counts_as_its_intent_block():
    readme = f"# Project\n\n## Intent\n\n{_words(25)}\n\n## Install\n\nrun it\n"
    scope = score.project_scope(readme, "proj")
    assert scope.figure == 1.0
    assert scope.status == "declared"


# --- the signature item ------------------------------------------------

def test_a_parameterised_signature_earns_full_credit():
    item = score.signature_item(_fn(
        "def f(x: list[int], y: float) -> dict[str, int]: ..."))
    assert item.applies and item.credit == 1.0


def test_bare_containers_earn_half_credit():
    item = score.signature_item(_fn("def f(x: list) -> dict: ..."))
    assert item.credit == 0.5


def test_missing_any_and_object_annotations_earn_nothing():
    item = score.signature_item(_fn("def f(x, y: Any) -> object: ..."))
    assert item.applies and item.credit == 0.0


def test_signature_credit_is_the_mean_over_its_slots():
    item = score.signature_item(_fn("def f(x: int, y: list, z) -> str: ..."))
    assert item.credit == pytest.approx((1 + 0.5 + 0 + 1) / 4)


def test_self_is_not_a_slot_and_init_has_no_return_slot():
    tree = ast.parse("class C:\n    def __init__(self):\n        pass\n")
    init = tree.body[0].body[0]
    item = score.signature_item(init, is_method=True)
    assert not item.applies


@pytest.mark.parametrize("annotation", [
    "dict[str, Any]", "list[object]", "Optional[Any]", "Callable[..., Any]"])
def test_any_or_object_inside_an_annotation_earns_half(annotation):
    item = score.signature_item(_fn(f"def f(x: {annotation}) -> int: ..."))
    assert item.credit == pytest.approx((0.5 + 1) / 2)


@pytest.mark.parametrize("annotation", ["Any", "object", "typing.Any"])
def test_a_bare_any_or_object_earns_nothing(annotation):
    item = score.signature_item(_fn(f"def f(x: {annotation}) -> int: ..."))
    assert item.credit == pytest.approx((0 + 1) / 2)


def test_the_return_slot_counts_even_when_nothing_is_returned():
    item = score.signature_item(_fn("def f(x: int):\n    print(x)\n"))
    assert item.credit == pytest.approx(0.5)


def test_a_string_annotation_is_read_as_the_type_it_names():
    item = score.signature_item(_fn("def f(x: 'list[int]') -> 'Any': ..."))
    assert item.credit == 0.5


# --- the raises item ---------------------------------------------------

_RAISER = '''
def f(x: int) -> int:
    """{doc}"""
    if x < 0:
        raise ValueError("negative")
    return x
'''


def test_raises_does_not_apply_when_the_body_never_raises():
    item = score.raises_item(_fn("def f(x):\n    return x\n"))
    assert not item.applies


def test_a_raise_named_only_in_prose_earns_nothing():
    node = _fn(_RAISER.format(doc="Checks x, raising ValueError if negative."))
    item = score.raises_item(node)
    assert item.applies and item.credit == 0.0


def test_a_raise_named_in_a_raises_block_earns_full_credit():
    doc = "Checks x is fine.\n\n    Raises:\n        ValueError: if x < 0.\n    "
    item = score.raises_item(_fn(_RAISER.format(doc=doc)))
    assert item.credit == 1.0


def test_a_numpydoc_raises_section_counts_as_a_raises_block():
    doc = ("Checks x is fine.\n\n    Raises\n    ------\n"
           "    ValueError\n        If x < 0.\n    ")
    item = score.raises_item(_fn(_RAISER.format(doc=doc)))
    assert item.credit == 1.0


@pytest.mark.parametrize("field", [":raises ValueError:", ":raise ValueError:"])
def test_a_sphinx_raises_field_counts_as_a_raises_block(field):
    doc = f"Checks x is fine.\n\n    {field} if x < 0.\n    "
    item = score.raises_item(_fn(_RAISER.format(doc=doc)))
    assert item.credit == 1.0


def test_a_sphinx_raises_field_can_name_several():
    src = '''
def f(x):
    """Checks x.

    :raises ValueError, TooBig: if out of range.
    """
    if x < 0:
        raise ValueError("negative")
    raise errors.TooBig(x)
'''
    assert score.raises_item(_fn(src)).credit == 1.0


def test_raises_credit_is_the_share_of_raised_names_in_the_block():
    src = '''
def f(x):
    """Checks x.

    Raises:
        ValueError: if negative.
    """
    if x < 0:
        raise ValueError("negative")
    if x > 9:
        raise errors.TooBig(x)
    return x
'''
    assert score.raises_item(_fn(src)).credit == 0.5


def test_a_raise_inside_a_nested_function_is_not_the_functions_own():
    src = '''
def f(x):
    def g():
        raise ValueError("inner")
    return g
'''
    assert not score.raises_item(_fn(src)).applies


# --- the tags item -----------------------------------------------------

def test_a_function_with_no_tags_has_no_tags_item_and_is_unaffected():
    src = _doc_fn(_words(10))
    with_rules = score.score_function(_fn(src), module="m", qualname="f",
                                      known_tags=frozenset({"inv-01"}))
    without = score.score_function(_fn(src), module="m", qualname="f")
    assert not _item(with_rules, "tags").applies
    assert with_rules.own == without.own == 1.0


def test_tags_credit_is_the_share_that_resolve():
    src = _doc_fn("Totals the invoice #inv-01 under rule #inv-99 today.")
    prof = score.score_function(_fn(src), module="m", qualname="f",
                                known_tags=frozenset({"inv-01"}))
    tags = _item(prof, "tags")
    assert tags.applies and tags.credit == 0.5


def test_a_tags_block_is_read_as_tags():
    assert score.read_tags("Totals it.\n\nTags:\n    inv-01, rej-02\n") == (
        "inv-01", "rej-02")


def test_tag_ids_are_read_from_headings_in_a_tag_source():
    text = "# Rules\n\n## INV-01: totals add up\n\nprose\n\n### REJ-02 rejects\n"
    assert score.tag_ids(text) == frozenset({"rules", "inv-01", "rej-02"})


# --- statuses ----------------------------------------------------------

def test_statuses_never_move_the_figure():
    src = _doc_fn(_words(10))
    plain = score.score_function(_fn(src), module="m", qualname="f")
    accepted = score.score_function(_fn(src), module="m", qualname="f",
                                    acceptance="documented")
    lapsed = score.score_function(_fn(src), module="m", qualname="f",
                                  acceptance="lapsed")
    assert plain.own == accepted.own == lapsed.own
    assert accepted.acceptance == "documented"
    assert plain.status == "inferred"


# --- a function with no applicable item --------------------------------

def test_every_function_has_the_statement_item():
    prof = score.score_function(_fn("def f():\n    pass\n"),
                                module="m", qualname="f")
    applying = [i.name for i in prof.items if i.applies]
    assert applying == ["statement", "signature"]
    assert prof.own == 0.0


def test_an_init_with_no_parameters_has_only_the_statement_item():
    tree = ast.parse('class C:\n    def __init__(self):\n'
                     '        """Starts an empty counter at zero."""\n')
    prof = score.score_function(tree.body[0].body[0], module="m",
                                qualname="C.__init__", is_method=True)
    assert [i.name for i in prof.items if i.applies] == ["statement"]
    assert prof.own == 1.0


def test_no_applicable_item_gives_no_figure():
    module = score.Scope("module", "m", (), 1.0, None)
    assert score.combine([], [module]) is None


# --- scopes and the combination ----------------------------------------

def test_the_scope_weights_are_a_quarter_per_level_up():
    assert score.DEFAULTS.weights() == {"module": 0.25, "package": 1 / 16,
                                        "project": 1 / 64}


def test_own_items_count_once_as_their_mean():
    # own items average 0.8, module statement 0.4, no package, no README:
    # (0.8 + 0.4/4) / (1 + 1/4) = 0.72
    own = [score.Item("statement", True, 1.0, ""),
           score.Item("signature", True, 0.6, ""),
           score.Item("raises", False, 0.0, "")]
    module = score.Scope("module", "m", (), 0.4, None)
    assert score.combine(own, [module]) == pytest.approx(0.72)


def test_combination_leaves_out_levels_that_do_not_exist():
    own = [score.Item("statement", True, 1.0, "")]
    module = score.Scope("module", "m", (), 0.0, None)
    assert score.combine(own, [module]) == pytest.approx(1 / 1.25)


_PACKAGE = {
    "pkg/__init__.py": f'"""{_words(12)}"""\n',
    "pkg/a.py": (f'"""{_words(7)}"""\n\n\n'
                 f'def f(x: int) -> int:\n    """{_words(10)}"""\n'
                 f'    return x\n'),
    "pkg/b.py": "def g(x):\n    return x\n",
}
_README = f"# pkg\n\nIntent:\n    {_words(25)}\n"


def test_two_module_package_worked_by_hand():
    # f: own mean (1 + 1) / 2 = 1; module a 7 words = 0.5, package 1,
    #    project 1:  (1 + 0.5/4 + 1/16 + 1/64) / (1 + 1/4 + 1/16 + 1/64)
    # g: own mean (0 + 0) / 2 = 0; module b 0, package 1, project 1:
    #    (0 + 0 + 1/16 + 1/64) / (1 + 1/4 + 1/16 + 1/64)
    f = Fraction(77, 64) / Fraction(85, 64)
    g = Fraction(5, 64) / Fraction(85, 64)
    result = score.score_codebase(_PACKAGE, readme=_README)
    figures = {p.qualname: p.figure for p in result.functions}
    assert figures == {"f": pytest.approx(float(f)),
                       "g": pytest.approx(float(g))}
    assert result.figure == pytest.approx(float((f + g) / 2))
    scopes = {(s.level, s.name): s.figure for s in result.scopes}
    assert scopes == {("project", "project"): 1.0, ("package", "pkg"): 1.0,
                      ("module", "pkg.a"): 0.5, ("module", "pkg.b"): 0.0,
                      ("module", "pkg"): 1.0}


def test_a_top_level_module_has_no_package_level():
    src = {"solo.py": f'"""{_words(10)}"""\ndef f(x: int) -> int:\n'
                      f'    """{_words(5)}"""\n    return x\n'}
    result = score.score_codebase(src)
    (prof,) = result.functions
    assert [s.level for s in prof.scopes] == ["module"]
    assert prof.figure == pytest.approx(1.0)


def test_a_package_readme_counts_only_through_its_intent_block():
    files = {"pkg/a.py": "def f():\n    pass\n"}
    prose = score.score_codebase(files, package_readmes={
        "pkg": f"# pkg\n\n{_words(30)}\n"})
    block = score.score_codebase(files, package_readmes={
        "pkg": f"# pkg\n\nIntent:\n    {_words(30)}\n"})
    def level(result):
        return next(s for s in result.scopes if s.level == "package")

    assert level(prose).figure == 0.0
    assert level(block).figure == 1.0


def test_an_empty_module_scores_its_missing_statement_and_has_no_functions():
    result = score.score_codebase({"empty.py": ""})
    assert result.functions == ()
    (module,) = result.scopes
    assert module.level == "module" and module.figure == 0.0
    assert result.figure is None


def test_private_functions_count_at_equal_weight():
    src = {"m.py": (f'"""{_words(10)}"""\n'
                    f'def f():\n    """{_words(5)}"""\n'
                    f'def _g():\n    pass\n')}
    result = score.score_codebase(src)
    assert {p.qualname for p in result.functions} == {"f", "_g"}
    assert result.figure == pytest.approx(
        sum(p.figure for p in result.functions) / 2)


def test_methods_are_scored_and_functions_nested_in_functions_are_not():
    src = {"m.py": ("class C:\n    def m(self) -> int:\n        return 1\n"
                    "def outer():\n    def inner():\n        pass\n")}
    result = score.score_codebase(src)
    assert {p.qualname for p in result.functions} == {"C.m", "outer"}


# --- plain data --------------------------------------------------------

def test_the_profile_is_plain_data():
    result = score.score_codebase(_PACKAGE, readme=_README)
    prof = next(p for p in result.functions if p.qualname == "f")
    data = prof.as_dict()
    assert data["function"] == "pkg.a.f"
    assert data["status"] == "inferred"
    assert data["acceptance"] is None
    assert [i["item"] for i in data["items"]] == [
        "statement", "signature", "raises", "tags"]
    assert data["items"][0] == {"item": "statement", "applies": True,
                                "credit": 1.0, "reason": data["items"][0]["reason"]}
    assert [s["level"] for s in data["scopes"]] == [
        "module", "package", "project"]
    assert data["scopes"][0]["weight"] == 0.25
    assert isinstance(data["figure"], float)


def test_the_breakdown_counts_and_averages_each_item():
    result = score.score_codebase(_PACKAGE, readme=_README)
    breakdown = score.item_breakdown(result.functions)
    assert breakdown["statement"] == {"applies": 2, "mean": 0.5}
    assert breakdown["signature"] == {"applies": 2, "mean": 0.5}
    assert breakdown["raises"] == {"applies": 0, "mean": None}


# --- the settings record -----------------------------------------------

def test_the_defaults_give_the_defaults_flag_and_no_changes():
    result = score.score_codebase(_PACKAGE, readme=_README)
    assert result.settings == "defaults" and result.changes is None
    assert all(p.settings == "defaults" and p.changes is None
               for p in result.functions)
    data = result.functions[0].as_dict()
    assert data["settings"] == "defaults" and "changes" not in data


def test_changing_the_scope_weight_changes_the_figure_and_names_the_change():
    import dataclasses
    halved = dataclasses.replace(score.DEFAULTS, r=0.5)
    base = score.score_codebase(_PACKAGE, readme=_README)
    other = score.score_codebase(_PACKAGE, readme=_README, settings=halved)
    assert other.figure != pytest.approx(base.figure)
    assert other.settings == "changed"
    assert other.changes == {"scope weight": 0.5}
    data = other.functions[0].as_dict()
    assert data["settings"] == "changed"
    assert data["changes"] == {"scope weight": 0.5}
    assert [s["weight"] for s in data["scopes"]] == [0.5, 0.25, 0.125]


def test_changing_a_budget_changes_the_figure_and_names_exactly_that_value():
    import dataclasses
    tight = dataclasses.replace(
        score.DEFAULTS,
        function=dataclasses.replace(score.DEFAULTS.function, floor=11))
    base = score.score_codebase(_PACKAGE, readme=_README)
    other = score.score_codebase(_PACKAGE, readme=_README, settings=tight)
    assert other.figure < base.figure
    assert other.settings == "changed"
    assert other.changes == {"function floor": 11}


def test_changing_a_value_back_to_its_default_gives_the_defaults_flag():
    import dataclasses
    changed = dataclasses.replace(score.DEFAULTS, r=0.5)
    back = dataclasses.replace(changed, r=0.25)
    assert back.flag() == "defaults" and back.changes() is None
    result = score.score_codebase(_PACKAGE, readme=_README, settings=back)
    assert result.settings == "defaults" and result.changes is None


def test_the_settings_record_is_frozen():
    import dataclasses
    with pytest.raises(dataclasses.FrozenInstanceError):
        score.DEFAULTS.r = 0.5


def test_a_link_fragment_is_not_a_tag():
    doc = ("Sends it, see https://example.org/guide.html#retries and\n"
           "[clients](/advanced/clients/#request-instances) and\n"
           "<https://docs.python.org/3/library/stdtypes.html\n"
           "#printf-style-string-formatting>.")
    assert score.read_tags(doc) == ()


def test_a_hash_inside_inline_code_is_not_a_tag():
    assert score.read_tags("Appends ``#anchor`` to the URL, or `#frag`.") == ()


def test_a_doctest_directive_is_not_a_tag():
    doc = ("Mean.\n\n>>> mean([1, 2])  #doctest: +SKIP\n"
           ">>> f(x)  # noqa: E501\n")
    assert score.read_tags(doc) == ()


def test_an_ignored_tag_is_not_counted():
    import dataclasses
    quiet = dataclasses.replace(score.DEFAULTS, ignore_tags=("todo",))
    src = _doc_fn("Totals the invoice under #inv-01 and #todo today.")
    prof = score.score_function(_fn(src), module="m", qualname="f",
                                known_tags=frozenset({"inv-01"}),
                                settings=quiet)
    tags = _item(prof, "tags")
    assert tags.credit == 1.0 and "1 of 1" in tags.reason


def test_an_ignore_list_makes_the_settings_changed_and_names_it():
    import dataclasses
    quiet = dataclasses.replace(score.DEFAULTS, ignore_tags=("todo",))
    assert quiet.flag() == "changed"
    assert quiet.changes() == {"ignore tags": ("todo",)}
    result = score.score_codebase(_PACKAGE, readme=_README, settings=quiet)
    assert result.settings == "changed"
    assert result.changes == {"ignore tags": ("todo",)}
