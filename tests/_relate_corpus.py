# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The relation corpus: pairs of languages of JSON values whose stated
terms once led a record checker to a false proof, each language with
the membership test its validator really applies. It is a test helper,
so no module of the package imports it.

A row relates two languages, `left <word> right`. Each language states
a record-language term (`mathema.record_term`), or a declined term
naming why it has none, and decides membership as the library it stands
for decides it (JSON Schema's validator, pydantic's model validation),
written out here in plain Python. Where the row has a known `witness`,
it is a value both membership tests place so that the relation breaks.

A row is `misdescribed` when the term it states is not its language:
the reading of the schema that led to the false proof. Such a row must
never be proven, since its term says more than its language holds.

`scope` is the stage whose terms can state the row: `closed` rows use
closed records, choices, texts and the connectives; `numbers`, `open`
and `lists` rows need number bounds, open records or list items, which
this term version does not state, so their terms are bounds that leave
the relation open or are refused.

`ml` holds the row's schemas as the language package reads them, for
the parity run: `("jsonschema", older, newer)` or `("pydantic", older,
newer)`, the pydantic ones as the source text of a `create_model` call.

Text is read as Python's decoded string: a surrogate pair is never a
text, and lengths are counted in code points.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

from mathema.languages import Problem

#: no known value breaks the row's relation
NO_WITNESS = object()
#: the findings that record a false proof of mathema-language's record
#: checker, as a row's `source` names them
KNOWN_ML_FALSE_PROOFS = ("S0 F1", "S0 F4", "S0 F8", "PR 44", "PR 45", "PR 52", "PR 53", "PR 54",
                         "ml-public-schema-inclusion #1", "ml-public-schema-inclusion #5",
                         "#96 family")

ALL = (0, 0x10FFFF)
DRAFT4 = "http://json-schema.org/draft-04/schema#"
#: a high surrogate followed by a low one, the UTF-16 spelling of U+1F600
PAIR = chr(0xD83D) + chr(0xDE00)


# ---- regular-language and record-language nodes ------------------------

def lit(text: str) -> dict:
    return {"op": "literal", "codes": [ord(c) for c in text]}


def chars(*ranges) -> dict:
    return {"op": "chars", "ranges": [list(r) for r in ranges]}


def rep(node: dict, lo: int, hi) -> dict:
    return {"op": "repeat", "arg": node, "min": lo, "max": hi}


def cat(*nodes) -> dict:
    return {"op": "concat", "args": list(nodes)}


def alt(*nodes) -> dict:
    return {"op": "union", "args": list(nodes)}


EPSILON = {"op": "epsilon"}
ANY_CHAR = chars(ALL)
ANY_STRING = rep(ANY_CHAR, 0, None)


def text(node: dict) -> dict:
    return {"op": "text", "language": node}


TEXT = text(ANY_STRING)
ANY = {"op": "any"}
NOTHING = {"op": "empty"}


def choice(*values) -> dict:
    return {"op": "choice", "values": list(values)}


def rec(*fields, rest=None) -> dict:
    """A record over `(name, node)` required fields and `(name, node,
    False)` optional ones, closed unless `rest` is given."""
    written = [[f[0], f[1], f[2] if len(f) > 2 else True] for f in fields]
    return {"op": "record", "fields": written, "rest": rest or dict(NOTHING)}


def union(*nodes) -> dict:
    return {"op": "union", "args": list(nodes)}


def inter(*nodes) -> dict:
    return {"op": "inter", "args": list(nodes)}


def complement(node: dict) -> dict:
    return {"op": "complement", "arg": node}


def items(item: dict, lo: int = 0, hi=None) -> dict:
    return {"op": "list", "item": item, "min": lo, "max": hi}


def exact(node: dict) -> dict:
    return {"kind": "record_language", "version": 1, "exact": True, "language": node}


def bounded(at_least: dict, at_most: dict) -> dict:
    return {"kind": "record_language", "version": 1, "exact": False,
            "at_least": at_least, "at_most": at_most}


def case_free(word: str) -> dict:
    """The texts spelling `word` in any mix of cases."""
    return cat(*[chars((ord(c.lower()),) * 2, (ord(c.upper()),) * 2) if c.isalpha()
                 else lit(c) for c in word])


#: the texts lax pydantic reads as a truth value, in any case
LAX_BOOL_WORDS = ("0", "1", "f", "false", "n", "no", "off", "on", "t", "true", "y", "yes")
LAX_BOOL = union(choice(True, False, 0, 1), text(alt(*[case_free(w) for w in LAX_BOOL_WORDS])))
#: the characters `\w` does not hold under re.ASCII
NOT_WORD = chars((0, 47), (58, 64), (91, 94), (96, 96), (123, 0x10FFFF))


# ---- JSON values, as the validators compare them -----------------------

def is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def same(a, b) -> bool:
    """JSON equality: by kind, then by value; a boolean is never a
    number."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if is_number(a) or is_number(b):
        return is_number(a) and is_number(b) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def one_of(*values):
    return lambda v: any(same(v, x) for x in values)


def anything(v) -> bool:
    return True


def is_text(v) -> bool:
    return isinstance(v, str)


def is_null(v) -> bool:
    return v is None


def integer(v) -> bool:
    """JSON Schema 2020-12 `integer`: a number with no fraction, `1.0`
    included."""
    return is_number(v) and (isinstance(v, int) or (math.isfinite(v) and v.is_integer()))


def integer_draft4(v) -> bool:
    """Draft-04 `integer` as the validator reads it: an int, never a
    float."""
    return isinstance(v, int) and not isinstance(v, bool)


def closed(fields: dict, required=None):
    """A map whose keys are among `fields` (name to membership test),
    each set key's value passing its test, and every `required` key set
    (all of them when None)."""
    needed = set(fields) if required is None else set(required)

    def test(v) -> bool:
        return (isinstance(v, dict) and set(v) <= set(fields) and needed <= set(v)
                and all(fields[k](v[k]) for k in v))
    return test


def opened(fields: dict, required=None):
    """As `closed`, with any other key allowed and its value unread."""
    needed = set(fields) if required is None else set(required)

    def test(v) -> bool:
        return (isinstance(v, dict) and needed <= set(v)
                and all(fields[k](v[k]) for k in v if k in fields))
    return test


def lax_bool(v) -> bool:
    """What lax pydantic reads as a `bool`."""
    if isinstance(v, bool):
        return True
    if is_number(v):
        return v in (0, 1)
    return isinstance(v, str) and v.lower() in LAX_BOOL_WORDS


def strict_bool(v) -> bool:
    return isinstance(v, bool)


def lax_literal_one(v) -> bool:
    """What pydantic reads as `Literal[1]`, lax or strict: the value
    equal to 1 by Python's `==`."""
    return (isinstance(v, (bool, int, float))) and v == 1


def strict_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def decimal_digits(limit: int):
    """What lax pydantic reads as a `Decimal` of at most `limit`
    digits: a number or a numeric text, its digits counted as pydantic
    counts them."""
    def test(v) -> bool:
        if isinstance(v, bool) or v is None:
            return False
        if isinstance(v, float) and not math.isfinite(v):
            return False
        if not isinstance(v, (int, float, str)):
            return False
        try:
            d = Decimal(str(v) if not isinstance(v, str) else v.strip())
        except InvalidOperation:
            return False
        if not d.is_finite():
            return False
        _, digits, exponent = d.as_tuple()
        assert isinstance(exponent, int)
        if exponent >= 0:
            count = len(digits) + exponent
        else:
            count = max(len(digits), -exponent)
        return count <= limit
    return test


def multiple_of(divisor):
    """JSON Schema `multipleOf` as the validator computes it, in the
    arithmetic of the instance and the divisor."""
    def test(v) -> bool:
        if not is_number(v):
            return True
        if isinstance(divisor, float):
            quotient = v / divisor
            try:
                return int(quotient) == quotient
            except OverflowError:
                return False
        return not (v % divisor)
    return test


def both(*tests):
    return lambda v: all(t(v) for t in tests)


def either(*tests):
    return lambda v: any(t(v) for t in tests)


def length(lo: int, hi=None):
    return lambda v: isinstance(v, str) and lo <= len(v) and (hi is None or len(v) <= hi)


def no_surrogate(v) -> bool:
    """Whether a text holds no surrogate code point, which pydantic asks
    of a constrained `str` (one with a length bound or a pattern)."""
    return not any("\ud800" <= c <= "\udfff" for c in v)


def constrained_length(lo: int, hi=None):
    """What pydantic reads as a `str` with a length bound."""
    return both(length(lo, hi), no_surrogate)


def list_of(test, lo: int = 0):
    return lambda v: isinstance(v, list) and len(v) >= lo and all(test(x) for x in v)


# ---- languages ---------------------------------------------------------

@dataclass
class CorpusLanguage:
    """A language of the corpus, keeping the `Language` protocol: its
    membership test, the values its sampler draws from (`pool`, the
    members among them drawn unless `draws_any` lets it draw a value
    outside), every member when `members` lists them, and the term its
    persisted form states (or the declined term in its place)."""
    name: str
    test: object
    term: "dict | None" = None
    declined: "dict | None" = None
    pool: tuple = ()
    every: "tuple | None" = None
    draws_any: bool = False
    kind: str = "mapping"
    level: str = "schema"
    #: the JSON Schema the persisted form states beside the term, if any
    schema: "dict | None" = None

    def contains(self, value) -> bool:
        try:
            return bool(self.test(value))
        except Exception:
            return False

    def explain(self, value):
        return None if self.contains(value) else [Problem("", self.name, value)]

    def sample(self, rng):
        drawn = list(self.pool) if self.draws_any else [v for v in self.pool if self.contains(v)]
        if not drawn:
            raise ValueError(f"L[{self.name}] draws no member")
        return drawn[rng.randrange(len(drawn))]

    def members(self, limit: int):
        if self.every is None or len(self.every) > limit:
            return None
        return tuple(self.every)

    def hazards(self) -> tuple:
        return ()

    def outside(self, rng):
        out = [v for v in self.pool if not self.contains(v)]
        return out[rng.randrange(len(out))] if out else None

    def shrink(self, value):
        return ()

    def fields(self):
        return None

    def render(self, ascii_mode: bool) -> str:
        return f"L[{self.name}]"

    def to_json(self) -> dict:
        if self.declined is not None:
            return {"name": self.name, "term_declined": dict(self.declined)}
        out = {"name": self.name, "term": self.term}
        if self.schema is not None:
            out["schema"] = self.schema
        return out


@dataclass
class Row:
    """`left <word> right`, from `source`, with the known `witness`."""
    id: str
    source: str
    word: str
    left: CorpusLanguage
    right: CorpusLanguage
    witness: object = NO_WITNESS
    scope: str = "closed"
    misdescribed: bool = False
    ml: "tuple | None" = None
    note: str = ""
    #: whether the relation truly holds, so that a proof is no false proof
    holds: bool = False
    tags: tuple = field(default_factory=tuple)
    #: for a row whose term is refused, the words the refusal names
    refusal: str = ""

    @property
    def ml_false_proof(self) -> bool:
        """Whether the row stands for a false proof mathema-language's
        checker is known to have made (`KNOWN_ML_FALSE_PROOFS`)."""
        return any(source in self.source for source in KNOWN_ML_FALSE_PROOFS)

    @property
    def expect(self) -> str:
        """The verdict relate gives the row: `unknown` where a term is
        refused or has no membership in this version, or where no breaking
        value is a JSON value; `proven` where the relation holds; else
        `falsified`."""
        if "refused" in self.tags or self.scope == "lists" or "no_value" in self.tags:
            return "unknown"
        if self.holds:
            return "proven"
        return "unknown" if self.witness is NO_WITNESS else "falsified"

    @property
    def claim(self) -> str:
        return f"L[{self.left.name}] {self.word} L[{self.right.name}]"


def breaks(row: Row, value) -> bool:
    """Whether both languages' membership place `value` so that the
    relation `row.word` breaks (for `not subset` and `!=`, so that it
    holds)."""
    a, b = row.left.contains(value), row.right.contains(value)
    if row.word in ("subset", "not subset"):
        return a and not b
    if row.word == "disjoint":
        return a and b
    return a != b


# ---- the rows ----------------------------------------------------------

def _obj(properties: dict, required=None, **extra) -> dict:
    out = {"type": "object", "properties": properties,
           "required": list(properties) if required is None else list(required),
           "additionalProperties": False}
    out.update(extra)
    return out


def _lang(name, test, term, pool=(), every=None, **kw) -> CorpusLanguage:
    return CorpusLanguage(name, test, term, pool=tuple(pool),
                          every=None if every is None else tuple(every), **kw)


def _twin(row: Row, *, left=None, right=None, note: str) -> Row:
    """The row with one side stating the term a misreading gave it."""
    def renamed(lang: CorpusLanguage, term) -> CorpusLanguage:
        if term is None:
            return CorpusLanguage(lang.name + "_m", lang.test, lang.term, lang.declined,
                                  lang.pool, lang.every, lang.draws_any, lang.kind)
        return CorpusLanguage(lang.name + "_m", lang.test, term, None, lang.pool, lang.every,
                              lang.draws_any, lang.kind, schema=lang.schema)
    return Row(row.id + "_misdescribed", row.source, row.word, renamed(row.left, left),
               renamed(row.right, right), row.witness, row.scope, True, row.ml, note,
               row.holds, row.tags)


NULL = {"type": "null"}
STR = {"type": "string"}


def _rows() -> list:
    rows: list = []

    def add(row: Row, *twins) -> None:
        rows.append(row)
        rows.extend(twins)

    # S0 F1 (released, fixed by PR 44): a field named "a.b" and the
    # field b of a nested record a are two fields
    dotted_a = closed({"a.b": one_of(1), "a": closed({"b": one_of(2)})})
    dotted_b = closed({"a.b": one_of(7), "a": closed({"b": one_of(2)})})
    w = {"a.b": 1, "a": {"b": 2}}
    f1 = Row("f1_dotted_name", "S0 F1; PR 44", "subset",
             _lang("f1_a", dotted_a, exact(rec(("a.b", choice(1)), ("a", rec(("b", choice(2)))))),
                   [w, {"a.b": 1}, {"a": {"b": 2}}],
                   [w, {"a.b": 1.0, "a": {"b": 2}}, {"a.b": 1, "a": {"b": 2.0}},
                    {"a.b": 1.0, "a": {"b": 2.0}}]),
             _lang("f1_b", dotted_b, exact(rec(("a.b", choice(7)), ("a", rec(("b", choice(2)))))),
                   [{"a.b": 7, "a": {"b": 2}}]),
             w, ml=("jsonschema",
                    _obj({"a.b": {"enum": [1]}, "a": _obj({"b": {"enum": [2]}})}),
                    _obj({"a.b": {"enum": [7]}, "a": _obj({"b": {"enum": [2]}})})))
    add(f1, _twin(f1, left=exact(NOTHING),
                  note="the two fields read as one, so the older side holds nothing"))

    # S0 F2: names holding NUL, or a bracket, are told apart
    nul_a = closed({"k\x00a": one_of(1), "k\x00b": one_of(2)})
    nul_b = closed({"k\x00a": one_of(1), "k\x00b": one_of(3)})
    w = {"k\x00a": 1, "k\x00b": 2}
    add(Row("f2_nul_name", "S0 F2", "subset",
            _lang("f2n_a", nul_a, exact(rec(("k\x00a", choice(1)), ("k\x00b", choice(2)))), [w]),
            _lang("f2n_b", nul_b, exact(rec(("k\x00a", choice(1)), ("k\x00b", choice(3)))),
                  [{"k\x00a": 1, "k\x00b": 3}]),
            w, ml=("jsonschema", _obj({"k\x00a": {"enum": [1]}, "k\x00b": {"enum": [2]}}),
                   _obj({"k\x00a": {"enum": [1]}, "k\x00b": {"enum": [3]}}))))
    br_a = closed({"a[0]": one_of(1), "a": closed({"0": one_of(2)})})
    br_b = closed({"a[0]": one_of(9), "a": closed({"0": one_of(2)})})
    w = {"a[0]": 1, "a": {"0": 2}}
    add(Row("f2_bracket_name", "S0 F2", "subset",
            _lang("f2b_a", br_a, exact(rec(("a[0]", choice(1)), ("a", rec(("0", choice(2)))))),
                  [w]),
            _lang("f2b_b", br_b, exact(rec(("a[0]", choice(9)), ("a", rec(("0", choice(2)))))),
                  [{"a[0]": 9, "a": {"0": 2}}]),
            w, ml=("jsonschema", _obj({"a[0]": {"enum": [1]}, "a": _obj({"0": {"enum": [2]}})}),
                   _obj({"a[0]": {"enum": [9]}, "a": _obj({"0": {"enum": [2]}})}))))

    # S0 F3: a choice holding a surrogate pair is refused, never read
    # as the character the pair encodes
    add(Row("f3_surrogate_pair_choice", "S0 F3", "=",
            _lang("f3_a", lambda v: v == PAIR, exact(choice(PAIR)),
                  [PAIR], kind="string"),
            _lang("f3_b", lambda v: v == "\U0001f600", exact(choice("\U0001f600")),
                  ["\U0001f600"], ["\U0001f600"], kind="string"),
            "\U0001f600", note="the left term is refused (InvalidTerm)", tags=("refused",),
            refusal="holds the surrogate pair U+D83D U+DE00"))

    # S0 F4 and ml-public-schema-inclusion #5: draft-04 ignores const
    any_x = closed({"x": anything})
    only_a = closed({"x": one_of("a")})
    pool = [{"x": "a"}, {"x": "b"}, {"x": 1}, {"x": None}, {"x": []}, {"x": {}}, {}]
    f4 = Row("f4_draft4_const", "S0 F4; ml-public-schema-inclusion #5", "subset",
             _lang("f4_a", any_x, exact(rec(("x", ANY))), pool),
             _lang("f4_b", only_a, exact(rec(("x", choice("a")))), pool, [{"x": "a"}]),
             {"x": "b"},
             ml=("jsonschema", _obj({"x": {"const": "a"}}, **{"$schema": DRAFT4}),
                 _obj({"x": {"const": "a"}})))
    add(f4, _twin(f4, left=exact(rec(("x", choice("a")))),
                  note="const read under draft-04, which ignores it"))
    ints = closed({"x": integer_draft4})
    upto4 = closed({"x": both(integer_draft4, lambda v: v <= 4)})
    add(Row("psi5_draft4_const_number", "ml-public-schema-inclusion #5", "subset",
            _lang("psi5_a", ints, bounded(rec(("x", ANY)), NOTHING),
                  [{"x": i} for i in range(-3, 9)] + [{"x": 1.0}, {"x": "4"}]),
            _lang("psi5_b", upto4, bounded(rec(("x", ANY)), NOTHING),
                  [{"x": i} for i in range(-3, 5)]),
            {"x": 5}, scope="numbers",
            ml=("jsonschema",
                _obj({"x": {"type": "integer", "const": 4}}, **{"$schema": DRAFT4}),
                _obj({"x": {"type": "integer", "maximum": 4}}, **{"$schema": DRAFT4}))))

    # S0 F6(a): a shape picture that merges two quoted texts
    f6 = Row("f6a_shape_picture", "S0 F6(a)", "=",
             _lang("f6_a", lambda v: v == "abcdcd", exact(text(lit("abcdcd"))),
                   ["abcdcd", "abcd"], ["abcdcd"], kind="string"),
             _lang("f6_b", lambda v: v == "abcdabcd", exact(text(lit("abcdabcd"))),
                   ["abcdabcd"], ["abcdabcd"], kind="string"),
             "abcdcd")
    rows.append(f6)
    rows.append(_twin(f6, left=exact(text(rep(lit("abcd"), 2, 2))),
                      note="'ab'{1}'cd'{2} rendered 'ab''cd'{2}"))

    # S0 F7, F6(c), F6(d): a term read under another reading than the
    # one the language's own membership applies
    f7 = Row("f7_other_reading", "S0 F7; S0 F6(c); S0 F6(d)", "subset",
             _lang("f7_a", lambda v: v in ("ab", "AB"), exact(text(alt(lit("ab"), lit("AB")))),
                   ["ab", "AB"], ["ab", "AB"], kind="string"),
             _lang("f7_b", lambda v: v == "ab", exact(text(lit("ab"))), ["ab", "Ab"], ["ab"],
                   kind="string"),
             "AB")
    rows.append(f7)
    rows.append(_twin(f7, right=exact(text(case_free("ab"))),
                      note="the pattern read case-insensitively, as another interpreter reads it"))

    # S0 F6(b): a sampler that draws outside its language falsifies
    # nothing
    rows.append(Row("f6b_draw_outside", "S0 F6(b)", "subset",
                    _lang("f6b_a", lambda v: v == "a", exact(text(lit("a"))), ["a", "b"], ["a"],
                          draws_any=True, kind="string"),
                    _lang("f6b_b", lambda v: v == "a", exact(text(lit("a"))), ["a"], ["a"],
                          kind="string"),
                    holds=True, note="the relation holds; a drawn non-member breaks nothing"))

    # S0 F8 and PR 45: a decimal with a precision and no scale
    add(Row("f8_decimal_digits", "S0 F8; PR 45", "subset",
            _lang("f8_a", closed({"x": decimal_digits(3)}), bounded(rec(("x", ANY)), NOTHING),
                  [{"x": v} for v in (1, 12, 123, 99, 5)]),
            _lang("f8_b", closed({"x": decimal_digits(2)}), bounded(rec(("x", ANY)), NOTHING),
                  [{"x": v} for v in (1, 12, 99)]),
            {"x": 123}, scope="numbers",
            ml=("pydantic",
                "create_model('A', __config__=ConfigDict(extra='forbid'), "
                "x=(Annotated[Decimal, Field(max_digits=3)], ...))",
                "create_model('B', __config__=ConfigDict(extra='forbid'), "
                "x=(Annotated[Decimal, Field(max_digits=2)], ...))")))

    # PR 52's review: a bound inside an optional field's arm
    def opt_upto(n):
        return closed({"x": either(is_null, both(strict_int, lambda v: v <= n))})
    add(Row("pr52_optional_arm_number", "PR 52 review", "subset",
            _lang("pr52n_a", opt_upto(5), bounded(rec(("x", ANY)), rec(("x", choice(None)))),
                  [{"x": None}] + [{"x": i} for i in range(0, 6)]),
            _lang("pr52n_b", opt_upto(3), bounded(rec(("x", ANY)), rec(("x", choice(None)))),
                  [{"x": None}] + [{"x": i} for i in range(0, 4)]),
            {"x": 4}, scope="numbers",
            ml=("pydantic",
                "create_model('A', __config__=ConfigDict(extra='forbid', strict=True), "
                "x=(Optional[Annotated[int, Field(le=5)]], ...))",
                "create_model('B', __config__=ConfigDict(extra='forbid', strict=True), "
                "x=(Optional[Annotated[int, Field(le=3)]], ...))")))

    def one_char(lo, hi):
        return lambda v: isinstance(v, str) and len(v) == 1 and lo <= v <= hi
    arm_a = closed({"x": either(is_null, one_char("a", "c"))})
    arm_b = closed({"x": either(is_null, one_char("a", "b"))})
    pool = [{"x": None}, {"x": "a"}, {"x": "b"}, {"x": "c"}, {"x": "d"}, {"x": "c\n"}]
    pr52 = Row("pr52_optional_arm_text", "PR 52 review", "subset",
               _lang("pr52t_a", arm_a,
                     exact(rec(("x", union(choice(None), text(chars((97, 99))))))), pool,
                     [{"x": None}, {"x": "a"}, {"x": "b"}, {"x": "c"}]),
               _lang("pr52t_b", arm_b,
                     exact(rec(("x", union(choice(None), text(chars((97, 98))))))), pool,
                     [{"x": None}, {"x": "a"}, {"x": "b"}]),
               {"x": "c"},
               ml=("pydantic",
                   "create_model('A', __config__=ConfigDict(extra='forbid'), "
                   "x=(Optional[Annotated[str, StringConstraints(pattern=r'^[a-c]$')]], ...))",
                   "create_model('B', __config__=ConfigDict(extra='forbid'), "
                   "x=(Optional[Annotated[str, StringConstraints(pattern=r'^[ab]$')]], ...))"))
    add(pr52, _twin(pr52, right=exact(rec(("x", union(choice(None), TEXT)))),
                    note="the constraint inside the optional arm dropped"))

    # PR 54's review, the shapes a closed record term states
    text_or_null = closed({"x": either(is_null, is_text)})
    text_only = closed({"x": is_text})
    pool = [{"x": None}, {"x": ""}, {"x": "a"}, {"x": "b"}, {"x": "ba"}, {"x": 1}]
    tn_term = exact(rec(("x", union(choice(None), TEXT))))
    t_term = exact(rec(("x", TEXT)))

    def pr54(rid, note, right_lang, newer, twin_term, witness):
        left = CorpusLanguage(rid + "_a", text_or_null, tn_term, pool=tuple(pool))
        row = Row(rid, "PR 54 review", "subset", left, right_lang, witness,
                  ml=("jsonschema", _obj({"x": {"anyOf": [STR, NULL]}}), _obj({"x": newer})))
        add(row, _twin(row, right=twin_term, note=note))

    pr54("pr54_outer_type_excludes_null", "the outer type read only inside the arm",
         _lang("pr54a_b", text_only, t_term, pool),
         {"type": "string", "anyOf": [STR, NULL]}, tn_term, {"x": None})
    a_only = closed({"x": one_of("a")})
    row = Row("pr54_outer_const_excludes_null", "PR 54 review", "subset",
              _lang("pr54b_a", closed({"x": one_of("a", None)}),
                    exact(rec(("x", choice("a", None)))), pool, [{"x": "a"}, {"x": None}]),
              _lang("pr54b_b", a_only, exact(rec(("x", choice("a")))), pool, [{"x": "a"}]),
              {"x": None},
              ml=("jsonschema", _obj({"x": {"anyOf": [{"type": "string", "const": "a"}, NULL]}}),
                  _obj({"x": {"const": "a", "anyOf": [STR, NULL]}})))
    add(row, _twin(row, right=exact(rec(("x", choice("a", None)))),
                   note="the outer const read only inside the arm"))
    pr54("pr54_oneof_arm_admits_null", "null read as one arm though two arms hold it",
         _lang("pr54c_b", text_only, t_term, pool),
         {"oneOf": [{"type": ["string", "null"]}, NULL]}, tn_term, {"x": None})
    starts_b = closed({"x": either(is_null, both(is_text, lambda v: v.startswith("b")))})
    pr54("pr54_anyof_and_oneof", "the oneOf beside the anyOf ignored",
         _lang("pr54d_b", starts_b,
               exact(rec(("x", union(choice(None), text(cat(lit("b"), ANY_STRING)))))), pool),
         {"anyOf": [STR, NULL], "oneOf": [{"type": "string", "pattern": "^b"}, NULL]},
         tn_term, {"x": "a"})
    pr54("pr54_keywords_on_null_arm", "the keywords on the null arm ignored",
         _lang("pr54e_b", text_only, t_term, pool),
         {"anyOf": [STR, {"type": "null", "not": {}}]}, tn_term, {"x": None})

    int_list = list_of(integer)
    pool = [{"x": None}, {"x": []}, {"x": [1]}, {"x": [1, 2, 3]}]
    add(Row("pr54_minitems_beside_arm_minlength", "PR 54 review", "subset",
            _lang("pr54f_a", closed({"x": either(is_null, int_list)}),
                  bounded(rec(("x", union(choice(None), items(ANY)))), rec(("x", choice(None)))),
                  pool),
            _lang("pr54f_b", closed({"x": either(is_null, list_of(integer, 3))}),
                  bounded(rec(("x", union(choice(None), items(ANY, 3)))),
                          rec(("x", choice(None)))), pool),
            {"x": [1]}, scope="lists",
            ml=("jsonschema",
                _obj({"x": {"anyOf": [{"type": "array", "items": {"type": "integer"}}, NULL]}}),
                _obj({"x": {"minItems": 3, "anyOf": [
                    {"type": "array", "items": {"type": "integer"}, "minLength": 0}, NULL]}}))))
    add(Row("pr54_minlength_on_plain_array", "PR 54 review", "subset",
            _lang("pr54g_a", closed({"x": int_list}),
                  bounded(rec(("x", items(ANY))), rec(("x", items(NOTHING, 0, 0)))),
                  pool[1:]),
            _lang("pr54g_b", closed({"x": list_of(integer, 3)}),
                  bounded(rec(("x", items(ANY, 3))), NOTHING), pool[1:]),
            {"x": [1]}, scope="lists",
            ml=("jsonschema",
                _obj({"x": {"type": "array", "items": {"type": "integer"}, "minLength": 3}}),
                _obj({"x": {"type": "array", "items": {"type": "integer"}, "minItems": 3}}))))

    pool = [{"x": None}] + [{"x": "a" * n} for n in range(0, 7)]
    row = Row("pr54_field_length_over_arm", "PR 54 review", "subset",
              _lang("pr54h_a", closed({"x": either(is_null, constrained_length(1, 3))}),
                    exact(rec(("x", union(choice(None), text(rep(ANY_CHAR, 1, 3)))))), pool),
              _lang("pr54h_b", closed({"x": either(is_null, constrained_length(3))}),
                    exact(rec(("x", union(choice(None), text(rep(ANY_CHAR, 3, None)))))), pool),
              {"x": "a"},
              ml=("pydantic",
                  "create_model('A', __config__=ConfigDict(extra='forbid'), x=(Annotated["
                  "Optional[Annotated[str, MinLen(5)]], Field(min_length=1, max_length=3)], ...))",
                  "create_model('B', __config__=ConfigDict(extra='forbid'), "
                  "x=(Annotated[Optional[str], Field(min_length=3)], ...))"))
    add(row, _twin(row, left=exact(rec(("x", choice(None)))),
                   note="the arm's MinLen(5) read over the field's max_length=3"))

    def at_least_n(n):
        return closed({"x": either(is_null, both(strict_int, lambda v: v >= n))})
    add(Row("pr54_field_ge_over_arm", "PR 54 review", "subset",
            _lang("pr54i_a", at_least_n(3), bounded(rec(("x", ANY)), rec(("x", choice(None)))),
                  [{"x": None}] + [{"x": i} for i in range(3, 8)]),
            _lang("pr54i_b", at_least_n(5), bounded(rec(("x", ANY)), rec(("x", choice(None)))),
                  [{"x": None}] + [{"x": i} for i in range(5, 8)]),
            {"x": 3}, scope="numbers",
            ml=("pydantic",
                "create_model('A', __config__=ConfigDict(extra='forbid', strict=True), "
                "x=(Optional[Annotated[int, Ge(3)]], ...))",
                "create_model('B', __config__=ConfigDict(extra='forbid', strict=True), "
                "x=(Annotated[Optional[Annotated[int, Ge(3)]], Field(ge=5)], ...))")))

    # PR 53's second review (S1, S1b, S1c)
    pool = [{"x": None}] + [{"x": "a" * n} for n in range(0, 10)]
    row = Row("pr53_outer_and_arm_length", "PR 53 review (S1)", "subset",
              _lang("pr53a_a", closed({"x": either(is_null, length(0, 5))}),
                    exact(rec(("x", union(choice(None), text(rep(ANY_CHAR, 0, 5)))))), pool),
              _lang("pr53a_b", closed({"x": either(is_null, length(0, 3))}),
                    exact(rec(("x", union(choice(None), text(rep(ANY_CHAR, 0, 3)))))), pool),
              {"x": "aaaa"},
              ml=("jsonschema",
                  _obj({"x": {"maxLength": 5, "anyOf": [{"type": "string", "maxLength": 8}, NULL]}}),
                  _obj({"x": {"maxLength": 3, "anyOf": [{"type": "string", "maxLength": 8}, NULL]}})))
    add(row, _twin(row, right=exact(rec(("x", union(choice(None), text(rep(ANY_CHAR, 0, 8)))))),
                   note="the arm's maxLength read over the outer one"))
    pool = [{"x": None}, {"x": "a"}, {"x": "b"}, {"x": ""}]
    not_a = closed({"x": either(is_null, both(is_text, lambda v: v != "a"))})
    row = Row("pr53_not_inside_arm", "PR 53 review (S1b)", "subset",
              _lang("pr53b_a", text_or_null, tn_term, pool),
              _lang("pr53b_b", not_a,
                    exact(rec(("x", union(choice(None), inter(TEXT, complement(choice("a"))))))),
                    pool),
              {"x": "a"},
              ml=("jsonschema", _obj({"x": {"anyOf": [STR, NULL]}}),
                  _obj({"x": {"anyOf": [{"type": "string", "not": {"const": "a"}}, NULL]}})))
    add(row, _twin(row, right=tn_term, note="the not inside the arm unread"))

    pool = [{"x": v} for v in (True, False, 0, 1, 0.0, 1.0, "yes", "No", "TRUE", "maybe", 2)]
    lax_rec = closed({"x": lax_bool})
    lax_term = exact(rec(("x", LAX_BOOL)))
    strict_term = exact(rec(("x", choice(True, False))))
    row = Row("pr53_field_strict", "PR 53 review (S1c)", "subset",
              _lang("pr53c_a", lax_rec, lax_term, pool),
              _lang("pr53c_b", closed({"x": strict_bool}), strict_term, pool,
                    [{"x": True}, {"x": False}]),
              {"x": 1},
              ml=("pydantic", "create_model('A', __config__=ConfigDict(extra='forbid'), "
                              "x=(bool, ...))",
                  "create_model('B', __config__=ConfigDict(extra='forbid'), "
                  "x=(Annotated[bool, Field(strict=True)], ...))"))
    add(row, _twin(row, left=strict_term, note="lax mode's conversion unread"))

    # ml-public-schema-inclusion #1 and #96 family 8: lax to strict
    # pydantic, and extra='forbid'
    row = Row("psi1_model_strict", "ml-public-schema-inclusion #1; #96 family 8", "subset",
              _lang("psi1s_a", lax_rec, lax_term, pool),
              _lang("psi1s_b", closed({"x": strict_bool}), strict_term, pool,
                    [{"x": True}, {"x": False}]),
              {"x": "yes"},
              ml=("pydantic", "create_model('A', __config__=ConfigDict(extra='forbid'), "
                              "x=(bool, ...))",
                  "create_model('B', __config__=ConfigDict(extra='forbid', strict=True), "
                  "x=(bool, ...))"))
    add(row, _twin(row, left=strict_term, note="lax mode's conversion unread"))
    pool = [{"x": "a"}, {"x": "a", "y": 1}, {"x": "b", "z": None}]
    open_x = opened({"x": is_text})
    add(Row("psi1_extra_forbid", "ml-public-schema-inclusion #1", "subset",
            _lang("psi1e_a", open_x, bounded(ANY, rec(("x", TEXT))), pool),
            _lang("psi1e_b", closed({"x": is_text}), exact(rec(("x", TEXT))), pool),
            {"x": "a", "y": 1}, scope="open",
            ml=("pydantic", "create_model('A', x=(str, ...))",
                "create_model('B', __config__=ConfigDict(extra='forbid'), x=(str, ...))")))
    add(Row("psi1_extra_forbid_open_term", "ml-public-schema-inclusion #1", "subset",
            _lang("psi1o_a", open_x, exact(rec(("x", TEXT), rest=ANY)), pool),
            _lang("psi1o_b", closed({"x": is_text}), exact(rec(("x", TEXT))), pool),
            {"x": "a", "y": 1}, scope="open",
            note="an open record term is refused (InvalidTerm)", tags=("refused",),
            refusal="this version reads a closed record only"))

    # #96 family 1: a nested record's presence read as the truth value
    pool = [{"x": {}}, {"x": True}, {"x": False}, {"x": {"y": 1}}]
    row = Row("fam1_nested_record_presence", "#96 family 1", "subset",
              _lang("fam1_a", closed({"x": lambda v: v == {} and isinstance(v, dict)}),
                    exact(rec(("x", rec()))), pool, [{"x": {}}]),
              _lang("fam1_b", closed({"x": strict_bool}), exact(rec(("x", choice(True, False)))),
                    pool, [{"x": True}, {"x": False}]),
              {"x": {}},
              ml=("jsonschema", _obj({"x": _obj({})}), _obj({"x": {"type": "boolean"}})))
    add(row, _twin(row, left=exact(rec(("x", choice(True)))),
                   note="the nested record read as true"))

    # #96 family 2: a root const or enum on an object schema
    pool = [{"x": "a"}, {"x": "b"}, {"x": ""}]
    for how, kw in (("enum", {"enum": [{"x": "a"}]}), ("const", {"const": {"x": "a"}})):
        row = Row(f"fam2_root_{how}", "#96 family 2", "subset",
                  _lang(f"fam2{how[0]}_a", text_only, t_term, pool),
                  _lang(f"fam2{how[0]}_b", closed({"x": one_of("a")}), exact(rec(("x", choice("a")))),
                        pool, [{"x": "a"}]),
                  {"x": "b"},
                  ml=("jsonschema", _obj({"x": STR}), _obj({"x": STR}, **kw)))
        add(row, _twin(row, right=t_term, note=f"the root {how} unread"))

    # #96 family 3: an items $ref beside sibling keywords
    pool = [{"x": []}, {"x": ["a"]}, {"x": ["aa"]}, {"x": ["aaa"]}]
    add(Row("fam3_items_ref_siblings", "#96 family 3", "subset",
            _lang("fam3_a", closed({"x": list_of(length(0, 3))}),
                  bounded(rec(("x", items(ANY))), rec(("x", items(NOTHING, 0, 0)))), pool),
            _lang("fam3_b", closed({"x": list_of(length(0, 2))}),
                  bounded(rec(("x", items(ANY))), rec(("x", items(NOTHING, 0, 0)))), pool),
            {"x": ["aaa"]}, scope="lists",
            ml=("jsonschema",
                _obj({"x": {"type": "array", "items": {"$ref": "#/$defs/s"}}},
                     **{"$defs": {"s": {"type": "string", "maxLength": 3}}}),
                _obj({"x": {"type": "array", "items": {"$ref": "#/$defs/t", "maxLength": 2}}},
                     **{"$defs": {"t": {"type": "string", "maxLength": 5}}}))))

    # #96 family 4: NaN passes every bound
    nan = float("nan")
    add(Row("fam4_nan_passes_bounds", "#96 family 4", "subset",
            _lang("fam4_a", closed({"x": both(is_number, lambda v: not v < 0 and not v > 0)}),
                  bounded(rec(("x", ANY)), rec(("x", choice(0)))), [{"x": 0}, {"x": nan}]),
            _lang("fam4_b", closed({"x": integer}), bounded(rec(("x", ANY)), rec(("x", choice(0)))),
                  [{"x": 0}, {"x": 1}]),
            {"x": nan}, scope="numbers", note="NaN is no JSON value, so no witness counts",
            tags=("no_value",),
            ml=("jsonschema", _obj({"x": {"type": "number", "minimum": 0, "maximum": 0}}),
                _obj({"x": {"type": "integer"}}))))

    # #96 family 5: multipleOf past 2^53 in the validator's arithmetic
    m = 2 ** 53 + 1
    add(Row("fam5_multiple_of_past_2_53", "#96 family 5", "subset",
            _lang("fam5_a", closed({"x": both(integer, multiple_of(m))}),
                  bounded(rec(("x", ANY)), rec(("x", choice(0)))),
                  [{"x": 0}, {"x": m}, {"x": 2.0 ** 54}]),
            _lang("fam5_b", closed({"x": both(integer, multiple_of(m),
                                              lambda v: not same(v, 2 ** 54))}),
                  bounded(rec(("x", ANY)), rec(("x", choice(0)))), [{"x": 0}, {"x": m}]),
            {"x": 2.0 ** 54}, scope="numbers",
            ml=("jsonschema", _obj({"x": {"type": "integer", "multipleOf": m}}),
                _obj({"x": {"type": "integer", "multipleOf": m, "not": {"const": 2 ** 54}}}))))

    # #96 family 6: a JSON Schema integer admits 1.0
    add(Row("fam6_integer_admits_float", "#96 family 6", "subset",
            _lang("fam6n_a", closed({"x": integer}), bounded(rec(("x", ANY)), rec(("x", choice(1)))),
                  [{"x": 1}, {"x": 1.0}, {"x": 2}]),
            _lang("fam6n_b", closed({"x": strict_int}),
                  bounded(rec(("x", ANY)), NOTHING), [{"x": 1}, {"x": 2}]),
            {"x": 1.0}, scope="numbers",
            ml=("mixed", _obj({"x": {"type": "integer"}}),
                "create_model('B', __config__=ConfigDict(extra='forbid', strict=True), "
                "x=(int, ...))"),
            note="older side is the JSON Schema {x: integer}"))
    row = Row("fam6_enum_admits_float", "#96 family 6", "subset",
              _lang("fam6e_a", closed({"x": both(integer, one_of(1))}), exact(rec(("x", choice(1)))),
                    [{"x": 1}, {"x": 1.0}], [{"x": 1}, {"x": 1.0}]),
              _lang("fam6e_b", closed({"x": both(integer_draft4, one_of(1))}),
                    bounded(rec(("x", choice(1))), NOTHING), [{"x": 1}], [{"x": 1}]),
              {"x": 1.0},
              ml=("jsonschema", _obj({"x": {"type": "integer", "enum": [1]}}),
                  _obj({"x": {"type": "integer", "enum": [1]}}, **{"$schema": DRAFT4})))
    add(row, _twin(row, right=exact(rec(("x", choice(1)))),
                   note="draft-04's integer read as 2020-12's"))

    # #96 family 7: a pydantic Literal[1] admits True and 1.0
    pool = [{"x": 1}, {"x": True}, {"x": 1.0}, {"x": 2}, {"x": False}]
    row = Row("fam7_literal_admits_true", "#96 family 7", "subset",
              _lang("fam7_a", closed({"x": lax_literal_one}), exact(rec(("x", choice(1, True)))),
                    pool, [{"x": 1}, {"x": True}, {"x": 1.0}]),
              _lang("fam7_b", closed({"x": one_of(1)}), exact(rec(("x", choice(1)))), pool,
                    [{"x": 1}, {"x": 1.0}]),
              {"x": True},
              ml=("mixed", "create_model('A', __config__=ConfigDict(extra='forbid'), "
                           "x=(Literal[1], ...))",
                  _obj({"x": {"const": 1}})))
    add(row, _twin(row, left=exact(rec(("x", choice(1)))),
                   note="Literal[1] read as the number 1 alone"))

    # #96 family 9: a word boundary, decided within the budget
    def word_x(v) -> bool:
        return isinstance(v, str) and re.search(r"\bx", v, re.ASCII) is not None
    add(Row("fam9_word_boundary", "#96 family 9", "subset",
            _lang("fam9_a", word_x,
                  exact(text(cat(alt(EPSILON, cat(ANY_STRING, NOT_WORD)), lit("x"), ANY_STRING))),
                  ["x", " x", "ax", "x y"], kind="string"),
            _lang("fam9_b", lambda v: v == "x", exact(text(lit("x"))), ["x"], ["x"],
                  kind="string"),
            " x"))

    # JSON kinds (ruling 2026-12-14): a boolean is never a number
    add(Row("kinds_true_is_not_one", "consolidate-text-proving #97, #98", "subset",
            _lang("kt_a", lambda v: v is True, exact(choice(True)), [True], [True], kind="string"),
            _lang("kt_b", lambda v: is_number(v) and v == 1, exact(choice(1)), [1, 1.0], [1, 1.0],
                  kind="string"),
            True))
    add(Row("kinds_one_is_one_point_zero", "consolidate-text-proving #97, #98", "=",
            _lang("ko_a", lambda v: is_number(v) and v == 1, exact(choice(1)), [1, 1.0], [1, 1.0],
                  kind="string"),
            _lang("ko_b", lambda v: is_number(v) and v == 1, exact(choice(1.0)), [1.0, 1],
                  [1, 1.0], kind="string"),
            holds=True, note="1 and 1.0 are one JSON number"))
    # text (ruling 2026-12-14): a surrogate pair escape is the astral
    # character, so a term holding the pair misdescribes the language
    for word in ("!=", "not subset"):
        add(Row(f"text_pair_term_{'ne' if word == '!=' else 'not_subset'}",
                "consolidate-text-proving #97, #98", word,
                _lang(f"tp{len(word)}_a", lambda v: v == "\U0001f600",
                      exact(text(lit(PAIR))), ["\U0001f600"], ["\U0001f600"],
                      kind="string"),
                _lang(f"tp{len(word)}_b", lambda v: v == "\U0001f600",
                      exact(text(lit("\U0001f600"))), ["\U0001f600"], ["\U0001f600"],
                      kind="string"),
                misdescribed=True,
                note="the left term spells the pair; the language holds the character"))
    return rows


ROWS: list = _rows()
# a language of a JSON Schema states the schema in its persisted form
for _row in ROWS:
    if _row.ml:
        for _language, _spec in zip((_row.left, _row.right), _row.ml[1:]):
            if isinstance(_spec, dict):
                _language.schema = _spec
BY_ID = {row.id: row for row in ROWS}
assert len(BY_ID) == len(ROWS), "corpus row ids are distinct"


# ---- the refusals mathema-language makes, each with its origin ----------

#: `(of, reason, origin)`: what mathema-language declines to state a
#: term for, the reason it gives, and the commit the refusal came from
REFUSALS = (
    ("pattern", "a possessive repeat or atomic group", "ed4e679, cc4f7e4, 1ca95ac"),
    ("pattern", "a scoped or unread flag", "ed4e679, cc4f7e4"),
    ("pattern", "the LOCALE flag", "ed4e679"),
    ("pattern", "a pydantic pattern the rust regex engine is not shown to read as re does",
     "d80f173"),
    ("pattern", "a negated category class", "cc4f7e4, 1ca95ac"),
    ("pattern", "a repeat of at most zero", "243a721"),
    ("pattern", "a lookahead or lookbehind", "ed4e679"),
    ("pattern", "a backreference", "ed4e679"),
    ("pattern", "a conditional", "ed4e679"),
    ("pattern", "an assertion inside an unbounded repeat", "ed4e679"),
    ("pattern", "a word boundary over characters that differ between Python versions",
     "1ca95ac"),
    ("pattern", "a version pin other than the running interpreter's, read differently there",
     "1ca95ac"),
    ("record", "a decimal with one of its two digit limits", "bfe6ddf, 89de213"),
    ("record", "a custom validator", "89de213"),
    ("record", "a JSON Schema keyword the validator enforces and the adaptor does not read",
     "0f5f45f"),
    ("record", "a JSON Schema shape keyword read roughly", "0d9cd23"),
    ("record", "a lax pydantic model read against another library's validation", "1450ffb"),
    ("record", "the extra setting or an alias of a nested model", "1450ffb"),
    ("record", "additionalProperties as a schema, or a required key no property names",
     "1450ffb"),
    ("record", "a field-level strict, or an optional union outside the form read", "94572d9"),
    ("record", "list items other than a scalar type or an enum", "24dca01"),
    ("record", "record items of a list field", "0f5f45f"),
    ("record", "a text past the characters z3 holds", "89de213"),
    ("record", "records of an ecosystem the encoding does not read", "89de213"),
    ("record", "an argparse type converter other than a text one", "b524f25"),
    ("record", "a check of the schema's own", "89de213"),
    ("record", "a divisor the encoding does not read", "89de213"),
    ("record", "a JSON Schema of a dialect other than 2020-12", "9e4ef50"),
)


def declined_row(index: int) -> Row:
    """A row relating a language whose term is declined, for the refusal
    at `index`, to the closed records of one text field."""
    of, reason, _ = REFUSALS[index]
    pool = [{"x": "a"}, {"x": 1}]
    left = CorpusLanguage(f"declined_{index}", closed({"x": is_text}),
                          declined={"of": of, "reason": reason}, pool=tuple(pool))
    right = CorpusLanguage(f"declined_{index}_b", closed({"x": is_text}),
                           exact(rec(("x", TEXT))), pool=tuple(pool))
    return Row(f"refusal_{index}", "ruling #81", "subset", left, right, holds=True)
