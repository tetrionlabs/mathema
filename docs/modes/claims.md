# `mathema claims`

The claim authoring surface for one function: list what's declared,
render the standard claims mathema suggests for it, and adopt a
suggestion into the declared layer. Adoption is an explicit step, which
a person or an agent may take; a suggestion never lives in any record
until it is adopted.

```bash
mathema claims KEY                  # list the declared claims
mathema claims KEY --suggest        # render the suggested standard claims
mathema claims KEY --adopt NAME     # write one into the declared layer
mathema claims KEY --write          # write the policy rows
```

## Arguments

| Flag | Meaning |
|---|---|
| `key` | module-qualified function key (`functions.softmax`) |
| `--suggest` | render the suggested standard claims with laws, in three sections: individual claims, questions with candidate answers, and claims likely to be unknowable |
| `--adopt NAME` | write the named suggestion into `claims/adopted.claims.yaml` |
| `--write` | write the policy rows mathema suggests, what each parameter does with a value that is not there, into `claims/policies.claims.yaml`, each under the name the record prints, a contradicted one with the contradiction in its note |
| `--root` | project root (default: the nearest ancestor holding `.mathema/` within the enclosing git repository, else that repository, else `.`; never the home directory) |
| `--format` | `text` (default) or `json`: emit `--suggest`'s rows columnar, matching the MCP `suggest_claims` tool |
| `--output FILE` | write the report to a file instead of stdout |

## Policy rows

Beside the declared claims, `mathema claims KEY` lists the policy rows
the record carries: what the function does with a missing or absent
input, grouped by state ([missing values](../missing-values.md) says
what each word means). `--write` writes them to
`claims/policies.claims.yaml` under their record names (`missing[x]`,
`missing[xs, null]`, `absent[x]`, `absent[d.note, unset]` for a key
along a path), each with a note saying where it
came from. A row the code contradicts is written too, its note saying
so with the date, and the write line names the three ways out: change
the word, change the code, or accept it as a discovery. A raise no
claim accounts for has no word to write; the write line names the claim
to state instead. Changing a policy is then editing one word.

## Where suggestions live (and where they never do)

Suggestions are helpers for authoring standard claims, determinism,
reproducibility, domain safety, a missing-value policy, inferred from
the function's structure and types. They are rendered for a decision,
not recorded as fact:

- A verified record (`.mathema/verified/`) never contains a suggestion.
  `mathema check` displays suggested claims' adjudications so you can
  see whether one is worth adopting, but only claims you actually
  stated gate an exit code. A *falsified* suggestion is still shown
  prominently: it's real knowledge about the function, and a reason
  not to adopt.
- The declared layer is a consolidation of authoring surfaces
  (docstring claims, decorators, declared YAML), so an adopted
  suggestion goes there, as an ordinary declared claim in
  `claims/adopted.claims.yaml`, indistinguishable from one you wrote
  by hand, and gated like one from then on.

## Worked example

`functions.py` holds the `softmax` from the
[`check` worked example](check.md#worked-example-softmax-start-to-finish),
without its `Claims:` block:

<!-- example: adopt file=functions.py -->
```python
import math
from typing import Annotated
from mathema.types import Shape

def softmax(scores: Annotated[list[float], Shape("n")]) -> Annotated[list, Shape("n")]:
    """Turn a vector of real-valued scores into a probability distribution."""
    if not scores:
        raise ValueError("softmax needs at least one score")
    m = max(scores)
    exps = [math.exp(s - m) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]
```

<!-- example: adopt session -->
```
$ mathema claims functions.softmax
functions.softmax: no declared claims (to list candidates, run: mathema claims functions.softmax --suggest)
$ mathema claims functions.softmax --suggest
functions.softmax: 9 suggested claim(s) (adopt with: mathema claims KEY --adopt NAME)
  effects: no side effects
 individual claims:
  - is_deterministic: f(scores) == f(scores)  [route best]
  - is_state_safe: f(scores) == f(scores)  [route best]
  - is_empty_safe[scores]: is_empty_safe(scores)  [route examine]
  - is_dimension_safe[f]: is_dimension_safe(f)  [route examine]
  - preserves_length: dim(f(scores), 0) == dim(scores, 0)  [route probe]
  - is_permutation_of_input: sorted(f(scores)) == sorted(scores)  [route probe]
  - preserves_type: type(f(scores)) == type(scores)  [route probe]
  - is_sorted_output: is_sorted_output(f(scores))  [route examine]
  - is_missing_safe[f]: is_missing_safe(f)  [route examine]
$ mathema claims functions.softmax --adopt is_deterministic --root .
adopted is_deterministic into ./claims/adopted.claims.yaml: f(scores) == f(scores)
$ mathema claims functions.softmax
functions.softmax: 1 declared claim(s)
  - is_deterministic: f(scores) == f(scores)  [route best]
functions.softmax: 1 policy row about scores
  confirmed by the code (to write these, run: mathema claims functions.softmax --write):
    holds     missing[scores]: missing(f, scores) propagates   [default for a list[float] slot that may be nan; confirmed on 4 calls. Change the word to raises or drops if f should do otherwise; to keep it, run: mathema claims functions.softmax --write]
```

The adopted stanza is plain declared-claims YAML, so it's yours to
edit or delete like anything else in the file:

<!-- example: adopt run -->
```bash
cat claims/adopted.claims.yaml
```

<!-- example: adopt output -->
```yaml
functions.softmax:
  claims:
  - name: is_deterministic
    statement: f(scores) == f(scores)
    route: best
    grammar: mathema
```

## The three sections

`--suggest` lists its suggestions in three sections.

- **Individual claims** stand alone: each answers a question no other
  suggestion answers.
- **Questions with candidate answers.** The battery volunteers every
  candidate it knows, so a scalar function earns both monotonicity
  directions and all three curvature answers per parameter. Those are
  not independent claims: `monotonic_increasing[x]` and
  `monotonic_decreasing[x]` answer one question (which way does f move
  in x), and `affine[x]`, `convex[x]`, `concave[x]` answer another
  (which way does f bend in x). Each question is listed by its
  `aspect[target]` (`monotonicity[x]`, `shape[x]`, `symmetry`) with
  its candidate answers under it. More than one answer may hold (an
  affine function is convex and concave too), so adopt every answer
  that does; they are never contradictions. The table is
  `mathema.families.CLAIM_ASPECTS`.
- **Likely to be unknowable.** `is_state_safe`, `is_deterministic` and
  `is_reproducible` are decided by reading the function's source. When
  that reading meets something it cannot read (`getattr`, a library
  function it has no entry for), the suggestion is listed here with that
  reason on the line below it. It is never adopted unless named.

The effects the reading finds are always shown, on a line under the
count. `is_state_safe` is suggested only for a function with no side
effects at its default values: when the reading already sees a write,
the effects line states it and there is nothing to adopt. For a function
that stores a rate in the environment:

<!-- example: env-write file=rates.py -->
```python
import os


def remember(rate: float) -> float:
    """Store the rate for later runs and return it."""
    os.environ["R"] = str(rate)
    return rate
```

<!-- example: env-write run -->
```bash
mathema claims rates.remember --suggest --root .
```

<!-- example: env-write output match=subset -->
```text
rates.remember: 12 suggested claim(s) (adopt with: mathema claims KEY --adopt NAME)
  effects: changes os.environ (os.environ['R'] = ...)
 individual claims:
```

A stronger relation, a genuine contradiction where adopting a second
member is not a refinement but a conflict, lives in the separate
`mathema.families.EXCLUSIVE_GROUPS`: `--adopt` refuses a member whose
exclusive group already has a declared member, naming the clash. No
exclusive group is populated today, since every shipped family that
shares a question does so as alternatives (affine implies both convex
and concave, so those three are alternatives, not rivals), not as a
contradiction.

### What is read from a test, and why the rest is not

The reader parses each test file and never imports it, so a test is read
from its source alone, and the function it calls is found through the
test's own imports and keyed by the module that defines it (a function
re-exported from a package `__init__` is keyed where it is written). An
assertion becomes a claim when it compares one call of a project function,
with literal arguments, against literals:

| the test asserts | the claim reads |
|---|---|
| `assert discounted(100.0, 0.25) == 75.0` | `f(100.0, 0.25) == 75.0` |
| `assert 75.0 == discounted(100.0, 0.25)` | `f(100.0, 0.25) == 75.0`, the same claim |
| `assert safe_sqrt(4.0) != 3.0` | `f(4.0) != 3.0` |
| `assert 0 < compound(1.0, 0.01, 30)` | `f(1.0, 0.01, 30) > 0` |
| `assert 5.0 >= discounted(5.0, 0.5) >= 0` | `0 <= f(5.0, 0.5) <= 5.0` |
| `assert compound(100.0, 0.05, 2) == pytest.approx(110.25)` | `abs(f(100.0, 0.05, 2) - 110.25) <= 0.00011025` |
| `assert compound(1.0, 0.1, 10) == approx(2.5937, abs=1e-4)` | `abs(f(1.0, 0.1, 10) - 2.5937) <= 1e-4` |
| `with pytest.raises(ValueError): safe_sqrt(-1.0)` | `raises(f(-1.0), ValueError)` |
| `pytest.raises(BillingError, discounted, 10.0, -0.1)` | `raises(f(10.0, -0.1), BillingError)` |
| `result = discounted(100.0, 0.25)`, then `assert result == 75.0` | `f(100.0, 0.25) == 75.0` |
| `price = 100.0`, then `assert discounted(price, 0.25) == 75.0` | `f(100.0, 0.25) == 75.0` |
| row `(80.0, 0.5, 40.0)` of `@pytest.mark.parametrize("price, rate, expected", ...)` over `assert discounted(price, rate) == expected` | `f(80.0, 0.5) == 40.0` |

A sentence is written with the call first and a chain running upwards, so
an assertion and its mirror image are one claim, and two assertions
anywhere in the tests that read as the same sentence about the same
function give one claim listing both. `pytest.approx` becomes the
tolerance pytest itself computes at the expected value, written into the
sentence as a number: `abs=` alone allows `abs`, and otherwise it is the
larger of `rel` times the expected value (`rel` is 1e-6 unless given) and
`abs` (1e-12 unless given). `pytest.raises` with `match=` reads as the
exception type alone, since the claim states the type and not the
message. A name the test binds stands for its value only when it is
bound once, at the top of the test's body and before the assertion, to a
literal or to one call with literal arguments. Other statements in the
test, such as `random.seed(0)`, do not keep the assertions after them
from being read, and neither do autouse fixtures: the claim is decided by
mathema's own routes, so an assertion that only held because of them
comes back falsified, as a finding, and is never staged. A finding read
from such a test names the earlier statements in the test
(`read from: tests/test_auth.py:265, after: auth._write_config({...})`),
since one of them may be what makes the claim true, and then the function
is not at fault.

A claim is named after the test and the assertion's place in it:
`test_<name>_<k>`, `<name>` the test function's name without its `test_`
prefix and `<k>` the assertion's position among the test's assertions,
counting those not read, so a name does not move when the reader learns a
new shape. A parametrize row adds `_r<j>`, and a name another sentence on
the same function already holds gets `_2`.

Everything else is listed as `not read:` with one of these reasons:

| reason | for example |
|---|---|
| the test takes fixtures (`tmp_path`); test-backed claims are not read yet | `def test_export(tmp_path):` |
| the test uses fixtures (`db`); test-backed claims are not read yet | `@pytest.mark.usefixtures("db")` |
| hypothesis @given strategies are not read yet | `@given(st.floats(0, 1))` |
| the test is marked xfail (or skip, skipif) | `@pytest.mark.xfail` |
| parametrize on a class or module is not read yet | `pytestmark = pytest.mark.parametrize(...)` |
| stacked parametrize decorators are not read yet | two `@pytest.mark.parametrize` on one test |
| parametrize with indirect= passes the rows through fixtures | `indirect=True` |
| parametrize row 3 (line 9): the row carries marks | `pytest.param(..., marks=pytest.mark.xfail)` |
| parametrize row 2 (line 8): `math.pi` is not a literal | a row holding a computed value |
| an async test is not read | `async def test_fetch():` |
| the assertion is inside a for block (or if, while, with, try) | an assertion in a loop |
| the assertion is not a comparison | `assert is_valid(x)` |
| `in` is not read yet (also `not in`, `is`, `is not`) | `assert slug("a b") in names` |
| a chain with `==` or `!=` is not read | `assert 0 < f(x) == 2` |
| a chain that changes direction is not read | `assert 0 < f(x) > -1` |
| a chain with more than one call is not read | `assert 0 < f(1) < f(2)` |
| pytest.approx with `<` is not read | `assert f(x) < approx(1.0)` |
| pytest.raises around more than one statement | two calls inside one `with pytest.raises` |
| pytest.raises with more than one exception type | `pytest.raises((ValueError, TypeError))` |
| both sides call a function | `assert f(1) == g(1)` |
| neither side calls a function | `assert 1 + 1 == 2` |
| the asserted value is `pair`, a name the test binds | a name bound to something other than a literal or one call |
| `total` is bound more than once in the test | `total = f(1)`, later `total = f(2)` (a `del` counts too) |
| `late` is bound inside an if block | the binding sits in a block, a `for` target or a `pytest.raises` block |
| `early` is used before the test binds it | the assertion comes first |
| `result` is bound to a call that is not read: ... | the bound call itself is not readable, with its reason |
| the asserted value is an expression around the call | `assert len(slug("a b")) == 3`, `assert math.floor(f(x)) == 3` |
| argument `x` is a name the test binds | `x, y = 1.0, 2.0`, then `f(x, 0.25)` |
| argument `mean([1.0, 3.0])` calls a function | a call inside the call's arguments |
| the expected value `100.0 * 0.75` is not a literal | a computed expected value |
| a starred argument is not read | `f(*args)` |
| `helper` is defined in the test module | a function written in the test file |
| `unknown` is not imported by the test module | a name the reader cannot trace |
| `len` is a builtin, not a function of the project | `assert len([1]) == 1` |
| `numpy.sqrt` is not a function of the project | a library function, which belongs in a [compendium](compendium.md) |
| `Account(5).withdraw` is a method of a value the test builds | a method of an object made in the test |
| `numpy.testing.assert_allclose` is an assertion helper; only assert statements are read | `assert_allclose`, `self.assertEqual` |
| the sentence `...` does not parse: ... | the claim grammar has no spelling for a literal (bytes, say) |
| the file does not parse: invalid syntax | a test file with a syntax error |

## Relation to `enforce_domain`

The [`enforce_domain` decorator](../authoring.md) works from the same
declared layer in the other direction: it reads every parameter
interval already declared on the function's claims and wraps the
function with runtime guards, so arguments outside the declared domain
raise `DomainError` instead of silently computing. A function whose
domain is actually enforced has answered the domain-safety question a
suggestion would otherwise be asking.

## `--format json`

`mathema claims KEY --suggest --format json` emits the suggestions
columnar, the same shape and columns the MCP `suggest_claims` tool
returns:

```
cols: ["name", "statement", "route", "declared", "aspect", "section", "reason"]
```

`declared` is true when that name is already in the declared layer,
and `aspect` names the question a suggestion answers (`""` when no
other suggestion answers it, a computed-empty value, never null).
`section` is `individual`, `question` or `unknowable`, and `reason`
is the one-line reason for an `unknowable` row (`""` on every other
row). `--output FILE` writes it to a file instead of stdout.
