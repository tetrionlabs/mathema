# `mathema verify`

The test-runner face and the CI gate: sweeps the spec store,
re-adjudicates every function whose `form` hash no longer matches its
record (new or changed code), and refreshes the machine records so the
next run has a baseline.

```bash
mathema verify [<key> | <claims file> ...] [--root .]
```

Given one or more store keys (canonical dotted `module.qualname`), the
sweep is confined to exactly those records, re-adjudicating and
re-stamping each in place. Freshness never skips a key you named:
the form-hash short-circuit is an optimisation for a whole-store
sweep, so asking about one key always re-checks it (this is the fix
the integrity-mismatch warning points at): the single-key form the reconcile workflow
points you at (`mathema verify mypkg.mod.fn` after a merge touched one
record). With no key it sweeps the whole store as before. A key that
names no record fails as a clear per-key problem line, exit 2.

## Arguments

| Flag | Meaning |
|---|---|
| `<key> ...` | zero or more store keys to confine the sweep to; omit for the whole store |
| `<claims file> ...` | a claims file path: every entry in it is adjudicated up front, a library's [compendium](../claims-transfer.md#in-the-compendium) file included (see [Library claims](#library-claims-lazy-by-default-a-file-up-front)) |
| `--root` | project root holding `.mathema/verified` and `claimspec.yaml` (default `.`) |
| `--all` | re-adjudicate everything, ignoring form-hash freshness |
| `--strict` / `--lenient` | one strictness pair shared with `check`; strict is the default here (CI gates a settled store), `--lenient` reports unverifiable claims and accepted risk instead of failing on them |
| `--status [TARGET]` | report fresh/stale per `@track_claims`-tagged function, adjudicate nothing, exit 0; an optional TARGET (dotted name or file path) is imported first so its tagged functions register |
| `--format` | `text` (default) or `json`: the whole sweep as data; per-key entries with `why`, gate `counts`, and claim rows in the same vocabulary `check --format compact` and the MCP tools speak (`stance`/`verdict`/`route`/`source`/`gates`, `counterexample` iff refuted, `supersession` iff the claim was re-authored after it was verified: the new text and the `mathema accept` command that adopts it); `totals.skip_reasons` counts the skipped claims per reason. Exit codes are identical either way |
| `--output FILE` | write the report to a file instead of stdout |
| `--verbose` | list every function in the text report; by default it lists only the functions checked again or with a problem, then the summary, which counts the unchanged ones. JSON always carries every function |

Store keys are canonical dotted `module.qualname` names, resolved by
importing from `--root`; the target must be importable there, and a
bare-name key fails as a clear per-key problem line.

## What fails the run

| Finding | Default (strict) | `--lenient` |
|---|---|---|
| `falsified` claim | fails | fails |
| `invalidated` claim (proven before, not established now) | fails | fails |
| `unknown` claim, not accepted | fails | fails |
| `unknown` claim, accepted as risk | fails (`N accepted-risk claim(s)`) | passes, named in the row |
| `skipped` (unverifiable) claim | fails | passes, informational |
| unresolved global name | fails | fails |
| silently-unenforced declared domain | fails | passes, informational |
| record whose function no longer resolves | fails (names the rename when an unrecorded function has its form hash) | fails |
| [locked](lock.md) function whose body changed | fails, record untouched | fails, record untouched |
| lock removed outside `mathema unlock` | fails | fails |
| acceptance the [policy](pin.md#project-policy) rejects | fails | fails |

A falsified claim fails in every mode: the record keeps the
counterexample permanently (refutation is knowledge), but knowledge of
a broken claim is exactly what a gate is for. An unknown claim also
fails in every mode; in an agentic loop a claim nobody could
adjudicate is indistinguishable from one that would have failed, until
a human explicitly owns the gap with
[`mathema accept --as risk`](accept.md). Accepted risk is visible
relaxation, not laundering: `--lenient` proceeds past it (the row still
names it), strict mode still refuses it.

Freshness never bypasses the gate: a function whose `form` hash is
unchanged skips re-adjudication, but its *stored* verdicts are still
checked, a record carrying a falsified or open-unknown claim fails
the run even when nothing was re-run.

Exit codes: 0 clean; 1 gate failure; 2 usage/target/store error;
130 interrupted.

## Worked example

Continuing from [`mathema check`](check.md)'s `softmax` example:

<!-- example: sweep file=functions.py -->
```python
import math
from typing import Annotated
from mathema.types import Shape

def softmax(scores: Annotated[list[float], Shape("n")]) -> Annotated[list, Shape("n")]:
    """Turn a vector of real-valued scores into a probability distribution.

    Claims:
        sums_to_one: sum(f(scores)) == 1
    """
    if not scores:
        raise ValueError("softmax needs at least one score")
    m = max(scores)
    exps = [math.exp(s - m) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]
```

with its record written by `write_spec()`:

<!-- example: sweep run -->
```python
import mathema
from functions import softmax

mathema.write_spec(softmax)
```

<!-- example: sweep session -->
```
$ mathema verify --root .
ok   math.exp: library claims from mathema/compendium/math.claims.yaml; no baseline record; 1 proven, 3 holds, 0 falsified
1 unchanged since the last run (not run again), 1 checked, 0 problem(s)
grammars detected: mathema; verified by this run: mathema
1 intent to accept (1 function): mathema accept --intent
```

`softmax` calls `math.exp`, and the bundled [compendium](../claims-transfer.md)
states claims about it, so the sweep adjudicates those against the
installed library too (once, and fresh from then on), which is what a
premise resting on them reads. It adjudicates no other `math` function:
see [Library claims](#library-claims-lazy-by-default-a-file-up-front).

The last line counts the stated intents that no one has accepted yet,
here `softmax`'s summary line, which sits at the `declared` rung until
a person accepts it. It is information only and never changes the
exit code; `mathema accept --intent` walks each one (see
[Intent at every level](../mathema-docstring.md#intent-at-every-level)).

Drop the normalization on purpose (`return exps` instead of dividing
by the total):

<!-- example: sweep file=functions.py -->
```python
import math
from typing import Annotated
from mathema.types import Shape

def softmax(scores: Annotated[list[float], Shape("n")]) -> Annotated[list, Shape("n")]:
    """Turn a vector of real-valued scores into a probability distribution.

    Claims:
        sums_to_one: sum(f(scores)) == 1
    """
    if not scores:
        raise ValueError("softmax needs at least one score")
    m = max(scores)
    exps = [math.exp(s - m) for s in scores]
    total = sum(exps)
    return exps
```

and re-run:

<!-- example: sweep session -->
```
$ mathema verify --root .
FAIL functions.softmax: form changed; 1 proven, 3 holds, 1 falsified  <- 1 falsified claim(s), 1 held before
1 unchanged since the last run (not run again), 1 checked, 1 problem(s)
grammars detected: mathema; verified by this run: mathema
1 intent to accept (1 function): mathema accept --intent
```

`sums_to_one` now fails, and because it held before the problem line says
so; the record keeps the counterexample and the verdict it had
(`mathema.previous_verdict`), and the exit code is 1. Restore the fix (the first
version of `functions.py` above) and re-verify:

<!-- example: sweep file=functions.py -->
```python
import math
from typing import Annotated
from mathema.types import Shape

def softmax(scores: Annotated[list[float], Shape("n")]) -> Annotated[list, Shape("n")]:
    """Turn a vector of real-valued scores into a probability distribution.

    Claims:
        sums_to_one: sum(f(scores)) == 1
    """
    if not scores:
        raise ValueError("softmax needs at least one score")
    m = max(scores)
    exps = [math.exp(s - m) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]
```

<!-- example: sweep session -->
```
$ mathema verify --root .
ok   functions.softmax: form changed; 1 proven, 4 holds, 0 falsified
1 unchanged since the last run (not run again), 1 checked, 0 problem(s)
grammars detected: mathema; verified by this run: mathema
1 intent to accept (1 function): mathema accept --intent
```

Back to clean, and the baseline is refreshed; the next `verify` will
be fresh again until the code or the claim set actually changes.

## Library claims: lazy by default, a file up front

The default sweep is lazy about the claims mathema bundles for
libraries: only the library functions your project uses are
adjudicated, the ones a swept function calls (through its import
aliases, so `np.sqrt` is `numpy.sqrt`) or a claim rests a premise on,
plus any already in the store. A project that never calls numpy
verifies none of numpy's rows, and a new call brings its callee's rows
in on the next sweep. A compendium file in your own project is a
claims file in the tree like any other, and the sweep adjudicates all
of it.

To adjudicate a whole claims file up front, name it. Every entry in the
file is adjudicated and recorded like any sweep, whether or not your
code calls it:

```bash
mathema verify claims/numpy.claims.yaml
```

A bundled file is named by the path records give it,
`mathema/compendium/...`:

<!-- example: eager session -->
```
$ mathema verify mathema/compendium/math.claims.yaml --root .
ok   math.exp: library claims from mathema/compendium/math.claims.yaml; no baseline record; 1 proven, 3 holds, 0 falsified
FAIL math.log: library claims from mathema/compendium/math.claims.yaml; no baseline record; 1 proven, 0 holds, 0 falsified, 1 unknown  <- log_monotone unknown: derive could not decide it
       compendium:math declares 'log_monotone' for math.log; mathema verify recorded it unknown against the installed library:
       (i) to take it on its word, run: mathema accept math.log log_monotone --as trusted
       (ii) to decide it, restate the row, then run: mathema check math.log --claim "..."
ok   math.sqrt: library claims from mathema/compendium/math.claims.yaml; no baseline record; 1 proven, 3 holds, 0 falsified
0 unchanged since the last run (not run again), 3 checked, 1 problem(s)
grammars detected: mathema; verified by this run: mathema
```

The run gates like any other: `math.log`'s derivative row cannot be
settled against a function with no Python source, so it fails, naming
the two ways forward. A file whose library is not importable, or is
installed at a version outside the file's `versions` range, adjudicates
nothing and says so on one line (`note claims/numpy.claims.yaml:
numpy 1.20.0 is outside the file's range >=1.24,<3; nothing in it was
adjudicated`). An ordinary claims file named the same way confines the
sweep to its entries.

## Unknown claims and accepted risk

A claim neither route could decide stays `unknown` and fails the run.
Add a running balance in `balances.py`, with three claims in
`claims/running_total.claims.yaml`:

<!-- example: sweep file=balances.py -->
```python
def running_total(xs: list, y0: float) -> float:
    """Add every value in xs to a starting balance y0."""
    total = y0
    for v in xs:
        total = v + total
    return total
```

<!-- example: sweep file=claims/running_total.claims.yaml -->
```yaml
balances.running_total:
  claims:
    - name: shifts_with_start
      statement: "f(xs, y0) == f(xs, 0) + y0"
    - name: nonneg_for_nonneg_steps
      statement: "for xs in [0, 1]^n, f(xs, 0) >= 0"
    - name: never_overshoots_much
      statement: "assuming nonneg_for_nonneg_steps is proven, for xs in [0, 1]^n, f(xs, 0) <= len(xs)"
```

`never_overshoots_much` rests on `nonneg_for_nonneg_steps` being
proven, and that one only holds (the probe agrees; derive cannot settle
the sign of the lifted sum), so the dependent claim is `unknown`.
`shifts_with_start` proves on the derive route, and every proof spawns
a `shifts_with_start[float]` companion, the same law checked in
floating point (see
[the evidence ladder](../evidence-ladder.md#a-proof-is-the-mathematics-float-is-the-computation)).
The companion is falsified: at `xs = [1e300, -1e300, ...]` the float
sum cancels and drops `y0`, a result no float64 computation can deliver
at inputs of that magnitude. The note says so, with the condition
number at the witness, and gives the ways out. Since `xs` and `y0` run
along unbounded directions, the first is `let |inf| be 1e+21`, which
bounds only the computation and never the proof, so the proof still
covers every real input; mathema ran the claim with that binding before
offering it, and its computation line holds. A computation line failing
along an unbounded direction is offered such a binding whenever a run
under it holds, whatever the conditioning says, B being the largest
power of ten that holds where the conditioning gives none. The second accepts the
computation line alone as a discovery, which mathema allows because the
loss is inherent in the inputs rather than the code's. The second
proven claim in the count is `dependencies_current`, which `verify`
adds to every record:

<!-- example: sweep session -->
```
$ mathema verify --root .
note balances.running_total: shifts_with_start[float] initially falsified: ill-conditioned here (κ ≈ 5e287): no float64 computation can deliver this result at inputs of magnitude 1e300:
  (i) if inputs this large are out of scope, bound the computation alone (the claim keeps its domain): let |inf| be 1e+21
  (ii) if the loss is accepted, run: mathema accept balances.running_total "shifts_with_start[float]" --as discovery
FAIL balances.running_total: no baseline record; 2 proven (1 claim, 1 built-in), 5 holds, 2 falsified, 1 unknown  <- 1 policy row to settle: missing[xs, null], f raises TypeError at a null slot of xs where mathema's default says propagates
       (i) change f
       (ii) write: missing(f, xs, null) raises(TypeError)
       to list them, run: mathema claims balances.running_total
       1 falsified claim(s)
       never_overshoots_much unknown: prerequisite nonneg_for_nonneg_steps is holds, not proven, nothing to rest this claim on
2 unchanged since the last run (not run again), 1 checked, 3 problem(s)
grammars detected: mathema; verified by this run: mathema
2 intents to accept (2 functions): mathema accept --intent
```

The line also names a policy row the code contradicts: running_total
raises TypeError when a slot of xs is None, where mathema's default row
says propagates; the clause names the row and the word to write
([missing values](../missing-values.md#policy-rows-defaults-and-mathema-claims-write)).

The ways out are real evidence (rewrite the claim or the code so a
route can decide it) or an explicit human decision to own the gap
(`--yes` here answers the confirmation prompt). Naming the key
re-checks it, so the row counts the accepted claim:

<!-- example: sweep session -->
```
$ mathema accept balances.running_total never_overshoots_much --as risk --note "the premise only holds empirically; monitored" --by "Charles Babbage" --yes
accept balances.running_total :: never_overshoots_much as a risk, by Charles Babbage
  verdict unknown
  its verdict becomes skipped:unknown_but_accepted; strict mode still refuses it, lenient mode proceeds
written.
$ mathema verify balances.running_total --root . --lenient
FAIL balances.running_total: targeted re-verify; 2 proven (1 claim, 1 built-in), 5 holds, 2 falsified, 1 accepted risk  <- 1 policy row to settle: missing[xs, null], f raises TypeError at a null slot of xs where mathema's default says propagates
       (i) change f
       (ii) write: missing(f, xs, null) raises(TypeError)
       to list them, run: mathema claims balances.running_total
       1 falsified claim(s)
0 unchanged since the last run (not run again), 1 checked, 2 problem(s)
grammars detected: mathema; verified by this run: mathema
2 intents to accept (2 functions): mathema accept --intent
```

Strict mode (the default) still refuses the accepted risk, so a
pipeline can choose whether owned gaps block it:

<!-- example: sweep session -->
```
$ mathema verify balances.running_total --root .
FAIL balances.running_total: targeted re-verify; 2 proven (1 claim, 1 built-in), 5 holds, 2 falsified, 1 accepted risk  <- 1 policy row to settle: missing[xs, null], f raises TypeError at a null slot of xs where mathema's default says propagates
       (i) change f
       (ii) write: missing(f, xs, null) raises(TypeError)
       to list them, run: mathema claims balances.running_total
       1 falsified claim(s)
       1 accepted-risk claim(s)
0 unchanged since the last run (not run again), 1 checked, 3 problem(s)
grammars detected: mathema; verified by this run: mathema
2 intents to accept (2 functions): mathema accept --intent
```

See [`mathema accept`](accept.md).

## Moved functions

A record is keyed by the function's dotted name, so a function moved to
another module leaves its record under a key that no longer resolves,
and that key fails the run. Move `running_total` from `balances.py` to
`ledger.py`, and rename its claims file stanza to match:

<!-- example: sweep run -->
```bash
mv balances.py ledger.py
```

<!-- example: sweep file=claims/running_total.claims.yaml -->
```yaml
ledger.running_total:
  claims:
    - name: shifts_with_start
      statement: "f(xs, y0) == f(xs, 0) + y0"
    - name: nonneg_for_nonneg_steps
      statement: "for xs in [0, 1]^n, f(xs, 0) >= 0"
    - name: never_overshoots_much
      statement: "assuming nonneg_for_nonneg_steps is proven, for xs in [0, 1]^n, f(xs, 0) <= len(xs)"
```

When the orphan's form hash matches a function that has no record, the
failure line says so and names the exact remedy, and the new key is
held back rather than given a fresh record that would start its
history over:

<!-- example: sweep session -->
```
$ mathema verify --root .
FAIL balances.running_total: cannot resolve to a live function (declared in .mathema/verified/balances.running_total.yaml); its form hash matches ledger.running_total, which has no record. If it moved, a human keeps its history with: mathema accept ledger.running_total --as reconciled --from balances.running_total
FAIL ledger.running_total: no record yet, and its form hash matches the orphan record balances.running_total; nothing was checked or written for this key. If it moved, a human keeps its history with: mathema accept ledger.running_total --as reconciled --from balances.running_total; if it is a different function, remove the orphan record instead
2 unchanged since the last run (not run again), 0 checked, 2 problem(s)
grammars detected: mathema; verified by this run: mathema
1 intent to accept (1 function): mathema accept --intent
```

The rename carries the whole record (claims, acceptances and their
history, lineage, PIN stamp, lock) to the new key and removes the old
file; see [moved functions](accept.md#moved-functions-as-reconciled-from).
The project's source is parsed, never imported, to find the match, and
only when an orphan exists. In `--format json` the orphan's entry
carries `moved_to` and `remedy`, and the held-back key has `why:
"moved-pending"` with `moved_from` and `remedy`.

## A record's history

A claim row's `meta` keeps `mathema.previous_verdict` when its verdict
changes: one step, the verdict immediately before this one. There is no
history field, because the verified layer is committed to git and git
is the history. `mathema review [<ref>]` reads it by claim (which
verdicts flipped, which claims were added, removed or reconciled), and
`git log .mathema/verified` lists every commit that changed a record.

## How a record holds a counterexample

A falsified claim's row keeps its readable `counterexample` and lists its
witnesses by id in `mathema.witnesses`. The points themselves live in
`.mathema/witnesses/<key>.yaml`, committed beside the record:

```yaml
funcs.settle:
  witnesses:
    w3f1c9a07b2d84e16:
      types: "py/1"
      args:
        - -5.0
      reading: "executed"
      found:
        seed: 20260718
        draw: 0
        mathema: "0.6.4"
```

`found` says how the witness was found: the version of mathema that found
it and, for a witness a draw found, the sampler's seed and the draw's
ordinal among the draws after the replayed witnesses. It is not part of the
id.

A derive disproof stands on the point that corroborates it
([guarantees](../guarantees.md)), so that point is filed the same way, with
`reading` naming what established it: `executed` where the code run at the
point failed the claim, `exact` where only the body read exactly failed
there (`x + 1e-20` against `f(x) == x`, which every float call passes). An
entry with no `reading` was found by a draw of the code and replays as
`executed`.

Every later run replays a row's witnesses before it draws any other point,
each by its reading: an `executed` entry by calling the code at the point,
an `exact` entry by reading the body exactly there, so a claim false only in
exact arithmetic is falsified again on every run and on every route, and the
plain float call never decides it. An `exact` entry the body can no longer
be read for is not replayable, and the row is held as for any witness not
replayed. The row keeps its witnesses after the claim holds, so a bug that
comes back is caught at the point that broke the claim. A witness counts only as a member
of the domain the claim states now, with the claim's type. To retire one, run
`mathema accept KEY CLAIM --as historical --witness ID`
([`mathema accept`](accept.md)).

An id is the first 16 hex digits of the SHA-256 of the entry's `types` and
`args`, an adaptor key included, so the same point has the same id on every
run and an entry edited by hand no longer matches it. The ids on a row are under its integrity checksum; the file's
entries answer to their ids, and neither makes a record stale. A row written
before this file holds its entries in `mathema.counterexample_args`, which
still replays and moves to the file the next time the row is recorded.

`args` holds one entry per argument, in one of five forms. An entry is plain
yaml where that replays the argument exactly:

```yaml
args:
  - - 1.5
    - 2.5
```

It is `tagged` where plain yaml would lose something and the value nests at
most 16 levels. A tagged entry keeps the value's own nesting and marks only
what plain yaml cannot say: a tuple, a complex number, or a dict with a key
that is not a string or that reads as one of these tags. This one is
`[(1, 2.0), [1+2j], {"b": 1, "a": 2}]`:

```yaml
args:
  - mathema.encoded: "tagged"
    value:
      - tuple:
          - 1
          - 2.0
      - - complex: "1+2j"
      - b: 1
        a: 2
```

It is `nodes` past 16 levels, and at any depth for a value that holds itself
or holds one container in two places. Each row is one container, a leaf
stands in its place, and `at` refers to the row that many rows on from this
one, so the last row is the argument and `repeat` stands for that many rows
alike. This one is a list nested 1,500 levels deep around `1.5`:

```yaml
args:
  - mathema.encoded: "nodes"
    nodes:
      - list:
          - 1.5
      - repeat: 1499
        row:
          list:
            - at: -1
```

A value an adaptor of mathema's built from a plain draw is that draw plus
`adaptor`, the key of what built it. A key resolves only through mathema's own
registries: a runtime type adapter's registered name (`numpy.ndarray`,
`pandas.Series`, `pandas.DataFrame`, `polars.Series`, `polars.DataFrame`, or
the name an installed package registers under `mathema.runtime_types`),
`language:<name>` for a member of that language, rebuilt by the language's own
`from_plain`, and `receiver` for an instance the claim's own class builds from
the drawn fields. Replay runs the same adaptor over the same data, as the probe
did. Nothing in the file is a path: a key no registry holds is not replayable,
named in the note, and nothing it names is imported or run. This one is a
`pandas.Series` of two values, which the adapter puts on its business-day index:

```yaml
args:
  - mathema.encoded: "adaptor"
    adaptor: "pandas.Series"
    value:
      - 0.0
      - 1.5
```

A hole yaml has no spelling for (`pd.NA`, `pd.NaT`) is null in `value`, with
its position and its word in `holes`, and the adapter puts its own spelling
back.

A value no draw produces (a `Decimal`, a `Fraction`, `bytes`, a date, a path,
a compiled pattern, an instance no adaptor knows) is not replayable: its type
and repr are kept and shown, under the encoded kind `opaque`, and it is never
replayed. A value from outside the claim's arguments (a default's object,
module state) is kept the same way, and its `note` says that the claim reads
state outside its arguments, which a `depends on` clause names. The verdict's
note says so:

```yaml
args:
  - mathema.encoded: "opaque"
    type: "decimal.Decimal"
    repr: "Decimal('1.5')"
```

A dict argument that has the key `mathema.encoded` is itself tagged, so that
key always marks an encoded entry. A recorded witness that
does not replay (one in a form or a vocabulary this version does not read, one
whose entry is missing or edited, one in a witness file that does not read, or
one that is not replayable) is named in the verdict's note, and the claim is
judged on the rest of its evidence. A claim that was falsified stays falsified
while fresh draws pass, and the note names the command that retires each
witness that did not replay, `mathema accept KEY CLAIM --as historical
--witness ID`. A fresh failure falsifies it again with the new witness. A proof
after the code changed stands; a proof with the code unchanged, where a witness
was expected, is `unknown` and flagged. The witness file is never rewritten
while it does not read: a new witness waits in its row, in
`mathema.counterexample_args`, until the file reads again, and a retirement or
a rename is refused.

`types` names the vocabulary the entries are read in. It is `py/1`, and an
entry or a row that names none is read as `py/1`:

| Type | Meaning |
|---|---|
| `float` | IEEE 754 binary64, with `.nan`, `.inf` and `-.inf` for the values that are not finite |
| `int` | unbounded integer |
| `complex` | two binary64 parts |
| `bool` | true or false, distinct from `int` |
| `str` | a sequence of Unicode characters |
| `null` | no value |
| `list` | sequence |
| `tuple` | fixed sequence, distinct from `list` |
| `set` | unordered, no element twice; written in one order |
| `frozenset` | a `set` that cannot change |
| `dict` | keys of any listed type, in order |

## `--status`: the fresh/stale report

`mathema verify --status` is the report-only face: one fresh/stale line per `@mathema.track_claims`-tagged
function, no adjudication, always exit 0. "Fresh" means the function's
current identity hash matches its last verified record; "stale" means
it changed since. Pass a target (`mathema verify --status pkg.mod` or
a file path) to import it first, so a script's own tagged functions
register under their real dotted keys:

```python
@mathema.track_claims
def my_fn(x: float) -> float:
    ...
```

## Mixed-grammar claims files

A declared-claims file/key can legitimately mix grammars, a core
`mathema` claim sitting next to a claim in some other grammar (tagged
`grammar: mathema-data`, say) under the same key. `verify` correctly
distinguishes a foreign-grammar claim from a genuine failure: it's
reported on its own, non-fatal line (`N not this grammar
(mathema-data)`), not counted toward strict-mode failure. The sweep's
closing lines name every grammar seen across the whole run versus what
this particular command actually verifies, `verify` never adjudicates
a foreign-grammar claim itself, whatever module owns that grammar; that
needs real data/context a static sweep can't provide.

A claim that already has a real verdict recorded under mathema
(proven, holds or falsified) and now declares another grammar, on the
claim, its entry or its file, is warned about under the key's line,
never counted as a failure:

<!-- illustration -->
```text
     warning: claim commutative of funcs.add was verified under mathema; its grammar is now 'other', so mathema no longer adjudicates it
```

The claim's row in `--format json` carries `grammar_changed: {from:
"mathema", to: "other"}`.
