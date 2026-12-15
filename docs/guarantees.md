# Guarantees and limits

A verification result is only as useful as the reader's certainty about
what it means, so this page states, in one place, what each verdict
establishes, what it deliberately does not, and what the record keeps
as evidence. Every statement here describes the engine as it runs today.
Where a limit exists it is stated precisely rather than hedged, because
a verifier that is vague about its own edges is asking to be trusted
rather than checked.

## What each verdict guarantees

| Verdict | What it establishes | What it does not | What the record keeps |
|---|---|---|---|
| `proven` | The claim holds for every input in the declared domain, established by algebra in exact real arithmetic. On a finite integer domain, `derive:brute_force` has instead evaluated every point, each decided exactly; where a point has no exact value the sweep is `proven` on `derive:brute_force:within_float64`, every point run in float64 and the largest delta stated: at each point with no exact value the float64 result lands on `==`, `<=` or `>=` with no tolerance exactly, or is within ε of a `~=` or of a tolerance declared on `==`, `<=`, `>=`, `<` or `>` (the computation line only: the mathematics stays exact); the record names the tolerance used. A miss of `==`, `<=` or `>=` with no tolerance within the default computation allowance leaves the claim `unknown`, naming the largest miss and its point and offering `~=` with an ε that covers it, and a gap past ε by no more than float64's precision there (8 unit roundoffs of the value compared against, plus the function's relative condition number times the magnitude of the value it returned there, where both can be read, and never less than one ulp of that value or 2^-1074: a chosen bound, roughly γ_8, not derived) is `unknown`, asking for a larger ε. `<` and `>` with no tolerance that fail by no more than that precision (`<` by `a - b`, `>` by `b - a`) are `unknown` unless the exact reading decides the point, and `!=` whose sides hold a float is never falsified by their float64 equality: only the exact reading falsifies it. A counterexample found in float64 (a gap past the tolerance and that precision, or an infinity or a NaN from finite inputs) stands where a run of the call in a fresh child process gives the same values and is `unknown` where such a run gives other values; where no child process can import the function (defined in `__main__`, a module not loaded from a file, a function its module holds under no name, such as a local function or an unbound lambda, or another object found under that name) it stands uncorroborated, the note, `mathema.not_reproduced` and the record line's `(uncorroborated)` saying so; where the exact reading holds there, the mathematics line is proven and the computation line `<name>[float]` is falsified with that witness. | That floating point reproduces what the reals prove. Where the function is undefined inside the domain as mathematics (a root of a negative, a division by zero), or its own source raises there, no proof is reached and the claim itself is falsified; where the computation fails on an input the mathematics admits (an overflow, a NaN, a precision collapse) the `[float]` companion claim, which runs the real function at the domain's corners and across its interior, is falsified while the proof stands, see [Mathematics and computation](#mathematics-and-computation) below and [the sigmoid case study](case-studies.md#the-sigmoid-calculus-as-a-specification). | The route (`derive`, `derive:extensive`, `derive:brute_force`, `derive:brute_force:within_float64`) and a sketch naming the mechanism behind the proof. A `proven` never rests on an unnamed step. |
| `holds (n=...)` | The real function survived exactly `n` executed trials without a counterexample, on seeded inputs biased toward domain edges, corners, poles and special values. | A probability of failure. No statistical bound is computed or implied. The confidence stars beside a `holds` measure sampling density against the function's structure, and top out at four of five, since five is reserved for proof. | `n`, the sampling plan including its seed, and the confidence breakdown. |
| `falsified` | The real function, called at an in-domain point, violates the claim. That point is the **witness**, and a `falsified` always has one. A negated claim (`not is_defined(f)`) says the positive claim fails somewhere, which no single point can refute, so its witness is the proof of the positive claim over the whole domain. A missing input is not such a point: what the function does with one is judged by its policy row ([missing values](missing-values.md)), and a policy row the code contradicts is falsified like any claim. A raise at that point, a NaN computed from inputs that are not missing, or an infinity returned for a finite input (an overflow or a pole, where `math` would raise), is no value, so it falsifies every relation, `!=` included. The one agreement is two sides that overflow toward the same infinity (both `inf`, or both `-inf`): that is one extended-real point, so the point reads as two equal values; a NaN agrees with nothing, not even another NaN. Probing runs under one pinned floating-point regime, so the witness does not depend on the caller's `numpy.seterr` settings. | Anything about why. A falsification may mean the code is wrong or the claim is, and the loop exists to tell those apart, see [the CDD loop](tutorial.md). | The counterexample, kept permanently and replayed on every later run, so a bug cannot be fixed by accident and quietly unfixed. |
| a transition (`regressed`, `weakened`) | The claim's verdict is weaker than in the previous record: `proven` or `holds` to `falsified` is `regressed`, a smaller fall is `weakened`. The verdict itself is the fresh one. | That it may simply be re-adjudicated away. The move stays on the record until the claim is supported again at the level it fell from, or a person acknowledges it. | The verdict it fell from and to, the kind, the cause (this function changed, a callee changed, or nothing changed), the date and commit, and the last commit where the claim was supported. |
| `unknown` | Nothing was decided, and the reason is kept. This includes a symbolic disproof that no executed point reproduces, which is flagged as a probable engine fault rather than reported as a bug in your code. | A pass. `verify` fails on an `unknown` unless a person accepts it as risk. | Why each route stopped (unliftable, undecided, timed out). |
| `skipped` | The claim could not be adjudicated as stated: misspecified, or a form the chosen route cannot evaluate. | A pass. `verify` fails on a `skipped` in its default strict mode unless a person accepts it as risk. | The reason, with a [reason code](reason-codes.md). |

**Accepted risk** is not a verdict. It is a person's recorded decision
to own an `unknown` or `skipped` gap, with their name, the date and
their note. It stays visible in every report, and `verify` passes it in
both strict and lenient mode. See [`mathema accept`](modes/accept.md).

## Mathematics and computation

Every result mathema reports belongs to one of two strata, and the
record never lets one stand in for the other. The mathematics is the
function as an object over the reals and its declared sets, the same in
every language and on every machine, and it is what the derive route
reasons about: a `proven` means the claim holds in exact real
arithmetic over the declared domain, with infinity as infinity, and
nothing about the number representation the code happens to run on enters that
reasoning, no largest double, no overflow threshold, no operational
infinity. What does enter is the mathematics of definedness, namely the
real domain of the primitives (a root of a negative, a logarithm at or
below zero, a division by zero), a `raise` the function's own source
states, a nan or an infinity its source returns as the value
(`math.nan`, `float("inf")`), and a library's `is_defined` row, since a function undefined at
a point of its domain is not the function the claim describes. The
computation is one implementation executed in one language, one runtime
and one number representation, and the number representation follows the domain: float64 for a claim
over `R`, complex128 for one over `C` (its companion is
`<name>[complex]`). Everything that belongs to the computation, a raise
and its type, a NaN, an overflow, a loss of precision, a recursion
limit, is established only by running that implementation, belongs to
that implementation, and never transfers to another, however the two
are related mathematically.

A computation in `Decimal` reads the same way, on a line of its own.
Where the derive route closes a claim whose computation is in `Decimal`,
the proof stands in exact arithmetic and the `<name>[decimal]` line sits
beside `<name>[float]`. It runs the real function with `Decimal`
arguments (for each variable whose parameter's annotation admits one,
each numeric variable whose parameter has none, and each variable the
domain gives `Decimal` values) at their edge values, the domain's corners
and drawn points, each drawn number passed as the `Decimal` it prints
as, and judges finite `Decimal` inputs of the claim's domain only,
within its interval ends as written: a NaN or an infinity is no number
of the domain. It compares with no allowance
beyond a declared tolerance and is falsified, with a `Decimal` witness,
where the executed relation fails or the code raises; a `Decimal`
operation that rounds to the context's precision there counts against
it. Where derive does not prove such a claim, the probe's row is the
computation line, and a draw where a `Decimal` operation rounded is judged
the same way. When a computation is in `Decimal` is set out under [arguments and
wrappers derive
reads](derive-route.md#arguments-and-wrappers-derive-reads).

An executed value is read by one rule on every path that executes
anything, the probe route, the `[float]` companion, the computation-safety
families (`is_numerically_stable`, `is_representation_safe`,
`is_missing_safe` and the rest) and the computation line of `=:=` alike. A
raise, a NaN computed from inputs that are not missing, or an infinity
returned for a finite input is no value, and no value fails every
relation, `!=` included; two sides that overflow toward the same
infinity are one extended-real point and agree, while a NaN agrees with
nothing, not even another NaN. The reading does not change with the
kind of claim, so a witness means the same thing wherever it appears in
the record.

A point where both sides of a claim have no value at an infinity the
claim names (`for x in {1, inf}, y in {-inf, 2}, f(x, y) == x + y` at `x
= inf, y = -inf`) is no counterexample: the claim is unknown there and
the note names the point. It is falsified only where one side has a
value and the two differ.

A missing input belongs to neither stratum's value claims: the
function's behaviour there (raises, drops, propagates, converts,
introduces) is its own claim, the policy row.

The number representation never overturns a proof. Where the derive route closes a
claim, the computation's verdict lives on the `<name>[float]` companion
the proof spawns, which runs the real function at the corners of the
declared domain and across its interior and is falsified, with a
witness, where the computation fails on an input the mathematics
admits; the proof stands, the companion gates `verify` like any other
claim, and a row that is mathematically proven above a falsified
companion reads exactly as it should, the mathematics sound and the
computation in float64 failing at the witness (see [the evidence
ladder](evidence-ladder.md#a-proof-is-the-mathematics-float-is-the-computation)).
Where the derive route cannot close a claim, the probe's verdict is the
claim's verdict and its route says so, and an overflow met there
falsifies the claim itself, since a claim decided by execution is a
claim about the computation until something proves the mathematics. In
the other direction a derive disproof becomes `falsified` only with an
executed witness, so the mathematics is never allowed to convict code
that behaves.

An operational infinity is a fact about the computation and only that:
it says how far along an unbounded direction the code is exercised, by
the probe route and by the companion, and it never bounds a proof,
which is over ℝ whatever the binding says. It is declared on the claim,
`let |inf| be 1e100` in the grammar or `pseudo_infinity=` in Python,
and a claim's own declaration takes precedence over the levels beneath
it. Those resolve in the order claim, function, project
(`MATHEMA_PSEUDO_INFINITY`) and then the number representation's own maximum,
`sys.float_info.max` (about `1.8e308`) for float64. The value that
applied is shown only where it bounds an unbounded direction of the
claim's effective domain, as a plain binding in front of the
computation rows' condition (`let |inf| be 1e+06, for x in R`), never
in the claim's statement, with the level it came from recorded in
`meta["mathema.pseudo_infinity"]`; a claim whose every direction is
already bounded says nothing about infinity at all. See [operational
infinity](grammar.md#operational-infinity-let-inf-be) for the grammar
and a worked example.

The computation-safety families each answer one of three questions
about a function: does it run on my domain, is the answer right in
float64, and is it repeatable. [The claim
grammar](grammar.md#which-question-each-one-answers) lists every family
under its question, with what it tells you and the usual fix. A safety
predicate reads the claim's `assuming` clause like every other claim
(its trials run only at points inside the premise, an equality premise
drawn on its surface), and a raise from the function at such a point is
no value, so it falsifies the predicate with that point and the
exception as the witness.

### Domain ends as written

A domain end written as a rational a double does not hold (`[0, 1/3]`,
`[0, 0.30000000000000000001]`, `(-1e-400, 1]`) is the number written:
derive reads it exactly, so `for x in [0, 1/3], f(x) < 1/3` is false at
`x = 1/3`, and the claim's text prints the end as written. A record
stores such an end as written (`exact_lo`, `exact_hi`) beside the double
the probe draws near, and a record without them reads back as it always
has; a claim whose domain writes such an end prints it as written, so
its text and claim identity differ from the earlier record's and it is
checked again once. An end with more digits than a double carries is
read the same way. Such a claim is read on two lines: the mathematics
line exactly inside the ends as written, where no executed point outside
them counts against it, and the computation line (`[float]`) at the
doubles the function receives. So `for x in [0, 0.99999999999999999999],
f(x) < 1` is proven on the mathematics line and falsified on the
computation line at `x = 1`: its mathematics row is `proven` and its
`[float]` row `falsified`; `for x in [0,
0.30000000000000000001], f(x) <= 0.3` is false at that end.
`mathema.check` and `check_conjectures` give the same rows for such a
claim: `check_conjectures` adds its `[float]` row by default, also where
the probe holds the mathematics line, and every other claim keeps its
rows. A double past a written end is judged at the end as written: `for
x in [0, 1/10], f(x) < 0` with `f(x) = x - 0.1` is false at `x = 1/10`.

### Finite sweeps in float64

A claim decided by a finite sweep is `proven` on the exact route
`derive:brute_force` where the exact evaluation reads every point, or
the outcome is a raise of the named exception. At a point with an exact
reading, that reading decides the point before a float64 failure the
float run's rounding explains. A point with no exact reading is decided
by its float64 computation, and the claim is labelled
`derive:brute_force:within_float64`, whatever the result's type, with
the tolerance used named in the record.

`==`, `<=` and `>=` with no tolerance are proven there only where the
float64 result lands on the relation exactly: a miss within the default
computation allowance leaves the claim `unknown`, naming the largest
miss and its point and offering `~=` with an ε that covers it. `~=`, and
a tolerance declared on `==`, `<=`, `>=`, `<` or `>` (the computation
line only; the mathematics stays exact), are proven where the gap is
within ε; a gap past ε by no more than float64's precision at the point
is `unknown`, asking for a larger ε. `<` and `>` with no tolerance that
fail by no more than float64's precision (`<` by `a - b`, `>` by `b -
a`) are `unknown` unless the exact reading decides the point, and `!=`
whose sides hold a float (a float, a complex, or a container holding
one) is never falsified by their float64 equality: only the exact
reading falsifies it. `!=` on sides that hold no float (text, None, a
tuple of them, a Decimal, an object's own equality) is decided by that
equality. A tolerance declared on `<` or `>` is read as ε on
every route that runs the code.

float64's precision at a point is 8 unit roundoffs of the value compared
against, plus the condition number times the value returned where both
can be read, and never less than one ulp of that value or 2^-1074: a
chosen bound, roughly γ_8, not derived.

A counterexample a sweep or a ground claim's own call finds in float64
(a gap past the tolerance and that precision, or an infinity or a NaN
from finite inputs) stands where a run of the call in a fresh child
process gives the same values and is `unknown` where such a run gives
other values; where no child process can import the function (it is
defined in `__main__`; its module was not loaded from a file; it is
defined inside another function or is a lambda, and its module holds it
under no name; its module and name lead to another object; or the child
finds another object under that name, read by its code and its closure)
it stands uncorroborated, the note, the record field
`mathema.not_reproduced` and the record line's `(uncorroborated)` saying
so; a raise, a value that is not a number and a point false in exact
arithmetic are judged by the rules above. Where the exact reading holds at such a
counterexample, the claim's mathematics line is `proven` and its
computation line `<name>[float]` is `falsified` with that witness. On
the probe route a ground claim's own call is its result, and a float64
failure there falsifies it.

A division by zero on the claim's own side that only the float
evaluation makes (`exp(f(x)) / exp(f(x))` at x = -1e6, where exp
underflows to 0.0) is no counterexample: read exactly the side has a
value there, so the point is left undecided; a division by zero the
claim states exactly still falsifies.

A domain error on the claim's own side that only the float evaluation
makes (`log(exp(f(x)))` where the exponential rounds to zero) is no
counterexample: the point is left undecided. Read exactly, each step
stays in the reals, so `sqrt` of a negative number is no value.

A claim decided by a finite sweep, or checked once at its own call, is
`proven` only where the function is shown pure, and examine reads purity
by the rules in [What examine reads](grammar.md#what-examine-reads).

Whether derive's brute force sweeps a finite domain whole is decided by
its count of points (`_brute_force.SWEEP_POINT_BUDGET`, 40,000), never
by timing a few calls, so the same claim takes the same path on a fast
or a busy machine. A domain past the count runs every point at a
discontinuity and a seeded sample, and says so with the domain's size.
The clock is only a failsafe: a sweep still running at 60% of the
extensive proof cap turns to the discontinuities and the sample, and one
still running at 85% stops, its note saying how many trials ran before
the sweep's time ran out.

A declared tolerance is a finite number at least 0; any other is
refused.

## Corroboration: why every falsification has a witness

The derive route can report that a claim is false by algebra alone. Such
a disproof stands only if running the real function reproduces it: the
engine tries the symbolic witness, small perturbations of it, and a
seeded blind search, and calls the function at each point. If one of
them fails the claim, the result is `falsified` with that executed
witness, recorded as `mathema.corroboration: "reproduced"`. If none do,
the result is `unknown` with `mathema.corroboration: "uncorroborated"`,
since an algebraic disproof that the code never exhibits more likely
points at a fault in the engine than in the code. A safety predicate's
structural disproof follows the same rule. A pole inside the declared
domain (`is_pole_safe`, `is_numerically_stable`), or a raising guard on
a missing value the domain admits (`is_missing_safe`), is checked by
calling the function at the point the structure names. A raise there,
or a non-finite result at a pole, is the witness; a call that behaves
leaves the disproof uncorroborated. Where the code, run where the
difference is, rounds it away, the body is read exactly there (its
literals as written, its divisions as ratios, a root as sympy holds
it), and a difference that reading confirms is the witness. A pole no
float lands on (`sqrt(2)` for `1 / (x*x - 2)`, where the nearest float
returns a large finite number) is the witness itself when interval
arithmetic certifies that the divisor is zero there, independently of
the solver that found it, as `is_defined` certifies the same point.
Where no exact reading confirms it (a gap below float resolution that
comes from a float outside the body), the record adds
`mathema.corroboration_reason: "exact arithmetic only"` and the note
says so instead of naming an engine bug. A falsification is
therefore equally strong whichever route found it, because it always
rests on the same thing, the real function failing at a real input.

### Counterexamples mathema has run

A family's counterexample counts once mathema has run it. Inside a
check, a falsification a family gives only as text, from a package or
from mathema's own families, is `unknown` with `mathema.corroboration:
uncorroborated` and the reason "the family's counterexample was not
run", and it decides neither the claim nor its negation. A falsification
mathema's own code executed, by its probes, brute force or the family
routes that call the function, stays falsified. A package's answer
cannot mark its own witness as run: `mathema.witness_executed` and
`mathema.corroboration` are read only from mathema's own code, and only
mathema's own members disprove by examining the source. Called directly,
outside a check, a family's routes answer with what they return.

A family's counterexample given only as text is run through the call by
mathema inside a check, as the probe runs a call: the text must give
every parameter of the function a literal value (`x = 2.0, y = 0.5
raised ZeroDivisionError`; numbers, strings, bools, None, and tuples,
lists, dicts and sets of them, never evaluated), each of its parameter's
declared kind, inside the claim's domain and premises, and the text must
name the exception. The function the claim is about is then called once
at that point, and where it raises an exception the text names the claim
is `falsified` with `mathema.corroboration: reproduced`. Any other
witness stays `unknown`, its reason "the family's counterexample was not
run", and the row says why. Only mathema's own families that try values
outside the domain on purpose are exempt from the domain check.

A negated claim (`not is_state_safe(f)`, `not is_deterministic(f)`) is
proven from its positive's disproof only when that disproof's witness
was executed; a disproof read from the source alone leaves the negation
unknown, with the reason, except that, where no call is run, `not
is_state_safe(f)` is proven by reading when the source shows a statement
that changes state on every call that reaches it (see [State and
determinism shown by a run](grammar.md#state-and-determinism-shown-by-a-run)).

A negation whose positive only the source falsifies, at a line no run
reached, is unknown, and the note names that line and the claim.

## How the routes combine

A claim takes the `best` route unless you pin one. The engine first
attempts a proof (a fast attempt, then the
[extensive strategy ladder](index.md#no-model-in-the-loop)), and a claim the proof
cannot decide falls through to probing, with the reason the proof
stopped kept in the record. The result names the mechanism that settled
it, and a claim's name never implies a route.

- A claim pinned to `route: derive` makes the fast proof attempt only,
  and derive gives its verdict. When the proof cannot settle it (a body
  derive cannot read, a branch it cannot decide, the wall clock), the
  probe still samples the claim, as a falsifier only: a counterexample
  it executes falsifies the claim, on the probe's route with derive's
  reason in the note, and draws that find none leave the claim
  `unknown`, never `holds`, with the number of draws in the note. A
  proof's `[float]` companion and a disproof's executed witness are as
  on any route.
- A claim pinned to `route: probe` never attempts a proof.
- Calculus forms (`d`, `lim`, `integrate`, `Sum`, `Prod`) are decided by
  the derive route. When the proof cannot close, numeric evidence on
  the lifted expression is reported as such, as mathema's reconstruction
  of the code rather than the code itself.
- A matrix identity the algebra cannot close is sampled over matrices
  of its declared shape, and stays `unknown` only where it cannot be
  sampled.

## What composes, and what does not

Evidence never gets stronger as it propagates. A claim that rests on
another through an `assuming` premise is capped at the evidence of the
weakest premise, and the record names the cap
(`meta["mathema.capped_by"]`); a premise that demands `is proven` and
finds only `holds` leaves the conclusion `unknown`. See
[Conditional claims and lemmas](lemmas.md).

An equivalence between two implementations lets one's mathematical
claims stand for the other at the equivalence's own evidence level and
never higher, so a `holds` equivalence can never make a claim about the
other implementation `proven`. Safety properties (state,
representation, overflow) never transfer, since they belong to an
implementation and its language rather than to the mathematics.
Recording transferred claims in the other implementation's own record,
with the equivalence named as provenance, is designed and not yet
built. See [Claims transfer](claims-transfer.md).

A claim that rests on a premise proven within float64 is capped there,
listing the premise, and one that rests on a row that holds holds. A
claim that rests on a premise whose mathematics line is not falsified
but whose computation line `<name>[float]` is splits the same way: its
mathematics line rests on the premise's, and its own computation line is
at best `unknown`, naming the root cause, so the claim reads `unknown`.
The split carries through every chain, a premise's own computation line
counting where it is falsified or unknown, and a claim decided on the
probe route reads `unknown` on its own row.

## Boundaries worth knowing

- **Reals and floats.** Proof is over the reals, with infinity as
  infinity, and the computation is covered by running the code:
  probing, witnesses, the `[float]` companion claim every proof spawns,
  and an operational infinity for how far an unbounded direction is
  exercised. [Mathematics and computation](#mathematics-and-computation)
  states the rule in full.
- **Time caps.** Proof attempts are capped on the wall clock: 3 seconds
  for the ordinary attempt, 15 when `extensive=True` asks for more, with
  a 45 second failsafe over the whole extensive ladder. A proof that runs
  out of time falls through to probing and the record says so
  (`mathema.timeout`), so a slow machine can turn a `proven` into a
  `holds` (an `unknown` on `route: derive`), and never the reverse.
- **What the derive route lifts.** Straight-line and branching scalar
  code, accumulating loops, linear self-recursion, and more, catalogued
  in [The derive route](derive-route.md). Beyond scalars and sequences,
  matrices are partial: structure and identities prove, and probing
  samples matrices by shape and structure. Complex-valued code supports
  identities, not analysis. Everything outside the lift is still checked
  by running it.
- **Shapes are strict.** A verdict compares the values the code returned
  with what the claim wrote, and a container is never its element, 0
  included; an ordering over an empty value does not hold; a premise alone
  reads 0 as the zero of the other side's shape; bindings that fix one
  dimension to two sizes are misspecified. [Shapes](verdicts.md#shapes)
  states the rules.
- **Reproducibility.** Sampling is seeded (seed `20260718`) and the seed
  travels in the record's sampling plan, so a re-run on the same code and
  the same mathema version reproduces the same draws. Each record states
  the mathema version, the CDD spec version, the date and the commit it
  was adjudicated at.

## Glossary

**System 0 engine.** A verification engine with zero models between the
code and its verdict. Every result comes from mathematics and from
running the real code, never from a model's judgement.

**Claim.** A statement about what a function computes, written in the
[claim grammar](grammar.md), with a name and a declared domain.

**Domain.** The set of inputs a claim quantifies over. A claim without
its domain is a different claim.

**Route.** The mechanism that decided a claim: `derive` (algebra),
`probe` (running the code on sampled inputs) or `examine` (structural
facts about the code). Colon subroutes such as `derive:extensive` or
`probe:minimal_example` name a stronger or more specific mechanism.

**Lift.** The derive route's translation of a function body into a
mathematical expression. A function that lifts can be proven about; one
that does not is still probed.

**Witness.** The executed input at which the real function fails a
claim. Every `falsified` has one. For a negated claim the witness is the
proof of the positive claim over the whole domain.

**Corroboration.** Reproducing a symbolic disproof by running the real
function, which is what turns an algebraic disproof into a `falsified`.

**Form hash.** A hash of the function's structure with names
normalised, so a rename or reformat leaves it unchanged and a change in
what the code does moves it. A record binds to it, which is how a
verdict notices that its code has changed.

**Evidence ladder.** The ordering of verdicts by strength, from `proven`
through `holds` to the unsettled states, set out in
[The evidence ladder](evidence-ladder.md).

**Record.** The durable result of adjudication, stored under
`.mathema/verified/`, bound to the form hash and committed with the code.
