# Library usage

`import mathema` and call it directly, for interactive or
programmatic use (a notebook, a script, an agent's own tool calls), as
opposed to the [CLI](check.md).

## The core calls

```python
mathema.claim("f(-x) == -f(x)")              # state a claim
mathema.check(fn, claims=[...])               # verify it, return a Record
mathema.write_spec(fn, claims=[...])                # verify + write the record
mathema.status()                              # fresh/stale sweep
mathema.track_claims                          # optional bare tag, zero overhead

mathema.claims.check(fn, [...])               # the conjecture pipeline directly
mathema.registry.load_specs(root)             # read the whole spec store
mathema.registry.load_claims(path)            # parse an authoring-shape claims file
```

## `check(fn, claims=None, domain=None, trials=None, trials_downscale=None, extensive=False, declared=None, known_premises=None, pseudo_infinity=None, runtime_types=None, trials_scale=None)`

Verify a function's claims, each adjudicated against the real
function: mathema's suggested standard claims when `claims` is
omitted, otherwise the claims you pass in.

```python
mathema.check(ema)                                    # suggested claims
mathema.check(ema, claims=["f(x, 1.0) == x[-1]"])      # add a claim
mathema.check(ema, domain={"alpha": (0, 1)})           # sample inside a declared domain
mathema.check(ema, claims=["excluding"], domain={"alpha": (0, 1)})
```

`domain` declares parameter limits, and the algebraic probes sample
inside the declared domain rather than across the whole real line.
Whether the code itself *rejects* an out-of-domain input is a separate
question: opt into it with the `excluding` keyword, which adds an
`excluded_outside_domain[param]` claim per declared parameter.

Domains are per claim. `domain=` and the signature's `Annotated`
markers form the function-level parent domain, which every claim
inherits; a claim's own `for` binding overrides the parent for that
parameter. One claim's quantifier never reaches another claim, so
`f(x) >= 0` checked beside `for x in [0, 1e6], f(x) >= 0` still means
every x. Each record states what it was adjudicated over: the claim's
own bindings in its `domain` and `condition`, the parent's share in
`meta["mathema.parent_domain"]`. The `excluding` keyword reads the
parent domain only: a parameter bounded only inside one claim has no
function-level outside to exclude.

`trials` sets the probe's trial budget for this call (left out, mathema
decides it from the function's structure and domain, see
[the trial budget](check.md#the-trial-budget)). `trials_downscale`, a
factor no greater than 1, shrinks the budget for a fast development
loop; it never raises it. `trials_scale` is the old spelling of
`trials_downscale`, still accepted with a deprecation warning until 0.7.

`pseudo_infinity` is the function level of the operational infinity:
how far the computation of each claim (the probe route and the
computation line) is exercised along an unbounded direction, unless the claim
binds its own `let |inf| be`. Left out, a `declared=` entry's
`pseudo_infinity:` field applies, then the project's
`MATHEMA_PSEUDO_INFINITY`, then float64's own maximum. A proof never
reads it; see [operational
infinity](../grammar.md#operational-infinity-let-inf-be).

`runtime_types` names the [runtime type](../runtime-types.md) of a
parameter whose signature names none, for code that cannot be
annotated: `runtime_types={"returns": "pandas.Series"}`. Left out, a
`declared=` entry's `runtime_types:` field applies.

A parameter or return type hinted with a mathema type marker
(`Annotated[float, Probability]`, `Annotated[list, Shape("m", "n")]`)
contributes its own claims automatically; see
[Authoring claims](../authoring.md). A `@claims_decorator(...)`-tagged
function, or a docstring `Claims:` block, also contributes its claims
automatically. `claims=` passed here is unioned with those, winning per
claim name on a collision.

With `claims=None` (the default), mathema also adjudicates and
displays its own *suggested* standard claims (every row in the
transcript below is one of these), candidates
for adoption that never gate an exit code and are never written into a
spec record (see [`mathema claims`](claims.md)). `claims=[]` means
declared surfaces only: type markers, decorator, and docstring claims
still run, but no suggestions are added.

Returns a `Record`: the facts read off the function, and one `Probe`
per claim adjudicated. For the exponential moving average of the
[first look](../first-look.md):

<!-- example: ema run slow -->
```python
import mathema

def ema(x: list[float], alpha: float) -> float:
    """Exponentially weighted moving average."""
    y = x[0]
    for v in x[1:]:
        y = alpha * v + (1 - alpha) * y
    return y
```

<!-- example: ema repl -->
```python
>>> mathema.check(ema, domain={"x": (-1e6, 1e6), "alpha": (-10, 10)})
mathema.Record(ema) · source, no side effects · form py:72e6a357d7bb
  monotonic_increasing[alpha]  d(f(x, alpha), alpha) >= 0   falsified at alpha = -10 -> 303116039.9860356, alpha = 0 -> 7.249652689362531 at x = [7.249652689362531, -9.21683000341098, 1.7396086570062774, -9.454465218990615, 1.4590314167647307, 3.1981431688531394, 2.1538435651009316, -0.7830756893876138] (not increasing)
    falsified  computation  d(f(x, alpha), alpha) >= 0   counterexample alpha = -10 -> 303116039.9860356, alpha = 0 -> 7.249652689362531 at x = [7.249652689362531, -9.21683000341098, 1.7396086570062774, -9.454465218990615, 1.4590314167647307, 3.1981431688531394, 2.1538435651009316, -0.7830756893876138] (not increasing)
    falsified  policy       f(x=[])   f(x, alpha) raises IndexError at x = [], alpha = 5.159088058806049 with no emptiness guard in the body: the empty input is stumbled into, not handled
                            possible fixes:
                              (i) if the IndexError is the intended refusal, state: raises(ema([], alpha), IndexError)
                              (ii) guard the empty input at entry
  monotonic_decreasing[alpha]  d(f(x, alpha), alpha) <= 0   falsified at alpha = -2.386804160626122 -> 2.5727509150207318e+303, alpha = 9.99998 -> 1.1219161722216485e+306 at x = [1e+300, -1e+300, 8.454915568197393, 5.247213135720269, -9.829768537411798, -2.6452085202485076, 4.012734876468837] (not decreasing)
    falsified  computation  d(f(x, alpha), alpha) <= 0   counterexample alpha = -2.386804160626122 -> 2.5727509150207318e+303, alpha = 9.99998 -> 1.1219161722216485e+306 at x = [1e+300, -1e+300, 8.454915568197393, 5.247213135720269, -9.829768537411798, -2.6452085202485076, 4.012734876468837] (not decreasing)
    falsified  policy       f(x=[])   f(x, alpha) raises IndexError at x = [], alpha = 5.159088058806049 with no emptiness guard in the body: the empty input is stumbled into, not handled
                            possible fixes:
                              (i) if the IndexError is the intended refusal, state: raises(ema([], alpha), IndexError)
                              (ii) guard the empty input at entry
  affine[alpha]  d(f(x, alpha), alpha, alpha) = 0   falsified at alpha = 7.963487827410969, h = 0.00796
    falsified  computation  d(f(x, alpha), alpha, alpha) = 0   counterexample alpha = 7.963487827410969, h = 0.00796: curvature estimate -479173 does not settle affine
    falsified  policy       f(x=[])   f(x, alpha) raises IndexError at x = [], alpha = 5.159088058806049 with no emptiness guard in the body: the empty input is stumbled into, not handled
                            possible fixes:
                              (i) if the IndexError is the intended refusal, state: raises(ema([], alpha), IndexError)
                              (ii) guard the empty input at entry
  convex[alpha]  d(f(x, alpha), alpha, alpha) >= 0   falsified at alpha = 8.249000704380336, h = 0.00825
    falsified  computation  d(f(x, alpha), alpha, alpha) >= 0   counterexample alpha = 8.249000704380336, h = 0.00825: curvature estimate -36165.2 does not settle convex
    falsified  policy       f(x=[])   f(x, alpha) raises IndexError at x = [], alpha = 5.159088058806049 with no emptiness guard in the body: the empty input is stumbled into, not handled
                            possible fixes:
                              (i) if the IndexError is the intended refusal, state: raises(ema([], alpha), IndexError)
                              (ii) guard the empty input at entry
  concave[alpha]  d(f(x, alpha), alpha, alpha) <= 0   falsified at alpha = 8.91195371879471, h = 0.00891
    falsified  computation  d(f(x, alpha), alpha, alpha) <= 0   counterexample alpha = 8.91195371879471, h = 0.00891: curvature estimate 14797.9 does not settle concave
    falsified  policy       f(x=[])   f(x, alpha) raises IndexError at x = [], alpha = 5.159088058806049 with no emptiness guard in the body: the empty input is stumbled into, not handled
                            possible fixes:
                              (i) if the IndexError is the intended refusal, state: raises(ema([], alpha), IndexError)
                              (ii) guard the empty input at entry
  proven    is_deterministic: f(x, alpha) = f(x, alpha)
  proven    is_state_safe: f(x, alpha) = f(x, alpha)
  unknown   is_numerically_stable: let g = mathema.f.accurate, g(f, x, alpha) = 1
           derive could not decide it; the probe could not decide it either (accuracy against the exact value is read for scalar parameters only)
  holds     is_representation_safe[alpha]: is_representation_safe(alpha) (20 draws)
  holds     is_dimension_safe[f]: is_dimension_safe(f) (192 draws)
  bounded_lower  min(x) <= f(x, alpha)   falsified at x = [-184273.75510008965, 1e+06, 758087.1673800712, 575204.5712839495, 0], alpha = -9.99998
    falsified  computation  min(x) <= f(x, alpha)   counterexample x = [-184273.75510008965, 1e+06, 758087.1673800712, 575204.5712839495, 0], alpha = -9.99998: -184273.75510008965 vs -16988385770.922338
    falsified  policy       f(x=[])   f(x, alpha) raises IndexError at x = [], alpha = 5.159088058806049 with no emptiness guard in the body: the empty input is stumbled into, not handled
                            possible fixes:
                              (i) if the IndexError is the intended refusal, state: raises(ema([], alpha), IndexError)
                              (ii) guard the empty input at entry
  bounded_upper  f(x, alpha) <= max(x)   falsified at x = [-198258.01551669068, -614662.3586201877, -978544.729603257, 339832.786618935, 314263.5038493851, 236588.5431064712, 1e+06], alpha = -9.99998
    falsified  computation  f(x, alpha) <= max(x)   counterexample x = [-198258.01551669068, -614662.3586201877, -978544.729603257, 339832.786618935, 314263.5038493851, 236588.5431064712, 1e+06], alpha = -9.99998: 777014542820.4979 vs 1000000.0
    falsified  policy       f(x=[])   f(x, alpha) raises IndexError at x = [], alpha = 5.159088058806049 with no emptiness guard in the body: the empty input is stumbled into, not handled
                            possible fixes:
                              (i) if the IndexError is the intended refusal, state: raises(ema([], alpha), IndexError)
                              (ii) guard the empty input at entry
  permutation_invariant  let g = mathema.f.reverse_seq, f(x, alpha) = f(g(x), alpha)   falsified at x = [-999998, 643593.38975751, 387321.2680612832, -678609.2183438649, 929607.9252856679, -114426.58702004142], alpha = -0.3415224687365672
    falsified  computation  let g = mathema.f.reverse_seq, f(x, alpha) = f(g(x), alpha)   counterexample x = [-999998, 643593.38975751, 387321.2680612832, -678609.2183438649, 929607.9252856679, -114426.58702004142], alpha = -0.3415224687365672: -5345994.992138436 vs -1157327.1419327026
    falsified  policy       f(x=[])   f(x, alpha) raises IndexError at x = [], alpha = 5.159088058806049 with no emptiness guard in the body: the empty input is stumbled into, not handled
                            possible fixes:
                              (i) if the IndexError is the intended refusal, state: raises(ema([], alpha), IndexError)
                              (ii) guard the empty input at entry
  scale_equivariant  let g = mathema.f.scale_seq, let c be [-5.0, 5.0], c*f(x, alpha) = f(g(x, c), alpha)   falsified at x = [], alpha = 5.159088058806049
    proven     mathematics  let g = mathema.f.scale_seq, let c be [-5.0, 5.0], c*f(x, alpha) = f(g(x, c), alpha)
    holds      computation  let g = mathema.f.scale_seq, let c be [-5.0, 5.0], c*f(x, alpha) = f(g(x, c), alpha)   288 entries across 68 draws, sizes (1, 1) to (8, 1); differs by 0.00131 at x = [1000000.0, 1000000.0, 1000000.0, 1000000.0, -1000000.0, 1000000.0, 1000000.0, 1000000.0], alpha = -9.99998, c = -1.4095238757810247, within the default tolerance (3.75e+03)
    falsified  policy       f(x=[])   f(x, alpha) raises IndexError at x = [], alpha = 5.159088058806049 with no emptiness guard in the body: the empty input is stumbled into, not handled
                            possible fixes:
                              (i) if the IndexError is the intended refusal, state: raises(ema([], alpha), IndexError)
                              (ii) guard the empty input at entry
  translation_equivariant  let g = mathema.f.shift_seq, let c be [-5.0, 5.0], c + f(x, alpha) = f(g(x, c), alpha)   falsified at x = [], alpha = 5.159088058806049
    proven     mathematics  let g = mathema.f.shift_seq, let c be [-5.0, 5.0], c + f(x, alpha) = f(g(x, c), alpha)
    holds      computation  let g = mathema.f.shift_seq, let c be [-5.0, 5.0], c + f(x, alpha) = f(g(x, c), alpha)   288 entries across 68 draws, sizes (1, 1) to (8, 1); differs by 0.00292 at x = [906106.1434297902, -154913.5463164954, 814855.4958683907, -224511.23675302154, -399682.6736009131, -354945.7160463119, 999998.0, 105862.45522526401], alpha = -9.99998, c = 1.7939528529796345, within the default tolerance (1.91e+06)
    falsified  policy       f(x=[])   f(x, alpha) raises IndexError at x = [], alpha = 5.159088058806049 with no emptiness guard in the body: the empty input is stumbled into, not handled
                            possible fixes:
                              (i) if the IndexError is the intended refusal, state: raises(ema([], alpha), IndexError)
                              (ii) guard the empty input at entry
```

Read the falsified claims as facts about `ema`, not as bugs in it. The
suggestions ask standard questions of any function, and a falsified
suggestion is an answer, with the witness to prove it: an exponential
average really is neither monotone nor order-independent in its inputs,
and it really does fail on an empty list, which every claim over `x`
reports on its `policy` line. Under each claim, the `mathematics` line
is the claim over the real numbers and the `computation` line is the
same claim run through the real code in floating point inside the stated
domain. Two of the answers change once the smoothing factor's real
domain is stated. Checked with `alpha` in `(0, 1)`, the bounds that
failed for an `alpha` outside it are proven outright, and their
computation lines hold (an excerpt; the headline stays falsified by the
empty list):

<!-- example: ema repl match=subset -->
```python
>>> mathema.check(ema, domain={"x": (-1e6, 1e6), "alpha": (0, 1)})
  bounded_lower  min(x) <= f(x, alpha)   falsified at x = [], alpha = 0.7579544029403025
    proven     mathematics  min(x) <= f(x, alpha)
    holds      computation  min(x) <= f(x, alpha)   230 entries across 50 draws, sizes (1, 1) to (8, 1)
    falsified  policy       f(x=[])   f(x, alpha) raises IndexError at x = [], alpha = 0.7579544029403025 with no emptiness guard in the body: the empty input is stumbled into, not handled
  bounded_upper  f(x, alpha) <= max(x)   falsified at x = [], alpha = 0.7579544029403025
    proven     mathematics  f(x, alpha) <= max(x)
    holds      computation  f(x, alpha) <= max(x)   230 entries across 50 draws, sizes (1, 1) to (8, 1)
```

That is the loop in miniature: the suggestion found the assumption the
code relies on, and stating it turned a counterexample into a proof.

## `write_spec(fn, claims=None, root=".", key=None, **kwargs)`

The one-call IO workflow: retrieve the declared layer from the project
store under `root`, check the function's claims against it, write the
record into the store (`.mathema/verified/`), and return the `Record`.
Everything `check()` accepts, `write_spec()` also accepts.

```python
mathema.write_spec(ema, claims=[...])
mathema.write_spec(ema, domain={"a": (0, 1)})
```

The written key defaults to `module.qualname` (or bare `qualname` for
a `__main__`-defined function), pass `key=` to override.

## `retrieve(fn_or_key, root=".", *, store=None)`

The declared layer's one read entry point: the full declared entry for
a function, with the hand-written claims-file store under `root`
joined in at the documented precedence (file wins per claim name over
decorator/docstring claims). Takes the live function or its dotted
key. `check()` itself never reads the filesystem, pass the retrieved
entry in explicitly:

```python
rec = mathema.check(ema, declared=mathema.retrieve(ema, root="."))
```

`write_spec()`, the CLI, and the MCP tools do this join for you.

A sweep over many functions that has already loaded the whole declared
store once passes it as `store` (the mapping `spec.load_declared()`
returns) to skip the per-function re-read, which is the difference
between one tree walk and one per target.

## `analyze(fn)`

Machine-derived facts about a function: parameters, purity, guards,
structural shape. Pure `ast`, no probing, no claim verification. Falls
back to a documentation-only record for a callable with no retrievable
Python source (builtins, C extensions), the docstring states the
intent, and probing still runs against the live callable.

## `track_claims`

An optional bare decorator tag: `@mathema.track_claims`. Runs once, at
decoration time; the function object is returned unchanged (no
wrapper, zero call overhead). Entirely optional, everything still
works without it. What an untracked function loses is visibility in
`mathema.status()`, since status can only report on functions it knows
exist. See `mathema verify --status` in [mathema verify](verify.md).

## `%%mathema` in IPython/Jupyter

```python
%load_ext mathema
```

```python
%%mathema
def my_fn(x: list, alpha: float) -> float:
    ...
```

Runs the cell, then for every function it defines: checks it, writes
its record to `.mathema/verified/`, and displays the result inline.
