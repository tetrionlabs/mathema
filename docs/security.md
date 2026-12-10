# Security and execution

mathema verifies code by reading it and by running it, and the second of
those is the one a security review needs stated plainly: checking a claim
imports the module under test and calls the real function in the same
Python process. That is what makes a `falsified` trustworthy, since every
counterexample is an input at which the actual code was seen to fail, and
it is also why mathema belongs wherever that code is already allowed to
run. This page sets out what is constrained, what is not, and where to put
the boundary in CI.

## What runs when you check a claim

| Input | How mathema treats it |
|---|---|
| **The claim text** | Parsed, then validated against a strict AST whitelist before anything is evaluated. A claim can call the function under test, a fixed set of mathematical helpers, and any function it names in a `let` binding (`let g = json.dumps`). It has no access to builtins, dunder attributes, attribute chains deeper than one field, lambdas or comprehensions. A `let` binding imports the module it names and calls the function, so a claim that binds third-party code runs that code. Bindings that reach the system are refused before anything runs: modules such as `os`, `sys`, `subprocess`, `builtins`, `shutil`, `socket`, `importlib`, `pathlib`, `pickle` and `sympy` (whose functions evaluate strings as Python), and paths inside allowed libraries that run text as code or read and write files, such as `numpy.load`. |
| **The function under test** | Imported with Python's ordinary import machinery, which runs the module's top-level code, and then called in-process on the inputs mathema chooses. Whatever the function does when called, it does here: mathema adds no sandbox around it. |
| **Record and claims files** | YAML read with the safe loader only, so a spec or record file cannot construct arbitrary objects. |
| **Functions bound to a claim** | Treated exactly like the function under test: imported and called, including a foreign implementation reached through a shim. A binding into mathema itself, into your own project, or into a function a trusted compendium describes runs without comment. A binding into other third-party code runs and carries a warning in the output and in the record (the `warnings` field of the claim row). |

The practical rule follows from the second and fourth rows. Checking a
claim about a function is the same trust decision as running that
function's tests: if you would not run the code, do not check it. A `let`
binding to a library function is the same as importing that library in
your own code and calling the function, and mathema says so when it cannot
establish what the function does:

<!-- example: let-warning file=notes.py -->
```python
def note_length(text: str) -> int:
    return len(text)
```

<!-- example: let-warning session -->
```console
$ mathema check notes.py:note_length --claim 'let g = html.escape, for text in {"a < b", "fish & chips"}, f(g(text)) >= f(text)'
ok   notes.note_length: source, no side effects; claims 1/1 checked (1 proven, 0 holds, 0 falsified)
     warning: let g = html.escape calls third-party code whose effects mathema cannot establish, in the same way as importing it and calling it directly would
```

A binding that reaches the system is refused, and the command exits with
code 2 without checking anything:

<!-- example: let-warning session -->
```console
$ mathema check notes.py:note_length --claim 'let g = os.system, f(g(text)) >= 0'
mathema: `let g = os.system`: `os.system` reaches the system through the module 'os', which a claim may not name
```

So claim text from an untrusted source, a reviewer or a model, deserves
the review you would give a line of code that imports and calls the
functions it names.

### How claim text is read

Claim text, policy premises, claims-file fields and numbers given as
text are never run as Python. `claim()` refuses text that reaches a name
beginning with two underscores, however its characters are spelled, and
a policy claim whose premise is not an expression of the claim grammar.
A policy premise, a branch condition read from a function's source, a
premise checked point by point and a matrix claim are evaluated over
their syntax tree: names come only from the claim's own values and
functions, a call names a function by its bare name, and an attribute
that begins with an underscore is never read. A number given as text, in
a witness coordinate or a recorded point, is read only when it is
arithmetic on numbers and named mathematical functions, with every
exponent and factorial argument a number of size at most 1000; a claims
file refuses a policy premise `claim()` refuses.

A number given as text is built only when its size is bounded first: the
exponents of a power taken of a power multiply (`((10**999)**999)**999`
is refused as one power past 1000 would be), and a `gamma` argument is
held to the factorial's cap of 1000. An exponent sympy itself writes as
a constant expression (`2**pi`, `2**(sqrt(2)/2)`, `sqrt(2)**sqrt(2)`) is
read where its value is a number of size at most 1000, and an integer
power reaching no further than a double's own range is read
(`2**-1074`). `Float` and `Integer` take one number, a root of a
polynomial (`CRootOf`, `RootOf`) is read up to degree 50 once expanded,
and a function's argument is read only where its size is at most 1e15
(`sin(factorial(1000)**1000)` is refused) or, where it has no estimate,
where it takes no power and calls nothing that grows without bound
(`exp`, `sec`, `cot`, ...); a division is read only by a number whose
size is bounded and not zero (`1/erfc(10000000)` is refused).

## What mathema itself touches

- **The network.** Checking, verifying and auditing never make a network
  call. The one command that reaches the network is `mathema init
  --agents`, which fetches the agent skills through your own `git`, with
  your own credentials, and only when you ask.
- **The file system.** Checking and verifying write only under the
  project's `.mathema/` store. Beyond that, mathema writes where a
  command's own documentation says it does and nowhere else: files you
  name (`--output`, `--out`), the scaffold `mathema init` creates where
  absent (`.gitattributes`, `.mathema/.gitignore`, `claims/` stubs, and
  the agent skills or CI fragment when asked), and the coverage report
  files of `mathema coverage`. Source files are edited only by
  `mathema docsync --write-docstrings` and `--write`, and only with
  those flags.
- **Other programs.** `git` (for commit anchors, `review`, and the one
  fetch above) and, when you ask for it, your own test command under
  coverage (`mathema coverage --run-tests`).
- **Time.** Symbolic work is capped on the wall clock, so a proof that
  cannot close stops rather than hanging. Sampling calls your function
  directly and is bounded by the trial budget, not by a timer, so a
  function that never returns will hold up a check the same way it would
  hold up a test.

## Running it on code you did not write

When the code under test comes from somewhere you do not fully trust, an
agent's first draft, a contributor's pull request, a vendored dependency,
give mathema the same containment you would give its test suite:

- Run `mathema verify` in CI, in the job that already runs the tests,
  with the same restricted permissions (read-only repository token, no
  deployment secrets in the environment).
- Keep acceptance out of reach of the code being checked. Acceptance is
  a human act on the command line, never exposed over MCP, and a
  [policy with registered keys](modes/pin.md#project-policy) makes an
  unattested acceptance fail the gate, see
  [Working with coding agents](agents.md).
- Treat the `.mathema/` store as reviewable code. Its records are YAML
  diffs in the pull request, carry an integrity checksum, and
  `mathema review` renders what changed at the level of claims and
  verdicts, see [Governance and audit](governance.md).

## Reporting a vulnerability

Report a suspected vulnerability privately, as described in the
[security policy](https://github.com/tetrionlabs/mathema/blob/main/SECURITY.md),
rather than through a public issue. The most useful reports show a
concrete way one of the statements on this page does not hold.
