# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Structural analysis: deterministic facts read off the AST.

Everything downstream (lifting, probing, narration) consumes the Facts
record produced here. No LLM, no guessing; only what the tree shows.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

from ._signatures import module_scope
import abc
import ast
import cmath
import inspect
import re
import textwrap
from dataclasses import dataclass, field
from . import _effect_table
from . import identity
from . import types as _types
from .intent import parse_doc
from ._signatures import callable_signature

if TYPE_CHECKING:
    from .koine.document import Document

_IO_FUNCS = set(_effect_table.names(reader="analysis.io"))
_IO_MODULES = set(_effect_table.names(space="module", reader="analysis.io"))
_CLOCK_MODULES = set(_effect_table.names(space="module",
                                         reader="analysis.clock"))
_RANDOM_MODULES = set(_effect_table.names(space="module",
                                          reader="analysis.random"))
_MATH_MODULES = {"math", "cmath", "statistics", "np", "numpy"}
_MUTATORS = set(_effect_table.names(space="method",
                                    reader="analysis.mutator"))
_SEQ_HINTS = ("list", "sequence", "iterable", "tuple", "ndarray", "array", "set")
#: container type names beyond the plain hints: the compound spellings of
#: `typing`, `collections.abc` and `numpy.typing`
_SEQ_NAMES = frozenset({"frozenset", "abstractset", "mutableset",
                        "mutablesequence", "arraylike"})


def _names_a_container(text: str) -> bool:
    """Intent:
        Whether a lowercased annotation text names a container type:
        an identifier in it is a sequence hint (`list`, `set`,
        `sequence`, ...), a compound container name (`frozenset`,
        `mutablesequence`, `arraylike`), or ends with `array`
        (`ndarray`, a `floatarray` alias). A name that only contains a
        hint (`settings`, `playlist`, `offset`) names none.
    """
    return any(t in _SEQ_HINTS or t in _SEQ_NAMES or t.endswith("array")
               for t in re.findall(r"[a-z_][a-z0-9_]*", text))
# a bare parameter turned into an array by one of these calls, or read
# through one of these array attributes, is sequence-like even without an
# annotation (`np.asarray(x).shape[0]`, `len(np.asarray(x))`): the array
# constructor/reshaper is the sequence signal the direct len/for/index
# checks miss when the parameter is wrapped first.
_ARRAY_CALLS = frozenset({"asarray", "array", "asanyarray", "asfarray",
                          "atleast_1d", "atleast_2d", "atleast_3d",
                          "fromiter", "ravel", "flatten", "reshape"})
# `.T` belongs here for the same reason: a transpose read off a bare
# parameter is an array operation, and without it `x.T @ A @ x` left `x`
# to the scalar-arithmetic fallback below.
_ARRAY_ATTRS = frozenset({"shape", "ndim", "size", "flat", "T"})
# the `Vec(...)`/`Mat(...)` shorthand, lowercased to match unparsed
# annotation text. Sourced from types.py so there is one definition.
_SHAPED_LIST_FACTORY_NAMES = frozenset(
    f.lower() for f in _types.SHAPED_LIST_FACTORIES)

class StateDependenceWarning(UserWarning):
    """A function reads state outside its own parameters: a global
    variable's current value, or a name with no binding at all. Real
    signal on a single function; a population sweep (verify, audit,
    describe) silences this category, because its report already
    states the same fact per row."""



@dataclass
class LoopFact:
    """One `for`/`while` loop's shape, as read off the AST: what kind of
    loop it is (`"fold"`, an accumulator updated each iteration,
    `"build"`, a list being appended to, `"filter-build"`, a guarded
    build, or a plain `"loop"` that doesn't fit either pattern), what it
    iterates, and (for a fold) the accumulator's name, its update
    expression, and its initial value. `depth` is how many enclosing
    loops this loop's own `for`/`while` header sits inside (0 = top
    level, 1 = one loop in, 2 = two loops in, ...), reasoning about a
    loop gets harder with each additional level it's nested at, not by
    a fixed amount per level, so downstream complexity scoring weights
    depth rather than treating "nested" as a single flag."""
    kind: str                 # "fold" | "build" | "filter-build" | "loop"
    item: str                 # loop variable source
    iter_src: str             # what is iterated
    acc: str | None = None    # accumulator name (fold) or built list (build)
    op_source: str | None = None   # 'acc = <expr>' update rule (fold)
    init_source: str | None = None # accumulator initialization
    guarded: bool = False     # update sits under an `if`
    depth: int = 0             # loops enclosing this one (0 = top level)


@dataclass
class Facts:
    """Everything `analyze_source()` reads off a function's AST: its
    signature and parameter/return kinds, structural shape (loops,
    comprehensions, recursion, branch count), scope (which names it
    reads from outside its own parameters), and the identity hashes
    (`form`/`sigh`) used to detect when a claim's target has changed.
    `tree` is the parsed `ast.FunctionDef` itself, kept around so later
    stages (the derive-route lifter, branch pruning) don't have to
    re-parse the source.

    Every field except `tree` is frontend-neutral: names, kind
    vocabularies, `LoopFact` rows, hashes and counts, all statable
    whatever frontend read the function. `tree` is FRONTEND-PRIVATE, the
    Python frontend's own attachment, and optional: every consumer
    treats `tree is None` as a valid state (the body-lifting derive
    routes decline, everything else proceeds), which is how a Facts
    built by something other than `analyze_source` participates.
    `mathema._doc_only_facts` is the shipping precedent, including its
    NAMESPACED form hash (`"doc:<sha>"`), the shape any other
    frontend's form follows (`"<frontend>:<sha>"`): form hashes are
    compared only within a namespace, never across. Only a form
    `analyze_source` computed from the Python body is a canonical form
    of that body (`form_is_computed`); any other form is an identity
    label and proves nothing about what the body computes.

    `koine` is the body as a KOINE document, the engine's internal
    representation of it. A `Facts` carrying `koine` and no `tree` is
    read with the tree rendered from the document and the structural
    fields (loops, branches, recursion, guards, call groups) taken from
    its body, wherever `effective_facts` resolves it. `provenance` says
    where a body that arrived as KOINE came from: the frontend that wrote
    it (`frontend`, the document's `lifter` line unless stated), its
    `koine_hash`, and any evidence, supplied with the body, that the body
    agrees with the function (`agreement`)."""
    name: str
    signature: str
    params: list[str]
    param_kinds: dict[str, str]        # "sequence" | "vec" | "mat" | "table" | "scalar" | "int" | "bool" | "complex" | "string" | "unknown"
    returns_kind: str                  # "scalar" | "sequence" | "bool" | "none" | "unknown"
    docstring: str | None
    source: str
    effects: list[str]
    is_pure: bool | None    # None: purity could not be established (no source)
    loops: list[LoopFact]
    comprehensions: list[str]          # "map" | "filter" | "map+filter"
    recursion: bool
    branch_count: int
    call_groups: dict[str, list[str]]  # "math" | "builtin" | "external"
    max_loop_depth: int
    lines: int
    form: str
    sigh: str
    tier: int = 2                      # finalized after lifting; 0 = doc-only
    tree: ast.FunctionDef | None = field(default=None, repr=False)
    guards: dict[str, str] = field(default_factory=dict)  # param → assert|raise|clamp|none
    doc_intent: str | None = None                         # documented intent (author's claim)
    doc_intent_source: str | None = None
    # the evidence rung the intent itself earns: "documented" when the
    # docstring states an explicit `Intent:` block, "declared" when only
    # the summary line provides one (the lowest rung; a summary is a
    # bare declaration, not a deliberate intent statement), None when
    # there is no intent at all.
    doc_refs: list = field(default_factory=list)          # citations from the docstring
    doc_hints: list[str] = field(default_factory=list)    # concept hints from the docs
    doc_notes: str | None = None      # optional Notes: block, limitations/design
                                      # rationale, never scored by anything that reads it;
                                      # includes any `# note:` comment notes, deduped
    comment_notes: list = field(default_factory=list)     # structured `# note:` comments:
                                      # [{"text", "line"}], line in file numbering
    global_vars: list[str] = field(default_factory=list)       # genuine global-variable state
    global_funcs: list[str] = field(default_factory=list)      # sibling function/class/module refs
    unresolved: list[str] = field(default_factory=list)       # free names with no binding at all
    mutated_globals: list[str] = field(default_factory=list)  # module-level names this function
                                      # WRITES THROUGH (CACHE[k] = v, OBJ.field = x) rather than
                                      # merely reads, hidden state it changes, not just depends on
    finite_domains: dict = field(default_factory=dict)        # param -> [values] where the
                                      # annotation (Literal/Enum/bool) states the whole value set
    doc_concepts: list = field(default_factory=list)          # declared Concepts:/Tags: marker
                                      # tokens (normalized; both spellings are concepts)
    runtime_types: dict = field(default_factory=dict)         # param -> (Detection, ...): the
                                      # runtime types the signature names (runtime_types.
                                      # detect_parameters), the first one sampled; a param
                                      # whose first is not a list has kind vec/mat/table
    declared_runtime_types: dict = field(default_factory=dict)  # param -> name: a claims-file
                                      # entry's `runtime_types:` as written, kept whether or
                                      # not the named library is installed
    runtime_hints: dict = field(default_factory=dict)         # param -> {"usage", "strong",
                                      # "type", "text"}: a body use as a vector, matrix or
                                      # table with no runtime type named (usage_hints)
    undrawable: dict = field(default_factory=dict)            # param -> class name: an
                                      # annotation naming a class mathema has no way to draw
                                      # (runtime_types.undrawable_parameters)
    koine: "Document | None" = field(default=None, repr=False)  # the body as KOINE
    provenance: dict | None = None    # where a KOINE body came from: "frontend",
                                      # "koine_hash", "agreement" (free-form)
    body_hashes: dict = field(default_factory=dict)  # frontend name -> the hash of the
                                      # body it wrote, when a registered frontend wrote the
                                      # body: its koine_hash, and the Python frontend's form
                                      # hash under "python" when it can read the callable too
    _computed_form: str | None = field(default=None, repr=False)  # the form hash
                                      # analyze_source computed from the Python body; `form`
                                      # is a canonical form of the body only while it equals
                                      # this, so a form supplied any other way never does

    def form_is_computed(self) -> bool:
        """Intent:
            Whether `form` is the canonical form hash `analyze_source`
            computed from this function's Python body, rather than a
            form string supplied with facts built or edited elsewhere.
        """
        return self._computed_form is not None \
            and self.form == self._computed_form


def _root_name(node: ast.AST) -> str | None:
    while isinstance(node, (ast.Attribute, ast.Subscript, ast.Call)):
        node = node.func if isinstance(node, ast.Call) else node.value
    return node.id if isinstance(node, ast.Name) else None


def _dotted_chain(node: ast.AST) -> str | None:
    """`a.b.c` for an attribute chain made only of names, else None."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return ".".join(reversed(parts))


class SourceUnavailable(RuntimeError):
    """Raised when `inspect.getsource()` can't retrieve a callable's
    source (builtins, C extensions, functions defined via exec/stdin).
    Callers fall back to a documentation-only record (see
    `mathema._doc_only_facts`) rather than treating this as fatal."""


def get_tree(fn) -> tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    """The function's dedented source text and its parsed
    `ast.FunctionDef`. Raises `SourceUnavailable` if the source can't be
    retrieved at all."""
    try:
        src = textwrap.dedent(inspect.getsource(fn))
    except (OSError, TypeError) as e:
        raise SourceUnavailable(
            f"Mathema needs the source of {getattr(fn, '__name__', fn)!r} and could not "
            "retrieve it. Functions defined in a notebook, a .py file, or an IPython "
            "session all work; builtins, C extensions, and functions defined via "
            "exec/stdin do not."
        ) from e
    mod = ast.parse(src)
    for node in ast.walk(mod):
        # a decimal literal past the float range (`1e309`) parses to an
        # infinity; the number it denotes is kept as written
        if isinstance(node, ast.Constant) \
                and isinstance(node.value, (float, complex)) \
                and not cmath.isfinite(node.value):
            node.mathema_written = ast.get_source_segment(src, node)
    fdef = next((n for n in mod.body
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))),
                None)
    if fdef is None:
        # a lambda: inspect.getsource returns the whole enclosing
        # statement, never a FunctionDef, locate the ast.Lambda and
        # synthesize the equivalent one-line function so a lambda bound
        # via funcs= (or analyzed directly) lifts like any function
        lam = next((n for n in ast.walk(mod)
                    if isinstance(n, ast.Lambda)), None)
        if lam is None:
            raise SourceUnavailable(
                f"Mathema could not find a function definition in the "
                f"source of {getattr(fn, '__name__', fn)!r}")
        fdef = ast.FunctionDef(  # type: ignore[call-arg]
            name=getattr(fn, "__name__", "<lambda>").replace("<", "_").replace(">", "_"),
            args=lam.args,
            body=[ast.Return(value=lam.body)],
            decorator_list=[], returns=None, type_params=[])
        fdef = ast.fix_missing_locations(ast.copy_location(fdef, lam))
    return src, fdef


def _read_block(doc: str, header: str) -> list[str] | None:
    """Every line of a `<header>:` docstring block: the lines after a bare
    `header:` line (case-insensitive, matched whole), up to but not
    including the first line that dedents *below the block's own first
    body line's indentation*; blank lines within the block are
    skipped, not returned, and don't end it. `None` if no such header
    exists anywhere in `doc` (distinct from `[]`, a header present with
    no following lines). Shared scanning shape every docstring block
    (`Claims:`, `Intent:`, `Notes:`, ...) uses, a docstring
    can carry several of these, each found and read independently.
    Lives here (not in authoring.py, where it originated for `Claims:`)
    because analyze_source() itself needs it for `Notes:`, and this
    module sits below every other module that would otherwise need to
    import it back upward.

    Deliberately relative to the block's own body, not an absolute
    column-0 check: `ast.get_docstring()`/`inspect.getdoc()` dedent by
    the *shallowest* margin present across the whole docstring, so a
    block that's the docstring's only content (no summary line above
    it) collapses its header and body to the very same column, an
    absolute "back to column 0 means the block is over" check would
    then see the first real body line as already dedented and return an
    empty block, silently losing everything in it."""
    if not doc:
        return None
    lines = doc.splitlines()
    target = header.strip().lower()
    start = None
    for i, line in enumerate(lines):
        if line.strip().lower() == target:
            start = i
            break
    if start is None:
        return None
    out: list[str] = []
    baseline = None
    for line in lines[start + 1:]:
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        if baseline is None:
            baseline = indent
        elif indent < baseline:
            break   # dedented past the block's own body: the block is over
        out.append(line)
    return out


def _intent_block_text(doc: str) -> str | None:
    """Intent:
        The `Intent:` block's prose joined into one string, or `None`
        when the docstring has no such block or the block is empty.
    """
    lines = _read_block(doc, "intent:")
    if not lines:
        return None
    return " ".join(line.strip() for line in lines).strip() or None


def _parse_concepts_marker(doc: str) -> list:
    """Intent:
        The declared `Concepts:`/`Tags:` marker's tokens (both
        spellings are concepts internally): a block form read by
        `_read_block`, or the inline one-liner (`Tags: a, b`).
        Concepts win over Tags when both appear.
    """
    from .concepts import parse_concepts
    for header in ("Concepts:", "Tags:"):
        block = _read_block(doc, header)
        if block:
            return parse_concepts("\n".join(block))
        m = re.search(rf"^\s*{header[:-1]}:\s*(.+)$", doc,
                      re.IGNORECASE | re.MULTILINE)
        if m:
            return parse_concepts(m.group(1))
    return []


def _annotation_base(text: str) -> str:
    """Intent:
        An annotation's own lowercased source text reduced to the type
        that decides its kind: `annotated[float, probability]` to
        `float`, and the `vec(...)`/`mat(...)` shorthand to the `list`
        it expands to.

    Notes:
        Both spellings exist so a parameter can carry a marker, and
        neither changes what the value IS, so the wrapper must not
        decide the kind. `Annotated[float, Probability]` classified on
        its wrapper reads as "unknown"; `Vec("n")` classified on its
        wrapper falls through to whatever the surrounding arithmetic
        suggested, which for `x.T @ A @ x` is "scalar", and a parameter
        called a scalar is then sampled as one. `types.Vec` documents
        the shorthand as producing the identical markers the long form
        does, so it has to classify identically too.
    """
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
        # a quoted annotation, as every annotation is under
        # `from __future__ import annotations`: the type is the text inside
        return _annotation_base(text[1:-1])
    if text.startswith("typing."):
        return _annotation_base(text[len("typing."):])
    if text.startswith("optional[") and text.endswith("]"):
        return _annotation_base(text[len("optional["):-1])
    members = (_top_level_split(text[len("union["):-1], ",")
               if text.startswith("union[") and text.endswith("]")
               else _top_level_split(text, "|"))
    if len(members) > 1:
        # an optional type, `X | None` or `Union[X, None]`, has the kind
        # of X; a union of two real types has none of its own
        present = [m for m in members if m not in ("none", "nonetype")]
        return _annotation_base(present[0]) if len(present) == 1 else text
    if text.startswith("annotated["):
        return _annotation_base(text[len("annotated["):].split(",", 1)[0].strip())
    if text.split("(", 1)[0].strip() in _SHAPED_LIST_FACTORY_NAMES:
        return "list"
    return text


def _top_level_split(text: str, sep: str) -> list[str]:
    """The parts of `text` between top-level occurrences of `sep`,
    brackets respected, each stripped."""
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth -= 1
        elif ch == sep and depth == 0:
            parts.append(text[start:i].strip())
            start = i + 1
    parts.append(text[start:].strip())
    return parts


def _annotation_as_reference(body, param: str):
    """Intent:
        `body`'s annotation of `param` with the names that do not resolve
        left as references (`annotationlib.Format.FORWARDREF`, Python
        3.14 on), or None when it cannot be read or does not resolve.
    """
    try:
        import annotationlib
        found = annotationlib.get_annotations(
            body, format=annotationlib.Format.FORWARDREF).get(param)
    except Exception:
        return None
    return None if isinstance(found, annotationlib.ForwardRef) else found


def _resolved_hint(fn, param: str):
    """Intent:
        The type `fn`'s annotation of `param` names at run time, resolved
        against `fn`'s module as `typing.get_type_hints` resolves it, or
        None when it has none or it cannot be resolved.
    """
    import typing
    try:
        body = inspect.unwrap(getattr(fn, "__func__", fn))
    except Exception:
        return None
    try:
        raw = (getattr(body, "__annotations__", None) or {}).get(param)
    except Exception:
        # on Python 3.14 reading the annotations evaluates them, and one
        # name that does not resolve raises for all of them: each is read
        # on its own, a name that does not resolve as a reference
        raw = _annotation_as_reference(body, param)
    if raw is None:
        return None

    def holder():
        pass
    holder.__annotations__ = {param: raw}
    try:
        return typing.get_type_hints(
            holder, globalns=getattr(body, "__globals__", None)).get(param)
    except Exception:
        return None


def _resolved_annotations(fn, params: list[str]) -> dict[str, str]:
    """Intent:
        `{param: text}` for each parameter whose annotation resolves at
        run time (`typing.get_type_hints`), as the lowercased text of
        the type it names: an alias `IntList = list[int]` as
        `list[int]`, `Optional[IntList]` as `optional[list[int]]`. A
        class that subclasses a list, tuple, set or frozenset, a named
        tuple aside, reads as `list`. Empty when the hints cannot be
        resolved.
    """
    import typing

    from ._annotation_text import annotation_text
    out: dict[str, str] = {}
    for p in params:
        hint = _resolved_hint(fn, p)
        if hint is None:
            continue
        if inspect.isclass(hint) and issubclass(
                hint, (list, tuple, set, frozenset)) \
                and not hasattr(hint, "_fields"):
            out[p] = "list"
            continue
        if typing.get_origin(hint) is typing.Literal:
            out[p] = "literal[" + ", ".join(
                repr(v) for v in typing.get_args(hint)) + "]"
            continue
        try:
            out[p] = annotation_text(hint).lower()
        except Exception:
            continue
    return out


class _ArrayLike:
    """A stand-in for a numpy array when testing what a protocol or an
    abstract class admits: the methods an array has that a number
    protocol asks for (`__float__`, `__int__`, `__index__`, `__abs__`)
    beside a container's, and no hash."""
    __hash__ = None  # type: ignore[assignment]

    def __len__(self):
        return 1

    def __iter__(self):
        return iter((0.0,))

    def __getitem__(self, i):
        return 0.0

    def __contains__(self, v):
        return False

    def __float__(self):
        return 0.0

    def __int__(self):
        return 0

    def __index__(self):
        return 0

    def __abs__(self):
        return self

    def __round__(self, n=None):
        return self


def _container_samples() -> tuple:
    """One value of each container a draw can be: a list, a tuple, a
    set, a frozenset, a dict and an array (`_ArrayLike`)."""
    return ([0.0], (0.0,), {0.0}, frozenset({0.0}), {0.0: 0.0}, _ArrayLike())


def _admits_container(hint, kind: str) -> bool:
    """Intent:
        Whether a value of the type `hint` names may be a container the
        body's use draws (`kind` "sequence" or "dict"): some member of a
        union is an iterable class, a generic whose origin is one, a
        protocol or an abstract class one of the containers a draw can
        be satisfies (`SupportsFloat` and `SupportsAbs` by an array,
        `Hashable` by a tuple, `Sized` by a list), or a type that cannot
        be tested (a protocol that is not runtime-checkable, `Any`, a
        type variable, a hint that did not resolve), each read through
        an `Annotated`, a `NewType` and a `TypeVar` bound. A class that
        is not iterable (`Fraction`, `Decimal`, `datetime.date`) or an
        abstract class no container satisfies (`numbers.Real`) admits
        none.
    """
    import typing
    import types as _types
    from .runtime_types import _underlying_type
    if hint is None:
        return True
    hint = _underlying_type(hint)
    if hint is typing.Any or hint is object:
        return True
    if typing.get_origin(hint) in (typing.Union,
                                   getattr(_types, "UnionType", None)):
        members = [m for m in typing.get_args(hint) if m is not type(None)]
        return any(_admits_container(m, kind) for m in members)
    import collections.abc
    cls = typing.get_origin(hint) or hint
    if not inspect.isclass(cls):
        return True
    if getattr(cls, "_is_protocol", False) and \
            not getattr(cls, "_is_runtime_protocol", False):
        return True
    if getattr(cls, "_is_protocol", False) or inspect.isabstract(cls) or \
            isinstance(cls, abc.ABCMeta) and cls.__module__ in (
                "collections.abc", "typing", "numbers", "_collections_abc"):
        try:
            return any(isinstance(s, cls) for s in _container_samples())
        except TypeError:
            return True
    try:
        # a container class of any kind (a set, a tuple, a subclass of
        # a list, a mapping) holds what the body indexes or iterates
        return issubclass(cls, collections.abc.Iterable)
    except TypeError:
        return True


#: an annotation written as a bare name, or a name in an `Optional[...]`
#: or `X | None`: the spellings an alias is written in
_ALIAS_SPELLING = re.compile(
    r"['\"]?(optional\[)?[a-z_][a-z0-9_.]*\]?( *\| *none)?['\"]?")


@dataclass(frozen=True)
class ParamUses:
    """Intent:
        What a function body does with each of its parameters, read off
        the syntax tree: the names it iterates, indexes or turns into an
        array (`iterated`), reads as a mapping (`mapping`) or puts under
        an arithmetic operator (`arithmetic`); and, by name, where a use
        states a kind of value (`numeric`: arithmetic with a number
        literal, an ordering against one, a sign, an argument of a
        `math`/`cmath` function or of a numeric builtin; `text`: joined
        with or compared to a string literal), each as `(line, text)`.
        A product with a number literal is no such use: it repeats a
        string or a sequence as well. A sum with a literal list or tuple
        (`[0] + xs`) names the container the parameter is (`container`:
        `(line, (text, "list" or "tuple"))`). An argument of a
        `math`/`cmath` function is a numeric use only a number supports,
        never a sequence (`scalar`). `assigned` holds the parameters the
        body rebinds.
    """
    iterated: frozenset = frozenset()
    arithmetic: frozenset = frozenset()
    mapping: frozenset = frozenset()
    numeric: dict = field(default_factory=dict)
    text: dict = field(default_factory=dict)
    container: dict = field(default_factory=dict)
    scalar: dict = field(default_factory=dict)
    assigned: frozenset = frozenset()


_NUMERIC_BUILTINS = frozenset({"abs", "round", "pow", "divmod", "float",
                               "int", "complex"})
_NUMERIC_MODULES = frozenset({"math", "cmath"})


def _number_literal(node) -> bool:
    """Intent:
        Whether `node` is a literal int, float or complex (a bool is
        not), signed or not.
    """
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        node = node.operand
    return isinstance(node, ast.Constant) and isinstance(
        node.value, (int, float, complex)) and not isinstance(node.value, bool)


def _text_literal(node) -> bool:
    """Intent:
        Whether `node` is a string literal or an f-string.
    """
    return isinstance(node, ast.JoinedStr) or (
        isinstance(node, ast.Constant) and isinstance(node.value, str))


def _written(node) -> str:
    """Intent:
        The source text of `node` as written: a name read through as
        another (a local copy of a parameter, marked `_local`) shown by
        its own name.
    """
    if not any(getattr(n, "_local", None) for n in ast.walk(node)):
        return ast.unparse(node)
    import copy
    shown = copy.deepcopy(node)
    for n in ast.walk(shown):
        if isinstance(n, ast.Name) and getattr(n, "_local", None):
            n.id = n._local
    return ast.unparse(shown)


def param_uses(fdef: ast.FunctionDef, params: list[str]) -> ParamUses:
    """Intent:
        The uses of each parameter in `fdef`'s body (`ParamUses`).
    """
    iterated: set[str] = set()
    arithmetic: set[str] = set()
    mapping: set[str] = set()
    pset = set(params)
    numeric: dict = {}
    text: dict = {}
    container: dict = {}
    scalar: dict = {}
    assigned: set = set()

    def note(table: dict, name, node, what) -> None:
        """Intent:
            Record `what` at `node`'s line under `name` in `table`, for a
            parameter name only.
        """
        if name in pset:
            table.setdefault(name, []).append(
                (getattr(node, "lineno", 0), what))

    for node in ast.walk(fdef):
        _note_kind_uses(node, note, numeric, text, assigned, scalar)
        _note_container_uses(node, note, container)
        if isinstance(node, ast.For) and isinstance(node.iter, ast.Name):
            iterated.add(node.iter.id)
        elif isinstance(node, ast.comprehension) and isinstance(node.iter, ast.Name):
            iterated.add(node.iter.id)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in {"len", "sum", "min", "max", "sorted", "enumerate", "reversed"}:
            # `max(a, b)` and `min(a, b)` compare their arguments as
            # values; only the one-argument form iterates its argument
            if node.func.id in {"min", "max"} and len(node.args) != 1:
                continue
            for call_arg in node.args:
                if isinstance(call_arg, ast.Name):
                    iterated.add(call_arg.id)
        elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            # a literal-string key (`params["a"]`) is named-dict-style field
            # access, not sequence indexing, symbolic.py's _bind_params()
            # can lift this (one symbol per key actually used), so it must
            # not be pre-emptively classified "sequence" here and refused
            # by lift()'s scalar-only gate before ever reaching that logic.
            # Numeric/variable/slice subscripting (`xs[0]`, `xs[i]`,
            # `xs[1:3]`) is unchanged; that's real sequence indexing.
            key = node.slice
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                mapping.add(node.value.id)   # `d["field"]`: dict-style
            else:
                iterated.add(node.value.id)
        elif (isinstance(node, ast.Call)
              and isinstance(node.func, ast.Attribute)
              and node.func.attr in _ARRAY_CALLS):
            # `np.asarray(x)` / `np.array(x)` / ...: the bare-name argument
            # is being turned into an array, so it is sequence-like.
            for call_arg in node.args:
                if isinstance(call_arg, ast.Name):
                    iterated.add(call_arg.id)
        elif (isinstance(node, ast.Attribute) and node.attr in _ARRAY_ATTRS
              and isinstance(node.value, ast.Name)):
            # `x.shape` / `x.ndim` / ...: an array attribute read off a
            # bare parameter, so the parameter is array-like.
            iterated.add(node.value.id)
        elif (isinstance(node, ast.Call)
              and isinstance(node.func, ast.Attribute)
              and node.func.attr in ("values", "keys", "items", "get")
              and isinstance(node.func.value, ast.Name)):
            # `d.values()` / `d.get("k")` / ...: a mapping method on a
            # bare parameter, so the parameter is a dict.
            mapping.add(node.func.value.id)
        elif isinstance(node, ast.BinOp):
            # `@` is matrix multiplication and has no scalar reading, so
            # a bare name under it is evidence of array-ness, not of
            # scalar arithmetic. Counting it as the latter is what made
            # `x.T @ A @ x` classify both operands as scalars.
            side_of = iterated if isinstance(node.op, ast.MatMult) else arithmetic
            for side in (node.left, node.right):
                if isinstance(side, ast.Name):
                    side_of.add(side.id)
    return ParamUses(iterated=frozenset(iterated),
                     arithmetic=frozenset(arithmetic),
                     mapping=frozenset(mapping),
                     numeric={p: tuple(v) for p, v in numeric.items()},
                     text={p: tuple(v) for p, v in text.items()},
                     container={p: tuple(v) for p, v in container.items()},
                     scalar={p: tuple(v) for p, v in scalar.items()},
                     assigned=frozenset(assigned) & pset)


def _note_kind_uses(node, note, numeric: dict, text: dict,
                    assigned: set, scalar: "dict | None" = None) -> None:
    """Intent:
        Record, for one syntax node, the parameter uses that state a
        kind of value (`ParamUses.numeric`, `ParamUses.text`,
        `ParamUses.scalar`) and the names it rebinds.
    """
    if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
        assigned.add(node.id)
    elif isinstance(node, ast.BinOp) and not isinstance(node.op, ast.MatMult):
        for side, other in ((node.left, node.right), (node.right, node.left)):
            if not isinstance(side, ast.Name):
                continue
            if _number_literal(other) and not isinstance(node.op, ast.Mult):
                note(numeric, side.id, node, _written(node))
            elif _text_literal(other) and isinstance(node.op, ast.Add):
                note(text, side.id, node, _written(node))
            elif _text_literal(other) and isinstance(node.op, ast.Mult):
                note(numeric, side.id, node, _written(node))
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)) \
            and isinstance(node.operand, ast.Name):
        note(numeric, node.operand.id, node, _written(node))
    elif isinstance(node, ast.Compare):
        operands = [node.left, *node.comparators]
        for i, op in enumerate(node.ops):
            left, right = operands[i], operands[i + 1]
            for side, other in ((left, right), (right, left)):
                if not isinstance(side, ast.Name):
                    continue
                if isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) \
                        and _number_literal(other):
                    note(numeric, side.id, node, _written(node))
                elif isinstance(op, (ast.Eq, ast.NotEq, ast.Lt, ast.LtE,
                                     ast.Gt, ast.GtE)) \
                        and _text_literal(other):
                    note(text, side.id, node, _written(node))
    elif isinstance(node, ast.Call):
        func = node.func
        numeric_callee = (
            (isinstance(func, ast.Name) and func.id in _NUMERIC_BUILTINS)
            or (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
                and func.value.id in _NUMERIC_MODULES))
        module_callee = isinstance(func, ast.Attribute) \
            and isinstance(func.value, ast.Name) \
            and func.value.id in _NUMERIC_MODULES
        if numeric_callee:
            for arg in node.args:
                if isinstance(arg, ast.Name):
                    note(numeric, arg.id, node, _written(node))
                    if module_callee and scalar is not None:
                        note(scalar, arg.id, node, _written(node))
    elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
        assigned.add(node.target.id)


def _note_container_uses(node, note, container: dict) -> None:
    """Intent:
        Record, for one syntax node, a sum of a parameter with a literal
        list or tuple, which names the container the parameter is
        (`ParamUses.container`).
    """
    if not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add)):
        return
    for side, other in ((node.left, node.right), (node.right, node.left)):
        if isinstance(side, ast.Name) and isinstance(other, (ast.List, ast.Tuple)):
            kind = "tuple" if isinstance(other, ast.Tuple) else "list"
            note(container, side.id, node, (_written(node), kind))


def _param_kinds(fdef: ast.FunctionDef, params: list[str],
                 resolved: "dict[str, str] | None" = None) -> dict[str, str]:
    kinds: dict[str, str] = {}
    ann = {a.arg: ast.unparse(a.annotation).lower()
           for a in [*fdef.args.posonlyargs, *fdef.args.args, *fdef.args.kwonlyargs]
           if a.annotation is not None}
    # a name, an alias or a class, is read as the type it resolves to
    for p, text in list(ann.items()):
        if (resolved or {}).get(p) and _ALIAS_SPELLING.fullmatch(text):
            ann[p] = resolved[p]
    uses = param_uses(fdef, params)
    iterated, arithmetic, mapping = uses.iterated, uses.arithmetic, uses.mapping
    for p in params:
        stated = annotation_kind(ann.get(p, ""))
        if stated is not None:
            kinds[p] = stated
        elif p in mapping:
            kinds[p] = "dict"
        elif p in iterated:
            kinds[p] = "sequence"
        elif p in arithmetic:
            kinds[p] = "scalar"
        else:
            kinds[p] = "unknown"
    return kinds


#: the scalar kinds a type's own name states, each as the whole name:
#: `int`, `int64`, `integer`, `integral`, `intenum`, `intflag`; `float32`,
#: `floating`, `real`, `number`
_SCALAR_NAMES = (("string", re.compile(r"str(ing)?_?")),
                 ("bool", re.compile(r"bool(ean)?_?")),
                 ("int", re.compile(r"int(\d+|eger|egral|enum|flag)?_?")),
                 ("complex", re.compile(r"complex(\d+)?_?")),
                 ("scalar", re.compile(r"float(\d+|ing)?_?|real|number")))


def _scalar_kind(a: str) -> "str | None":
    """Intent:
        The scalar kind the leading type name of an annotation's
        lowercased text states (`int64` is "int", `float` "scalar"),
        when that whole name is a scalar type's: a name that only starts
        with one (`intlist`, `floatlist`, `strset`) states none. Every
        type of the `numbers` module is "scalar".
    """
    m = re.match(r"[a-z_][a-z0-9_]*(\.[a-z_][a-z0-9_]*)*", a)
    name = m.group(0) if m else ""
    if name in ("numbers.integral", "enum.intenum", "enum.intflag"):
        return "int"
    if name.startswith("numbers."):
        return "scalar"
    for kind, pattern in _SCALAR_NAMES:
        if pattern.fullmatch(name):
            return kind
    return None


def annotation_kind(text: str) -> "str | None":
    """Intent:
        The parameter kind an annotation's lowercased source text states
        on its own ("dict", "sequence", "string", "bool", "int",
        "complex", "scalar", or a `Literal[...]`'s kind), or None when
        the text states none and the body's use decides.
    """
    a = _annotation_base(text)
    # the outer constructor decides the kind: `Literal["info", "set"]`
    # is whatever its literal values are, never a sequence, even though
    # "set" appears inside the brackets
    head = a.split("[", 1)[0].strip()
    if head == "literal":
        return _literal_kind(a)
    if head in ("dict", "mapping", "mutablemapping", "ordereddict",
                "defaultdict", "counter") or "mapping" in head:
        return "dict"
    if _names_a_container(head):
        return "sequence"
    scalar = _scalar_kind(a)
    if scalar is not None:
        return scalar
    if _names_a_container(a):
        # a container anywhere deeper in the annotation
        # (Optional[list[float]], Union[list, ...]) still reads as a
        # sequence
        return "sequence"
    return None


def signature_kinds(fn, params: list) -> "tuple[dict, dict, dict]":
    """Intent:
        `{param: kind}` read from `fn`'s signature alone, for a function
        whose source is not available: each annotation's own kind
        (`annotation_kind` over its text), "unknown" where it states
        none, then a runtime type's kind (`apply_runtime_kinds`) and
        "unknown" for a class mathema has no way to draw. Returns the
        kinds, the runtime type detections and the undrawable classes.
    """
    from ._annotation_text import annotation_text
    from ._signatures import callable_signature
    from .runtime_types import detect_parameters, undrawable_parameters
    try:
        sig = callable_signature(fn)
    except (TypeError, ValueError):
        sig = None
    import typing
    try:
        hints = typing.get_type_hints(fn)
    except Exception:
        hints = {}
    kinds: dict = {}
    for p in params:
        ann = hints.get(p)
        if ann is None and sig is not None and p in sig.parameters:
            raw = sig.parameters[p].annotation
            ann = None if raw is inspect.Parameter.empty else raw
        if ann is not None and typing.get_origin(ann) is typing.Literal:
            text = "literal[" + ", ".join(
                repr(v) for v in typing.get_args(ann)) + "]"
        else:
            text = "" if ann is None else annotation_text(ann).lower()
        kinds[p] = annotation_kind(text) or "unknown"
    detected = detect_parameters(fn)
    undrawable = undrawable_parameters(fn, detected)
    for p in undrawable:
        if p in kinds:
            kinds[p] = "unknown"
    apply_runtime_kinds(kinds, detected)
    return kinds, detected, undrawable


def _literal_kind(unparsed: str) -> str:
    """Intent:
        The parameter kind of a `Literal[...]` annotation, from its
        lowercased unparsed text: all-string values -> "string",
        all-bool -> "bool", all-int -> "int", anything mixed or
        unreadable -> "unknown".
    """
    inner = unparsed.partition("[")[2].rpartition("]")[0]
    vals = [v.strip() for v in inner.split(",") if v.strip()]
    if not vals:
        return "unknown"
    if all(v[:1] in "\"'" for v in vals):
        return "string"
    if all(v in ("true", "false") for v in vals):
        return "bool"
    try:
        for v in vals:
            int(v)
        return "int"
    except ValueError:
        return "unknown"


def finite_annotation_domains(fn) -> dict:
    """The parameters whose type hint already states their entire
    meaningful value set, a `Literal[...]`'s values, an Enum's member
    values, a plain `bool`'s two points, as `{name: [values]}`. Read
    from the live annotation objects, so string forms and imports
    resolve the way the function's own module resolves them. A bool
    parameter's values are the real `False`/`True` objects, never the
    numerically-equal 0/1: code comparing with `is True` behaves
    differently under the two, so the stated set is the honest one."""
    import enum
    import inspect
    import typing as t

    try:
        sig = callable_signature(fn)
    except (TypeError, ValueError):
        return {}
    out = {}
    for p in sig.parameters.values():
        if p.annotation is inspect.Parameter.empty:
            continue
        ann = p.annotation
        if t.get_origin(ann) is t.Literal:
            out[p.name] = list(t.get_args(ann))
        elif ann is bool:
            out[p.name] = [False, True]
        elif isinstance(ann, type) and issubclass(ann, enum.Enum):
            out[p.name] = [e.value for e in ann]
    return out


def _returns_kind(fdef: ast.FunctionDef) -> str:
    if fdef.returns is not None:
        a = _annotation_base(ast.unparse(fdef.returns).lower())
        if _names_a_container(a):
            return "sequence"
        if a.startswith("bool"):
            return "bool"
        if a in {"none"}:
            return "none"
        if a.startswith(("float", "int", "real", "number")):
            return "scalar"
    rets = [n for n in ast.walk(fdef) if isinstance(n, ast.Return) and n.value is not None]
    if not rets:
        return "none"
    v = rets[-1].value
    if isinstance(v, (ast.ListComp, ast.List, ast.Tuple, ast.SetComp, ast.DictComp)):
        return "sequence"
    if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id in {"list", "sorted", "tuple"}:
        return "sequence"
    if isinstance(v, (ast.BinOp, ast.Constant, ast.Name, ast.UnaryOp, ast.IfExp)):
        return "scalar"
    if isinstance(v, ast.Compare):
        return "bool"
    return "unknown"


#: method names that return a new object holding a copy of the data
_COPYING_METHODS = frozenset({"copy", "flatten", "tolist", "astype"})
#: functions that return a new object holding a copy of the data
_COPYING_CALLS = frozenset({"list", "sorted", "tuple", "dict", "set",
                            "copy", "deepcopy"})


def _is_copy(value) -> bool:
    """Whether an expression makes a new object rather than handing
    back one it was given: a call of a copying method or function."""
    if not isinstance(value, ast.Call):
        return False
    func = value.func
    if isinstance(func, ast.Attribute):
        return func.attr in _COPYING_METHODS or (
            func.attr == "deepcopy")
    return isinstance(func, ast.Name) and func.id in _COPYING_CALLS


def _rebound_to_copy(stmts: list, name: str, lineno: int,
                     copied: bool = False) -> bool:
    """Whether, on every path through `stmts` before line `lineno`, the
    name was last rebound to a copy (`copied`: whether it already was
    on entry), so a method called on it there cannot reach the caller's
    object."""
    for stmt in stmts:
        if stmt.lineno >= lineno:
            break
        if isinstance(stmt, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == name
                for t in stmt.targets):
            copied = _is_copy(stmt.value)
        elif isinstance(stmt, ast.If):
            copied = (_rebound_to_copy(stmt.body, name, lineno, copied)
                      and _rebound_to_copy(stmt.orelse, name, lineno,
                                           copied))
        elif any(isinstance(n, (ast.Name)) and n.id == name
                 and isinstance(n.ctx, ast.Store) for n in ast.walk(stmt)):
            # rebound somewhere this reading does not follow
            copied = False
    return copied


def _effects(fdef: ast.FunctionDef, params: list[str]) -> list[str]:
    out: list[str] = []

    def note(msg: str) -> None:
        if msg not in out:
            out.append(msg)

    local_seqs = {t.id for n in ast.walk(fdef) if isinstance(n, ast.Assign)
                  for t in n.targets if isinstance(t, ast.Name)}
    for node in ast.walk(fdef):
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            note(f"declares {' '.join(node.names)} {type(node).__name__.lower()}")
        elif isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name) and f.id in _IO_FUNCS:
                note(f"calls {f.id}() (I/O)")
            elif isinstance(f, ast.Attribute):
                root = _root_name(f.value)
                if root in _IO_MODULES:
                    note(f"calls {root}.{f.attr} (I/O / system)")
                elif root in _RANDOM_MODULES or (root in {"np", "numpy"} and "random" in ast.unparse(f)):
                    note("uses randomness")
                elif root in _CLOCK_MODULES:
                    note("reads the clock")
                elif f.attr in _MUTATORS and root in params and not \
                        _rebound_to_copy(fdef.body, root, node.lineno):
                    note(f"mutates argument '{root}'")
        elif isinstance(node, (ast.Assign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, (ast.Subscript, ast.Attribute)):
                    root = _root_name(t)
                    if root in params and root not in local_seqs:
                        note(f"mutates argument '{root}'")
    return out


def _loops(fdef: ast.FunctionDef) -> list[LoopFact]:
    facts: list[LoopFact] = []
    assigned_before: dict[str, str] = {}

    def scan(stmts: list[ast.stmt], depth: int) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
                    and isinstance(stmt.targets[0], ast.Name):
                assigned_before[stmt.targets[0].id] = ast.unparse(stmt)
            elif isinstance(stmt, ast.For):
                fact = _classify_for(stmt, dict(assigned_before))
                fact.depth = depth
                facts.append(fact)
                scan(stmt.body, depth + 1)
            elif isinstance(stmt, ast.While):
                facts.append(LoopFact(kind="loop", item="",
                                       iter_src="while " + ast.unparse(stmt.test),
                                       depth=depth))
                scan(stmt.body, depth + 1)
            elif isinstance(stmt, ast.If):
                scan(stmt.body, depth)
                scan(stmt.orelse, depth)

    scan(fdef.body, depth=0)
    # a comprehension IS a loop, structurally: the sum machinery reads
    # the desugared accumulator form (see symbolic._normalize), and the
    # gates that consult facts.loops must open for it. kind mirrors
    # the taxonomy _comprehensions() reports.
    for node in ast.walk(fdef):
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp,
                             ast.DictComp)):
            guarded = any(c.ifs for c in node.generators)
            facts.append(LoopFact(
                kind="filter-build" if guarded else "build",
                item=", ".join(ast.unparse(c.target)
                               for c in node.generators),
                iter_src=", ".join(ast.unparse(c.iter)
                                   for c in node.generators),
                guarded=guarded))
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
              and node.func.id == "sum" and len(node.args) == 1
              and not node.keywords
              and (isinstance(node.args[0], ast.Name)
                   or (isinstance(node.args[0], ast.Call)
                       and isinstance(node.args[0].func, ast.Name)
                       and node.args[0].func.id in ("map", "filter")))):
            # sum(xs) / sum(map(g, xs)) / sum(filter(p, xs)): an
            # implicit loop over the whole argument, desugared to the
            # explicit accumulator form by the normalize pre-pass
            facts.append(LoopFact(
                kind="filter-build" if (
                    isinstance(node.args[0], ast.Call)
                    and node.args[0].func.id == "filter") else "build",
                item="_elt", iter_src=ast.unparse(node.args[0])))
    return facts


def _classify_for(loop: ast.For, before: dict[str, str]) -> LoopFact:
    item = ast.unparse(loop.target)
    iter_src = ast.unparse(loop.iter)
    body = loop.body
    guarded = False
    if len(body) == 1 and isinstance(body[0], ast.If) and not body[0].orelse:
        guarded = True
        body = body[0].body

    for stmt in body:
        if isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name) \
                and stmt.target.id in before:
            acc = stmt.target.id
            op = {"Add": "+", "Sub": "-", "Mult": "*", "Div": "/"}.get(
                type(stmt.op).__name__, "?")
            return LoopFact(kind="fold", item=item, iter_src=iter_src, acc=acc,
                            op_source=f"{acc} = {acc} {op} {ast.unparse(stmt.value)}",
                            init_source=before.get(acc), guarded=guarded)
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
                and isinstance(stmt.targets[0], ast.Name):
            acc = stmt.targets[0].id
            reads = {n.id for n in ast.walk(stmt.value) if isinstance(n, ast.Name)}
            if acc in before and acc in reads:
                return LoopFact(kind="fold", item=item, iter_src=iter_src, acc=acc,
                                op_source=f"{acc} = {ast.unparse(stmt.value)}",
                                init_source=before.get(acc), guarded=guarded)
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) \
                and isinstance(stmt.value.func, ast.Attribute) \
                and stmt.value.func.attr == "append":
            root = _root_name(stmt.value.func.value)
            if root in before:
                return LoopFact(kind="filter-build" if guarded else "build",
                                item=item, iter_src=iter_src, acc=root,
                                op_source=ast.unparse(stmt.value),
                                init_source=before.get(root), guarded=guarded)
    return LoopFact(kind="loop", item=item, iter_src=iter_src, guarded=guarded)


def _comprehensions(fdef: ast.FunctionDef) -> list[str]:
    out = []
    for node in ast.walk(fdef):
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp,
                             ast.DictComp)):
            has_filter = any(c.ifs for c in node.generators)
            # a dict comprehension's element is its value expression
            elt = node.value if isinstance(node, ast.DictComp) else node.elt
            elt_is_identity = isinstance(elt, ast.Name) and any(
                isinstance(c.target, ast.Name) and c.target.id == elt.id
                for c in node.generators)
            if has_filter and elt_is_identity:
                out.append("filter")
            elif has_filter:
                out.append("map+filter")
            else:
                out.append("map")
    return out


def _max_depth(fdef: ast.FunctionDef) -> int:
    def depth(node: ast.AST, d: int) -> int:
        best = d
        for child in ast.iter_child_nodes(node):
            inc = 1 if isinstance(child, (ast.For, ast.While, ast.ListComp,
                                          ast.SetComp, ast.GeneratorExp, ast.DictComp)) else 0
            best = max(best, depth(child, d + inc))
        return best
    return depth(fdef, 0)


def _call_groups(fdef: ast.FunctionDef, name: str) -> tuple[dict[str, list[str]], bool]:
    groups: dict[str, list[str]] = {"math": [], "builtin": [], "external": []}
    recursion = False
    builtin_names = {"len", "sum", "min", "max", "abs", "round", "sorted", "range",
                     "enumerate", "zip", "reversed", "list", "tuple", "set", "dict",
                     "float", "int", "str", "bool", "map", "filter", "all", "any"}
    for node in ast.walk(fdef):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if isinstance(f, ast.Name):
            if f.id == name:
                recursion = True
            elif f.id in builtin_names:
                if f.id not in groups["builtin"]:
                    groups["builtin"].append(f.id)
            elif f.id not in _IO_FUNCS:
                if f.id not in groups["external"]:
                    groups["external"].append(f.id)
        elif isinstance(f, ast.Attribute):
            root = _root_name(f.value)
            # a plain dotted chain keeps every name (`np.linalg.norm`);
            # a chain through a call or subscript keeps its root
            chain = _dotted_chain(f)
            label = chain or (f"{root}.{f.attr}" if root else f.attr)
            if root in _MATH_MODULES:
                if label not in groups["math"]:
                    groups["math"].append(label)
            elif root not in _IO_MODULES | _RANDOM_MODULES | _CLOCK_MODULES \
                    and f.attr not in _MUTATORS:
                if label not in groups["external"]:
                    groups["external"].append(label)
    return groups, recursion


def _guards(fdef: ast.FunctionDef, params: list[str]) -> dict[str, str]:
    """Enforcement posture per parameter: does the code check its own domain?
    'assert' / 'raise' reject bad input; 'clamp' coerces it; 'none' trusts it."""
    guards = {p: "none" for p in params}
    pset = set(params)

    def names_in(node: ast.AST) -> set[str]:
        return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)} & pset

    for node in ast.walk(fdef):
        if isinstance(node, ast.Assert):
            for p in names_in(node.test):
                guards[p] = "assert"
        elif isinstance(node, ast.If) and any(isinstance(s, ast.Raise) for s in node.body):
            for p in names_in(node.test):
                guards[p] = "raise"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in {"min", "max"}:
            for a in node.args:
                if isinstance(a, ast.Name) and a.id in pset and guards[a.id] == "none":
                    guards[a.id] = "clamp"
    return guards


def _nested_bound_names(fdef: ast.FunctionDef) -> set:
    """Parameter and local-assignment names belonging to any function or
    lambda nested *inside* fdef, see _global_captures's own comment on
    why these get folded into the outer function's bound set rather
    than resolved in a properly scope-aware way."""

    names: set = set()
    for node in ast.walk(fdef):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node is not fdef:
            names.add(node.name)
            names |= set(identity.local_names(node))
        elif isinstance(node, ast.Lambda):
            args = node.args
            for a in (*args.posonlyargs, *args.args,
                     *([args.vararg] if args.vararg else []),
                     *args.kwonlyargs, *([args.kwarg] if args.kwarg else [])):
                names.add(a.arg)
    return names


def _is_definitional(value) -> bool:
    """True for a function/class/module (or a bound/builtin method or
    routine), an ordinary reference to another top-level *definition*,
    the way calling a sibling function or instantiating a sibling class
    is just normal code structure. Distinct from a genuine global
    *variable*: a claim's reliability is only as good as the value a
    global variable currently holds (the real hidden-dependency risk a
    notebook cell can silently leave behind), which calling another
    function by name has nothing to do with; these are different
    error surfaces, and conflating them under one "depends on globals"
    signal makes the genuinely risky one harder to spot."""
    import types

    return (inspect.isroutine(value) or inspect.isclass(value)
           or isinstance(value, types.ModuleType))


def _installed_code(fn) -> bool:
    """Whether `fn` is defined in the standard library or an installed
    package (a file under the interpreter's library paths), not in the
    project being checked."""
    import inspect
    import os
    import sysconfig
    try:
        path = os.path.realpath(inspect.getsourcefile(inspect.unwrap(fn)) or "")
    except (TypeError, OSError):
        return False
    if not path:
        return False
    roots = {os.path.realpath(p) for name in ("stdlib", "platstdlib", "purelib", "platlib")
             if (p := sysconfig.get_paths().get(name))}
    return any(path.startswith(root + os.sep) for root in roots)


def _global_captures(fdef: ast.FunctionDef, fn) -> tuple[
        list[str], list[str], list[str], list[str]]:
    """Free names the function inherits from outside itself, split four
    ways: genuine global *variables* (state, see _is_definitional()),
    references to a sibling *function/class/module* (not state, not a
    risk the same way), and *unresolved* names with no binding anywhere
    at analysis time (almost always a real bug, e.g. a typo or a name
    that only exists at call time)."""
    import builtins


    # Only the executable body, deliberately; ast.walk(fdef) would also
    # reach fdef.args (parameter annotations/defaults) and fdef.returns
    # (the return annotation). A type hint is never executed as part of
    # the function's own logic (Literal["info", "linear"] on a parameter
    # references the name `Literal`, but that's metadata, not a runtime
    # dependency the function's *behavior* actually has), so it must not
    # count as a capture the way a body reference to a real global does.
    #
    # A nested def/lambda (a real closure, e.g. a small helper defined
    # inside the function being analyzed) has its own separate scope;
    # its own parameters and locals are bound *there*, not in the outer
    # function, but a flat walk can't tell the difference. Fully
    # resolving nested scopes correctly is a bigger piece of machinery
    # than this needs; folding a nested scope's own bound names into the
    # outer `bound` set instead is conservative in the direction that
    # matters here; it can only suppress a false "unresolved"/capture
    # report (a nested function's own parameter wrongly looking like an
    # outer-scope dependency), never manufacture a new false negative.
    bound = set(identity.local_names(fdef)) | {fdef.name} | _nested_bound_names(fdef)
    for stmt in fdef.body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Import):
                bound |= {(a.asname or a.name.split(".")[0]) for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                bound |= {(a.asname or a.name) for a in node.names}
    known = _MATH_MODULES | _IO_MODULES | _CLOCK_MODULES | _RANDOM_MODULES
    g = module_scope(fn)
    global_vars: list[str] = []
    global_funcs: list[str] = []
    unresolved: list[str] = []
    # A name written through a subscript or attribute (`CACHE[k] = v`) is
    # not rebound by the assignment, so `local_names`, which exists to
    # drive alpha-renaming, and must not change; counts it as local and
    # it never reaches the capture scan below. Recognize those writes
    # here instead: `rebound` is the set genuinely bound by a plain Name
    # store, which is what "local" means for this purpose.
    rebound = {n.id for n in ast.walk(fdef)
               if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    mutated_globals: list[str] = []
    for node in ast.walk(fdef):
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            targets = [node.target]
        else:
            continue
        for store in targets:
            if not isinstance(store, (ast.Subscript, ast.Attribute)):
                continue
            root: ast.expr = store
            while isinstance(root, (ast.Subscript, ast.Attribute)):
                root = root.value
            if not isinstance(root, ast.Name):
                continue
            name = root.id
            if (name not in rebound and name in g
                    and not _is_definitional(g[name])
                    and name not in mutated_globals):
                mutated_globals.append(name)
    for stmt in fdef.body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                n = node.id
                if n in bound or n in known or hasattr(builtins, n):
                    continue
                if n not in g:
                    if n not in unresolved:
                        unresolved.append(n)
                    continue
                target = global_funcs if _is_definitional(g[n]) else global_vars
                if n not in target:
                    target.append(n)
    if (global_vars or unresolved) and not _installed_code(fn):
        # global_funcs deliberately doesn't trigger this, referencing a
        # sibling function/class/module isn't "behavior depends on state
        # outside the function" the way a global variable's current
        # value, or a name with no binding at all, actually is.
        import warnings
        parts = []
        if global_vars:
            parts.append(f"inherits from global scope: {', '.join(global_vars)}")
        if unresolved:
            parts.append(f"unresolved names: {', '.join(unresolved)}")
        warnings.warn(f"mathema: {fdef.name} " + "; ".join(parts)
                      + "; behaviour depends on state outside the function",
                      StateDependenceWarning, stacklevel=4)
    return global_vars, global_funcs, unresolved, mutated_globals


_NOTES_HEADER = "notes:"


def _parse_notes(doc: str) -> str | None:
    """The `Notes:` block's prose, joined into one string, limitations
    or design rationale an author wants recorded alongside a function's
    claims, distinct from `Intent:` (what the function computes) and
    never scored: absence is fine, this is optional context, not a
    completeness criterion."""
    lines = _read_block(doc, _NOTES_HEADER)
    if lines is None:
        return None
    text = " ".join(line.strip() for line in lines).strip()
    return text or None


_INLINE_NOTE = re.compile(r"^\s*#\s*notes?\s*:\s*(.*)$", re.IGNORECASE)
_COMMENT_LINE = re.compile(r"^\s*#\s*(.*)$")


def _parse_inline_notes(src: str) -> list[dict]:
    """Intent:
        Every `# note:` comment in a function's own source body
        (`note:`/`Notes:`/`NOTE:`, any capitalisation), each with the
        comment lines immediately following it folded in, as
        `[{"text", "line"}]` in source order. `line` is 1-based within
        `src`; `analyze_source()` rebases it to the file's own line
        numbering when it can.

    Notes:
        Comments are not part of the AST, so this scans the function's
        raw source lines rather than walking the tree. One note ends at
        the first blank line or first non-comment line after its match;
        a new `# note:` line always starts a new item, so a function
        can carry several distinct notes and every one survives.
    """
    lines = src.splitlines()
    out: list[dict] = []
    i = 0
    while i < len(lines):
        m = _INLINE_NOTE.match(lines[i])
        if m is None:
            i += 1
            continue
        collected = [m.group(1).strip()]
        start = i
        i += 1
        while i < len(lines):
            if not lines[i].strip() or _INLINE_NOTE.match(lines[i]):
                break
            fm = _COMMENT_LINE.match(lines[i])
            if fm is None:
                break
            collected.append(fm.group(1).strip())
            i += 1
        text = " ".join(c for c in collected if c).strip()
        if text:
            out.append({"text": text, "line": start + 1})
    return out


_TIER_WORDS = {0: "no source",
               2: "source, no side effects",
               3: "source, side effects"}


def tier_word(tier: int, rows=(), effects: "dict | None" = None) -> str:
    """The word a record shows in place of its tier number.

    Intent:
        A tier encodes two facts that the record also stores separately
        in `identity`: whether real Python source was available, and
        whether the function is side-effect free. `doc-only` is the
        case where no source could be read, so the documented intent is
        the only evidence there is; `pure` and `impure` both mean the
        source was read, and say whether effects were found. An
        unrecognised value renders as the bare number rather than
        guessing at a word for it. `rows` (Probes or claim-row dicts)
        can overrule "no side effects": a falsified `is_state_safe` row
        is an observed side effect, and so is a write examining the source
        finds a default call makes (`effects`, the record's
        `mathema.effects`).
    """
    if tier == 2 and (any(_state_write_observed(r) for r in rows)
                      or (effects or {}).get("writes")):
        return _TIER_WORDS[3]
    return _TIER_WORDS.get(tier, f"tier {tier}")


def _state_write_observed(row) -> bool:
    name = ((row.get("name") or row.get("claim")) if isinstance(row, dict)
            else getattr(row, "name", ""))
    verdict = (row.get("verdict") if isinstance(row, dict)
               else getattr(row, "verdict", "")) or ""
    return (str(name or "").split("[", 1)[0] == "is_state_safe"
            and verdict.split(":", 1)[0] == "falsified")


def looks_like_wrapper(facts) -> bool:
    """A documented function whose Python source is thin dispatch; external
    calls, no loops/comprehensions/lift, is a wrapper around a compiled core
    (the numpy/sklearn pattern). Its documented intent describes the core;
    its structural facts describe only the wrapper. Keep the two separate."""
    return bool(facts.doc_intent and facts.tier == 2
                and not facts.loops and not facts.comprehensions
                and facts.call_groups.get("external"))


def analyze_source(fn: Callable[..., Any]) -> Facts:
    """Read a function's real source and build its `Facts` record,
    the single entry point everything downstream (the derive-route
    lifter, the probe route, `mathema audit`'s population analyses)
    depends on. Raises `SourceUnavailable` if `fn`'s source can't be
    retrieved and no registered frontend writes its body.

    A frontend registered under `mathema.frontends` is asked first
    (`koine.frontends`): when one writes a body for `fn`, that KOINE
    document is the body, and the Python frontend's facts, when it can
    read `fn` too, supply everything else."""
    from .koine.frontends import registered_body, registered_facts
    found = registered_body(fn)
    if found is None:
        return _python_facts(fn)
    try:
        python = _python_facts(fn)
    except SourceUnavailable:
        python = None
    return registered_facts(found[0], found[1], python)


def _python_facts(fn: Callable[..., Any]) -> Facts:
    """Intent:
        The facts the Python frontend reads off `fn`'s source.

    Raises:
        SourceUnavailable: `fn`'s source cannot be retrieved.
    """
    src, fdef = get_tree(fn)
    params = [a.arg for a in [*fdef.args.posonlyargs, *fdef.args.args, *fdef.args.kwonlyargs]]
    # a library method read as a function of its receiver takes its
    # other arguments through `*args`; its required ones are parameters
    params = list(getattr(fn, "__mathema_receiver_params__", None) or params)
    effects = _effects(fdef, params)
    groups, recursion = _call_groups(fdef, fdef.name)
    docstring_text = ast.get_docstring(fdef)
    doc = parse_doc(docstring_text)
    global_vars, global_funcs, unresolved, mutated_globals = _global_captures(fdef, fn)
    doc_notes = _parse_notes(docstring_text or "")
    doc_concepts = _parse_concepts_marker(docstring_text or "")
    # inline #tag spellings anywhere in the docstring are the terse
    # concept-authoring form ("uses the #black-scholes closed form"):
    # word-start hash followed by a letter, so numeric anchors (#1)
    # and mid-word hashes never match
    import re as _re
    for m in _re.finditer(r"(?<![\w#])#([A-Za-z][A-Za-z0-9_-]{1,40})\b",
                          docstring_text or ""):
        from .concepts import normalize_concept as _nc
        tag = _nc(m.group(1))
        if tag and tag not in doc_concepts:
            doc_concepts.append(tag)
    comment_notes = _parse_inline_notes(src)
    try:
        # rebase the notes' src-relative lines onto the file's own
        # numbering, so a note's provenance is clickable; best-effort
        # (a REPL-defined function has no file line to rebase onto).
        offset = inspect.getsourcelines(fn)[1]
        comment_notes = [{**n, "line": offset + n["line"] - 1} for n in comment_notes]
    except (OSError, TypeError):
        pass
    # the flat prose merge every reader of meta.notes already gets:
    # docstring Notes: first, then each comment note, deduped by
    # normalized text so a re-run or a docstring that already states
    # the same limitation never double-appends. Line provenance lives
    # in the structured comment_notes field, not in the prose.
    seen = set()
    if doc_notes:
        seen.add(doc_notes.strip().lower())
    for n in comment_notes:
        text = n["text"]
        key = text.strip().lower()
        if key in seen or (doc_notes and key in doc_notes.lower()):
            continue
        seen.add(key)
        doc_notes = f"{doc_notes} {text}" if doc_notes else text
    from .runtime_types import (detect_parameters, promotions,
                                undrawable_parameters, usage_hints,
                                with_unsupported)
    param_kinds = _param_kinds(fdef, params,
                               _resolved_annotations(fn, params))
    detected = detect_parameters(fn)
    undrawable = undrawable_parameters(fn, detected)
    for p in undrawable:
        # the annotation names the class, so the body's use of it does
        # not decide its kind
        if p in param_kinds:
            param_kinds[p] = "unknown"
    for p, kind in list(param_kinds.items()):
        # a container drawn for a parameter whose annotation admits no
        # container would be a value outside the parameter's type
        if kind in ("sequence", "dict") and p not in detected and \
                not _admits_container(_resolved_hint(fn, p), kind):
            param_kinds[p] = "unknown"
    hints = {p: h for p, h in usage_hints(fn, fdef, params, param_kinds,
                                          detected).items()
             if p not in undrawable}
    # a parameter the body uses in a way only one imported library's
    # runtime type supports is drawn as that type, and the record says
    # why; uses two imported libraries both support leave it undrawn as
    # either, with a hint naming each
    promoted, ambiguous, unsupported = promotions(fn, fdef, params,
                                                  param_kinds, detected)
    for p, detection in promoted.items():
        if p not in undrawable:
            detected[p] = (detection,)
            hints.pop(p, None)
    for p, hint in ambiguous.items():
        if p not in undrawable:
            hints[p] = hint
    # a hint naming a type that lacks one of the body's uses names
    # those uses instead of advising that type
    for p, hint in list(hints.items()):
        lacking = (unsupported.get(p) or {}).get(hint.get("type"))
        if lacking:
            hints[p] = with_unsupported(hint, p, lacking)
    apply_runtime_kinds(param_kinds, detected)
    form = identity.form_hash(fdef)
    # every reader past this point (the guards below and each lifter
    # reading `tree`) sees a statement `sys.exit(c)` as the
    # `raise SystemExit(c)` it is; the form hash above and `source`
    # stay those of the code as written
    from ._exits import exits_as_raises
    fdef = exits_as_raises(fdef, fn)
    return Facts(
        name=fdef.name,
        signature=identity.signature_string(fn),
        params=params,
        param_kinds=param_kinds,
        runtime_types=detected,
        runtime_hints=hints,
        undrawable=undrawable,
        finite_domains=finite_annotation_domains(fn),
        doc_concepts=doc_concepts,
        returns_kind=_returns_kind(fdef),
        docstring=docstring_text,
        source=src,
        effects=effects,
        is_pure=not effects,
        loops=_loops(fdef),
        comprehensions=_comprehensions(fdef),
        recursion=recursion,
        branch_count=sum(1 for n in ast.walk(fdef) if isinstance(n, ast.If)),
        call_groups=groups,
        max_loop_depth=_max_depth(fdef),
        lines=len(src.strip().splitlines()),
        form=form,
        _computed_form=form,
        sigh=identity.sig_hash(fn),
        tree=fdef,
        guards=_guards(fdef, params),
        doc_intent=(_intent_block_text(docstring_text or "") or doc.summary
                    or None),
        doc_intent_source=("documented" if _read_block(docstring_text or "", "intent:") is not None
                           else "declared" if doc.summary else None),
        doc_refs=doc.refs,
        doc_hints=doc.concept_hints,
        doc_notes=doc_notes,
        comment_notes=comment_notes,
        global_vars=global_vars,
        global_funcs=global_funcs,
        unresolved=unresolved,
        mutated_globals=mutated_globals,
    )


def call_text(facts: Facts, name: str = "f") -> str:
    """Intent:
        `name` called with every parameter of the function `facts`
        describes, each passed the way the signature accepts it: a
        keyword-only parameter by keyword (`b=b`), every other one
        positionally, in order. `f(a, b=b)` for `def g(a, *, b=1)`.

    Notes:
        A function with no readable source (`facts.tree` is None) has
        no keyword-only parameters on record, so every parameter goes
        positionally.
    """
    kwonly = keyword_only_params(facts)
    args = [f"{p}={p}" if p in kwonly else p for p in facts.params]
    return f"{name}({', '.join(args)})"


def keyword_only_params(facts: Facts) -> dict:
    """Intent:
        The keyword-only parameters of the function `facts` describes,
        each mapped to its default's expression node, or None for one
        a call must supply. `{"b": <Constant 1>}` for `def g(a, *,
        b=1)`; empty for a function with no readable source.
    """
    tree = getattr(facts, "tree", None)
    if not isinstance(tree, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return {}
    return {a.arg: default for a, default
            in zip(tree.args.kwonlyargs, tree.args.kw_defaults)}


def effective_facts(fn: Callable[..., Any]) -> Facts:
    """Intent:
        The facts mathema reads `fn` by: the `Facts` it carries as
        `__mathema_facts__` when present (what a callable with no
        Python body of its own states about the function it stands
        for), else `analyze_source(fn)`. Every entry that analyses a
        callable resolves its facts here, so injected facts hold at
        each of them. Injected facts carrying a KOINE document and no
        syntax tree are read through the document (`hydrated`).

    Raises:
        SourceUnavailable: no injected facts and no retrievable source.

    Notes:
        Injected facts are returned as they are, not copied, unless they
        are hydrated; they may have `tree=None`, and then a reader that
        needs a body to lift finds none and declines.
    """
    injected = getattr(fn, "__mathema_facts__", None)
    if isinstance(injected, Facts):
        return hydrated(injected)
    return analyze_source(fn)


def hydrated(facts: Facts) -> Facts:
    """Intent:
        `facts` with its syntax tree rendered from its KOINE document and
        its structural fields taken from the document's body, when it
        carries a document and no tree (`koine.facts.hydrated`); `facts`
        itself otherwise.
    """
    if facts.koine is None or facts.tree is not None:
        return facts
    from .koine.facts import hydrated as _from_koine
    return _from_koine(facts)


def has_injected_facts(fn) -> bool:
    """Intent:
        True when `fn` carries `Facts` as `__mathema_facts__`, so its
        Python source (if any) is a wrapper's and not the function the
        facts describe.
    """
    return isinstance(getattr(fn, "__mathema_facts__", None), Facts)


#: form-hash namespaces the Python frontend and the documentation-only
#: fallback write; a bare hash is the Python frontend's own form
PYTHON_FORM_NAMESPACES = frozenset({"py", "doc"})


def written_elsewhere(facts) -> bool:
    """Intent:
        Whether `facts` were read by a frontend other than the Python
        one: their `provenance` names another frontend (by `name` in a
        mapping, or as a string), or, with no frontend named, their form
        hash is namespaced (`"<frontend>:<sha>"`) outside `py` and `doc`.
    """
    stated = getattr(facts, "provenance", None) or {}
    frontend = stated.get("frontend") if isinstance(stated, dict) else None
    if isinstance(frontend, dict):
        frontend = frontend.get("name")
    from .koine.frontends import PYTHON
    if frontend:
        return frontend != PYTHON
    form = getattr(facts, "form", None) or ""
    if ":" not in form:
        return False
    return form.split(":", 1)[0] not in PYTHON_FORM_NAMESPACES


def foreign_body(fn) -> bool:
    """Intent:
        Whether `fn` stands for a function a frontend other than Python
        read: it, or the function it wraps, carries injected facts
        (`__mathema_facts__`) `written_elsewhere`. Its Python source, when
        it has one, is a wrapper's, and nothing read from that source (a
        line, a span, a raise, an assert, an effect, coverage) describes
        the function.
    """
    seen = 0
    while fn is not None and seen < 16:
        injected = getattr(fn, "__mathema_facts__", None)
        if isinstance(injected, Facts):
            return written_elsewhere(injected)
        fn = getattr(fn, "__wrapped__", None)
        seen += 1
    return False


def docstring_of(fn) -> str:
    """Intent:
        The docstring `fn`'s claims, intent and documentation are read
        from: the injected facts' own for a callable standing for a
        function another frontend read (`foreign_body`), whose Python
        `__doc__` is a wrapper's, else `inspect.getdoc(fn)`; "" when
        there is none.
    """
    import inspect
    if foreign_body(fn):
        seen = 0
        while fn is not None and seen < 16:
            injected = getattr(fn, "__mathema_facts__", None)
            if isinstance(injected, Facts):
                return inspect.cleandoc(injected.docstring or "")
            fn = getattr(fn, "__wrapped__", None)
            seen += 1
        return ""
    return inspect.getdoc(fn) or ""


def apply_runtime_kinds(param_kinds: dict, detected: dict) -> None:
    """Intent:
        Set, in place, the kind of each parameter whose first runtime
        type detection is not a list to that detection's kind (`vec`,
        `mat` or `table`); every other parameter keeps the kind read
        off its annotation text and body.
    """
    for p, found in detected.items():
        if found and found[0].adapter != "list" and p in param_kinds:
            param_kinds[p] = found[0].kind


def with_declared_runtime_types(facts, fn, declared: "dict | None"):
    """Intent:
        `facts` with a claims-file entry's `runtime_types:` applied:
        each parameter the signature names no runtime type for takes
        the declared one (its kind and detection), and loses its hint.
        The same `facts` when nothing is declared.
    """
    if not declared:
        return facts
    from dataclasses import replace

    from .runtime_types import detect_parameters
    detected = detect_parameters(fn, {str(k): str(v)
                                      for k, v in declared.items()})
    kinds = dict(facts.param_kinds)
    apply_runtime_kinds(kinds, detected)
    hints = {p: h for p, h in (facts.runtime_hints or {}).items()
             if p not in detected}
    undrawable = {p: c for p, c in (facts.undrawable or {}).items()
                  if p not in detected}
    return replace(facts, param_kinds=kinds, runtime_types=detected,
                   declared_runtime_types={str(k): str(v)
                                           for k, v in declared.items()},
                   runtime_hints=hints, undrawable=undrawable)


def quiet_facts(fn) -> "Facts | None":
    """`effective_facts(fn)` in population-sweep posture: analysis
    warnings suppressed (a sweep over every function in a package would
    otherwise print one global-scope/unresolved-name warning per
    affected function, drowning the report itself; the same signal is
    available as structured data via `inventory.scope_dependencies`),
    and `None` instead of `SourceUnavailable` for a function with no
    reachable source. The one shared spelling of a block that used to
    be copied at every sweep site."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return effective_facts(fn)
        except SourceUnavailable:
            return None
