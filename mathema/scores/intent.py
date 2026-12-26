# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Intent:
    The intent score of a codebase, read from its source text alone: for
    each function, the items that apply to it (its statement, its
    signature, the exceptions its own body raises, its tags), each with a
    credit between 0 and 1; the statements of its module, package and
    project; and one figure per function combining them. The codebase
    figure is the plain mean over every function.

Notes:
    The score checks that intent and a contract are written down. It does
    not read whether a statement is true or useful.

    Nothing here imports or runs the code being scored: every reading is
    over `ast` trees, docstrings and README text. The thresholds and the
    scope weight live in one `Settings` record, and every figure says
    whether it was computed under the defaults, and if not, which values
    differed.
"""
from __future__ import annotations

import ast
import dataclasses
import inspect
import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field

# --- settings -----------------------------------------------------------


@dataclass(frozen=True)
class Budget:
    """Intent:
        A statement's word budget: under `floor` words earns nothing;
        from `floor` credit rises linearly to full at `full_from` (no
        rise when the two are equal); full credit through `full_to`;
        then falling linearly to half at `half_by`, and half beyond.
    """
    floor: int
    full_from: int
    full_to: int
    half_by: int


@dataclass(frozen=True)
class Settings:
    """Intent:
        Every threshold and weight the score uses: the word budgets of a
        function's statement, of a module's or package's, and of a
        README's Intent block; `r`, the weight of a function's module
        statement relative to its own items taken together (its
        package's is `r` squared, its project's `r` cubed); and
        `ignore_tags`, words never read as tags.
    """
    function: Budget = Budget(floor=4, full_from=4, full_to=30, half_by=50)
    scope: Budget = Budget(floor=4, full_from=10, full_to=50, half_by=160)
    readme: Budget = Budget(floor=20, full_from=20, full_to=200,
                            half_by=400)
    r: float = 0.25
    ignore_tags: tuple[str, ...] = ()

    def weights(self) -> dict[str, float]:
        """Intent:
            The weight of each enclosing level's statement in a
            function's figure.
        """
        return {"module": self.r, "package": self.r ** 2,
                "project": self.r ** 3}

    def changes(self) -> dict[str, object] | None:
        """Intent:
            The values that differ from the defaults, keyed by plain
            name (`"function floor"`, `"module and package half by"`,
            `"scope weight"`, `"ignore tags"`), with the value used
            here; None when
            every value is the default.
        """
        base = Settings()
        out: dict[str, object] = {}
        for attr, label in _BUDGET_LABELS.items():
            mine, theirs = getattr(self, attr), getattr(base, attr)
            for f in dataclasses.fields(Budget):
                if getattr(mine, f.name) != getattr(theirs, f.name):
                    out[f"{label} {f.name.replace('_', ' ')}"] = getattr(
                        mine, f.name)
        if self.r != base.r:
            out["scope weight"] = self.r
        if tuple(self.ignore_tags) != base.ignore_tags:
            out["ignore tags"] = tuple(self.ignore_tags)
        return out or None

    def flag(self) -> str:
        """Intent:
            `"defaults"` when every value is the default, else
            `"changed"`.
        """
        return "changed" if self.changes() else "defaults"


_BUDGET_LABELS = {"function": "function", "scope": "module and package",
                  "readme": "readme"}

DEFAULTS = Settings()

#: the definition the score is computed under
DEFINITION = "intent@draft-1"  # :draft

# --- words and statements ----------------------------------------------

_TAG = re.compile(r"(?<![\w#/])#([A-Za-z][A-Za-z0-9_-]{1,40})\b")
# a link, with a fragment wrapped onto the following line
_LINK = re.compile(r"\S*://\S*(?:\n[ \t]*#\S*)?")
# inline code (`x` or ``x``) and a directive comment to the end of its line
_NOT_TAG = re.compile(r"``.*?``|`[^`\n]*`|#\s*[a-z]+:[^\n]*")
_ADORNMENT = re.compile(r"^\s*([=\-~^*+#\"'`:._<>!$%&,;?@\\|/])\1{2,}\s*$")
_SECTIONS = (
    "Args", "Arguments", "Parameters", "Params", "Other Parameters",
    "Keyword Args", "Keyword Arguments", "Returns", "Return", "Yields",
    "Yield", "Raises", "Raise", "Warns", "Warnings", "Warning", "Notes",
    "Note", "Examples", "Example", "Attributes", "Methods", "See Also",
    "Todo", "Intent", "Claims", "Concepts", "Tags", "References", "Refs",
    "Evidence", "Analysis", "Policy", "Types", "Domain")
_SECTION_HEADER = re.compile(
    r"^\s*(?:" + "|".join(re.escape(s) for s in _SECTIONS) + r")\s*:\s*$")
_README_HEADING = re.compile(r"^#{1,6}\s+(.*?)\s*#*\s*$")


def count_words(text: str) -> int:
    """Intent:
        The words in `text`: whitespace-separated tokens holding at
        least one letter or digit, leaving out inline `#tag`s and links
        (a token containing `://`).
    """
    n = 0
    for token in text.split():
        bare = token.lstrip("([{\"'")
        if bare.startswith("#") or "://" in token:
            continue
        if any(ch.isalnum() for ch in token):
            n += 1
    return n


@dataclass(frozen=True)
class Statement:
    """Intent:
        A statement of intent as read: its `text`, its word count, and
        its `source`, `"block"` for an Intent block (declared) or
        `"prose"` for an opening paragraph (inferred).
    """
    text: str
    words: int
    source: str

    @property
    def status(self) -> str:
        """Intent:
            `"declared"` for an Intent block, `"inferred"` for prose.
        """
        return "declared" if self.source == "block" else "inferred"


def _clean(doc: str | None) -> list[str]:
    if not doc or not doc.strip():
        return []
    return inspect.cleandoc(doc).splitlines()


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _block_lines(lines: list[str], header: str) -> list[str] | None:
    """Intent:
        The body of the first `<header>:` block in `lines`, or None when
        there is no such header line. An indented body runs until a line
        dedents below its first line; a body not indented past the
        header is one paragraph, ending at the first blank line.
    """
    target = header.lower() + ":"
    for i, line in enumerate(lines):
        if line.strip().lower() == target:
            head, start = _indent(line), i + 1
            break
    else:
        return None
    out: list[str] = []
    baseline = None
    for line in lines[start:]:
        if not line.strip():
            if baseline is not None and baseline <= head:
                break
            continue
        if baseline is None:
            baseline = _indent(line)
        elif _indent(line) < baseline:
            break
        out.append(line.strip())
    return out


def _is_numpy_header(lines: list[str], i: int) -> bool:
    return (i + 1 < len(lines) and bool(lines[i].strip())
            and not _ADORNMENT.match(lines[i])
            and bool(re.match(r"^\s*-{3,}\s*$", lines[i + 1])))


def _skip_title(lines: list[str], i: int) -> int:
    """Intent:
        The index past a reStructuredText title at `i` (title with an
        underline, or with an overline and underline), or `i` itself
        when there is none.
    """
    n = len(lines)
    if (i + 2 < n and _ADORNMENT.match(lines[i]) and lines[i + 1].strip()
            and _ADORNMENT.match(lines[i + 2])):
        return i + 3
    if (i + 1 < n and lines[i].strip() and not _ADORNMENT.match(lines[i])
            and _ADORNMENT.match(lines[i + 1])):
        return i + 2
    return i


def _opening_paragraph(lines: list[str]) -> str | None:
    """Intent:
        The first prose paragraph after any title, stopping at a blank
        line, a section header or a doctest prompt; None when the
        docstring opens with a section or holds only a title.
    """
    i = 0
    while i < len(lines) and not lines[i].strip():
        i += 1
    if i < len(lines) and lines[i].strip() in _SECTIONS:
        return None
    i = _skip_title(lines, i)
    while i < len(lines) and not lines[i].strip():
        i += 1
    out: list[str] = []
    while i < len(lines) and lines[i].strip():
        line = lines[i]
        if (_SECTION_HEADER.match(line) or _is_numpy_header(lines, i)
                or line.strip().startswith(">>>")):
            break
        out.append(line.strip())
        i += 1
    text = " ".join(out).strip()
    return text or None


def read_statement(doc: str | None, *,
                   block_only: bool = False) -> Statement | None:
    """Intent:
        The statement of intent in a docstring: its Intent block when it
        has a non-empty one, else (unless `block_only`) its opening
        prose paragraph; None when it states neither.
    """
    lines = _clean(doc)
    block = _block_lines(lines, "intent")
    if block:
        text = " ".join(block)
        return Statement(text, count_words(text), "block")
    if block_only:
        return None
    text = _opening_paragraph(lines)
    return Statement(text, count_words(text), "prose") if text else None


def read_readme_statement(text: str | None) -> Statement | None:
    """Intent:
        A README's statement of intent: its `Intent:` block, else the
        text under an `Intent` heading up to the next heading. Fenced
        code is left out. A README's other prose is never its statement.
    """
    if not text:
        return None
    lines, fenced = [], False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            fenced = not fenced
            continue
        if not fenced:
            lines.append(line)
    block = _block_lines(lines, "intent")
    if not block:
        block = None
        for i, line in enumerate(lines):
            m = _README_HEADING.match(line)
            if m and m.group(1).strip().lower() == "intent":
                block = []
                for rest in lines[i + 1:]:
                    if _README_HEADING.match(rest):
                        break
                    if rest.strip():
                        block.append(rest.strip())
                break
    if not block:
        return None
    joined = " ".join(block)
    return Statement(joined, count_words(joined), "block")


def budget_credit(words: int, budget: Budget) -> float:
    """Intent:
        The credit a statement of `words` words earns under `budget`.
    """
    if words < budget.floor:
        return 0.0
    if words < budget.full_from:
        return (words - budget.floor) / (budget.full_from - budget.floor)
    if words <= budget.full_to:
        return 1.0
    if words >= budget.half_by:
        return 0.5
    return 1.0 - 0.5 * (words - budget.full_to) / (budget.half_by
                                                    - budget.full_to)


# --- items ----------------------------------------------------------------


@dataclass(frozen=True)
class Item:
    """Intent:
        One item's reading: its `name`, whether it `applies`, its
        `credit` in [0, 1] (0 when it does not apply) and a short
        `reason`.
    """
    name: str
    applies: bool
    credit: float
    reason: str

    def as_dict(self) -> dict:
        """Intent:
            The item as plain data.
        """
        return {"item": self.name, "applies": self.applies,
                "credit": self.credit, "reason": self.reason}


def _statement_credit(st: Statement | None, budget: Budget,
                      missing: str) -> Item:
    if st is None:
        return Item("statement", True, 0.0, missing)
    credit = budget_credit(st.words, budget)
    where = "Intent block" if st.source == "block" else "opening paragraph"
    if st.words < budget.floor:
        why = f"under {budget.floor} words"
    elif credit == 1.0:
        why = "full credit"
    elif st.words < budget.full_from:
        why = f"rising to full at {budget.full_from} words"
    else:
        why = f"over {budget.full_to} words"
    return Item("statement", True, credit,
                f"{where}, {st.words} words, {why}")


def statement_item(doc: str | None, budget: Budget, *,
                   block_only: bool = False) -> Item:
    """Intent:
        The statement item of a docstring under `budget`. It always
        applies; a docstring that states nothing earns nothing.
    """
    return _statement_credit(read_statement(doc, block_only=block_only),
                             budget, "no statement")


_VAGUE = frozenset({"Any", "object"})
_BARE = frozenset({
    "dict", "list", "tuple", "set", "frozenset", "Dict", "List", "Tuple",
    "Set", "FrozenSet", "Sequence", "Mapping", "MutableMapping",
    "Iterable", "Iterator", "Callable", "Collection", "Generator", "type",
    "Type", "ndarray", "DataFrame", "Series"})


def _name_of(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def annotation_kind(node: ast.expr | None) -> str:
    """Intent:
        What one annotation says: `"missing"`; `"vague"` when it is
        `Any` or `object` itself; `"loose"` when `Any` or `object`
        appears inside it (`dict[str, Any]`); `"bare"` when it holds a
        container named without its element types (`dict`, `list`,
        `Callable` and the like); else `"specific"`. A string annotation
        is read as the expression it spells.
    """
    if node is None:
        return "missing"
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        try:
            node = ast.parse(node.value, mode="eval").body
        except SyntaxError:
            return "specific"
    if _name_of(node) in _VAGUE:
        return "vague"
    if any(_name_of(n) in _VAGUE for n in ast.walk(node)):
        return "loose"

    def bare(n: ast.AST) -> bool:
        if isinstance(n, ast.Subscript):
            return bare(n.slice)
        if _name_of(n) in _BARE:
            return True
        return any(bare(c) for c in ast.iter_child_nodes(n)
                   if not isinstance(c, ast.expr_context))

    return "bare" if bare(node) else "specific"


_SLOT_CREDIT = {"specific": 1.0, "bare": 0.5, "loose": 0.5}


def signature_item(node: ast.FunctionDef | ast.AsyncFunctionDef, *,
                   is_method: bool = False) -> Item:
    """Intent:
        The signature item: one slot per named parameter (a method's
        leading `self` or `cls` left out, `*args` and `**kwargs` left
        out) and one for the return (none for `__init__`). A specific
        annotation earns full credit on its slot; a bare container, or
        one with `Any` or `object` inside it, half; and a missing one,
        or `Any` or `object` itself, nothing. The credit is the mean
        over slots. It applies when there is a slot.
    """
    a = node.args
    params = a.posonlyargs + a.args + a.kwonlyargs
    if is_method and params and params[0].arg in ("self", "cls"):
        params = params[1:]
    kinds = [annotation_kind(p.annotation) for p in params]
    if node.name != "__init__":
        kinds.append(annotation_kind(node.returns))
    if not kinds:
        return Item("signature", False, 0.0, "no parameters or return")
    credit = sum(_SLOT_CREDIT.get(k, 0.0) for k in kinds) / len(kinds)
    counts = ", ".join(f"{kinds.count(k)} {k}"
                       for k in ("specific", "bare", "loose", "vague",
                                 "missing")
                       if kinds.count(k))
    return Item("signature", True, credit, f"{len(kinds)} slots: {counts}")


def _own_nodes(node: ast.AST) -> Iterator[ast.AST]:
    """Intent:
        Every node in a function's own body, not entering nested
        functions, lambdas or classes.
    """
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef,
                              ast.ClassDef, ast.Lambda)):
            continue
        yield child
        yield from _own_nodes(child)


def _reraises(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.Raise]:
    """Intent:
        The raises in a function's own body that raise the exception an
        enclosing `except ... as e` clause bound: the raised expression
        is `e`, or a call of a method of `e`.
    """
    out: list[ast.Raise] = []
    for h in _own_nodes(node):
        if not isinstance(h, ast.ExceptHandler) or not h.name:
            continue
        for stmt in h.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.ClassDef)):
                continue
            for n in (stmt, *_own_nodes(stmt)):
                if not isinstance(n, ast.Raise) or n.exc is None:
                    continue
                expr = n.exc
                if isinstance(expr, ast.Call) \
                        and isinstance(expr.func, ast.Attribute):
                    expr = expr.func.value
                if isinstance(expr, ast.Name) and expr.id == h.name:
                    out.append(n)
    return out


def raised_names(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    """Intent:
        The exception names a function's own body raises, in first-seen
        order: `raise ValueError(...)` and `raise mod.Error` give
        `ValueError` and `Error`. A bare `raise` and a raised expression
        that is not a name, attribute or call of one give nothing. Inside
        an `except ... as e` clause, `raise e`, `raise e from x` and
        `raise e.with_traceback(tb)` re-raise the caught exception, as a
        bare `raise` does, and give nothing.
    """
    reraised = _reraises(node)
    seen: list[str] = []
    for n in _own_nodes(node):
        if not isinstance(n, ast.Raise) or n.exc is None or n in reraised:
            continue
        expr = n.exc.func if isinstance(n.exc, ast.Call) else n.exc
        name = _name_of(expr)
        if name and name not in seen:
            seen.append(name)
    return seen


_SPHINX_RAISES = re.compile(r"^\s*:raises?\s+([^:]+):")


def raises_text(doc: str | None) -> str:
    """Intent:
        The text of a docstring's structured raises: a `Raises:` block,
        a numpydoc `Raises` section underlined with dashes, and the
        names in Sphinx `:raises X:` or `:raise X, Y:` fields. Empty when
        there is none of these.
    """
    lines = _clean(doc)
    parts = list(_block_lines(lines, "raises") or [])
    for i, line in enumerate(lines):
        if line.strip() == "Raises" and _is_numpy_header(lines, i):
            j = i + 2
            while j < len(lines) and not _is_numpy_header(lines, j):
                parts.append(lines[j].strip())
                j += 1
    for line in lines:
        m = _SPHINX_RAISES.match(line)
        if m:
            parts.append(m.group(1).strip())
    return "\n".join(parts)


def raises_item(node: ast.FunctionDef | ast.AsyncFunctionDef) -> Item:
    """Intent:
        The raises item: it applies when the function's own body raises
        a named exception, and its credit is the share of those names
        that appear in the docstring's structured raises (`raises_text`).
        Prose elsewhere in the docstring earns nothing.
    """
    names = raised_names(node)
    if not names:
        return Item("raises", False, 0.0, "the body raises nothing named")
    block = raises_text(ast.get_docstring(node))
    stated = [n for n in names if re.search(rf"\b{re.escape(n)}\b", block)]
    missing = [n for n in names if n not in stated]
    reason = f"{len(stated)} of {len(names)} raised names stated as raises"
    if missing:
        reason += ", missing " + ", ".join(missing)
    return Item("raises", True, len(stated) / len(names), reason)


def read_tags(doc: str | None,
              ignore: Iterable[str] = ()) -> tuple[str, ...]:
    """Intent:
        The tags a docstring carries, lowercased, in first-seen order:
        the entries of a `Tags:` block or one-line `Tags: a, b`, and
        every inline `#tag`, leaving out any word in `ignore`. Not a
        tag by its shape: a `#` inside inline code, in a directive
        comment (`#doctest: +SKIP`, `# noqa: E501`), inside a link, or
        opening a link's fragment wrapped onto the next line.
    """
    lines = _clean(doc)
    found: list[str] = []
    block = _block_lines(lines, "tags")
    if block is None:
        m = re.search(r"^\s*Tags:\s*(\S.*)$", "\n".join(lines), re.M)
        block = [m.group(1)] if m else []
    for line in block:
        found += [t.lstrip("#") for t in re.split(r"[,\s]+", line) if t]
    text = _LINK.sub(" ", "\n".join(lines))
    text = _NOT_TAG.sub(" ", text)
    found += _TAG.findall(text)
    skip = {t.lower().lstrip("#") for t in ignore}
    out: list[str] = []
    for tag in (t.lower() for t in found):
        if tag and tag not in out and tag not in skip:
            out.append(tag)
    return tuple(out)


def tag_ids(markdown: str) -> frozenset[str]:
    """Intent:
        The tag ids a tag source document defines: the first word of
        each Markdown heading, lowercased and stripped of trailing
        punctuation, and any inline `#tag` in a heading.
    """
    ids: set[str] = set()
    fenced = False
    for line in markdown.splitlines():
        if line.strip().startswith("```"):
            fenced = not fenced
            continue
        m = None if fenced else _README_HEADING.match(line)
        if not m or not m.group(1).strip():
            continue
        title = m.group(1)
        ids.add(title.split()[0].rstrip(":.,;").lstrip("#").lower())
        ids.update(t.lower() for t in _TAG.findall(title))
    ids.discard("")
    return frozenset(ids)


def tags_item(doc: str | None, known_tags: frozenset[str],
              ignore: Iterable[str] = ()) -> Item:
    """Intent:
        The tags item: it applies only when the docstring carries tags
        (words in `ignore` left out), and its credit is the share of
        them found in `known_tags`.
    """
    tags = read_tags(doc, ignore)
    if not tags:
        return Item("tags", False, 0.0, "no tags")
    unresolved = [t for t in tags if t not in known_tags]
    reason = f"{len(tags) - len(unresolved)} of {len(tags)} tags resolve"
    if unresolved:
        reason += ", unresolved " + ", ".join(unresolved)
    return Item("tags", True, (len(tags) - len(unresolved)) / len(tags),
                reason)


def _mean_applying(items: Iterable[Item]) -> float | None:
    credits = [i.credit for i in items if i.applies]
    return sum(credits) / len(credits) if credits else None


# --- scopes ---------------------------------------------------------------


@dataclass(frozen=True)
class Scope:
    """Intent:
        A module, package or project scored as its own statement: its
        `level`, dotted `name`, `items` (statement, and tags when its
        text carries any), `figure` (the mean of the items that apply)
        and `status` (`"declared"`, `"inferred"` or None).
    """
    level: str
    name: str
    items: tuple[Item, ...]
    figure: float | None
    status: str | None

    def as_dict(self) -> dict:
        """Intent:
            The scope as plain data.
        """
        return {"level": self.level, "name": self.name,
                "figure": self.figure, "status": self.status,
                "items": [i.as_dict() for i in self.items]}


def _scope(level: str, name: str, st: Statement | None, budget: Budget,
           doc: str | None, known_tags: frozenset[str],
           ignore: Iterable[str] = ()) -> Scope:
    items = (_statement_credit(st, budget, "no statement"),
             tags_item(doc, known_tags, ignore))
    return Scope(level, name, items, _mean_applying(items),
                 st.status if st else None)


def module_scope(doc: str | None, name: str,
                 known_tags: frozenset[str] = frozenset(),
                 settings: Settings = DEFAULTS) -> Scope:
    """Intent:
        A module scored from its docstring, under the scope budget.
    """
    return _scope("module", name, read_statement(doc), settings.scope, doc,
                  known_tags, settings.ignore_tags)


def package_scope(init_doc: str | None, readme: str | None, name: str,
                  known_tags: frozenset[str] = frozenset(),
                  settings: Settings = DEFAULTS) -> Scope:
    """Intent:
        A package scored from its `__init__.py` docstring under the scope
        budget, else from the Intent block of the README in its
        directory under the README budget.
    """
    st = read_statement(init_doc)
    if st is not None:
        return _scope("package", name, st, settings.scope, init_doc,
                      known_tags, settings.ignore_tags)
    return _scope("package", name, read_readme_statement(readme),
                  settings.readme, init_doc, known_tags, settings.ignore_tags)


def project_scope(readme: str | None, name: str = "project",
                  known_tags: frozenset[str] = frozenset(),
                  settings: Settings = DEFAULTS) -> Scope:
    """Intent:
        A project scored from the Intent block of its README, under the
        README budget.
    """
    return _scope("project", name, read_readme_statement(readme),
                  settings.readme, None, known_tags)


# --- functions ------------------------------------------------------------


@dataclass(frozen=True)
class FunctionProfile:
    """Intent:
        One function's intent reading: where it is, its `items`, `own`
        (the mean of its items that apply), the enclosing `scopes`, its
        `figure` (own items and scope statements combined), its
        statement `status` (`"declared"`, `"inferred"` or None), its
        `acceptance` status (`"documented"`, `"lapsed"` or None, as
        given), `settings` (`"defaults"` or `"changed"`) and, when
        changed, the `changes` from the defaults, and the scope
        `weights` used. Neither status moves a figure.
    """
    module: str
    qualname: str
    line: int
    items: tuple[Item, ...]
    own: float | None
    status: str | None
    acceptance: str | None
    settings: str
    changes: dict[str, object] | None = None
    weights: dict[str, float] = field(default_factory=DEFAULTS.weights)
    scopes: tuple[Scope, ...] = ()
    figure: float | None = None

    def as_dict(self) -> dict:
        """Intent:
            The profile as plain data, each scope with its weight.
        """
        weights = self.weights
        out = {
            "function": f"{self.module}.{self.qualname}",
            "module": self.module, "qualname": self.qualname,
            "line": self.line,
            "items": [i.as_dict() for i in self.items],
            "own": self.own, "figure": self.figure,
            "status": self.status, "acceptance": self.acceptance,
            "scopes": [{"level": s.level, "name": s.name,
                        "figure": s.figure, "status": s.status,
                        "weight": weights[s.level]} for s in self.scopes],
            "settings": self.settings,
        }
        if self.changes:
            out["changes"] = dict(self.changes)
        return out


def score_function(node: ast.FunctionDef | ast.AsyncFunctionDef, *,
                   module: str, qualname: str, is_method: bool = False,
                   known_tags: frozenset[str] = frozenset(),
                   acceptance: str | None = None,
                   settings: Settings = DEFAULTS) -> FunctionProfile:
    """Intent:
        A function's own items and statuses, with no scopes attached.
    """
    doc = ast.get_docstring(node)
    st = read_statement(doc)
    items = (_statement_credit(st, settings.function, "no statement"),
             signature_item(node, is_method=is_method),
             raises_item(node),
             tags_item(doc, known_tags, settings.ignore_tags))
    return FunctionProfile(module, qualname, node.lineno, items,
                           _mean_applying(items),
                           st.status if st else None, acceptance,
                           settings.flag(), settings.changes(),
                           settings.weights())


def combine(own_items: Iterable[Item], scopes: Iterable[Scope],
            settings: Settings = DEFAULTS) -> float | None:
    """Intent:
        A function's figure. Its own part is the mean of its own items
        that apply, counted once at weight 1. Each enclosing scope then
        adds its figure at its level's weight: the module's at 1/4, the
        package's at 1/16 and the project's at 1/64 by default. A level
        that does not exist is left out of both the sum and the total
        weight. None when no own item applies.

        For example, a function whose own items average 0.8, in a
        module whose statement earns 0.4, with no package and no
        README: (0.8 + 0.4/4) / (1 + 1/4) = 0.72.
    """
    credits = [i.credit for i in own_items if i.applies]
    if not credits:
        return None
    weights = settings.weights()
    num, den = sum(credits) / len(credits), 1.0
    for s in scopes:
        num += weights[s.level] * (s.figure or 0.0)
        den += weights[s.level]
    return num / den


def functions_in(tree: ast.Module) -> Iterator[
        tuple[str, ast.FunctionDef | ast.AsyncFunctionDef, bool]]:
    """Intent:
        Every function a module defines at its top level or in a class
        body, as `(qualname, node, is_method)`, looking inside `if`,
        `try` and `with` blocks but never inside a function body.
    """
    def walk(body: list[ast.stmt], prefix: str, in_class: bool):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                yield prefix + node.name, node, in_class
            elif isinstance(node, ast.ClassDef):
                yield from walk(node.body, f"{prefix}{node.name}.", True)
            else:
                for attr in ("body", "orelse", "finalbody", "handlers"):
                    inner = getattr(node, attr, None)
                    if isinstance(inner, list):
                        stmts = [s for s in inner if isinstance(s, ast.stmt)]
                        stmts += [s for h in inner
                                  if isinstance(h, ast.ExceptHandler)
                                  for s in h.body]
                        yield from walk(stmts, prefix, in_class)
    yield from walk(tree.body, "", False)


# --- the codebase ---------------------------------------------------------


@dataclass(frozen=True)
class Codebase:
    """Intent:
        A codebase's intent reading: every function's profile, every
        scope, the codebase `figure` (the plain mean of the function
        figures, None with no functions), `settings` (`"defaults"` or
        `"changed"`), the `changes` from the defaults when changed, and
        the paths that did not parse.
    """
    functions: tuple[FunctionProfile, ...]
    scopes: tuple[Scope, ...]
    figure: float | None
    settings: str
    changes: dict[str, object] | None = None
    unparsed: tuple[str, ...] = field(default=())


def _module_name(path: str) -> tuple[str, str]:
    """Intent:
        A source path's dotted module name and the dotted name of the
        package holding it (empty for a top-level module).
    """
    parts = path[:-3].split("/") if path.endswith(".py") else path.split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
        return ".".join(parts), ".".join(parts[:-1])
    return ".".join(parts), ".".join(parts[:-1])


def score_codebase(files: Mapping[str, str], *, readme: str | None = None,
                   package_readmes: Mapping[str, str] | None = None,
                   tag_sources: Iterable[str] = (),
                   acceptance: Mapping[str, str] | None = None,
                   settings: Settings = DEFAULTS) -> Codebase:
    """Intent:
        Score every function in `files` (relative `/`-separated path to
        source text). A module's package is the directory holding it,
        read from that directory's `__init__.py` or from its entry in
        `package_readmes` (keyed by dotted package name); the project
        level exists when `readme` is given. Tags resolve against the
        ids defined in `tag_sources`; `acceptance` maps a dotted
        function name to its acceptance status.
    """
    package_readmes = package_readmes or {}
    acceptance = acceptance or {}
    known = frozenset().union(*(tag_ids(t) for t in tag_sources))
    project = (project_scope(readme, "project", known, settings)
               if readme is not None else None)
    packages: dict[str, Scope] = {}
    scopes: list[Scope] = [project] if project else []
    profiles: list[FunctionProfile] = []
    unparsed: list[str] = []

    def package(name: str) -> Scope:
        if name not in packages:
            init = files.get(name.replace(".", "/") + "/__init__.py")
            init_doc = None
            if init is not None:
                try:
                    init_doc = ast.get_docstring(ast.parse(init))
                except SyntaxError:
                    init_doc = None
            packages[name] = package_scope(init_doc,
                                           package_readmes.get(name),
                                           name, known, settings)
            scopes.append(packages[name])
        return packages[name]

    for path in sorted(files):
        try:
            tree = ast.parse(files[path])
        except (SyntaxError, ValueError):
            unparsed.append(path)
            continue
        mod_name, pkg_name = _module_name(path)
        module = module_scope(ast.get_docstring(tree), mod_name, known,
                              settings)
        scopes.append(module)
        enclosing = [module]
        if pkg_name:
            enclosing.append(package(pkg_name))
        if project is not None:
            enclosing.append(project)
        for qualname, node, is_method in functions_in(tree):
            prof = score_function(
                node, module=mod_name, qualname=qualname,
                is_method=is_method, known_tags=known,
                acceptance=acceptance.get(f"{mod_name}.{qualname}"),
                settings=settings)
            profiles.append(dataclasses.replace(
                prof, scopes=tuple(enclosing),
                figure=combine(prof.items, enclosing, settings)))
    figures = [p.figure for p in profiles if p.figure is not None]
    return Codebase(tuple(profiles), tuple(scopes),
                    sum(figures) / len(figures) if figures else None,
                    settings.flag(), settings.changes(), tuple(unparsed))


def item_breakdown(profiles: Iterable[FunctionProfile]) -> dict[str, dict]:
    """Intent:
        For each item, how many functions it applies to and its mean
        credit over them (None when it applies to none).
    """
    out: dict[str, list[float]] = {}
    for p in profiles:
        for item in p.items:
            got = out.setdefault(item.name, [])
            if item.applies:
                got.append(item.credit)
    return {name: {"applies": len(c),
                   "mean": sum(c) / len(c) if c else None}
            for name, c in out.items()}
