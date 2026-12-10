# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""The records the bits measure of clarity is computed over.

A `Question` has a finite answer set. A `Group` is one question, or
several counted jointly, with the tuples of answers that can occur
together (`allowed`); an answer of a group is one such tuple, holding
one answer per question in `question_ids` order. A `Gate` names the
child groups posed under each answer of a parent group. An `Evidence`
item is a likelihood over a group's allowed tuples. A `Region` is a
share of the input domain over which per-region questions are posed
once each. `Rules` holds the parameters of the measure. `Figure` is a
pair of bit counts, posed and open, with settled as their difference.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

Answer = tuple[str, ...]
"""One allowed tuple of a group: one answer per question, in order."""

PROOF = "proof"
WITNESS = "witness"
POLICY_RUN = "policy_run"
POINTS = "points"
DRAWS = "draws"
DECLARATION = "declaration"
GUARD = "guard"

EVIDENCE_KINDS = (PROOF, WITNESS, POLICY_RUN, POINTS, DRAWS, DECLARATION,
                  GUARD)
"""The kinds of evidence, one per row of the likelihood table."""

REMAINDER = "remainder"
"""The id of the region holding what the enumeration of paths leaves
undecided."""


@dataclass(frozen=True)
class Question:
    """A question posed about a function, with its finite answer set.

    `aspect` names the aspect the question belongs to, and `scope`
    whether it is posed once for the function or once per region.
    """

    id: str
    aspect: str
    scope: str
    answers: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.answers:
            raise ValueError(f"question {self.id!r} has no answers")
        if len(set(self.answers)) != len(self.answers):
            raise ValueError(f"question {self.id!r} repeats an answer")


@dataclass(frozen=True)
class Group:
    """One question or several counted jointly.

    `allowed` lists the answer tuples that can occur together, each of
    length `len(question_ids)`. The prior is uniform on `allowed`, and
    every likelihood over the group is a tuple aligned with it.
    """

    id: str
    question_ids: tuple[str, ...]
    allowed: tuple[Answer, ...]

    def __post_init__(self) -> None:
        if not self.allowed:
            raise ValueError(f"group {self.id!r} allows no answer")
        if len(set(self.allowed)) != len(self.allowed):
            raise ValueError(f"group {self.id!r} repeats an allowed tuple")
        width = len(self.question_ids)
        for answer in self.allowed:
            if len(answer) != width:
                raise ValueError(
                    f"group {self.id!r}: {answer!r} does not have one "
                    f"answer per question ({width})")

    @property
    def size(self) -> int:
        """The number of allowed tuples, |A(G)|."""
        return len(self.allowed)

    def index(self, answer: Answer) -> int:
        """The position of `answer` in `allowed`."""
        try:
            return self.allowed.index(answer)
        except ValueError:
            raise ValueError(
                f"{answer!r} is not an allowed answer of group "
                f"{self.id!r}") from None


def single(question: Question, group_id: str | None = None) -> Group:
    """The group holding one question alone, its answers as 1-tuples."""
    return Group(id=question.id if group_id is None else group_id,
                 question_ids=(question.id,),
                 allowed=tuple((a,) for a in question.answers))


@dataclass(frozen=True)
class Gate:
    """The child groups posed under each answer of a parent group.

    `children_by_answer` pairs a parent answer with the ids of the
    groups posed only under it; an answer that is not listed poses no
    child. `Gate.of` builds one from a mapping.
    """

    parent: str
    children_by_answer: tuple[tuple[Answer, tuple[str, ...]], ...]

    def __post_init__(self) -> None:
        pairs = tuple((tuple(a), tuple(ids))
                      for a, ids in self.children_by_answer)
        if len({a for a, _ in pairs}) != len(pairs):
            raise ValueError(f"gate on {self.parent!r} repeats an answer")
        object.__setattr__(self, "children_by_answer", pairs)

    @classmethod
    def of(cls, parent: str,
           children: Mapping[Answer, tuple[str, ...]]) -> Gate:
        """The gate on `parent` with `children` in mapping order."""
        return cls(parent, tuple(children.items()))

    def children(self, answer: Answer) -> tuple[str, ...]:
        """The ids of the groups posed under `answer`, empty if none."""
        for a, ids in self.children_by_answer:
            if a == answer:
                return ids
        return ()


@dataclass(frozen=True)
class Evidence:
    """One piece of evidence about one group.

    `likelihood` is aligned with the group's `allowed`. For every kind
    except `draws` it is L(a) itself. For `draws` it is the indicator
    of the property drawn for (1 where the property holds under the
    answer, 0 where it fails), `n` is the number of draws, all passing,
    and `property_id` names the property; draws with the same group,
    property and region are pooled into one count before use.

    `region` is the id of the region the evidence is located in, or
    None for evidence over the whole domain. `source` says where the
    evidence came from.
    """

    group_id: str
    kind: str
    likelihood: tuple[float, ...]
    n: int = 0
    region: str | None = None
    source: str = ""
    property_id: str = ""

    def __post_init__(self) -> None:
        if self.kind not in EVIDENCE_KINDS:
            raise ValueError(f"unknown evidence kind {self.kind!r}")
        object.__setattr__(self, "likelihood",
                           tuple(float(v) for v in self.likelihood))
        if self.n < 0:
            raise ValueError("a count of draws is never negative")
        if self.kind == DRAWS and any(v not in (0.0, 1.0)
                                      for v in self.likelihood):
            raise ValueError("draws carry the 0/1 indicator of their "
                             "property")


@dataclass(frozen=True)
class Region:
    """A share of the input domain.

    `weight` is mu(r) / mu(D), `weight_error` the error of that share
    where it is estimated, and `cause` what bounds the region (the path
    condition, or why the remainder could not be enumerated).
    """

    id: str
    weight: float
    weight_error: float = 0.0
    cause: str = ""

    def __post_init__(self) -> None:
        if not 0.0 <= self.weight <= 1.0:
            raise ValueError(f"region {self.id!r} weight {self.weight} "
                             f"is outside [0, 1]")
        if self.weight_error < 0.0:
            raise ValueError(f"region {self.id!r} has a negative error")


INTEGER_MEASURES = ("magnitude_bands", "int64_count")
"""The measures an integer parameter's share of the domain can take."""


@dataclass(frozen=True)
class Rules:
    """The parameters of the measure.

    `r_declared` is the posterior an unchecked declaration gives the
    answer it names, from a uniform prior. `draws_many_answers` applies
    the draws likelihood to groups of more than two answers; when
    False, draws leave such a group unchanged. `likenesses` is the
    closed answer set of the likeness question: mathema's grouping of
    values.

    `integer_measure` is the measure on an integer parameter, one of
    `INTEGER_MEASURES`. Under "magnitude_bands" the integers fall into
    127 equally likely cells: zero, and for each sign each band
    [2^k, 2^(k+1)), k = 0..62; within a band the integers are equally
    likely. Under "int64_count" each int64 value counts once.
    """

    r_declared: float = 0.5
    draws_many_answers: bool = True
    likenesses: tuple[str, ...] = ("number", "flag", "text", "sequence",
                                   "mapping", "other")
    integer_measure: str = "magnitude_bands"

    def __post_init__(self) -> None:
        if not 0.0 < self.r_declared < 1.0:
            raise ValueError("r_declared lies strictly between 0 and 1")
        if self.integer_measure not in INTEGER_MEASURES:
            raise ValueError(f"integer_measure is one of {INTEGER_MEASURES}")


@dataclass(frozen=True)
class Figure:
    """Bits posed and bits left open; settled is posed minus open."""

    posed: float
    open: float

    @property
    def settled(self) -> float:
        """The bits the evidence has settled, posed - open."""
        return self.posed - self.open

    def __add__(self, other: Figure) -> Figure:
        return Figure(self.posed + other.posed, self.open + other.open)

    def scaled(self, weight: float) -> Figure:
        """Both counts multiplied by `weight`."""
        return Figure(weight * self.posed, weight * self.open)


ZERO = Figure(0.0, 0.0)
"""The figure of nothing posed."""
