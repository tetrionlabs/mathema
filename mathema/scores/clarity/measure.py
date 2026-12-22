# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Bits posed, open and settled for a group of questions.

A group G with allowed set A(G) poses log2 |A(G)| bits under a uniform
prior. Each piece of evidence is a likelihood L(a) over A(G), the items
are taken as independent given the answer, and the state of knowledge
is the posterior

    P(a | E) = prod_i L_i(a) / Z.

The bits left open are the Shannon entropy of the posterior, and the
bits settled are posed minus open. Since H <= log2 |A|, settled is
never negative; it is not monotone in the evidence, because
conditioning lowers entropy on average but not for every outcome.

Draws are the one kind of evidence that is not used item by item: all
draws for one property over one region are pooled into a single count
n first. If the property fails under an answer, its failure rate t is
unknown and uniform on (0, 1), and n passing draws have probability
integral_0^1 (1 - t)^n dt = 1/(n + 1); under an answer where it holds
they have probability 1.

A question posed only under some answer k of a parent K (a gate) is
weighted by the posterior P(k | E), in both posed and open:

    posed = log2 |A(K)| + sum_k P(k | E) * posed(C_k)
    open  = H(P(K | E)) + sum_k P(k | E) * open(C_k)

which is the chain rule H(K, Q) = H(K) + sum_k P(k) H(Q | K = k).
Questions posed once per region are weighted by the region's share of
the domain, w_r = mu(r) / mu(D), with the remainder region taking what
the enumerated regions leave so that the weights sum to 1.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import combinations

from mathema.scores.clarity.types import (
    DRAWS, REMAINDER, ZERO, Answer, Evidence, Figure, Gate,
    Group, Question, Region, Rules,
)

WEIGHT_TOLERANCE = 1e-9
"""How far a sum of region weights may sit from 1 in floating point."""


class ContradictoryEvidence(ValueError):
    """The evidence gives every allowed answer likelihood zero."""


# Entropy


def entropy_bits(p: Sequence[float]) -> float:
    """Shannon entropy in bits, -sum p_i log2 p_i, with 0 log 0 = 0.

    Raises ValueError for an entry outside [0, 1], nan included.
    """
    for x in p:
        if not 0.0 <= x <= 1.0:
            raise ValueError(f"{x} is not a probability")
    return -math.fsum(x * math.log2(x) for x in p if x > 0.0)


def binary_entropy_bits(p: float) -> float:
    """Hb(p), the entropy in bits of a two-answer distribution (p, 1 - p)."""
    return entropy_bits((p, 1.0 - p))


def posed_bits(group: Group) -> float:
    """posed(G) = log2 |A(G)|."""
    return math.log2(group.size)


# Closed forms


def draws_factor(n: int) -> float:
    """The probability of n passing draws when the property fails at an
    unknown rate uniform on (0, 1): 1 / (n + 1)."""
    if n < 0:
        raise ValueError("a count of draws is never negative")
    return 1.0 / (n + 1)


def declared_factor(k: int, r: float = 0.5) -> float:
    """The ratio of the likelihood an unchecked declaration gives every
    answer it does not name to the one it names, (1 - r) / (r (k - 1)).

    From a uniform prior over k answers it leaves posterior r on the
    named answer and (1 - r) / (k - 1) on each other. With one answer
    there is nothing to declare and the factor is 1.
    """
    if k < 1:
        raise ValueError("a question has at least one answer")
    if not 0.0 < r < 1.0:
        raise ValueError("r lies strictly between 0 and 1")
    if k == 1:
        return 1.0
    return (1.0 - r) / (r * (k - 1))


def _on_and_off(k: int, r: float) -> tuple[float, float]:
    off = declared_factor(k, r)
    return (1.0, off) if off <= 1.0 else (1.0 / off, 1.0)


def holds_after_draws(n: int, prior_holds: float = 0.5) -> float:
    """P(holds | n passing draws) with prior mass p on "holds":
    p(n + 1) / (p(n + 1) + 1 - p); (n + 1) / (n + 2) at p = 1/2."""
    if not 0.0 <= prior_holds <= 1.0:
        raise ValueError("a prior mass lies in [0, 1]")
    if n < 0:
        raise ValueError("a count of draws is never negative")
    held = prior_holds * (n + 1)
    return held / (held + 1.0 - prior_holds)


# Likelihoods, one per kind of evidence


def _members(group: Group, answers: Iterable[Answer]) -> frozenset[int]:
    return frozenset(group.index(tuple(a)) for a in answers)


def proof_likelihood(group: Group, inside: Iterable[Answer]) -> tuple[float, ...]:
    """A proof that the answer lies in S: 1 on S, 0 off S."""
    on = _members(group, inside)
    return tuple(1.0 if i in on else 0.0 for i in range(group.size))


def guard_likelihood(group: Group, inside: Iterable[Answer]) -> tuple[float, ...]:
    """A guard, an enforced domain or an exhaustive run over a finite
    domain showing the answer lies in S: the same as a proof."""
    return proof_likelihood(group, inside)


def witness_likelihood(group: Group,
                       contradicted: Iterable[Answer]) -> tuple[float, ...]:
    """A counterexample or located witness: 0 on every answer it
    contradicts, 1 elsewhere."""
    off = _members(group, contradicted)
    return tuple(0.0 if i in off else 1.0 for i in range(group.size))


def policy_run_likelihood(group: Group,
                          left: Iterable[Answer]) -> tuple[float, ...]:
    """A counterfactual policy run: 1 on the answers it leaves, 0 on
    the answers it rules out."""
    return proof_likelihood(group, left)


def points_likelihood(group: Group,
                      contradicted: Iterable[Answer]) -> tuple[float, ...]:
    """Hand-picked points: exclusion only, 0 on the answers the points
    contradict and 1 elsewhere. Points never count as draws."""
    return witness_likelihood(group, contradicted)


def draws_likelihood(group: Group, holds: Iterable[Answer], n: int,
                     rules: Rules = Rules()) -> tuple[float, ...]:
    """n independent draws, all passing a property T: 1 on the answers
    under which T holds, 1 / (n + 1) on those under which it fails.

    On a group of more than two answers this applies only when
    `rules.draws_many_answers` is set; otherwise every answer gets 1.
    """
    if group.size > 2 and not rules.draws_many_answers:
        return (1.0,) * group.size
    on = _members(group, holds)
    fail = draws_factor(n)
    return tuple(1.0 if i in on else fail for i in range(group.size))


def declaration_likelihood(group: Group, declared: Answer | str,
                           rules: Rules = Rules(),
                           question: Question | None = None
                           ) -> tuple[float, ...]:
    """An unchecked declaration naming answer d of one question: 1 on
    every tuple whose answer to that question is d, and
    c = (1 - r) / (r (k - 1)) on every other tuple, with r =
    `rules.r_declared` and k the number of that question's answers
    occurring in the group's allowed tuples. When c > 1 (r < 1 / k) the
    pair is rescaled to 1 / c on d and 1 elsewhere.

    On a group of one question, `declared` is its answer tuple and the
    question may be left out. In a joint group, `question` names the
    question declared about and `declared` is that question's answer.

    When the allowed tuples are spread evenly across the question's
    answers (each occurs in |A| / k tuples), the question's marginal
    posterior on d from the uniform prior is r. When they are not, d
    has prior marginal m_d = (tuples holding d) / |A| and the posterior
    marginal on d is m_d / (m_d + (1 - m_d) c), with c the factor off d:
    above r when d occurs in more than its even share, below r when in
    fewer. Every entry lies in [0, 1].
    """
    if question is None:
        if len(group.question_ids) != 1:
            raise ValueError(f"group {group.id!r} is joint: name the "
                             f"question the declaration is about")
        d = group.index(tuple(declared))
        on, off = _on_and_off(group.size, rules.r_declared)
        return tuple(on if i == d else off for i in range(group.size))
    if question.id not in group.question_ids:
        raise ValueError(f"question {question.id!r} is not in group "
                         f"{group.id!r}")
    at = group.question_ids.index(question.id)
    present = {a[at] for a in group.allowed}
    if declared not in present:
        raise ValueError(f"{declared!r} is not an allowed answer of "
                         f"question {question.id!r} in group {group.id!r}")
    on, off = _on_and_off(len(present), rules.r_declared)
    return tuple(on if a[at] == declared else off for a in group.allowed)


def draws_indicator(group: Group, holds: Iterable[Answer]) -> tuple[float, ...]:
    """The 0/1 indicator of the answers under which a drawn property
    holds, the `likelihood` an `Evidence` of kind draws carries."""
    return proof_likelihood(group, holds)


# Posterior


def pool_draws(evidence: Iterable[Evidence],
               per_region: bool = False) -> tuple[Evidence, ...]:
    """The evidence with all draws for one group and property merged
    into one item whose n is the sum of theirs.

    For a whole-function group (`per_region` False) draws pool across
    regions and the pooled item has region None; for a group posed once
    per region they pool per region. Other items are kept as they are,
    in order; a pooled item takes the place of the first draw it
    absorbs."""
    out: list[Evidence] = []
    at: dict[tuple[str, str, str | None], int] = {}
    for item in evidence:
        if item.kind != DRAWS:
            out.append(item)
            continue
        region = item.region if per_region else None
        key = (item.group_id, item.property_id, region)
        if key not in at:
            at[key] = len(out)
            out.append(Evidence(
                group_id=item.group_id, kind=DRAWS,
                likelihood=item.likelihood, n=item.n, region=region,
                source=item.source, property_id=item.property_id))
            continue
        first = out[at[key]]
        if first.likelihood != item.likelihood:
            raise ValueError(
                f"draws for property {item.property_id!r} on group "
                f"{item.group_id!r} disagree on where it holds")
        out[at[key]] = Evidence(
            group_id=first.group_id, kind=DRAWS,
            likelihood=first.likelihood, n=first.n + item.n,
            region=first.region, source=first.source,
            property_id=first.property_id)
    return tuple(out)


def likelihood_of(group: Group, item: Evidence,
                  rules: Rules = Rules()) -> tuple[float, ...]:
    """The likelihood one item contributes to the posterior of `group`.

    Draws turn their indicator and pooled count into the draws
    likelihood; every other kind contributes its likelihood as stored.
    Only ratios between entries matter, so a likelihood may exceed 1
    (a declaration's does).
    """
    if len(item.likelihood) != group.size:
        raise ValueError(
            f"evidence for {group.id!r} has {len(item.likelihood)} "
            f"entries for {group.size} answers")
    if item.kind == DRAWS:
        holds = [a for a, v in zip(group.allowed, item.likelihood) if v]
        return draws_likelihood(group, holds, item.n, rules)
    for v in item.likelihood:
        if not (v >= 0.0 and math.isfinite(v)):
            raise ValueError(f"likelihood entry {v} is not a finite "
                             f"non-negative number")
    return item.likelihood


def posterior(group: Group, evidence: Iterable[Evidence],
              rules: Rules = Rules(),
              per_region: bool = False) -> tuple[float, ...]:
    """P(a | E) over `group.allowed`: the uniform prior times the
    product of the likelihoods of the items about this group, with
    draws pooled first (across regions, or per region when
    `per_region`), normalised to sum to 1.

    Items about other groups are ignored. Raises ContradictoryEvidence
    when the product is zero on every answer.
    """
    weight = [1.0] * group.size
    mine = [e for e in evidence if e.group_id == group.id]
    for item in pool_draws(mine, per_region):
        for i, v in enumerate(likelihood_of(group, item, rules)):
            weight[i] *= v
    z = math.fsum(weight)
    if z <= 0.0:
        raise ContradictoryEvidence(
            f"the evidence on {group.id!r} rules out every answer")
    return tuple(w / z for w in weight)


def open_bits(group: Group, evidence: Iterable[Evidence],
              rules: Rules = Rules(), per_region: bool = False) -> float:
    """open(G) = H(P(. | E)) in bits."""
    return entropy_bits(posterior(group, evidence, rules, per_region))


def settled_bits(group: Group, evidence: Iterable[Evidence],
                 rules: Rules = Rules(), per_region: bool = False) -> float:
    """settled(G) = posed(G) - open(G), in bits."""
    return posed_bits(group) - open_bits(group, evidence, rules,
                                         per_region)


def group_figure(group: Group, evidence: Iterable[Evidence],
                 rules: Rules = Rules(), per_region: bool = False) -> Figure:
    """Posed and open bits of one group under the evidence."""
    return Figure(posed_bits(group),
                  open_bits(group, evidence, rules, per_region))


def total(figures: Iterable[Figure]) -> Figure:
    """The sum of the figures, posed and open separately."""
    out = ZERO
    for f in figures:
        out = out + f
    return out


def pooled_clarity(figures: Iterable[Figure]) -> float | None:
    """sum settled / sum posed over the figures, pooled bits; None when
    nothing is posed. A figure with nothing posed adds nothing."""
    whole = total(figures)
    if whole.posed <= 0.0:
        return None
    return whole.settled / whole.posed


# Gated questions


def weighted_children(weights: Sequence[float],
                      children: Sequence[Figure]) -> Figure:
    """sum_k w_k * figure(C_k), with no term for any parent.

    Each weight is >= 0 and they sum to at most 1: the posterior mass of
    the parent answer, or answer combination, the child is posed under.
    A child posed under a pair of answers of two parents, weighed by
    the product P(k1 | E) * P(k2 | E), treats the two parents as
    independent. A parent's own bits are counted once, by the gate that
    owns it, however many sets of children it weighs.
    """
    if len(weights) != len(children):
        raise ValueError("one weight per child figure")
    for w in weights:
        if not w >= 0.0:
            raise ValueError(f"weight {w} is negative")
    if math.fsum(weights) > 1.0 + WEIGHT_TOLERANCE:
        raise ValueError("weights sum past 1")
    return Figure(math.fsum(w * c.posed for w, c in zip(weights, children)),
                  math.fsum(w * c.open for w, c in zip(weights, children)))


def gated_rollup(parent_posterior: Sequence[float],
                 children: Sequence[Figure]) -> Figure:
    """The figure of a parent question K and the groups gated on it.

    `parent_posterior` is P(k | E) over the parent's answers and
    `children[k]` the summed figure of the groups posed under answer k.

        posed = log2 |A(K)| + sum_k P(k | E) * posed(C_k)
        open  = H(P(K | E)) + sum_k P(k | E) * open(C_k)
    """
    if len(parent_posterior) != len(children):
        raise ValueError("one child figure per parent answer")
    parent = Figure(math.log2(len(parent_posterior)),
                    entropy_bits(parent_posterior))
    return parent + weighted_children(parent_posterior, children)


def gate_figure(gate: Gate, parent: Group, evidence: Iterable[Evidence],
                child_figures: Mapping[str, Figure],
                rules: Rules = Rules()) -> Figure:
    """The gated roll-up of `parent` under `gate`, the figure of each
    child group read from `child_figures` by id."""
    if gate.parent != parent.id:
        raise ValueError(f"gate is on {gate.parent!r}, not {parent.id!r}")
    p = posterior(parent, evidence, rules)
    children = [total(child_figures[cid] for cid in gate.children(a))
                for a in parent.allowed]
    return gated_rollup(p, children)


# Regions


def with_remainder(regions: Sequence[Region], weight_error: float = 0.0,
                   cause: str = "not enumerated") -> tuple[Region, ...]:
    """The regions with the remainder appended, its weight
    1 - sum_r w_r, so that all weights sum to 1.

    The regions given are those whose path returns; a region whose path
    ends in a raise carries no weight here, and neither does the None
    case of an optional parameter.
    """
    if any(r.id == REMAINDER for r in regions):
        raise ValueError("the remainder is added once")
    rest = 1.0 - math.fsum(r.weight for r in regions)
    if rest < -WEIGHT_TOLERANCE:
        raise ValueError(f"region weights sum past 1 by {-rest}")
    return tuple(regions) + (
        Region(REMAINDER, max(rest, 0.0), weight_error, cause),)


def region_rollup(parts: Sequence[tuple[Region, Figure]]) -> Figure:
    """sum_r w_r * figure(Q_r), over regions whose weights sum to 1."""
    weights = math.fsum(r.weight for r, _ in parts)
    if abs(weights - 1.0) > WEIGHT_TOLERANCE:
        raise ValueError(f"region weights sum to {weights}, not 1")
    return Figure(math.fsum(r.weight * f.posed for r, f in parts),
                  math.fsum(r.weight * f.open for r, f in parts))


def evidence_in_region(evidence: Iterable[Evidence],
                       region_id: str) -> tuple[Evidence, ...]:
    """The evidence that reaches a region: items over the whole domain
    (region None) and items located in it. Nothing located reaches the
    remainder."""
    out = []
    for e in evidence:
        if e.region == REMAINDER:
            raise ValueError("no evidence is located in the remainder")
        if e.region is None or e.region == region_id:
            out.append(e)
    return tuple(out)


def regional_figure(group: Group, regions: Sequence[Region],
                    evidence: Iterable[Evidence],
                    rules: Rules = Rules()) -> Figure:
    """The figure of `group` posed once per region: in each region the
    posterior from the evidence reaching it, weighted by w_r."""
    items = tuple(evidence)
    return region_rollup([
        (r, group_figure(group, evidence_in_region(items, r.id), rules,
                         per_region=True))
        for r in regions])


# Shares of a group across aspects


def shapley(players: Sequence[str],
            value: Callable[[frozenset[str]], float]) -> dict[str, float]:
    """The Shapley value of each player of the game `value`:

        phi_i = sum over S not holding i of
                |S|! (n - |S| - 1)! / n! * (v(S + i) - v(S))

    The values sum to v(all players) - v(empty set).
    """
    n = len(players)
    if len(set(players)) != n:
        raise ValueError("players are distinct")
    memo: dict[frozenset[str], float] = {}

    def v(s: frozenset[str]) -> float:
        if s not in memo:
            memo[s] = value(s)
        return memo[s]

    out = {}
    for p in players:
        rest = [q for q in players if q != p]
        phi = []
        for size in range(n):
            w = (math.factorial(size) * math.factorial(n - size - 1)
                 / math.factorial(n))
            for s in combinations(rest, size):
                c = frozenset(s)
                phi.append(w * (v(c | {p}) - v(c)))
        out[p] = math.fsum(phi)
    return out


def _projection(group: Group, aspect_of: Mapping[str, str],
                aspects: frozenset[str]) -> list[int]:
    return [i for i, q in enumerate(group.question_ids)
            if aspect_of[q] in aspects]


def _marginals(group: Group, aspect_of: Mapping[str, str],
               aspects: frozenset[str], post: Sequence[float]
               ) -> list[tuple[float, float]]:
    """Intent:
        The marginals of `post` and of the uniform prior on the allowed
        tuples, projected onto the questions whose aspect is in
        `aspects`: one `(p, q)` pair per projected tuple. With no
        question the projection is a single point, `(1, 1)`.
    """
    at = _projection(group, aspect_of, aspects)
    p: dict[tuple[str, ...], list[float]] = {}
    count: dict[tuple[str, ...], int] = {}
    for a, x in zip(group.allowed, post):
        key = tuple(a[i] for i in at)
        p.setdefault(key, []).append(x)
        count[key] = count.get(key, 0) + 1
    return [(min(1.0, math.fsum(p[k])), count[k] / group.size) for k in p]


def projected_open(group: Group, aspect_of: Mapping[str, str],
                   aspects: frozenset[str],
                   post: Sequence[float]) -> float:
    """h(S) = H(P_S): the entropy of the posterior's marginal on the
    questions whose aspect is in `aspects`; 0 for no question."""
    return entropy_bits([p for p, _ in _marginals(group, aspect_of, aspects,
                                                   post)])


def projected_settled(group: Group, aspect_of: Mapping[str, str],
                      aspects: frozenset[str],
                      post: Sequence[float]) -> float:
    """d(S) = D(P_S || Q_S): the relative entropy, in bits, of the
    posterior's marginal on the questions whose aspect is in `aspects`
    from the uniform prior's marginal there; 0 for no question. Every
    projected tuple has prior mass at least 1 / |A(G)|, so the sum is
    finite."""
    return math.fsum(p * math.log2(p / q)
                     for p, q in _marginals(group, aspect_of, aspects, post)
                     if p > 0.0)


def shapley_shares(group: Group, aspects_of_question: Mapping[str, str],
                   posterior: Sequence[float] | None = None
                   ) -> dict[str, Figure]:
    """Each aspect's share of a group's posed, open and settled bits, by
    Shapley over the aspects the group's questions belong to, exact
    over every subset of aspects.

    With P the group's `posterior` (the uniform prior when None), Q the
    uniform prior on the allowed tuples, and P_S, Q_S their marginals on
    the questions of the aspects in S, the games are

        open    h(S) = H(P_S)
        settled d(S) = D(P_S || Q_S)
        posed   c(S) = H(P_S, Q_S) = h(S) + d(S)

    An aspect's figure is (posed phi(c), open phi(h)), so its settled
    share is phi(d). Each game is 0 on the empty set and grows with S
    (the chain rule for entropy and for relative entropy), so no share
    is negative; the shares sum to posed(G), H(P) and their difference;
    and with no evidence P = Q, d is 0 on every S and every settled
    share is 0. A group whose questions all belong to one aspect gives
    it posed(G) and h(all) - h(empty), which is H(P).

    `aspects_of_question` maps each question id of the group to its
    aspect.
    """
    missing = [q for q in group.question_ids
               if q not in aspects_of_question]
    if missing:
        raise ValueError(f"no aspect for questions {missing}")
    post = (tuple([1.0 / group.size] * group.size) if posterior is None
            else tuple(posterior))
    if len(post) != group.size:
        raise ValueError("one posterior entry per allowed tuple")
    players = list(dict.fromkeys(aspects_of_question[q]
                                 for q in group.question_ids))
    open_ = shapley(players, lambda s: projected_open(
        group, aspects_of_question, s, post))
    if len(players) == 1:
        return {players[0]: Figure(posed_bits(group), open_[players[0]])}
    settled = shapley(players, lambda s: projected_settled(
        group, aspects_of_question, s, post))
    return {p: Figure(open_[p] + settled[p], open_[p]) for p in players}
