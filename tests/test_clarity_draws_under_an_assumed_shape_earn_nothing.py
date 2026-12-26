# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Draws of a parameter whose shape nothing established are draws of
some other input: a holds row the probe ran with a parameter drawn
under an assumed shape (`mathema.assumed_shape`, or a
`mathema.drawn_shapes` entry whose source is "assumed") earns no
sampling credit, as draws or as a sampled premise, and a note names
it. Draws whose shapes come from an annotation, a domain or the body's
use earn as before, and so does a row that carries neither key.

A falsified row drawn under an assumed shape whose witness is a
returned value stays a witness, with a note that the input's shape was
assumed. A row whose draw had the wrong shape (`mathema.draw_defect`)
or whose parameter's shape is not established (`mathema.probe_gap`
"shape-not-established") earns nothing whatever its verdict.

The rows are stand-ins carrying the record keys exactly as the engine
writes them."""
from mathema.scores.clarity.evidence import read_rows
from mathema.scores.clarity.premises import SAMPLED, premise_strength
from mathema.scores.clarity.questions import pose
from mathema.scores.clarity.types import DRAWS, WITNESS


def same(x):
    return x


class Row:
    def __init__(self, name, verdict, route="probe", n=0, note="",
                 counterexample=None, meta=None, statement=""):
        self.name, self.verdict, self.route, self.n = name, verdict, route, n
        self.note, self.counterexample = note, counterexample
        self.meta = meta or {}
        self.statement = statement


SAMPLING = ("x~U(-10,10)⊔{0,±1,±.5,2,±1e-9,±1e6}[p=.3]⊔far(≤1.79769e+308)"
            "[p=.1], seed=20260718, n=32")
ASSUMED = {"mathema.assumed_shape": {"x": "float"},
           "mathema.drawn_shapes": {"x": {
               "source": "assumed", "shape": "any",
               "detail": "nothing establishes its shape"}}}
STRING_SEEN = {"mathema.drawn_shapes": {"x": {
    "source": "assumed", "shape": "any",
    "detail": "a string use was seen and no string is drawn without a "
              "domain"}}}
BODY_USE = {"mathema.drawn_shapes": {"x": {
    "source": "body use", "shape": "number",
    "detail": "the body puts it under arithmetic"}}}
ANNOTATED = {"mathema.drawn_shapes": {"x": {
    "source": "annotation", "shape": "number", "detail": "float"}}}
CLAIM_DOMAIN = {"mathema.drawn_shapes": {"x": {
    "source": "claim domain", "shape": "number", "detail": "x in [0, 1]"}}}
DRAW_DEFECT = {"mathema.draw_defect": {"param": "x", "raised": "AttributeError",
                                       "line": 15, "drawn": "float"},
               "mathema.assumed_shape": {"x": "float"}}
NOT_ESTABLISHED = {
    "mathema.probe_gap": "shape-not-established",
    "mathema.shape": {"x": {
        "source": "body use", "shape": "mapping",
        "detail": "the body reads it as a mapping",
        "disagree": [{"source": "body use", "shape": "string",
                      "detail": "`x.upper()`"}]}}}


def _holds(meta, name="idempotent"):
    return Row(name, "holds", n=32, meta={"mathema.sampling": SAMPLING,
                                          **meta})


def test_draws_under_an_assumed_float_earn_nothing():
    posed = pose(same)
    r = read_rows(posed, [_holds(ASSUMED)])
    assert r.evidence == ()
    assert any("idempotent" in n and "assumed" in n for n in r.notes)


def test_a_drawn_shape_whose_source_is_assumed_earns_nothing_alone():
    posed = pose(same)
    r = read_rows(posed, [_holds(STRING_SEEN)])
    assert r.evidence == ()


def test_draws_of_an_established_shape_earn_as_before():
    posed = pose(same)
    for meta in (BODY_USE, ANNOTATED, CLAIM_DOMAIN, {}):
        r = read_rows(posed, [_holds(meta)])
        assert r.evidence, meta
        assert {e.kind for e in r.evidence} == {DRAWS}
        assert {e.n for e in r.evidence} == {32}


def test_an_assumed_shape_is_never_a_sampled_premise():
    assert premise_strength(_holds(ASSUMED)) is None
    assert premise_strength(_holds(STRING_SEEN)) is None
    assert premise_strength(_holds(BODY_USE)) == (SAMPLED, 32)
    assert premise_strength(_holds({})) == (SAMPLED, 32)


def test_a_returned_value_under_an_assumed_shape_stays_a_witness_with_a_note():
    posed = pose(same)
    r = read_rows(posed, [Row(
        "bounded_lower", "falsified", n=1,
        counterexample="x = -0.9771991569863019: -0.9771991569863019 vs 0",
        meta={"mathema.sampling": SAMPLING.replace("n=32", "n=1"),
              "mathema.counterexample_args": [-0.9771991569863019],
              **ASSUMED})])
    assert [e.kind for e in r.evidence] == [WITNESS]
    assert any("bounded_lower" in n and "assumed" in n for n in r.notes)


def test_a_wrong_shape_draw_or_an_unestablished_shape_earns_nothing():
    posed = pose(same)
    for meta in (DRAW_DEFECT, NOT_ESTABLISHED):
        for verdict in ("unknown", "holds"):
            r = read_rows(posed, [_holds(meta, "bounded_lower")
                                  if verdict == "holds" else
                                  Row("bounded_lower", verdict, None,
                                      meta=meta)])
            assert r.evidence == (), (meta, verdict)
            assert any("bounded_lower" in n and "shape" in n
                       for n in r.notes), (meta, verdict)
        assert premise_strength(_holds(meta, "bounded_lower")) is None
