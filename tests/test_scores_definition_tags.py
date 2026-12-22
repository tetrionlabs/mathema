# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Each score carries the tag of the definition it was computed under.

Coverage, intent and clarity each have a tag, coverage's naming the
release that last changed its definition. Overall has no tag of its
own: it is computed from the three, so it is compared exactly when
their tags and settings match, and re-scoring the base's inputs under
the head's definitions re-scores its overall.
"""
from __future__ import annotations

from mathema.scores import coverage, overall
from mathema.scores.compare import Policy, compare
from mathema.scores.measure import definitions
from tests._scores_measurements import measurement


def _compare(base, head):
    return compare(base, head, Policy(), base_tree=base.identity.tree)


def test_coverage_s_tag_names_the_release_that_last_changed_it():
    assert coverage.DEFINITION == "coverage@0.6.6.5"


def test_a_measurement_carries_a_tag_for_each_input_and_none_for_overall():
    tags = definitions()
    assert set(tags) == {"coverage", "intent", "clarity"}
    assert tags["coverage"] == "coverage@0.6.6.5"
    assert not hasattr(overall, "DEFINITION")


def test_overall_is_compared_when_the_three_tags_match():
    base = measurement({}, definitions={"overall": "overall@draft-1"},
                       scores={"overall": 0.3})
    head = measurement({}, scores={"overall": 0.25})
    v = _compare(base, head)
    assert v.scores["overall"].compared
    assert v.scores["overall"].grade == "lower"
    assert "overall" not in v.not_compared and v.rescore == ()


def test_overall_follows_each_input_s_tag_into_not_compared():
    for name in ("coverage", "intent", "clarity"):
        head = measurement({}, definitions={name: "2"})
        v = _compare(measurement({}), head)
        assert v.not_compared == (name, "overall")
        assert v.rescore == (name,)
        assert v.scores["overall"].why == (
            f"an input's definition or settings changed: {name}")
