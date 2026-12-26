# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Clarity as bits: questions posed about a function, each with a finite
answer set, and the share of their entropy the evidence settles.

`types` holds the records (questions, groups, gates, evidence, regions,
rules, figures) and `measure` the pure functions over them: entropy,
the likelihood of each kind of evidence, the posterior, bits posed, open
and settled, and the roll-ups over gated questions and regions.
`questions` is the versioned question list and posing it for one
function, `regions` the paths of a function and their weights under the
input measure, `evidence` engine results and annotations read as
evidence, `premises` verified claims read as premises by region, and
`score` the clarity of a function and of a set of functions.
"""
