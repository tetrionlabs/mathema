# SPDX-License-Identifier: BUSL-1.1
# Copyright 2026 Tetrion Ltd
"""Scores of a codebase, per function and pooled.

`intent` scores whether each function's intent and contract are written
down, read from the source text alone. `clarity` scores, in bits, how
much of what can be asked about a function its evidence settles. The
package exports nothing of its own yet; each score is imported from its
module.
"""
