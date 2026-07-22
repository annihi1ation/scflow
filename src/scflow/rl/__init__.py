"""Metric-driven RL post-training for flow-matching models.

A flow-matching model is trained to reproduce the perturbed distribution; RL
post-training then pushes it toward whatever you actually measure. The metric
being optimised is a runtime choice -- see :mod:`scflow.metrics` -- and so is
the algorithm, so nothing in this package names a specific objective.

Layout
------
``metrics`` (in :mod:`scflow.metrics`)
    The ``Metric`` base and its instances.
``advantages``
    Metric-agnostic RLOO advantage estimation.
``sampler`` / ``losses`` / ``pools``
    Rollouts, shared loss terms, and per-cell-type data.
``algorithms``
    ``rloo`` (REINFORCE) and ``draft`` (backprop through the sampler).
``evaluation`` / ``tune`` / ``apply``
    Validation scoring, the hyper-parameter study, and single-config runs.
"""

from __future__ import annotations

from .advantages import RLOOResult, rloo_advantages, transform_advantages
from .algorithms import ALGORITHMS, finetune_draft, finetune_rloo
from .evaluation import evaluate_validation

__all__ = [
    "ALGORITHMS",
    "RLOOResult",
    "evaluate_validation",
    "finetune_draft",
    "finetune_rloo",
    "rloo_advantages",
    "transform_advantages",
]
