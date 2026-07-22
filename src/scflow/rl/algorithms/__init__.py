"""RL fine-tuning algorithms, selectable by name.

Both take an FM-pretrained model and a :class:`~scflow.metrics.base.Metric`,
and differ only in how they turn that metric into a parameter update:

``rloo``
    REINFORCE with leave-one-out advantages. Works with any metric, including
    non-differentiable ones, at the cost of a noisier gradient estimate.

``draft``
    Backpropagation straight through the sampler. Lower variance, but requires
    ``metric.supports_gradient``.
"""

from __future__ import annotations

from .draft import DraftStats, finetune_draft
from .rloo import RLOOStats, finetune_rloo

#: Algorithm name -> fine-tuning entry point.
ALGORITHMS = {
    "rloo": finetune_rloo,
    "draft": finetune_draft,
}


def available_algorithms() -> list[str]:
    """Sorted names of all registered algorithms."""
    return sorted(ALGORITHMS)


__all__ = [
    "ALGORITHMS",
    "DraftStats",
    "RLOOStats",
    "available_algorithms",
    "finetune_draft",
    "finetune_rloo",
]
