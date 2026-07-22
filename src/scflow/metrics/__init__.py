"""Metrics for scflow -- one abstract base, several registered instances.

:class:`~scflow.metrics.base.Metric` defines the contract; every concrete
metric is an instance of it, looked up by name through :func:`get_metric`.
That is what turns a metric into a runtime choice (``--metric edistance``)
rather than a hardcoded import path.

Adding a metric
---------------
1. Subclass :class:`~scflow.metrics.base.Metric` in a new module here, setting
   ``name`` / ``higher_is_better`` / ``needs_control`` / ``supports_gradient``
   and implementing ``compute``.
2. Add it to :data:`REGISTRY` below.

Nothing in :mod:`scflow.rl` needs to change -- the training, tuning and
evaluation code only ever talks to the base interface.
"""

from __future__ import annotations

from typing import Any

from .auprc import AuprcMetric
from .base import Metric, MetricResult, TargetContext
from .edistance import EDistanceMetric
from .functional import (
    compute_auprc,
    energy_distance,
    energy_distance_differentiable,
    mmd_distance,
    r2_top_k_genes,
    subsample_indices,
    target_self_distance,
)

#: Every metric usable as an RL objective or an evaluation criterion.
REGISTRY: dict[str, type[Metric]] = {
    EDistanceMetric.name: EDistanceMetric,
    AuprcMetric.name: AuprcMetric,
}


def get_metric(name: str, **kwargs: Any) -> Metric:
    """Instantiate a registered metric by name.

    Parameters
    ----------
    name : str
        A key of :data:`REGISTRY`, e.g. ``"edistance"``.
    **kwargs
        Forwarded to the metric's constructor.
    """
    try:
        cls = REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"Unknown metric {name!r}. Available: {sorted(REGISTRY)}"
        ) from None
    return cls(**kwargs)


def available_metrics() -> list[str]:
    """Sorted names of all registered metrics."""
    return sorted(REGISTRY)


__all__ = [
    "REGISTRY",
    "AuprcMetric",
    "EDistanceMetric",
    "Metric",
    "MetricResult",
    "TargetContext",
    "available_metrics",
    "compute_auprc",
    "energy_distance",
    "energy_distance_differentiable",
    "get_metric",
    "mmd_distance",
    "r2_top_k_genes",
    "subsample_indices",
    "target_self_distance",
]
