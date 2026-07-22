"""Energy distance as a :class:`~scflow.metrics.base.Metric` instance.

Energy distance (V-statistic) between two point clouds::

    E(X, Y) = 2 * E||X - Y|| - E||X - X'|| - E||Y - Y'||

with ``X = pred`` and ``Y = target``. Lower is better; ``E == 0`` iff the two
distributions match, which is why ``higher_is_better`` is ``False``.

Two properties make this metric the workhorse of the RL loop:

* It needs no unperturbed cells, so ``needs_control`` is ``False``.
* It is differentiable in ``pred``, so it doubles as a DRaFT training
  objective (``supports_gradient``) -- the same expression serves as reward
  and as loss instead of being written twice.

The target self-distance ``E||Y - Y'||`` depends only on the target, which is
fixed per cell type during RL. It is computed once in :meth:`build_cache` and
reused, which removes the dominant O(N^2 D) cost from every reward call. It
cancels out of every RLOO advantage anyway, but keeping it means the logged
reward is a true energy distance rather than an offset one.
"""

from __future__ import annotations

from typing import Any

import torch

from .base import Metric, MetricResult, TargetContext
from .functional import (
    check_pair,
    energy_distance,
    energy_distance_differentiable,
    target_self_distance,
)


class EDistanceMetric(Metric):
    """Energy distance between predicted and real perturbed cells."""

    name = "edistance"
    higher_is_better = False
    needs_control = False
    supports_gradient = True

    def build_cache(
        self, target: torch.Tensor, control: torch.Tensor | None
    ) -> dict[str, Any]:
        """Cache ``E||Y - Y'||``, constant for a fixed target."""
        return {"self_term": target_self_distance(target)}

    def compute(self, pred: torch.Tensor, ctx: TargetContext) -> MetricResult:
        pred = pred.to(device=ctx.device, dtype=torch.float32)
        check_pair(pred, ctx.target)

        self_term = ctx.cache.get("self_term")
        value = energy_distance(pred, ctx.target, target_self_term=self_term)

        return MetricResult(
            value=value,
            valid=True,  # energy distance is always defined
            extras={
                "target_self_term": float(
                    self_term
                    if self_term is not None
                    else target_self_distance(ctx.target)
                ),
                "n_target": float(ctx.n_target),
                "n_pred": float(pred.shape[0]),
            },
        )

    def loss(self, pred: torch.Tensor, ctx: TargetContext) -> torch.Tensor:
        """Differentiable energy distance -- gradients flow through ``pred``."""
        target = ctx.target.to(device=pred.device, dtype=pred.dtype)
        check_pair(pred, target)
        return energy_distance_differentiable(
            pred, target, target_self_term=ctx.cache.get("self_term")
        )

    def tie_break_bucket(self, baseline_value: float) -> float:
        """1% of the baseline.

        Energy distance is unbounded, so a fixed absolute bucket would either
        group everything or nothing depending on the dataset's scale.
        """
        return super().tie_break_bucket(baseline_value)
