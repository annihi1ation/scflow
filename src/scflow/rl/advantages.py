"""Metric-agnostic block-level RLOO advantages.

Given ``G`` rollout blocks (each shape ``(B, D)``) we compute a leave-one-out
advantage per block:

* ``R_all``     : reward of all G blocks concatenated.
* ``R_minus_g`` : reward of the G-1 blocks excluding block g.
* ``delta_g    = R_all - R_minus_g``           (raw, no normalisation).
* ``b_g        = mean(delta_j for j != g) = (sum(delta) - delta_g) / (G - 1)``.
* ``A_g        = delta_g - b_g``               (RLOO leave-one-out advantage).

``delta_g > 0`` exactly when *adding* block g improves the pooled prediction,
so a positive advantage reinforces blocks that pull the pooled prediction
toward the target.

The reward always comes from :meth:`scflow.metrics.base.Metric.reward`, which
is defined as "a scalar to maximise". That single convention is what lets this
module serve a minimised metric (energy distance) and a maximised one (AUPRC)
with no branching: the sign lives in the metric, not here.

A step is skipped -- ``advantages is None`` -- in two cases:

* the metric is undefined for this sample (e.g. AUPRC with zero ground-truth
  DEGs), or
* the deltas collapse, which makes the leave-one-out baseline degenerate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from ..metrics.base import Metric, TargetContext


@dataclass(frozen=True)
class RLOOResult:
    """Outcome of one advantage-estimation attempt."""

    advantages: torch.Tensor | None
    """(G,) leave-one-out advantages, or ``None`` when the step must be skipped."""

    deltas: torch.Tensor | None
    """(G,) raw ``R_all - R_minus_g`` values, or ``None`` if never computed."""

    reward: float | None
    """``R_all`` in maximise-direction, or ``None`` when the metric is undefined."""

    metric_value: float | None
    """``R_all`` in the metric's natural direction -- what you want to log."""

    skip_reason: str | None = None
    """``None`` when the step is usable, otherwise why it was skipped."""

    @property
    def skipped(self) -> bool:
        return self.advantages is None


def rloo_advantages(
    metric: Metric,
    ctx: TargetContext,
    blocks: Sequence[torch.Tensor],
    *,
    min_delta_std: float = 1e-6,
) -> RLOOResult:
    """Compute block-level RLOO advantages under any :class:`Metric`.

    Parameters
    ----------
    metric : Metric
        Supplies the reward through :meth:`Metric.reward`.
    ctx : TargetContext
        Prepared target background for the cell type being trained on.
    blocks : sequence of Tensor
        Length G; each block has shape (B, D).
    min_delta_std : float
        If the std of the raw deltas falls below this, the advantages collapse
        and the step is skipped.
    """
    G = len(blocks)
    if G < 2:
        raise ValueError(f"RLOO needs at least 2 rollout blocks, got G={G}")
    device = blocks[0].device

    pred_all = torch.cat(list(blocks), dim=0)
    reward_all = metric.reward(pred_all, ctx)
    if reward_all is None:
        return RLOOResult(
            advantages=None,
            deltas=None,
            reward=None,
            metric_value=None,
            skip_reason="metric_undefined",
        )

    natural = reward_all if metric.higher_is_better else -reward_all

    delta_values: list[float] = []
    for g in range(G):
        rest = list(blocks[:g]) + list(blocks[g + 1:])
        reward_minus_g = metric.reward(torch.cat(rest, dim=0), ctx)
        if reward_minus_g is None:
            return RLOOResult(
                advantages=None,
                deltas=None,
                reward=reward_all,
                metric_value=natural,
                skip_reason="metric_undefined",
            )
        delta_values.append(reward_all - reward_minus_g)

    deltas = torch.tensor(delta_values, device=device, dtype=torch.float32)

    if float(deltas.std()) < min_delta_std:
        return RLOOResult(
            advantages=None,
            deltas=deltas,
            reward=reward_all,
            metric_value=natural,
            skip_reason="degenerate_deltas",
        )

    baselines = (deltas.sum() - deltas) / (G - 1)
    return RLOOResult(
        advantages=deltas - baselines,
        deltas=deltas,
        reward=reward_all,
        metric_value=natural,
    )


ADVANTAGE_NORMS = ("raw", "std", "meanabs")


def transform_advantages(
    advantages: torch.Tensor,
    *,
    advantage_norm: str = "raw",
    advantage_scale: float = 1.0,
    advantage_clip: float | None = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Optionally normalise, rescale and clip raw advantages.

    ``raw`` leaves the leave-one-out advantages untouched, which keeps the
    update proportional to how much each block actually moved the metric.
    ``std`` and ``meanabs`` centre and rescale them, trading that signal for a
    step size that does not depend on the metric's units.
    """
    if advantage_norm == "raw":
        out = advantages
    elif advantage_norm in ("std", "meanabs"):
        centered = advantages - advantages.mean()
        if advantage_norm == "std":
            denom = centered.std(unbiased=False).clamp_min(eps)
        else:
            denom = centered.abs().mean().clamp_min(eps)
        out = centered / denom
    else:
        raise ValueError(f"advantage_norm must be one of {ADVANTAGE_NORMS}")

    out = out * advantage_scale
    if advantage_clip is not None and advantage_clip > 0:
        out = out.clamp(min=-advantage_clip, max=advantage_clip)
    return out
