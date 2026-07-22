"""DEG-recovery AUPRC as a :class:`~scflow.metrics.base.Metric` instance.

Measures how well an in-silico perturbation recovers the genes that are
differentially expressed in vitro. Ground-truth labels come from comparing
real control against real perturbed cells; the ranking score comes from
comparing real control against the prediction. See
:func:`scflow.metrics.functional.compute_auprc` for the statistics.

This metric is the counterpart to :class:`~scflow.metrics.edistance.EDistanceMetric`
on every axis of the base interface, which is precisely why the interface
exists:

* it is **maximised** (``higher_is_better``),
* it **needs control cells** (``needs_control``),
* it is **not differentiable** -- the score involves a t-test and a ranking,
  so it can drive REINFORCE but never a direct gradient objective,
* it can be **undefined**: when the ground truth has no DEGs there is nothing
  to rank, reported as ``valid=False`` so callers skip the sample rather than
  reading it as a score of zero,
* it is **bounded in [0, 1]**, so its tie-break bucket is a constant.
"""

from __future__ import annotations

import warnings
from typing import Any

import torch

from .base import Metric, MetricResult, TargetContext
from .functional import compute_auprc


class AuprcMetric(Metric):
    """AUPRC of predicted differentially expressed genes."""

    name = "auprc"
    higher_is_better = True
    needs_control = True
    supports_gradient = False

    def __init__(
        self,
        *,
        p_thresh: float = 1e-10,
        lfc_thresh: float = 0.3,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.p_thresh = p_thresh
        self.lfc_thresh = lfc_thresh
        self.eps = eps

    def compute(self, pred: torch.Tensor, ctx: TargetContext) -> MetricResult:
        if ctx.control is None:
            raise ValueError("AuprcMetric requires control cells in the TargetContext")

        # The statistics are scipy/sklearn based, so this is where tensors leave
        # the device. Callers stay device-agnostic.
        control_np = ctx.control.detach().cpu().numpy()
        target_np = ctx.target.detach().cpu().numpy()
        pred_np = pred.detach().cpu().numpy()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out: dict[str, Any] = compute_auprc(
                control_np,
                target_np,
                pred_np,
                p_thresh=self.p_thresh,
                lfc_thresh=self.lfc_thresh,
                eps=self.eps,
            )

        n_degs = int(out["n_degs"])
        return MetricResult(
            value=float(out["auprc"]),
            valid=n_degs > 0,
            extras={
                "baseline_auprc": float(out["baseline_auprc"]),
                "n_degs": float(n_degs),
                "n_target": float(ctx.n_target),
                "n_pred": float(pred_np.shape[0]),
            },
        )

    def tie_break_bucket(self, baseline_value: float) -> float:
        """Constant 0.001 -- AUPRC is bounded in [0, 1], so scale is fixed."""
        return 1e-3
