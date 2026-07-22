"""Validation evaluation for RL runs, under any metric.

Replaces the per-metric evaluation functions the pipeline used to carry one
per objective. The primary metric is whichever one is being optimised; every
*other* registered metric is reported as a diagnostic, so a run tuned on energy
distance still tells you what happened to AUPRC and vice versa.

Metrics are reported three ways:

``global``
    Over the whole validation set at once.
``per_celltype``
    Separately for each cell type, since a model can look good globally while
    collapsing on a minority population.
``macro``
    The unweighted mean over cell types -- the headline number for model
    selection, because it refuses to let abundant cell types dominate.

Pairwise metrics cost O(N^2 D), so both prediction and target are subsampled to
``metric_max_samples`` rows before they are computed.
"""

from __future__ import annotations

from typing import Any, Hashable

import numpy as np
import torch
from scipy.stats import linregress

from rectified_flow import RectifiedFlow
from rectified_flow.samplers import EulerSampler

from ..config import TrainConfig
from ..dataset import FlowDataset
from ..metrics import REGISTRY, get_metric, mmd_distance, r2_top_k_genes
from ..metrics.base import Metric
from ..metrics.functional import subsample_indices


def sample_predictions(
    model: torch.nn.Module, cfg: TrainConfig, valid_ds: FlowDataset
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Push the validation control cells through the flow.

    Returns ``(control, prediction, target)`` on the model's device. Prediction
    rows correspond one-to-one with control rows.
    """
    device = next(model.parameters()).device
    model.eval()

    rect_flow = RectifiedFlow(
        data_shape=(cfg.num_feats,),
        velocity_field=model,
        device=device,
    )
    sampler = EulerSampler(rectified_flow=rect_flow)
    ctrl = torch.as_tensor(valid_ds.control, device=device, dtype=torch.float32)
    stim = torch.as_tensor(valid_ds.stimulated, device=device, dtype=torch.float32)

    with torch.no_grad():
        sampler.sample_loop(num_steps=cfg.eval_num_steps, x_0=ctrl)
        pred = sampler.trajectories[-1]

    return ctrl, pred, stim


def _take(t: torch.Tensor, rows: np.ndarray, max_n: int, seed: int) -> torch.Tensor:
    """Select ``rows`` from ``t``, subsampled to at most ``max_n``."""
    sel = subsample_indices(len(rows), max_n, seed)
    return t[torch.as_tensor(rows[sel], device=t.device)]


def _score(
    metric: Metric,
    ctrl: torch.Tensor,
    pred: torch.Tensor,
    stim: torch.Tensor,
) -> tuple[float | None, dict[str, float]]:
    """Evaluate ``metric`` on an already-subsampled triple."""
    ctx = metric.prepare_target(
        stim, ctrl if metric.needs_control else None, device=pred.device
    )
    result = metric.compute(pred, ctx)
    return (result.value if result.valid else None), result.extras


def _shape_metrics(
    pred: torch.Tensor,
    stim: torch.Tensor,
    *,
    max_samples: int,
    seed: int,
) -> dict[str, float]:
    """Distribution-shape diagnostics that are not tied to any RL objective."""
    pred_idx = subsample_indices(pred.shape[0], max_samples, seed)
    stim_idx = subsample_indices(stim.shape[0], max_samples, seed + 1)
    pred_sub = pred[torch.as_tensor(pred_idx, device=pred.device)]
    stim_sub = stim[torch.as_tensor(stim_idx, device=stim.device)]

    mean_stim = stim.mean(dim=0).cpu().numpy()
    mean_pred = pred.mean(dim=0).cpu().numpy()
    lr: Any = linregress(mean_stim, mean_pred)

    return {
        "mmd": float(mmd_distance(pred_sub, stim_sub)),
        "r2_mean": float(lr.rvalue ** 2),
        "r2_top2000": float(r2_top_k_genes(mean_stim, mean_pred, k=2000)),
        "diagnostic_pred_samples": float(len(pred_idx)),
        "diagnostic_stim_samples": float(len(stim_idx)),
    }


def evaluate_validation(
    model: torch.nn.Module,
    cfg: TrainConfig,
    valid_ds: FlowDataset,
    metric: Metric,
    *,
    metric_max_samples: int = 2048,
    seed: int = 42,
    diagnostics: bool = True,
) -> dict[str, Any]:
    """Score a model on the validation set under ``metric``.

    Returns a dict with the metric-agnostic keys ``macro``, ``global`` and
    ``per_celltype`` (plus ``metric`` naming the objective), the same keys
    prefixed per diagnostic metric, and the shape diagnostics.
    """
    ctrl, pred, stim = sample_predictions(model, cfg, valid_ds)

    ctrl_types = np.asarray(valid_ds.control_cell_types)
    stim_types = np.asarray(valid_ds.stimulated_cell_types)
    all_types: list[Hashable] = sorted(
        set(ctrl_types.tolist()) | set(stim_types.tolist())
    )

    def score_all(m: Metric) -> dict[str, Any]:
        # -- global --
        g_ctrl = _take(ctrl, np.arange(ctrl.shape[0]), metric_max_samples, seed)
        g_pred = _take(pred, np.arange(pred.shape[0]), metric_max_samples, seed)
        g_stim = _take(stim, np.arange(stim.shape[0]), metric_max_samples, seed + 1)
        global_value, global_extras = _score(m, g_ctrl, g_pred, g_stim)

        # -- per cell type --
        per_ct: dict[str, dict[str, float]] = {}
        for ct in all_types:
            ctrl_idx = np.where(ctrl_types == ct)[0]
            stim_idx = np.where(stim_types == ct)[0]
            # pred is generated from control cells, so pred rows align with ctrl_idx
            if len(ctrl_idx) < 2 or len(stim_idx) < 2:
                continue
            ct_ctrl = _take(ctrl, ctrl_idx, metric_max_samples, seed)
            ct_pred = _take(pred, ctrl_idx, metric_max_samples, seed)
            ct_stim = _take(stim, stim_idx, metric_max_samples, seed + 1)
            value, extras = _score(m, ct_ctrl, ct_pred, ct_stim)
            if value is None:  # metric undefined for this cell type
                continue
            per_ct[str(ct)] = {
                "value": float(value),
                "n_pred": float(ct_pred.shape[0]),
                **{k: float(v) for k, v in extras.items()},
            }

        if per_ct:
            macro = float(np.mean([v["value"] for v in per_ct.values()]))
        elif global_value is not None:
            # Degenerate: no cell type has enough cells. Fall back to global.
            macro = float(global_value)
        else:
            macro = m.worst_value

        return {
            "macro": macro,
            "global": None if global_value is None else float(global_value),
            "global_extras": {k: float(v) for k, v in global_extras.items()},
            "per_celltype": per_ct,
        }

    primary = score_all(metric)
    metrics: dict[str, Any] = {"metric": metric.name, **primary}

    if diagnostics:
        for name in sorted(REGISTRY):
            if name == metric.name:
                continue
            other = score_all(get_metric(name))
            metrics[f"{name}_macro"] = other["macro"]
            metrics[f"{name}_global"] = other["global"]
        metrics.update(
            _shape_metrics(pred, stim, max_samples=metric_max_samples, seed=seed)
        )

    return metrics
