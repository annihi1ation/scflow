"""Post-training evaluation: sample from the learned flow and compute metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from scipy.stats import linregress

from rectified_flow import RectifiedFlow
from rectified_flow.samplers import EulerSampler

from .config import OutputPaths, TrainConfig
from .dataset import FlowDataset
from .metrics import energy_distance, mmd_distance, r2_top_k_genes
from .utils import write_json


def _compute_metrics(pred: torch.Tensor, stim: torch.Tensor) -> dict[str, float]:
    """Compute MMD, energy distance, R2_mean and R2_top2000 for one subset."""
    mmd = mmd_distance(pred, stim)
    e_dist = energy_distance(pred, stim)
    mean_stim = stim.mean(dim=0).cpu().numpy()
    mean_pred = pred.mean(dim=0).cpu().numpy()
    lr: Any = linregress(mean_stim, mean_pred)
    r2_mean = float(lr.rvalue ** 2)
    r2_top = r2_top_k_genes(mean_stim, mean_pred, k=2000)
    return {
        "mmd": float(mmd),
        "energy": float(e_dist),
        "r2_mean": r2_mean,
        "r2_top2000": r2_top,
    }


def evaluate(
    model: torch.nn.Module,
    cfg: TrainConfig,
    dataset: FlowDataset,
    paths: OutputPaths,
    best_val_loss: float | None = None,
) -> dict[str, float]:
    """Run inference on *dataset* and persist evaluation artefacts.

    In IID mode the validation set contains all cell types; metrics are
    computed both globally and per cell type.

    Returns a dict of metric name -> value (global metrics).
    """
    device = next(model.parameters()).device
    model.eval()

    rect_flow = RectifiedFlow(
        data_shape=(cfg.num_feats,),
        velocity_field=model,
        device=device,
    )

    sampler = EulerSampler(rectified_flow=rect_flow)
    ctrl = torch.as_tensor(dataset.control, device=device)
    stim = torch.as_tensor(dataset.stimulated, device=device)

    with torch.no_grad():
        sampler.sample_loop(num_steps=cfg.eval_num_steps, x_0=ctrl)
        pred = sampler.trajectories[-1]

    # Persist raw data
    np.savez_compressed(
        paths.eval / "eval_data.npz",
        control=ctrl.cpu().numpy(),
        pred=pred.cpu().numpy(),
        stimulated=stim.cpu().numpy(),
    )

    # ------------------------------------------------------------------
    # Global metrics
    # ------------------------------------------------------------------
    metrics: dict[str, float] = _compute_metrics(pred, stim)
    if best_val_loss is not None:
        metrics["best_val"] = float(best_val_loss)

    write_json(paths.logs / "metrics.json", metrics)
    with (paths.logs / "metrics.txt").open("w", encoding="utf-8") as f:
        for k, v in metrics.items():
            f.write(f"{k}: {v:.6f}\n")

    label = cfg.cell_type or "Combined"
    print(
        f"[Eval] {label} -- MMD: {metrics['mmd']:.4e} | Energy: {metrics['energy']:.4e} | "
        f"R2_mean: {metrics['r2_mean']:.4f} | R2_top2000: {metrics['r2_top2000']:.4f}"
    )

    # ------------------------------------------------------------------
    # Per-cell-type metrics (IID mode only)
    # ------------------------------------------------------------------
    if cfg.task_type == "iid":
        ctrl_types = np.asarray(dataset.control_cell_types)
        stim_types = np.asarray(dataset.stimulated_cell_types)
        cell_types = sorted(set(ctrl_types.tolist()) | set(stim_types.tolist()))

        per_ct_metrics: dict[str, dict[str, float]] = {}
        for ct in cell_types:
            ctrl_idx = np.where(ctrl_types == ct)[0]
            stim_idx = np.where(stim_types == ct)[0]
            if len(ctrl_idx) == 0 or len(stim_idx) == 0:
                print(f"[Eval] Skipping cell type '{ct}': missing ctrl or stim cells.")
                continue

            pred_ct = pred[torch.tensor(ctrl_idx, device=device)]
            stim_ct = stim[torch.tensor(stim_idx, device=device)]
            ct_m = _compute_metrics(pred_ct, stim_ct)
            per_ct_metrics[str(ct)] = ct_m
            print(
                f"[Eval]   {ct:30s} -- MMD: {ct_m['mmd']:.4e} | "
                f"Energy: {ct_m['energy']:.4e} | R2_mean: {ct_m['r2_mean']:.4f} | "
                f"R2_top2000: {ct_m['r2_top2000']:.4f}"
            )

        write_json(paths.logs / "metrics_per_celltype.json", per_ct_metrics)
        with (paths.logs / "metrics_per_celltype.txt").open("w", encoding="utf-8") as f:
            for ct, ct_m in per_ct_metrics.items():
                f.write(f"[{ct}]\n")
                for k, v in ct_m.items():
                    f.write(f"  {k}: {v:.6f}\n")

    return metrics
