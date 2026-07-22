"""Per-cell-type data pools shared by the RL algorithms.

RL fine-tuning always works cell type by cell type: control cells are the
rollout starting points and real perturbed cells are the comparison target.
The two algorithms consume them differently, which is why both a raw-pool and
a prepared-context accessor live here:

* :func:`build_celltype_pools` returns raw numpy pools. DRaFT draws a fresh
  target minibatch every step, so it needs the full pool.
* :func:`build_target_contexts` returns a fixed, metric-prepared
  :class:`~scflow.metrics.base.TargetContext` per cell type. RLOO compares
  rollouts against an unchanging background, so any expensive target-only
  constant is computed once here instead of per step.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Hashable, Iterator

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..dataset import FlowDataset
from ..metrics.base import Metric, TargetContext


def index_by_type(cell_types: np.ndarray) -> dict[Hashable, np.ndarray]:
    """Group row indices by their cell-type label."""
    out: dict[Hashable, list[int]] = defaultdict(list)
    for i, ct in enumerate(cell_types):
        out[ct].append(i)
    return {ct: np.asarray(idx, dtype=np.int64) for ct, idx in out.items()}


def build_celltype_pools(
    train_ds: FlowDataset,
) -> tuple[list[Hashable], dict[Hashable, np.ndarray], dict[Hashable, np.ndarray]]:
    """Split the dataset into per-cell-type control and perturbed pools.

    Only cell types holding both control and perturbed cells are returned --
    the rest cannot form a training signal.

    Returns
    -------
    ``(cell_types, control_pools, target_pools)``
    """
    ctrl_idx_by_type = index_by_type(np.asarray(train_ds.control_cell_types))
    stim_idx_by_type = train_ds._stim_idx_by_type

    cell_types = [
        ct
        for ct, idx in ctrl_idx_by_type.items()
        if len(idx) > 0 and len(stim_idx_by_type.get(ct, ())) > 0
    ]
    if not cell_types:
        raise ValueError("No training cell type has both control and stimulated cells.")

    ctrl_pools = {
        ct: np.asarray(train_ds.control[ctrl_idx_by_type[ct]], dtype=np.float32)
        for ct in cell_types
    }
    stim_pools = {
        ct: np.asarray(
            train_ds.stimulated[np.asarray(stim_idx_by_type[ct], dtype=np.int64)],
            dtype=np.float32,
        )
        for ct in cell_types
    }
    return cell_types, ctrl_pools, stim_pools


def build_target_contexts(
    metric: Metric,
    train_ds: FlowDataset,
    device: torch.device,
    *,
    max_target: int | None = 4096,
    seed: int | None = None,
) -> tuple[dict[Hashable, TargetContext], dict[Hashable, np.ndarray]]:
    """Prepare a fixed target background per cell type, plus the control pools.

    The metric decides what to precompute (see
    :meth:`scflow.metrics.base.Metric.build_cache`) and whether control cells
    must be carried along (``needs_control``).
    """
    cell_types, ctrl_pools, stim_pools = build_celltype_pools(train_ds)

    contexts = {
        ct: metric.prepare_target(
            stim_pools[ct],
            ctrl_pools[ct] if metric.needs_control else None,
            max_target=max_target,
            seed=0 if seed is None else seed,
            device=device,
        )
        for ct in cell_types
    }
    return contexts, ctrl_pools


def fm_batch_iterator(
    train_ds: FlowDataset, batch_size: int, device: torch.device
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Infinite iterator yielding ``(ctrl, stim)`` tensors on ``device``.

    Mirrors the loader used in :mod:`scflow.trainer` (random shuffle, fixed
    batch size). Re-instantiated each epoch so it never runs out.
    """
    while True:
        loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        for batch in loader:
            yield batch[0].to(device), batch[1].to(device)
