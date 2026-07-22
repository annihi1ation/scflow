"""PyTorch Datasets for Rectified-Flow training on single-cell data.

The main class is :class:`FlowDataset`, which loads an h5ad file and
yields (control, stimulated) pairs for flow matching. It supports:

- **IID mode**: train and validate on the *same* cell types.
- **OOD mode**: leave-one-cell-type-out cross-validation.
- **type_align**: optionally match control/stimulated pairs by cell type
  (within each mini-batch element).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Hashable, Sequence, cast

import numpy as np
import ot as pot  # Python Optimal Transport
import scanpy as sc
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .config import TrainConfig


# ---------------------------------------------------------------------------
# Optimal-transport helpers
# ---------------------------------------------------------------------------

def _group_by_label(labels: Sequence[Hashable]) -> dict[Hashable, list[int]]:
    groups: dict[Hashable, list[int]] = {}
    for i, lbl in enumerate(labels):
        groups.setdefault(lbl, []).append(i)
    return groups


def _cosine_cost(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return 1.0 - F.normalize(a, dim=1) @ F.normalize(b, dim=1).T


def _ot_permutation(cost: torch.Tensor) -> torch.Tensor:
    n = cost.size(0)
    uniform = torch.full((n,), 1.0 / n, device=cost.device)
    T: Any = pot.emd(uniform, uniform, cost.detach())
    return torch.as_tensor(cast(torch.Tensor, T).argmax(1), device=cost.device)


def reorder_by_ot(
    A: torch.Tensor,
    B: torch.Tensor,
    labels: Sequence[Hashable],
) -> tuple[torch.Tensor, torch.Tensor, list[Hashable]]:
    """Match *A*/*B* within each label group via OT, then globally shuffle.

    Returns ``(A_shuffled, B_shuffled, labels_shuffled)``.
    """
    groups = _group_by_label(labels)
    A_parts, B_parts, L_parts = [], [], []

    for lbl, idxs in groups.items():
        idx = torch.tensor(idxs, device=A.device)
        a_block, b_block = A[idx], B[idx]
        perm = _ot_permutation(_cosine_cost(a_block, b_block))
        A_parts.append(a_block)
        B_parts.append(b_block[perm])
        L_parts.extend([lbl] * len(idxs))

    A_all = torch.cat(A_parts)
    B_all = torch.cat(B_parts)
    perm_global = torch.randperm(A_all.size(0), device=A.device)
    return (
        A_all[perm_global],
        B_all[perm_global],
        [L_parts[i] for i in perm_global.tolist()],
    )


# ---------------------------------------------------------------------------
# Numpy helpers for AnnData
# ---------------------------------------------------------------------------

def _to_dense(X: Any) -> np.ndarray:
    """Convert sparse or dense AnnData.X to a dense numpy array."""
    return X.toarray() if hasattr(X, "toarray") else np.asarray(X)


# ---------------------------------------------------------------------------
# FlowDataset
# ---------------------------------------------------------------------------

def _split_adata(adata, condition_key: str, stimulation: str):
    """Split AnnData into control / stimulated subsets."""
    is_stim = adata.obs[condition_key] == stimulation
    return adata[~is_stim], adata[is_stim]


class FlowDataset(Dataset):
    """Paired (control, stimulated) dataset for Rectified-Flow training.

    Parameters
    ----------
    path : str
        Path to an h5ad file.
    cfg : TrainConfig
        Must contain at least ``cell_type_key``, ``condition_key``,
        ``stimulation``, ``type_align``, ``task_type``, and ``cell_type``.
    is_valid : bool
        If *True*, select the *validation* subset (held-out cell type in OOD,
        or the dedicated validation file in IID).
    """

    def __init__(self, path: str, cfg: TrainConfig, *, is_valid: bool = False):
        super().__init__()
        self.type_align = cfg.type_align

        adata = sc.read_h5ad(path)
        ctrl, stim = self._filter(adata, cfg, is_valid)

        self.control = _to_dense(ctrl.X)
        self.stimulated = _to_dense(stim.X)
        self.control_cell_types = ctrl.obs[cfg.cell_type_key].values
        self.stimulated_cell_types = stim.obs[cfg.cell_type_key].values

        # Pre-build per-type indices for fast same-type sampling.
        self._stim_idx_by_type: dict[Hashable, list[int]] = defaultdict(list)
        for i, ct in enumerate(self.stimulated_cell_types):
            self._stim_idx_by_type[ct].append(i)

        print(
            f"[FlowDataset] mode={'valid' if is_valid else 'train'} "
            f"task={cfg.task_type} type_align={cfg.type_align} "
            f"ctrl={len(self.control)} stim={len(self.stimulated)}"
        )

    # ---- data splitting logic ----

    @staticmethod
    def _filter(adata, cfg: TrainConfig, is_valid: bool):
        ct_key = cfg.cell_type_key
        cond_key = cfg.condition_key
        stim_label = cfg.stimulation
        cell_type = cfg.cell_type

        if cfg.task_type == "iid":
            # IID: optionally restrict to one cell type, then split ctrl/stim.
            if is_valid and cell_type not in (None, "all"):
                adata = adata[adata.obs[ct_key] == cell_type]
            return _split_adata(adata, cond_key, stim_label)

        # --- OOD ---
        if is_valid:
            # Validation: only the held-out cell type
            subset = adata[adata.obs[ct_key] == cell_type]
            return _split_adata(subset, cond_key, stim_label)

        if cfg.type_align:
            # Training: exclude the held-out cell type entirely
            subset = adata[adata.obs[ct_key] != cell_type]
        else:
            # Training: exclude only stimulated samples of the held-out type
            mask = (adata.obs[ct_key] == cell_type) & (
                adata.obs[cond_key] == stim_label
            )
            subset = adata[~mask]

        return _split_adata(subset, cond_key, stim_label)

    # ---- PyTorch Dataset interface ----

    def __len__(self) -> int:
        return len(self.control)

    def __getitem__(self, idx: int):
        ctrl = torch.as_tensor(self.control[idx], dtype=torch.float32)

        if not self.type_align:
            rand_idx = np.random.randint(0, len(self.stimulated))
            stim = torch.as_tensor(self.stimulated[rand_idx], dtype=torch.float32)
            return ctrl, stim

        cell_type = self.control_cell_types[idx]
        same_indices = self._stim_idx_by_type[cell_type]
        stim_idx = np.random.choice(same_indices)
        stim = torch.as_tensor(self.stimulated[stim_idx], dtype=torch.float32)
        return ctrl, stim, cell_type
