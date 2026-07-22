"""Raw metric math -- the single source of truth.

Everything here is a plain function operating on tensors or arrays, with no
knowledge of the :class:`~scflow.metrics.base.Metric` protocol. Both the
flow-matching evaluation (:mod:`scflow.evaluate`) and the RL reward loop
(:mod:`scflow.rl`) build on these, so a formula is written exactly once.

The energy-distance helpers come in two flavours that share one expression:

* :func:`energy_distance` -- ``no_grad``, returns a float, used as a reward
  and as an evaluation metric.
* :func:`energy_distance_differentiable` -- keeps the autograd graph, used as
  a DRaFT training objective.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from scipy import stats
from sklearn.metrics import average_precision_score, precision_recall_curve, r2_score


# ---------------------------------------------------------------------------
# Tensor helpers
# ---------------------------------------------------------------------------

def as_tensor(x: Any, device: torch.device | str | None = None) -> torch.Tensor:
    """Coerce array-like *x* to a float32 tensor, optionally moving it."""
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=torch.float32) if device is not None else x.float()
    return torch.as_tensor(np.asarray(x), device=device, dtype=torch.float32)


def check_pair(pred: torch.Tensor, target: torch.Tensor) -> None:
    """Validate that two point clouds are 2-D and gene-aligned."""
    if pred.ndim != 2 or target.ndim != 2:
        raise ValueError("target and predicted must be 2-D (n_samples, n_genes)")
    if pred.shape[1] != target.shape[1]:
        raise ValueError("target and predicted must have the same number of genes")
    if pred.shape[0] < 1 or target.shape[0] < 1:
        raise ValueError("target and predicted must each contain at least one sample")


def subsample_indices(n: int, max_n: int | None, seed: int = 0) -> np.ndarray:
    """Sorted indices selecting at most *max_n* of *n* rows, without replacement."""
    if max_n is None or n <= max_n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=max_n, replace=False))


# ---------------------------------------------------------------------------
# Energy distance
# ---------------------------------------------------------------------------

def _energy_terms(
    pred: torch.Tensor, target: torch.Tensor, target_self_term: float | torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the three expectation terms ``(E|X-Y|, E|X-X'|, E|Y-Y'|)``."""
    xy = torch.cdist(pred, target).mean()
    pp = torch.cdist(pred, pred).mean()
    if target_self_term is None:
        tt = torch.cdist(target, target).mean()
    else:
        tt = torch.as_tensor(target_self_term, device=pred.device, dtype=pred.dtype)
    return xy, pp, tt


def energy_distance(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    target_self_term: float | None = None,
) -> float:
    """Energy distance (V-statistic) between two point clouds.

    ``E(X, Y) = 2*E||X - Y|| - E||X - X'|| - E||Y - Y'||`` with ``X = pred``
    and ``Y = target``. Lower is better; ``E == 0`` iff the distributions match.

    ``target_self_term`` lets a caller supply a precomputed ``E||Y - Y'||``,
    which is constant for a fixed target and is by far the most expensive term
    when the target pool is large.
    """
    with torch.no_grad():
        xy, pp, tt = _energy_terms(pred, target, target_self_term)
        return float(2.0 * xy - pp - tt)


def energy_distance_differentiable(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    target_self_term: float | torch.Tensor | None = None,
) -> torch.Tensor:
    """Energy distance as a differentiable tensor.

    Same expression as :func:`energy_distance`, but the autograd graph through
    ``pred`` is preserved so it can be optimised directly (DRaFT). ``target``
    is treated as data.
    """
    xy, pp, tt = _energy_terms(pred, target, target_self_term)
    return 2.0 * xy - pp - tt


def target_self_distance(target: torch.Tensor) -> float:
    """``E||Y - Y'||`` for a fixed target -- the cacheable energy-distance term."""
    with torch.no_grad():
        return float(torch.cdist(target, target).mean())


# ---------------------------------------------------------------------------
# Maximum mean discrepancy
# ---------------------------------------------------------------------------

def gaussian_kernel(
    a: torch.Tensor, b: torch.Tensor, gamma: float | None = None
) -> torch.Tensor:
    a = a.flatten(start_dim=1)
    b = b.flatten(start_dim=1)
    if gamma is None:
        gamma = 1.0 / a.shape[1]
    return torch.exp(-gamma * torch.cdist(a, b) ** 2)


def mmd_distance(x: torch.Tensor, y: torch.Tensor, gamma: float | None = None) -> float:
    """Maximum Mean Discrepancy between two sample sets."""
    k_xx = gaussian_kernel(x, x, gamma).mean()
    k_yy = gaussian_kernel(y, y, gamma).mean()
    k_xy = gaussian_kernel(x, y, gamma).mean()
    return (k_xx + k_yy - 2.0 * k_xy).item()


# ---------------------------------------------------------------------------
# R^2
# ---------------------------------------------------------------------------

def r2_top_k_genes(
    mean_stim: np.ndarray, mean_pred: np.ndarray, k: int = 2000
) -> float:
    """R^2 computed on the *k* most variable genes (by stimulated mean)."""
    top_idx = np.argsort(mean_stim)[-k:]
    return float(r2_score(mean_stim[top_idx], mean_pred[top_idx]))


# ---------------------------------------------------------------------------
# AUPRC over differentially expressed genes
# ---------------------------------------------------------------------------

def compute_auprc(
    control: np.ndarray,
    target: np.ndarray,
    predicted: np.ndarray,
    *,
    p_thresh: float = 1e-10,
    lfc_thresh: float = 0.3,
    eps: float = 1e-8,
    return_curve: bool = False,
) -> dict[str, Any]:
    """AUPRC of an in-silico perturbation against in-vitro DEGs.

    Ground-truth labels are the genes that are differentially expressed between
    ``control`` and ``target`` (Welch t-test p-value below ``p_thresh`` *and*
    absolute log2 fold-change above ``lfc_thresh``). The ranking score is the
    same statistic computed between ``control`` and ``predicted``.

    Parameters
    ----------
    control : (N1, C) ndarray
        Real unperturbed expression matrix.
    target : (N2, C) ndarray
        Real perturbed expression matrix.
    predicted : (N3, C) ndarray
        Model-generated perturbed expression. Should be a sample from the
        predicted distribution, not a single mean repeated.

    Returns
    -------
    dict with ``auprc``, ``baseline_auprc``, ``n_degs`` (and the PR curve when
    ``return_curve`` is set). ``n_degs == 0`` means the metric is undefined:
    ``auprc`` is reported as 0.0 and callers should skip the sample.
    """
    control = np.asarray(control, dtype=float)
    target = np.asarray(target, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if control.ndim != 2 or target.ndim != 2 or predicted.ndim != 2:
        raise ValueError(
            "control, target and predicted must be 2-D (n_samples, n_genes)"
        )
    if control.shape[1] != target.shape[1] or control.shape[1] != predicted.shape[1]:
        raise ValueError(
            "control, target and predicted must share gene count and gene order"
        )

    n_genes = control.shape[1]

    # -- Step 1: ground-truth DEGs, in vitro target vs control --
    mean_ctrl = control.mean(axis=0)
    mean_tgt = target.mean(axis=0)

    with np.errstate(divide="ignore", invalid="ignore"):
        lfc_vitro = np.log2((mean_tgt + eps) / (mean_ctrl + eps))

    pvals_vitro = stats.ttest_ind(
        control, target, axis=0, equal_var=False, nan_policy="omit"
    ).pvalue
    pvals_vitro = np.asarray(pvals_vitro, dtype=float)
    pvals_vitro[~np.isfinite(pvals_vitro)] = 1.0

    labels = (
        (pvals_vitro < p_thresh)
        & (np.abs(lfc_vitro) > lfc_thresh)
        & np.isfinite(lfc_vitro)
    ).astype(int)

    n_degs = int(labels.sum())

    if n_degs == 0:
        out: dict[str, Any] = {"auprc": 0.0, "baseline_auprc": 0.0, "n_degs": 0}
        if return_curve:
            out.update({"precision": None, "recall": None, "thresholds": None})
        return out

    # -- Step 2: in silico ranking score --
    mean_pred = predicted.mean(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        lfc_silico = np.log2((mean_pred + eps) / (mean_ctrl + eps))

    pvals_silico = stats.ttest_ind(
        control, predicted, axis=0, equal_var=False, nan_policy="omit"
    ).pvalue
    pvals_silico = np.asarray(pvals_silico, dtype=float)
    pvals_silico[~np.isfinite(pvals_silico)] = 1.0

    sig_pred = pvals_silico < p_thresh

    # np.where avoids nan * False still producing nan.
    scores = np.where(sig_pred & np.isfinite(lfc_silico), np.abs(lfc_silico), 0.0)
    scores[~np.isfinite(scores)] = 0.0

    # -- Step 3: AUPRC --
    # average_precision_score rather than auc(recall, precision): trapezoidal
    # interpolation would over-estimate.
    out = {
        "auprc": float(average_precision_score(labels, scores)),
        "baseline_auprc": float(n_degs / n_genes),
        "n_degs": n_degs,
    }

    if return_curve:
        precision, recall, thresholds = precision_recall_curve(labels, scores)
        out.update(
            {"precision": precision, "recall": recall, "thresholds": thresholds}
        )

    return out
