"""DRaFT fine-tuning: backpropagate a differentiable metric through the sampler.

Where RLOO estimates a gradient from rewards, DRaFT takes the real one. The
Euler rollout keeps its autograd graph over the final ``grad_steps``, the
metric is evaluated on the sampled cells, and the result is differentiated
straight back into the velocity field:

    loss = metric.loss(pred, ctx) + beta_ref * loss_ref + lambda_fm * loss_fm

That directness costs generality: only metrics declaring ``supports_gradient``
can be used. AUPRC cannot -- it involves a t-test and a ranking -- so it is
rejected up front rather than failing deep inside the loop.

Unlike RLOO, the target is resampled every step (``target_B`` real perturbed
cells) rather than held fixed, since here it is a training minibatch rather
than a fixed background used for reward comparisons.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rectified_flow import RectifiedFlow

from ...config import TrainConfig, output_paths
from ...dataset import FlowDataset
from ...metrics.base import Metric
from ..losses import fm_anchor_loss, reference_velocity_kl
from ..pools import build_celltype_pools, fm_batch_iterator
from ..sampler import differentiable_euler_rollout


@dataclass
class DraftStats:
    """Bookkeeping returned alongside the fine-tuned model."""

    metric: str
    steps: int = 0
    checkpoint: str = ""
    step_checkpoints: dict[int, str] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _flatten_traj(traj: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    x_k = traj["x_k"]
    t_k = traj["t_k"]
    steps, batch_size, dim = x_k.shape
    return x_k.reshape(steps * batch_size, dim), t_k.reshape(steps * batch_size)


def finetune_draft(
    model: torch.nn.Module,
    cfg: TrainConfig,
    train_ds: FlowDataset,
    metric: Metric,
    *,
    num_steps: int = 500,
    B: int = 128,
    target_B: int = 512,
    sample_steps: int = 10,
    grad_steps: int = 10,
    lr: float = 5e-7,
    beta_ref: float = 0.1,
    lambda_fm: float = 0.1,
    noise_sigma: float = 0.0,
    max_grad_norm: float = 1.0,
    checkpoint_steps: set[int] | None = None,
    log_every: int = 10,
    out_dir: Path | None = None,
    seed: int | None = None,
) -> tuple[torch.nn.Module, DraftStats]:
    """Run DRaFT fine-tuning from a flow-matching pretrained model.

    Parameters
    ----------
    model : nn.Module
        FM-pretrained velocity field. Updated in place.
    cfg : TrainConfig
        Supplies ``num_feats``, ``weight_decay``, ``batch_size`` and the default
        checkpoint directory.
    train_ds : FlowDataset
        Training dataset (``is_valid=False``).
    metric : Metric
        The objective; must have ``supports_gradient`` set.
    num_steps : int
        Optimizer updates. Unlike RLOO none are ever skipped -- a differentiable
        loss is always defined.
    B, target_B : int
        Cells sampled per step on the prediction and target side.
    sample_steps, grad_steps : int
        Euler steps taken, and how many of the trailing ones keep gradients.
        ``grad_steps == sample_steps`` is full DRaFT; smaller is DRaFT-K.
    lr, beta_ref, lambda_fm : float
        Learning rate, trust-region weight, flow-matching anchor weight.
    noise_sigma : float
        Optional rollout noise; ``0.0`` gives a deterministic sampler.
    max_grad_norm : float
        Gradient-norm clip, needed because the objective backpropagates through
        the whole sampling chain.
    checkpoint_steps : set[int] | None
        Steps at which to also save an intermediate checkpoint.
    log_every, out_dir, seed
        As in :func:`scflow.rl.algorithms.rloo.finetune_rloo`.

    Returns
    -------
    ``(model, stats)`` -- the same model (also persisted) and its
    :class:`DraftStats`.
    """
    if not metric.supports_gradient:
        raise ValueError(
            f"DRaFT needs a differentiable objective, but metric {metric.name!r} "
            f"has supports_gradient=False. Use the 'rloo' algorithm for it, or "
            f"pick a differentiable metric."
        )
    if num_steps < 1:
        raise ValueError("num_steps must be >= 1")
    if B < 1:
        raise ValueError("B must be >= 1")
    if target_B < 1:
        raise ValueError("target_B must be >= 1")

    device = next(model.parameters()).device
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    # ---- frozen reference policy ----
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    rect_flow = RectifiedFlow(
        data_shape=(cfg.num_feats,),
        velocity_field=model,
        device=device,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=cfg.weight_decay
    )

    train_cts, ctrl_pools, stim_pools = build_celltype_pools(train_ds)

    # ---- output dir ----
    if out_dir is None:
        paths = output_paths(cfg.data_name, cfg.cell_type, cfg.task_type)
        paths.ensure()
        out_dir = paths.models
    else:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

    tag = f"{metric.name}-draft"
    print(
        f"[{tag}] start: train_cts={len(train_cts)} num_steps={num_steps} "
        f"B={B} target_B={target_B} sample_steps={sample_steps} "
        f"grad_steps={grad_steps} lr={lr} beta_ref={beta_ref} "
        f"lambda_fm={lambda_fm} noise_sigma={noise_sigma}"
    )

    model.eval()
    fm_iter = fm_batch_iterator(train_ds, cfg.batch_size, device)

    stats = DraftStats(
        metric=metric.name,
        params={
            "num_steps": num_steps,
            "B": B,
            "target_B": target_B,
            "sample_steps": sample_steps,
            "grad_steps": grad_steps,
            "lr": lr,
            "beta_ref": beta_ref,
            "lambda_fm": lambda_fm,
            "noise_sigma": noise_sigma,
            "max_grad_norm": max_grad_norm,
        },
    )

    for step in range(1, num_steps + 1):
        ct = train_cts[int(rng.integers(0, len(train_cts)))]

        ctrl_pool = ctrl_pools[ct]
        stim_pool = stim_pools[ct]
        x0 = torch.as_tensor(
            ctrl_pool[rng.integers(0, len(ctrl_pool), size=B)],
            device=device,
            dtype=torch.float32,
        )
        target = stim_pool[rng.integers(0, len(stim_pool), size=target_B)]

        # Fresh target minibatch each step, so its context is rebuilt each step.
        ctx = metric.prepare_target(
            target,
            ctrl_pool if metric.needs_control else None,
            device=device,
        )

        pred, traj = differentiable_euler_rollout(
            model, x0, sample_steps, grad_steps, device, noise_sigma=noise_sigma
        )
        loss_metric = metric.loss(pred, ctx)

        x_flat, t_flat = _flatten_traj(traj)
        loss_ref = reference_velocity_kl(model, ref_model, x_flat, t_flat)

        ctrl_fm, stim_fm = next(fm_iter)
        loss_fm = fm_anchor_loss(rect_flow, ctrl_fm, stim_fm)

        loss = loss_metric + beta_ref * loss_ref + lambda_fm * loss_fm

        optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

        stats.steps = step

        if step == 1 or step % log_every == 0:
            print(
                f"[{tag}] step={step:5d} ct={ct!s:>16s} "
                f"loss={float(loss.detach()):+.4e} "
                f"{metric.name}={float(loss_metric.detach()):+.4e} "
                f"ref={float(loss_ref.detach()):.4e} "
                f"fm={float(loss_fm.detach()):.4e} "
                f"grad_norm={float(grad_norm):.4e}"
            )

        if checkpoint_steps and step in checkpoint_steps:
            step_ckpt = out_dir / f"{metric.name}_draft_step{step}.pt"
            torch.save(model.state_dict(), step_ckpt)
            stats.step_checkpoints[step] = str(step_ckpt)
            print(f"[{tag}] checkpoint step={step} -> {step_ckpt}")

    ckpt_path = out_dir / f"{metric.name}_draft.pt"
    torch.save(model.state_dict(), ckpt_path)
    stats.checkpoint = str(ckpt_path)
    print(f"[{tag}] done: steps={num_steps} saved -> {ckpt_path}")
    return model, stats
