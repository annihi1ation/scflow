"""REINFORCE-RLOO fine-tuning of a Rectified-Flow policy, driven by any metric.

The policy is rolled out stochastically G times per cell type; each rollout
block gets a leave-one-out advantage measuring how much it improved the pooled
prediction (see :mod:`scflow.rl.advantages`). The update is

    loss = loss_rl + beta_kl * loss_kl + lambda_fm * loss_fm

where ``loss_rl`` is the REINFORCE surrogate, ``loss_kl`` a trust region
against the frozen flow-matching reference, and ``loss_fm`` the original
flow-matching anchor.

Nothing here mentions a specific metric. Energy distance is minimised and
AUPRC is maximised, but both reach this loop through
:meth:`scflow.metrics.base.Metric.reward`, which always points "up".
Metrics that are undefined for a given sample (AUPRC with no ground-truth
DEGs) report that through the skip path rather than a sentinel score.

Multi-cell-type updates are available through ``ct_batch``: with ``ct_batch=1``
each update uses a single randomly chosen cell type; with larger values the RL
and KL terms are averaged over several cell types per step, which optimises the
macro-averaged metric more directly.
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
from ...metrics.base import Metric, TargetContext
from ..advantages import rloo_advantages, transform_advantages
from ..losses import fm_anchor_loss, reference_velocity_kl, reinforce_rloo_loss
from ..pools import build_target_contexts, fm_batch_iterator
from ..sampler import gaussian_step_log_prob, stochastic_euler_rollout


@dataclass
class RLOOStats:
    """Bookkeeping returned alongside the fine-tuned model."""

    metric: str
    fired: int = 0
    attempts: int = 0
    skipped_updates: int = 0
    skipped_celltypes: int = 0
    checkpoint: str = ""
    step_checkpoints: dict[int, str] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _celltype_step(
    *,
    model: torch.nn.Module,
    ref_model: torch.nn.Module,
    metric: Metric,
    ctx: TargetContext,
    ctrl_pool: np.ndarray,
    rng: np.random.Generator,
    device: torch.device,
    G: int,
    B: int,
    K: int,
    sigma: float,
    advantage_norm: str,
    advantage_scale: float,
    advantage_clip: float | None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]] | None:
    """Collect G rollouts for one cell type and build its RL + KL losses.

    Returns ``None`` when the reward is unusable for this cell type, so the
    caller can skip it without polluting the update.
    """
    idx = rng.integers(0, len(ctrl_pool), size=B)
    x0 = torch.as_tensor(ctrl_pool[idx], device=device, dtype=torch.float32)

    blocks: list[torch.Tensor] = []
    x_k_stack: list[torch.Tensor] = []
    x_next_stack: list[torch.Tensor] = []
    t_k_stack: list[torch.Tensor] = []
    for _ in range(G):
        x_final, traj = stochastic_euler_rollout(model, x0, K, sigma, device)
        blocks.append(x_final)
        x_k_stack.append(traj["x_k"])
        x_next_stack.append(traj["x_next"])
        t_k_stack.append(traj["t_k"])

    result = rloo_advantages(metric, ctx, blocks)
    if result.advantages is None or result.deltas is None:
        return None

    advantages = transform_advantages(
        result.advantages,
        advantage_norm=advantage_norm,
        advantage_scale=advantage_scale,
        advantage_clip=advantage_clip,
    )

    # Stack trajectories: (G, K, B, D) and (G, K).
    x_k_all = torch.stack(x_k_stack, dim=0).detach()
    x_next_all = torch.stack(x_next_stack, dim=0).detach()
    t_k_all = torch.stack(t_k_stack, dim=0).detach()

    G_, K_, B_, D_ = x_k_all.shape
    x_k_flat = x_k_all.reshape(G_ * K_ * B_, D_)
    x_next_flat = x_next_all.reshape(G_ * K_ * B_, D_)
    # Broadcast t_k from (G, K) -> (G, K, B) -> (G*K*B,)
    t_k_flat = t_k_all.unsqueeze(-1).expand(G_, K_, B_).reshape(G_ * K_ * B_)

    # Recompute logp with grads (model stays in eval -> no dropout).
    logp_flat = gaussian_step_log_prob(
        model, x_k_flat, x_next_flat, t_k_flat, 1.0 / K, sigma
    )
    logp_theta = logp_flat.reshape(G_, K_, B_)

    loss_rl = reinforce_rloo_loss(logp_theta, advantages)
    loss_kl = reference_velocity_kl(model, ref_model, x_k_flat, t_k_flat)

    stats = {
        "metric_value": float(result.metric_value or 0.0),
        "mean_delta": float(result.deltas.mean()),
        "std_delta": float(result.deltas.std()),
        "mean_advantage": float(advantages.mean()),
        "std_advantage": float(advantages.std()),
    }
    return loss_rl, loss_kl, stats


def finetune_rloo(
    model: torch.nn.Module,
    cfg: TrainConfig,
    train_ds: FlowDataset,
    metric: Metric,
    *,
    num_steps: int = 500,
    G: int = 4,
    B: int = 128,
    K: int = 10,
    sigma: float = 0.05,
    lr: float = 1e-6,
    beta_kl: float = 1.0,
    lambda_fm: float = 0.1,
    ct_batch: int = 1,
    advantage_norm: str = "raw",
    advantage_scale: float = 1.0,
    advantage_clip: float | None = None,
    max_target: int = 4096,
    checkpoint_steps: set[int] | None = None,
    log_every: int = 10,
    out_dir: Path | None = None,
    seed: int | None = None,
    max_attempts: int | None = None,
) -> tuple[torch.nn.Module, RLOOStats]:
    """Run REINFORCE-RLOO fine-tuning from a flow-matching pretrained model.

    Parameters
    ----------
    model : nn.Module
        FM-pretrained ``CellUnet``-style velocity field. Updated in place.
    cfg : TrainConfig
        Supplies ``num_feats``, ``weight_decay``, ``batch_size`` and the default
        checkpoint directory.
    train_ds : FlowDataset
        Training dataset (``is_valid=False``); in OOD mode the held-out cell
        type is already excluded.
    metric : Metric
        The objective. Its ``reward`` drives the advantages, and its ``name``
        determines the checkpoint filename.
    num_steps : int
        Optimizer updates that actually fire; skipped reward steps are retried.
    G, B, K, sigma, lr, beta_kl, lambda_fm
        Rollouts per step, cells per rollout, Euler steps, rollout noise,
        learning rate, trust-region weight, flow-matching anchor weight.
    ct_batch : int
        Cell types averaged into a single update. ``1`` optimises one randomly
        chosen cell type per step; larger values target the macro average.
    advantage_norm, advantage_scale, advantage_clip
        Advantage post-processing; see
        :func:`scflow.rl.advantages.transform_advantages`.
    max_target : int
        Cap on real perturbed cells per cell type when computing the reward,
        subsampled once at setup. Bounds the O(N^2 D) pairwise cost.
    checkpoint_steps : set[int] | None
        Fired-step numbers at which to also save an intermediate checkpoint,
        for post-hoc checkpoint selection on validation.
    log_every : int
        Print metrics every N updates that actually fire.
    out_dir : Path | None
        Where to save ``<metric>_rloo.pt``. Defaults to the canonical models
        directory from :func:`scflow.config.output_paths`.
    seed : int | None
        Seed for the RL sampling path and FM anchor batches.
    max_attempts : int | None
        Safety cap on total reward-collection attempts. Defaults to a generous
        multiple of ``num_steps``.

    Returns
    -------
    ``(model, stats)`` -- the same model (also persisted to disk) and its
    :class:`RLOOStats`.
    """
    if ct_batch < 1:
        raise ValueError("ct_batch must be >= 1")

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

    # ---- FM helper (reuses model under the hood) ----
    rect_flow = RectifiedFlow(
        data_shape=(cfg.num_feats,),
        velocity_field=model,
        device=device,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=cfg.weight_decay
    )

    # ---- per-cell-type fixed backgrounds ----
    contexts, ctrl_pools = build_target_contexts(
        metric, train_ds, device, max_target=max_target, seed=seed
    )
    train_cts = list(contexts)

    # ---- output dir ----
    if out_dir is None:
        paths = output_paths(cfg.data_name, cfg.cell_type, cfg.task_type)
        paths.ensure()
        out_dir = paths.models
    else:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

    tag = f"{metric.name}-rloo"
    print(
        f"[{tag}] start: train_cts={len(train_cts)} num_steps={num_steps} "
        f"G={G} B={B} K={K} sigma={sigma} lr={lr} beta_kl={beta_kl} "
        f"lambda_fm={lambda_fm} ct_batch={ct_batch} max_target={max_target} "
        f"advantage_norm={advantage_norm} advantage_scale={advantage_scale} "
        f"advantage_clip={advantage_clip}"
    )

    # eval() during RL: disable dropout but keep gradients flowing.
    model.eval()

    fm_iter = fm_batch_iterator(train_ds, cfg.batch_size, device)
    if max_attempts is None:
        max_attempts = max(num_steps * 10, num_steps + 1000)

    stats = RLOOStats(
        metric=metric.name,
        params={
            "num_steps": num_steps,
            "G": G,
            "B": B,
            "K": K,
            "sigma": sigma,
            "lr": lr,
            "beta_kl": beta_kl,
            "lambda_fm": lambda_fm,
            "ct_batch": ct_batch,
            "advantage_norm": advantage_norm,
            "advantage_scale": advantage_scale,
            "advantage_clip": advantage_clip,
            "max_target": max_target,
        },
    )

    while stats.fired < num_steps and stats.attempts < max_attempts:
        n_ct = min(ct_batch, len(train_cts))
        selected = [
            train_cts[int(i)]
            for i in rng.choice(len(train_cts), size=n_ct, replace=False)
        ]

        rl_losses: list[torch.Tensor] = []
        kl_losses: list[torch.Tensor] = []
        ct_stats: list[dict[str, float]] = []
        ct_names: list[str] = []
        for ct in selected:
            out = _celltype_step(
                model=model,
                ref_model=ref_model,
                metric=metric,
                ctx=contexts[ct],
                ctrl_pool=ctrl_pools[ct],
                rng=rng,
                device=device,
                G=G,
                B=B,
                K=K,
                sigma=sigma,
                advantage_norm=advantage_norm,
                advantage_scale=advantage_scale,
                advantage_clip=advantage_clip,
            )
            if out is None:
                stats.skipped_celltypes += 1
                continue
            loss_rl_ct, loss_kl_ct, ct_stat = out
            rl_losses.append(loss_rl_ct)
            kl_losses.append(loss_kl_ct)
            ct_stats.append(ct_stat)
            ct_names.append(str(ct))

        stats.attempts += 1
        if not rl_losses:
            stats.skipped_updates += 1
            continue

        loss_rl = torch.stack(rl_losses).mean()
        loss_kl = torch.stack(kl_losses).mean()

        ctrl_fm, stim_fm = next(fm_iter)
        loss_fm = fm_anchor_loss(rect_flow, ctrl_fm, stim_fm)

        loss = loss_rl + beta_kl * loss_kl + lambda_fm * loss_fm

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        stats.fired += 1

        if stats.fired == 1 or stats.fired % log_every == 0:
            mean_value = float(np.mean([s["metric_value"] for s in ct_stats]))
            mean_delta = float(np.mean([s["mean_delta"] for s in ct_stats]))
            std_delta = float(np.mean([s["std_delta"] for s in ct_stats]))
            print(
                f"[{tag}] attempt={stats.attempts:5d} fired={stats.fired:5d} "
                f"skipped={stats.skipped_updates:5d} "
                f"cts={','.join(ct_names)} {metric.name}={mean_value:.4f} "
                f"mean_delta={mean_delta:+.4f} std_delta={std_delta:.4f} "
                f"loss_rl={float(loss_rl.detach()):+.4f} "
                f"loss_kl={float(loss_kl.detach()):.4e} "
                f"loss_fm={float(loss_fm.detach()):.4e}"
            )

        if checkpoint_steps and stats.fired in checkpoint_steps:
            step_ckpt = out_dir / f"{metric.name}_rloo_step{stats.fired}.pt"
            torch.save(model.state_dict(), step_ckpt)
            stats.step_checkpoints[stats.fired] = str(step_ckpt)
            print(f"[{tag}] checkpoint step={stats.fired} -> {step_ckpt}")

    if stats.fired < num_steps:
        raise RuntimeError(
            f"{tag} stopped before reaching num_steps: fired={stats.fired}, "
            f"skipped_updates={stats.skipped_updates}, "
            f"skipped_celltypes={stats.skipped_celltypes}, "
            f"attempts={stats.attempts}, target={num_steps}, "
            f"max_attempts={max_attempts}"
        )

    ckpt_path = out_dir / f"{metric.name}_rloo.pt"
    torch.save(model.state_dict(), ckpt_path)
    stats.checkpoint = str(ckpt_path)
    print(
        f"[{tag}] done: fired={stats.fired} "
        f"skipped_updates={stats.skipped_updates} "
        f"skipped_ct={stats.skipped_celltypes} saved -> {ckpt_path}"
    )
    return model, stats
