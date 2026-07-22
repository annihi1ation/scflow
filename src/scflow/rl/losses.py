"""Loss terms shared by the RL fine-tuning algorithms.

Every algorithm in :mod:`scflow.rl.algorithms` optimises a weighted sum of

1. a task term -- the metric-driven objective (REINFORCE surrogate for RLOO,
   ``metric.loss`` for DRaFT),
2. :func:`reference_velocity_kl` -- a trust region keeping the policy close to
   the frozen flow-matching reference,
3. :func:`fm_anchor_loss` -- the original flow-matching loss, so the model does
   not forget how to map control cells to perturbed ones while chasing reward.
"""

from __future__ import annotations

import torch


def reinforce_rloo_loss(
    logp_theta: torch.Tensor,
    advantages: torch.Tensor,
) -> torch.Tensor:
    """Pure REINFORCE-RLOO policy loss (no PPO ratio, no clipping).

    Parameters
    ----------
    logp_theta : Tensor (G, K, B)
        Per-(rollout, step, sample) log prob, recomputed with grads.
    advantages : Tensor (G,)
        RLOO advantages, broadcast across (K, B). Detached internally.
    """
    A = advantages.detach()[:, None, None]
    return -(logp_theta * A).mean()


def reference_velocity_kl(
    model: torch.nn.Module,
    ref_model: torch.nn.Module,
    x_flat: torch.Tensor,
    t_flat: torch.Tensor,
) -> torch.Tensor:
    """Mean squared velocity drift from the frozen reference policy.

    Equivalent to ``((v - v_ref) ** 2).sum(dim=-1).mean() / num_genes``;
    by using ``.mean()`` over the full (N, D) tensor we avoid an explicit
    division.
    """
    x = x_flat.detach()
    t = t_flat.detach()
    v = model(x, t)
    with torch.no_grad():
        v_ref = ref_model(x, t)
    return ((v - v_ref) ** 2).mean()


def fm_anchor_loss(rect_flow, ctrl: torch.Tensor, stim: torch.Tensor) -> torch.Tensor:
    """Plain Rectified-Flow matching loss (mean over the batch)."""
    return rect_flow.get_loss(x_0=ctrl, x_1=stim).mean()
