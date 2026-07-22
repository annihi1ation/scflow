"""Euler rollouts through the velocity field, in two flavours.

REINFORCE-style algorithms (:mod:`scflow.rl.algorithms.rloo`) need a
*stochastic* rollout: data collection runs under ``torch.no_grad``, recording
``(x_k, x_next, t_k)`` triples that the loss step later replays under gradient
tracking via :func:`gaussian_step_log_prob`.

Gradient-based algorithms (:mod:`scflow.rl.algorithms.draft`) instead need a
*differentiable* rollout that keeps the graph through the final steps, so the
objective can be backpropagated straight into the sampled cells.

Both assume the policy ``model`` is already in ``eval()`` mode so dropout is
disabled -- gradients still flow because parameter ``requires_grad`` flags are
untouched.
"""

from __future__ import annotations

import math

import torch


def stochastic_euler_rollout(
    model: torch.nn.Module,
    x0: torch.Tensor,
    K: int,
    sigma: float,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Run K stochastic Euler steps from x_0 toward x_1 over t in [0, 1].

    Step rule (with h = 1/K, t_k = k * h)::

        v       = v_theta(x_k, t_k)
        mean    = x_k + h * v
        x_next  = mean + sigma * sqrt(h) * eps,    eps ~ N(0, I)

    Parameters
    ----------
    model : nn.Module
        Velocity field. Must already be in eval() mode (caller's job).
    x0 : Tensor (B, D)
        Initial state.
    K : int
        Number of Euler steps.
    sigma : float
        Stochastic noise scale.
    device : torch.device
        Device for time tensors.

    Returns
    -------
    x_final : Tensor (B, D)
        Final state after K steps.
    traj : dict
        x_k    : Tensor (K, B, D)  -- state at each step start
        x_next : Tensor (K, B, D)  -- state at each step end
        t_k    : Tensor (K,)       -- per-step scalar time
    """
    B, _ = x0.shape
    h = 1.0 / K

    x_k_list: list[torch.Tensor] = []
    x_next_list: list[torch.Tensor] = []
    t_k_list: list[float] = []

    x = x0
    with torch.no_grad():
        for k in range(K):
            t_scalar = k * h
            t_batch = torch.full((B,), t_scalar, device=device, dtype=x.dtype)
            v = model(x, t_batch)
            mean = x + h * v
            eps = torch.randn_like(x)
            x_next = mean + sigma * math.sqrt(h) * eps

            x_k_list.append(x)
            x_next_list.append(x_next)
            t_k_list.append(t_scalar)

            x = x_next

    traj = {
        "x_k": torch.stack(x_k_list, dim=0),        # (K, B, D)
        "x_next": torch.stack(x_next_list, dim=0),  # (K, B, D)
        "t_k": torch.tensor(t_k_list, device=device, dtype=x0.dtype),  # (K,)
    }
    return x, traj


def gaussian_step_log_prob(
    model: torch.nn.Module,
    x_k: torch.Tensor,
    x_next: torch.Tensor,
    t_k: torch.Tensor,
    h: float,
    sigma: float,
) -> torch.Tensor:
    """Re-evaluate one-step log prob with current model parameters.

    Gradients flow through the ``v_theta(x_k, t_k)`` evaluation. The log prob
    is gene-meaned (not summed) so its magnitude does not scale with
    ``num_genes``.

    Parameters
    ----------
    model : nn.Module
        Policy velocity field. Caller must keep it in eval() (no dropout).
    x_k, x_next : Tensor (N, D)
    t_k : Tensor (N,)
    h, sigma : float

    Returns
    -------
    Tensor (N,) -- per-(step, sample) Gaussian log prob, gene-mean.
    """
    v = model(x_k, t_k)
    mean = x_k + h * v
    var = sigma ** 2 * h
    return -((x_next - mean) ** 2).mean(dim=-1) / (2.0 * var)


def differentiable_euler_rollout(
    model: torch.nn.Module,
    x0: torch.Tensor,
    sample_steps: int,
    grad_steps: int,
    device: torch.device,
    *,
    noise_sigma: float = 0.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Run an Euler rollout with gradients through the final ``grad_steps``.

    Full DRaFT is ``grad_steps == sample_steps``. DRaFT-K is implemented by
    running the prefix under ``no_grad`` and detaching the state before the
    differentiable suffix.

    Returns
    -------
    x_final : Tensor (B, D)
        Final state, still attached to the autograd graph.
    traj : dict
        x_k : Tensor (grad_steps, B, D) -- detached states of the differentiable suffix
        t_k : Tensor (grad_steps, B)    -- matching times
    """
    if sample_steps < 1:
        raise ValueError("sample_steps must be >= 1")
    if grad_steps < 1:
        raise ValueError("grad_steps must be >= 1")
    if grad_steps > sample_steps:
        raise ValueError("grad_steps must be <= sample_steps")

    x = x0.to(device=device, dtype=torch.float32)
    h = 1.0 / sample_steps
    prefix_steps = sample_steps - grad_steps

    def _step(x_t: torch.Tensor, k: int) -> torch.Tensor:
        t = torch.full((x_t.shape[0],), k * h, device=device, dtype=x_t.dtype)
        v = model(x_t, t)
        x_next = x_t + h * v
        if noise_sigma > 0.0:
            x_next = x_next + noise_sigma * math.sqrt(h) * torch.randn_like(x_t)
        return x_next

    with torch.no_grad():
        for k in range(prefix_steps):
            x = _step(x, k)

    if prefix_steps > 0:
        x = x.detach()

    x_k: list[torch.Tensor] = []
    t_k: list[torch.Tensor] = []
    for k in range(prefix_steps, sample_steps):
        t = torch.full((x.shape[0],), k * h, device=device, dtype=x.dtype)
        x_k.append(x.detach())
        t_k.append(t.detach())

        v = model(x, t)
        x = x + h * v
        if noise_sigma > 0.0:
            x = x + noise_sigma * math.sqrt(h) * torch.randn_like(x)

    traj = {
        "x_k": torch.stack(x_k, dim=0),
        "t_k": torch.stack(t_k, dim=0),
    }
    return x, traj
