"""Velocity-field network for Rectified Flow on single-cell data.

The main architecture is :class:`CellUnet`, a U-Net-like MLP with
time-conditioned residual blocks and skip connections.
"""

from __future__ import annotations

import math

import einx
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Time embedding
# ---------------------------------------------------------------------------

class SinusoidalPosEmb(nn.Module):
    """Sinusoidal positional encoding for scalar timesteps."""

    def __init__(self, dim: int, theta: float = 10_000.0):
        super().__init__()
        self.dim = dim
        self.theta = theta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            torch.arange(half, device=x.device) * -(math.log(self.theta) / (half - 1))
        )
        emb = einx.multiply("i, j -> i j", x, freqs)
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class TimeEmbedding(nn.Module):
    """Learnable time encoding: sinusoidal -> 2-layer MLP."""

    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            SinusoidalPosEmb(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.net(t)


# ---------------------------------------------------------------------------
# Residual block
# ---------------------------------------------------------------------------

class ResidualBlock(nn.Module):
    """Linear layer + LayerNorm + time-conditioned modulation."""

    def __init__(self, in_features: int, out_features: int, cond_dim: int):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)
        self.norm = nn.LayerNorm(out_features)
        self.time_proj = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, out_features))
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.fc(x) + self.time_proj(t_emb)
        return self.act(self.norm(h))


# ---------------------------------------------------------------------------
# Main velocity field
# ---------------------------------------------------------------------------

class CellUnet(nn.Module):
    """U-Net-like MLP velocity field for Rectified Flow.

    Architecture::

        input_dim -> 1024 -> 512 -> 256  (down)
                     1024 <- 512 <- 256  (up, with skip connections)
        1024 -> 1024 -> input_dim        (projection head)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, ...] = (1024, 512, 256),
        dropout: float = 0.3,
    ):
        super().__init__()
        h = list(hidden_dims)
        self.time_emb = TimeEmbedding(h[0])

        # Down path
        self.down = nn.ModuleList()
        self.down.append(ResidualBlock(input_dim, h[0], h[0]))
        for i in range(len(h) - 1):
            self.down.append(ResidualBlock(h[i], h[i + 1], h[0]))

        # Up path (reverse, with skip connections)
        self.up = nn.ModuleList()
        for i in reversed(range(len(h) - 1)):
            self.up.append(ResidualBlock(h[i + 1], h[i], h[0]))

        # Output projection
        self.head = nn.Sequential(
            nn.Linear(h[0], h[1] * 2),
            nn.LayerNorm(h[1] * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(h[1] * 2, input_dim),
        )

    def forward(self, x: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        t = self.time_emb(times.float())
        x = x.float()

        skips: list[torch.Tensor] = []
        for layer in self.down:
            x = layer(x, t)
            skips.append(x)
        skips.pop()  # deepest level has no matching skip

        for layer in self.up:
            x = layer(x, t) + skips.pop()

        return self.head(x)
