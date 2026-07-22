"""Core training loop for Rectified-Flow with DRO weighting."""

from __future__ import annotations

import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from rectified_flow import RectifiedFlow

from .config import TrainConfig, data_path, output_paths, valid_data_path
from .dataset import FlowDataset
from .models import CellUnet
from .utils import append_csv_row, plot_losses, write_json


def _dro_weights(loss_vec: torch.Tensor, epsilon: float) -> torch.Tensor:
    """Distributionally-robust optimisation: up-weight harder samples."""
    w = torch.exp(loss_vec / epsilon)
    return w / w.sum()


def train(cfg: TrainConfig) -> tuple[torch.nn.Module, float]:
    """Train a Rectified-Flow model and return ``(model, best_val_loss)``.

    The function handles:
    - Dataset construction (train + validation splits).
    - Model initialisation.
    - DRO-weighted optimisation loop.
    - Checkpoint saving (``best.pt`` / ``last.pt``).
    - Loss-curve plotting.

    At the end the best checkpoint is reloaded into *model* before returning.
    """
    # ---- paths ----
    train_path = data_path(cfg.data_name)
    val_path = valid_data_path(cfg.data_name) if cfg.task_type == "iid" else train_path

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    # ---- data ----
    train_ds = FlowDataset(str(train_path), cfg, is_valid=False)
    valid_ds = FlowDataset(str(val_path), cfg, is_valid=True)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    valid_loader = DataLoader(valid_ds, batch_size=cfg.batch_size, shuffle=False)

    # ---- model ----
    model = CellUnet(cfg.num_feats).to(device)
    rect_flow = RectifiedFlow(
        data_shape=(cfg.num_feats,),
        velocity_field=model,
        device=device,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    # ---- output dirs ----
    out = output_paths(cfg.data_name, cfg.cell_type, cfg.task_type)
    out.ensure()

    write_json(out.logs / "config.json", {
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": vars(cfg),
    })

    # ---- training loop ----
    train_hist: list[float] = []
    valid_hist: list[float] = []
    best_val = float("inf")
    csv_path = out.logs / "train_log.csv"
    csv_header = ["epoch", "train_loss", "val_loss", "seconds"]

    for epoch in tqdm(range(cfg.epochs), desc=f"Training [{cfg.cell_type}]"):
        t0 = time.time()

        # -- train --
        model.train()
        epoch_losses: list[float] = []
        for batch in train_loader:
            ctrl, stim = batch[0].to(device), batch[1].to(device)

            loss_vec = rect_flow.get_loss(x_0=ctrl, x_1=stim)
            with torch.no_grad():
                weights = _dro_weights(loss_vec.detach(), cfg.dro_epsilon)
            loss = (weights * loss_vec).sum()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())

        train_loss = float(np.mean(epoch_losses))
        train_hist.append(train_loss)

        # -- validate --
        model.eval()
        val_losses: list[float] = []
        with torch.no_grad():
            for batch in valid_loader:
                ctrl, stim = batch[0].to(device), batch[1].to(device)
                vloss = rect_flow.get_loss(x_0=ctrl, x_1=stim)
                val_losses.append(vloss.mean().item())

        val_loss = float(np.mean(val_losses))
        valid_hist.append(val_loss)

        append_csv_row(csv_path, csv_header, [epoch + 1, train_loss, val_loss, round(time.time() - t0, 3)])

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), out.models / "best.pt")

    # -- save last & plot --
    torch.save(model.state_dict(), out.models / "last.pt")
    plot_losses(train_hist, valid_hist, out.plots / "loss.png")

    # -- reload best --
    best_ckpt = out.models / "best.pt"
    if best_ckpt.exists():
        model.load_state_dict(torch.load(best_ckpt, map_location=device))
        print(f"Loaded best checkpoint (val_loss={best_val:.6f})")
    else:
        print("Warning: best.pt not found, returning last model state.")

    return model, best_val
