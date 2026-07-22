"""Centralised configuration for scflow.

All magic numbers, dataset metadata, and default hyper-parameters live here.
Override paths via environment variables SCFLOW_DATA_ROOT / SCFLOW_OUTPUT_ROOT.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

DATA_ROOT = Path(os.environ.get("SCFLOW_DATA_ROOT", "data")).expanduser()

OUTPUT_ROOT = Path(os.environ.get("SCFLOW_OUTPUT_ROOT", "results")).expanduser()


def data_path(data_name: str) -> Path:
    """Return path to the training h5ad file."""
    return DATA_ROOT / f"train_{data_name}.h5ad"


def valid_data_path(data_name: str) -> Path:
    """Return path to the held-out validation h5ad file (IID mode)."""
    return DATA_ROOT / f"valid_{data_name}.h5ad"


@dataclass(frozen=True)
class OutputPaths:
    """Structured output directory layout for a single run."""

    root: Path
    models: Path
    logs: Path
    plots: Path
    eval: Path

    def ensure(self) -> None:
        """Create all directories if they don't exist."""
        for p in (self.root, self.models, self.logs, self.plots, self.eval):
            p.mkdir(parents=True, exist_ok=True)


def output_paths(data_name: str, cell_type: str, task_type: str = "ood") -> OutputPaths:
    """Build the canonical output directory tree for one experiment."""
    if task_type == "iid":
        root = OUTPUT_ROOT / data_name / "iid" / str(cell_type)
    else:
        root = OUTPUT_ROOT / data_name / str(cell_type)
    return OutputPaths(
        root=root,
        models=root / "models",
        logs=root / "logs",
        plots=root / "plots",
        eval=root / "eval",
    )


# ---------------------------------------------------------------------------
# Dataset metadata
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DatasetSpec:
    """Immutable specification for a single-cell perturbation dataset."""

    data_name: str
    cell_type_key: str
    condition_key: str
    stimulation: str
    num_feats: int


DATASETS: dict[str, DatasetSpec] = {
    "pbmc": DatasetSpec("pbmc", "cell_type", "condition", "stimulated", 6998),
    "hpoly": DatasetSpec("hpoly", "cell_label", "condition", "Hpoly.Day10", 7000),
    "salmonella": DatasetSpec(
        "salmonella", "cell_label", "condition", "Salmonella", 7000
    ),
    "sciplex_Givinostat": DatasetSpec(
        "sciplex_Givinostat", "cell_line", "perturbation", "Givinostat (ITF2357)", 14075
    ),
    "sciplex_Dacinostat": DatasetSpec(
        "sciplex_Dacinostat", "cell_line", "perturbation", "Dacinostat (LAQ824)", 14075
    ),
    "sciplex_Flavopiridol": DatasetSpec(
        "sciplex_Flavopiridol", "cell_line", "perturbation", "Flavopiridol HCl", 14075
    ),
    "sciplex_TAK-901": DatasetSpec(
        "sciplex_TAK-901", "cell_line", "perturbation", "TAK-901", 14075
    ),
    "species": DatasetSpec("species", "species", "condition", "LPS6", 6619),
    # Stephenson 2021 COVID-19 PBMC (CELLxGENE atlas, DOI 10.1038/s41591-021-01329-2):
    # control = healthy donors, stimulated = COVID-19 patients, across immune cell types.
    "covid": DatasetSpec("covid", "cell_type", "condition", "stimulated", 7000),
}


# ---------------------------------------------------------------------------
# Training defaults
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    """All training hyper-parameters with sensible defaults."""

    # -- dataset identifiers (filled from DatasetSpec) --
    data_name: str = ""
    cell_type_key: str = ""
    condition_key: str = ""
    stimulation: str = ""
    num_feats: int = 0

    # -- run settings --
    cell_type: str = "all"
    task_type: str = "ood"            # "ood" | "iid"
    type_align: bool = True
    device: str = "cuda:0"
    seed: int = 42

    # -- optimisation --
    epochs: int = 1000
    lr: float = 1e-5
    weight_decay: float = 1e-3
    batch_size: int = 1024
    dro_epsilon: float = 0.1

    # -- evaluation --
    eval_num_steps: int = 100

    @classmethod
    def from_dataset(cls, spec: DatasetSpec, **overrides: Any) -> TrainConfig:
        """Create config pre-filled with dataset metadata + optional overrides."""
        cfg = cls(
            data_name=spec.data_name,
            cell_type_key=spec.cell_type_key,
            condition_key=spec.condition_key,
            stimulation=spec.stimulation,
            num_feats=spec.num_feats,
        )
        for k, v in overrides.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
            else:
                raise ValueError(f"Unknown config key: {k}")
        return cfg
