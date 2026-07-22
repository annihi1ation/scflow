"""Flow-matching pretraining: train a velocity field, then evaluate it.

This is the stage that produces ``models/best.pt``, the checkpoint every RL
command starts from.

In OOD mode one model is trained per cell type, each holding that cell type out
entirely (leave-one-cell-type-out). In IID mode a single model is trained on
all cell types and scored on a dedicated validation file.
"""

from __future__ import annotations

import argparse

import scanpy as sc

from .config import DATASETS, DatasetSpec, TrainConfig, data_path, output_paths, valid_data_path
from .dataset import FlowDataset
from .evaluate import evaluate
from .trainer import train


def _get_cell_types(spec: DatasetSpec) -> list[str]:
    """Load the h5ad once and return sorted unique cell-type labels."""
    adata = sc.read_h5ad(str(data_path(spec.data_name)))
    return sorted(adata.obs[spec.cell_type_key].unique().tolist())


def run_one(spec: DatasetSpec, cell_type: str, args: argparse.Namespace) -> None:
    """Train + evaluate one (dataset, cell_type) experiment."""
    cfg = TrainConfig.from_dataset(
        spec,
        cell_type=cell_type,
        task_type=args.task_type,
        device=args.device,
        epochs=args.epochs,
        seed=args.seed,
    )

    print(f"\n{'=' * 60}")
    print(f"  Dataset : {cfg.data_name}")
    print(f"  CellType: {cfg.cell_type}")
    print(f"  Task    : {cfg.task_type}")
    print(f"{'=' * 60}")

    model, best_val = train(cfg)

    # Validation source: the held-out cell type of the training file (OOD),
    # or the dedicated validation file (IID).
    eval_path = (
        data_path(cfg.data_name)
        if cfg.task_type == "ood"
        else valid_data_path(cfg.data_name)
    )
    eval_ds = FlowDataset(str(eval_path), cfg, is_valid=True)

    paths = output_paths(cfg.data_name, cfg.cell_type, cfg.task_type)
    evaluate(model, cfg, eval_ds, paths, best_val_loss=best_val)


def build_parser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    parser = parser or argparse.ArgumentParser(
        prog="scflow train",
        description="Flow-matching pretraining + evaluation.",
    )
    parser.add_argument(
        "--data",
        default="pbmc",
        help="Dataset name (key in DATASETS) or 'all' to run every dataset.",
    )
    parser.add_argument(
        "--task_type",
        default="ood",
        choices=["ood", "iid"],
        help="'ood' = leave-one-cell-type-out; 'iid' = standard train/val split.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    if args.data == "all":
        specs = list(DATASETS.values())
    elif args.data in DATASETS:
        specs = [DATASETS[args.data]]
    else:
        raise ValueError(
            f"Unknown dataset '{args.data}'. "
            f"Available: {sorted(DATASETS)} or 'all'."
        )

    for spec in specs:
        if args.task_type == "ood":
            cell_types = _get_cell_types(spec)
            print(
                f"\n[{spec.data_name}] OOD mode - "
                f"{len(cell_types)} cell types: {cell_types}"
            )
            for ct in cell_types:
                run_one(spec, ct, args)
        else:
            run_one(spec, "all", args)


if __name__ == "__main__":
    main()
