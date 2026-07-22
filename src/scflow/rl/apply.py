"""Run one fixed RL configuration end to end.

Where :mod:`scflow.rl.tune` sweeps a hundred trials, this applies a single
configuration -- typically the ``best_config.json`` a study produced -- and
reports validation metrics *before and after* RL, so the effect of the
fine-tuning is measured rather than assumed.

Works for any registered metric and either algorithm::

    scflow rl apply --metric edistance --data pbmc --task_type iid
    scflow rl apply --metric auprc --data hpoly --config best_config.json
    scflow rl apply --metric edistance --algorithm draft --data pbmc

Outputs, under ``<results>/<data>/<task>/<cell_type>/``::

    models/<metric>_<algorithm>.pt          # the fine-tuned checkpoint
    rl_<metric>_<algorithm>_apply/run_config.json
    rl_<metric>_<algorithm>_apply/fm_baseline_metrics.json
    rl_<metric>_<algorithm>_apply/rl_metrics.json
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import torch

from ..config import (
    DATASETS,
    TrainConfig,
    data_path,
    output_paths,
    valid_data_path,
)
from ..dataset import FlowDataset
from ..metrics import available_metrics, get_metric
from ..utils import read_json, set_seed, write_json
from .advantages import ADVANTAGE_NORMS
from .algorithms import available_algorithms, finetune_draft, finetune_rloo
from .evaluation import evaluate_validation
from .tune import load_fm_model

#: Hyper-parameters read from a config file, per algorithm.
CONFIG_KEYS: dict[str, tuple[str, ...]] = {
    "rloo": ("G", "lr", "beta_kl", "B", "K", "sigma", "lambda_fm"),
    "draft": (
        "lr",
        "B",
        "target_B",
        "sample_steps",
        "grad_steps",
        "beta_ref",
        "lambda_fm",
    ),
}

_INT_KEYS = frozenset({"G", "B", "K", "target_B", "sample_steps", "grad_steps"})


def load_params(config_path: Path | None, algorithm: str) -> dict[str, Any]:
    """Read a ``best_config.json``-style file and return its parameter block.

    Accepts either the full study output (with a ``"params"`` key) or a bare
    parameter dict. Returns ``{}`` when no config is given, letting the
    algorithm's own defaults apply.
    """
    if config_path is None:
        return {}

    blob = read_json(config_path)
    params = blob.get("params", blob) if isinstance(blob, dict) else blob
    if not isinstance(params, dict):
        raise ValueError(f"Config {config_path} does not contain a params object")

    expected = CONFIG_KEYS[algorithm]
    missing = [k for k in expected if k not in params]
    if missing:
        raise ValueError(
            f"Config {config_path} is missing {algorithm} param(s): {missing}"
        )
    return {
        k: (int(params[k]) if k in _INT_KEYS else float(params[k])) for k in expected
    }


def build_parser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    parser = parser or argparse.ArgumentParser(
        prog="scflow rl apply",
        description="Apply one fixed RL configuration from the FM best.pt.",
    )
    parser.add_argument("--metric", default="edistance", choices=available_metrics())
    parser.add_argument("--algorithm", default="rloo", choices=available_algorithms())
    parser.add_argument("--data", required=True, choices=sorted(DATASETS))
    parser.add_argument("--task_type", default="iid", choices=["iid", "ood"])
    parser.add_argument("--cell_type", default="all")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_steps", type=int, default=500)
    parser.add_argument(
        "--config",
        default=None,
        help="Path to a best_config.json; its 'params' block overrides defaults.",
    )
    parser.add_argument("--metric_max_samples", type=int, default=2048)
    parser.add_argument("--max_target", type=int, default=4096)
    parser.add_argument(
        "--out_name", default=None, help="Defaults to rl_<metric>_<algorithm>_apply"
    )

    rloo = parser.add_argument_group("rloo options")
    rloo.add_argument(
        "--ct_batch",
        type=int,
        default=1,
        help="Cell types averaged per update; >1 targets the macro metric.",
    )
    rloo.add_argument("--advantage_norm", default="raw", choices=list(ADVANTAGE_NORMS))
    rloo.add_argument("--advantage_scale", type=float, default=1.0)
    rloo.add_argument(
        "--advantage_clip",
        type=float,
        default=0.0,
        help="Clip magnitude for advantages; 0 disables clipping.",
    )
    rloo.add_argument(
        "--checkpoint_steps",
        default="",
        help="Comma-separated fired-step numbers to also checkpoint, "
        "for post-hoc checkpoint selection (e.g. '450,500').",
    )
    return parser


def _parse_steps(raw: str) -> set[int] | None:
    if not raw.strip():
        return None
    return {int(part) for part in raw.split(",") if part.strip()}


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    metric = get_metric(args.metric)
    params = load_params(Path(args.config) if args.config else None, args.algorithm)

    spec = DATASETS[args.data]
    cfg = TrainConfig.from_dataset(
        spec,
        cell_type=args.cell_type,
        task_type=args.task_type,
        device=args.device,
        seed=args.seed,
    )
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    paths = output_paths(cfg.data_name, cfg.cell_type, cfg.task_type)
    base_ckpt = paths.models / "best.pt"
    if not base_ckpt.exists():
        raise FileNotFoundError(
            f"FM checkpoint not found: {base_ckpt}. "
            f"Run `scflow train --data {args.data}` first."
        )

    out_dir = paths.root / (
        args.out_name or f"rl_{metric.name}_{args.algorithm}_apply"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    write_json(
        out_dir / "run_config.json",
        {
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "data": args.data,
            "metric": metric.name,
            "algorithm": args.algorithm,
            "source_config": args.config,
            "params": params,
            "num_steps": args.num_steps,
            "base_ckpt": str(base_ckpt),
            "config": vars(cfg),
        },
    )

    # ---- datasets ----
    train_ds = FlowDataset(str(data_path(cfg.data_name)), cfg, is_valid=False)
    val_path = (
        valid_data_path(cfg.data_name)
        if cfg.task_type == "iid"
        else data_path(cfg.data_name)
    )
    valid_ds = FlowDataset(str(val_path), cfg, is_valid=True)

    tag = f"apply:{args.data}:{metric.name}"

    # ---- baseline, before any RL ----
    print(f"[{tag}] evaluating FM baseline")
    set_seed(args.seed)
    fm_metrics = evaluate_validation(
        load_fm_model(cfg, base_ckpt, device),
        cfg,
        valid_ds,
        metric,
        metric_max_samples=args.metric_max_samples,
        seed=args.seed,
    )
    write_json(out_dir / "fm_baseline_metrics.json", fm_metrics)
    print(f"[{tag}] FM baseline: macro {metric.name} = {fm_metrics['macro']:.4f}")

    # ---- RL fine-tune from a fresh copy of the FM model ----
    set_seed(args.seed)
    model = load_fm_model(cfg, base_ckpt, device)
    started = time.time()
    log_every = max(1, min(50, args.num_steps))

    if args.algorithm == "rloo":
        _, rl_stats = finetune_rloo(
            model,
            cfg,
            train_ds,
            metric,
            num_steps=args.num_steps,
            ct_batch=args.ct_batch,
            advantage_norm=args.advantage_norm,
            advantage_scale=args.advantage_scale,
            advantage_clip=args.advantage_clip or None,
            checkpoint_steps=_parse_steps(args.checkpoint_steps),
            max_target=args.max_target,
            out_dir=paths.models,
            seed=args.seed,
            log_every=log_every,
            **params,
        )
    else:
        _, rl_stats = finetune_draft(
            model,
            cfg,
            train_ds,
            metric,
            num_steps=args.num_steps,
            checkpoint_steps=_parse_steps(args.checkpoint_steps),
            out_dir=paths.models,
            seed=args.seed,
            log_every=log_every,
            **params,
        )

    # ---- post-RL metrics ----
    rl_metrics = evaluate_validation(
        model,
        cfg,
        valid_ds,
        metric,
        metric_max_samples=args.metric_max_samples,
        seed=args.seed,
    )
    rl_metrics["seconds"] = round(time.time() - started, 3)
    rl_metrics["rl_stats"] = rl_stats.to_dict()
    write_json(out_dir / "rl_metrics.json", rl_metrics)

    before, after = float(fm_metrics["macro"]), float(rl_metrics["macro"])
    verdict = "improved" if metric.is_better(after, before) else "did not improve"
    print(
        f"[{tag}] DONE  macro {metric.name}: {before:.4f} -> {after:.4f} "
        f"({after - before:+.4f}, {verdict})  | "
        f"r2_mean: {fm_metrics.get('r2_mean', float('nan')):.4f} -> "
        f"{rl_metrics.get('r2_mean', float('nan')):.4f}"
    )


if __name__ == "__main__":
    main()
