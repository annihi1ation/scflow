"""Hyper-parameter study for RLOO fine-tuning, under any metric.

Deliberately dependency-free -- no Optuna, just three deterministic phases:

1. **coverage** (trials 0-72): a structured sweep of ``(G, lr, beta_kl)``,
   ordered so configurations near the middle of each range run first.
2. **refine** (trials 73-95): single-step neighbours of the best coverage
   configurations.
3. **repeat** (trials 96-99): re-runs of the leaders under fresh seeds, so the
   winner is not just a lucky draw.

The study is metric-agnostic. Which direction counts as "better", and how close
two configurations must be to count as tied, both come from the metric via
``higher_is_better`` and ``tie_break_bucket``. Ties break on the other
registered metrics, then on smaller ``beta_kl``, then smaller ``G``.

Trials are resumable: a trial whose ``metrics.json`` already exists is loaded
rather than re-run.

Usage
-----
    scflow rl tune --metric edistance --data pbmc --task_type iid --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..config import (
    DATASETS,
    TrainConfig,
    data_path,
    output_paths,
    valid_data_path,
)
from ..dataset import FlowDataset
from ..metrics import REGISTRY, available_metrics, get_metric
from ..metrics.base import Metric
from ..models import CellUnet
from ..utils import read_json, set_seed, write_json
from .algorithms import finetune_rloo
from .evaluation import evaluate_validation

G_CANDIDATES = [3, 4, 6, 8]
LR_CANDIDATES = [1e-7, 2e-7, 5e-7, 1e-6, 2e-6, 5e-6, 1e-5]
BETA_KL_CANDIDATES = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0]

FIXED_RL_PARAMS: dict[str, Any] = {
    "B": 128,
    "K": 10,
    "sigma": 0.05,
    "lambda_fm": 0.1,
}

COVERAGE_TRIALS = 73
REFINE_TRIALS = 96


@dataclass(frozen=True)
class TrialParams:
    """The three hyper-parameters this study searches over."""

    G: int
    lr: float
    beta_kl: float

    def key(self) -> tuple[int, float, float]:
        return (self.G, self.lr, self.beta_kl)


def _param_dict(params: TrialParams) -> dict[str, Any]:
    out = asdict(params)
    out.update(FIXED_RL_PARAMS)
    return out


# ---------------------------------------------------------------------------
# Phase 1: grid coverage
# ---------------------------------------------------------------------------

def _middle_priority_pairs() -> list[tuple[float, float]]:
    """``(lr, beta_kl)`` pairs ordered by distance from the grid's centre."""

    def score(pair: tuple[float, float]) -> tuple[float, float, float]:
        lr, beta = pair
        return (
            abs(math.log10(lr / 1e-6)) + abs(math.log10(beta / 1.0)),
            abs(math.log10(lr / 1e-6)),
            abs(math.log10(beta / 1.0)),
        )

    pairs = [(lr, beta) for lr in LR_CANDIDATES for beta in BETA_KL_CANDIDATES]
    return sorted(pairs, key=score)


def initial_coverage_params() -> list[TrialParams]:
    """Trial 0 (the baseline config) plus 72 structured grid-coverage configs."""
    baseline = TrialParams(G=4, lr=1e-6, beta_kl=1.0)
    params = [baseline]
    for G in G_CANDIDATES:
        added = 0
        for lr, beta in _middle_priority_pairs():
            candidate = TrialParams(G=G, lr=lr, beta_kl=beta)
            if candidate.key() == baseline.key():
                continue
            params.append(candidate)
            added += 1
            if added == 18:
                break
    return params


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------

def _signed(value: float | None, higher_is_better: bool) -> float:
    """Rewrite a metric so that larger always means better."""
    if value is None or not np.isfinite(value):
        return float("-inf")
    return float(value) if higher_is_better else -float(value)


def diagnostic_metrics(metric: Metric) -> list[str]:
    """Registered metrics other than the one being optimised, in tie-break order."""
    return [name for name in sorted(REGISTRY) if name != metric.name]


def trial_score(record: dict[str, Any], metric: Metric) -> tuple[float, ...]:
    """Strict ranking key for one trial; larger is better in every position.

    Leads with the primary metric, then each diagnostic metric, then prefers
    the gentler configuration (smaller ``beta_kl``, then smaller ``G``).
    """
    metrics = record.get("metrics", {})
    params = record.get("params", {})

    key: list[float] = [_signed(metrics.get("macro"), metric.higher_is_better)]
    for name in diagnostic_metrics(metric):
        key.append(
            _signed(metrics.get(f"{name}_macro"), REGISTRY[name].higher_is_better)
        )
    key.append(-float(params.get("beta_kl", float("inf"))))
    key.append(-float(params.get("G", 999999)))
    return tuple(key)


def _unique_completed(
    records: list[dict[str, Any]], metric: Metric
) -> list[dict[str, Any]]:
    """Best successful record per parameter key, ranked best-first."""
    best_by_key: dict[tuple[int, float, float], dict[str, Any]] = {}
    for record in records:
        if record.get("status") != "ok":
            continue
        params = record["params"]
        key = (int(params["G"]), float(params["lr"]), float(params["beta_kl"]))
        old = best_by_key.get(key)
        if old is None or trial_score(record, metric) > trial_score(old, metric):
            best_by_key[key] = record
    return sorted(
        best_by_key.values(), key=lambda r: trial_score(r, metric), reverse=True
    )


# ---------------------------------------------------------------------------
# Phase 2 & 3: refinement and repeats
# ---------------------------------------------------------------------------

def refinement_params(
    records: list[dict[str, Any]],
    existing: set[tuple[int, float, float]],
    metric: Metric,
    *,
    budget: int = REFINE_TRIALS - COVERAGE_TRIALS,
) -> list[TrialParams]:
    """Local refinements around the top coverage configurations."""
    top = _unique_completed(records, metric)[:8]
    out: list[TrialParams] = []
    seen = set(existing)

    # Nearest neighbours in the (lr, beta_kl) plane, closest first.
    for record in top:
        p = record["params"]
        G = int(p["G"])
        lr_i = LR_CANDIDATES.index(float(p["lr"]))
        beta_i = BETA_KL_CANDIDATES.index(float(p["beta_kl"]))

        offsets = sorted(
            (abs(d_lr) + abs(d_beta), d_lr, d_beta)
            for d_lr in (-1, 0, 1)
            for d_beta in (-1, 0, 1)
            if (d_lr, d_beta) != (0, 0)
        )

        for _, d_lr, d_beta in offsets:
            ni, bi = lr_i + d_lr, beta_i + d_beta
            if not (0 <= ni < len(LR_CANDIDATES) and 0 <= bi < len(BETA_KL_CANDIDATES)):
                continue
            candidate = TrialParams(
                G=G, lr=LR_CANDIDATES[ni], beta_kl=BETA_KL_CANDIDATES[bi]
            )
            if candidate.key() in seen:
                continue
            out.append(candidate)
            seen.add(candidate.key())
            if len(out) == budget:
                return out

    # Then neighbouring G values for the strongest configurations.
    for record in top:
        p = record["params"]
        g_i = G_CANDIDATES.index(int(p["G"]))
        for d_g in (-1, 1):
            ni = g_i + d_g
            if not 0 <= ni < len(G_CANDIDATES):
                continue
            candidate = TrialParams(
                G=G_CANDIDATES[ni], lr=float(p["lr"]), beta_kl=float(p["beta_kl"])
            )
            if candidate.key() in seen:
                continue
            out.append(candidate)
            seen.add(candidate.key())
            if len(out) == budget:
                return out

    # Very unlikely fallback: continue in middle-priority grid order.
    for G in G_CANDIDATES:
        for lr, beta in _middle_priority_pairs():
            candidate = TrialParams(G=G, lr=lr, beta_kl=beta)
            if candidate.key() in seen:
                continue
            out.append(candidate)
            seen.add(candidate.key())
            if len(out) == budget:
                return out
    return out


def repeat_params(records: list[dict[str, Any]], metric: Metric) -> list[TrialParams]:
    """The top four configurations, to be re-run under fresh seeds."""
    return [
        TrialParams(
            G=int(record["params"]["G"]),
            lr=float(record["params"]["lr"]),
            beta_kl=float(record["params"]["beta_kl"]),
        )
        for record in _unique_completed(records, metric)[:4]
    ]


# ---------------------------------------------------------------------------
# Winner selection
# ---------------------------------------------------------------------------

def aggregate_winner(
    records: list[dict[str, Any]], metric: Metric, baseline_value: float | None
) -> dict[str, Any] | None:
    """Pick the winning configuration, averaging repeats of the same params.

    Configurations whose mean primary metric lands in the same bucket count as
    tied; the metric sets the bucket width because only it knows its own scale.
    """
    groups: dict[tuple[int, float, float], list[dict[str, Any]]] = {}
    for record in records:
        if record.get("status") != "ok":
            continue
        params = record["params"]
        key = (int(params["G"]), float(params["lr"]), float(params["beta_kl"]))
        groups.setdefault(key, []).append(record)

    if not groups:
        return None

    diagnostics = diagnostic_metrics(metric)
    summaries: list[dict[str, Any]] = []
    for (G, lr, beta), items in groups.items():
        macro = [float(item["metrics"]["macro"]) for item in items]
        summary: dict[str, Any] = {
            "params": {"G": G, "lr": lr, "beta_kl": beta, **FIXED_RL_PARAMS},
            "metric": metric.name,
            "trial_ids": [int(item["trial_id"]) for item in items],
            "mean_macro": float(np.mean(macro)),
            "std_macro": float(np.std(macro)),
        }
        for name in diagnostics:
            values = [
                float(item["metrics"].get(f"{name}_macro", np.nan)) for item in items
            ]
            summary[f"mean_{name}_macro"] = float(np.nanmean(values))
        summaries.append(summary)

    if baseline_value is None or not np.isfinite(baseline_value):
        baseline_value = float(np.mean([s["mean_macro"] for s in summaries]))
    bucket = metric.tie_break_bucket(baseline_value)

    def sort_key(s: dict[str, Any]) -> tuple[float, ...]:
        primary = round(float(s["mean_macro"]) / bucket)
        key: list[float] = [primary if metric.higher_is_better else -primary]
        for name in diagnostics:
            key.append(
                _signed(s.get(f"mean_{name}_macro"), REGISTRY[name].higher_is_better)
            )
        key.append(-float(s["params"]["beta_kl"]))
        key.append(-float(s["params"]["G"]))
        return tuple(key)

    summaries.sort(key=sort_key, reverse=True)
    return summaries[0]


# ---------------------------------------------------------------------------
# Trial execution
# ---------------------------------------------------------------------------

def load_fm_model(
    cfg: TrainConfig, ckpt_path: Path, device: torch.device
) -> torch.nn.Module:
    """Instantiate a ``CellUnet`` and load a flow-matching checkpoint into it."""
    model = CellUnet(cfg.num_feats).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    return model


def _write_study(study_path: Path, records: list[dict[str, Any]]) -> None:
    study_path.parent.mkdir(parents=True, exist_ok=True)
    with study_path.open("w", encoding="utf-8") as f:
        for record in sorted(records, key=lambda r: int(r["trial_id"])):
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _load_existing_records(out_dir: Path) -> dict[int, dict[str, Any]]:
    records: dict[int, dict[str, Any]] = {}
    for metrics_path in sorted(out_dir.glob("trial_*/metrics.json")):
        try:
            record = json.loads(metrics_path.read_text(encoding="utf-8"))
            records[int(record["trial_id"])] = record
        except Exception:
            continue
    return records


def run_trial(
    *,
    trial_id: int,
    params: TrialParams,
    cfg: TrainConfig,
    metric: Metric,
    train_ds: FlowDataset,
    valid_ds: FlowDataset,
    base_ckpt: Path,
    out_dir: Path,
    device: torch.device,
    rl_steps: int,
    seed: int,
    phase: str,
    metric_max_samples: int,
    resume: bool,
) -> dict[str, Any]:
    """Fine-tune one configuration and evaluate it. Never raises."""
    trial_dir = out_dir / f"trial_{trial_id:03d}"
    metrics_path = trial_dir / "metrics.json"
    if resume and metrics_path.exists():
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    trial_dir.mkdir(parents=True, exist_ok=True)
    trial_params = _param_dict(params)
    write_json(
        trial_dir / "params.json",
        {
            "trial_id": trial_id,
            "phase": phase,
            "seed": seed,
            "metric": metric.name,
            "params": trial_params,
            "rl_steps": rl_steps,
            "base_ckpt": str(base_ckpt),
        },
    )

    started = time.time()
    try:
        set_seed(seed)
        model = load_fm_model(cfg, base_ckpt, device)
        _, rl_stats = finetune_rloo(
            model,
            cfg,
            train_ds,
            metric,
            num_steps=rl_steps,
            G=params.G,
            lr=params.lr,
            beta_kl=params.beta_kl,
            B=FIXED_RL_PARAMS["B"],
            K=FIXED_RL_PARAMS["K"],
            sigma=FIXED_RL_PARAMS["sigma"],
            lambda_fm=FIXED_RL_PARAMS["lambda_fm"],
            out_dir=trial_dir,
            seed=seed,
            log_every=max(1, min(50, rl_steps)),
        )
        metrics = evaluate_validation(
            model,
            cfg,
            valid_ds,
            metric,
            metric_max_samples=metric_max_samples,
            seed=seed,
        )
        record = {
            "trial_id": trial_id,
            "phase": phase,
            "status": "ok",
            "seed": seed,
            "metric": metric.name,
            "params": trial_params,
            "metrics": metrics,
            "rl_stats": rl_stats.to_dict(),
            "seconds": round(time.time() - started, 3),
            "trial_dir": str(trial_dir),
        }
    except Exception as exc:
        record = {
            "trial_id": trial_id,
            "phase": phase,
            "status": "failed",
            "seed": seed,
            "metric": metric.name,
            "params": trial_params,
            "error": repr(exc),
            "traceback": traceback.format_exc(),
            "seconds": round(time.time() - started, 3),
            "trial_dir": str(trial_dir),
        }

    write_json(metrics_path, record)
    return record


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    parser = parser or argparse.ArgumentParser(
        prog="scflow rl tune",
        description="Tune G, lr and beta_kl for metric-driven RLOO fine-tuning.",
    )
    parser.add_argument("--metric", default="edistance", choices=available_metrics())
    parser.add_argument("--data", default="pbmc", choices=sorted(DATASETS))
    parser.add_argument("--task_type", default="iid", choices=["iid", "ood"])
    parser.add_argument("--cell_type", default="all")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--rl_steps", type=int, default=500)
    parser.add_argument("--out_name", default=None, help="Defaults to rl_<metric>_tuning")
    parser.add_argument("--metric_max_samples", type=int, default=2048)
    parser.add_argument("--no_resume", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    if args.trials < 1 or args.trials > 100:
        raise ValueError("--trials must be in [1, 100]")

    metric = get_metric(args.metric)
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
            f"Base FM checkpoint not found: {base_ckpt}. "
            f"Run `scflow train --data {args.data}` first."
        )

    out_dir = paths.root / (args.out_name or f"rl_{metric.name}_tuning")
    out_dir.mkdir(parents=True, exist_ok=True)
    study_path = out_dir / "study.jsonl"

    write_json(
        out_dir / "study_config.json",
        {
            "config": vars(cfg),
            "metric": metric.name,
            "algorithm": "rloo",
            "base_ckpt": str(base_ckpt),
            "trials": args.trials,
            "rl_steps": args.rl_steps,
            "fixed_rl_params": FIXED_RL_PARAMS,
            "G_candidates": G_CANDIDATES,
            "lr_candidates": LR_CANDIDATES,
            "beta_kl_candidates": BETA_KL_CANDIDATES,
            "metric_max_samples": args.metric_max_samples,
        },
    )

    train_ds = FlowDataset(str(data_path(cfg.data_name)), cfg, is_valid=False)
    val_path = (
        valid_data_path(cfg.data_name)
        if cfg.task_type == "iid"
        else data_path(cfg.data_name)
    )
    valid_ds = FlowDataset(str(val_path), cfg, is_valid=True)

    records_by_id = _load_existing_records(out_dir) if not args.no_resume else {}

    def all_records() -> list[dict[str, Any]]:
        return [records_by_id[k] for k in sorted(records_by_id)]

    # Baseline (pre-RL) metrics, also used to calibrate the tie-break bucket.
    baseline_path = out_dir / "fm_baseline_metrics.json"
    if not baseline_path.exists() or args.no_resume:
        print("[tune] evaluating FM baseline")
        set_seed(args.seed)
        baseline = evaluate_validation(
            load_fm_model(cfg, base_ckpt, device),
            cfg,
            valid_ds,
            metric,
            metric_max_samples=args.metric_max_samples,
            seed=args.seed,
        )
        write_json(baseline_path, baseline)
    else:
        baseline = read_json(baseline_path)
    baseline_value = float(baseline.get("macro", float("nan")))
    print(f"[tune] FM baseline {metric.name} macro = {baseline_value:.6f}")

    def execute(trial_id: int, params: TrialParams, phase: str, seed: int) -> None:
        print(
            f"[tune] trial={trial_id:03d} phase={phase} "
            f"params={_param_dict(params)} seed={seed}"
        )
        records_by_id[trial_id] = run_trial(
            trial_id=trial_id,
            params=params,
            cfg=cfg,
            metric=metric,
            train_ds=train_ds,
            valid_ds=valid_ds,
            base_ckpt=base_ckpt,
            out_dir=out_dir,
            device=device,
            rl_steps=args.rl_steps,
            seed=seed,
            phase=phase,
            metric_max_samples=args.metric_max_samples,
            resume=not args.no_resume,
        )
        _write_study(study_path, all_records())

    # -- phase 1: coverage --
    initial = initial_coverage_params()
    for trial_id in range(min(args.trials, len(initial))):
        execute(trial_id, initial[trial_id], "coverage", args.seed + trial_id)

    # -- phase 2: refinement --
    if args.trials > COVERAGE_TRIALS:
        existing = {
            (
                int(r["params"]["G"]),
                float(r["params"]["lr"]),
                float(r["params"]["beta_kl"]),
            )
            for r in all_records()
        }
        refine = refinement_params(all_records(), existing, metric)
        limit = max(0, min(args.trials, REFINE_TRIALS) - COVERAGE_TRIALS)
        for offset, params in enumerate(refine[:limit]):
            trial_id = COVERAGE_TRIALS + offset
            execute(trial_id, params, "refine", args.seed + trial_id)

    # -- phase 3: repeats under fresh seeds --
    if args.trials > REFINE_TRIALS:
        repeats = repeat_params(all_records(), metric)
        for offset, params in enumerate(repeats[: args.trials - REFINE_TRIALS]):
            trial_id = REFINE_TRIALS + offset
            execute(trial_id, params, "repeat", args.seed + 10000 + offset)

    winner = aggregate_winner(all_records(), metric, baseline_value)
    if winner is None:
        print("[tune] no successful trials")
        return

    write_json(out_dir / "best_config.json", winner)
    best_ckpt = (
        out_dir / f"trial_{winner['trial_ids'][0]:03d}" / f"{metric.name}_rloo.pt"
    )
    if best_ckpt.exists():
        shutil.copy2(best_ckpt, out_dir / f"best_{metric.name}_rloo.pt")
    print(f"[tune] best={winner}")


if __name__ == "__main__":
    main()
