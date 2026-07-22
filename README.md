# scflow

Rectified Flow for single-cell perturbation response prediction, with
metric-driven RL post-training.

A velocity field is trained by flow matching to transport control cells onto
their perturbed counterparts. RL post-training then pushes that model toward
whatever you actually measure — energy distance, DEG-recovery AUPRC, or a
metric you add yourself.

---

## Why the metric is a first-class object

Perturbation-prediction metrics disagree on almost everything. Energy distance
is minimised, needs no control cells, and is differentiable. DEG-recovery AUPRC
is maximised, requires control cells, is not differentiable, and is simply
*undefined* when the ground truth contains no differentially expressed genes.

Rather than fork the training pipeline per metric, scflow puts those
differences behind one abstract base — [`Metric`](src/scflow/metrics/base.py) —
and treats each metric as an instance of it:

| | `EDistanceMetric` | `AuprcMetric` |
|---|---|---|
| `higher_is_better` | `False` | `True` |
| `needs_control` | `False` | `True` |
| `supports_gradient` | `True` | `False` |
| can be undefined | never | when there are no DEGs |
| `tie_break_bucket` | 1% of baseline (unbounded) | `0.001` (bounded in [0,1]) |

`Metric.reward()` is defined as *"a scalar to maximise"*, so it is the single
place a sign is ever flipped. Everything downstream — the RLOO advantages, the
tuning study's ranking, the winner-selection buckets — is written once and
works for every metric.

## Install

```bash
git clone <this-repo> && cd scflow
pip install -e .
```

Requires Python ≥ 3.10. Datasets are read from `$SCFLOW_DATA_ROOT` (default
`./data`) as `train_<name>.h5ad` / `valid_<name>.h5ad`; results are written to
`$SCFLOW_OUTPUT_ROOT` (default `./results`). Neither directory is tracked by
git.

## Quickstart

```bash
# 1. Flow-matching pretraining -> results/pbmc/iid/all/models/best.pt
scflow train --data pbmc --task_type iid --device cuda:0

# 2. RL post-training against energy distance, reporting before/after
scflow rl apply --metric edistance --data pbmc --task_type iid --device cuda:0

# 3. Or search (G, lr, beta_kl) first, then apply the winner
scflow rl tune  --metric edistance --data pbmc --task_type iid --device cuda:0
scflow rl apply --metric edistance --data pbmc --task_type iid \
    --config results/pbmc/iid/all/rl_edistance_tuning/best_config.json

# What is registered?
scflow metrics
```

Every subcommand is also runnable as a module — `python -m scflow.rl.apply ...`
takes exactly the same flags as `scflow rl apply ...`.

## Commands

| command | what it does |
|---|---|
| `scflow train` | Flow-matching pretraining + evaluation. Produces `models/best.pt`, the starting point for all RL. OOD mode trains one model per held-out cell type; IID mode trains one model on all of them. |
| `scflow rl tune` | 100-trial study over `(G, lr, beta_kl)` for RLOO: grid coverage → local refinement → repeats under fresh seeds. Resumable. Writes `best_config.json`. |
| `scflow rl apply` | Runs one fixed configuration and reports validation metrics before *and* after RL. |
| `scflow metrics` | Lists registered metrics and algorithms. |

Useful flags for `rl apply`:

- `--algorithm rloo|draft` — REINFORCE with leave-one-out advantages, or
  backpropagation straight through the sampler (needs a differentiable metric).
- `--ct_batch N` — average the update over `N` cell types per step, targeting
  the macro-averaged metric rather than one cell type at a time.
- `--advantage_norm raw|std|meanabs`, `--advantage_scale`, `--advantage_clip` —
  advantage post-processing.
- `--checkpoint_steps 450,500` — also save intermediate checkpoints, for
  post-hoc checkpoint selection on validation.

## Layout

```
src/scflow/
├── config.py       # dataset registry, paths, training defaults
├── dataset.py      # FlowDataset: (control, perturbed) pairs, IID/OOD, OT alignment
├── models.py       # CellUnet velocity field
├── trainer.py      # flow-matching loop with DRO weighting
├── evaluate.py     # post-training evaluation
├── metrics/        # ── the Metric base and its instances ──
│   ├── base.py         # Metric ABC, MetricResult, TargetContext
│   ├── edistance.py    # EDistanceMetric
│   ├── auprc.py        # AuprcMetric
│   ├── functional.py   # the raw math, single source of truth
│   └── __init__.py     # REGISTRY, get_metric()
└── rl/
    ├── advantages.py   # metric-agnostic RLOO advantages
    ├── sampler.py      # stochastic + differentiable Euler rollouts
    ├── losses.py       # REINFORCE surrogate, trust region, FM anchor
    ├── pools.py        # per-cell-type control/target pools
    ├── algorithms/     # rloo.py, draft.py
    ├── evaluation.py   # validation scoring under any metric
    ├── tune.py         # the hyper-parameter study
    └── apply.py        # single-configuration runs
```

## How the RL works

Both algorithms optimise

```
loss = task_term + beta * trust_region + lambda_fm * flow_matching_anchor
```

The trust region penalises velocity drift from a frozen copy of the pretrained
model, and the anchor keeps the original flow-matching objective alive, so the
model does not forget how to map control cells to perturbed ones while chasing
reward.

**RLOO** ([`algorithms/rloo.py`](src/scflow/rl/algorithms/rloo.py)) rolls the
policy out `G` times per cell type and gives each rollout block a leave-one-out
advantage: `delta_g = R_all - R_without_g`, baselined against the mean of the
other blocks. A block is reinforced exactly when adding it improved the pooled
prediction. Works with any metric, including non-differentiable ones.

**DRaFT** ([`algorithms/draft.py`](src/scflow/rl/algorithms/draft.py)) keeps the
autograd graph through the last `grad_steps` of the sampler and differentiates
the metric directly. Lower variance, but requires `supports_gradient`.

## Adding a metric

Subclass the base, then register it. Nothing in `scflow/rl/` needs to change.

```python
# src/scflow/metrics/wasserstein.py
from .base import Metric, MetricResult, TargetContext

class WassersteinMetric(Metric):
    name = "wasserstein"
    higher_is_better = False
    needs_control = False
    supports_gradient = True

    def build_cache(self, target, control):
        return {}  # anything expensive that depends only on the target

    def compute(self, pred, ctx: TargetContext) -> MetricResult:
        return MetricResult(value=my_distance(pred, ctx.target))

    def loss(self, pred, ctx):          # only if supports_gradient
        return my_differentiable_distance(pred, ctx.target)
```

```python
# src/scflow/metrics/__init__.py
REGISTRY = {..., WassersteinMetric.name: WassersteinMetric}
```

`scflow rl tune --metric wasserstein` then works immediately, and the new metric
is automatically reported as a diagnostic on every other metric's runs.

## Datasets

Registered in [`config.py`](src/scflow/config.py): `pbmc`, `hpoly`,
`salmonella`, `species`, four `sciplex_*` drug perturbations, and `covid`
(Stephenson et al. 2021 COVID-19 PBMC atlas, buildable via
`python scripts/build_covid_dataset.py`).

Add one by appending a `DatasetSpec` naming its cell-type column, condition
column, perturbed-condition label, and gene count.

## License

MIT — see [LICENSE](LICENSE).
