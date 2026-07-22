"""The metric base class.

A :class:`Metric` is the single abstraction the RL pipeline talks to. Every
metric-specific asymmetry that used to be hardcoded across the training,
tuning and evaluation code now lives behind this interface:

===========================  =========================  ======================
concern                      expressed as               example
===========================  =========================  ======================
maximise vs minimise         ``higher_is_better``       e-distance is minimised
needs unperturbed cells      ``needs_control``          AUPRC needs them
usable as a training loss    ``supports_gradient``      DRaFT needs this
undefined for some samples   ``MetricResult.valid``     AUPRC with zero DEGs
expensive constant per       ``prepare_target`` cache   e-distance ``E||Y-Y'||``
  target
tie-break granularity        ``tie_break_bucket``       0.001 vs 1% of baseline
===========================  =========================  ======================

Because of that, :meth:`Metric.reward` -- "a scalar to maximise" -- is the one
place a sign is ever flipped, and the RL algorithms are written without ever
naming a specific metric.

Adding a metric means subclassing :class:`Metric`, implementing
:meth:`Metric.compute`, and registering it in :mod:`scflow.metrics`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import torch

from .functional import as_tensor, subsample_indices


@dataclass(frozen=True)
class TargetContext:
    """Target-side state for one comparison, built once and reused.

    In the RL loop a context is created per cell type at setup and then reused
    for every rollout, so any expensive target-only quantity is paid for once.

    Attributes
    ----------
    target : Tensor (N_target, D)
        Real perturbed cells -- the ``Y`` of the comparison, on device.
    control : Tensor (N_control, D) | None
        Real unperturbed cells. ``None`` unless the metric sets
        ``needs_control``.
    cache : dict
        Metric-private precomputed constants, e.g. ``{"self_term": ...}`` for
        energy distance. Opaque to every caller.
    """

    target: torch.Tensor
    control: torch.Tensor | None = None
    cache: dict[str, Any] = field(default_factory=dict)

    @property
    def n_target(self) -> int:
        return int(self.target.shape[0])

    @property
    def device(self) -> torch.device:
        return self.target.device


@dataclass(frozen=True)
class MetricResult:
    """Outcome of evaluating a metric on one prediction.

    Attributes
    ----------
    value : float
        The metric in its natural direction (higher or lower being better is
        the metric's business, not the caller's).
    valid : bool
        ``False`` when the metric is undefined for this sample -- for example
        AUPRC when the ground truth contains no differentially expressed genes.
        Callers must skip invalid results rather than treat them as zero.
    extras : dict
        Diagnostic scalars worth logging alongside the value.
    """

    value: float
    valid: bool = True
    extras: dict[str, float] = field(default_factory=dict)


class Metric(ABC):
    """Base class for every scflow evaluation / reward metric.

    Subclasses declare their behaviour through the class variables below and
    implement :meth:`compute`. Everything else -- reward sign, validity
    propagation -- is derived here so it stays consistent.
    """

    #: Registry key and the stem used in output filenames and JSON keys.
    name: ClassVar[str]
    #: Whether a larger value is a better model.
    higher_is_better: ClassVar[bool]
    #: Whether :meth:`prepare_target` must be given real unperturbed cells.
    needs_control: ClassVar[bool] = False
    #: Whether :meth:`loss` is implemented (required by gradient-based algorithms).
    supports_gradient: ClassVar[bool] = False

    # -- construction ------------------------------------------------------

    def __init__(self, **kwargs: Any):
        if kwargs:
            raise TypeError(
                f"{type(self).__name__} got unexpected options: {sorted(kwargs)}"
            )

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        direction = "higher-is-better" if self.higher_is_better else "lower-is-better"
        return f"<{type(self).__name__} name={self.name!r} {direction}>"

    # -- target preparation ------------------------------------------------

    def prepare_target(
        self,
        target: Any,
        control: Any = None,
        *,
        max_target: int | None = None,
        seed: int = 0,
        device: torch.device | str | None = None,
    ) -> TargetContext:
        """Build a reusable :class:`TargetContext` from raw arrays.

        Subsamples ``target`` to at most ``max_target`` rows (bounding the
        O(N^2 D) cost of pairwise metrics), moves everything onto ``device``,
        and lets the subclass attach its own cached constants via
        :meth:`build_cache`.
        """
        if self.needs_control and control is None:
            raise ValueError(
                f"metric {self.name!r} requires control cells; got control=None"
            )

        tgt = as_tensor(target, device)
        if tgt.ndim != 2:
            raise ValueError("target must be 2-D (n_samples, n_genes)")

        if max_target is not None and tgt.shape[0] > max_target:
            idx = subsample_indices(tgt.shape[0], max_target, seed)
            tgt = tgt[torch.as_tensor(idx, device=tgt.device)]

        ctrl = None if control is None else as_tensor(control, tgt.device)
        return TargetContext(target=tgt, control=ctrl, cache=self.build_cache(tgt, ctrl))

    def build_cache(
        self, target: torch.Tensor, control: torch.Tensor | None
    ) -> dict[str, Any]:
        """Precompute target-only constants. Default: nothing to cache."""
        return {}

    # -- evaluation --------------------------------------------------------

    @abstractmethod
    def compute(self, pred: torch.Tensor, ctx: TargetContext) -> MetricResult:
        """Evaluate the metric for ``pred`` against the prepared target."""

    def reward(self, pred: torch.Tensor, ctx: TargetContext) -> float | None:
        """A scalar to **maximise**, or ``None`` when the metric is undefined.

        This is the only place the maximise/minimise asymmetry is resolved, so
        RL algorithms can treat every metric identically.
        """
        result = self.compute(pred, ctx)
        if not result.valid:
            return None
        return result.value if self.higher_is_better else -result.value

    def loss(self, pred: torch.Tensor, ctx: TargetContext) -> torch.Tensor:
        """A differentiable tensor to **minimise**.

        Only defined when ``supports_gradient`` is set; gradient-based
        algorithms check that flag before calling this.
        """
        raise NotImplementedError(
            f"metric {self.name!r} is not differentiable; it cannot be used as a "
            f"training objective (supports_gradient=False)"
        )

    # -- study bookkeeping -------------------------------------------------

    def tie_break_bucket(self, baseline_value: float) -> float:
        """Width of the bucket used to declare two configs effectively tied.

        Hyper-parameter search groups configurations whose mean metric falls in
        the same bucket, then breaks the tie on diagnostics. The right width
        depends on the metric's scale, so the metric decides.

        The default is 1% of the baseline value, which suits unbounded metrics.
        Bounded metrics should override with a constant.
        """
        if baseline_value and np.isfinite(baseline_value) and baseline_value != 0.0:
            return max(0.01 * abs(float(baseline_value)), 1e-12)
        return 1e-3

    def is_better(self, value: float, other: float) -> bool:
        """Whether ``value`` beats ``other`` in this metric's direction."""
        return value > other if self.higher_is_better else value < other

    @property
    def worst_value(self) -> float:
        """The value that loses every comparison -- a safe sort sentinel."""
        return float("-inf") if self.higher_is_better else float("inf")
