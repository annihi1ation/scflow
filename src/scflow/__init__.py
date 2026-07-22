"""scflow -- Rectified Flow for single-cell perturbation response prediction.

A velocity field is first trained by flow matching to transport control cells
onto their perturbed counterparts, then optionally post-trained with RL against
whichever metric you actually care about.

Modules
-------
config      Centralised paths, dataset specs, and training defaults.
dataset     PyTorch Datasets with optional OT-aligned pairing.
models      Velocity-field network (CellUnet) for Rectified Flow.
trainer     Flow-matching training loop with DRO weighting.
evaluate    Post-training evaluation metrics and I/O.
metrics     The ``Metric`` base class and its registered instances.
rl          Metric-driven RL post-training (RLOO and DRaFT).
cli         The ``scflow`` command-line entry point.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
