"""Verify the `covid` dataset loads through FlowDataset in both IID and OOD modes.

Exercises the real registered DatasetSpec, checks control/stim splitting, feature
dimension == num_feats, and that __getitem__ yields correctly shaped tensors. Also
runs a tiny OOD hold-out to confirm leave-one-cell-type-out filtering works.
"""

from __future__ import annotations

import torch

from scflow.config import DATASETS, TrainConfig, data_path, valid_data_path
from scflow.dataset import FlowDataset

spec = DATASETS["covid"]
print(f">>> spec: {spec}")

# ---- IID ----
cfg = TrainConfig.from_dataset(spec, task_type="iid", cell_type="all")
train = FlowDataset(str(data_path("covid")), cfg, is_valid=False)
valid = FlowDataset(str(valid_data_path("covid")), cfg, is_valid=True)
item = train[0]
print(f">>> IID item: types={[type(x).__name__ for x in item]} "
      f"ctrl_dim={item[0].shape} stim_dim={item[1].shape}")
assert item[0].shape[0] == spec.num_feats, "ctrl feature dim mismatch"
assert item[1].shape[0] == spec.num_feats, "stim feature dim mismatch"
assert isinstance(item[0], torch.Tensor)

# ---- OOD: hold out one cell type ----
held = sorted(set(train.control_cell_types))[0]
print(f">>> OOD holding out cell type: {held!r}")
cfg_ood = TrainConfig.from_dataset(spec, task_type="ood", cell_type=held)
ood_train = FlowDataset(str(data_path("covid")), cfg_ood, is_valid=False)
ood_valid = FlowDataset(str(data_path("covid")), cfg_ood, is_valid=True)
assert held not in set(ood_train.control_cell_types), "held-out type leaked into OOD train"
assert set(ood_valid.control_cell_types) <= {held}, "OOD valid should be only held-out type"
print(f">>> OOD train ctrl={len(ood_train.control)} stim={len(ood_train.stimulated)} "
      f"| valid ctrl={len(ood_valid.control)} stim={len(ood_valid.stimulated)}")

print(">>> ALL_OK")
