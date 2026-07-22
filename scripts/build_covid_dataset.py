"""Build the `covid` scGen-format dataset from the Stephenson 2021 COVID PBMC atlas.

Source: CELLxGENE Discover dataset for "Single-cell multi-omics analysis of the
immune response in COVID-19" (Stephenson et al., Nat. Med. 2021, DOI
10.1038/s41591-021-01329-2) -- the same study pertpy's ``stephenson_2021_subsampled``
is derived from. We use CELLxGENE because figshare's download endpoint is behind an
AWS-WAF JS challenge that headless clients cannot clear.

Output mirrors the existing scGen datasets (e.g. train_pbmc.h5ad):
  * X  : log1p(normalized) expression over the top-HVG genes, float32, sparse
  * obs: ``cell_type`` (from initial_clustering) and ``condition`` in {control, stimulated}
  * var_names: gene symbols (from var.feature_name)

Mapping
  cell type  : initial_clustering  (coarse immune types; RBC/Platelets dropped)
  condition  : Status  ->  Healthy=control, Covid=stimulated  (Non_covid & LPS dropped)
  counts     : .raw.X (raw integer counts) when aligned, else .X (already normalized)

Runs in the PROJECT venv (scanpy/anndata). The 647k-cell source is opened in backed
mode and subsampled per donor *before* loading into memory.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import anndata as ad
import scanpy as sc

# ---- config ----
# Source atlas defaults to ./data, outputs to SCFLOW_DATA_ROOT (default ./data),
# matching scflow.config so the built dataset is found without further setup.
DEFAULT_SRC = Path("data/stephenson_cellxgene.h5ad")
DEFAULT_OUT_DIR = Path(os.environ.get("SCFLOW_DATA_ROOT", "data"))

SEED = 42
PER_DONOR = 500          # cells kept per donor (matches pertpy subsampling scale)
N_HVG = 7000             # top highly-variable genes (comparable to pbmc=6998)
VALID_FRAC = 0.10        # IID held-out fraction

CT_KEY = "initial_clustering"
STATUS_KEY = "Status"
DONOR_KEY = "donor_id"
STATUS_MAP = {"Healthy": "control", "Covid": "stimulated"}
DROP_CELL_TYPES = {"RBC", "Platelets"}   # non-informative for perturbation response


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC,
                        help="CELLxGENE Stephenson 2021 h5ad to build from.")
    parser.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR,
                        help="Where to write train_covid.h5ad / valid_covid.h5ad.")
    args = parser.parse_args()

    src = args.src
    out_train = args.out_dir / "train_covid.h5ad"
    out_valid = args.out_dir / "valid_covid.h5ad"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)
    print(f">>> opening (backed) {src}")
    a = ad.read_h5ad(src, backed="r")
    obs = a.obs
    print(f"    full shape={a.shape}")

    # --- choose cells: binary status + valid cell types, then per-donor subsample ---
    status = obs[STATUS_KEY].astype(str).values
    ctype = obs[CT_KEY].astype(str).values
    keep = np.isin(status, list(STATUS_MAP)) & ~np.isin(ctype, list(DROP_CELL_TYPES))
    pool = np.where(keep)[0]
    donors = obs[DONOR_KEY].astype(str).values

    chosen: list[np.ndarray] = []
    for d in np.unique(donors[pool]):
        di = pool[donors[pool] == d]
        if len(di) > PER_DONOR:
            di = rng.choice(di, PER_DONOR, replace=False)
        chosen.append(di)
    chosen_idx = np.sort(np.concatenate(chosen))
    print(f"    candidate cells (Healthy/Covid, valid types): {len(pool)}")
    print(f"    after per-donor cap ({PER_DONOR}): {len(chosen_idx)} cells")

    # --- materialise the (small) subset ---
    print(">>> loading subset into memory ...")
    sub = a[chosen_idx].to_memory()

    use_raw = sub.raw is not None and list(sub.raw.var_names) == list(sub.var_names)
    if use_raw:
        print("    counts source: .raw.X (raw integer counts)")
        X = sub.raw.X
    else:
        print("    counts source: .X (already log-normalized; raw missing/misaligned)")
        X = sub.X
    X = sp.csr_matrix(X).astype(np.float32)

    new = ad.AnnData(X=X, obs=sub.obs.copy(), var=sub.var.copy())
    new.var["ensembl_id"] = new.var_names.astype(str)
    # use gene symbols as var_names (like the other scGen datasets); drop the now
    # redundant column so its name doesn't clash with the index on write.
    new.var_names = new.var["feature_name"].astype(str).values
    new.var = new.var.drop(columns=["feature_name"])
    new.var.index.name = None
    new.var_names_make_unique()

    # --- normalize to scGen recipe (only if we started from raw counts) ---
    if use_raw:
        sc.pp.normalize_total(new)
        sc.pp.log1p(new)

    # --- top-HVG selection on log-normalized data (matches pbmc) ---
    sc.pp.highly_variable_genes(new, n_top_genes=N_HVG, flavor="seurat")
    new = new[:, new.var["highly_variable"].values].copy()

    # --- standardise obs columns ---
    new.obs["cell_type"] = new.obs[CT_KEY].astype(str)
    new.obs["condition"] = new.obs[STATUS_KEY].astype(str).map(STATUS_MAP)
    prov = [c for c in [DONOR_KEY, "sample_id",
                        "Status_on_day_collection_summary", "Site"]
            if c in new.obs.columns]
    new.obs = new.obs[["cell_type", "condition", *prov]].copy()
    for c in ("cell_type", "condition"):
        new.obs[c] = new.obs[c].astype("category")

    print(f">>> processed: {new.shape}  num_feats={new.n_vars}")
    print(f"    condition: {new.obs['condition'].value_counts().to_dict()}")
    print(f"    cell_type: {new.obs['cell_type'].value_counts().to_dict()}")

    # --- 90/10 split, stratified by condition (both classes are large & must appear) ---
    idx = np.arange(new.n_obs)
    va_parts = []
    for cond in new.obs["condition"].cat.categories:
        ci = idx[(new.obs["condition"] == cond).values]
        ci = rng.permutation(ci)
        n_va = int(round(len(ci) * VALID_FRAC))
        va_parts.append(ci[:n_va])
    va_idx = np.sort(np.concatenate(va_parts))
    tr_mask = np.ones(new.n_obs, dtype=bool)
    tr_mask[va_idx] = False
    train = new[tr_mask].copy()
    valid = new[va_idx].copy()

    print(f">>> train={train.shape}  valid={valid.shape}")
    print(f"    train cond {train.obs['condition'].value_counts().to_dict()}")
    print(f"    valid cond {valid.obs['condition'].value_counts().to_dict()}")
    print(f"    train cell types: {train.obs['cell_type'].nunique()} | "
          f"valid cell types: {valid.obs['cell_type'].nunique()}")

    train.write_h5ad(out_train)
    valid.write_h5ad(out_valid)
    print(f">>> wrote {out_train}")
    print(f">>> wrote {out_valid}")
    print(f">>> NUM_FEATS={new.n_vars}")
    print(">>> DONE_BUILD")


if __name__ == "__main__":
    main()
