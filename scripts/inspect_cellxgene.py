"""Inspect the CELLxGENE Stephenson atlas h5ad in backed mode (no full load).

Prints obs columns + value counts for the candidate cell-type / condition / donor
columns, and the X / raw / layers layout, so the build script can map them to the
scGen format. Runs in the project venv.
"""

from __future__ import annotations

import sys

import numpy as np
import scipy.sparse as sp
import anndata as ad

PATH = sys.argv[1] if len(sys.argv) > 1 else "data/stephenson_cellxgene.h5ad"


def _x_stats(X, n=2000) -> str:
    if X is None:
        return "None"
    sub = X[:n]
    dense = sub.toarray() if sp.issparse(sub) else np.asarray(sub)
    integer = bool(np.allclose(dense, np.round(dense)))
    return f"min={dense.min():.3f} max={dense.max():.3f} mean={dense.mean():.4f} integer={integer}"


def main() -> None:
    a = ad.read_h5ad(PATH, backed="r")
    print(f">>> shape={a.shape} (cells x genes)")
    print(f">>> X stats (.X): {_x_stats(a.X)}")
    print(f">>> layers: {list(a.layers.keys())}")
    print(f">>> has .raw: {a.raw is not None}", end="")
    if a.raw is not None:
        print(f" | raw shape={a.raw.shape} | raw X: {_x_stats(a.raw.X)}")
    else:
        print()

    print(f">>> n_obs columns: {len(a.obs.columns)}")
    for c in a.obs.columns:
        col = a.obs[c]
        nun = col.nunique(dropna=False)
        flag = ""
        lc = c.lower()
        if any(k in lc for k in ["cell_type", "celltype", "cluster", "annotation", "label", "disease", "status", "condition", "donor", "patient", "sample", "sex", "severity"]):
            flag = "  <-- candidate"
        if nun <= 35:
            print(f"   {c} ({nun}){flag}: {dict(col.value_counts(dropna=False))}")
        else:
            print(f"   {c} ({nun} unique){flag}")

    print(f">>> var columns: {list(a.var.columns)} | n_vars={a.n_vars}")
    print(f">>> var_names[:5]: {list(a.var_names[:5])}")
    if "feature_name" in a.var.columns:
        print(f">>> var.feature_name[:5]: {list(a.var['feature_name'][:5])}")
    print(">>> DONE_INSPECT")


if __name__ == "__main__":
    main()
