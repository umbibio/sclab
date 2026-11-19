"""seurat_integrate against R Seurat's IntegrateLayers (RPCAIntegration,
CCAIntegration), on the same counts, features and PCA, with exact nearest
neighbours on both sides (see seurat_integrate.R).

Runs Rscript in a subprocess; skipped unless Seurat loads. R's library path:
``R_LIBS`` from the environment, plus ``Rlib/`` at the repository root (or at
the main checkout's root, from a git worktree) if it exists.
"""

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.io

from sclab.preprocess import _seurat_anchors, seurat_integrate

from ._seurat_data import lognormalize, make_counts

HERE = Path(__file__).parent
ROOT = HERE.parents[2]


def _r_env() -> dict:
    libs = [os.environ.get("R_LIBS", "")]
    for d in (ROOT, *ROOT.parents):  # a worktree lives under the main checkout
        if (d / "Rlib" / "Seurat").is_dir():
            libs.append(str(d / "Rlib"))
            break
    return dict(os.environ, R_LIBS=os.pathsep.join(filter(None, libs)))


def _seurat_loads() -> bool:
    if shutil.which("Rscript") is None:
        return False
    cmd = ["Rscript", "-e", "suppressPackageStartupMessages(library(Seurat))"]
    try:
        return (
            subprocess.run(
                cmd, env=_r_env(), capture_output=True, timeout=120
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        return False


pytestmark = pytest.mark.skipif(not _seurat_loads(), reason="R Seurat not loadable")


def run_seurat(adata, tmp: Path, method: str, reference: list[int], k_filter):
    scipy.io.mmwrite(tmp / "counts.mtx", adata.layers["counts"].T.tocoo())
    (tmp / "genes.txt").write_text("\n".join(adata.var_names) + "\n")
    pd.DataFrame(
        {"cell": adata.obs_names, "batch": adata.obs["batch"].astype(str)}
    ).to_csv(tmp / "cells.csv", index=False)
    features = adata.var_names[adata.var["highly_variable"]]
    (tmp / "features.txt").write_text("\n".join(features) + "\n")
    args = [str(tmp), method, ",".join(map(str, reference)), str(k_filter or "NA")]
    r = subprocess.run(
        ["Rscript", str(HERE / "seurat_integrate.R"), *args],
        env=_r_env(),
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert r.returncode == 0, r.stderr
    read = lambda name: pd.read_csv(tmp / name, index_col=0).loc[adata.obs_names]  # noqa: E731
    anchors = pd.read_csv(tmp / "anchors.csv")
    tree = (
        pd.read_csv(tmp / "tree.csv").to_numpy()
        if (tmp / "tree.csv").exists()
        else None
    )
    return read("pca.csv").to_numpy(), read("integrated.csv").to_numpy(), anchors, tree


@pytest.mark.parametrize(
    "method, sizes, reference, k_filter",
    [
        ("rpca", (250, 300, 350, 200), None, None),  # (k.weight 100 anchor cells)
        ("cca", (150, 200, 250), None, None),
        ("rpca", (150, 200, 250), ["b2"], None),
        ("cca", (150, 200, 250), ["b1", "b3"], 50),
    ],
    ids=["rpca-4-batches", "cca", "rpca-reference", "cca-references-k_filter"],
)
def test_matches_seurat(tmp_path, monkeypatch, method, sizes, reference, k_filter):
    adata = make_counts(sizes)
    adata.layers["counts"] = adata.X.copy()
    adata.X = lognormalize(adata)  # NormalizeData; unscaled, as Seurat's "data"
    ref_idx = [int(r[1:]) for r in reference or []]
    pca, expected, r_anchors, r_tree = run_seurat(
        adata, tmp_path, method, ref_idx, k_filter
    )
    adata.obsm["X_pca"] = pca

    seen = []  # the anchor table the correction uses
    run = _seurat_anchors._run_integration
    monkeypatch.setattr(
        _seurat_anchors,
        "_run_integration",
        lambda E, cells, anchors, *a, **kw: (
            seen.append(anchors) or run(E, cells, anchors, *a, **kw)  # keeps k
        ),
    )
    seurat_integrate(
        adata, "batch", method=method, reference_batch=reference, k_filter=k_filter
    )
    out = "X_pca_rpca" if method == "rpca" else "X_pca_cca_anchors"

    # anchors: the same pairs, in the same order, with the same scores
    a1, a2, score, d1, d2 = seen[0]
    names = adata.obs_names.to_numpy()
    ours = pd.DataFrame(
        {
            "cell1": names[a1],
            "cell2": names[a2],
            "score": score,
            "dataset1": d1 + 1,
            "dataset2": d2 + 1,
        }
    )
    pd.testing.assert_frame_equal(
        ours[["cell1", "cell2", "dataset1", "dataset2"]],
        r_anchors[["cell1", "cell2", "dataset1", "dataset2"]],
        check_dtype=False,
    )
    np.testing.assert_allclose(ours["score"], r_anchors["score"], atol=1e-12)

    # merge order (guide tree), when there are 2+ references
    info = adata.uns[out]
    if r_tree is None:
        assert "sample_tree" not in info
    else:
        np.testing.assert_array_equal(info["sample_tree"], r_tree)

    # corrected embedding: equal up to float rounding (and the CCA's SVD
    # tolerance: RSpectra in R, ARPACK here)
    Z = adata.obsm[out]
    assert np.abs(Z - expected).max() < 1e-6 * np.abs(expected).max()
