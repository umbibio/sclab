"""Synthetic counts with cell types and a per-gene batch effect, for the
Seurat anchor integration tests."""

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy.sparse import csr_matrix


def make_counts(sizes=(150, 200, 250), n_genes=400, n_types=4, seed=0) -> AnnData:
    """Poisson counts: ``n_types`` cell types (15% marker genes each), batch
    ``b<i>`` multiplying every gene by its own log-normal factor. ``obs``:
    ``batch``, ``ctype`` (categorical); ``var``: ``highly_variable`` (the
    first 300 genes, at most 3/4 of them)."""
    rng = np.random.default_rng(seed)
    base = rng.gamma(2, 1, n_genes)
    markers = rng.random((n_types, n_genes)) < 0.15
    type_fx = np.exp(rng.normal(1.5, 0.5, (n_types, n_genes)) * markers)
    batch_fx = np.exp(rng.normal(0, 0.6, (len(sizes), n_genes)))
    X, batch, ctype = [], [], []
    for b, n in enumerate(sizes):
        t = rng.integers(n_types, size=n)
        lib = rng.lognormal(0, 0.3, n)[:, None]
        X.append(rng.poisson(base * type_fx[t] * batch_fx[b] * lib))
        batch += [f"b{b + 1}"] * n
        ctype += list(t)
    obs = pd.DataFrame(
        {"batch": pd.Categorical(batch), "ctype": pd.Categorical(ctype)},
        index=[f"c{i}" for i in range(sum(sizes))],
    )
    var = pd.DataFrame(
        {"highly_variable": np.arange(n_genes) < min(300, 3 * n_genes // 4)},
        index=[f"g{i}" for i in range(n_genes)],
    )
    return AnnData(csr_matrix(np.vstack(X).astype(float)), obs=obs, var=var)


def lognormalize(adata: AnnData) -> np.ndarray:
    """Seurat's ``NormalizeData``: log1p(counts / total * 1e4), dense."""
    X = adata.X.toarray()
    return np.log1p(X / X.sum(axis=1, keepdims=True) * 1e4)


def make_adata(sizes=(150, 200, 250), seed=0, n_pcs=30) -> AnnData:
    """:func:`make_counts` with ``X`` log-normalized (unscaled) and
    ``obsm["X_pca"]``: PCA of the globally z-scored highly variable genes."""
    adata = make_counts(sizes, seed=seed)
    adata.layers["counts"] = adata.X.copy()
    adata.X = lognormalize(adata)
    Z = adata.X[:, adata.var["highly_variable"].to_numpy()]
    Z = (Z - Z.mean(0)) / Z.std(0, ddof=1)
    U, s, _ = np.linalg.svd(Z, full_matrices=False)
    adata.obsm["X_pca"] = U[:, :n_pcs] * s[:n_pcs]
    return adata
