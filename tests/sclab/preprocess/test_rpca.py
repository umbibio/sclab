"""_rpca.rpca: reference PCA projection."""

import sys

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData
from sklearn.decomposition import PCA

from sclab.preprocess._rpca import rpca


@pytest.fixture
def adata() -> AnnData:
    rng = np.random.default_rng(0)
    X = rng.poisson(2, (90, 25)).astype(float) + 5.0  # far from zero-mean
    X[60:] += rng.normal(0, 2, 25)  # batch C shifted
    adata = AnnData(X)
    adata.obs["batch"] = pd.Categorical(np.repeat(["A", "B", "C"], 30))
    adata.obsm["X_emb"] = rng.normal(size=(90, 12))
    adata.var["hv"] = np.arange(25) < 20
    return adata


def test_reference_cells_get_their_pca_scores_centered(adata):
    """The projection is centered on the reference mean (it was not)."""
    rpca(adata, "batch", reference_batch="A", n_components=5, normalize=False)
    P = adata.obsm["X_rpca_A"]
    scores = PCA(5, svd_solver="arpack", random_state=0).fit_transform(adata.X[:30])
    np.testing.assert_allclose(P[:30], scores, atol=1e-8)
    np.testing.assert_allclose(P[:30].mean(0), 0, atol=1e-10)
    pcs = adata.varm["X_rpca_A_PCs"]
    np.testing.assert_allclose(P, (adata.X - adata.X[:30].mean(0)) @ pcs, atol=1e-8)


def test_obsm_basis(adata):
    rpca(adata, "batch", basis="X_emb", reference_batch="B", n_components=4)
    assert adata.obsm["X_emb_rpca_B"].shape == (90, 4)
    assert "X_emb_rpca_B_PCs" not in adata.varm  # PCs over embedding dims, not genes
    assert adata.uns["X_emb_rpca"]["B"]["PCs"].shape == (12, 4)
    with pytest.raises(ValueError, match="not for an obsm basis"):
        rpca(adata, "batch", basis="X_emb", mask_var="hv")


def test_normalize_keeps_a_row_at_the_reference_mean_finite(adata):
    adata.X[45] = adata.X[:30].mean(0)  # projects to exactly 0
    rpca(adata, "batch", reference_batch="A", n_components=5, normalize=True)
    P = adata.obsm["X_rpca_A"]
    assert np.isfinite(P).all()
    np.testing.assert_allclose(P[45], 0, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(np.delete(P, 45, 0), axis=1), 1)


def test_uns_of_earlier_references_is_kept(adata):
    rpca(adata, "batch", reference_batch="A", n_components=5)
    rpca(adata, "batch", reference_batch="B", n_components=5)
    assert set(adata.uns["X_rpca"]) == {"A", "B"}
    assert {"X_rpca_A", "X_rpca_B"} <= set(adata.obsm)


def test_n_components_validated_against_reference_size(adata):
    with pytest.raises(ValueError, match=r"reference batch 'A' \(30\)"):
        rpca(adata, "batch", n_components=30)
    with pytest.raises(ValueError, match=r"of features \(20\)"):
        rpca(adata, "batch", mask_var="hv", n_components=20)
    with pytest.raises(ValueError, match=r"Reference batch\(es\) \['Z'\]"):
        rpca(adata, "batch", reference_batch="Z")
    assert not [k for k in adata.obsm if "rpca" in k]  # nothing written


def test_sparse_mask_and_no_scanpy(adata, monkeypatch):
    monkeypatch.setitem(sys.modules, "scanpy", None)  # import scanpy fails
    dense = adata.copy()
    adata.X = sp.csr_matrix(adata.X)
    rpca(adata, "batch", mask_var="hv", n_components=5)
    rpca(dense, "batch", mask_var="hv", n_components=5)
    for ref in "ABC":
        np.testing.assert_allclose(
            np.abs(adata.obsm[f"X_rpca_{ref}"]),
            np.abs(dense.obsm[f"X_rpca_{ref}"]),
            atol=1e-6,
        )
        assert np.all(adata.varm[f"X_rpca_{ref}_PCs"][20:] == 0)
        assert adata.uns["X_rpca"][ref]["n_components"] == 5
