"""mcca_integrate and procrustes_integrate: N-batch CCA integration."""

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData
from sklearn.neighbors import NearestNeighbors

from sclab.preprocess import mcca_integrate, procrustes_integrate
from sclab.preprocess._cca import cca
from sclab.preprocess._mcca import mcca_sample_space
from sclab.preprocess._mcca2 import mcca_sample_space_linear

METHODS = {"mcca": mcca_integrate, "procrustes": procrustes_integrate}


def three_batches(seed=0, sizes=(150, 250, 350), n_genes=200, n_types=4) -> AnnData:
    """log1p(CP10k) of Poisson counts: shared cell types (marker genes), a
    per-gene multiplicative factor per batch, unequal batch sizes and depths."""
    rng = np.random.default_rng(seed)
    base = rng.gamma(2, 1, n_genes)
    markers = rng.random((n_types, n_genes)) < 0.1
    type_fx = np.exp(rng.normal(1.0, 0.5, (n_types, n_genes)) * markers)
    batch_fx = np.exp(rng.normal(0, 1.2, (len(sizes), n_genes)))
    X, batch, ctype = [], [], []
    for b, n in enumerate(sizes):
        t = rng.integers(n_types, size=n)
        depth = (0.6, 1.0, 1.6)[b] * rng.lognormal(0, 0.3, n)[:, None]
        X.append(rng.poisson(base * type_fx[t] * batch_fx[b] * depth))
        batch += [f"b{b + 1}"] * n
        ctype += [f"T{i}" for i in t]
    X = np.vstack(X).astype(float)
    X = np.log1p(X / X.sum(1, keepdims=True) * 1e4)
    adata = AnnData(X)
    adata.obs["batch"] = pd.Categorical(batch)
    adata.obs["ctype"] = pd.Categorical(ctype)
    Z = (X - X.mean(0)) / X.std(0)
    U, s, _ = np.linalg.svd(Z, full_matrices=False)
    adata.obsm["X_pca"] = U[:, :20] * s[:20]  # no integration
    adata.var["hv"] = np.arange(n_genes) < 150
    return adata


def knn_scores(Z, obs, k=15):
    """Same-type fraction of each cell's k nearest neighbours in the other
    batches, and other-batch fraction of its k nearest neighbours overall."""
    b, t = obs["batch"].to_numpy(), obs["ctype"].to_numpy()
    same_type, other_batch = [], []
    for batch in np.unique(b):
        here = b == batch
        idx = NearestNeighbors(n_neighbors=k).fit(Z[~here]).kneighbors(Z[here])[1]
        same_type.append(t[~here][idx] == t[here][:, None])
    idx = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z)[1][:, 1:]
    other_batch = (b[idx] != b[:, None]).mean()
    return np.concatenate(same_type).mean(), other_batch


@pytest.fixture(scope="module")
def data() -> AnnData:
    return three_batches()


@pytest.fixture
def adata(data) -> AnnData:
    return data.copy()


# ---------------------------------------------------------------------------
# both methods
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", METHODS)
def test_writes_embedding_and_params(adata, name):
    METHODS[name](adata, "batch", n_components=8)
    E = adata.obsm[f"X_{name}"]
    assert E.shape == (adata.n_obs, 8) and np.isfinite(E).all()
    info = adata.uns[f"X_{name}"]
    assert info["params"] == dict(
        key="batch", basis="X", n_components=8, random_state=0
    )
    assert list(info["batches"]) == ["b1", "b2", "b3"]
    paper = "kettenring1971" if name == "mcca" else "schonemann1966"
    assert paper in adata.uns["sclab"]["citations"]


@pytest.mark.parametrize("name", METHODS)
def test_deterministic(data, name):
    a, b = data.copy(), data.copy()
    METHODS[name](a, "batch", n_components=6)
    METHODS[name](b, "batch", n_components=6)
    np.testing.assert_array_equal(a.obsm[f"X_{name}"], b.obsm[f"X_{name}"])


@pytest.mark.parametrize("name", METHODS)
def test_improves_cross_batch_type_matching(data, name):
    """Without integration a cell's nearest cells in other batches are of any
    type; after it, mostly of its own, and the batches are mixed."""
    a = data.copy()
    METHODS[name](a, "batch", n_components=20)
    raw_type, raw_mix = knn_scores(a.obsm["X_pca"], a.obs)
    int_type, int_mix = knn_scores(a.obsm[f"X_{name}"], a.obs)
    assert int_type > 0.9 and int_type > raw_type + 0.2
    assert int_mix > raw_mix + 0.3


@pytest.mark.parametrize("name", METHODS)
def test_sparse_input_matches_dense(data, name):
    dense, sparse = data.copy(), data.copy()
    sparse.X = sp.csr_matrix(sparse.X)
    METHODS[name](dense, "batch", n_components=6, mask_var="hv")
    METHODS[name](sparse, "batch", n_components=6, mask_var="hv")
    D, S = dense.obsm[f"X_{name}"], sparse.obsm[f"X_{name}"]
    if name == "mcca":  # eigenvectors: up to sign
        D, S = np.abs(D), np.abs(S)
    np.testing.assert_allclose(D, S, atol=1e-6)


@pytest.mark.parametrize("name", METHODS)
def test_obsm_basis_layer_and_mask(adata, name):
    adata.layers["lognorm"] = adata.X.copy()
    METHODS[name](adata, "batch", basis="X_pca", adjusted_basis="out", n_components=5)
    assert adata.obsm["out"].shape == (adata.n_obs, 5)
    METHODS[name](adata, "batch", basis="lognorm", mask_var="hv", n_components=5)
    assert adata.obsm[f"lognorm_{name}"].shape == (adata.n_obs, 5)
    assert adata.uns[f"lognorm_{name}"]["params"]["mask_var"] == "hv"
    with pytest.raises(ValueError, match="not for an obsm basis"):
        METHODS[name](adata, "batch", basis="X_pca", mask_var="hv")
    with pytest.raises(KeyError, match="No column 'nope' in adata.var"):
        METHODS[name](adata, "batch", mask_var="nope")
    with pytest.raises(ValueError, match="Unknown basis"):
        METHODS[name](adata, "batch", basis="nope")


@pytest.mark.parametrize("name", METHODS)
def test_input_validation(adata, name):
    f = METHODS[name]
    with pytest.raises(ValueError, match=r"more than n_components=30 cells; too small: b1 \(30"):
        f(adata[np.r_[0:30, 150:750]].copy(), "batch")
    with pytest.raises(ValueError, match="n_components=30 is more than the 20 input"):
        f(adata, "batch", basis="X_pca")
    with pytest.raises(ValueError, match="at least 1"):
        f(adata, "batch", n_components=0)
    adata.obs["one"] = "a"
    with pytest.raises(ValueError, match="1 batch: need at least 2"):
        f(adata, "one")
    adata.obs["gaps"] = adata.obs["batch"].astype(object)
    adata.obs.iloc[0, -1] = None
    with pytest.raises(ValueError, match="missing values"):
        f(adata, "gaps")
    with pytest.raises(KeyError, match="No column 'nope'"):
        f(adata, "nope")
    assert not {k for k in adata.obsm if name in k}  # nothing written


# ---------------------------------------------------------------------------
# mcca_integrate
# ---------------------------------------------------------------------------
def test_mcca_is_sqrt_eigenvalue_weighted_mcca2(adata):
    mcca_integrate(adata, "batch", n_components=5)
    cells = [np.flatnonzero(adata.obs["batch"] == b) for b in ("b1", "b2", "b3")]
    Z, ev = mcca_sample_space_linear(
        [adata.X[c] for c in cells], n_components=5, random_state=0
    )
    E = Z * np.sqrt(ev)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    np.testing.assert_allclose(adata.obsm["X_mcca"][np.concatenate(cells)], E)
    np.testing.assert_allclose(adata.uns["X_mcca"]["eigvals"], ev)
    assert np.all(np.diff(ev) <= 0)


def test_mcca2_same_eigenpairs_as_dense_block_mcca():
    """_mcca2 (implicit operator, dense or sparse) and _mcca (explicit blocks)."""
    rng = np.random.default_rng(1)
    Xs = [rng.poisson(1, (n, 30)).astype(float) for n in (40, 55, 50)]
    Xs[1][:, 3] = 2.0  # constant in one view
    Z1, e1 = mcca_sample_space(Xs, n_components=4, n_jobs=1)
    Z2, e2 = mcca_sample_space_linear(Xs, n_components=4, random_state=0)
    Z3, e3 = mcca_sample_space_linear(
        [sp.csr_matrix(X) for X in Xs], n_components=4, random_state=0
    )
    np.testing.assert_allclose(e1, e2, rtol=1e-6)
    np.testing.assert_allclose(e2, e3, rtol=1e-10)
    np.testing.assert_allclose(np.abs(Z1), np.abs(Z2), atol=1e-5)
    np.testing.assert_allclose(Z2, Z3, atol=1e-8)


# ---------------------------------------------------------------------------
# procrustes_integrate
# ---------------------------------------------------------------------------
def test_procrustes_two_batches_is_weighted_cca(adata):
    two = adata[adata.obs["batch"] != "b3"].copy()
    procrustes_integrate(two, "batch", n_components=5)
    b1 = (two.obs["batch"] == "b1").to_numpy()
    U, s, V = cca(two.X[b1], two.X[~b1], n_components=5, random_state=0)
    l2 = lambda A: A / np.linalg.norm(A, axis=1, keepdims=True)  # noqa: E731
    np.testing.assert_allclose(two.obsm["X_procrustes"][b1], l2(U * np.sqrt(s)))
    np.testing.assert_allclose(two.obsm["X_procrustes"][~b1], l2(V * np.sqrt(s)))
    info = two.uns["X_procrustes"]
    assert info["pairs"].tolist() == [["b1", "b2"]]
    np.testing.assert_allclose(info["sigma"], [s])


def test_procrustes_pairs_and_reference_frame(adata):
    procrustes_integrate(adata, "batch", n_components=5)
    info = adata.uns["X_procrustes"]
    assert info["pairs"].tolist() == [["b1", "b2"], ["b1", "b3"], ["b2", "b3"]]
    assert info["sigma"].shape == (3, 5)
    assert info["reference_pair"].tolist() == ["b2", "b3"]  # the most cells


def test_procrustes_reference_batch_integrates_its_pairs_only(adata):
    procrustes_integrate(adata, "batch", reference_batch="b1", n_components=5)
    info = adata.uns["X_procrustes"]
    assert info["pairs"].tolist() == [["b1", "b2"], ["b1", "b3"]]
    assert info["reference_pair"].tolist() == ["b1", "b3"]
    assert info["params"]["reference_batch"] == ["b1"]
    assert np.isfinite(adata.obsm["X_procrustes"]).all()
    with pytest.raises(ValueError, match=r"Reference batch\(es\) \['b9'\] not in"):
        procrustes_integrate(adata, "batch", reference_batch=["b9"])
