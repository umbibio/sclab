import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy import sparse

import sclab.preprocess
from sclab.preprocess._scanpy_port import get_pp

from ..test_utils import simple_loop_adata


@pytest.fixture
def adata():
    return simple_loop_adata()


def test_default_effects(adata: AnnData):
    sclab.preprocess.qc(adata)

    assert "counts" in adata.layers
    assert "qc_tmp_current_X" not in adata.layers
    assert "barcode_rank" in adata.obs
    assert "total_counts" in adata.obs
    assert "n_genes" in adata.obs
    assert "n_genes_by_counts" in adata.obs


def test_min_counts_filters_cells(adata: AnnData):
    """Cells with total counts below min_counts should be removed."""
    n_obs_before = adata.n_obs

    rowsums = np.asarray(adata.X.sum(axis=1)).squeeze()
    min_counts = (rowsums.min() + rowsums.max()) // 2

    sclab.preprocess.qc(adata, min_counts=min_counts)

    assert adata.n_obs < n_obs_before
    assert (adata.obs["total_counts"] >= min_counts).all()


def test_max_rank_filters_cells(adata: AnnData):
    max_rank = 5
    sclab.preprocess.qc(adata, max_rank=max_rank)

    assert adata.n_obs <= max_rank
    assert (adata.obs["barcode_rank"] < max_rank).all()


# --- one subset per call: same results as filtering adata at every step -------
def _counts_adata(explicit_zeros=False, counts_layer=False):
    rng = np.random.default_rng(0)
    depth = np.where(rng.random(300) < 0.1, 0.05, 1.0)  # some cells fail min_counts
    X = sparse.csr_matrix(rng.poisson(np.outer(depth, rng.gamma(0.2, 2, 150))))
    X = X.astype(np.float32)
    if explicit_zeros:
        X.data[::5] = 0
    obs = pd.DataFrame(
        {"batch": pd.Categorical(["a", "b"] * 150, categories=["a", "b", "unused"])},
        index=[f"c{i}" for i in range(300)],
    )
    adata = AnnData(X, obs=obs)
    adata.uns["batch_colors"] = ["#f00", "#0f0", "#00f"]
    adata.obsm["X_emb"] = rng.normal(size=(300, 2))
    adata.layers["other"] = X * 2
    if counts_layer:
        adata.layers["counts"] = X.copy()
    return adata


def _reference_qc(
    adata,
    counts_layer="counts",
    min_counts=50,
    min_genes=5,
    min_cells=5,
    max_rank=0,
    backend="native",
):
    """sclab 0.4.3's qc: filters adata (X and every layer) at every step."""
    pp = get_pp(backend)
    if counts_layer not in adata.layers:
        adata.layers[counts_layer] = adata.X.copy()
    adata.layers["qc_tmp_current_X"] = adata.X
    adata.X = adata.layers[counts_layer].copy()
    rowsums = np.asarray(adata.X.sum(axis=1)).squeeze()
    adata._inplace_subset_obs(adata.obs_names[rowsums >= min_counts])
    pp.calculate_qc_metrics(adata, percent_top=None, log1p=False, inplace=True)
    pp.filter_cells(adata, min_genes=min_genes)
    pp.filter_genes(adata, min_cells=min_cells)
    pp.calculate_qc_metrics(adata, percent_top=None, log1p=False, inplace=True)
    adata.obs["barcode_rank"] = adata.obs["total_counts"].rank(ascending=False)
    adata.X = adata.layers.pop("qc_tmp_current_X")
    if max_rank > 0:
        series = adata.obs["barcode_rank"]
        adata._inplace_subset_obs(series.loc[series < max_rank].index)


def _assert_identical(a: AnnData, b: AnnData):
    pd.testing.assert_frame_equal(a.obs, b.obs)
    pd.testing.assert_frame_equal(a.var, b.var)
    assert list(a.layers.keys()) == list(b.layers.keys())
    for x, y in [(a.X, b.X)] + [(a.layers[k], b.layers[k]) for k in a.layers]:
        assert type(x) is type(y) and x.dtype == y.dtype and x.shape == y.shape
        for attr in ("data", "indices", "indptr"):
            np.testing.assert_array_equal(getattr(x, attr), getattr(y, attr))
            assert getattr(x, attr).dtype == getattr(y, attr).dtype
    assert a.layers["counts"] is not a.X
    np.testing.assert_array_equal(a.obsm["X_emb"], b.obsm["X_emb"])
    assert list(a.uns) == list(b.uns)
    assert type(a.uns["batch_colors"]) is type(b.uns["batch_colors"])
    np.testing.assert_array_equal(a.uns["batch_colors"], b.uns["batch_colors"])


@pytest.mark.parametrize("backend", ["native", "scanpy"])
@pytest.mark.parametrize("explicit_zeros", [False, True])
@pytest.mark.parametrize("counts_layer", [False, True])
@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        dict(min_counts=0, min_genes=0, min_cells=0),
        dict(min_cells=40, max_rank=150),
    ],
)
def test_same_results_as_filtering_at_every_step(
    backend, explicit_zeros, counts_layer, kwargs
):
    if backend == "scanpy":
        pytest.importorskip("scanpy")
    got = _counts_adata(explicit_zeros, counts_layer)
    expected = _counts_adata(explicit_zeros, counts_layer)
    sclab.preprocess.qc(got, backend=backend, **kwargs)
    got.uns.pop("sclab")  # the citations
    _reference_qc(expected, backend=backend, **kwargs)
    _assert_identical(got, expected)


def test_nothing_filtered_copies_nothing():
    adata = _counts_adata(counts_layer=True)
    X, counts, other = adata.X, adata.layers["counts"], adata.layers["other"]
    sclab.preprocess.qc(adata, min_counts=0, min_genes=0, min_cells=0)
    assert adata.X is X and adata.layers["counts"] is counts
    assert adata.layers["other"] is other
    assert adata.obs["batch"].cat.categories.tolist() == ["a", "b"]  # as a subset does
