import numpy as np
import pandas as pd
import pytest
from anndata import read_h5ad
from sklearn.neighbors import NearestNeighbors

from sclab.preprocess import seurat_integrate
from sclab.preprocess._seurat_anchors import (
    _anchor_pairs,
    _cross_operator,
    _hclust_complete_merge,
    _pca_loadings,
    _project,
    _run_integration,
    _score_anchors,
)

from ._seurat_data import make_adata

OUT = {"rpca": "X_pca_rpca", "cca": "X_pca_cca_anchors"}


def neighborhoods(adata, Z, k=20):
    """Mean fraction of each cell's k nearest neighbors in its own batch and
    in its own cell type."""
    _, idx = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z)
    idx = idx[:, 1:]
    b = adata.obs["batch"].cat.codes.to_numpy()
    t = adata.obs["ctype"].cat.codes.to_numpy()
    return (b[idx] == b[:, None]).mean(), (t[idx] == t[:, None]).mean()


@pytest.fixture(scope="module")
def adata3():
    return make_adata((150, 200, 250))


@pytest.mark.parametrize("method", ["rpca", "cca"])
def test_removes_batch_keeps_cell_types(adata3, method, tmp_path):
    adata = adata3.copy()
    batch0, type0 = neighborhoods(adata, adata.obsm["X_pca"])
    seurat_integrate(adata, "batch", method=method)
    Z = adata.obsm[OUT[method]]
    assert Z.shape == adata.obsm["X_pca"].shape and np.isfinite(Z).all()
    batch1, type1 = neighborhoods(adata, Z)
    assert batch0 > 0.95  # batches separate before
    assert batch1 < 0.6  # ~0.36 if fully mixed
    assert type1 > 0.95 and type0 > 0.95
    info = adata.uns[OUT[method]]
    assert list(info["batches"]) == ["b1", "b2", "b3"]
    assert (
        info["params"]["method"] == method and "reference_batch" not in info["params"]
    )
    n = info["n_anchors"]
    assert (
        (n == n.T).all()
        and (np.diag(n) == 0).all()
        and (n[np.triu_indices(3, 1)] > 0).all()
    )
    assert info["sample_tree"].shape == (2, 2) and len(info["merges"]) == 2
    citations = adata.uns["sclab"]["citations"]
    assert "stuart2019" in citations and ("hao2021" in citations) == (method == "rpca")
    adata.write_h5ad(tmp_path / "a.h5ad")  # the summary in uns is writable
    back = read_h5ad(tmp_path / "a.h5ad").uns[OUT[method]]
    np.testing.assert_array_equal(back["n_anchors"], n)
    assert list(back["merges"]) == list(info["merges"])


@pytest.mark.parametrize("method", ["rpca", "cca"])
@pytest.mark.parametrize("n_batches", [2, 3, 4])
def test_any_number_of_batches(method, n_batches):
    adata = make_adata((120, 140, 160, 180)[:n_batches], seed=n_batches)
    seurat_integrate(adata, "batch", method=method, k_weight=50)
    batch, ctype = neighborhoods(adata, adata.obsm[OUT[method]])
    assert batch < 0.6 + 0.2 * (n_batches == 2) and ctype > 0.9
    info = adata.uns[OUT[method]]
    assert info["sample_tree"].shape == (n_batches - 1, 2)
    assert len(info["merges"]) == n_batches - 1
    # the last merge joins all batches
    assert sorted(", ".join(info["merges"][-1].split(" into ")).split(", ")) == [
        f"b{i + 1}" for i in range(n_batches)
    ]


@pytest.mark.parametrize("method", ["rpca", "cca"])
def test_single_reference_stays_and_others_map_onto_it(adata3, method):
    adata = adata3.copy()
    seurat_integrate(adata, "batch", method=method, reference_batch="b2")
    Z, ref = adata.obsm[OUT[method]], (adata.obs["batch"] == "b2").to_numpy()
    np.testing.assert_array_equal(Z[ref], adata.obsm["X_pca"][ref])
    assert not np.allclose(Z[~ref], adata.obsm["X_pca"][~ref])
    # each query lands among reference cells of its cell type
    _, idx = NearestNeighbors(n_neighbors=10).fit(Z[ref]).kneighbors(Z[~ref])
    t = adata.obs["ctype"].cat.codes.to_numpy()
    assert (t[ref][idx] == t[~ref][:, None]).mean() > 0.95
    info = adata.uns[OUT[method]]
    assert list(info["merges"]) == ["b1 into b2", "b3 into b2"]
    assert "sample_tree" not in info
    assert list(info["params"]["reference_batch"]) == ["b2"]
    assert info["n_anchors"][0, 2] == 0  # no anchors between two queries


def test_two_references_are_merged_then_the_query_mapped(adata3):
    adata = adata3.copy()
    seurat_integrate(adata, "batch", reference_batch=["b3", "b1"])
    info = adata.uns["X_pca_rpca"]
    assert info["sample_tree"].tolist() == [[-3, -1]]  # larger batch first
    assert list(info["merges"]) == ["b1 into b3", "b2 into b1, b3"]
    b3 = (adata.obs["batch"] == "b3").to_numpy()
    np.testing.assert_array_equal(adata.obsm["X_pca_rpca"][b3], adata.obsm["X_pca"][b3])


def test_preserve_order_keeps_the_tree_order(adata3):
    adata = adata3.copy()
    seurat_integrate(adata, "batch", reference_batch=["b1", "b3"], preserve_order=True)
    assert adata.uns["X_pca_rpca"]["sample_tree"].tolist() == [[-1, -3]]
    b1 = (adata.obs["batch"] == "b1").to_numpy()
    np.testing.assert_array_equal(adata.obsm["X_pca_rpca"][b1], adata.obsm["X_pca"][b1])


@pytest.mark.parametrize("method", ["rpca", "cca"])
def test_deterministic(adata3, method):
    a, b = adata3.copy(), adata3.copy()
    seurat_integrate(a, "batch", method=method, random_state=0)
    seurat_integrate(b, "batch", method=method, random_state=0)
    np.testing.assert_array_equal(a.obsm[OUT[method]], b.obsm[OUT[method]])


def test_scaled_and_sparse_x_give_the_same_rpca(adata3):
    """rpca z-scores each batch, so any per-gene rescaling of X (global or
    per batch, as Preprocess does) gives the same result; sparse X too."""
    from scipy.sparse import csr_matrix

    ref = adata3.copy()
    seurat_integrate(ref, "batch")
    scaled = adata3.copy()
    for b in scaled.obs["batch"].cat.categories:
        rows = (scaled.obs["batch"] == b).to_numpy()
        scaled.X[rows] /= scaled.X[rows].std(0, ddof=1) + 1e-12
    scaled.X = csr_matrix(scaled.X)
    scaled.uns["sclab"] = {"X": "counts_normt_log1p_scale", "X_scaled": "batch"}
    seurat_integrate(scaled, "batch")
    np.testing.assert_allclose(
        scaled.obsm["X_pca_rpca"], ref.obsm["X_pca_rpca"], atol=1e-8
    )


@pytest.mark.parametrize("method", ["rpca", "cca"])
def test_anchor_score_per_cell(adata3, method, monkeypatch):
    import sclab.preprocess._seurat_anchors as module

    scores = []  # the scores the weighting uses, one array per pair

    def record(*args, **kwargs):
        scores.append(_score_anchors(*args, **kwargs))
        return scores[-1]

    monkeypatch.setattr(module, "_score_anchors", record)
    adata = adata3.copy()
    seurat_integrate(adata, "batch", method=method)
    info = adata.uns[OUT[method]]
    score = adata.obs[info["anchor_score_key"]]
    assert info["anchor_score_key"] == OUT[method] + "_anchor_score"
    assert score.dtype == np.float32 and (score >= 0).all()
    np.testing.assert_allclose(score.sum(), 2 * np.concatenate(scores).sum(), rtol=1e-5)
    seurat_integrate(adata, "batch", method=method, anchor_score_key="anchors")
    np.testing.assert_array_equal(adata.obs["anchors"], score)


def test_population_in_one_batch_has_low_anchor_scores(adata3):
    """Cells of a type present only in batch b1 have mostly weak anchors: they
    get mutual-nearest-neighbor anchors to the wrong cell type, but Seurat
    scores those low (a plain anchor count separated them far less)."""
    only_b1 = (adata3.obs["ctype"] == 3) & (adata3.obs["batch"] != "b1")
    adata = adata3[~only_b1.to_numpy()].copy()
    seurat_integrate(adata, "batch", method="rpca", k_weight=50)
    score = adata.obs["X_pca_rpca_anchor_score"].to_numpy()
    alone = ((adata.obs["ctype"] == 3) & (adata.obs["batch"] == "b1")).to_numpy()
    assert alone.sum() > 20
    # mean 0.25 against 1.31; below 0.5: 84% against 25% (counts: 46% have
    # none against 17%, means 0.87 against 1.88)
    assert score[alone].mean() < score[~alone].mean() / 3
    weak_alone, weak_rest = (score[alone] < 0.5).mean(), (score[~alone] < 0.5).mean()
    assert weak_alone > 0.7 and weak_alone > 2.5 * weak_rest


def test_cca_filter_drops_anchors(adata3):
    a, b = adata3.copy(), adata3.copy()
    seurat_integrate(a, "batch", method="cca")
    seurat_integrate(b, "batch", method="cca", k_filter=50)
    n0, n1 = (
        a.uns["X_pca_cca_anchors"]["n_anchors"],
        b.uns["X_pca_cca_anchors"]["n_anchors"],
    )
    assert (n1 <= n0).all() and n1.sum() < n0.sum()
    assert b.uns["X_pca_cca_anchors"]["params"]["k_filter"] == 50


def test_batch_size_problem_names_the_small_batches():
    from sclab.preprocess._seurat_anchors import batch_size_problem

    assert batch_size_problem({"a": 31, "b": 250}, 30, 30) is None  # k_weight: no limit
    assert batch_size_problem({"a": 30, "b": 31, "c": 250}, 30, 30) == (
        "Every batch needs at least 31 cells (more than dims=30 and more than "
        "the 30 neighbors of k_anchor/k_score); too small: a (30 cells)"
    )
    assert "at least 51 cells" in batch_size_problem({"a": 50}, 50, 20)
    assert "at least 41 cells" in batch_size_problem({"a": 40}, 10, 40)


@pytest.mark.parametrize("method", ["rpca", "cca"])
def test_small_batch_lowers_k_weight(method):
    """A batch under k_weight=100 cells (but over dims and k_score) is fine."""
    adata = make_adata((40, 300), seed=1)
    with pytest.warns(UserWarning, match="k_weight was lowered to") as caught:
        seurat_integrate(adata, "batch", method=method)
    assert len([w for w in caught if "k_weight" in str(w.message)]) == 1
    params = adata.uns[OUT[method]]["params"]
    assert params["k_weight"] == 100 and params["k_weight_used"] <= 40
    assert np.isfinite(adata.obsm[OUT[method]]).all()


@pytest.mark.parametrize(
    "kwargs, error, match",
    [
        (dict(method="pca"), ValueError, "method must be"),
        (dict(k_filter=200), ValueError, "k_filter applies to method='cca'"),
        (dict(key="nope"), KeyError, "No column 'nope'"),
        (dict(basis="X_nope"), KeyError, "No embedding 'X_nope'"),
        (dict(reference_batch="b9"), ValueError, r"\['b9'\] not in 'batch'"),
        (dict(dims=200), ValueError, "more than dims=200 and"),
        (dict(k_score=500), ValueError, "more than the 500 neighbors"),
        (dict(key="one"), ValueError, "'one' has 1 batch"),
        (dict(key="holes"), ValueError, "missing values"),
    ],
)
def test_input_validation(adata3, kwargs, error, match):
    adata = adata3.copy()
    adata.obs["one"] = "x"
    adata.obs["holes"] = (
        adata.obs["batch"].astype(object).where(np.arange(adata.n_obs) % 7 > 0)
    )
    kwargs = {"key": "batch", **kwargs}
    with pytest.raises(error, match=match):
        seurat_integrate(adata, kwargs.pop("key"), **kwargs)
    assert "X_pca_rpca" not in adata.obsm


def test_one_anchor_cell_is_an_error():
    E = np.arange(12.0).reshape(6, 2)
    cells = [np.arange(3), np.arange(3, 6)]
    # three anchors, all on query cell 3: nothing to weight
    anchors = tuple(
        map(np.array, ([0, 1, 2], [3, 3, 3], [1.0, 1, 1], [0, 0, 0], [1, 1, 1]))
    )
    with pytest.raises(ValueError, match="Fewer than 2 anchor cells"):
        _run_integration(E, cells, anchors, [0], [1], k_weight=2, sd_weight=1)


def test_run_integration_lowers_k_weight_to_the_anchor_cells():
    E = np.arange(12.0).reshape(6, 2)
    cells = [np.arange(3), np.arange(3, 6)]
    anchors = tuple(  # two anchor cells (3 and 4), three anchors
        map(np.array, ([0, 1, 2], [3, 4, 4], [1.0, 1, 1], [0, 0, 0], [1, 1, 1]))
    )
    k = _run_integration(E, cells, anchors, [0], [1], k_weight=100, sd_weight=1)
    assert k == 2 and np.isfinite(E).all()


def test_small_anchor_sets_lower_k_weight_with_one_warning():
    """Few anchor cells between unbalanced batches used to raise ("Number of
    anchor cells is less than k_weight"); now k_weight is lowered, once."""
    adata = make_adata((120, 400), seed=1)
    with pytest.warns(UserWarning, match="k_weight was lowered to 88") as caught:
        seurat_integrate(adata, "batch", method="rpca")  # 88 anchor cells
    assert len(caught) == 1
    params = adata.uns["X_pca_rpca"]["params"]
    assert params["k_weight"] == 100 and params["k_weight_used"] == 88
    assert np.isfinite(adata.obsm["X_pca_rpca"]).all()


def test_k_weight_unchanged_when_valid(adata3, recwarn):
    adata = adata3.copy()
    seurat_integrate(adata, "batch", method="rpca")
    assert not [w for w in recwarn if "k_weight" in str(w.message)]
    assert "k_weight_used" not in adata.uns["X_pca_rpca"]["params"]


# --------------------------------------------------------------------------
# helpers against hand-made cases
# --------------------------------------------------------------------------
def test_anchor_pairs_are_mutual_in_seurat_order():
    nnab = np.array([[0, 1], [1, 0]])  # neighbors in batch 2 of batch-1 cells
    nnba = np.array([[1, 0], [0, 1]])  # neighbors in batch 1 of batch-2 cells
    c1, c2 = _anchor_pairs(nnab, nnba, 2)
    # cell 0 is 2nd in b0's list, 1st in b1's: b1 first; cell 1: b0 first
    assert list(zip(c1, c2)) == [(0, 1), (0, 0), (1, 0), (1, 1)]
    c1, c2 = _anchor_pairs(nnab, nnba, 1)
    assert list(zip(c1, c2)) == []


def test_score_counts_shared_neighbors():
    nnaa = nnbb = np.array([[0, 1], [1, 0]])
    nnab = nnba = np.array([[0, 1], [1, 0]])
    c1, c2 = np.array([0, 1, 0]), np.array([0, 1, 1])
    # k_score=1: cell sets {a0, b0} | {a1, b1} | {a0, b0} vs {a1, b1}: 2, 2, 0
    # shared; rescaled by the 1% (0.04) and 90% (2) quantiles, clipped
    s = _score_anchors(c1, c2, nnaa, nnab, nnba, nnbb, 1)
    np.testing.assert_allclose(s, [1, 1, 0])


@pytest.mark.parametrize("p", [40, 9])  # Lanczos (2 n + 1 < p) and eigh branches
def test_pca_loadings_are_the_top_eigenvectors_of_the_gram(p):
    Z = np.random.default_rng(0).standard_normal((60, p))
    L = _pca_loadings(Z, 4)
    vals, vecs = np.linalg.eigh(Z.T @ Z)
    want = vecs[:, ::-1][:, :4]
    signs = np.sign((L * want).sum(axis=0))  # eigenvectors up to sign
    np.testing.assert_allclose(L * signs, want, atol=1e-8)
    np.testing.assert_allclose(_project(Z, L), Z @ L, rtol=1e-12, atol=1e-12)


def test_cross_operator_matches_the_aslinearoperator_product():
    """The BLAS operator of the CCA anchors against the old composition."""
    from scipy.sparse.linalg import aslinearoperator

    rng = np.random.default_rng(2)
    A, B = rng.standard_normal((40, 25)), rng.standard_normal((30, 25))
    old = aslinearoperator(A) @ aslinearoperator(B).adjoint()
    op = _cross_operator(A, B)
    v, u = rng.standard_normal(30), rng.standard_normal(40)
    V = rng.standard_normal((30, 3))
    for got, want in [
        (op.matvec(v), old.matvec(v)),
        (op.rmatvec(u), old.rmatvec(u)),
        (op.matmat(V), old.matmat(V)),
        (op.rmatmat(op.matmat(V)), old.rmatmat(old.matmat(V))),
    ]:
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)


def test_score_anchors_matches_the_set_count():
    rng = np.random.default_rng(1)
    n1, n2, k = 40, 50, 12

    def knn(n_query, n_data, cols):  # distinct neighbors per row, as k-NN
        return np.array([rng.permutation(n_data)[:cols] for _ in range(n_query)])

    nnaa, nnab = knn(n1, n1, k + 1), knn(n1, n2, k)
    nnba, nnbb = knn(n2, n1, k), knn(n2, n2, k + 1)
    c1, c2 = rng.integers(n1, size=300), rng.integers(n2, size=300)
    # the previous implementation (np.unique/np.isin over all anchors)
    n = n1 + n2
    row = np.arange(len(c1))[:, None] * n
    a = np.hstack([nnaa[c1, :k], nnab[c1, :k] + n1]) + row
    b = np.unique(np.hstack([nnba[c2, :k], nnbb[c2, :k] + n1]) + row)
    shared = np.bincount(b[np.isin(b, a)] // n, minlength=len(c1)).astype(float)
    lo, hi = np.quantile(shared, [0.01, 0.9])
    want = np.clip((shared - lo) / (hi - lo), 0, 1)
    np.testing.assert_array_equal(_score_anchors(c1, c2, nnaa, nnab, nnba, nnbb, k), want)


@pytest.mark.parametrize(
    "D, merge",
    [
        ([[0, 1], [1, 0]], [[-1, -2]]),
        ([[0, 5, 1], [5, 0, 2], [1, 2, 0]], [[-1, -3], [-2, 1]]),
        (
            [[0, 1, 9, 9], [1, 0, 9, 9], [9, 9, 0, 2], [9, 9, 2, 0]],
            [[-1, -2], [-3, -4], [1, 2]],
        ),
        ([[0, 3, 3], [3, 0, 3], [3, 3, 0]], [[-1, -2], [-3, 1]]),  # ties: first
    ],
)
def test_hclust_complete_merge_matches_r(D, merge):
    # merge matrices from R: hclust(as.dist(D))$merge
    assert _hclust_complete_merge(np.array(D, float)).tolist() == merge


def test_non_categorical_batches_are_sorted(adata3):
    adata = adata3.copy()
    adata.obs["batch_str"] = adata.obs["batch"].astype(str)
    adata.obs["batch_rev"] = pd.Categorical(
        adata.obs["batch"].astype(str), categories=["b3", "b2", "b1"]
    )
    seurat_integrate(adata, "batch_str", adjusted_basis="a")
    seurat_integrate(adata, "batch_rev", adjusted_basis="b")
    assert list(adata.uns["a"]["batches"]) == ["b1", "b2", "b3"]
    assert list(adata.uns["b"]["batches"]) == ["b3", "b2", "b1"]
