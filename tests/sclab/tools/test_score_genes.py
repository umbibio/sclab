import importlib.util
import inspect

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy import sparse

import sclab
from sclab.tools import score_genes

from ..test_imports import run_without_ui

GENES = [f"g{i}" for i in range(0, 60, 3)]


def make_adata(fmt=np.asarray) -> AnnData:
    rng = np.random.default_rng(0)
    counts = rng.poisson(rng.gamma(0.5, 2, 400), (300, 400))
    adata = AnnData(fmt(np.log1p(counts).astype(np.float32)))
    adata.var_names = [f"g{i}" for i in range(400)]
    return adata


def reference_score(adata, genes, ctrl_size=50, n_bins=25, random_state=0):
    """The algorithm written out plainly, as Satija et al. / scanpy describe it."""
    X = adata.X.toarray() if sparse.issparse(adata.X) else adata.X
    avg = pd.Series(X.mean(axis=0), index=adata.var_names)
    n_items = int(np.round(len(avg) / (n_bins - 1)))
    cut = avg.rank(method="min") // n_items
    rs = np.random.RandomState(random_state)
    control = pd.Index([], dtype="string")
    for c in np.unique(cut.loc[genes]):
        pool = cut[cut == c].index
        if ctrl_size < len(pool):
            pool = pool.to_series().sample(ctrl_size, random_state=rs).index
        control = control.union(pool.difference(genes))
    idx, X = adata.var_names.get_indexer, X.astype(np.float64)
    return X[:, idx(genes)].mean(axis=1) - X[:, idx(control)].mean(axis=1)


@pytest.mark.parametrize("fmt", [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
def test_scores_the_gene_set_against_binned_controls(fmt):
    adata = make_adata(fmt)
    assert score_genes(adata, GENES) is None
    expected = reference_score(make_adata(), pd.Index(GENES))
    np.testing.assert_allclose(adata.obs["score"], expected, rtol=1e-10)
    assert adata.obs["score"].dtype == np.float64
    cited = {c["key"] for c in sclab.active_citations(adata, "dict")}
    assert {"satija2015", "scanpy"} <= cited


def test_options_copy_layer_and_errors():
    adata = make_adata()
    adata.layers["log"] = adata.X.copy()
    adata.X = np.zeros_like(adata.X)
    kw = dict(layer="log", ctrl_size=5, copy=True)  # 5 < genes per bin: sampled
    scored = score_genes(adata, GENES, score_name="s", **kw)
    assert "s" not in adata.obs and "s" in scored.obs
    again = score_genes(adata, GENES, score_name="s", **kw)
    np.testing.assert_array_equal(scored.obs["s"], again.obs["s"])  # seeded
    other = score_genes(adata, GENES, random_state=1, **kw)
    assert not np.array_equal(scored.obs["s"], other.obs["score"])
    state = np.random.get_state()[1].copy()
    score_genes(adata, GENES, layer="log")
    np.testing.assert_array_equal(np.random.get_state()[1], state)  # global untouched

    with pytest.warns(UserWarning, match="ignored"):
        score_genes(adata, [*GENES, "nope"], layer="log")
    with pytest.raises(ValueError, match="No valid genes"), pytest.warns(UserWarning):
        score_genes(adata, ["nope"])
    with pytest.raises(ValueError, match="reference set"):
        score_genes(adata, GENES, gene_pool=["nope"])


@pytest.mark.skipif(not importlib.util.find_spec("scanpy"), reason="needs scanpy")
@pytest.mark.parametrize("fmt", [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"ctrl_size": 10, "n_bins": 10, "random_state": 3},
        {"ctrl_as_ref": False},
        {"gene_pool": [f"g{i}" for i in range(200)]},
    ],
)
def test_same_scores_as_scanpy(fmt, kwargs):
    import scanpy as sc

    # the port follows scanpy 1.12; scanpy < 1.11 has no ctrl_as_ref
    old_scanpy = "ctrl_as_ref" not in inspect.signature(sc.tl.score_genes).parameters
    if old_scanpy and "ctrl_as_ref" in kwargs:
        pytest.skip("this scanpy has no ctrl_as_ref")
    expected, adata = make_adata(fmt), make_adata(fmt)
    sc.tl.score_genes(expected, GENES, **kwargs)
    score_genes(adata, GENES, **kwargs)
    if old_scanpy and fmt is not np.asarray:
        # its sparse means (before the 1.11 kernels) differ at float32 rounding
        np.testing.assert_allclose(
            adata.obs["score"], expected.obs["score"], rtol=0, atol=1e-6
        )
    else:
        np.testing.assert_array_equal(adata.obs["score"], expected.obs["score"])


def test_without_scanpy_numba_or_ui_libraries():
    run_without_ui(
        """
UI = UI + ("scanpy", "numba")  # blocked too
import numpy as np
from anndata import AnnData
from scipy import sparse
from sclab.tools import group_summary, score_genes
X = sparse.csr_matrix(np.random.default_rng(0).poisson(1.0, (80, 60)).astype("f4"))
adata = AnnData(X)
adata.obs["g"] = np.repeat(["a", "b"], 40)
score_genes(adata, adata.var_names[:5], ctrl_size=10)
assert np.isfinite(adata.obs["score"]).all()
assert len(group_summary(adata, adata.var_names[:3], "g")) == 6
loaded = [m for m in UI if m in sys.modules]
assert not loaded, loaded
"""
    )
