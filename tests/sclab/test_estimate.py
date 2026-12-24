"""sclab.estimate: per-step peak memory and time from the data's shape."""

import os
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy import sparse

import sclab
from sclab._estimate import COEF, _model, estimate
from sclab.session import Session

from .dataset.test_codegen import make_adata

KEYS = {"memory_bytes", "seconds_hint", "basis"}

# (step, params): one per model
CASES = [
    ("qc", {"layer": "counts"}),
    ("preprocess", {"layer": "counts"}),
    ("pca", {"n_comps": 30, "mask_var": "highly_variable"}),
    ("neighbors", {"use_rep": "X_pca", "n_neighbors": 20, "dims": (1, 10)}),
    (
        "neighbors",
        {
            "use_rep": "X_pca",
            "n_neighbors": 20,
            "dims": (1, 10),
            "group_by_batch": True,
            "batch_key": "batch",
        },
    ),  # fmt: skip
    ("umap", {}),
    ("cluster", {}),
    ("integration", {"flavor": "cca", "use_rep": None, "group_by": "pair"}),
    *[
        ("integration", {"flavor": f, "use_rep": "X_pca", "group_by": "batch"})
        for f in ("harmony", "rpca", "cca_anchors")
    ],
    *[
        ("integration", {"flavor": f, "use_rep": None, "group_by": "batch"})
        for f in ("mcca", "procrustes")
    ],
    ("doublet_detection", {"flavor": "scrublet", "layer": "counts"}),
    *[
        ("differential_expression", {"method": m, "groupby": "celltype", "layer": "X"})
        for m in ("wilcoxon", "t-test", "logreg")
    ],
    *[
        (
            "differential_expression",
            {
                "method": m,
                "groupby": "celltype",
                "sample_key": "batch",
                "layer": "counts",
            },
        )
        for m in ("pseudobulk_limma", "pseudobulk_edger", "pseudobulk_deseq2")
    ],
]


SETS = [{"genes": [str(i) for i in range(n)]} for n in (20, 20, 50, 600)]
ENRICH = {"collections": [{"sets": SETS}]}
CASES += [
    ("enrichment", {**ENRICH, "method": "ora"}),
    ("enrichment", {**ENRICH, "method": "gsea", "nperm": 1000}),
]


def fake(n_obs: int, per_cell: int = 100, n_vars: int = 2000) -> AnnData:
    """Shapes only: what the modelled steps read."""
    rng = np.random.default_rng(0)
    X = sparse.csr_matrix(rng.random((n_obs, n_vars), np.float32) < per_cell / n_vars)
    obs = pd.DataFrame(
        {
            "batch": pd.Categorical(np.arange(n_obs) % 3),
            "pair": pd.Categorical(np.arange(n_obs) % 2),
            "celltype": pd.Categorical(np.arange(n_obs) % 5),
        },
        index=[str(i) for i in range(n_obs)],
    )
    adata = AnnData(X, obs=obs)
    adata.layers["counts"] = X
    adata.var["highly_variable"] = np.arange(n_vars) < 500
    adata.obsm["X_pca"] = np.zeros((n_obs, 30), np.float32)
    edges = rng.integers(n_obs, size=(n_obs, 20)).ravel()
    indptr = np.arange(0, edges.size + 1, 20)
    adata.obsp["connectivities"] = sparse.csr_matrix(
        (np.ones(edges.size, np.float32), edges, indptr), (n_obs, n_obs)
    )
    adata.uns["neighbors"] = {"connectivities_key": "connectivities"}
    return adata


def test_every_model_has_a_case():
    small = fake(300)
    assert {_model(step, params, small)[0] for step, params in CASES} == set(COEF)


@pytest.mark.parametrize("step, params", CASES)
def test_estimate_types_and_monotonic(step, params):
    small, more_cells, more_values = fake(1000), fake(4000), fake(1000, per_cell=400)
    est = estimate(step, params, small)
    assert set(est) == KEYS
    assert isinstance(est["memory_bytes"], int) and est["memory_bytes"] > 0
    assert isinstance(est["seconds_hint"], float)
    assert est["basis"].startswith("~ ")
    for bigger in (more_cells, more_values):
        assert estimate(step, params, bigger)["memory_bytes"] >= est["memory_bytes"]
    if step != "enrichment":  # it reads no cells
        more = estimate(step, params, more_cells)
        assert more["memory_bytes"] > est["memory_bytes"]
    # wasm: the native fit scaled
    assert estimate(step, params, small, platform="wasm")["memory_bytes"] > 0


@pytest.mark.parametrize("flavor, use_rep", [("rpca", "X_pca"), ("cca", None)])
def test_integration_on_all_genes_reads_more(flavor, use_rep):
    adata = fake(1000)  # 500 of 2000 genes highly variable
    params = {"flavor": flavor, "use_rep": use_rep, "group_by": "pair"}
    hvg = estimate("integration", {**params, "mask_var": "highly_variable"}, adata)
    every = estimate("integration", {**params, "mask_var": None}, adata)
    assert "X HVGs 1k×500" in hvg["basis"] and "X genes 1k×2000" in every["basis"]
    assert every["memory_bytes"] > hvg["memory_bytes"]
    # recorded before mask_var: the HVGs
    assert estimate("integration", params, adata) == hvg


def test_preprocess_keeping_only_hvgs_needs_less():
    adata = fake(1000, n_vars=5000)
    full = estimate("preprocess", {"layer": "counts"}, adata)
    params = {"layer": "counts", "subset_hvg": True, "hvg_methods": ("seurat",)}
    default = estimate("preprocess", params, adata)
    assert default["memory_bytes"] < full["memory_bytes"]
    assert default["basis"].endswith("keeping ≤2k HVGs (2000 assumed)")
    # the methods' selections by union: n_top_genes, 0.2 × that more per method
    params.update(n_top_genes=500, hvg_methods=("seurat", "seurat_v3_paper"))
    fewer = estimate("preprocess", params, adata)
    assert fewer["memory_bytes"] < default["memory_bytes"]
    assert fewer["basis"].endswith(
        "keeping ≤600 HVGs (n_top_genes 500 × 1.2 for 2 methods)"
    )
    every = estimate("preprocess", {**params, "n_top_genes": 5000}, adata)
    assert every["memory_bytes"] == full["memory_bytes"]  # no fewer genes


def test_enrichment_estimate():
    adata = fake(100)
    table = pd.DataFrame({"contrast": ["a", "b", "c", "a"]})
    adata.uns["de"] = {"params": {}, "table": table}
    gsea = {**ENRICH, "method": "gsea", "de_key": "de", "max_size": 500}
    small, big = [
        estimate("enrichment", {**gsea, "nperm": n}, adata, platform="native")
        for n in (10_000, 100_000)
    ]
    assert big["seconds_hint"] > 5 * small["seconds_hint"] > 0
    assert small["basis"].endswith("GSEA, 3 contrasts × 4 sets, 10000 permutations")
    # distinct sizes within 15..500: 20 and 50, not the repeat nor 600
    q = _model("enrichment", {**gsea, "nperm": 10}, adata)[1]
    assert q["perm_size"] == 10 * (20 + 50) * 3
    q = _model("enrichment", {**gsea, "nperm": 10, "max_size": 0}, adata)[1]
    assert q["perm_size"] == 10 * (20 + 50 + 600) * 3

    ora = {**ENRICH, "method": "ora", "de_key": "de", "contrasts": ("a", "b")}
    assert _model("enrichment", ora, adata)[1]["lists_sets"] == 2 * 2 * 4
    lists = {**ora, "gene_lists": {"x": ["1"]}}
    q = _model("enrichment", {**lists, "alternative": "two-sided"}, adata)[1]
    assert q["lists_sets"] == q["two_sided"] == 4


def test_no_model():
    est = estimate(
        "integration", {"flavor": "scanorama", "group_by": "batch"}, fake(100)
    )
    assert est == {"memory_bytes": None, "seconds_hint": None, "basis": "no model"}
    assert estimate("Some Plugin", {}, fake(100))["memory_bytes"] is None


def test_public_names():
    assert sclab.estimate is estimate
    assert sclab.SLOW_ABOVE_N_CELLS == 20_000


def test_session_estimate_and_panel_state():
    session = Session(make_adata())
    for name in ("QC", "Preprocess", "PCA", "Neighbors"):
        est = session.estimate(name)
        assert set(est) == KEYS and isinstance(est["memory_bytes"], int)
        assert session.panel_state(name)["estimate"] == est
        if name != "Neighbors":  # (numba's first compile is slow)
            session.run(name)
    # an estimate does not change the panel's values
    session.estimate("UMAP", {"n_components": 3})
    assert session.panel_state("UMAP")["params"]["n_components"]["value"] == 2
    # blocked: no estimate
    state = session.panel_state(DE := "Differential Expression", {"groupby": None})
    assert state["reason"] and state["estimate"] is None
    assert set(session.estimate(DE, {"groupby": "grp"})) == KEYS


@pytest.mark.skipif(
    not Path("/proc/self/clear_refs").exists(), reason="needs Linux peak RSS"
)
def test_within_a_factor_of_2_of_the_measured_peak():
    sys.path.insert(0, str(Path(__file__).parents[2] / "benchmarks"))
    try:
        # its import sets NUMBA_NUM_THREADS=1: numba, already running in this
        # worker, would then refuse to compile ("Cannot set NUMBA_NUM_THREADS")
        with mock.patch.dict(os.environ):
            from step_resources import PeakMemory, make_counts
    finally:
        sys.path.pop(0)
    session = Session(make_counts(10_000, 10_000, 1000))
    session.run("QC")
    predicted = session.estimate("Preprocess")["memory_bytes"]
    with PeakMemory() as mem:
        session.run("Preprocess")
    assert 0.5 <= predicted / mem.peak <= 2, (predicted, mem.peak)


def mca_d0() -> AnnData:
    """MCA D0 after QC: 37,947 cells, 9,857 genes, 15.1M values (398 per cell)."""
    n, m, per = 37_947, 9_857, 398
    k = np.arange(n * per, dtype=np.int64)
    indices = ((k % per) * 24 + k // per % 24).astype(np.int32) % m
    indptr = np.arange(0, n * per + 1, per, dtype=np.int32)
    X = sparse.csr_matrix((np.ones(n * per, np.float32), indices, indptr), (n, m))
    adata = AnnData(X, obs=pd.DataFrame(index=map(str, range(n))))
    adata.layers["counts"] = X
    return adata


# Pyodide 314.0.7 in node on MCA D0 (fresh runtime each; wasm buffer after minus
# allocated before, so upper bounds except QC, an earlier less clean run: a lower one)
@pytest.mark.parametrize(
    "step, params, measured_mb",
    [
        ("qc", {"layer": "counts"}, 332),
        ("preprocess", {"layer": "counts"}, 383),
        ("preprocess", {"layer": "counts", "subset_hvg": True}, 133),
    ],
    ids=["qc", "preprocess", "preprocess-subset_hvg"],
)
def test_wasm_within_1_3_of_measured_in_pyodide(step, params, measured_mb):
    predicted = estimate(step, params, mca_d0(), platform="wasm")["memory_bytes"]
    assert 1 / 1.3 <= predicted / (measured_mb * 1e6) <= 1.3, predicted


def d0_processed(n_obs=37_947, n_vars=8_804, per_cell=356, n_leiden=30) -> AnnData:
    """MCA D0 after Preprocess, PCA, Neighbors and Cluster: 8,804 genes, 13.5M
    values (15.1M × 8,804 / 9,857), a 30-component PCA, k = 20 neighbors (1.02M
    graph edges, as the web app's estimates imply), 30 leiden clusters, a
    random 2-way "batch" and 6-way "sample"."""
    rng = np.random.default_rng(0)
    k = np.arange(n_obs * per_cell, dtype=np.int64)
    indices = ((k % per_cell) * 24 + k // per_cell % 24).astype(np.int32) % n_vars
    indptr = np.arange(0, n_obs * per_cell + 1, per_cell, dtype=np.int32)
    ones = np.ones(n_obs * per_cell, np.float32)
    X = sparse.csr_matrix((ones, indices, indptr), (n_obs, n_vars))
    obs = pd.DataFrame(
        {
            "leiden": pd.Categorical(rng.integers(n_leiden, size=n_obs)),
            "batch": pd.Categorical(rng.integers(2, size=n_obs)),
            "sample": pd.Categorical(rng.integers(6, size=n_obs)),
        },
        index=map(str, range(n_obs)),
    )
    adata = AnnData(X, obs=obs)
    adata.layers["counts"] = X
    adata.obsm["X_pca"] = np.zeros((n_obs, 30), np.float32)
    per_row = 27  # edges per cell
    edges = rng.integers(n_obs, size=n_obs * per_row)
    adata.obsp["connectivities"] = sparse.csr_matrix(
        (np.ones(edges.size, np.float32), edges, np.arange(0, edges.size + 1, per_row)),
        (n_obs, n_obs),
    )
    adata.uns["neighbors"] = {"connectivities_key": "connectivities"}
    return adata


DESEQ2 = {
    "method": "pseudobulk_deseq2",
    "groupby": "batch",
    "sample_key": "sample",
    "layer": "counts",
}
# Pyodide 314.0.7 in node, MCA D0 after Preprocess, PCA, Neighbors and Cluster
# (37,947 cells; fresh runtime each; wasm buffer after minus live heap before,
# so memory is an upper bound)
D0_38K = [
    ("neighbors", {"use_rep": "X_pca", "n_neighbors": 20}, 111, 10.4),
    ("umap", {}, 222, 50.5),
    ("cluster", {}, 188, 3.1),
    (
        "integration",
        {"flavor": "harmony", "use_rep": "X_pca", "group_by": "batch"},
        320,
        103.9,
    ),
    (
        "differential_expression",
        {"method": "wilcoxon", "groupby": "leiden", "layer": "X"},
        330,
        179.0,
    ),
    ("differential_expression", DESEQ2, 603, 50.3),
]


@pytest.mark.parametrize(
    "step, params, measured_mb, measured_s",
    D0_38K,
    ids=["neighbors", "umap", "cluster", "harmony", "wilcoxon", "pseudobulk_deseq2"],
)
def test_wasm_within_1_5_of_measured_in_pyodide_at_38k(
    step, params, measured_mb, measured_s
):
    est = estimate(step, params, d0_processed(), platform="wasm")
    assert 1 / 1.5 <= est["memory_bytes"] / (measured_mb * 1e6) <= 1.5, est
    assert 1 / 1.5 <= est["seconds_hint"] / measured_s <= 1.5, est
