from importlib.metadata import version

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from packaging.version import Version
from scipy.sparse import csr_matrix

import sclab
import sclab._compat as compat
import sclab.tools.differential_expression._pseudobulk_pydeseq2 as module
from sclab.tools.differential_expression import (
    _edger_preprocessing,
    pseudobulk_pydeseq2,
    pydeseq2_is_available,
)
from sclab.tools.differential_expression._pseudobulk_helpers import pseudobulk_design
from sclab.tools.utils import aggregate_and_filter
from sclab.utils import NotRawCountsError

N_DE = 10
DE_GENES = {f"g{i}" for i in range(N_DE)}
TT_COLUMNS = ["baseMean", "log2FoldChange", "lfcSE", "stat", "pvalue", "padj"]

needs_pydeseq2 = pytest.mark.skipif(
    not pydeseq2_is_available(), reason="pydeseq2 not installed"
)


@pytest.fixture(scope="module")
def adata() -> AnnData:
    rng = np.random.default_rng(0)
    n_obs, n_vars = 480, 150
    grp = np.repeat(["A", "B", "C"], n_obs // 3)
    donor = np.tile(["d1", "d2", "d3", "d4"], n_obs // 4)
    mu = np.full((n_obs, n_vars), 2.0)
    mu[grp == "B", :N_DE] *= 4  # first genes up in B
    X = rng.poisson(mu)
    X[:, -1] = 0  # never expressed
    adata = AnnData(
        csr_matrix(X),
        obs=pd.DataFrame(
            {"grp": grp, "donor": donor}, index=[f"c{i}" for i in range(n_obs)]
        ),
        var=pd.DataFrame(index=[f"g{i}" for i in range(n_vars)]),
    )
    adata.layers["counts"] = adata.X.copy()
    return adata


@needs_pydeseq2
def test_matches_pydeseq2_run_directly(adata):
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    res = pseudobulk_pydeseq2(adata, "grp", "B", "A", random_state=0)
    assert list(res) == ["B_vs_A"]
    tt = res["B_vs_A"]

    aggr = aggregate_and_filter(adata, "grp", None, "counts", 3, 30, False, None)
    counts = pd.DataFrame(
        np.asarray(aggr.X), index=aggr.obs_names, columns=aggr.var_names
    )
    design = pseudobulk_design(aggr, aggr.obs["grp"].astype(str))
    keep = _edger_preprocessing.filter_by_expr(
        counts.T.to_numpy(), design=design.values
    )
    counts = counts.loc[:, keep]
    dds = DeseqDataSet(
        counts=counts,
        metadata=aggr.obs[["grp", "replica"]].astype(str),
        design="~ grp + replica",  # the same model as ~ 0 + grp + replica
        quiet=True,
    )
    dds.deseq2()
    ds = DeseqStats(dds, contrast=["grp", "B", "A"], quiet=True)
    ds.summary()
    expected = ds.results_df

    assert set(tt.index) == set(expected.index) and "g149" not in tt.index
    for column in TT_COLUMNS:
        np.testing.assert_allclose(
            tt.loc[expected.index, column], expected[column], rtol=1e-3, atol=1e-4
        )


@needs_pydeseq2
def test_table_and_recovery(adata):
    res = pseudobulk_pydeseq2(adata, "grp", random_state=0)
    assert set(res) == {"A_vs_rest", "B_vs_rest", "C_vs_rest"}
    tt = res["B_vs_rest"]
    assert list(tt.columns[: len(TT_COLUMNS)]) == TT_COLUMNS
    for column in ("pct_expr_cnd", "pct_expr_ref", "logCPM_cnd", "logCPM_ref"):
        assert column in tt
    assert set(tt.index[:N_DE]) == DE_GENES
    assert (tt.loc[list(DE_GENES), "log2FoldChange"] > 1).all()
    assert (tt.loc[list(DE_GENES), "padj"] < 0.01).all()
    assert tt["pvalue"].dropna().is_monotonic_increasing


@needs_pydeseq2
def test_deterministic_and_n_cpus_free(adata):
    first = pseudobulk_pydeseq2(adata, "grp", "B", "A", random_state=3)
    second = pseudobulk_pydeseq2(adata, "grp", "B", "A", random_state=3, n_cpus=1)
    pd.testing.assert_frame_equal(first["B_vs_A"], second["B_vs_A"])


@needs_pydeseq2
def test_sample_key_and_too_few_samples(adata):
    res = pseudobulk_pydeseq2(adata, "grp", "B", "A", sample_key="donor")
    assert set(res["B_vs_A"].index[:N_DE]) == DE_GENES

    few = adata[~((adata.obs["grp"] == "B") & (adata.obs["donor"] != "d1"))].copy()
    skipped = []
    res = pseudobulk_pydeseq2(
        few, "grp", "B", "A", sample_key="donor", skipped=skipped
    )
    assert res == {}
    assert [s["contrast"] for s in skipped] == ["B_vs_A"]
    assert "at least 2 samples" in skipped[0]["reason"]


@needs_pydeseq2
def test_non_integer_counts_raise(adata):
    corrected = adata.copy()
    corrected.layers["counts"] = corrected.layers["counts"].astype(float) * 1.5
    with pytest.raises(NotRawCountsError, match="integer counts"):
        pseudobulk_pydeseq2(corrected, "grp", "B", "A", check_counts=False)


@needs_pydeseq2
def test_de_dispatch_table_and_citations(adata):
    adata = adata.copy()
    table = sclab.tools.de(
        adata, "grp", method="pseudobulk_deseq2", reference_group="A"
    )
    assert set(table["contrast"]) == {"B_vs_A", "C_vs_A"}
    assert list(table.columns)[-2:] == ["baseMean", "lfcSE"]
    top = table[table["contrast"] == "B_vs_A"].head(N_DE)
    assert set(top["gene"]) == DE_GENES and (top["logFC"] > 1).all()
    params = adata.uns["differential_expression"]["params"]
    assert (
        params["backend"] == "pseudobulk_pydeseq2" and "pydeseq2" in params["versions"]
    )
    assert {"deseq2", "pydeseq2"} <= set(adata.uns["sclab"]["citations"])
    text = sclab.active_citations(adata)
    assert "Love" in text and "Muzellec" in text


def test_missing_package_says_how_to_install(monkeypatch, adata):
    monkeypatch.setattr(compat, "find_spec", lambda name: None)
    with pytest.raises(ImportError, match=r"pydeseq2.*sclab\[de-deseq2\]"):
        pseudobulk_pydeseq2(adata, "grp", "B", "A")
    assert compat.missing("pydeseq2").startswith("Needs pydeseq2")
    assert compat.FEATURES["pydeseq2"].extra == "de-deseq2"


@pytest.mark.skipif(
    not pydeseq2_is_available() or Version(version("pydeseq2")) < Version("0.7.0"),
    reason="pydeseq2 >= 0.7.0 needed (older ones pass inner_max_num_threads always)",
)
def test_threading_backend_under_wasm_gives_the_same_table(monkeypatch, adata):
    # Pyodide has no loky: pydeseq2 must be given joblib's threading backend
    default = pseudobulk_pydeseq2(adata, "grp", "B", "A")
    monkeypatch.setattr(module, "IS_WASM", True)
    assert module._inference(1)._backend == "threading"
    threaded = pseudobulk_pydeseq2(adata, "grp", "B", "A")
    pd.testing.assert_frame_equal(default["B_vs_A"], threaded["B_vs_A"])
