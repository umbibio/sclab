import json

import anndata
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from sclab.tools.cellflow import gene_peaks
from sclab.tools.cellflow._pseudotime._timeseries import find_single_peaks

KEY = "pseudotime_peaks"
COLUMNS = ["time", "height", "score", "trend_snr", "width", "onset", "offset"]


def _bump(t, center, width=0.06, periodic=True):
    d = t - center
    if periodic:
        d = (d + 0.5) % 1 - 0.5
    return np.exp(-0.5 * (d / width) ** 2)


def _adata():
    rng = np.random.default_rng(0)
    t = rng.uniform(0, 1, 3000)
    profiles = {
        "p20": _bump(t, 0.2),
        "p50": _bump(t, 0.5),
        "p80": _bump(t, 0.8),
        "p03": _bump(t, 0.03),  # wraps around t = 0
        "edge": _bump(t, 0.05, periodic=False),  # still high at t = 0
        "two": _bump(t, 0.25) + _bump(t, 0.75),
        "flat": np.full_like(t, 0.5),
    }
    X = rng.poisson(np.column_stack(list(profiles.values())) * 20 + 0.5)
    adata = anndata.AnnData(
        X.astype(np.float32),
        obs=pd.DataFrame({"pseudotime": t}, index=[f"c{i}" for i in range(t.size)]),
        var=pd.DataFrame(index=list(profiles)),
    )
    adata.layers["counts"] = csr_matrix(adata.X)
    adata.uns["pseudotime"] = {"t_range": [0.0, 1.0], "periodic": True}
    return adata


@pytest.fixture(scope="module")
def result():
    adata = _adata()
    gene_peaks(adata)
    return adata


def test_same_numbers_as_find_single_peaks(result):
    adata = _adata()
    gene_peaks(adata, layer="counts")  # sparse input: same numbers
    expected = find_single_peaks(
        adata.X, adata.obs["pseudotime"].to_numpy(), (0.0, 1.0), progress=False
    )
    for got in (result, adata):
        np.testing.assert_array_equal(got.var[f"{KEY}_time"], expected.times)
        np.testing.assert_array_equal(got.var[f"{KEY}_height"], expected.heights)
        np.testing.assert_array_equal(got.var[f"{KEY}_score"], expected.scores)


def test_known_peaks(result):
    var = result.var
    single = var[f"{KEY}_single"]
    assert single.dtype == bool
    assert single.to_dict() == {
        "p20": True,
        "p50": True,
        "p80": True,
        "p03": True,
        "edge": True,
        "two": False,
        "flat": False,
    }
    for gene, t in {"p20": 0.2, "p50": 0.5, "p80": 0.8, "p03": 0.03}.items():
        assert var.loc[gene, f"{KEY}_time"] == pytest.approx(t, abs=0.02)
        # a Gaussian of sd 0.06 is at half height ±0.0706 from its centre
        width = var.loc[gene, f"{KEY}_offset"] - var.loc[gene, f"{KEY}_onset"]
        assert width % 1 == pytest.approx(0.141, abs=0.02)
    assert (var.loc[single, f"{KEY}_score"] > np.log2(2.5)).all()
    p20 = var.loc["p20"]
    assert p20[f"{KEY}_width"] == pytest.approx(0.141, abs=0.02)
    assert p20[f"{KEY}_onset"] < p20[f"{KEY}_time"] < p20[f"{KEY}_offset"]
    for column in ["time", "height", "score", "width", "onset", "offset"]:
        assert var.loc[["two", "flat"], f"{KEY}_{column}"].isna().all()
    snr = var[f"{KEY}_trend_snr"]
    assert snr.max() == pytest.approx(1.0)
    assert snr["flat"] < 0.1 < snr["p20"]


def test_periodic_width_wraps(result):
    width = result.var[f"{KEY}_width"]
    assert width["p03"] == pytest.approx(width["p50"], abs=0.01)


def test_periodic_onset_wraps(result):
    p03 = result.var.loc["p03"]
    assert p03[f"{KEY}_onset"] == pytest.approx(1 - 0.04, abs=0.02)
    assert p03[f"{KEY}_offset"] == pytest.approx(0.10, abs=0.02)


def test_non_periodic_edge_has_nan_onset():
    adata = _adata()
    gene_peaks(adata, periodic=False)
    edge = adata.var.loc["edge"]
    assert edge[f"{KEY}_single"]
    assert np.isnan(edge[f"{KEY}_onset"])
    assert edge[f"{KEY}_offset"] == pytest.approx(0.05 + 0.07, abs=0.02)
    assert adata.uns[KEY]["periodic"] is False
    assert adata.uns[KEY]["order_by_onset"][-1] == "edge"  # NaN onsets last


def test_stored_outputs(result):
    var_names = list(result.var_names)
    trends = result.varm[f"{KEY}_trends"]
    assert trends.shape == (7, 201) and trends.dtype == np.float32
    assert not np.isnan(trends).any()
    uns = result.uns[KEY]
    json.dumps(uns)
    assert len(uns["grid"]) == 201 and uns["grid"][0] == 0 and uns["grid"][-1] == 1
    assert uns["t_range"] == [0.0, 1.0] and uns["periodic"] is True
    assert uns["order_by_peak"] == ["p03", "edge", "p20", "p50", "p80"]
    assert uns["order_by_onset"] == ["edge", "p20", "p50", "p80", "p03"]
    assert uns["params"] == {
        "time_key": "pseudotime",
        "t_range": [0.0, 1.0],
        "periodic": True,
        "grid_size": 512,
        "zero_weight": 0.2,
        "roughness": 2.0,
        "n_timesteps": 201,
        "prominence": 0.05,
        "width_range": [0.0, 100.0],
        "score_threshold": 2.5,
    }
    assert list(result.var_names) == var_names


def test_gene_mask_and_genes(result):
    adata = _adata()
    adata.var["hvg"] = [True, True, False, True, True, True, False]
    gene_peaks(
        adata, gene_mask="hvg", genes=["p20", "p80", "p03", "flat"], key_added="sub"
    )
    fitted = ["p20", "p03"]  # in both
    var = adata.var
    assert var.loc[fitted, "sub_single"].all()
    assert not var.loc[~var.index.isin(fitted), "sub_single"].any()
    for column in COLUMNS:
        assert var.loc[~var.index.isin(fitted), f"sub_{column}"].isna().all()
    # the fits are per gene: the same peaks as fitting every gene
    for column in ["time", "height", "score", "width", "onset", "offset"]:
        np.testing.assert_array_equal(
            var.loc[fitted, f"sub_{column}"], result.var.loc[fitted, f"{KEY}_{column}"]
        )
    trends = adata.varm["sub_trends"]
    assert trends.shape == (7, 201)
    fit_rows = var.index.isin(fitted)
    assert not np.isnan(trends[fit_rows]).any()
    assert np.isnan(trends[~fit_rows]).all()
    uns = adata.uns["sub"]
    assert uns["order_by_peak"] == ["p03", "p20"]
    assert uns["params"]["gene_mask"] == "hvg"
    assert uns["params"]["genes"] == ["p20", "p80", "p03", "flat"]
    assert KEY not in adata.uns


def test_bad_selection():
    adata = _adata()
    with pytest.raises(KeyError, match="nope"):
        gene_peaks(adata, genes=["p20", "nope"])
    adata.var["num"] = 1.0
    with pytest.raises(TypeError):
        gene_peaks(adata, gene_mask="num")
    adata.var["none"] = False
    with pytest.raises(ValueError, match="no genes"):
        gene_peaks(adata, gene_mask="none")


def test_too_few_cells_for_grid_size():
    adata = _adata()[:800].copy()
    message = r"Too few cells for grid_size=512: 800 cells .* smaller grid_size, e\.g\."
    with pytest.raises(ValueError, match=message):
        gene_peaks(adata)
    with pytest.raises(ValueError, match=message):
        find_single_peaks(adata.X, adata.obs["pseudotime"].to_numpy(), progress=False)
    gene_peaks(adata, grid_size=64)  # as suggested


def test_writes_h5ad(result, tmp_path):
    path = tmp_path / "peaks.h5ad"
    result.write_h5ad(path)
    back = anndata.read_h5ad(path)
    pd.testing.assert_frame_equal(back.var, result.var)
    trends = f"{KEY}_trends"
    np.testing.assert_array_equal(back.varm[trends], result.varm[trends])
    assert list(back.uns[KEY]["order_by_onset"]) == result.uns[KEY]["order_by_onset"]
    assert back.uns[KEY]["params"]["width_range"].tolist() == [0.0, 100.0]
