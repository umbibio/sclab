import json

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy import sparse

from sclab.dataset.processor._selection_code import embed_mask
from sclab.tools import expression_by_group, expression_trend


def make_adata(fmt=np.asarray, n=300) -> AnnData:
    rng = np.random.default_rng(0)
    X = rng.poisson(0.8, (n, 4)) * rng.gamma(2.0, 1.0, (n, 4))
    adata = AnnData(fmt(X.astype(np.float32)))
    adata.var_names = [f"g{i}" for i in range(4)]
    groups = np.array(["b", "a", "c"])[rng.integers(0, 3, n)].astype(object)
    groups[:5] = None  # left out
    adata.obs["grp"] = pd.Categorical(groups, ["c", "b", "a", "empty"])
    adata.obs["t"] = rng.uniform(0, 10, n)
    adata.obs["flag"] = rng.integers(0, 2, n).astype(bool)
    adata.layers["double"] = fmt(2 * X.astype(np.float32))
    return adata


def integral(y, x):  # trapezoid rule (np.trapz is gone in numpy 2)
    y, x = np.asarray(y), np.asarray(x)
    return np.sum((y[1:] + y[:-1]) / 2 * np.diff(x))


def dense(adata, gene, layer=None):
    X = adata.X if layer is None else adata.layers[layer]
    X = X.toarray() if sparse.issparse(X) else X
    return X[:, list(adata.var_names).index(gene)].astype(np.float64)


@pytest.mark.parametrize("fmt", [np.asarray, sparse.csr_matrix])
def test_by_group_numbers(fmt):
    adata = make_adata(fmt)
    out = expression_by_group(adata, "g1", "grp", n_points=7, seed=3)
    json.dumps(out)  # JSON-friendly
    groups = out["groups"]
    assert [g["group"] for g in groups] == ["c", "b", "a"]  # category order
    x, obs = dense(adata, "g1"), adata.obs["grp"]
    expressing = x[obs.notna().to_numpy() & (x > 0)]
    h = expressing.std(ddof=1) * len(expressing) ** -0.2
    assert out["bandwidth"] == pytest.approx(h)
    grid = np.linspace(x[obs.notna()].min(), x[obs.notna()].max(), 64)
    for g in groups:
        v = x[(obs == g["group"]).to_numpy()]
        q1, q3 = np.quantile(v, [0.25, 0.75])
        assert g["n"] == len(v)
        assert g["n_expressing"] == (v > 0).sum()
        assert g["pct_expressing"] == pytest.approx(100 * (v > 0).mean())
        assert g["zero_fraction"] == pytest.approx((v == 0).mean())
        assert g["mean"] == pytest.approx(v.mean())
        assert g["median"] == pytest.approx(np.median(v))
        assert (g["q1"], g["q3"]) == pytest.approx((q1, q3))
        iqr = q3 - q1
        assert g["whisker_low"] == pytest.approx(v[v >= q1 - 1.5 * iqr].min())
        assert g["whisker_high"] == pytest.approx(v[v <= q3 + 1.5 * iqr].max())
        np.testing.assert_allclose(g["grid"], grid)  # shared axis
        # density: KDE of the expressing cells, integral = expressing fraction
        e = v[v > 0]
        kde = np.exp(-0.5 * ((grid[:, None] - e) / h) ** 2).sum(1)
        density = np.asarray(g["density"])
        np.testing.assert_allclose(density / density.max(), kde / kde.max())
        assert integral(density, grid) == pytest.approx(g["pct_expressing"] / 100)
        idx, val = g["points"]["index"], g["points"]["value"]
        assert len(idx) == 7 and idx == sorted(idx)
        assert (obs.iloc[idx] == g["group"]).all()
        np.testing.assert_allclose(val, x[idx])
    assert expression_by_group(adata, "g1", "grp", n_points=7, seed=3) == out
    assert "points" not in expression_by_group(adata, "g1", "grp")["groups"][0]

    doubled = expression_by_group(adata, "g1", "grp", layer="double")
    assert [g["mean"] for g in doubled["groups"]] == pytest.approx(
        [2 * g["mean"] for g in groups]
    )


def test_binned_kde_matches_exact():
    from sclab.tools._gene_expression_summary import _kde

    rng = np.random.default_rng(1)
    values = rng.gamma(2.0, 1.0, 50_000)
    grid = np.linspace(values.min(), values.max(), 64)
    h = values.std(ddof=1) * len(values) ** -0.2
    binned = _kde(values, grid, h)
    exact = np.exp(-0.5 * ((grid[:, None] - values) / h) ** 2).sum(1)
    np.testing.assert_allclose(binned, exact, rtol=1e-3, atol=1e-3 * exact.max())


def test_by_group_threshold_bool_and_string_groups():
    adata = make_adata()
    out = expression_by_group(adata, "g0", "flag", expr_threshold=1.0)
    x = dense(adata, "g0")
    assert [g["group"] for g in out["groups"]] == ["False", "True"]
    for g, flag in zip(out["groups"], [False, True]):
        v = x[adata.obs["flag"].to_numpy() == flag]
        assert g["n_expressing"] == (v > 1).sum()
        assert g["zero_fraction"] == pytest.approx((v <= 1).mean())
        assert integral(g["density"], g["grid"]) == pytest.approx(
            g["pct_expressing"] / 100
        )
    adata.obs["s"] = adata.obs["grp"].astype(object)
    strings = expression_by_group(adata, "g0", "s")
    assert [g["group"] for g in strings["groups"]] == ["a", "b", "c"]


def test_masks():
    adata = make_adata()
    mask = adata.obs["t"].to_numpy() < 5
    adata.uns["sclab"] = {"selections": {"sel1": {"mask": mask}}}
    by_array = expression_by_group(adata, "g2", "grp", mask=mask)
    assert expression_by_group(adata, "g2", "grp", mask="sel1") == by_array
    recorded = embed_mask(adata, "sel1")  # as in exported code
    assert expression_by_group(adata, "g2", "grp", mask=recorded) == by_array
    sub = expression_by_group(adata[mask].copy(), "g2", "grp")
    assert by_array["groups"] == sub["groups"]

    trend = expression_trend(adata, "g2", "t", mask="sel1", bins=5)
    pd.testing.assert_frame_equal(
        trend["bins"], expression_trend(adata[mask].copy(), "g2", "t", bins=5)["bins"]
    )
    assert trend["n"] == mask.sum()

    with pytest.raises(KeyError, match="nope"):
        expression_by_group(adata, "g2", "grp", mask="nope")
    for bad in (mask[:-1], mask.astype(int), 3, [0.5] * adata.n_obs):
        with pytest.raises(ValueError):
            expression_by_group(adata, "g2", "grp", mask=bad)
        with pytest.raises(ValueError):
            expression_trend(adata, "g2", "t", mask=bad)


def test_trend_bins_and_nan():
    adata = make_adata()
    t = adata.obs["t"].to_numpy().copy()
    t[[3, 10, 20]] = np.nan
    adata.obs["t"] = t
    out = expression_trend(adata, "g3", "t", bins=4, expr_threshold=0.5)
    assert out["n_dropped"] == 3 and out["n"] == adata.n_obs - 3
    bins = out["bins"]
    assert list(bins.columns) == [
        "left", "right", "center", "n", "mean", "sd", "sem",
        "q1", "median", "q3", "pct_expressing",
    ]  # fmt: skip
    keep = ~np.isnan(t)
    x, y = t[keep], dense(adata, "g3")[keep]
    edges = np.quantile(x, np.linspace(0, 1, 5))
    np.testing.assert_allclose(bins["left"], edges[:-1])
    np.testing.assert_allclose(bins["right"], edges[1:])
    which = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, 3)
    for i, row in bins.iterrows():
        v = y[which == i]
        assert row["n"] == len(v)
        assert row["mean"] == pytest.approx(v.mean())
        assert row["sd"] == pytest.approx(v.std(ddof=1))
        assert row["sem"] == pytest.approx(v.std(ddof=1) / np.sqrt(len(v)))
        assert row[["q1", "median", "q3"]].tolist() == pytest.approx(
            np.quantile(v, [0.25, 0.5, 0.75])
        )
        assert row["pct_expressing"] == pytest.approx(100 * (v > 0.5).mean())
    assert bins["n"].sum() == out["n"]

    width = expression_trend(adata, "g3", "t", bins=4, binning="width")["bins"]
    np.testing.assert_allclose(width["center"], np.linspace(x.min(), x.max(), 9)[1::2])


def test_quantile_ties_and_empty_bins():
    adata = make_adata()
    t = adata.obs["t"].to_numpy().copy()
    t[: adata.n_obs // 2] = 0.0  # half the cells tied at 0
    adata.obs["t"] = t
    bins = expression_trend(adata, "g0", "t", bins=10)["bins"]
    assert bins["left"].is_unique and len(bins) == 6  # 5 tied edges merged
    assert bins["n"].iloc[0] >= adata.n_obs // 2
    assert bins["n"].sum() == adata.n_obs

    t[t > 0] = 9 + t[t > 0] / 10  # nothing between 1 and 9: empty width bins
    adata.obs["t"] = t
    width = expression_trend(adata, "g0", "t", bins=10, binning="width")["bins"]
    assert len(width) == 2 and width["n"].sum() == adata.n_obs


def test_loess_recovers_curve():
    rng = np.random.default_rng(0)
    n = 4000
    x = rng.uniform(0, 2 * np.pi, n)
    truth = lambda x: 2 + np.sin(x)  # noqa: E731
    y = truth(x) + rng.normal(0, 0.3, n)
    adata = AnnData(sparse.csr_matrix(y[:, None]))
    adata.var_names = ["g"]
    adata.obs["t"] = x
    out = expression_trend(adata, "g", "t", fit="loess", frac=0.1, n_grid=50)
    f = out["fit"]
    assert len(f["x"]) == 50
    again = expression_trend(adata, "g", "t", fit="loess", frac=0.1, n_grid=50)
    assert again["fit"] == f  # deterministic
    gx, gy, lo, hi = (np.asarray(f[k]) for k in ("x", "y", "lo", "hi"))
    np.testing.assert_allclose(gx, np.linspace(x.min(), x.max(), 50))
    assert np.abs(gy - truth(gx)).max() < 0.1
    assert np.mean((lo <= truth(gx)) & (truth(gx) <= hi)) >= 0.8
    assert np.all(lo < gy) and np.all(gy < hi)
    # se: about sigma / sqrt(effective cells) in the middle
    assert 0.01 < np.median(hi - lo) < 0.2

    # a straight line is fit exactly by a local line
    adata.X = sparse.csr_matrix((3 * x - 1)[:, None])
    exact = expression_trend(adata, "g", "t", fit="loess")["fit"]
    np.testing.assert_allclose(exact["y"], 3 * np.asarray(exact["x"]) - 1, atol=1e-8)
    assert expression_trend(adata, "g", "t")["fit"] is None


def test_errors():
    adata = make_adata()
    with pytest.raises(KeyError, match="nope"):
        expression_by_group(adata, "nope", "grp")
    with pytest.raises(KeyError):
        expression_by_group(adata, "g0", "no_column")
    with pytest.raises(KeyError):
        expression_by_group(adata, "g0", "grp", layer="no_layer")
    with pytest.raises(ValueError, match="categorical"):
        expression_by_group(adata, "g0", "t")
    with pytest.raises(KeyError, match="nope"):
        expression_trend(adata, "nope", "t")
    with pytest.raises(KeyError):
        expression_trend(adata, "g0", "no_column")
    with pytest.raises(KeyError):
        expression_trend(adata, "g0", "t", layer="no_layer")
    for key in ("grp", "flag"):
        with pytest.raises(ValueError, match="numeric"):
            expression_trend(adata, "g0", key)
    with pytest.raises(ValueError, match="binning"):
        expression_trend(adata, "g0", "t", binning="log")
    with pytest.raises(ValueError, match="fit"):
        expression_trend(adata, "g0", "t", fit="spline")


def test_lazy_zarr_same_as_loaded(tmp_path):
    pytest.importorskip("zarr")
    from sclab.io import read_adata, write_web_zarr

    adata = make_adata(sparse.csr_matrix)
    path = tmp_path / "web.zarr"
    write_web_zarr(adata, path, csc_layers=["double"])
    lazy = read_adata(path, lazy=True)
    assert lazy.X is None
    eager = read_adata(path)
    for layer in (None, "double"):
        assert expression_by_group(
            lazy, "g1", "grp", layer=layer, n_points=5
        ) == expression_by_group(eager, "g1", "grp", layer=layer, n_points=5)
        a = expression_trend(lazy, "g1", "t", layer=layer, fit="loess")
        b = expression_trend(eager, "g1", "t", layer=layer, fit="loess")
        pd.testing.assert_frame_equal(a.pop("bins"), b.pop("bins"))
        assert a == b
