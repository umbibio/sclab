import json
import warnings
from statistics import NormalDist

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


def _trend_adata(x, y):
    adata = AnnData(np.asarray(y, dtype=np.float64)[:, None])
    adata.var_names = ["g"]
    adata.obs["t"] = np.asarray(x, dtype=np.float64)
    return adata


def _loess_no_warnings(adata, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return expression_trend(adata, "g", "t", fit="loess", **kw)["fit"]


def test_loess_continuous_unchanged():
    # values from the implementation before ties were handled
    rng = np.random.default_rng(7)
    t = rng.uniform(0, 10, 60)
    y = np.abs(np.sin(t) + rng.normal(0, 0.3, 60)).astype(np.float32)
    f = _loess_no_warnings(_trend_adata(t, y), n_grid=5)
    expected = {
        "x": [0.0373424205208, 2.51675752398, 4.99617262743, 7.47558773089, 9.95500283434],
        "y": [0.281734350505, 0.520516051742, 0.93943622484, 0.833772213035, 0.351707810986],
        "lo": [0.0482865546473, 0.37509593024, 0.785985326614, 0.663760542257, 0.087541908949],
        "hi": [0.515182146362, 0.665936173245, 1.09288712307, 1.00378388381, 0.615873713023],
    }
    for key, values in expected.items():
        np.testing.assert_allclose(f[key], values, rtol=1e-9)


def test_loess_two_levels():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 2, 200) * 3.0 + 1.0  # levels 1 and 4
    y = rng.normal(0, 0.5, 200) + np.where(x == 1, 2.0, 5.0)
    f = _loess_no_warnings(_trend_adata(x, y))
    gx, gy = np.asarray(f["x"]), np.asarray(f["y"])
    assert np.isfinite([f["y"], f["lo"], f["hi"]]).all()
    m1, m4 = y[x == 1].mean(), y[x == 4].mean()
    np.testing.assert_allclose([gy[0], gy[-1]], [m1, m4], rtol=1e-9)
    np.testing.assert_allclose(gy, m1 + (m4 - m1) * (gx - 1) / 3, rtol=1e-9)
    assert np.all(np.asarray(f["lo"]) < gy) and np.all(gy < np.asarray(f["hi"]))


def test_loess_one_level():
    rng = np.random.default_rng(0)
    y = rng.normal(3, 1, 50)
    f = _loess_no_warnings(_trend_adata(np.full(50, 2.0), y), n_grid=7)
    np.testing.assert_allclose(f["x"], 2.0)
    np.testing.assert_allclose(f["y"], y.mean())
    # the band is the mean's: sd / sqrt(n)
    half = NormalDist().inv_cdf(0.975) * y.std(ddof=1) / np.sqrt(50)
    np.testing.assert_allclose(np.asarray(f["hi"]) - f["y"], half, rtol=1e-9)


@pytest.mark.parametrize("n", [300, 3000])
def test_loess_integer_ties(n):
    rng = np.random.default_rng(1)
    x = rng.poisson(1.5, n)
    y = x * 0.5 + rng.normal(0, 1, n)
    f = _loess_no_warnings(_trend_adata(x, y), n_grid=50)
    assert np.isfinite([f["y"], f["lo"], f["hi"]]).all()
    assert np.abs(np.asarray(f["y"]) - 0.5 * np.asarray(f["x"])).max() < 1.0  # sparse tail


def test_spline_recovers_curve():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 2 * np.pi, 4000)
    truth = lambda x: 2 + np.sin(x)  # noqa: E731
    adata = _trend_adata(x, truth(x) + rng.normal(0, 0.3, len(x)))
    f = expression_trend(adata, "g", "t", fit="spline", n_grid=50)["fit"]
    gx, gy, lo, hi = (np.asarray(f[k]) for k in ("x", "y", "lo", "hi"))
    np.testing.assert_allclose(gx, np.linspace(x.min(), x.max(), 50))
    assert np.abs(gy - truth(gx)).max() < 0.1
    assert np.mean((lo <= truth(gx)) & (truth(gx) <= hi)) >= 0.8
    assert np.all(lo < hi) and 0.01 < np.median(hi - lo) < 0.2
    assert f["roughness"] == 1 and f["lam"] == 1 / f["grid_size"] / 10

    # seed: same seed, same result; another seed moves only the band
    again = expression_trend(adata, "g", "t", fit="spline", n_grid=50)["fit"]
    assert again == f
    other = expression_trend(adata, "g", "t", fit="spline", n_grid=50, seed=1)["fit"]
    assert other["y"] == f["y"] and other["lo"] != f["lo"]


@pytest.mark.parametrize("period", [None, 1.0])
def test_spline_is_ndbspline(period):
    # the default is Guided Pseudotime's fit: NDBSpline with roughness 1
    from sclab.tools.cellflow.utils.interpolate import NDBSpline

    rng = np.random.default_rng(4)
    x = rng.uniform(0, 1, 3000)
    y = np.cos(2 * np.pi * x) + rng.normal(0, 0.5, len(x))
    f = expression_trend(_trend_adata(x, y), "g", "t", fit="spline", period=period)
    f = f["fit"]
    t_range = (0, 1) if period else (x.min(), x.max())
    F = NDBSpline(t_range=t_range, periodic=period is not None, roughness=1)
    F.fit(x, y[:, None])
    assert (f["grid_size"], f["lam"]) == (F.grid_size, F.lam)
    np.testing.assert_allclose(f["y"], F(np.asarray(f["x"]))[:, 0], atol=1e-9)


def test_spline_periodic():
    rng = np.random.default_rng(1)
    x = rng.uniform(-1, 2, 6000)  # three cycles of period 1
    truth = lambda x: 2 + np.sin(2 * np.pi * x)  # noqa: E731
    adata = _trend_adata(x, truth(x) + rng.normal(0, 0.3, len(x)))
    out = expression_trend(
        adata, "g", "t", fit="spline", period=1.0, n_grid=1001, binning="width"
    )
    f = out["fit"]
    gx, gy = np.asarray(f["x"]), np.asarray(f["y"])
    np.testing.assert_allclose(gx, np.linspace(0, 1, 1001))
    assert np.abs(gy - truth(gx)).max() < 0.1
    assert gy[0] == pytest.approx(gy[-1], abs=1e-9)  # value at the wrap
    slope0, slope1 = np.diff(gy)[[0, -1]] / (gx[1] - gx[0])
    assert slope0 == pytest.approx(slope1, rel=1e-3)  # slope at the wrap
    # no seam anywhere: the fit to the cycle shifted by half is the same
    # curve shifted (the grids map onto each other)
    shifted = _trend_adata(x + 0.5, adata.X[:, 0])
    for roughness in (0, 1, 3):
        kw = dict(fit="spline", period=1.0, roughness=roughness, n_grid=1001)
        a = np.asarray(expression_trend(adata, "g", "t", **kw)["fit"]["y"])
        b = np.asarray(expression_trend(shifted, "g", "t", **kw)["fit"]["y"])
        np.testing.assert_allclose(b[:-1], np.roll(a[:-1], 500), atol=1e-6)
    bins = out["bins"]
    assert (bins["left"].iloc[0], bins["right"].iloc[-1]) == (0.0, 1.0)
    assert bins["n"].sum() == len(x)
    q = expression_trend(adata, "g", "t", period=1.0)["bins"]
    assert (q["left"].iloc[0], q["right"].iloc[-1]) == (0.0, 1.0)
    assert q["n"].sum() == len(x)
    # bins as for x already wrapped
    wrapped = expression_trend(_trend_adata(x % 1, adata.X[:, 0]), "g", "t")
    pd.testing.assert_frame_equal(q.iloc[1:-1], wrapped["bins"].iloc[1:-1])


def test_spline_roughness_and_few_values():
    rng = np.random.default_rng(2)
    x = rng.uniform(0, 1, 2000)
    adata = _trend_adata(x, np.cos(3 * x) + rng.normal(0, 0.5, len(x)))
    fits = {
        r: expression_trend(adata, "g", "t", fit="spline", roughness=r)["fit"]
        for r in (0, 1, 3)
    }
    for r, f in fits.items():
        assert f["roughness"] == r and f["lam"] == 1 / f["grid_size"] / 10**r
    curvature = lambda f: np.abs(np.diff(f["y"], 2)).max()  # noqa: E731
    assert curvature(fits[0]) < curvature(fits[1]) < curvature(fits[3])

    zeros = expression_trend(_trend_adata(x, 0 * x), "g", "t", fit="spline")["fit"]
    assert set(zeros["y"] + zeros["lo"] + zeros["hi"]) == {0}

    nobody = np.zeros(adata.n_obs, dtype=bool)
    assert expression_trend(adata, "g", "t", fit="spline", mask=nobody)["fit"] is None

    for few in (rng.integers(0, 2, 100), np.full(100, 3.0)):  # no grid of 4+
        few = _trend_adata(few, rng.normal(0, 1, 100))
        with pytest.raises(ValueError, match="4 or more"):
            expression_trend(few, "g", "t", fit="spline")
        expression_trend(few, "g", "t", fit="loess")  # LOESS still fits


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
        expression_trend(adata, "g0", "t", fit="cubic")
    with pytest.raises(ValueError, match="LOESS is not periodic; use fit='spline'"):
        expression_trend(adata, "g0", "t", fit="loess", period=1.0)
    with pytest.raises(ValueError, match="period"):
        expression_trend(adata, "g0", "t", period=0)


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


def split_adata():
    adata = make_adata(n=600)
    rng = np.random.default_rng(1)
    split = np.array(["y", "x", "z"], dtype=object)[rng.integers(0, 3, 600)]
    split[5:8] = None  # a missing split label
    split[adata.obs["grp"].to_numpy() == "a"] = "z"  # group a has one split only
    adata.obs["spl"] = pd.Categorical(split, ["z", "x", "y", "unused"])
    return adata


def test_split_by_entries_and_numbers():
    adata = split_adata()
    out = expression_by_group(adata, "g1", "grp", split_by="spl", n_points=5, seed=2)
    json.dumps(out)
    obs, x = adata.obs, dense(adata, "g1")
    keep = (obs["grp"].notna() & obs["spl"].notna()).to_numpy()
    expected = [
        (g, s)
        for g in ["c", "b", "a"]
        for s in ["z", "x", "y"]
        if ((obs["grp"] == g) & (obs["spl"] == s)).any()  # a: only z
    ]
    assert [(e["group"], e["split"]) for e in out["groups"]] == expected
    assert len(expected) == 7  # empty combinations (a, x), (a, y) omitted
    assert out["split_by"] == "spl" and out["groupby"] == "grp"
    assert out["splits"] == ["z", "x", "y"]  # "unused" has no cells

    # one grid and one bandwidth for all, as without the split
    pooled = x[keep & (x > 0)]
    assert out["bandwidth"] == pytest.approx(pooled.std(ddof=1) * len(pooled) ** -0.2)
    grid = np.linspace(x[keep].min(), x[keep].max(), 64)
    assert all(e["grid"] == out["groups"][0]["grid"] for e in out["groups"])
    np.testing.assert_allclose(out["groups"][0]["grid"], grid)

    rng = np.random.default_rng(2)  # points: one RNG, entry order
    for e in out["groups"]:
        in_entry = (obs["grp"] == e["group"]) & (obs["spl"] == e["split"])
        cells = np.flatnonzero(in_entry.to_numpy())
        v = x[cells]
        q1, q3 = np.quantile(v, [0.25, 0.75])
        assert e["n"] == len(v)
        assert e["n_expressing"] == (v > 0).sum()
        assert e["mean"] == pytest.approx(v.mean())
        assert (e["q1"], e["median"], e["q3"]) == pytest.approx((q1, np.median(v), q3))
        assert (e["min"], e["max"]) == (v.min(), v.max())
        assert integral(e["density"], e["grid"]) == pytest.approx(
            1 - e["zero_fraction"]
        )
        sample = np.sort(rng.choice(cells, min(5, len(cells)), False))
        assert e["points"] == {"index": sample.tolist(), "value": x[sample].tolist()}


def test_split_by_colors_match_color_spec():
    pytest.importorskip("plotly")
    from sclab.dataset.plotter._backends import color_spec

    adata = split_adata()
    out = expression_by_group(adata, "g1", "grp", split_by="spl")
    colors = color_spec(adata.obs["spl"])["colors"]  # as the scatter plots
    assert out["split_colors"] == {s: colors[s] for s in ["z", "x", "y"]}
    # a string column is colored as its categorical version
    adata.obs["spl"] = adata.obs["spl"].astype(object)
    strs = expression_by_group(adata, "g1", "grp", split_by="spl")
    assert strs["splits"] == ["x", "y", "z"]
    cat = color_spec(adata.obs["spl"].astype("category"))["colors"]
    assert strs["split_colors"] == {s: cat[s] for s in ["x", "y", "z"]}
    flag = expression_by_group(adata, "g1", "grp", split_by="flag")
    assert flag["splits"] == ["False", "True"]
    flag_colors = color_spec(adata.obs["flag"])["colors"]
    assert flag["split_colors"] == {s: flag_colors[s] for s in ["False", "True"]}


def test_split_by_errors_mask_and_min_max():
    adata = split_adata()
    with pytest.raises(ValueError, match="differ"):
        expression_by_group(adata, "g1", "grp", split_by="grp")
    with pytest.raises(KeyError):
        expression_by_group(adata, "g1", "grp", split_by="nope")
    with pytest.raises(ValueError, match="split_by"):
        expression_by_group(adata, "g1", "grp", split_by="t")

    # the missing split label (cells 5-7) is left out
    out = expression_by_group(adata, "g1", "grp", split_by="spl")
    kept = adata.obs["grp"].notna() & adata.obs["spl"].notna()
    assert sum(e["n"] for e in out["groups"]) == kept.sum()

    # a mask still applies; same as on the subset
    mask = adata.obs["t"].to_numpy() < 5
    masked = expression_by_group(adata, "g1", "grp", mask=mask, split_by="spl")
    sub = expression_by_group(adata[mask].copy(), "g1", "grp", split_by="spl")
    assert masked["groups"] == sub["groups"]
    assert sum(e["n"] for e in masked["groups"]) == (kept & mask).sum()

    # min/max without a split too, and nothing else changes
    plain = expression_by_group(adata, "g1", "grp")
    x = dense(adata, "g1")
    for g in plain["groups"]:
        v = x[(adata.obs["grp"] == g["group"]).to_numpy()]
        assert (g["min"], g["max"]) == (v.min(), v.max())
        assert "split" not in g
    assert "splits" not in plain and "split_colors" not in plain
