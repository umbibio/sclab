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
    assert f["lam"] > 0

    # seed: same seed, same result; another seed moves only the band
    again = expression_trend(adata, "g", "t", fit="spline", n_grid=50)["fit"]
    assert again == f
    other = expression_trend(adata, "g", "t", fit="spline", n_grid=50, seed=1)["fit"]
    assert other["y"] == f["y"] and other["lo"] != f["lo"]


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
    # curve shifted (the width bins map onto each other), stiff ones too
    shifted = _trend_adata(x + 0.5, adata.X[:, 0])
    for lam in (1e-6, 1e-4, 1.0, 10.0):
        kw = dict(fit="spline", period=1.0, smoothing=lam, n_grid=1001)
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


@pytest.mark.parametrize("period", [None, 1.0])
def test_spline_gcv_near_best(period):
    # a narrow peak: the best λ is small (scipy's own GCV, lam=None, misses it)
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 1, 20_000)
    def truth(x):
        return 1 + np.sin(2 * np.pi * x) + 2 * np.exp(-(((x - 0.5) / 0.03) ** 2))

    adata = _trend_adata(x, truth(x) + rng.normal(0, 1, len(x)))

    def error(smoothing=None):
        kw = dict(fit="spline", period=period, smoothing=smoothing)
        f = expression_trend(adata, "g", "t", **kw)["fit"]
        return np.mean((np.asarray(f["y"]) - truth(np.asarray(f["x"]))) ** 2)

    best = min(error(lam) for lam in 10.0 ** np.arange(-10, 0, 0.5))
    assert error() < 1.5 * best


def test_spline_smoothing_and_few_bins():
    rng = np.random.default_rng(2)
    x = rng.uniform(0, 1, 2000)
    adata = _trend_adata(x, np.cos(3 * x) + rng.normal(0, 0.5, len(x)))
    gcv = expression_trend(adata, "g", "t", fit="spline")["fit"]
    # the λ reported is the one GCV used: passing it back gives the same fit
    same = expression_trend(adata, "g", "t", fit="spline", smoothing=gcv["lam"])
    assert same["fit"]["lam"] == gcv["lam"]
    np.testing.assert_allclose(same["fit"]["y"], gcv["y"], rtol=1e-6)
    stiff = expression_trend(adata, "g", "t", fit="spline", smoothing=1e3)["fit"]
    assert stiff["lam"] == 1e3
    curvature = lambda f: np.abs(np.diff(f["y"], 2)).max()  # noqa: E731
    assert curvature(stiff) < curvature(gcv) / 10

    zeros = expression_trend(_trend_adata(x, 0 * x), "g", "t", fit="spline")["fit"]
    assert set(zeros["y"] + zeros["lo"] + zeros["hi"]) == {0}

    for period in (None, 1.0):  # λ = 0: the interpolating spline
        kw = dict(fit="spline", period=period, smoothing=0)
        assert np.isfinite(expression_trend(adata, "g", "t", **kw)["fit"]["y"]).all()
    nobody = np.zeros(adata.n_obs, dtype=bool)
    assert expression_trend(adata, "g", "t", fit="spline", mask=nobody)["fit"] is None

    few = _trend_adata(rng.integers(0, 4, 100), rng.normal(0, 1, 100))
    with pytest.raises(ValueError, match="5 or more"):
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
