"""The drawn path of Guided Pseudotime: smoothing, projection, automatic path."""

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy.spatial import cKDTree

from sclab.tools.cellflow import (
    drawn_path,
    fit_loop,
    fit_path,
    path_signal,
    principal_curve_order,
    pseudotime,
    pseudotime_curve,
)
from sclab.tools.cellflow._drawn_path import (
    auto_path,
    project_on_path,
    project_path,
    smooth_path,
)
from sclab.tools.cellflow.pseudotime_tools import normalized_snr

from ...test_utils import simple_loop_adata, u_shape

CIRCLE = "M1,0L0.7,0.7L0,1L-0.7,0.7L-1,0L-0.7,-0.7L0,-1L0.7,-0.7L1,0"


# project_on_path before its KD-tree: the 3 nearest path points by a full argsort
# of each cell's distances. Stable, as ties (duplicated path points) have no
# defined order in the default sort.
def _project_on_path_by_argsort(time_points, data_points, path_points, index):
    T = time_points
    X = data_points
    P = path_points

    # the 3 nearest path points of each cell, by chunks of cells: the distances
    # take 32 bytes per cell and path point (complex difference, abs, argsort)
    idxs = np.empty((len(X), 3), dtype=np.intp)
    step = max(1, 64 * 2**20 // (32 * len(P)))
    for i in range(0, len(X), step):
        distances = np.abs(X[i : i + step, None] - P[None, :])
        idxs[i : i + step] = np.sort(np.argsort(distances, axis=1, kind="stable")[:, :3], axis=1)

    drawn_path = pd.Series(index=index, dtype=float)
    drawn_path_residue = pd.Series(index=index, dtype=float)

    T1, T2, T3 = T[idxs].T
    P1, P2, P3 = P[idxs].T

    A = P2 - P1
    B = X - P1
    C = P2 - X
    d = B.real * A.real + B.imag * A.imag
    e = A.real * C.real + A.imag * C.imag
    gap = np.abs(B - d * A / np.abs(A) ** 2)
    m = mask1 = (d > 0) * (e > 0)
    pseudotime = T1[m] + d[m] / np.abs(A[m]) * (T2[m] - T1[m])
    drawn_path.loc[m] = pseudotime
    drawn_path.loc[m] = pseudotime
    drawn_path_residue.loc[m] = gap[m]

    if (~mask1).sum() > 0:
        A = P3[~mask1] - P1[~mask1]
        B = X[~mask1] - P1[~mask1]
        C = P3[~mask1] - X[~mask1]
        d = B.real * A.real + B.imag * A.imag
        e = A.real * C.real + A.imag * C.imag
        gap = np.abs(B - d * A / np.abs(A) ** 2)
        m = mask2 = np.zeros_like(mask1)
        mask2[~mask1] = submsk = (d > 0) * (e > 0)
        pseudotime = T1[m] + d[submsk] / np.abs(A[submsk]) * (T3[m] - T1[m])
        drawn_path.loc[m] = pseudotime
        drawn_path_residue.loc[m] = gap[submsk]

    return drawn_path, drawn_path_residue


@pytest.mark.parametrize("ties", ["none", "duplicated path points", "grid"])
def test_projection_equals_full_argsort_of_distances(ties):
    for seed in range(20):
        rng = np.random.default_rng(seed)
        n, m = rng.integers(5, 300), rng.integers(5, 400)
        P = rng.normal(size=m) + 1j * rng.normal(size=m)
        X = rng.normal(size=n) + 1j * rng.normal(size=n)
        if ties == "duplicated path points":
            P[-1] = P[0]  # a closed path
            P[rng.integers(0, m, m // 3)] = P[1]
            X[: n // 4] = P[rng.integers(0, m, n // 4)]  # cells on path points
        elif ties == "grid":
            P = (rng.integers(0, 8, m) + 1j * rng.integers(0, 8, m)).astype(complex)
            X = (rng.integers(0, 8, n) + 1j * rng.integers(0, 8, n)).astype(complex)
        T, index = np.sort(rng.random(m)), pd.RangeIndex(n)
        with np.errstate(invalid="ignore"):
            expected = _project_on_path_by_argsort(T, X, P, index)
            got = project_on_path(T, X, P, index)
        for a, b in zip(expected, got):
            pd.testing.assert_series_equal(a, b, check_exact=True)


def test_repeated_points_are_dropped():
    path = "M0,0L1,0L2,1L3,1L4,2L5,2"
    repeated = "M0,0L0,0L1,0L1,0L2,1L3,1L3,1L4,2L5,2"
    a, b = smooth_path(path), smooth_path(repeated)
    np.testing.assert_array_equal(a[2], b[2])
    np.testing.assert_array_equal(a[3], b[3])
    assert not a[4] and not b[4]
    assert smooth_path("M0,0L0,0L0,0L1,1") is None  # one segment left


def test_closed_within_5_percent_of_the_length():
    # a square of side 1 (length 4) left open by a gap: closed below 0.2
    def square(gap):
        return f"M0,0L1,0L1,1L0,1L0,{gap}"

    assert smooth_path(square(0.15))[4]  # 3.8%: open before (1%)
    assert not smooth_path(square(0.25))[4]  # 6.4%


def _svg(vertices):
    return "M" + "L".join(f"{v.real:.12g},{v.imag:.12g}" for v in vertices)


def _deviation(points, truth):
    """Largest distance between two curves, either way: a missed wiggle and an
    overshoot both show."""
    a = np.c_[points.real, points.imag]
    b = np.c_[truth.real, truth.imag]
    return max(cKDTree(b).query(a)[0].max(), cKDTree(a).query(b)[0].max())


@pytest.mark.parametrize("scale", [1.0, 1e-3, 1e3])
def test_smoothed_path_keeps_a_small_wiggle_and_straight_runs(scale):
    # a line of 10 with 3 bumps of 0.15 in the middle, its vertices dense in the
    # bumps and sparse on the straight runs, as drawn: fitted as they are, the
    # spline missed the bumps by 0.146 and overshot the straight runs by 0.24
    x = np.linspace(3.5, 6.5, 25)
    bumps = x + 0.15j * np.sin(2 * np.pi * (x - 3.5))
    vertices = np.r_[0, 3.5, bumps[1:-1], 6.5, 10]
    xx = np.linspace(0, 10, 4001)
    truth = xx + 0.15j * np.sin(2 * np.pi * (xx - 3.5)) * ((xx > 3.5) & (xx < 6.5))

    points = smooth_path(_svg(vertices * scale))[3] / scale
    assert _deviation(points, truth) < 0.03
    straight = (points.real > 0.2) & (points.real < 3.3)
    assert np.abs(points.imag[straight]).max() < 0.005


def test_smoothed_closed_path_keeps_a_small_bump_and_stays_closed():
    # a circle of radius 3 with a bump of 0.15, its vertices sparse around it
    def radius(a):
        return 3 + 0.15 * np.exp(-(((a - np.pi) / 0.08) ** 2))

    bump = np.linspace(np.pi - 0.55, np.pi + 0.55, 25)
    angles = np.r_[np.linspace(0, 2 * np.pi, 37)[:-1], bump]
    angles = np.r_[np.sort(angles), 2 * np.pi]
    vertices = radius(angles) * np.exp(1j * angles)
    a = np.linspace(0, 2 * np.pi, 4001)
    truth = radius(a) * np.exp(1j * a)

    raw, _, _, points, closed = smooth_path(_svg(vertices))
    assert closed
    assert abs(points[0] - points[-1]) < 1e-9
    assert _deviation(points, truth) < 0.03
    away = np.abs(np.angle(points / -1)) > 0.5  # off the bump (at angle pi)
    assert np.abs(np.abs(points[away]) - 3).max() < 0.02


def test_smoothed_path_smooths_hand_jitter():
    # an S-curve drawn with 250 vertices, each off by about 0.02 (0.2% of its
    # length): the smoothed path is closer to the curve than the vertices are
    rng = np.random.default_rng(0)
    s = np.linspace(0, 1, 4001)
    truth = 10 * s + 1.5j * np.sin(2 * np.pi * s)
    vertices = truth[np.linspace(0, 4000, 250).astype(int)]
    noise = 0.02 * (rng.normal(size=250) + 1j * rng.normal(size=250))

    points = smooth_path(_svg(vertices + noise))[3]
    tree = cKDTree(np.c_[truth.real, truth.imag])

    def err(p):
        return np.sqrt((tree.query(np.c_[p.real, p.imag])[0] ** 2).mean())

    assert err(points) < 0.6 * err(vertices + noise)
    assert np.abs(np.diff(np.unwrap(np.angle(np.diff(points))))).max() < 0.02


def test_auto_path_on_separate_clusters_says_to_draw_by_hand():
    rng = np.random.default_rng(0)
    centers = np.array([[0, 0], [10, 0], [0, 10], [10, 10]])
    Y = np.concatenate([c + rng.normal(size=(250, 2)) for c in centers])
    adata = AnnData(np.zeros((1000, 1)), obsm={"X_umap": Y})
    with pytest.raises(ValueError, match="could not find a path.*draw it by hand"):
        drawn_path(adata, "auto", "X_umap")


def test_auto_path_orders_by_the_angle_around_the_mean_not_the_origin():
    rng = np.random.default_rng(0)
    theta = rng.uniform(0, 2 * np.pi, 250)
    half = 5 * np.c_[np.cos(theta), np.sin(theta)]
    half += rng.normal(scale=0.2, size=(250, 2))
    ring = np.concatenate([half, -half])  # mean 0: the origin-centred case
    offset = np.array([50.0, -30.0])

    _, at_origin = auto_path(ring)
    _, off_centre = auto_path(ring + offset)  # was "could not find a path"
    np.testing.assert_allclose(
        off_centre, at_origin + (offset[0] + 1j * offset[1]), atol=1e-8
    )


def test_auto_path_exposes_its_centre_and_curve():
    """``_auto_path``'s PolarFit: the cells' mean and the path's own points at
    order i / 256, the order growing counterclockwise from +x (as
    ``periodic_parameter``); ``auto_path``'s path unchanged."""
    from sclab.tools.cellflow._drawn_path import _auto_path

    rng = np.random.default_rng(0)
    theta = rng.uniform(0, 2 * np.pi, 500)
    ring = 5 * np.c_[np.cos(theta), np.sin(theta)] + [50.0, -30.0]
    ring += rng.normal(scale=0.2, size=ring.shape)
    T, P = auto_path(ring)
    T2, P2, fit = _auto_path(ring)
    np.testing.assert_array_equal(T, T2)
    np.testing.assert_array_equal(P, P2)
    np.testing.assert_array_equal(fit.centre, ring.mean(axis=0))
    assert fit.curve.shape == (256, 2)
    np.testing.assert_array_equal(fit.curve[:, 0] + 1j * fit.curve[:, 1], P[:-1:4])
    x, y = (fit.curve - fit.centre).T
    angle = np.unwrap(np.arctan2(y, x))
    assert abs(angle[0]) < 0.1 and (np.diff(angle) > 0).all()  # counterclockwise
    np.testing.assert_allclose(angle, 2 * np.pi * np.arange(256) / 256, atol=0.1)


def test_path_signal_n_points():
    adata = simple_loop_adata(n_obs=500, n_vars=10)
    drawn_path(adata, CIRCLE, "Y_array2")
    _, curve, snr = path_signal(adata, "Y_array4", 0.5)
    _, few, snr101 = path_signal(adata, "Y_array4", 0.5, n_points=101)
    n = adata.obsm["Y_array4"].shape[1]
    assert curve.shape == (200, n) and few.shape == (101, n)
    np.testing.assert_array_equal(few.index, np.linspace(0, 1, 101))
    pd.testing.assert_series_equal(snr, snr101)


def test_auto_path_without_2_plotted_dimensions_says_so():
    # the dashboard's plot before PCA: no columns (was "not enough values to unpack")
    with pytest.raises(ValueError, match="needs a plot of 2 dimensions"):
        auto_path(np.zeros((10, 0)))


def test_path_signal_and_pseudotime_curve():
    adata = simple_loop_adata(n_obs=500, n_vars=10)
    drawn_path(adata, CIRCLE, "Y_array2")
    cells, curve, snr = path_signal(adata, "Y_array4", roughness=0.5)
    near = adata.obs["drawn_path"].between(0, 1)
    assert cells.index.equals(adata.obs_names[near])
    assert list(cells.columns) == ["drawn_path", "Dim 1", "Dim 2", "Dim 3"]
    np.testing.assert_array_equal(cells["Dim 3"], adata.obsm["Y_array4"][near, 2])
    assert curve.shape == (200, 3) and curve.index.name == "drawn_path"
    assert list(snr.index) == ["Dim 1", "Dim 2", "Dim 3"] and snr.max() == 1

    pseudotime(adata, "Y_array4", "drawn_path", (0.0, 1.0), periodic=True)
    line = pseudotime_curve(adata)
    t = adata.obs["pseudotime"]
    assert line.index.equals(t.dropna().sort_values().index)
    np.testing.assert_array_equal(
        line.to_numpy(), adata[line.index].obsm["pseudotime_path"]
    )


def test_snr_equals_the_plain_ratio_without_constant_dimensions():
    rng = np.random.default_rng(0)
    data = rng.normal(size=(200, 5)) * [1, 2, 3, 0.1, 10]
    fit = data + rng.normal(size=data.shape)
    old = fit.var(axis=0) / data.var(axis=0)
    np.testing.assert_array_equal(normalized_snr(fit, data), old / old.max())


def test_constant_dimension_gets_snr_0():
    adata = simple_loop_adata(n_obs=500, n_vars=10)
    Y = adata.obsm["Y_array4"]
    adata.obsm["Y_const"] = np.column_stack([Y[:, :2], np.full(len(Y), 0.1), Y[:, 2]])
    drawn_path(adata, CIRCLE, "Y_array2")

    _, _, snr = path_signal(adata, "Y_const", roughness=0.5)
    _, _, ref = path_signal(adata, "Y_array4", roughness=0.5)
    assert snr["Dim 3"] == 0
    np.testing.assert_array_equal(snr.drop("Dim 3"), ref)  # others as without it

    result = pseudotime(adata, "Y_const", "drawn_path", (0.0, 1.0), periodic=True)
    assert result.SNR[2] == 0 and np.isfinite(result.SNR).all()
    assert result.SNR.max() == 1 and not result.snr_mask[2]  # min_snr drops it
    assert adata.obs["pseudotime"].notna().any()
    assert (adata.obsm["pseudotime_path"][:, 2] == 0).all()

    all_constant = np.zeros((10, 2))
    np.testing.assert_array_equal(normalized_snr(all_constant, all_constant), 0)


@pytest.mark.parametrize("path", [CIRCLE, "auto"])
def test_cells_take_part_alone(path):
    """With ``cells``, the path, the signal and the fit are those of the
    cells taking part alone; the others get NaN."""
    adata = simple_loop_adata(n_obs=2000, n_vars=10)  # auto: 1000 cells taking part
    cells = np.arange(adata.n_obs) % 2 == 0  # all around the loop
    alone = adata[cells].copy()

    near = drawn_path(adata, path, "Y_array2", residue_threshold=0.5, cells=cells)
    drawn_path(alone, path, "Y_array2", residue_threshold=0.5)
    assert not near[~cells].any()
    assert adata.obs["drawn_path"][~cells].isna().all()
    t = adata.obs["drawn_path"]
    np.testing.assert_array_equal(t[cells], alone.obs["drawn_path"])

    signal = path_signal(adata, "Y_array4", 0.5, cells=cells)
    for a, b in zip(signal, path_signal(alone, "Y_array4", 0.5)):
        pd.testing.assert_frame_equal(pd.DataFrame(a), pd.DataFrame(b))

    adata.obs["drawn_path"] = adata.obs["drawn_path"].where(cells, 0.5)  # left out
    fit = dict(use_rep="Y_array4", t_key="drawn_path", t_range=(0, 1), periodic=True)
    pseudotime(adata, **fit, cells=cells)
    pseudotime(alone, **fit)
    t = adata.obs["pseudotime"]
    np.testing.assert_array_equal(t[cells], alone.obs["pseudotime"])
    assert adata.obs["pseudotime"][~cells].isna().all()
    for key in ("pseudotime_path", "pseudotime_path_derivative"):
        np.testing.assert_array_equal(adata.obsm[key][cells], alone.obsm[key])
        assert np.isnan(adata.obsm[key][~cells]).all()
    pd.testing.assert_frame_equal(
        pseudotime_curve(adata), pseudotime_curve(alone), check_exact=True
    )


def test_cells_must_be_a_mask_of_all_cells():
    adata = simple_loop_adata(n_obs=100, n_vars=10)
    with pytest.raises(ValueError, match="'cells' must be a boolean mask of the 100"):
        drawn_path(adata, CIRCLE, "Y_array2", cells=np.ones(99, bool))


def _tilted_ring(n=2000, d=10, seed=0):
    """A noisy closed loop bent off its plane (a saddle), rotated into ``d``
    dims and off the origin: ``(X, truth in [0, 1), rotation)``."""
    rng = np.random.default_rng(seed)
    truth = rng.random(n)
    a = 2 * np.pi * truth
    X = rng.normal(size=(n, d)) * 0.5
    X[:, 0] += 5 * np.cos(a)
    X[:, 1] += 3 * np.sin(a)
    X[:, 2] += 2 * np.cos(2 * a)
    Q = np.linalg.qr(rng.normal(size=(d, d)))[0]
    return X @ Q.T + 2.0, truth, Q


def _circular_spearman(est, truth):
    """1 - 12 mean(d^2), d the wrapped rank difference, best over the flip
    and shift of the circle: 1 perfect, ~0 random."""
    n = len(est)
    re = np.argsort(np.argsort(est)) / n
    rt = np.argsort(np.argsort(truth)) / n
    best = -np.inf
    for f in (1, -1):
        dd = f * re - rt
        shift = np.angle(np.exp(2j * np.pi * dd).mean()) / (2 * np.pi)
        best = max(best, 1 - 12 * np.mean(((dd - shift + 0.5) % 1 - 0.5) ** 2))
    return best


def test_principal_curve_orders_an_off_plane_noisy_ring_in_10_dims():
    X, truth, _ = _tilted_ring()
    t = principal_curve_order(X, k=10)
    assert ((0 <= t) & (t < 1)).all()
    assert _circular_spearman(t, truth) > 0.95
    np.testing.assert_array_equal(principal_curve_order(X, k=10), t)  # seeded


def test_principal_curve_fits_to_the_fit_mask_and_orders_all():
    """A blob as large as the loop spoils the fit; fitted to the loop's
    cells only, the loop is ordered and the blob's cells get an order too."""
    X, truth, Q = _tilted_ring()
    blob = np.random.default_rng(1).normal(size=(len(X), 10)) * 0.5
    blob[:, 3] += 10
    Xb = np.r_[X, blob @ Q.T + 2.0]
    loop = np.arange(len(Xb)) < len(X)
    assert _circular_spearman(principal_curve_order(Xb, 10)[loop], truth) < 0.95
    t = principal_curve_order(Xb, 10, fit_mask=loop)
    assert _circular_spearman(t[loop], truth) > 0.95
    assert np.isfinite(t).all()

    with pytest.raises(ValueError, match="at least 10 cells to fit"):
        principal_curve_order(Xb, 10, fit_mask=np.arange(len(Xb)) < 9)


def _ring_in_3_and_7(n=3000, d=10, seed=0):
    """A noisy ring in columns 3 and 7 of ``d``, under a larger column (0)
    that is not cyclic: ``(X, truth in [0, 1))``."""
    rng = np.random.default_rng(seed)
    truth = rng.random(n)
    a = 2 * np.pi * truth
    X = rng.normal(size=(n, d)) * 0.5
    X[:, 0] += rng.normal(size=n) * 8
    X[:, 3] += 4 * np.cos(a)
    X[:, 7] += 4 * np.sin(a)
    return X, truth


def test_fit_loop_finds_the_ring_off_the_first_columns():
    """The ring score picks the ring's columns, not the largest ones."""
    X, truth = _ring_in_3_and_7()
    loop = fit_loop(X)
    assert loop.plane == (3, 7)
    assert set(loop.plane) <= set(loop.dims)
    assert loop.n_holes == 1 and loop.hole > 0.1
    assert _circular_spearman(loop.order, truth) > 0.95
    np.testing.assert_array_equal(principal_curve_order(X), loop.order)


@pytest.mark.parametrize("n_fit", [None, 40])  # 40: the spline fails, the ellipse
def test_fit_loop_curve_and_axes(n_fit):
    """The curve and the ellipse are finite, in all k columns; the curve's
    vertices follow the order: each cell is near the vertex at its order."""
    X, truth = _ring_in_3_and_7(n=2000)
    fit = None if n_fit is None else np.arange(len(X)) < n_fit
    loop = fit_loop(X, k=8, fit_mask=fit)
    assert loop.order.shape == (2000,) and loop.centre.shape == (8,)
    assert loop.axes.shape == (2, 8) and loop.curve.shape == (256, 8)
    for a in (loop.centre, loop.axes, loop.curve):
        assert np.isfinite(a).all()
    off = [d for d in range(8) if d not in loop.plane]
    assert not loop.axes[:, off].any()
    vertex = loop.curve[(loop.order * 256).astype(int)][:, list(loop.plane)]
    gap = np.linalg.norm(X[:, list(loop.plane)] - vertex, axis=1)
    assert np.median(gap) < 1.5  # the ring's radius is 4


def test_drawn_path_principal_curve_with_cells_and_fit_cells():
    """``"principal_curve"`` orders every cell taking part (no distance filter),
    fitted to ``fit_cells`` among them; closed."""
    adata = simple_loop_adata(n_obs=1000, n_vars=10)
    cells = np.arange(adata.n_obs) % 4 != 0
    fit = np.arange(adata.n_obs) % 2 == 0
    near = drawn_path(
        adata, "principal_curve", "Y_array4", [0, 1, 2], cells=cells, fit_cells=fit
    )
    np.testing.assert_array_equal(near, cells)
    expected = principal_curve_order(adata.obsm["Y_array4"][cells], 3, fit[cells])
    np.testing.assert_array_equal(adata.obs["drawn_path"][cells], expected)
    assert adata.uns["drawn_path"]["path_is_closed"]
    assert _circular_spearman(expected, adata.obs["time"][cells]) > 0.95
    with pytest.raises(ValueError, match="'fit_cells' is for path 'principal_curve'"):
        drawn_path(adata, "auto", "Y_array2", fit_cells=fit)
    with pytest.raises(ValueError, match="'fit_cells' must be a boolean mask"):
        drawn_path(adata, "principal_curve", "Y_array4", [0, 1, 2], fit_cells=fit[1:])


def _spearman(est, truth):
    """Spearman's rank correlation."""
    from scipy.stats import spearmanr

    return spearmanr(est, truth)[0]


def test_fit_path_orders_a_u_shape_in_10_dims():
    """A noisy U in 10 dims: ordered along it (either direction), the order
    from 0 to 1, the curve finite in all 10 columns, its ends at the order's
    ends; deterministic."""
    X, truth = u_shape(3000)
    fit = fit_path(X)
    assert abs(_spearman(fit.order, truth)) > 0.95
    assert fit.order.shape == (3000,) and np.isfinite(fit.order).all()
    assert fit.order.min() == 0 and fit.order.max() == 1
    assert fit.dims == tuple(range(10)) and fit.curve.shape == (256, 10)
    assert np.isfinite(fit.curve).all()
    assert fit.init in ("diffusion", "geodesic_km", "robust_pc")
    for end, vertex in ((0, 0), (1, -1)):  # the curve starts where the order does
        cells = X[np.abs(fit.order - end) < 0.02]
        gap = np.linalg.norm(cells.mean(0) - fit.curve[vertex])
        assert gap < 1, gap  # the U is 10 across
    again = fit_path(X)
    np.testing.assert_array_equal(again.order, fit.order)
    np.testing.assert_array_equal(again.curve, fit.curve)


def test_fit_path_reports_progress_per_initialisation():
    """``progress(i, n)`` after each of the n initialisations (3 for auto, 1
    for a fixed one), without changing the fit."""
    X, _ = u_shape(600)
    calls = []
    fit = fit_path(X, progress=lambda i, n: calls.append((i, n)))
    assert calls == [(1, 3), (2, 3), (3, 3)]
    np.testing.assert_array_equal(fit.order, fit_path(X).order)
    calls.clear()
    fit_path(X, init="diffusion", progress=lambda i, n: calls.append((i, n)))
    assert calls == [(1, 1)]


def test_fit_path_root_sets_the_direction_only():
    """Root cells at either end start the order there: the same fit, flipped
    or not, its curve reversed with it."""
    X, truth = u_shape(3000)
    plain = fit_path(X)
    for root, sign in ((truth < 0.1, 1), (truth > 0.9, -1)):
        fit = fit_path(X, root_mask=root)
        assert sign * _spearman(fit.order, truth) > 0.95
        flipped = not np.array_equal(fit.order, plain.order)
        expected = 1 - plain.order if flipped else plain.order
        np.testing.assert_array_equal(fit.order, expected)
        curve = plain.curve[::-1] if flipped else plain.curve
        np.testing.assert_array_equal(fit.curve, curve)
    nobody = fit_path(X, root_mask=np.zeros(len(X), bool))
    np.testing.assert_array_equal(nobody.order, plain.order)


def test_fit_path_fits_to_the_fit_mask_and_orders_all():
    """Fitted to the U's cells only, the U is ordered and a far blob's cells
    get an order too (finite)."""
    X, truth = u_shape(2000)
    blob = np.random.default_rng(1).normal(size=(1000, 10)) * 0.5 + 15
    Xb = np.r_[X, blob]
    u = np.arange(len(Xb)) < len(X)
    fit = fit_path(Xb, fit_mask=u)
    assert abs(_spearman(fit.order[u], truth)) > 0.95
    assert np.isfinite(fit.order).all() and np.isfinite(fit.curve).all()
    assert fit.curve.shape == (256, 10)
    with pytest.raises(ValueError, match="at least 10 cells to fit"):
        fit_path(Xb, fit_mask=np.arange(len(Xb)) < 9)
    with pytest.raises(ValueError, match="'root_mask' must be a boolean mask"):
        fit_path(Xb, root_mask=u[1:])


@pytest.mark.parametrize("n", [10, 40])
def test_fit_path_on_few_cells_is_finite(n):
    X, _ = u_shape(n)
    fit = fit_path(X)
    assert np.isfinite(fit.order).all() and np.isfinite(fit.curve).all()
    assert fit.curve.shape == (256, 10)


def test_drawn_path_principal_curve_open_with_cells_fit_and_root_cells():
    """``"principal_curve_open"`` orders every cell taking part (fit_path in
    all the dims, fitted to ``fit_cells``), reversed to start at
    ``root_cells``; open."""
    X, truth = u_shape(1000)
    adata = AnnData(obs=pd.DataFrame(index=[f"c{i}" for i in range(1000)]))
    adata.obsm["U"] = X
    cells = np.arange(1000) % 4 != 0
    fit = np.arange(1000) % 2 == 0
    dims = list(range(10))
    near = drawn_path(adata, "principal_curve_open", "U", dims, cells=cells, fit_cells=fit)
    np.testing.assert_array_equal(near, cells)
    expected = fit_path(X[cells], 10, fit[cells]).order
    np.testing.assert_array_equal(adata.obs["drawn_path"][cells], expected)
    assert adata.obs["drawn_path"][~cells].isna().all()
    assert not adata.uns["drawn_path"]["path_is_closed"]
    assert not adata.uns["drawn_path"]["periodic"]
    for root, sign in ((truth < 0.1, 1), (truth > 0.9, -1)):
        drawn_path(adata, "principal_curve_open", "U", dims, cells=cells, root_cells=root)
        assert sign * _spearman(adata.obs["drawn_path"][cells], truth[cells]) > 0.95
    with pytest.raises(ValueError, match="'root_cells' is for path 'principal_curve_open'"):
        drawn_path(adata, "principal_curve", "U", dims, root_cells=root)


def test_guided_pseudotime_cells_are_the_intersection_of_column_and_selection():
    """``_cells``: the column subset, the recorded selection, or both ANDed;
    none given: None (all cells)."""
    from sclab.gui.components._guided_pseudotime import _cells

    adata = AnnData(np.zeros((8, 1)))
    adata.obs["g"] = list("aabbaabb")
    adata.obs["n"] = np.arange(8.0)
    by_g = adata.obs["g"].eq("a").to_numpy()
    by_n = (adata.obs["n"] >= 3).to_numpy()
    ge = {"filters": {"n": {"ge": 3}}}
    g = {"cells_key": "g", "cells_values": ["a"]}
    assert _cells(adata, {}) is None and _cells(adata, {"cells_selection": {}}) is None
    np.testing.assert_array_equal(_cells(adata, g), by_g)
    np.testing.assert_array_equal(_cells(adata, {"cells_selection": ge}), by_n)
    np.testing.assert_array_equal(_cells(adata, {**g, "cells_selection": ge}), by_g & by_n)
    fit = {"order_fit_selection": ge}
    np.testing.assert_array_equal(_cells(adata, fit, "order_fit"), by_n)
