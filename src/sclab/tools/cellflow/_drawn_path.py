"""A path drawn on a 2D plot of the cells: each cell's position along it.

Guided Pseudotime's guide. The path is SVG path data in the plot's
coordinates (``"M x,y L x,y ..."``, as plotly's drawn shapes give it; the
pieces of a path drawn in several strokes concatenated), smoothed as the
dashboard's plotter smooths it, or ``"auto"``: a closed path fitted around
the cells, or ``"principal_curve"``: a closed order in any number of dims (see
:func:`principal_curve_order`), or ``"principal_curve_open"``: an open one (see
:func:`fit_path`). The coordinates of the cells are
``adata.obsm[basis]``'s columns ``dims`` (positions), or the obs columns
``dims`` if ``basis`` is None, as in :func:`sclab.tools.select_polygon`.
"""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from anndata import AnnData
from numpy import float64, floating
from numpy.typing import NDArray
from scipy.interpolate import BSpline, make_smoothing_spline
from scipy.spatial import cKDTree

_2PI = 2 * np.pi
AUTO = "auto"
# a drawn path is closed (periodic) if its ends are closer than this fraction
# of its length
CLOSED_TOLERANCE = 0.05
# smooth_path resamples the drawn path to this many points, evenly along its
# length, and fits them (t in [0, 1]) with this smoothing: the half-power
# wavelength is 2 pi (RESAMPLE_LAM / RESAMPLE_POINTS) ** 0.25 = 2.5% of the
# path length, so wiggles longer than ~5% are kept and vertex-scale jitter is
# averaged out. Both are relative to the path: the same for PCA or UMAP scales.
RESAMPLE_POINTS = 400
RESAMPLE_LAM = 1e-7
# "principal_curve": see principal_curve_order
PRINCIPAL_CURVE = "principal_curve"
PRINCIPAL_CURVE_CENTROIDS = 200
PRINCIPAL_CURVE_SUBSAMPLE = 20_000  # cells for k-means, at most
PRINCIPAL_CURVE_MIN_CELLS = 10
# fit_loop: the columns searched for the loop's plane (the first LOOP_DIMS), the
# ring score's histogram (bins per axis; occupancy thresholds, cells per bin for
# RING_CELLS cells, at most, sampled), the refits' columns (a periodic fit
# explaining at least LOOP_R2_FLOOR of their variance and LOOP_R2_REL of the
# best column's) and the curve's vertices
LOOP_DIMS = 10
RING_BINS = 24
RING_LEVELS = (0.1, 0.2, 0.35, 0.5, 1, 2, 4, 8)
RING_CELLS = 3000
LOOP_R2_FLOOR, LOOP_R2_REL = 0.2, 0.25
LOOP_CURVE_POINTS = 256


def make_periodic_smoothing_spline(
    x: NDArray[float64],
    y: NDArray[float64],
    t_range: tuple[float, float],
    w: NDArray[float64] | None = None,
    lam: float | None = None,
    n_reps: int = 5,
) -> BSpline:
    assert n_reps % 2 == 1

    o = np.argsort(x)
    x, y = x[o], y[o]

    tmin, tmax = t_range
    tspan = tmax - tmin

    mask = np.logical_and((x >= tmin), (x < tmax))
    x, y = x[mask], y[mask]
    n = x.size

    xx = np.concatenate([x + i * tspan for i in range(n_reps)])
    yy = np.tile(y, n_reps)
    ww = np.tile(w, n_reps) if w is not None else None
    bspl = make_smoothing_spline(xx, yy, ww, lam)
    t, c, k = bspl.tck

    N = n_reps // 2
    t = t - tspan * N
    t = t[n * N : -n * N + 1]
    c = c[n * N : -n * N + 1]

    return BSpline(t, c, k)


def smooth_path(path: str):
    """The drawn ``path`` smoothed: ``(raw, display, times, points, closed)``.

    ``raw``: the strokes joined by straight lines (an svgpathtools Path),
    without repeated points, its end moved to its start if they are closer
    than :data:`CLOSED_TOLERANCE` of its length (``closed``); ``display``: the
    smoothed path to draw (10 points per vertex; the spline is fitted on the
    path resampled evenly along its length, see :data:`RESAMPLE_POINTS`); ``points``: the smoothed
    path at ``times`` (100 per vertex, from 0 to 1), complex ``x + 1j * y``.
    None for a path of fewer than 2 segments.
    """
    import svgpathtools as spt

    raw = spt.Path()
    for stroke in re.findall(r"M[^M]*", path):
        p = spt.parse_path(stroke)
        if len(raw) > 0:
            raw.append(spt.Line(raw[-1].end, p[0].start))
        raw.extend(p)

    # repeated points (zero-length segments) would stall the spline's parameter
    raw = spt.Path(*(segment for segment in raw if segment.start != segment.end))
    if len(raw) < 2:
        return None

    pi, pf = raw[0].start, raw[-1].end
    if np.abs(pf - pi) / raw.length() < CLOSED_TOLERANCE:
        raw[-1].end = pi
        if raw[-1].start == pi:  # back on its start already: closed without it
            raw.pop()

    n = len(raw) + 1
    if n < 3:
        return None

    p = np.array([raw[0].start] + [line.end for line in raw])
    closed = p[-1] == p[0]

    if n >= 5:
        # resample evenly along the arc length first: vertices are dense in
        # curves and sparse on straight runs, and fitted as they are the spline
        # flattens the wiggles and overshoots the straight runs. t in [0, 1] and
        # a fixed number of points make lam independent of the coordinates' scale.
        arc = np.insert(np.cumsum(np.abs(np.diff(p))), 0, 0)
        t = np.linspace(0, 1, RESAMPLE_POINTS, endpoint=not closed)
        q = np.interp(t * arc[-1], arc, p)
        if closed:
            px_bspl = make_periodic_smoothing_spline(
                t, q.real, t_range=(0, 1), lam=RESAMPLE_LAM
            )
            py_bspl = make_periodic_smoothing_spline(
                t, q.imag, t_range=(0, 1), lam=RESAMPLE_LAM
            )
            t = np.linspace(0, 1, 10 * n) % 1
        else:
            px_bspl = make_smoothing_spline(t, q.real, lam=RESAMPLE_LAM)
            py_bspl = make_smoothing_spline(t, q.imag, lam=RESAMPLE_LAM)
            t = np.linspace(0, 1, 10 * n)
        x, y = px_bspl(t), py_bspl(t)

        points = x + 1j * y
        display = spt.Path()
        display.extend([spt.Line(start, end) for start, end in zip(points, points[1:])])

    else:
        display = raw

    times = np.linspace(0, 1, 100 * n)
    if n >= 5:
        points = px_bspl(times) + 1j * py_bspl(times)
    else:
        points = np.array([raw.point(t) for t in times])
    return raw, display, times, points, closed


def auto_path(data_points: NDArray[floating]):
    """A closed path fitted around 2D ``data_points`` (an array of 2 columns):
    ``(times, points)``, the points complex ``x + 1j * y``."""
    return _auto_path(data_points)[:2]


@dataclass
class PolarFit:
    """The closed path of ``"auto"`` (Polar), for a preview: ``centre`` (2,),
    the cells' mean, which the angle ``arctan2(y, x)`` (0 along +x, growing
    counterclockwise) is measured around; ``curve`` (256 x 2), the path's
    points, vertex i at order i / 256."""

    centre: NDArray[float64]
    curve: NDArray[float64]


def _auto_path(data_points: NDArray[floating]):
    """:func:`auto_path`, and its :class:`PolarFit`."""
    from .pseudotime_tools import periodic_parameter
    from .utils.interpolate import NDFourier

    if data_points.ndim != 2 or data_points.shape[1] != 2:  # e.g. no PCA plotted yet
        raise ValueError(
            "Automatic drawing needs a plot of 2 dimensions"
            + f" (got data of shape {data_points.shape}); run PCA or choose the axes"
        )
    # angle around the cells' mean, not the origin: UMAP and subsets are not centred
    centre = data_points.mean(axis=0)
    centred = data_points - centre
    ordr_points_array = periodic_parameter(centred) / _2PI
    F = NDFourier(t_range=(0, 1), grid_size=128, smoothing_fn=np.median)
    F.fit(ordr_points_array, data_points)

    T = np.linspace(0, 1, 1024 + 1)
    path_points_array = F(T)
    # NaN where a stretch of the cycle has no cells, e.g. separate clusters
    if not np.isfinite(path_points_array).all():
        raise ValueError(
            "Automatic drawing could not find a path through the data; draw it by hand"
        )
    # T[4 i] = i / 256 exactly (1 / 1024 is a power of 2): the path's own points
    curve = path_points_array[: -1 : (len(T) - 1) // LOOP_CURVE_POINTS]
    fit = PolarFit(centre=np.asarray(centre, float64), curve=curve)
    return T, path_points_array[:, 0] + 1j * path_points_array[:, 1], fit


def _rank01(t: NDArray) -> NDArray[float64]:
    from scipy.stats import rankdata

    return (rankdata(t, method="ordinal") - 1) / len(t)


def _ellipse_angle(M: NDArray[float64], fit: NDArray[float64]) -> NDArray[float64]:
    """Each row of ``M``'s angle, in [0, 1), on the ellipse fitted to ``fit``
    (see :func:`_ellipse`)."""
    return _angle_on(M, *_ellipse(fit))


def _angle_on(M: NDArray, c: NDArray, u: NDArray, v: NDArray) -> NDArray[float64]:
    """Each row of ``M``'s angle, in [0, 1), on the ellipse ``c + cos u + sin v``."""
    d = M - c
    return (np.arctan2((d @ v) / (v @ v), (d @ u) / (u @ u)) / _2PI) % 1


def _centroids(fit: NDArray[float64]) -> tuple[NDArray, NDArray]:
    """The k-means centroids of the rows of ``fit`` (200, on at most 20,000
    rows, seeded, on one thread; fewer for few rows) and their weights
    ``1 + log(count)``."""
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits

    if len(fit) > PRINCIPAL_CURVE_SUBSAMPLE:
        rng = np.random.default_rng(0)
        fit = fit[rng.choice(len(fit), PRINCIPAL_CURVE_SUBSAMPLE, replace=False)]
    k = int(min(PRINCIPAL_CURVE_CENTROIDS, max(5, len(fit) // 5)))
    # one thread: OpenMP's sums vary in the last bit, which a loose fit amplifies
    with threadpool_limits(limits=1, user_api="openmp"):
        km = KMeans(n_clusters=k, n_init=1, random_state=0).fit(fit)
    counts = np.bincount(km.labels_, minlength=k)
    return km.cluster_centers_[counts > 0], 1.0 + np.log(counts[counts > 0])


def _ellipse(fit: NDArray[float64]) -> tuple[NDArray, NDArray, NDArray]:
    """The ellipse ``c + cos(2 pi s) u + sin(2 pi s) v`` fitted to the rows of
    ``fit``: ``(c, u, v)`` (k-means centroids, a robust plane, a weighted
    soft-L1 ellipse in it)."""
    from scipy.optimize import least_squares
    from sklearn.covariance import MinCovDet

    pts, w = _centroids(fit)
    centre = np.average(pts, axis=0, weights=w)
    # robust: a distant small cluster can out-vary the loop's minor axis
    cov = MinCovDet(support_fraction=0.7, random_state=0).fit(pts).covariance_
    e2, e1 = np.linalg.eigh(cov)[1][:, -2:].T  # the 2 largest axes
    x, y = (pts - centre) @ e1, (pts - centre) @ e2

    def resid(p):
        cx, cy, a, b, th = p
        c, s = np.cos(th), np.sin(th)
        dx, dy = x - cx, y - cy
        r = np.hypot((dx * c + dy * s) / a, (-dx * s + dy * c) / b)
        return (r - 1.0) * np.sqrt(w)

    p0 = [np.average(x, weights=w), np.average(y, weights=w)]
    p0 += [max(np.ptp(x) / 2, 1e-6), max(np.ptp(y) / 2, 1e-6), 0.0]
    bounds = ([-np.inf, -np.inf, 1e-9, 1e-9, -np.inf], [np.inf] * 5)
    p = least_squares(resid, p0, bounds=bounds).x
    r = resid(p) / np.sqrt(w)  # soft-L1 scale: the MAD of the plain fit's error
    f_scale = max(1.4826 * np.median(np.abs(r - np.median(r))), 0.02)
    cx, cy, a, b, th = least_squares(
        resid, p, bounds=bounds, loss="soft_l1", f_scale=f_scale
    ).x

    c = centre + cx * e1 + cy * e2
    u = a * np.cos(th) * e1 + a * np.sin(th) * e2
    v = -b * np.sin(th) * e1 + b * np.cos(th) * e2
    return c, u, v


def _project_closed(X: NDArray, P: NDArray) -> NDArray[float64]:
    """Each row of ``X``'s position, in [0, 1), at its nearest point on the
    closed polyline ``P`` (vertex i at i / len(P)), in any number of dims
    (:func:`project_on_path` is 2D)."""
    m = len(P)
    k = cKDTree(P).query(X)[1]
    best, t = np.full(len(X), np.inf), np.zeros(len(X))
    for i in ((k - 1) % m, k):  # the 2 segments at the nearest vertex
        A, AB = P[i], P[(i + 1) % m] - P[i]
        s = ((X - A) * AB).sum(1) / np.maximum((AB * AB).sum(1), 1e-300)
        s = np.clip(s, 0, 1)
        dist = np.linalg.norm(X - (A + s[:, None] * AB), axis=1)
        better = dist < best
        best[better], t[better] = dist[better], ((i + s) / m)[better]
    return t % 1


def _align(t_new: NDArray, t_old: NDArray) -> NDArray[float64]:
    """``t_new`` flipped and circularly shifted onto ``t_old``."""
    f, shift = _flip_shift(t_new, t_old)
    return (f * t_new - shift) % 1


def _flip_shift(t_new: NDArray, t_old: NDArray) -> tuple[int, float]:
    """``(f, shift)``: ``(f * t_new - shift) % 1`` is closest to ``t_old``."""
    z = [np.exp(2j * np.pi * (f * t_new - t_old)).mean() for f in (1, -1)]
    f, z = (1, z[0]) if abs(z[0]) >= abs(z[1]) else (-1, z[1])
    return f, np.angle(z) / _2PI


def _ring_score(Y: NDArray[float64]) -> tuple[float, int]:
    """How ring-like the 2D point cloud ``Y`` is: ``(hole, n_holes)``.

    Each axis scaled to its 0.5-99.5% range; a :data:`RING_BINS` square
    histogram (counts per :data:`RING_CELLS` cells), smoothed (Gaussian, 1 bin);
    at each occupancy threshold of :data:`RING_LEVELS`, the holes: the empty
    regions enclosed by occupied bins (``scipy.ndimage.binary_fill_holes``), the
    largest one over the filled area. ``hole``: its mean over the thresholds, 0
    for a blob, a fold, a line or separate clusters; a real loop keeps its hole
    over many thresholds (a sparse arc closes at the low ones, a thin loop's
    hole opens at the high ones), a gap in the noise at one. ``n_holes``: the
    holes of at least 3% of the filled area (2 for a figure eight) at the
    threshold with the largest hole.
    """
    from scipy import ndimage

    lo, hi = np.quantile(Y, [0.005, 0.995], axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    Z = (Y - lo) / span
    H = np.histogram2d(Z[:, 0], Z[:, 1], bins=RING_BINS, range=[[0, 1], [0, 1]])[0]
    H = np.pad(ndimage.gaussian_filter(H * (RING_CELLS / len(Y)), 1.0), 1)
    holes_at, best, n_holes = [], 0.0, 0
    for level in RING_LEVELS:
        occupied = H >= level
        filled = ndimage.binary_fill_holes(occupied)
        holes = filled & ~occupied
        labels, n = ndimage.label(holes)
        h = 0.0
        if n:
            sizes = np.asarray(ndimage.sum(holes, labels, range(1, n + 1)))
            big = sizes[sizes >= max(0.03 * filled.sum(), 2)]
            if len(big):
                h = big.max() / filled.sum()
                if h > best:
                    best, n_holes = h, len(big)
        holes_at.append(h)
    return float(np.mean(holes_at)), n_holes


def _loop_spline():
    """The closed principal curve's spline (see :func:`fit_loop`)."""
    from .utils.interpolate import NDBSpline

    return NDBSpline(
        t_range=(0, 1),
        grid_size=128,
        periodic=True,
        roughness=3,
        smoothing_fn=np.median,
    )


@dataclass(frozen=True, eq=False)
class LoopFit:
    """The closed curve :func:`fit_loop` fitted.

    Attributes
    ----------
    order : numpy.ndarray of shape (n_cells,)
        Each cell's position, in [0, 1) (ranks: evenly spread).
    plane : tuple of 2 int
        The columns (of the ``k`` searched) where the ring score found the loop.
    dims : tuple of int
        The columns of the principal-curve refits: ``plane`` and those the
        loop's periodic fit explains.
    centre : numpy.ndarray of shape (k,)
        The ellipse's centre (off the plane: the fitted cells' mean).
    axes : numpy.ndarray of shape (2, k)
        ``u`` and ``v``: the ellipse is ``centre + cos(2 pi s) u + sin(2 pi s) v``
        (0 off the plane).
    curve : numpy.ndarray of shape (256, k)
        The closed curve through the cells in all ``k`` columns, vertex ``i``
        at order ``i / 256``.
    hole, n_holes : float, int
        ``plane``'s ring score (see :func:`fit_loop`).
    """

    order: NDArray[float64]
    plane: tuple[int, int]
    dims: tuple[int, ...]
    centre: NDArray[float64]
    axes: NDArray[float64]
    curve: NDArray[float64]
    hole: float
    n_holes: int


def fit_loop(
    X: NDArray[floating],
    k: int = LOOP_DIMS,
    fit_mask: NDArray[np.bool_] | None = None,
    refinements: int = 2,
) -> LoopFit:
    """A closed curve through the rows (cells) of ``X`` and their periodic
    order: Guided Pseudotime's "Principal curve".

    1. The plane: of all the pairs of the first ``k`` columns, the most
       ring-like by a ring "hole score" (at most 3,000 of the cells, sampled
       with a fixed seed): a 24 x 24 histogram of the pair, smoothed,
       thresholded at occupancy levels from 0.1 to 8 cells per bin (for 3,000
       cells); the holes are the empty regions enclosed by occupied bins
       (``scipy.ndimage.binary_fill_holes``); the score is the largest hole's
       share of the filled area, averaged over the thresholds, halved unless
       there is exactly one hole (a figure eight has two). Ties: the first pair.
    2. The ellipse in that plane: k-means (200 centroids, on at most 20,000
       cells, seeded) weighted by ``1 + log(count)``; a robust plane through the
       centroids (MinCovDet, support fraction 0.7); a weighted 2D ellipse fitted
       in it by least squares (soft-L1 loss); each cell's angle on it, ranked.
    3. ``refinements`` closed principal-curve rounds in the plane's columns and
       those of the first ``k`` whose periodic fit along the order (a periodic
       B-spline, grid 64) explains at least 20% of their variance and at least
       25% of the best column's: a periodic B-spline through the cells by their
       ranks (grid 128, roughness 3, median smoothing), each cell's nearest
       point on it (2048 points), ranked, and aligned to the previous order
       (shift and flip); a curve with a stretch without cells (not finite)
       keeps the previous order.
    4. The curve: that spline through the cells in all ``k`` columns, at 256
       points (where it is not finite, the ellipse, aligned to the order).

    Deterministic (seeded, k-means on one thread).

    The ring score is this project's own method (sclab). The ellipse step is
    the author's notebook method ``sort_nd_ellipse_points`` (weighted PCA plane,
    radial-residual 2D ellipse, the angle on it), with k-means centroids
    instead of voxels, a soft-L1 loss and a robust plane. MinCovDet: Rousseeuw
    PJ, Van Driessen K (1999), A fast algorithm for the minimum covariance
    determinant estimator, Technometrics 41:212-223 (scikit-learn's
    ``sklearn.covariance.MinCovDet``). Principal curves: Hastie T, Stuetzle W
    (1989), Principal curves, JASA 84:502-516.

    Parameters
    ----------
    X : array of shape (n_cells, n_features)
        The cells' coordinates, e.g. an embedding.
    k : int, optional
        The columns searched (the first ``k``, at least 2; all if fewer).
        Default 10.
    fit_mask : array of bool, optional
        The cells the plane, the ellipse and the curve are fitted to (a mask of
        the rows of ``X``); all the cells get an order. None (default): all.
    refinements : int, optional
        Principal-curve rounds after the ellipse. Default 2.

    Returns
    -------
    LoopFit
        The order, the plane, the refits' columns, the ellipse, the curve and
        the plane's ring score.
    """
    from .utils.interpolate import NDBSpline

    Xk = np.asarray(X, dtype=float)[:, :k]
    if Xk.ndim != 2 or Xk.shape[1] < 2:
        raise ValueError(f"Principal curve needs 2 or more dimensions (got {Xk.shape})")
    fit = np.ones(len(Xk), bool) if fit_mask is None else np.asarray(fit_mask, bool)
    if fit.shape != (len(Xk),):
        raise ValueError(f"'fit_mask' must be a boolean mask of the {len(Xk)} cells")
    if fit.sum() < PRINCIPAL_CURVE_MIN_CELLS:
        raise ValueError(
            f"Principal curve needs at least {PRINCIPAL_CURVE_MIN_CELLS} cells to fit"
            + f" (got {fit.sum()})"
        )
    k = Xk.shape[1]
    Xf = Xk[fit]

    # 1. the plane: the most ring-like pair, on the same sample for all pairs
    sample = Xf
    if len(Xf) > RING_CELLS:
        rng = np.random.default_rng(0)
        sample = Xf[np.sort(rng.choice(len(Xf), RING_CELLS, replace=False))]
    plane, hole, n_holes, best = (0, 1), 0.0, 0, np.inf
    for i in range(k):
        for j in range(i + 1, k):
            h, n = _ring_score(sample[:, [i, j]])
            score = -h if n == 1 else -h / 2
            if score < best:
                plane, hole, n_holes, best = (i, j), h, n, score

    # 2. the ellipse in it
    Y = Xk[:, list(plane)]
    c, u, v = _ellipse(Y[fit])
    angle = _angle_on(Y, c, u, v)
    t = _rank01(angle)

    # 3. the refits' columns: the plane's and those the loop's periodic fit explains
    dims = set(plane)
    tf = _rank01(t[fit])
    try:
        F = NDBSpline(t_range=(0, 1), grid_size=64, periodic=True, roughness=3)
        with np.errstate(divide="ignore", invalid="ignore"):
            r2 = F.fit(tf, Xf)(tf).var(0) / Xf.var(0)
            explained = (r2 >= LOOP_R2_REL * r2.max()) & (r2 >= LOOP_R2_FLOOR)
        dims |= set(np.flatnonzero(explained).tolist())
    except ValueError:  # NaN: a stretch of the cycle without cells
        pass
    dims = tuple(sorted(dims))
    M = Xk[:, list(dims)]
    T = np.arange(2048) / 2048
    for _ in range(refinements):
        try:
            P = _loop_spline().fit(t[fit], M[fit])(T)
        except ValueError:  # NaN: a stretch of the cycle without cells
            break
        if not np.isfinite(P).all():  # the same, as NaN in the curve
            break
        t = _align(_rank01(_project_closed(M, P)), t)

    # 4. the curve in all k columns
    centre = Xf.mean(0)
    centre[list(plane)] = c
    axes = np.zeros((2, k))
    axes[:, list(plane)] = u, v
    T = np.arange(LOOP_CURVE_POINTS) / LOOP_CURVE_POINTS
    try:
        curve = _loop_spline().fit(t[fit], Xf)(T)
    except ValueError:
        curve = np.full((len(T), k), np.nan)
    if not np.isfinite(curve).all():  # the ellipse, at the order's positions
        f, shift = _flip_shift(angle[fit], t[fit])
        s = _2PI * f * (T + shift)
        curve = centre + np.outer(np.cos(s), axes[0]) + np.outer(np.sin(s), axes[1])
    return LoopFit(
        order=t,
        plane=(int(plane[0]), int(plane[1])),
        dims=tuple(int(d) for d in dims),
        centre=centre,
        axes=axes,
        curve=curve,
        hole=float(hole),
        n_holes=int(n_holes),
    )


def principal_curve_order(
    X: NDArray[floating],
    k: int = LOOP_DIMS,
    fit_mask: NDArray[np.bool_] | None = None,
    refinements: int = 2,
) -> NDArray[float64]:
    """A periodic order of the rows (cells) of ``X``, from 0 to 1: Guided
    Pseudotime's "Principal curve" order, ``fit_loop(X, k, fit_mask,
    refinements).order`` (see :func:`fit_loop`, which also gives the curve).

    Parameters
    ----------
    X : array of shape (n_cells, n_features)
        The cells' coordinates, e.g. an embedding.
    k : int, optional
        The columns searched for the loop (the first ``k``, at least 2; all if
        fewer). Default 10.
    fit_mask : array of bool, optional
        The cells the curve is fitted to (a mask of the rows of ``X``); all the
        cells get an order. None (default): all.
    refinements : int, optional
        Principal-curve rounds after the ellipse. Default 2.

    Returns
    -------
    numpy.ndarray
        Each cell's position, in [0, 1) (ranks: evenly spread).
    """
    return fit_loop(X, k, fit_mask, refinements).order


# fit_path: the open principal curve's spline (grid, roughness), its rounds'
# polyline (vertices) and end stubs (fraction of its length), the curve's
# vertices, the initialisations' neighbours (diffusion map on the cells, geodesic
# on the centroids) and the windows of the branch bimodality score
PATH_GRID, PATH_ROUGHNESS = 32, 1
PATH_POLYLINE, PATH_EXTEND = 2048, 0.15
PATH_CURVE_POINTS = 256
PATH_DIFFUSION_NEIGHBORS, PATH_GEODESIC_NEIGHBORS = 15, 6
PATH_WINDOWS = 10
PRINCIPAL_CURVE_OPEN = "principal_curve_open"  # drawn_path's open "principal_curve"


def _path_spline():
    """The open principal curve's spline (see :func:`fit_path`)."""
    from .utils.interpolate import NDBSpline

    return NDBSpline(
        t_range=(0, 1),
        grid_size=PATH_GRID,
        periodic=False,
        roughness=PATH_ROUGHNESS,
        smoothing_fn=np.median,
    )


def _rank01_open(t: NDArray) -> NDArray[float64]:
    """Ranks of ``t`` from 0 to 1, both included."""
    from scipy.stats import rankdata

    return (rankdata(t, method="ordinal") - 1) / max(len(t) - 1, 1)


def _knn_graph(F: NDArray, k: int):
    """The symmetric ``k``-nearest-neighbour graph of the rows of ``F`` (edge
    weights: distances), and each row's neighbours' distances and indices."""
    from scipy.sparse import csr_matrix

    n, k = len(F), min(k, len(F) - 1)
    D, Ix = cKDTree(F).query(F, k + 1)
    rows = np.repeat(np.arange(n), k)
    G = csr_matrix((D[:, 1:].ravel(), (rows, Ix[:, 1:].ravel())), (n, n))
    return G.maximum(G.T), D[:, 1:], Ix[:, 1:]


def _largest_component(G) -> NDArray[np.bool_]:
    from scipy.sparse.csgraph import connected_components

    labels = connected_components(G, directed=False)[1]
    return labels == np.bincount(labels).argmax()


def _spread(F: NDArray, t_sub: NDArray, sub: NDArray[np.bool_]) -> NDArray:
    """``t_sub`` (of the rows ``sub`` of ``F``) for all the rows: the others
    take their nearest row's of ``sub``."""
    if sub.all():
        return t_sub
    t = np.empty(len(F))
    t[sub] = t_sub
    t[~sub] = t_sub[cKDTree(F[sub]).query(F[~sub])[1]]
    return t


def _init_diffusion(F: NDArray, pts=None) -> NDArray:
    """The first diffusion component (alpha = 1, Gaussian kernel of per-cell
    widths as scanpy's ``method="gauss"``) on the largest connected component
    of the cells' kNN graph."""
    from scipy.sparse import csr_matrix, diags
    from scipy.sparse.linalg import eigsh

    k = PATH_DIFFUSION_NEIGHBORS
    cc = _largest_component(_knn_graph(F, k)[0])
    _, D, Ix = _knn_graph(F[cc], k)
    n, k = D.shape
    s2 = np.median(D**2, axis=1)  # per-cell width^2: median kNN distance^2
    r, c = np.repeat(np.arange(n), k), Ix.ravel()
    den = s2[r] + s2[c]
    w = np.sqrt(2 * np.sqrt(s2[r] * s2[c]) / den) * np.exp(-D.ravel() ** 2 / den)
    W = csr_matrix((w, (r, c)), (n, n))
    W = W.maximum(W.T)
    q = np.asarray(W.sum(1)).ravel()
    K = diags(1 / q) @ W @ diags(1 / q)  # alpha = 1: density normalisation
    z = np.asarray(K.sum(1)).ravel()
    S = diags(z**-0.5) @ K @ diags(z**-0.5)
    vals, vecs = eigsh(S, k=3, which="LA", v0=np.ones(n))
    psi = vecs[:, np.argsort(vals)[::-1]] / np.sqrt(z)[:, None]
    return _spread(F, psi[:, 1], cc)


def _init_geodesic_km(F: NDArray, pts: NDArray) -> NDArray:
    """The geodesic distance along the k-means centroids' kNN graph (largest
    component) from one end, found by a double sweep; each cell its nearest
    centroid's."""
    from scipy.sparse.csgraph import dijkstra

    G = _knn_graph(pts, PATH_GEODESIC_NEIGHBORS)[0]
    cc = _largest_component(G)
    Gc = G[cc][:, cc]
    a = dijkstra(Gc, directed=False, indices=0).argmax()
    end = dijkstra(Gc, directed=False, indices=a).argmax()
    d = _spread(pts, dijkstra(Gc, directed=False, indices=end), cc)
    return d[cKDTree(pts).query(F)[1]]


def _init_robust_pc(F: NDArray, pts: NDArray) -> NDArray:
    """The cells along the k-means centroids' robust first component."""
    from sklearn.covariance import MinCovDet

    import warnings

    with warnings.catch_warnings():  # few centroids (few cells): rank-deficient
        warnings.simplefilter("ignore")
        mcd = MinCovDet(support_fraction=0.7, random_state=0).fit(pts)
    v = np.linalg.eigh(mcd.covariance_)[1][:, -1]
    return (F - mcd.location_) @ v


_PATH_INITS = {
    "diffusion": _init_diffusion,
    "geodesic_km": _init_geodesic_km,
    "robust_pc": _init_robust_pc,
}


def _project_open(X: NDArray, P: NDArray):
    """Each row of ``X``'s position on the open polyline ``P`` (vertex i at
    i / (len(P) - 1)), its nearest point and its distance: ``(t, foot,
    dist)``. Past the ends, ``t`` goes on below 0 and above 1 along stubs in
    the direction of the curve's last 2%."""
    m = len(P)
    j = max(1, int(0.02 * m))
    length = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
    a, b = P[0] - P[j], P[-1] - P[-1 - j]
    a = a / (np.linalg.norm(a) + 1e-300)
    b = b / (np.linalg.norm(b) + 1e-300)
    e = PATH_EXTEND * length
    P = np.vstack([P[0] + a * e, P, P[-1] + b * e])
    u = np.r_[-PATH_EXTEND, np.linspace(0, 1, m), 1 + PATH_EXTEND]
    m += 2
    k = cKDTree(P).query(X)[1]
    best, t, foot = np.full(len(X), np.inf), np.zeros(len(X)), np.zeros_like(X)
    for i in (k - 1, k):  # the 2 segments at the nearest vertex
        ok = (i >= 0) & (i < m - 1)
        i = np.clip(i, 0, m - 2)
        A, AB = P[i], P[i + 1] - P[i]
        s = ((X - A) * AB).sum(1) / np.maximum((AB * AB).sum(1), 1e-300)
        s = np.clip(s, np.where(i == 0, -np.inf, 0), np.where(i == m - 2, np.inf, 1))
        f = A + s[:, None] * AB
        dist = np.linalg.norm(X - f, axis=1)
        better = ok & (dist < best)
        best[better], foot[better] = dist[better], f[better]
        t[better] = (u[i] + s * (u[i + 1] - u[i]))[better]
    return t, foot, best


def _branch_bc(t: NDArray, R: NDArray) -> float:
    """The largest, over :data:`PATH_WINDOWS` windows along ``t``, of Sarle's
    bimodality coefficient of the residual vectors ``R``'s first principal
    component (1/3 for a Gaussian; a fork, two branches, is bimodal)."""
    from scipy.stats import kurtosis, skew

    w = np.minimum((t * PATH_WINDOWS).astype(int), PATH_WINDOWS - 1)
    bc = []
    for i in range(PATH_WINDOWS):
        x = R[w == i]
        if len(x) < 30:
            continue
        x = x - x.mean(0)
        x = x @ np.linalg.svd(x, full_matrices=False)[2][0]
        n = len(x)
        bc.append(
            (skew(x) ** 2 + 1) / (kurtosis(x) + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3)))
        )
    return max((b for b in bc if np.isfinite(b)), default=0.0)


def _refine_open(M, fit, t, refinements):
    """``refinements`` open principal-curve rounds from the order ``t``:
    ``(t, score)``, ``score`` the branch bimodality and the median distance
    to the curve (infinite without a round)."""
    T = np.linspace(0, 1, PATH_POLYLINE)
    score = (np.inf, np.inf)
    for _ in range(refinements):
        try:
            P = _path_spline().fit(_rank01_open(t[fit]), M[fit])(T)
        except ValueError:  # NaN: a stretch of the order without cells
            break
        if not np.isfinite(P).all():
            break
        t_raw, foot, dist = _project_open(M, P)
        t_new = _rank01_open(t_raw)
        t = 1 - t_new if np.corrcoef(t_new, t)[0, 1] < 0 else t_new
        score = (_branch_bc(t[fit], (M - foot)[fit]), float(np.median(dist)))
    return t, score


@dataclass(frozen=True, eq=False)
class PathFit:
    """The open curve :func:`fit_path` fitted.

    Attributes
    ----------
    order : numpy.ndarray of shape (n_cells,)
        Each cell's position, from 0 to 1 (ranks: evenly spread).
    dims : tuple of int
        The columns of the fit (the first ``k``).
    curve : numpy.ndarray of shape (256, k)
        The open curve through the cells, from start to end, vertex ``i`` at
        order ``i / 255``.
    init : str
        The initialisation kept: "diffusion", "geodesic_km" or "robust_pc".
    """

    order: NDArray[float64]
    dims: tuple[int, ...]
    curve: NDArray[float64]
    init: str


def fit_path(
    X: NDArray[floating],
    k: int = LOOP_DIMS,
    fit_mask: NDArray[np.bool_] | None = None,
    root_mask: NDArray[np.bool_] | None = None,
    init: str = "auto",
    refinements: int = 3,
    progress: Callable[[int, int], None] | None = None,
) -> PathFit:
    """An open curve through the rows (cells) of ``X`` and their order along
    it: Guided Pseudotime's "Principal curve" of shape "Open".

    1. The initial order, in the first ``k`` columns, of the fitted cells
       (``init``): "diffusion", the first diffusion component (alpha = 1,
       15 neighbours, the kNN graph's largest connected component; the other
       cells take their nearest one's); "geodesic_km", the geodesic distance
       from one end (double sweep) along a 6-neighbour graph of k-means
       centroids (200, on at most 20,000 cells, seeded); "robust_pc", the
       centroids' robust first component (MinCovDet, support fraction 0.7).
       "auto": all 3 (one k-means), each refined, keeping the one whose
       curve's residuals are the least bimodal (Sarle's bimodality
       coefficient of their first principal component, the largest over 10
       windows along the order: a curve through a fork, or folded, leaves 2
       groups of residuals), the median distance to the curve breaking ties.
    2. ``refinements`` open principal-curve rounds: a non-periodic B-spline
       through the fitted cells by their ranks (grid 32, roughness 1, median
       smoothing), each cell's nearest point on it (2048 points; past its
       ends along their direction), ranked, flipped if against the previous
       order. A curve with a stretch without cells keeps the previous order.
    3. The curve: that spline through the fitted cells by their final order,
       at 256 points (a polyline through them where it is not finite).
    4. ``root_mask``: the order (and curve) reversed if the root cells' mean
       order is above 0.5. The root sets the direction only; without it, the
       direction is deterministic but arbitrary.

    Deterministic (seeded, k-means on one thread, ARPACK from a fixed vector).

    Principal curves: Hastie T, Stuetzle W (1989), Principal curves, JASA
    84:502-516. Diffusion maps: Coifman RR, Lafon S (2006), Diffusion maps,
    Appl Comput Harmon Anal 21:5-30 (the per-cell kernel widths as scanpy's
    ``method="gauss"``, after Haghverdi L et al. (2016), Nat Methods
    13:845-848). MinCovDet: Rousseeuw PJ, Van Driessen K (1999), A fast
    algorithm for the minimum covariance determinant estimator, Technometrics
    41:212-223 (scikit-learn's ``sklearn.covariance.MinCovDet``). Bimodality
    coefficient: Sarle's, as in SAS Institute (1990), SAS/STAT User's Guide,
    and Pfister R et al. (2013), Good things peak in pairs: a note on the
    bimodality coefficient, Front Psychol 4:700. Their combination here is
    this project's own (sclab).

    Parameters
    ----------
    X : array of shape (n_cells, n_features)
        The cells' coordinates, e.g. an embedding.
    k : int, optional
        The columns used (the first ``k``; all if fewer). Default 10.
    fit_mask : array of bool, optional
        The cells the curve is fitted to (a mask of the rows of ``X``); all
        the cells get an order. None (default): all.
    root_mask : array of bool, optional
        The cells where the order starts (a mask of the rows of ``X``); they
        set its direction only. None (default): none.
    init : str, optional
        "auto" (default), "diffusion", "geodesic_km" or "robust_pc".
    refinements : int, optional
        Principal-curve rounds after the initialisation. Default 3.
    progress : callable, optional
        ``progress(i, n)`` after each of the ``n`` initialisations is
        fitted (3 for ``init="auto"``, else 1), ``i`` from 1; raise from it
        to cancel. It does not change the result.

    Returns
    -------
    PathFit
        The order, the columns, the curve and the initialisation kept.
    """
    M = np.asarray(X, dtype=float)[:, :k]
    if M.ndim != 2 or M.shape[1] < 1:
        raise ValueError(f"Principal curve needs 1 or more dimensions (got {M.shape})")
    masks = {}
    for name, mask in (("fit_mask", fit_mask), ("root_mask", root_mask)):
        if mask is not None:
            masks[name] = np.asarray(mask, bool)
            if masks[name].shape != (len(M),):
                raise ValueError(f"{name!r} must be a boolean mask of the {len(M)} cells")
    fit = masks.get("fit_mask", np.ones(len(M), bool))
    if fit.sum() < PRINCIPAL_CURVE_MIN_CELLS:
        raise ValueError(
            f"Principal curve needs at least {PRINCIPAL_CURVE_MIN_CELLS} cells to fit"
            + f" (got {fit.sum()})"
        )
    inits = list(_PATH_INITS) if init == "auto" else [init]
    if not set(inits) <= set(_PATH_INITS):
        raise ValueError(f"Unknown init {init!r}: 'auto' or one of {list(_PATH_INITS)}")
    Mf = M[fit]
    pts = _centroids(Mf)[0] if set(inits) & {"geodesic_km", "robust_pc"} else None
    fits = {}
    for i, name in enumerate(inits, 1):
        t0 = _spread(M, _PATH_INITS[name](Mf, pts), fit)
        fits[name] = _refine_open(M, fit, _rank01_open(t0), refinements)
        if progress is not None:
            progress(i, len(inits))
    chosen = min(fits, key=lambda name: fits[name][1])  # ties: the first
    t = fits[chosen][0]

    T = np.linspace(0, 1, PATH_CURVE_POINTS)
    tf = _rank01_open(t[fit])
    try:
        curve = _path_spline().fit(tf, Mf)(T)
    except ValueError:
        curve = np.full((len(T), M.shape[1]), np.nan)
    if not np.isfinite(curve).all():
        # shortcut: a polyline through the fitted cells (few of them), not smoothed
        o = np.argsort(tf, kind="stable")
        curve = np.column_stack([np.interp(T, tf[o], c) for c in Mf[o].T])
    root = masks.get("root_mask")
    if root is not None and root.any() and t[root].mean() > 0.5:
        t, curve = 1 - t, curve[::-1]
    return PathFit(order=t, dims=tuple(range(M.shape[1])), curve=curve, init=chosen)


def project_on_path(
    time_points: NDArray[floating],
    data_points: NDArray,
    path_points: NDArray,
    index: pd.Index,
) -> tuple[pd.Series, pd.Series]:
    """Each cell's position along the path (between its 3 nearest path points)
    and its distance to it, NaN where it projects outside: ``(position,
    residue)``. Points are complex ``x + 1j * y``."""
    T = time_points
    X = data_points
    P = path_points

    # the 3 nearest path points of each cell, in path order, as a stable argsort
    # of ``np.abs(X - P)`` gives (ties by index): a KD-tree finds 4 candidates,
    # whose distances are recomputed that way; cells where the 4th is as near as
    # the 3rd (tied, up to rounding) could miss a lower index, and take all of P
    k = min(4, len(P))
    tree = cKDTree(np.column_stack([P.real, P.imag]))
    dist, cand = tree.query(np.column_stack([X.real, X.imag]), k=k)
    cand = np.atleast_2d(cand)
    cand.sort(axis=1)
    nearest = np.argsort(np.abs(X[:, None] - P[cand]), axis=1, kind="stable")[:, :3]
    idxs = np.take_along_axis(cand, nearest, 1)
    if k == 4:
        tied = np.flatnonzero(dist[:, 3] <= dist[:, 2] * (1 + 1e-9))
        for i in tied:
            idxs[i] = np.argsort(np.abs(X[i] - P), kind="stable")[:3]
    idxs.sort(axis=1)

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


def filter_by_residue(
    drawn_path: pd.Series, drawn_path_residue: pd.Series, residue_threshold: float
) -> pd.Series:
    """``drawn_path`` without the cells far from the path (NaN): those whose
    distance, relative to the largest, is over ``residue_threshold``, and the
    outliers above a jump of the distances."""
    drawn_path = drawn_path.copy()

    x = drawn_path_residue / drawn_path_residue.max()
    drawn_path.loc[x > residue_threshold] = np.nan

    # detecting outliers: points with projection to the curve, but that are not
    # part of the cluster of points where the user drew the path
    x = drawn_path_residue.loc[drawn_path.notna()]
    x = x[~np.isnan(x)].values
    # sort in descending order
    x = np.sort(x)[::-1]
    # normalize
    y = x / x.max()
    # detect jumps in the normalized values
    d = y[:-1] - y[1:]
    if (d > 0.25).any():
        # if there is a spike in the residue values, and the spike is larger than
        # 25% of the maximum residue value, then remove the points with residue
        # values larger than the threshold
        thr = x[:-1][d > 0.25].min()
        drawn_path.loc[drawn_path_residue >= thr] = np.nan
    return drawn_path


def _cells(adata: AnnData, basis: str | None, dims: Sequence, auto: bool):
    """The plotted coordinates of the cells, as the dashboard's plotter has
    them (same dtypes): complex ``x + 1j * y``, from the columns; for
    "auto", the 2 columns of the array of all."""
    if basis is None:  # the numeric obs columns
        X = adata.obs.select_dtypes(include="number")
        columns = X.columns.get_indexer(list(dims))
    else:
        X = adata.obsm[basis]
        X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
        columns = list(dims)
    if auto:
        return X.values[:, columns]
    x, y = (X.iloc[:, i].values for i in columns)
    return x + 1j * y


def cells_mask(adata: AnnData, cells, name: str = "cells") -> NDArray[np.bool_] | None:
    """``cells`` (a boolean mask of ``adata``'s cells, or None: all) as an
    array, checked."""
    if cells is None:
        return None
    mask = np.asarray(cells, dtype=bool)
    if mask.shape != (adata.n_obs,):
        raise ValueError(
            f"{name!r} must be a boolean mask of the {adata.n_obs} cells"
            + f" (got shape {mask.shape})"
        )
    return mask


def path_is_closed(path: str) -> bool:
    """Whether a path drawn for Guided Pseudotime is closed (periodic).

    A path is closed when the distance between its ends is less than 5% of
    its length (``CLOSED_TOLERANCE``); :func:`drawn_path` and
    :func:`pseudotime` then treat it as periodic.

    Parameters
    ----------
    path : str
        SVG path data in the plot's coordinates (``"M x,y L x,y ..."``, as
        plotly's drawn shapes give it; several strokes concatenated), or
        ``"auto"``: the path fitted around the cells, which is always closed
        (as is ``"principal_curve"``; ``"principal_curve_open"`` is open).

    Returns
    -------
    bool
        True if the path is closed; False if it is open or has fewer than 2
        segments (after dropping repeated points).

    Examples
    --------
    >>> path_is_closed("M0,0L1,0L1,1L0,1L0,0.15")  # gap: 3.8% of the length
    True
    >>> path_is_closed("M0,0L1,0L1,1L0,1L0,0.25")  # gap: 6.4%
    False
    """
    if path in (AUTO, PRINCIPAL_CURVE):
        return True
    if path == PRINCIPAL_CURVE_OPEN:
        return False
    smoothed = smooth_path(path)
    return bool(smoothed is not None and smoothed[4])


def project_path(
    adata: AnnData,
    path: str,
    basis: str | None,
    dims: Sequence = (0, 1),
    cells=None,
) -> tuple[pd.Series, pd.Series, bool]:
    """Each cell's position along the drawn ``path`` and its distance to it
    (see :func:`project_on_path`), and whether the path is closed. Only the
    ``cells`` (a boolean mask, None: all) take part: the others get NaN, and
    "auto" fits its path around them only."""
    return _project_path(adata, path, basis, dims, cells)[:3]


def _project_path(adata, path, basis, dims=(0, 1), cells=None):
    """:func:`project_path`, and ``"auto"``'s :class:`PolarFit` (None for
    the other paths)."""
    mask = cells_mask(adata, cells)
    keep = slice(None) if mask is None else mask
    fit = None
    if path == AUTO:
        data_points = _cells(adata, basis, dims, auto=True)[keep]
        times, points, fit = _auto_path(data_points)
        xy = data_points[:, 0] + 1j * data_points[:, 1]
        closed = True
    else:
        smoothed = smooth_path(path)
        if smoothed is None:
            raise ValueError("The path needs at least 2 segments")
        _, _, times, points, closed = smoothed
        xy = _cells(adata, basis, dims, auto=False)[keep]
    position, residue = project_on_path(times, xy, points, adata.obs_names[keep])
    if mask is not None:  # back to all the cells
        position = _expand(position, mask, adata.obs_names)
        residue = _expand(residue, mask, adata.obs_names)
    return position, residue, bool(closed), fit


def _expand(values: pd.Series, mask: NDArray[np.bool_], index: pd.Index) -> pd.Series:
    """``values`` of the cells of ``mask``, at their places in ``index``; NaN
    elsewhere."""
    out = pd.Series(np.nan, index=index, dtype=float)
    out.iloc[mask] = values.to_numpy()
    return out


def path_signal(
    adata: AnnData,
    use_rep: str,
    roughness: float = 0.0,
    cells=None,
    n_points: int = 200,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Each dimension of a representation along the drawn path, and the
    curves :func:`pseudotime` would fit: Guided Pseudotime's "Plot signal".

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix, after :func:`drawn_path`.
    use_rep : str
        Key of ``adata.obsm``: the representation to fit.
    roughness : float, optional
        The fit's roughness (as :func:`pseudotime`'s: higher
        values follow the data more closely). Default 0.0.
    cells : array-like of bool, optional
        The cells taking part (a mask of ``adata``'s cells), as Guided
        Pseudotime's cell subset; None (default): all.
    n_points : int, optional
        The positions, from 0 to 1, the curves are evaluated at. Default 200.

    Returns
    -------
    cells : pandas.DataFrame
        The cells with a position on the path (index): ``"drawn_path"`` and
        their values, columns ``"Dim 1"``, ``"Dim 2"``, ...
    curve : pandas.DataFrame
        The fitted curves at ``n_points`` positions from 0 to 1 (index
        ``"drawn_path"``), columns ``"Dim 1"``, ...
    snr : pandas.Series
        Each dimension's signal-to-noise ratio, relative to the largest (1);
        0 for a constant dimension. :func:`pseudotime` keeps those above its
        ``min_snr``.
    """
    from .pseudotime_tools import normalized_snr
    from .utils.interpolate import NDBSpline

    t_range = (0.0, 1.0)
    periodic = adata.uns["drawn_path"]["path_is_closed"]
    t = adata.obs["drawn_path"].values
    X = np.asarray(adata.obsm[use_rep])
    columns = [f"Dim {i + 1}" for i in range(X.shape[1])]

    t_mask = (t_range[0] <= t) * (t <= t_range[1])
    if (mask := cells_mask(adata, cells)) is not None:
        t_mask &= mask
    t, X = t[t_mask], X[t_mask]
    F = NDBSpline(t_range=t_range, periodic=periodic, roughness=roughness)
    F.fit(t, X)
    snr = normalized_snr(F(t), X)

    cells = pd.DataFrame(X, index=adata.obs_names[t_mask], columns=columns)
    cells.insert(0, "drawn_path", t)
    x = np.linspace(*t_range, n_points)
    curve = pd.DataFrame(F(x), index=pd.Index(x, name="drawn_path"), columns=columns)
    return cells, curve, pd.Series(snr, index=columns)


def drawn_path(
    adata: AnnData,
    path: str,
    basis: str | None,
    dims: Sequence[int] | Sequence[str] = (0, 1),
    residue_threshold: float = 1.0,
    cells=None,
    fit_cells=None,
    root_cells=None,
) -> np.ndarray:
    """Set ``adata.obs["drawn_path"]``: each cell's position along a path drawn
    on a 2D plot of the cells, from 0 to 1 (NaN for cells far from it).

    What Guided Pseudotime's "Start drawing" and "Automatic drawing" do;
    :func:`sclab.tools.cellflow.pseudotime` then fits it
    (``t_key="drawn_path"``).

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix.
    path : str
        SVG path data in the plot's coordinates (``"M x,y L x,y ..."``; the
        strokes of a path drawn in several concatenated), smoothed as the
        dashboard smooths a drawn path; a path whose ends are closer than 5%
        of its length is closed (periodic). Or ``"auto"``: a closed path fitted around the
        cells. Or ``"principal_curve"``: the closed order of
        :func:`principal_curve_order`, its loop searched among all the
        ``dims`` (2 or more, e.g. ``range(10)``); every cell taking part gets
        a position. Or ``"principal_curve_open"``: the open order of
        :func:`fit_path` in all the ``dims`` (e.g. ``range(10)``); every cell
        taking part gets a position.
    basis : str or None
        Key of ``adata.obsm`` holding the plotted coordinates (e.g.
        ``"X_umap"``). If None, ``dims`` are ``adata.obs`` column names.
    dims : sequence of int or str, optional
        Columns of ``adata.obsm[basis]`` (positions) or obs column names (if
        ``basis`` is None) on the x and y axes (``"principal_curve"``: all the
        columns searched; ``"principal_curve_open"``: all the columns used).
        Default ``(0, 1)``.
    residue_threshold : float, optional
        Cells farther from the path than this fraction of the largest
        distance are left out (NaN), as are outliers beyond a jump in the
        distances. Default 1.0. Not used by the principal curves.
    cells : array-like of bool, optional
        The cells taking part (a mask of ``adata``'s cells); the others get
        NaN, are left out of the distances, and ``"auto"`` fits its path
        around the cells taking part only. None (default): all.
    fit_cells : array-like of bool, optional
        The principal curves only: the cells (a mask of ``adata``'s cells) the
        plane and curve are fitted to, among those taking part; all the cells
        taking part still get a position. None (default): all.
    root_cells : array-like of bool, optional
        ``"principal_curve_open"`` only: the cells (a mask of ``adata``'s
        cells) where the order starts: it is reversed (``1 - position``) if
        their mean position, among the cells taking part, is above 0.5. None
        (default): the fit's direction (deterministic but arbitrary).

    Returns
    -------
    numpy.ndarray
        Boolean mask of the cells near the path (those with a position).

    Also sets ``adata.uns["drawn_path"]`` to ``{"t_range": [0.0, 1.0],
    "periodic": closed, "path_is_closed": closed}``.
    """
    return _drawn_path(
        adata, path, basis, dims, residue_threshold, cells, fit_cells, root_cells
    )[0]


def _drawn_path(
    adata,
    path,
    basis,
    dims=(0, 1),
    residue_threshold=1.0,
    cells=None,
    fit_cells=None,
    root_cells=None,
    progress=None,
) -> tuple[np.ndarray, LoopFit | PathFit | PolarFit | None]:
    """:func:`drawn_path`, and ``"principal_curve"``'s :class:`LoopFit` or
    ``"principal_curve_open"``'s :class:`PathFit` (its columns those of
    ``dims``; before ``root_cells``), or ``"auto"``'s :class:`PolarFit`; None
    for a drawn path.
    ``progress``: :func:`fit_path`'s, for ``"principal_curve_open"`` only."""
    curve = None
    if path in (PRINCIPAL_CURVE, PRINCIPAL_CURVE_OPEN):
        mask = cells_mask(adata, cells)
        keep = slice(None) if mask is None else mask
        X = _cells(adata, basis, dims, auto=True)[keep]
        fit = cells_mask(adata, fit_cells, "fit_cells")
        fit = None if fit is None else fit[keep]
        closed = path == PRINCIPAL_CURVE
        if closed:
            curve = fit_loop(X, X.shape[1], fit)
        else:
            curve = fit_path(X, X.shape[1], fit, progress=progress)
        position = pd.Series(curve.order, index=adata.obs_names[keep])
        if mask is not None:
            position = _expand(position, mask, adata.obs_names)
    elif fit_cells is not None:
        raise ValueError(
            "'fit_cells' is for path 'principal_curve' or 'principal_curve_open' only"
        )
    else:
        position, residue, closed, curve = _project_path(
            adata, path, basis, dims, cells
        )
        position = filter_by_residue(position, residue, residue_threshold)
    if root_cells is not None:
        if path != PRINCIPAL_CURVE_OPEN:
            raise ValueError("'root_cells' is for path 'principal_curve_open' only")
        position = _start_at(position, cells_mask(adata, root_cells, "root_cells"))[0]
    adata.obs["drawn_path"] = position.clip(0, 1)
    adata.uns["drawn_path"] = dict(
        t_range=[0.0, 1.0], periodic=closed, path_is_closed=closed
    )
    return position.notna().to_numpy(), curve


def _start_at(position: pd.Series, root: NDArray[np.bool_]) -> tuple[pd.Series, bool]:
    """``position`` reversed (``1 - position``) if the mean of its ``root``
    cells' (those with a position) is above 0.5, and whether it was."""
    at = position.to_numpy()[root]
    at = at[~np.isnan(at)]
    flip = bool(len(at) and at.mean() > 0.5)
    return (1 - position if flip else position), flip
