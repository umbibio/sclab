import inspect
from statistics import NormalDist

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse

_EXACT_KDE_MAX = 2**20  # cells × grid points evaluated exactly; above: binned
_SIGMA_CELLS = 500  # cells whose residuals estimate the LOESS noise level
_SPLINE_BINS = 100  # equal-width bins over x whose means the spline is fit to
_SPLINE_BOOT = 200  # parametric bootstrap refits for the spline's band


def _gene_values(adata: AnnData, gene: str, layer: str | None) -> np.ndarray:
    """One gene's values in every cell (float64), read as group_summary reads."""
    j = adata.var_names.get_indexer([gene])[0]
    if j < 0:
        raise KeyError(f"Gene not in adata.var_names: {gene!r}")
    from .._io import _lazy_gene_columns

    x = _lazy_gene_columns(adata, [j], layer)  # None unless X is not loaded
    if x is None:
        X = adata.X if layer in (None, "X") else adata.layers[layer]
        x = X[:, [j]]
    x = x.toarray() if sparse.issparse(x) else np.asarray(x)
    return x.ravel().astype(np.float64)


def _cell_mask(adata: AnnData, mask) -> np.ndarray:
    if mask is None:
        return np.ones(adata.n_obs, dtype=bool)
    from ..dataset.processor._selection_code import stored_selections, unpack_mask

    if isinstance(mask, str):
        if mask not in (selections := stored_selections(adata)):
            where = "adata.uns['sclab']['selections']"
            raise KeyError(f"selection {mask!r} not in {where}")
        mask = selections[mask]["mask"]
    elif isinstance(mask, dict):  # the recorded {"id", "n_obs", "bits"} form
        mask = unpack_mask(mask)
    mask = np.asarray(mask)
    if mask.dtype != bool or mask.shape != (adata.n_obs,):
        raise ValueError(
            f"mask must be None, a stored selection id or a boolean array of "
            f"length {adata.n_obs}; got dtype {mask.dtype}, shape {mask.shape}"
        )
    return mask


def _kde(values: np.ndarray, grid: np.ndarray, h: float) -> np.ndarray:
    """Gaussian KDE of ``values`` on the uniform ``grid`` (unnormalized)."""
    if len(values) * len(grid) <= _EXACT_KDE_MAX:
        u = (grid[:, None] - values[None, :]) / h
        return np.exp(-0.5 * u**2).sum(axis=1)
    # large groups: linear binning on a fine grid (spacing <= h/4 when the
    # 2**14 cap allows), convolved with the sampled kernel, then interpolated
    lo, hi = grid[0], grid[-1]
    m = int(min(2**14, max(512, np.ceil(4 * (hi - lo) / h))))
    d = (hi - lo) / m
    t = (values - lo) / d
    i = np.minimum(t.astype(np.int64), m - 1)
    w = t - i
    counts = np.bincount(i, 1 - w, m + 1) + np.bincount(i + 1, w, m + 1)
    half = int(min(np.ceil(4 * h / d), m))
    kernel = np.exp(-0.5 * (np.arange(-half, half + 1) * d / h) ** 2)
    smooth = np.convolve(counts, kernel)[half : half + m + 1]
    return np.interp(grid, lo + d * np.arange(m + 1), smooth)


def _categorical(adata: AnnData, groupby: str) -> pd.Categorical:
    column = adata.obs[groupby]
    kind = pd.api.types.infer_dtype(column, skipna=True)
    if kind not in ("categorical", "string", "boolean", "empty"):
        raise ValueError(
            f"groupby {groupby!r} must be categorical, string or bool; got {kind}"
        )
    return pd.Categorical(column)


def expression_by_group(
    adata: AnnData,
    gene: str,
    groupby: str,
    layer: str | None = None,
    mask=None,
    n_grid: int = 64,
    expr_threshold: float = 0,
    n_points: int = 0,
    seed: int = 0,
) -> dict:
    """One gene's expression per group: box-plot numbers and a violin.

    The numbers behind a violin plot, as compact summaries (no per-cell
    values, unless ``n_points`` asks for a sample). Only the gene's column is
    read, so a sparse matrix stays sparse; ``adata`` may be read with
    ``sclab.io.read_adata(..., lazy=True)``, X not loaded, as in
    :func:`group_summary`.

    The violin is a Gaussian kernel density estimate of the **expressing**
    cells only (value > ``expr_threshold``), so the many zeros of a sparse
    gene are not smoothed into it; their share is ``zero_fraction``. The
    bandwidth is Scott's rule, ``std · n^(-1/5)`` of the pooled expressing
    values of all groups (one bandwidth shared by all groups, so the violins
    are comparable). Each density is scaled so that its integral over
    ``grid`` (trapezoid rule) equals the group's expressing fraction. Groups
    with more than ``2**20 / n_grid`` expressing cells are binned to a fine
    histogram and convolved with the kernel instead of summed exactly.

    Parameters
    ----------
    adata : AnnData
        The data.
    gene : str
        A gene name (``adata.var_names``).
    groupby : str
        The ``adata.obs`` column defining the groups: categorical, string or
        bool. Cells with a missing value are left out.
    layer : str or None, optional
        The layer to summarize; None or ``"X"``: ``adata.X``. Default None.
    mask : None, str or array of bool, optional
        The cells to summarize: None (all), a stored selection id (a key of
        ``adata.uns["sclab"]["selections"]``, or its recorded
        ``{"id", "n_obs", "bits"}`` form), or a boolean array of length
        ``n_obs``. Default None.
    n_grid : int, optional
        Number of points of the violins' shared value axis. Default 64.
    expr_threshold : float, optional
        A cell expresses the gene if its value is greater. Default 0.
    n_points : int, optional
        If > 0, a random sample of up to ``n_points`` cells per group is
        returned in ``points`` (for a strip of dots). Default 0.
    seed : int, optional
        Seed of ``numpy.random.default_rng`` for the sample. Default 0.

    Returns
    -------
    dict
        ``{"gene": str, "groupby": str, "bandwidth": float, "groups": list}``.
        ``bandwidth`` is the KDE bandwidth (NaN if fewer than 2 cells
        express the gene; the density is then a single bump of width one
        grid step). ``groups`` has one dict per group, in category order
        (only groups with cells), with keys:

        - ``group`` — the group (str; bool as ``"True"``/``"False"``).
        - ``n`` — number of cells (int).
        - ``n_expressing`` — cells with value > ``expr_threshold`` (int).
        - ``pct_expressing`` — ``100 * n_expressing / n`` (float).
        - ``zero_fraction`` — ``1 - n_expressing / n``: the share of cells
          not in the violin (the zeros, at the default threshold).
        - ``mean``, ``median``, ``q1``, ``q3`` — over all the group's cells,
          zeros included (quartiles by linear interpolation, as
          ``numpy.quantile``).
        - ``whisker_low``, ``whisker_high`` — Tukey's whiskers: the lowest
          and highest values within ``1.5 * (q3 - q1)`` of the quartiles.
        - ``grid`` — ``n_grid`` values from the minimum to the maximum over
          all groups' cells (list of float; the same in every group).
        - ``density`` — the violin on ``grid`` (list of float; all zero if
          no cell expresses the gene).
        - ``points`` — only if ``n_points > 0``: ``{"index": [...],
          "value": [...]}``, the sampled cells' positions in ``adata``
          (ascending) and their values.

    Raises
    ------
    KeyError
        If ``gene`` is not in ``adata.var_names``, ``groupby`` is not an obs
        column, ``layer`` is not a layer, or ``mask`` is not a stored
        selection id.
    ValueError
        If ``groupby`` is not categorical, string or bool, or ``mask`` is
        not one of the forms above or has the wrong length.

    Examples
    --------
    >>> v = sclab.tools.expression_by_group(adata, "CD3E", "leiden")
    >>> [(g["group"], g["median"]) for g in v["groups"]]
    """
    x = _gene_values(adata, gene, layer)
    groups = _categorical(adata, groupby)
    keep = _cell_mask(adata, mask) & (groups.codes >= 0)

    kept = x[keep]
    lo, hi = (kept.min(), kept.max()) if kept.size else (0.0, 0.0)
    grid = np.linspace(lo, hi, n_grid)
    step = grid[1] - grid[0] if n_grid > 1 else 0.0
    pooled = kept[kept > expr_threshold]
    h = pooled.std(ddof=1) * len(pooled) ** -0.2 if len(pooled) > 1 else np.nan
    h_kde = h if h > 0 else (step or 1.0)  # one value, or all equal: a narrow bump
    rng = np.random.default_rng(seed)

    out = []
    for code, name in enumerate(groups.categories):
        cells = np.flatnonzero(keep & (groups.codes == code))
        if not cells.size:
            continue
        v = x[cells]
        expressing = v[v > expr_threshold]
        q1, median, q3 = np.quantile(v, [0.25, 0.5, 0.75])
        iqr = q3 - q1
        fraction = len(expressing) / len(v)
        density = np.zeros(n_grid)
        if len(expressing) and step > 0:
            density = _kde(expressing, grid, h_kde)
            area = step * (density.sum() - (density[0] + density[-1]) / 2)
            density = density * fraction / area if area > 0 else density * 0
        entry = {
            "group": str(name),
            "n": int(len(v)),
            "n_expressing": int(len(expressing)),
            "pct_expressing": 100 * fraction,
            "zero_fraction": 1 - fraction,
            "mean": float(v.mean()),
            "median": float(median),
            "q1": float(q1),
            "q3": float(q3),
            "whisker_low": float(v[v >= q1 - 1.5 * iqr].min()),
            "whisker_high": float(v[v <= q3 + 1.5 * iqr].max()),
            "grid": grid.tolist(),
            "density": density.tolist(),
        }
        if n_points > 0:
            sample = np.sort(rng.choice(cells, min(n_points, len(cells)), False))
            entry["points"] = {"index": sample.tolist(), "value": x[sample].tolist()}
        out.append(entry)
    return {"gene": gene, "groupby": groupby, "bandwidth": float(h), "groups": out}


def _local_linear(xs, ys, x0, k):
    """LOESS at each of ``x0``: local linear, tricube weights over the ``k``
    nearest of the sorted ``xs``. Returns the fit, ``sum(l_i**2)`` and the
    weight ``l`` a cell at ``x0`` itself gets (the hat matrix diagonal).

    Ties: if fewer than 2 distinct x values get a positive weight, ``h`` grows
    to the next distinct distance, over all the cells, until 2 do. If ``xs``
    has one distinct value, the fit is the mean of all cells (``l = 1/n``)."""
    n = len(xs)
    if xs[0] == xs[-1]:
        full = lambda v: np.full(len(x0), v)  # noqa: E731
        return full(ys.mean()), full(1 / n), full(1 / n)
    ux = xs[np.r_[True, xs[1:] != xs[:-1]]]
    # the k nearest form a window xs[a:a+k]; binary search for its start a
    i = np.searchsorted(xs, x0)
    lo, hi = np.maximum(0, i - k), np.minimum(i, n - k)
    while np.any(lo < hi):
        mid = (lo + hi) // 2
        right = lo < hi
        farther_left = x0 - xs[mid] > xs[np.minimum(mid + k, n - 1)] - x0
        lo = np.where(right & farther_left, mid + 1, lo)
        hi = np.where(right & ~farther_left, mid, hi)

    fit, sum_l2, self_l = (np.empty(len(x0)) for _ in range(3))
    for j, (a, x) in enumerate(zip(lo, x0)):
        d = xs[a : a + k] - x
        y = ys[a : a + k]
        h = max(-d[0], d[-1])
        # products and sums, not ** 3 or BLAS dot: both far slower on 1-D arrays
        u = np.abs(d) / h if h > 0 else (d != 0.0) * 1.0
        u = np.maximum(1 - u * u * u, 0)
        w = u * u * u
        pos = d[w > 0]  # d is sorted: 2+ distinct values iff first != last
        if not (len(pos) and pos[0] != pos[-1]):
            # shortest h with 2+ distinct x strictly inside it, over all cells
            ds = np.sort(np.abs(ux - x))
            bigger = ds[ds > ds[1]]
            h = bigger[0] if len(bigger) else 2 * ds[-1]
            c, e = np.searchsorted(xs, [x - h, x + h])
            d, y = xs[c:e] - x, ys[c:e]
            u = np.abs(d) / h
            u = np.maximum(1 - u * u * u, 0)
            w = u * u * u
        wd = w * d
        s0, s1, s2 = w.sum(), wd.sum(), (wd * d).sum()
        det = s0 * s2 - s1**2
        if det > 1e-12 * s0 * s2:
            l = w * (s2 - s1 * d) / det
            self_l[j] = s2 / det
        else:  # all weight at one x: the local mean
            l = w / s0
            self_l[j] = 1 / s0
        fit[j], sum_l2[j] = (l * y).sum(), (l * l).sum()
    return fit, sum_l2, self_l


def _gcv_lam(x, y, w, span, period) -> float:
    """The λ minimizing the generalized cross-validation score (Craven &
    Wahba 1979) ``mean(w r**2) / (1 - tr(S) / m)**2`` of the cubic smoothing
    spline fit to ``(x, y, w)`` (``m`` knots), searched over ``log λ``. The
    smoother ``S = (W + λK)^-1 W``, ``K = Q R^-1 Q'``, is solved in Reinsch
    form, ``(R + λ Q'W^-1 Q) γ = Q'y`` (Green & Silverman 1994,
    "Nonparametric Regression and Generalized Linear Models", sec. 2.1-2.3;
    cyclic ``Q`` and ``R`` if periodic). Not scipy's GCV (``lam=None``): its
    linear search over ``(0, len(x))`` with tolerance 1e-5 misses small λ
    and can stop at the upper bound, a flat fit (seen on real data)."""
    from scipy.optimize import minimize_scalar
    from scipy.sparse.linalg import splu

    m = len(x)
    if period:  # a second derivative at every knot, neighbours across the wrap
        h = np.diff(np.r_[x, x[0] + period])
        k = m
        i = np.arange(k)
        Q, R = np.zeros((m, k)), np.diag((h[i - 1] + h) / 3)
        Q[i - 1, i], Q[(i + 1) % m, i] = 1 / h[i - 1], 1 / h
        Q[i, i] = -1 / h[i - 1] - 1 / h
        R[i, (i + 1) % k] = R[(i + 1) % k, i] = h / 6
    else:  # second derivatives at the interior knots x[1:-1]
        h = np.diff(x)
        k = m - 2
        i = np.arange(k)
        Q, R = np.zeros((m, k)), np.diag((h[:-1] + h[1:]) / 3)
        Q[i, i], Q[i + 2, i] = 1 / h[:-1], 1 / h[1:]
        Q[i + 1, i] = -1 / h[:-1] - 1 / h[1:]
        R[i[:-1], i[1:]] = R[i[1:], i[:-1]] = h[1:-1] / 6
    # sparse matrices and solves: dense BLAS / LAPACK calls on these small
    # arrays can take milliseconds each (threading overhead)
    Q, R = sparse.csc_matrix(Q), sparse.csc_matrix(R)
    B = Q.T @ sparse.diags(1 / w) @ Q  # Q' W^-1 Q: 5 bands (cyclic if periodic)
    # (R + λB) [γ | X] = [Q'y | R]: γ gives the residuals, tr(X) = tr(S) - (m - k)
    rhs = np.column_stack([Q.T @ y, R.toarray()])

    def score(log_lam):
        lam = span**3 * 10**log_lam
        X = splu(sparse.csc_matrix(R + lam * B)).solve(rhs)
        r = lam * (Q @ X[:, 0]) / w
        dof = m - k + np.trace(X[:, 1:])
        return np.mean(w * r * r) / (1 - dof / m) ** 2

    # λ / span**3 = m (bandwidth / span)**4: bandwidths from a tenth of a bin
    # to the whole span, 4 per decade, then refined around the best
    grid = np.arange(np.log10(m * (0.1 / m) ** 4), np.log10(m) + 0.01, 0.25)
    scores = [score(v) for v in grid]
    best = int(np.argmin(scores))
    bounds = grid[max(best - 1, 0)], grid[min(best + 1, len(grid) - 1)]
    xatol = {"xatol": 0.01}
    found = minimize_scalar(score, bounds=bounds, method="bounded", options=xatol)
    return float(span**3 * 10 ** (found.x if found.fun < scores[best] else grid[best]))


def _spline_fit(xs, ys, x_range, period, smoothing, ci, n_grid, seed) -> dict:
    """``fit="spline"`` of :func:`expression_trend`, on sorted ``xs``."""
    from scipy.interpolate import BSpline, make_smoothing_spline

    from .cellflow.utils.interpolate import fit_smoothing_spline

    lo, hi = x_range
    b = np.zeros(len(xs), dtype=np.int64)
    if hi > lo:
        b = ((xs - lo) * (_SPLINE_BINS / (hi - lo))).astype(np.int64)
        b = np.minimum(b, _SPLINE_BINS - 1)
    n = np.bincount(b, minlength=_SPLINE_BINS)
    filled = n > 0
    if filled.sum() < 5:
        raise ValueError(
            f"fit='spline' needs x in 5 or more of its {_SPLINE_BINS} bins, "
            f"got {filled.sum()} (too few distinct x values); use fit='loess'"
        )
    means = np.bincount(b, ys, _SPLINE_BINS) / np.maximum(n, 1)
    ss = np.bincount(b, (ys - means[b]) ** 2, _SPLINE_BINS)[filled]
    xb = (np.bincount(b, xs, _SPLINE_BINS) / np.maximum(n, 1))[filled]
    n, means = n[filled], means[filled]
    w = n / n.mean()
    periodic = period is not None
    lam = smoothing
    if lam is None:
        lam = _gcv_lam(xb, means, w, hi - lo, period)
    reps = 3
    if periodic:
        # copies of the cycle on each side out to 26 equivalent-kernel widths
        # (Silverman 1984: (lam / bins per unit x) ** 1/4), so the far ends'
        # pull on the middle copy, its mismatch at the wrap, is ~1e-8
        h = (lam * period / len(n)) ** 0.25
        # shortcut: at most 25 copies a side, periodic to ~1e-8 up to
        # lam ~ 100 * period**3 (stiffer: nearly flat anyway)
        reps = 2 * min(max(int(np.ceil(26 * h / period)), 1), 25) + 1

    # for a fixed λ the fit is linear in the bin means: fit each unit vector
    # once (a grid x bins matrix); the fit and every refit are products
    eye = np.eye(len(n))
    if "axis" in inspect.signature(make_smoothing_spline).parameters:  # n-D y
        unit = fit_smoothing_spline(xb, eye, x_range, w, lam, periodic, reps)
    else:  # older scipy: one column at a time
        fits = [
            fit_smoothing_spline(xb, e, x_range, w, lam, periodic, reps) for e in eye
        ]
        unit = BSpline(fits[0].t, np.stack([f.c for f in fits], axis=1), 3)
    grid = np.linspace(lo, hi, n_grid)
    # the periodic spline is whole on [first node, first node + period] only
    at_grid = unit(xb[0] + (grid - xb[0]) % period if periodic else grid)

    # parametric bootstrap: each bin mean + N(0, sem), refit with the same λ
    pooled = np.sqrt(ss.sum() / (n - 1).sum()) if (n > 1).any() else np.nan
    sem = np.sqrt(ss / np.maximum(n - 1, 1) / n)
    sem = np.where((n < 2) | (sem == 0), pooled / np.sqrt(n), sem)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((len(n), _SPLINE_BOOT)) * sem[:, None]
    fits = at_grid @ (means[:, None] + np.c_[np.zeros(len(n)), noise])  # no 1-D @
    band_lo, band_hi = np.percentile(fits[:, 1:], [50 * (1 - ci), 50 * (1 + ci)], 1)
    return {
        "x": grid.tolist(),
        "y": fits[:, 0].tolist(),
        "lo": band_lo.tolist(),
        "hi": band_hi.tolist(),
        "lam": float(lam),
    }


def expression_trend(
    adata: AnnData,
    gene: str,
    x_key: str,
    layer: str | None = None,
    mask=None,
    bins: int = 20,
    binning: str = "quantile",
    fit: str | None = None,
    frac: float = 0.3,
    ci: float = 0.95,
    n_grid: int = 100,
    expr_threshold: float = 0,
    smoothing: float | None = None,
    period: float | None = None,
    seed: int = 0,
) -> dict:
    """One gene's expression along a continuous obs column: bins and a fit.

    The numbers behind a plot of a gene along, e.g., pseudotime or
    ``total_counts``: per-bin summaries and, optionally, a LOESS or
    smoothing-spline curve with a confidence band, as compact summaries (no
    per-cell values). The gene is read as in :func:`group_summary` (sparse
    stays sparse; lazy AnnData supported).

    The fit (``fit="loess"``) is LOESS (Cleveland 1979, "Robust locally
    weighted regression and smoothing scatterplots", JASA 74:829-836),
    local linear, without the robustness iterations: at each of ``n_grid``
    evenly spaced x values, a weighted least-squares line through the
    ``ceil(frac * n)`` nearest cells, with tricube weights
    ``(1 - (|x_i - x0| / h)**3)**3`` (``h``: the distance to the farthest of
    them). It runs on the per-cell values and is deterministic. The band is
    the pointwise normal interval ``y ± z * se`` with
    ``se(x0) = sigma * sqrt(sum_i l_i(x0)**2)``, ``l_i`` the fit's weights
    on the cells. ``sigma**2`` is ``sum(r_i**2) / sum(1 - 2 l_ii +
    sum_j l_ij**2)`` over the residuals ``r_i`` of the fit at the cells
    (the unbiased estimate of Cleveland & Grosse 1991); above 500 cells, at
    500 cells evenly spaced in x order. The band reflects the noise around
    the curve, not the choice of ``frac``.

    Ties and few distinct x values: tricube weights are 0 at distance ``h``
    and beyond, so (1) if fewer than 2 distinct x values get a positive
    weight at a grid point (every neighbour tied at distance ``h``, or all
    the weighted cells at one x), ``h`` grows to the next distinct distance
    to a cell, taking all the cells within it rather than the ``k`` nearest,
    until 2 distinct x values have positive weight, so the local line is
    defined; (2) if x has a single distinct value, the fit is a local
    constant, the mean of all cells, with ``l_i = 1/n``, so the band uses the
    same ``sigma`` and ``l`` formulas (``sigma / sqrt(n)``). The same rules
    apply to the residuals that give ``sigma``.

    The fit ``fit="spline"`` is a cubic smoothing spline
    (``scipy.interpolate.make_smoothing_spline``, minimizing
    ``sum_i w_i (m_i - f(x_i))**2 + lam * integral f''(x)**2 dx``) fit to the
    means ``m_i`` of the cells in 100 equal-width bins over the x range
    (``_SPLINE_BINS``; separate from ``bins``), at each non-empty bin's mean
    x, weighted ``w_i = n_i / mean(n)``. ``smoothing`` is ``lam``, in x's
    units (it scales with x's range cubed); None: the λ minimizing the
    generalized cross-validation score of the bin means (Craven & Wahba
    1979), searched over ``lam / range**3`` on a log scale (sclab's own
    search: scipy's ``lam=None`` searches linearly over ``(0, n_bins)`` and
    can stop at a bound, a nearly flat or nearly interpolating fit). It
    needs 5 or more non-empty bins (else ValueError).
    The band is an approximate parametric bootstrap, seeded with ``seed``:
    200 refits with the same ``lam`` to the bin means plus N(0, sem) noise
    (sem: the bin's ``sd / sqrt(n)``; for a bin of one cell, or sd 0, the
    pooled within-bin sd ``/ sqrt(n)``), the pointwise ``ci`` percentile
    interval of the refits. It ignores the uncertainty of ``lam`` (GCV's
    choice) and the bias of the smoothing, so it is narrow where the curve
    bends sharply, and NaN if no bin has 2 cells.

    With ``period``, x is cyclic: every x is taken modulo ``period``, the
    range is ``[0, period)``, and the spline is periodic: fit to copies of
    the cycle side by side (``fit_smoothing_spline(..., periodic=True)``),
    as many as ``lam`` needs for the value and slope at 0 and ``period`` to
    match to about 1e-8 (up to ``lam`` ~ ``100 * period**3``). LOESS is not
    periodic.

    Parameters
    ----------
    adata : AnnData
        The data.
    gene : str
        A gene name (``adata.var_names``).
    x_key : str
        A numeric ``adata.obs`` column. Cells where it is NaN (or infinite)
        are left out and counted in ``n_dropped``.
    layer : str or None, optional
        The layer to summarize; None or ``"X"``: ``adata.X``. Default None.
    mask : None, str or array of bool, optional
        The cells to summarize, as in :func:`expression_by_group`.
    bins : int, optional
        Number of bins. Default 20.
    binning : {"quantile", "width"}, optional
        ``"quantile"``: edges at the quantiles of x (equal cell counts; edges
        that coincide, as with many tied x values, are merged, so there may
        be fewer bins); ``"width"``: equal widths from min to max. Bins are
        ``[left, right)``, the last one closed. With ``period``, the bins
        cover ``[0, period]``: width bins from 0 to ``period``; quantile
        bins at the quantiles of x modulo ``period``, the first edge moved
        to 0 and the last to ``period`` (no bin straddles the wrap).
        Default ``"quantile"``.
    fit : None, "loess" or "spline", optional
        Add a LOESS or smoothing-spline fit. Default None.
    frac : float, optional
        The LOESS span: the fraction of the cells in each local fit.
        Default 0.3.
    ci : float, optional
        Confidence level of the band. Default 0.95.
    n_grid : int, optional
        Number of x values the fit is evaluated at. Default 100.
    expr_threshold : float, optional
        A cell expresses the gene if its value is greater. Default 0.
    smoothing : float or None, optional
        The spline's ``lam`` (``fit="spline"`` only); larger: smoother.
        None: chosen by GCV. Default None.
    period : float or None, optional
        If set, x is cyclic with this period (e.g. 1 for a periodic
        pseudotime in ``[0, 1)``): bins and fit cover ``[0, period)``, the
        spline is periodic. Not with ``fit="loess"``. Default None.
    seed : int, optional
        Seed of the spline band's bootstrap. Default 0.

    Returns
    -------
    dict
        ``{"gene": str, "x_key": str, "n": int, "n_dropped": int,
        "bins": DataFrame, "fit": dict or None}``:

        - ``n`` — cells used; ``n_dropped`` — cells in ``mask`` left out
          for a NaN x.
        - ``bins`` — one row per non-empty bin, in x order, with float
          columns ``left``, ``right``, ``center`` (midpoint), ``n`` (int),
          ``mean``, ``sd`` (ddof 1; NaN for one cell), ``sem``, ``q1``,
          ``median``, ``q3`` (as ``numpy.quantile``) and ``pct_expressing``
          (percent of cells with value > ``expr_threshold``).
        - ``fit`` — None, or ``{"x", "y", "lo", "hi"}``: lists of
          ``n_grid`` floats, from the minimum to the maximum x (the band
          is NaN when fewer than 3 cells are used); with ``period``, from 0
          to ``period`` (both ends: the same point of the cycle). The
          spline's also has ``"lam"`` (float): the λ used, ``smoothing`` or
          GCV's choice.

    Raises
    ------
    KeyError
        If ``gene``, ``x_key``, ``layer`` or a stored ``mask`` id is not
        found.
    ValueError
        If ``x_key`` is not numeric, ``binning`` or ``fit`` is not one of the
        choices, ``mask`` is invalid, ``period`` is not positive or is given
        with ``fit="loess"``, or the spline has fewer than 5 non-empty bins.

    Examples
    --------
    >>> t = sclab.tools.expression_trend(adata, "MKI67", "pseudotime", fit="loess")
    >>> t["bins"][["center", "mean"]]
    >>> c = sclab.tools.expression_trend(adata, "PCNA", "pseudotime", fit="spline",
    ...                                  period=1)
    """
    if binning not in ("quantile", "width"):
        raise ValueError(f"binning must be 'quantile' or 'width', not {binning!r}")
    if fit not in (None, "loess", "spline"):
        raise ValueError(f"fit must be None, 'loess' or 'spline', not {fit!r}")
    if period is not None and not period > 0:
        raise ValueError(f"period must be None or > 0, not {period!r}")
    if period is not None and fit == "loess":
        raise ValueError("LOESS is not periodic; use fit='spline'")
    y = _gene_values(adata, gene, layer)
    column = adata.obs[x_key]
    if not pd.api.types.is_numeric_dtype(column) or pd.api.types.is_bool_dtype(
        column
    ):
        raise ValueError(f"x_key {x_key!r} must be numeric; got {column.dtype}")
    x = column.to_numpy(dtype=np.float64, na_value=np.nan)
    if period is not None:
        with np.errstate(invalid="ignore"):  # inf: NaN, dropped below
            x = np.mod(x, period)
        x[x >= period] = 0.0  # a tiny negative x rounds up to period
    keep = _cell_mask(adata, mask)
    finite = np.isfinite(x)
    n_dropped = int((keep & ~finite).sum())
    order = np.flatnonzero(keep & finite)
    order = order[np.argsort(x[order], kind="stable")]
    xs, ys = x[order], y[order]
    n = len(xs)

    columns = ["left", "right", "center", "n", "mean", "sd", "sem"]
    columns += ["q1", "median", "q3", "pct_expressing"]
    rows = []
    x_range = (0.0, float(period)) if period is not None else xs[[0, -1]] if n else None
    if n:
        if binning == "quantile":
            edges = np.unique(np.quantile(xs, np.linspace(0, 1, bins + 1)))
            if period is not None:  # the outer bins reach 0 and period
                edges = np.unique(np.r_[0.0, edges[1:-1], period])
        else:
            edges = np.linspace(*x_range, bins + 1)
        edges = edges if len(edges) > 1 else np.repeat(edges, 2)
        bounds = np.searchsorted(xs, edges[1:-1], side="left")  # xs is sorted
        for left, right, v in zip(edges[:-1], edges[1:], np.split(ys, bounds)):
            if not len(v):
                continue
            sd = v.std(ddof=1) if len(v) > 1 else np.nan
            q1, median, q3 = np.quantile(v, [0.25, 0.5, 0.75])
            rows.append(
                [left, right, (left + right) / 2, len(v), v.mean(), sd]
                + [sd / np.sqrt(len(v)), q1, median, q3]
                + [100 * np.mean(v > expr_threshold)]
            )
    table = pd.DataFrame(rows, columns=columns, dtype=np.float64)
    table["n"] = table["n"].astype(int)

    curve = None
    if fit == "loess" and n:
        k = int(min(n, max(2, np.ceil(frac * n))))
        grid = np.linspace(xs[0], xs[-1], n_grid)
        yhat, sum_l2, _ = _local_linear(xs, ys, grid, k)
        at = np.unique(np.linspace(0, n - 1, min(n, _SIGMA_CELLS)).round().astype(int))
        fitted, l2, lii = _local_linear(xs, ys, xs[at], k)
        dof = np.sum(1 - 2 * lii + l2)
        sigma = np.sqrt(np.sum((ys[at] - fitted) ** 2) / dof) if dof > 0 else np.nan
        half = NormalDist().inv_cdf((1 + ci) / 2) * sigma * np.sqrt(sum_l2)
        curve = {
            "x": grid.tolist(),
            "y": yhat.tolist(),
            "lo": (yhat - half).tolist(),
            "hi": (yhat + half).tolist(),
        }
    elif fit == "spline" and n:
        curve = _spline_fit(xs, ys, x_range, period, smoothing, ci, n_grid, seed)
    return {
        "gene": gene,
        "x_key": x_key,
        "n": n,
        "n_dropped": n_dropped,
        "bins": table,
        "fit": curve,
    }
