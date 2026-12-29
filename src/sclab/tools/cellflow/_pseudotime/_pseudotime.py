import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from anndata import AnnData

from ...._citations import cites
from ....utils import check_raw_counts, layer_keys
from .._drawn_path import cells_mask
from ..pseudotime_tools import PseudotimeResult, _compute_pseudotime
from ..utils.density_nd import density_nd
from ..utils.interpolate import fit_smoothing_spline


@cites()
def pseudotime(
    adata: AnnData,
    use_rep: str,
    t_key: str,
    t_range: tuple[float, float],
    n_dims: int | None = None,
    min_snr: float = 0.25,
    periodic: bool = False,
    method: Literal["fourier", "splines"] = "splines",
    largest_harmonic: int = 5,
    roughness: float | None = None,
    key_added="pseudotime",
    cells=None,
) -> PseudotimeResult:
    """Compute pseudotime ordering for cells by fitting a curve through a low-dimensional embedding.

    Fits either a Fourier series or smoothing spline to a reduced-dimensional
    representation of the data, then projects each cell onto the nearest point
    along the fitted curve. The arc-length along that curve is used as the
    pseudotime coordinate, normalized to the range [0, 1].

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix. Must contain ``adata.obsm[use_rep]`` and
        ``adata.obs[t_key]``.
    use_rep : str
        Key in ``adata.obsm`` containing the low-dimensional embedding
        (e.g. ``"X_pca"``) used to fit the pseudotime curve.
    t_key : str
        Key in ``adata.obs`` that holds an initial continuous ordering of
        cells (e.g. a coarse time label or an existing pseudotime estimate)
        used to initialize the curve fit.
    t_range : tuple[float, float]
        ``(t_min, t_max)`` interval of ``t_key`` values to consider. Cells
        outside this range are excluded from fitting and their pseudotime is
        set to ``NaN``.
    n_dims : int, optional
        Maximum number of embedding dimensions (the first ones) to use for the
        curve fit. None (default): all of them if ``use_rep`` is a subset
        stored by :func:`sclab.tools.pca.select_pcs`
        (``adata.uns["pc_subsets"]``), else 10.
    min_snr : float, optional
        Minimum signal-to-noise ratio (relative to the dimension with the
        highest SNR) required to include a dimension in the fit. Dimensions
        below this threshold are discarded. Default is 0.25.
    periodic : bool, optional
        If ``True``, treat the trajectory as periodic (cyclic). Requires
        ``t_range[0] == 0.0`` and ``method="fourier"`` or
        ``method="splines"`` with periodic boundary conditions. Default is
        ``False``.
    method : {"splines", "fourier"}, optional
        Curve-fitting method. ``"splines"`` fits an N-D smoothing spline;
        ``"fourier"`` fits an N-D Fourier series (only valid when
        ``periodic=True``). Default is ``"splines"``.
    largest_harmonic : int, optional
        Highest harmonic to include when ``method="fourier"``. Ignored for
        ``method="splines"``. Default is 5.
    roughness : float or None, optional
        Smoothing-spline roughness (``method="splines"``): ``lam = 1 / grid_size
        / 10**roughness``, so higher values follow the data more closely.
        ``None`` means 1. Default is ``None``.
    key_added : str, optional
        Base key under which results are stored. Default is ``"pseudotime"``.
        The following entries are written to ``adata``:

        - ``adata.obs[key_added]`` -- arc-length pseudotime in [0, 1].
        - ``adata.obs[key_added + "_path_residue"]`` -- Euclidean distance
          from each cell to its nearest point on the fitted curve.
        - ``adata.obsm[key_added + "_path"]`` -- fitted curve coordinates
          evaluated at each cell's projected pseudotime.
        - ``adata.obsm[key_added + "_path_derivative"]`` -- first derivative
          of the fitted curve at each cell's projected pseudotime.
        - ``adata.uns[key_added]`` -- dictionary of run parameters and SNR
          values.
    cells : array-like of bool, optional
        The cells taking part (a mask of ``adata``'s cells), as Guided
        Pseudotime's cell subset: the others are left out of the fit, as
        cells outside ``t_range``, and get NaN in ``obs[key_added]`` and NaN
        rows in ``obsm[key_added + "_path"]`` and ``"_path_derivative"``.
        None (default): all.

    Returns
    -------
    PseudotimeResult
        A named tuple with the following fields:

        - ``pseudotime`` -- arc-length pseudotime values for cells within
          ``t_range``, normalized to [0, 1].
        - ``residues`` -- Euclidean residuals between each cell and its
          nearest curve point.
        - ``phi`` -- raw parameter values (in the original ``t_key`` units)
          of the nearest curve point for each cell.
        - ``F`` -- fitted curve object (``NDBSpline`` or ``NDFourier``)
          defined over the full embedding dimensionality.
        - ``SNR`` -- per-dimension signal-to-noise ratios, normalized so
          the maximum is 1.
        - ``snr_mask`` -- boolean mask indicating which dimensions passed
          the ``min_snr`` threshold.
        - ``t_mask`` -- boolean mask indicating which cells fall within
          ``t_range``.
        - ``fp_resolution`` -- floating-point resolution used during the
          final pseudotime refinement stage.

    Notes
    -----
    Results for cells outside ``t_range`` are stored as ``NaN`` in
    ``adata.obs``. The curve is fitted only on cells whose ``t_key`` value
    lies within ``[t_min, t_max]``.
    """
    X = adata.obsm[use_rep].copy().astype(float)
    if n_dims is None:  # as sclab.preprocess.neighbors(dims=None)
        n_dims = X.shape[1] if use_rep in adata.uns.get("pc_subsets", {}) else 10
    if n_dims < 1:
        raise ValueError(f"n_dims must be at least 1, got {n_dims}")
    X_path = np.zeros_like(X)
    X_path_derivative = np.zeros_like(X)
    X_path_derivative_norm = np.zeros((adata.n_obs,))

    t = adata.obs[t_key].values
    subset = cells_mask(adata, cells)
    if subset is not None:
        t = np.where(subset, t, np.nan)

    result = _compute_pseudotime(
        t, X, t_range, n_dims, min_snr, periodic, method, largest_harmonic, roughness
    )

    t_mask = result.t_mask
    pcs_mask = result.snr_mask
    mask = t_mask[:, None] * pcs_mask

    X_path[mask] = result.F[pcs_mask](result.phi).flatten()
    X_path_derivative[mask] = result.F[pcs_mask](result.phi, d=1).flatten()
    X_path_derivative_norm[t_mask] = np.linalg.norm(X_path_derivative[t_mask], axis=1)
    if subset is not None:  # not taking part: no place on the curve
        X_path[~subset] = X_path_derivative[~subset] = np.nan

    adata.obs[key_added] = np.nan
    adata.obs[key_added + "_path_residue"] = np.nan

    adata.obs.loc[t_mask, key_added] = result.pseudotime
    adata.obs.loc[t_mask, key_added + "_path_residue"] = result.residues
    # adata.obs[key_added + "_path_derivative_norm"] = X_path_derivative_norm
    adata.obsm[key_added + "_path"] = X_path
    adata.obsm[key_added + "_path_derivative"] = X_path_derivative
    adata.uns[key_added] = {
        "params": {
            "use_rep": use_rep,
            "t_key": t_key,
            "t_range": list(t_range),
            "min_snr": min_snr,
            "periodic": periodic,
            "method": method,
            "largest_harmonic": largest_harmonic,
            "roughness": roughness,
        },
        "snr": result.SNR.tolist(),
        "t_range": [0, 1],
        "periodic": periodic,
    }

    return result


def pseudotime_curve(adata: AnnData, key: str = "pseudotime") -> pd.DataFrame:
    """The curve :func:`pseudotime` fitted, as Guided Pseudotime's "Plot
    fitted pseudotime curve" draws it.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix, after :func:`pseudotime`.
    key : str, optional
        Its ``key_added``. Default ``"pseudotime"``.

    Returns
    -------
    pandas.DataFrame
        ``adata.obsm[key + "_path"]`` at the cells with a pseudotime, sorted
        by it (a line through the representation): the cells as index, the
        representation's columns (positions) as columns.
    """
    t = adata.obs[key].values
    t_mask = ~np.isnan(t)
    curve = pd.DataFrame(adata.obsm[f"{key}_path"], index=adata.obs_names)
    return curve.loc[t_mask].iloc[t[t_mask].argsort()]


LOG_COUNTS = "log1p_total_counts"  # the signal column of StartEstimate
LOW_CONFIDENCE = 0.6  # below: the drop is unclear (a drop < 2.5x the steepest rise)
FLIP_RATIO = 2.0  # a rise this many times steeper than any drop: reversed axis
N_BINS = 100  # the fit sees bin means: its cost and smoothing do not grow with cells
N_GRID = 2000  # where the slope is evaluated: the start's resolution


@dataclass
class StartEstimate:
    """The start of a periodic pseudotime that :func:`estimate_start` found.

    Attributes
    ----------
    offset, flip : float, bool
        The arguments of :func:`apply_start` that put the start at the drop.
    position : float
        The drop, on the pseudotime as :func:`pseudotime` computed it (the
        ``time_key`` of ``cells`` and ``curve``).
    confidence : float
        ``1 - steepest rise / steepest drop`` of the fitted curve after the
        flip, clipped to [0, 1]: 0 when no drop is steeper than the rises,
        towards 1 for a sudden drop after a slow rise. Below
        ``LOW_CONFIDENCE`` (0.6) the drop is unclear.
    cells : pandas.DataFrame
        The cells with a pseudotime (index): ``time_key`` (as computed) and
        ``"log1p_total_counts"``.
    curve : pandas.DataFrame
        The fitted curve at 201 positions from 0 to 1 (index ``time_key``),
        column ``"log1p_total_counts"``.
    """

    offset: float
    flip: bool
    position: float
    confidence: float
    cells: pd.DataFrame
    curve: pd.DataFrame

    @property
    def low_confidence(self) -> bool:
        """The drop is unclear (``confidence < LOW_CONFIDENCE``)."""
        return self.confidence < LOW_CONFIDENCE


def _start_record(adata: AnnData, time_key: str) -> dict | None:
    """The start :func:`apply_start` recorded for ``time_key``, or None."""
    uns = adata.uns.get(time_key)
    if not isinstance(uns, Mapping) or not isinstance(uns.get("params"), Mapping):
        return None
    return uns["params"].get("start")


def _computed_pseudotime(adata: AnnData, time_key: str) -> np.ndarray:
    """``obs[time_key]`` as :func:`pseudotime` computed it: the start that
    :func:`apply_start` recorded undone."""
    t = adata.obs[time_key].to_numpy(dtype=float)
    start = _start_record(adata, time_key)
    if not start or (not start["flip"] and not start["offset"]):
        return t  # also keeps an open path's 1.0
    sign = -1 if start["flip"] else 1  # applied: (sign * t - offset) % 1
    return (sign * (t + start["offset"])) % 1


def _total_counts(adata: AnnData, counts_key: str, layer: str | None) -> np.ndarray:
    if counts_key in adata.obs:
        return adata.obs[counts_key].to_numpy(dtype=float)
    if layer is None:
        layer = "counts" if "counts" in layer_keys(adata) else "X"
    if layer == "X":
        X = adata.X
        check_raw_counts(
            X, "X", f"Add obs[{counts_key!r}] or pass the raw counts layer."
        )
    else:
        X = adata.layers[layer]
    return np.asarray(X.sum(axis=1), dtype=float).ravel()


def estimate_start(
    adata: AnnData,
    time_key: str = "pseudotime",
    smoothing: float = 1e-4,
    counts_key: str = "total_counts",
    layer: str | None = None,
    cells=None,
) -> StartEstimate:
    """Find where a periodic (cell cycle) pseudotime should start: at division.

    A cell's total counts rise slowly through the cycle and drop suddenly at
    division. This fits ``log1p(total counts)`` against the pseudotime with a
    periodic smoothing spline and puts the start at its steepest drop. If
    the steepest rise is much steeper (``FLIP_RATIO``, 2x) than the steepest
    drop, the pseudotime runs backwards: the result flips it, and the start
    is at that rise. ``adata`` is not modified: pass ``offset`` and ``flip``
    to :func:`apply_start`.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix, after :func:`pseudotime` with
        ``periodic=True``.
    time_key : str, optional
        The pseudotime column of ``adata.obs``. A start that
        :func:`apply_start` set is undone first, so the result is always
        relative to the pseudotime as computed. Default ``"pseudotime"``.
    smoothing : float, optional
        The spline's smoothing (its ``lam``: the weight of the curvature
        penalty, on 100 bins of pseudotime). Larger: smoother, flatter
        drops. Default ``1e-4``.
    counts_key : str, optional
        The obs column of total counts per cell, used if present. Default
        ``"total_counts"``.
    layer : str or None, optional
        Otherwise, the raw counts layer to sum (``"X"``: ``adata.X``, which
        must hold raw counts). None: ``"counts"`` if present, else X.
    cells : array-like of bool, optional
        The cells taking part (a mask of ``adata``'s cells), as Guided
        Pseudotime's cell subset; None (default): all those with a
        pseudotime.

    Returns
    -------
    StartEstimate
        ``offset`` and ``flip`` (for :func:`apply_start`), ``position``
        (the drop on the computed pseudotime), ``confidence`` (see
        :class:`StartEstimate`), ``cells`` and ``curve`` (what Guided
        Pseudotime's start plot draws).

    Examples
    --------
    >>> start = estimate_start(adata, "pseudotime", smoothing=1e-4)
    >>> if not start.low_confidence:
    ...     apply_start(adata, "pseudotime", start.offset, start.flip)
    """
    t = _computed_pseudotime(adata, time_key)
    mask = ~np.isnan(t)
    if (subset := cells_mask(adata, cells)) is not None:
        mask &= subset
    t = t[mask] % 1
    y = np.log1p(_total_counts(adata, counts_key, layer)[mask])

    bins = np.minimum((t * N_BINS).astype(int), N_BINS - 1)
    n = np.bincount(bins, minlength=N_BINS)
    filled = n > 0
    x = (np.flatnonzero(filled) + 0.5) / N_BINS
    means = np.bincount(bins, y, minlength=N_BINS)[filled] / n[filled]
    weights = n[filled] / n[filled].mean()
    spline = fit_smoothing_spline(
        x, means, (0.0, 1.0), w=weights, lam=smoothing, periodic=True
    )

    grid = np.arange(N_GRID) / N_GRID
    slope = spline.derivative()(grid)
    drop, rise = -slope.min(), slope.max()
    # flipped (t -> -t), the steepest rise is the steepest drop: no refit needed
    flip = bool(rise > FLIP_RATIO * drop)
    if flip:
        drop, rise = rise, drop
    position = float(grid[slope.argmax() if flip else slope.argmin()])
    confidence = float(np.clip(1 - rise / drop, 0, 1)) if drop > 0 else 0.0

    cells = pd.DataFrame({time_key: t, LOG_COUNTS: y}, index=adata.obs_names[mask])
    x = np.linspace(0, 1, 201)
    curve = pd.DataFrame({LOG_COUNTS: spline(x)}, index=pd.Index(x, name=time_key))
    return StartEstimate(
        offset=(-position) % 1 if flip else position,
        flip=flip,
        position=position,
        confidence=confidence,
        cells=cells,
        curve=curve,
    )


def apply_start(
    adata: AnnData,
    time_key: str = "pseudotime",
    offset: float = 0.0,
    flip: bool = False,
    **record,
) -> None:
    """Set the start (and direction) of a periodic pseudotime, in place.

    ``obs[time_key]`` becomes ``((-t if flip else t) - offset) % 1``, where
    ``t`` is the pseudotime as :func:`pseudotime` computed it: a start set
    before is replaced, not added to. With ``flip``,
    ``obsm[time_key + "_path_derivative"]`` (if present) changes sign, as
    it follows the pseudotime's direction; ``obsm[time_key + "_path"]``
    (per cell) is unchanged, and :func:`pseudotime_curve` follows the new
    order. The start is recorded in ``uns[time_key]["params"]["start"]``
    (``{"offset", "flip"}`` and ``record``) when :func:`pseudotime` wrote
    ``uns[time_key]``.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix, after :func:`pseudotime` with
        ``periodic=True``.
    time_key : str, optional
        The pseudotime column of ``adata.obs``. Default ``"pseudotime"``.
    offset : float, optional
        Where the pseudotime starts, in [0, 1): on the computed pseudotime,
        or on the reversed one (``-t % 1``) if ``flip``. Default 0.0.
    flip : bool, optional
        Reverse the pseudotime's direction. Default False.
    **record
        More items of the recorded start, stored verbatim (Guided Pseudotime
        records its ``mode``, ``smoothing`` and ``confidence``).

    Returns
    -------
    None
        Modifies ``adata`` in place.

    Examples
    --------
    >>> start = estimate_start(adata, "pseudotime")
    >>> apply_start(adata, "pseudotime", start.offset, start.flip)
    >>> apply_start(adata, "pseudotime", 0.25, flip=False)  # replaces it
    """
    previous = _start_record(adata, time_key)
    t = _computed_pseudotime(adata, time_key)
    adata.obs[time_key] = ((-t if flip else t) - offset) % 1

    derivative = f"{time_key}_path_derivative"
    if derivative in adata.obsm and bool(flip) != bool(previous and previous["flip"]):
        adata.obsm[derivative] = -adata.obsm[derivative]

    uns = adata.uns.get(time_key)
    if isinstance(uns, Mapping) and isinstance(uns.get("params"), Mapping):
        # replaced, not modified: shallow copies of adata stay independent
        start = {**record, "offset": float(offset), "flip": bool(flip)}
        adata.uns[time_key] = {**uns, "params": {**uns["params"], "start": start}}


def estimate_periodic_pseudotime_start(
    adata: AnnData,
    time_key: str = "pseudotime",
    bandwidth: float = 1 / 64,
    show_plot: bool = False,
    nth_root: int = 1,
):
    """Re-align a periodic pseudotime so that its zero corresponds to a density minimum.

    For a periodic (cyclic) trajectory, the choice of where pseudotime "starts"
    (i.e. where 0 and 1 meet) is arbitrary. This function estimates a
    principled start point by locating a trough in the cell-density
    distribution along the pseudotime axis. Concretely it:

    1. Estimates the 1-D kernel-density of pseudotime values on the circle.
    2. Fits the reciprocal density (sparsity) with a periodic smoothing spline.
    3. Finds inflection points of that spline and selects the ``nth_root``-th
       one corresponding to a local maximum of the sparsity derivative, i.e. a
       region of rapidly increasing cell sparsity.
    4. Shifts the pseudotime axis so that this point maps to 0, wrapping values
       modulo 1.

    The direction of the pseudotime axis is also checked and flipped if
    necessary so that the sparsity is increasing (positive derivative) at the
    selected start point.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix. Must contain ``adata.obs[time_key]`` with
        periodic pseudotime values in [0, 1). Cells with ``NaN`` pseudotime
        are ignored.
    time_key : str, optional
        Key in ``adata.obs`` that holds the periodic pseudotime to be
        realigned. Modified in-place. Default is ``"pseudotime"``.
    bandwidth : float, optional
        Kernel bandwidth (as a fraction of the [0, 1] period) for the
        kernel-density estimate of the pseudotime distribution. Smaller
        values yield a finer-grained density estimate. Default is ``1/64``.
    show_plot : bool, optional
        If ``True``, display a diagnostic plot showing the pseudotime
        histogram, the KDE, the normalized sparsity, its derivative, and the
        selected start point. Default is ``False``.
    nth_root : int, optional
        Which inflection point (ranked by ascending sparsity-derivative
        height) to use as the start. ``1`` selects the inflection point with
        the smallest positive derivative, i.e. the gentlest transition out of
        the densest region. Default is ``1``.

    Returns
    -------
    None
        Modifies ``adata`` in-place. The realigned pseudotime values
        (shifted and wrapped to [0, 1)) are written back to
        ``adata.obs[time_key]``.

    Notes
    -----
    Deprecated: use :func:`estimate_start` and :func:`apply_start`.

    This function is intended for use after :func:`pseudotime` when
    ``periodic=True``. The implementation is experimental and has not yet
    been fully validated across all dataset types (see inline ``TODO``
    comment).
    """
    warnings.warn(
        "estimate_periodic_pseudotime_start is deprecated: use "
        "sclab.tools.cellflow.estimate_start and apply_start",
        DeprecationWarning,
        stacklevel=2,
    )
    # TODO: Test implementation
    pseudotime = adata.obs[time_key].values.copy()
    t_mask = ~np.isnan(pseudotime)
    for _ in range(2):
        rslt = density_nd(
            pseudotime[t_mask].reshape(-1, 1),
            bandwidth,
            max_grid_size=2**10 + 1,
            periodic=True,
            bounds=((0, 1),),
            normalize=True,
        )
        bspl = fit_smoothing_spline(
            rslt.grid[:, 0],
            1 / rslt.density,
            t_range=(0, 1),
            lam=1e-5,
            periodic=True,
        )
        x = np.linspace(0, 1, 10001)
        y = bspl.derivative(0)(x)
        yp = bspl.derivative(1)(x)
        ypp = bspl.derivative(2)(x)

        if yp[np.argmax(np.abs(yp))] < 0:
            break

        pseudotime = -pseudotime % 1
    else:
        print("Warning: could not check direction for the pseudotime")

    idx = np.argwhere(np.sign(ypp[:-1]) < np.sign(ypp[1:])).flatten()
    roots = (x[idx] + x[1:][idx]) / 2
    heights = yp[idx]

    roots = roots[heights.argsort()]
    heights = heights[heights.argsort()]

    max_peak_x = roots[nth_root - 1]

    if show_plot:
        import matplotlib.pyplot as plt

        plt.hist(
            pseudotime, bins=100, density=True, fill=False, linewidth=0.5, alpha=0.5
        )
        plt.plot(rslt.grid[:-1, 0], rslt.density[:-1], color="k")
        plt.plot(x, y / np.abs(y).max())
        plt.plot(x, yp / np.abs(yp).max())
        plt.axvline(max_peak_x, color="k", linestyle="--")
        plt.show()

    pseudotime = (pseudotime - max_peak_x) % 1
    adata.obs[time_key] = pseudotime
