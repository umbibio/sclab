from typing import Sequence

import numpy as np
from anndata import AnnData
from numpy.typing import NDArray
from pandas.api.types import is_bool_dtype
from scipy.sparse import issparse

from ..._citations import cites
from ._pseudotime._timeseries import _call_single_peaks, _peak_trends


@cites()
def gene_peaks(
    adata: AnnData,
    time_key: str = "pseudotime",
    *,
    layer: str | None = None,
    gene_mask: str | None = None,
    genes: Sequence[str] | None = None,
    t_range: tuple[float, float] | None = None,
    periodic: bool | None = None,
    key_added: str | None = None,
    grid_size: int = 512,
    zero_weight: float = 0.2,
    roughness: float = 2,
    n_timesteps: int = 201,
    prominence: float = 0.05,
    width_range: tuple[float, float] = (0, 100),
    score_threshold: float = 2.5,
    progress: bool = False,
) -> None:
    """Find genes whose expression trend has a single peak along pseudotime.

    Each gene is divided by the 99th percentile of its values + 1, a smoothing
    B-spline is fitted over ``adata.obs[time_key]`` (cells with NaN time are
    left out of the fit) and evaluated on ``n_timesteps`` evenly spaced points
    of ``t_range``. On that curve, :func:`scipy.signal.find_peaks` finds the
    peaks with at least ``prominence``, a width within ``width_range`` and a
    height of at least 0; a peak counts when it is more than
    ``score_threshold`` times the curve's median. A gene with exactly one such
    peak is a single-peak gene. The numbers are those of the lab's
    ``find_single_peaks`` with the same settings.

    Every selected gene is densified (cells × genes, the matrix's dtype); on
    large data pass ``gene_mask`` or ``genes`` (e.g. the highly variable genes).

    Parameters
    ----------
    adata
        Annotated data matrix. Modified in place.
    time_key
        Column in ``adata.obs`` with the pseudotime.
    layer
        Layer in ``adata.layers`` to use. Uses ``adata.X`` when None.
    gene_mask
        Boolean column in ``adata.var``: only those genes are fitted.
    genes
        Gene names (``adata.var_names``) to fit. With ``gene_mask``, the genes
        in both.
    t_range
        Time range of the fit. Default: ``adata.uns[time_key]["t_range"]``,
        else the data range.
    periodic
        Whether time is periodic (then ``t_range[0]`` must be 0). Default:
        ``adata.uns[time_key]["periodic"]``, else False.
    key_added
        Prefix of the outputs. Default: ``f"{time_key}_peaks"``.
    grid_size
        Number of grid intervals the spline is fitted on.
    zero_weight
        Weight of zero values in the smoothing.
    roughness
        Smoothing penalty exponent (higher: rougher curves).
    n_timesteps
        Number of time points the curves are evaluated on.
    prominence
        Minimum peak prominence (on the normalized scale).
    width_range
        Minimum and maximum peak width, in grid steps (``find_peaks``'s
        ``width``).
    score_threshold
        Minimum ratio of the peak height to the curve's median.
    progress
        Show progress bars.

    Returns
    -------
    None
        With ``key = key_added``:

        **var columns** (NaN, or False, for genes not fitted; the peak columns
        are NaN for genes without exactly one peak):

        - ``{key}_time``, ``{key}_height``: the peak's time and height (on
          the normalized scale).
        - ``{key}_score``: log2 of the peak height over the curve's median.
        - ``{key}_trend_snr``: the variance of the trend at the cells over the
          variance of the data, divided by its maximum over the fitted genes
          (set for every fitted gene).
        - ``{key}_width``: the peak's width at half prominence, in time units
          (``scipy.signal.peak_widths`` on the grid; for periodic time on the
          curve repeated over three periods, so a peak near the ends is not
          cut short).
        - ``{key}_onset``, ``{key}_offset``: where the curve falls to half the
          peak height before and after the peak (linear interpolation on the
          grid). Periodic time wraps (within one period; an onset may then be
          later than the peak); otherwise NaN when the curve does not fall
          that low within ``t_range``.
        - ``{key}_single``: whether the gene has a single peak.

        **varm** ``{key}_trends``: the fitted curves on the grid, genes ×
        ``n_timesteps``, float32, NaN rows for genes not fitted.

        **uns** ``{key}``: ``grid`` (the time points), ``t_range``,
        ``periodic``, ``order_by_peak`` and ``order_by_onset`` (the names of
        the single-peak genes sorted by peak time and by onset; NaN onsets
        last) and ``params`` (the settings used). All JSON-serializable.
    """
    if gene_mask is not None:
        if gene_mask not in adata.var:
            raise KeyError(f"gene_mask {gene_mask!r} is not a column of adata.var")
        if not is_bool_dtype(adata.var[gene_mask]):
            raise TypeError(f"gene_mask {gene_mask!r} must be a boolean column")

    if t_range is None and "t_range" in adata.uns.get(time_key, {}):
        t_range = tuple(adata.uns[time_key]["t_range"])
    elif t_range is None:
        t_range = adata.obs[time_key].min(), adata.obs[time_key].max()
    t_range = (float(t_range[0]), float(t_range[1]))

    if periodic is None:
        periodic = adata.uns.get(time_key, {}).get("periodic", False)
    periodic = bool(periodic)

    selected = np.ones(adata.n_vars, dtype=bool)
    if gene_mask is not None:
        selected &= adata.var[gene_mask].to_numpy(dtype=bool)
    if genes is not None:
        genes = [str(g) for g in genes]
        missing = [g for g in genes if g not in adata.var_names]
        if missing:
            raise KeyError(f"genes not in adata.var_names: {missing[:10]}")
        selected &= adata.var_names.isin(genes)
    if not selected.any():
        raise ValueError("no genes selected")

    X = adata.X if layer is None else adata.layers[layer]
    if not selected.all():  # select first: densify only the selected genes
        X = X[:, selected]
    X = X.toarray() if issparse(X) else np.asarray(X)

    t = adata.obs[time_key].to_numpy(dtype=float)
    x, Y, snr = _peak_trends(
        X, t, t_range, grid_size, periodic, zero_weight, roughness, n_timesteps,
        progress,
    )
    del X
    result, peak_index = _call_single_peaks(
        x, Y, prominence, width_range, score_threshold, progress
    )

    from scipy.signal import peak_widths

    single = peak_index >= 0
    n_fit = Y.shape[1]
    width = np.full(n_fit, np.nan)
    onset = np.full(n_fit, np.nan)
    offset = np.full(n_fit, np.nan)
    dx = x[1] - x[0]
    n = len(x) - 1  # periodic: the last grid point is the first one again
    for i in np.flatnonzero(single):
        y, k = Y[:, i], peak_index[i]
        if periodic:  # the middle copy's peak: bases and crossings may wrap
            width[i] = peak_widths(np.tile(y[:n], 3), [k + n], rel_height=0.5)[0][0]
        else:
            width[i] = peak_widths(y, [k], rel_height=0.5)[0][0]
        width[i] *= dx
        onset[i], offset[i] = _half_height_crossings(x, y, k, periodic)

    key = f"{time_key}_peaks" if key_added is None else key_added

    def full(values, fill=np.nan):
        out = np.full(adata.n_vars, fill, dtype=np.asarray(values).dtype)
        out[selected] = values
        return out

    adata.var[f"{key}_time"] = full(result.times)
    adata.var[f"{key}_height"] = full(result.heights)
    adata.var[f"{key}_score"] = full(result.scores)
    adata.var[f"{key}_trend_snr"] = full(snr.astype(float))
    adata.var[f"{key}_width"] = full(width)
    adata.var[f"{key}_onset"] = full(onset)
    adata.var[f"{key}_offset"] = full(offset)
    adata.var[f"{key}_single"] = full(single, fill=False)

    trends = np.full((adata.n_vars, len(x)), np.nan, dtype=np.float32)
    trends[selected] = Y.T
    adata.varm[f"{key}_trends"] = trends

    names = adata.var_names[selected][single]
    by_peak = names[np.argsort(result.times[single], kind="stable")]
    by_onset = names[np.argsort(onset[single], kind="stable")]

    params = {
        "time_key": time_key,
        "layer": layer,
        "gene_mask": gene_mask,
        "genes": genes,
        "t_range": list(t_range),
        "periodic": periodic,
        "grid_size": int(grid_size),
        "zero_weight": float(zero_weight),
        "roughness": float(roughness),
        "n_timesteps": int(n_timesteps),
        "prominence": float(prominence),
        "width_range": [float(w) for w in width_range],
        "score_threshold": float(score_threshold),
    }
    adata.uns[key] = {
        "grid": x.tolist(),
        "t_range": list(t_range),
        "periodic": periodic,
        "order_by_peak": by_peak.tolist(),
        "order_by_onset": by_onset.tolist(),
        # h5ad cannot store None: unset settings are left out
        "params": {k: v for k, v in params.items() if v is not None},
    }


def _half_height_crossings(
    x: NDArray, y: NDArray, k: int, periodic: bool
) -> tuple[float, float]:
    """Times where ``y`` falls to half of ``y[k]`` before and after the peak at
    grid index ``k``, linearly interpolated; NaN where it does not (within one
    period each way when periodic, else within the grid)."""
    h = y[k] / 2
    if periodic:
        n = len(y) - 1  # the last grid point is the first one, a period later
        period = x[n] - x[0]
        y = np.tile(y[:n], 3)
        x = np.concatenate([x[:n] - period, x[:n], x[:n] + period])
        k = k + n
    below = np.flatnonzero(y <= h)
    left, right = below[below < k], below[below > k]
    if periodic:
        left, right = left[left >= k - n], right[right <= k + n]

    onset = offset = np.nan
    if left.size:
        i = left[-1]
        onset = x[i] + (h - y[i]) / (y[i + 1] - y[i]) * (x[i + 1] - x[i])
    if right.size:
        j = right[0]
        offset = x[j - 1] + (y[j - 1] - h) / (y[j - 1] - y[j]) * (x[j] - x[j - 1])
    if periodic:
        onset = x[n] + (onset - x[n]) % period
        offset = x[n] + (offset - x[n]) % period
    return float(onset), float(offset)
