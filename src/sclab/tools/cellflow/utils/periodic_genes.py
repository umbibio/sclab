from typing import Literal

import numpy as np
import pandas as pd
from anndata import AnnData

from sclab._citations import cites
from sclab.preprocess._scanpy_port import get_pp
from sclab.tools.utils import aggregate_and_filter
from sclab.utils import check_raw_counts

MIN_CELLS_PER_BIN = 30
CURVE_GRID = 1000  # points per period where the full fitted curve's peak is sought


class TooFewCellsPerBinError(ValueError):
    """Too few cells per time bin: no bin has ``MIN_CELLS_PER_BIN`` cells, or
    the periodogram lost bins below it."""

    code = "too_few_cells_per_bin"


class TooFewBinsError(ValueError):
    """Too few surviving time bins for the cosinor's harmonics."""

    code = "too_few_bins"


class NotPeriodicError(ValueError):
    """The time is not periodic (``adata.uns[time_key]["periodic"]`` is False)."""

    code = "not_periodic"


@cites("scanpy")
def periodic_genes(
    adata: AnnData,
    time_key: str,
    *,
    method: Literal["cosinor", "periodogram"] = "cosinor",
    tmin: float | None = None,
    tmax: float | None = None,
    period: float | None = None,
    n: int = 10,
    layer: str = "counts",
    n_harmonics: int | None = None,
    alpha: float | None = None,
    min_pct_power_below: float | None = None,
):
    """
    Detect periodic genes from pseudobulked expression profiles along time.

    Cells are binned by ``time_key`` into ``n`` equally spaced bins covering
    ``[tmin, tmax)`` (wrapping around), pseudobulked, normalized and
    log-transformed. Requires raw counts: ``layer`` must hold non-negative
    integers (use ``layer="X"`` for ``adata.X``). Bins with fewer than 30
    cells are dropped.

    The time must be periodic: if ``adata.uns[time_key]["periodic"]`` is
    False, :class:`NotPeriodicError` is raised (a time without that record is
    taken as periodic).

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix. Modified in-place.
    time_key : str
        Column in ``adata.obs`` with the (pseudo)time of each cell.
    method : {"cosinor", "periodogram"}, optional
        ``"cosinor"`` (default) fits a harmonic regression per gene and tests
        it with an F-test (FDR-adjusted); it handles dropped bins.
        ``"periodogram"`` flags genes whose power spectrum is concentrated
        below ``1 / period``; it needs every bin, so dropped bins raise
        :class:`TooFewCellsPerBinError`.
    tmin, tmax : float, optional
        Time range. Defaults to ``adata.uns[time_key]["t_range"]`` if set,
        otherwise the data range rounded to 2 decimals.
    period : float, optional
        Period of the oscillation. Defaults to ``tmax - tmin``.
    n : int, optional
        Number of time bins. Default is 10.
    layer : str, optional
        Layer with raw counts, or ``"X"``. Default is ``"counts"``.
    n_harmonics : int, optional
        Cosinor only: number of harmonics. Default is 1.
    alpha : float, optional
        Cosinor only: adjusted p-value cutoff for ``var["periodic"]``.
        Default is 0.05.
    min_pct_power_below : float, optional
        Periodogram only: minimum fraction of power below ``1 / period`` for
        ``var["periodic"]``. Default is 0.75.

    Returns
    -------
    None
        Both methods set ``adata.var["periodic"]`` and
        ``adata.varm["profile"]`` and record in ``adata.uns["periodic_genes"]``
        the parameters used (``"params"``) and the bins (``"bins"``: lists
        ``edges`` (``n + 1`` floats; bin ``i`` is ``(edges[i], edges[i + 1]]``,
        times wrapped into ``[edges[0], edges[-1])``), ``labels`` (the
        ``varm["profile"]`` columns), ``n_cells`` (cells per bin),
        ``dropped`` (indices of the bins with fewer than ``min_cells`` cells,
        left out of the profiles) and ``min_cells``). Cosinor also adds
        ``cosinor_*`` columns to ``adata.var`` and ``varm["cosinor_fit"]`` /
        ``varm["harmonic_amplitudes"]``; the periodogram adds
        ``var["pct_power_below"]`` and ``varm["periodogram"]``.

        ``cosinor_amplitude``, ``cosinor_phase`` and ``cosinor_peak_time`` are
        those of the first harmonic; ``cosinor_curve_peak_time`` and
        ``cosinor_curve_peak_value`` are the time and value of the maximum of
        the full fitted curve (all harmonics, intercept included), sought on
        a grid of 1000 points per period (they agree with the first
        harmonic's within ``period / 1000`` when ``n_harmonics=1``).

    Raises
    ------
    NotPeriodicError
        The time is not periodic (``code="not_periodic"``).
    TooFewCellsPerBinError
        No bin has 30 cells, or (periodogram) a bin has fewer
        (``code="too_few_cells_per_bin"``).
    TooFewBinsError
        Cosinor: fewer than ``2 * n_harmonics + 2`` bins have 30 cells
        (``code="too_few_bins"``).

    All three subclass ``ValueError``; other invalid input raises a plain
    ``ValueError``.
    """
    if method == "cosinor":
        if min_pct_power_below is not None:
            raise ValueError("min_pct_power_below only applies to method='periodogram'")
        n_harmonics = 1 if n_harmonics is None else n_harmonics
        alpha = 0.05 if alpha is None else alpha
    elif method == "periodogram":
        if n_harmonics is not None or alpha is not None:
            raise ValueError("n_harmonics and alpha only apply to method='cosinor'")
        min_pct_power_below = (
            0.75 if min_pct_power_below is None else min_pct_power_below
        )
    else:
        raise ValueError(f"method must be 'cosinor' or 'periodogram', got {method!r}")

    stored = adata.uns.get(time_key, {})
    if "periodic" in stored and not stored["periodic"]:
        raise NotPeriodicError(
            f"{time_key!r} is not periodic (adata.uns[{time_key!r}]['periodic'] "
            "is False): periodic genes need a periodic time, e.g. a cell cycle "
            "pseudotime."
        )
    t_range = stored.get("t_range")
    if tmin is None:
        tmin = t_range[0] if t_range is not None else adata.obs[time_key].min().round(2)
    if tmax is None:
        tmax = t_range[1] if t_range is not None else adata.obs[time_key].max().round(2)
    if period is None:
        period = tmax - tmin

    if method == "cosinor":
        bins = _cosinor_genes(
            adata, time_key, tmin, tmax, n, period, n_harmonics, alpha, layer
        )
        method_params = {"n_harmonics": n_harmonics, "alpha": alpha}
    else:
        bins = _periodogram_genes(
            adata, time_key, tmin, tmax, period, n, min_pct_power_below, layer
        )
        method_params = {"min_pct_power_below": min_pct_power_below}

    adata.uns["periodic_genes"] = {
        "params": {
            "method": method,
            "time_key": time_key,
            "tmin": float(tmin),
            "tmax": float(tmax),
            "period": float(period),
            "n": n,
            "layer": layer,
            **method_params,
        },
        "bins": bins,
    }


def _periodogram_genes(
    adata: AnnData,
    time_key: str,
    tmin: float,
    tmax: float,
    period: float,
    n: int,
    min_pct_power_below: float,
    layer: str,
):
    """Periodogram method of :func:`periodic_genes` (needs equally spaced bins)."""
    profiles, bins = _binned_log_profiles(adata, time_key, tmin, tmax, n, layer)

    missing = [bins["labels"][i] for i in bins["dropped"]]
    if missing:
        raise TooFewCellsPerBinError(
            f"Bins {missing} have fewer than {MIN_CELLS_PER_BIN} cells and were "
            "dropped, but the periodogram requires equally spaced bins. "
            "Try a smaller `n`."
        )

    # true bin width: the labels are rounded
    dt = (bins["edges"][-1] - bins["edges"][0]) / n
    ps = power_spectrum_df(profiles, window="boxcar", detrend="constant", dt=dt)
    pp = pct_power_below(ps, 1 / period)

    adata.varm["profile"] = profiles.T
    adata.varm["periodogram"] = ps.T
    adata.var["pct_power_below"] = pp
    adata.var["periodic"] = pp > min_pct_power_below
    return bins


def _binned_log_profiles(
    adata: AnnData,
    time_key: str,
    tmin: float,
    tmax: float,
    n: int,
    layer: str,
) -> tuple[pd.DataFrame, dict]:
    """
    Pseudobulk cells into ``n`` circular time bins and log-normalize.

    Returns the profiles (surviving bins x genes, in bin order, indexed by
    bin-center label) and the bins record of ``uns["periodic_genes"]["bins"]``
    (JSON-safe lists: ``edges``, ``labels``, ``n_cells``, ``dropped``, and
    ``min_cells``).
    """
    if not tmax > tmin:
        raise ValueError(f"tmax ({tmax}) must be greater than tmin ({tmin}).")

    if layer == "X":
        X = adata.X
    elif layer in adata.layers:
        X = adata.layers[layer]
    else:
        raise ValueError(
            f"layer '{layer}' not found; pass layer='X' if adata.X holds raw counts"
        )

    check_raw_counts(
        X,
        name=f"layer '{layer}'",
        hint="Periodic gene detection needs raw counts, e.g. layer='counts'.",
    )

    period = tmax - tmin
    w = period / n
    edges = np.linspace(tmin - w / 2, tmax - w / 2, n + 1)
    all_labels = _bin_labels(edges[:-1] + w / 2)

    times = np.asarray(adata.obs[time_key].values, dtype=float)
    finite = np.isfinite(times)
    t = times[finite]
    t = tmin + (t - tmin) % period
    t = np.where(t >= tmax - w / 2, t - period, t)

    # right-closed bins (edges[i], edges[i + 1]]; clip guards float round-off
    bin_idx = np.clip(np.searchsorted(edges, t, side="left") - 1, 0, n - 1)

    counts = np.bincount(bin_idx, minlength=n)
    if not (counts >= MIN_CELLS_PER_BIN).any():
        raise TooFewCellsPerBinError(
            f"No time bin has at least {MIN_CELLS_PER_BIN} cells; "
            "try a smaller `n` or check `time_key`."
        )

    tmp_adata = AnnData(
        X[finite],
        obs=adata.obs.loc[finite, [time_key]].copy(),
        var=adata.var[[]].copy(),
    )
    tmp_adata.obs["timepoint"] = pd.Categorical(
        np.asarray(all_labels)[bin_idx], categories=all_labels
    )

    aggregated = aggregate_and_filter(
        tmp_adata,
        "timepoint",
        replicas_per_group=1,
        min_cells_per_group=MIN_CELLS_PER_BIN,
        make_stats=False,
        make_dummies=False,
    )
    get_pp("auto").normalize_total(aggregated, target_sum=1e4)
    log_cnts = np.log1p(aggregated.X)

    surviving = aggregated.obs["timepoint"].astype(str).tolist()
    profiles = pd.DataFrame(log_cnts, index=surviving, columns=aggregated.var_names)
    profiles = profiles.loc[[label for label in all_labels if label in surviving]]
    bins = {
        "edges": edges.tolist(),
        "labels": all_labels,
        "n_cells": counts.tolist(),
        "dropped": [i for i, label in enumerate(all_labels) if label not in surviving],
        "min_cells": MIN_CELLS_PER_BIN,
    }
    return profiles, bins


def _bin_labels(centers: np.ndarray) -> list[str]:
    """Bin-center labels: 2 decimals, or the fewest more that keep them unique
    (fine bins over a short range)."""
    for decimals in range(2, 17):
        labels = [f"{x:.{decimals}f}" for x in centers]
        if len(set(labels)) == len(labels):
            break
    return labels


def infer_dt_from_index(idx: pd.Index) -> float:
    # Works for numeric or datetime indexes
    if isinstance(idx, pd.DatetimeIndex):
        dt = np.median(np.diff(idx.as_unit("ns").asi8)) / 1e9  # seconds
    else:
        dt = float(np.median(np.diff(idx.values.astype(float))))
    return dt


def power_spectrum_df(
    X: pd.DataFrame,
    window: str = "boxcar",
    detrend: str = "constant",
    dt: float | None = None,
):
    from scipy.signal import get_window, periodogram

    # X: rows=timepoints, columns=variables
    Xd = X - X.mean()  # remove DC so percent computations are stable
    if dt is None:
        dt = infer_dt_from_index(X.index) if X.index.size > 1 else 1.0
    fs = 1.0 / dt
    win = get_window(window, X.shape[0], fftbins=True)

    # Build a tidy dataframe of periodograms for all columns
    out = {}
    for c in Xd.columns:
        f, Pxx = periodogram(
            Xd[c].values,
            fs=fs,
            window=win,
            detrend=detrend,
            scaling="spectrum",  # integrates to variance
            return_onesided=True,
        )
        out[c] = Pxx
    ps = pd.DataFrame(out, index=pd.Index(f, name="frequency"))
    return ps  # units: (data units)^2, integrates (sum * df) to variance per column


def pct_power_below(ps: pd.DataFrame, max_freq: float) -> pd.Series:
    # ps is spectrum from power_spectrum_df (one-sided, DC included but we demeaned)
    # Compute integrals via the rectangle rule: sum * df (df = freq spacing)
    if len(ps.index) < 2:
        return pd.Series({c: np.nan for c in ps.columns}, name="pct_power_at_low_freq")
    df = ps.index[1] - ps.index[0]
    # tolerance: the fundamental can land a rounding error above max_freq
    mask_low = ps.index <= max_freq * (1 + 1e-9)
    num: pd.Series = ps.loc[mask_low].sum() * df
    den: pd.Series = ps.sum() * df
    s = num / den
    s.name = "pct_power_at_low_freq"
    return s


def _cosinor_genes(
    adata: AnnData,
    time_key: str,
    tmin: float,
    tmax: float,
    n: int,
    period: float,
    n_harmonics: int,
    alpha: float,
    layer: str,
):
    """
    Cosinor method of :func:`periodic_genes`.

    Model per gene:
        y(t) = c + sum_{k=1..K} [ A_k cos(k*omega*t) + B_k sin(k*omega*t) ] + eps
    where omega = 2*pi / period and K = n_harmonics. Fits the surviving bin
    centers, so dropped bins are handled.
    """
    from scipy.stats import f as f_dist
    from scipy.stats import false_discovery_control

    profiles, bins = _binned_log_profiles(adata, time_key, tmin, tmax, n, layer)
    labels = list(profiles.index)

    # true bin centers (the labels are rounded); only surviving bins, so gaps are handled
    edges = np.asarray(bins["edges"])
    t = np.delete((edges[:-1] + edges[1:]) / 2, bins["dropped"])  # (n_bins,)
    Y = profiles.values  # (n_bins, n_genes)
    n_bins, n_genes = Y.shape

    # Design matrix: intercept + (cos, sin) per harmonic — shared across genes
    omega = 2 * np.pi / period
    cols = [np.ones(n_bins)]
    for k in range(1, n_harmonics + 1):
        cols.append(np.cos(k * omega * t))
        cols.append(np.sin(k * omega * t))
    Xd = np.column_stack(cols)  # (n_bins, 1 + 2K)

    # Vectorized OLS: one solve, all genes at once
    beta = np.linalg.solve(Xd.T @ Xd, Xd.T @ Y)  # (1 + 2K, n_genes)
    Y_hat = Xd @ beta  # (n_bins, n_genes)

    # Variance decomposition
    RSS = ((Y - Y_hat) ** 2).sum(axis=0)
    TSS = ((Y - Y.mean(axis=0)) ** 2).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        R2 = np.where(TSS > 0, 1.0 - RSS / TSS, 0.0)

    # F-test of the joint null "all harmonic coefficients = 0"
    df_num = 2 * n_harmonics
    df_den = n_bins - (1 + 2 * n_harmonics)
    if df_den <= 0:
        raise TooFewBinsError(
            f"Not enough bins (n={n_bins}) for {n_harmonics} harmonic(s); "
            f"need at least {2 * n_harmonics + 2}."
        )
    with np.errstate(divide="ignore", invalid="ignore"):
        F = (R2 / df_num) / ((1.0 - R2) / df_den)
        F = np.where(np.isfinite(F), F, 0.0)
    pvalue = f_dist.sf(F, df_num, df_den)
    padj = false_discovery_control(pvalue)

    # Fundamental harmonic: amplitude and acrophase
    A1, B1 = beta[1], beta[2]
    amplitude = np.hypot(A1, B1)
    phase = np.arctan2(B1, A1) % (2 * np.pi)  # peak phase in radians
    peak_time = ((phase / omega) - tmin) % period + tmin

    # Per-harmonic amplitudes (useful when n_harmonics > 1)
    harmonic_amps = np.empty((n_harmonics, n_genes))
    for k in range(n_harmonics):
        harmonic_amps[k] = np.hypot(beta[1 + 2 * k], beta[2 + 2 * k])

    # Store results
    adata.varm["profile"] = profiles.T
    adata.varm["cosinor_fit"] = pd.DataFrame(
        Y_hat, index=labels, columns=profiles.columns
    ).T
    adata.varm["harmonic_amplitudes"] = pd.DataFrame(
        harmonic_amps.T,
        index=profiles.columns,
        columns=[f"h{k + 1}" for k in range(n_harmonics)],
    )
    adata.var["cosinor_intercept"] = beta[0]
    adata.var["cosinor_amplitude"] = amplitude
    adata.var["cosinor_phase"] = phase
    adata.var["cosinor_peak_time"] = peak_time
    adata.var["cosinor_r_squared"] = R2
    adata.var["cosinor_pvalue"] = pvalue
    adata.var["cosinor_padj"] = padj
    adata.var["periodic"] = padj <= alpha
    curve_peak_time, curve_peak_value = _curve_peak(beta, omega, tmin, period)
    adata.var["cosinor_curve_peak_time"] = curve_peak_time
    adata.var["cosinor_curve_peak_value"] = curve_peak_value
    return bins


def _curve_peak(
    beta: np.ndarray, omega: float, tmin: float, period: float, chunk: int = 2048
) -> tuple[np.ndarray, np.ndarray]:
    """Time and value of the maximum of each gene's fitted curve (intercept +
    all harmonics, coefficients ``beta``: (1 + 2K, n_genes)) on a grid of
    ``CURVE_GRID`` points over ``[tmin, tmin + period)``. Genes in chunks, so
    the grid x genes block stays small."""
    t = tmin + period * np.arange(CURVE_GRID) / CURVE_GRID
    k = np.arange(1, (beta.shape[0] - 1) // 2 + 1)
    phase = np.outer(t, k) * omega  # (grid, K)
    basis = np.empty((t.size, 2 * k.size))
    basis[:, 0::2], basis[:, 1::2] = np.cos(phase), np.sin(phase)  # beta's order
    n_genes = beta.shape[1]
    peak_time, peak_value = np.empty(n_genes), np.empty(n_genes)
    for s in range(0, n_genes, chunk):
        y = basis @ beta[1:, s : s + chunk]
        i = y.argmax(axis=0)
        peak_time[s : s + chunk] = t[i]
        peak_value[s : s + chunk] = y[i, np.arange(i.size)] + beta[0, s : s + chunk]
    return peak_time, peak_value
