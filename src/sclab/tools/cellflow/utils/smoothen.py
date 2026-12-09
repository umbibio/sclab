import logging
from typing import Callable

import numpy as np
from numpy import bool_, floating, integer
from numpy.typing import NDArray
from tqdm.auto import tqdm

logger = logging.getLogger(__name__)
PIX2 = 2 * np.pi


def count_empty_intervals(t: NDArray[floating], t_grid: NDArray[floating]) -> int:
    n_data_in_intervals = count_data_in_intervals(t, t_grid)
    empty_intervals_count = np.sum(n_data_in_intervals == 0)
    return empty_intervals_count


def count_data_in_intervals(
    t: NDArray[floating], t_grid: NDArray[floating]
) -> NDArray[integer]:
    return _count_sorted(np.sort(t, axis=None), t_grid)


def _count_sorted(ts: NDArray[floating], t_grid: NDArray[floating]) -> NDArray[integer]:
    # interval j holds t_grid[j] <= t <= t_grid[j + 1] (both ends closed); ts sorted
    n = np.searchsorted(ts, t_grid[1:], "right")
    return np.maximum(n - np.searchsorted(ts, t_grid[:-1], "left"), 0)


def choose_grid_size(t: NDArray[floating], t_range: tuple[float, float]) -> int:
    ts = np.sort(t, axis=None)
    grid_size = 2**10
    for _ in range(10):
        t_grid: NDArray[floating] = np.linspace(*t_range, grid_size + 1)
        empty_intervals = np.sum(_count_sorted(ts, t_grid) == 0)
        if empty_intervals == 0:
            break
        grid_size //= 2
    else:
        raise ValueError("Could not find a suitable grid size")

    return grid_size


def _window_means(
    t: NDArray[floating],
    X: NDArray[floating],
    windows: list[tuple[NDArray[floating], NDArray[floating]]],
    zero_weight: float,
) -> NDArray[floating]:
    """smoothen_data's loop for np.average / np.mean without weights, on the
    cells sorted by t. Each window is the union of the disjoint closed intervals
    [lo, hi] in ``windows``; zero values (the loop's x == eps) weigh
    ``zero_weight``. Empty windows are NaN."""
    eps = np.finfo(float).eps
    o = np.argsort(t)
    ts = t[o]
    # a zero row at n: reduceat's indices must be < its length
    m = int(np.prod(X.shape[1:]))
    Y = np.zeros((t.size + 1, m))
    Y[:-1] = X.reshape(t.size, m)[o]
    z = Y + eps == eps if zero_weight != 1 else None
    if z is not None:
        Y[z] = 0

    S, N, Nz = 0, 0, 0
    for lo, hi in windows:
        i0 = np.searchsorted(ts, lo, "left")
        i1 = np.maximum(np.searchsorted(ts, hi, "right"), i0)
        n = i1 - i0
        # each window summed on its own: a difference of prefix sums (cumsum)
        # loses the digits of windows small next to the running sum. Even
        # entries are the windows [i0, i1); reduceat gives Y[i0] for an empty one
        idx = np.c_[i0, i1].ravel()
        S = S + np.add.reduceat(Y, idx, axis=0)[::2] * (n > 0)[:, None]
        N = N + n
        if z is not None:
            nz = np.add.reduceat(z, idx, axis=0, dtype=np.intp)[::2]
            Nz = Nz + nz * (n > 0)[:, None]

    # loop: sum(w * (X + eps)) / sum(w) - eps == sum over non-zeros of X / sum(w)
    W = (N[:, None] - Nz) + Nz * zero_weight
    with np.errstate(invalid="ignore", divide="ignore"):
        out = S / W
    out[N == 0] = np.nan
    return out.reshape(N.shape + X.shape[1:])


def smoothen_data(
    t: NDArray[floating],
    X: NDArray[floating],
    t_range: tuple[float, float] | None = None,
    t_grid: NDArray[floating] | None = None,
    fn: Callable[[NDArray[floating]], NDArray[floating]] = np.average,
    window_width: float | None = None,
    weights: NDArray[floating] | None = None,
    zero_weight: float = 1,
    periodic: bool = False,
    quiet: bool = False,
    progress: bool = False,
) -> NDArray[floating]:
    if t_grid is None:
        # no grid provided. We will have one output point for each input point
        t_grid = t
        is_grid = False
    else:
        # grid is provided
        is_grid = True
        empty_intervals = count_empty_intervals(t, t_grid)
        if empty_intervals > 0 and not quiet:
            logger.warning(f"Provided grid has {empty_intervals} empty intervals")

    if t_range is not None:
        # we used a specific t values range
        tmin, tmax = t_range
    else:
        tmin, tmax = t_grid.min(), t_grid.max()

    # full time window size
    tspan = tmax - tmin

    if window_width is None and not is_grid:
        window_width = tspan * 0.05
    elif window_width is None and is_grid:
        window_width = tspan / (t_grid.size - 1) * 2

    X = X.astype(float)
    eps = np.finfo(float).eps

    if weights is None and fn in (np.average, np.mean) and np.isfinite(X).all():
        low = t_grid - window_width / 2
        hig = t_grid + window_width / 2
        windows = [(low, hig)]
        if periodic:
            windows += [(low + tspan, hig + tspan), (low - tspan, hig - tspan)]
        # the loop takes the union of the wrapped windows: sums need them disjoint
        disjoint = not periodic or bool(
            np.all(hig - tspan < low)
            and np.all(hig < low + tspan)
            and np.all(hig - tspan < low + tspan)
        )
        if disjoint and not np.isnan(t).any():
            wz = zero_weight + eps if fn is np.average and zero_weight != 1 else 1
            return _window_means(np.asarray(t), X, windows, wz)

    # initialize the output matrix with NaNs
    X_smooth: NDArray[floating] = np.full((t_grid.size,) + X.shape[1:], np.nan)

    generator = enumerate(t_grid)
    if progress:
        generator = tqdm(
            generator,
            total=t_grid.size,
            bar_format="{desc} {percentage:3.0f}%|{bar}|",
            desc="Smoothing data",
        )

    for i, m in generator:
        low = m - window_width / 2
        hig = m + window_width / 2

        mask: NDArray[bool_] = (t >= low) & (t <= hig)
        if periodic:
            # include points beyond the periodic boundaries
            mask = (
                mask
                | (t >= low + tspan) & (t <= hig + tspan)
                | (t >= low - tspan) & (t <= hig - tspan)
            )

        if mask.sum() == 0:
            continue

        x = X[mask] + eps
        if fn == np.average and weights is not None:
            w = weights[mask]
            X_smooth[i] = np.average(x, axis=0, weights=w)

        elif fn == np.average and zero_weight == 1:
            X_smooth[i] = np.mean(x, axis=0)

        elif fn == np.average and zero_weight != 1:
            w = np.ones_like(x)
            w[x == eps] = zero_weight + eps
            X_smooth[i] = fn(x, axis=0, weights=w)

        else:
            X_smooth[i] = fn(x, axis=0)

    return X_smooth - eps
