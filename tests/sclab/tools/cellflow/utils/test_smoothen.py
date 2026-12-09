"""The sorted prefix-sum paths of smoothen.py against the per-window loop they
replace (copied below as it was)."""

import numpy as np
import pytest

from sclab.tools.cellflow.utils.smoothen import (
    choose_grid_size,
    count_data_in_intervals,
    smoothen_data,
)


def old_count_data_in_intervals(t, t_grid):
    t = t.reshape(-1, 1)
    return np.logical_and(t_grid[:-1] <= t, t <= t_grid[1:]).sum(axis=0)


def old_choose_grid_size(t, t_range):
    grid_size = 2**10
    for _ in range(10):
        t_grid = np.linspace(*t_range, grid_size + 1)
        if np.sum(old_count_data_in_intervals(t, t_grid) == 0) == 0:
            break
        grid_size //= 2
    else:
        raise ValueError("Could not find a suitable grid size")
    return grid_size


def old_smoothen_data(
    t, X, t_range=None, t_grid=None, fn=np.average, window_width=None,
    weights=None, zero_weight=1, periodic=False,
):  # fmt: skip
    if t_grid is None:
        t_grid = t
        is_grid = False
    else:
        is_grid = True
    if t_range is not None:
        tmin, tmax = t_range
    else:
        tmin, tmax = t_grid.min(), t_grid.max()
    tspan = tmax - tmin
    if window_width is None and not is_grid:
        window_width = tspan * 0.05
    elif window_width is None and is_grid:
        window_width = tspan / (t_grid.size - 1) * 2
    X_smooth = np.full((t_grid.size,) + X.shape[1:], np.nan)
    X = X.astype(float)
    eps = np.finfo(float).eps
    for i, m in enumerate(t_grid):
        low = m - window_width / 2
        hig = m + window_width / 2
        mask = (t >= low) & (t <= hig)
        if periodic:
            mask = (
                mask
                | (t >= low + tspan) & (t <= hig + tspan)
                | (t >= low - tspan) & (t <= hig - tspan)
            )
        if mask.sum() == 0:
            continue
        x = X[mask] + eps
        if fn == np.average and weights is not None:
            X_smooth[i] = np.average(x, axis=0, weights=weights[mask])
        elif fn == np.average and zero_weight == 1:
            X_smooth[i] = np.mean(x, axis=0)
        elif fn == np.average and zero_weight != 1:
            w = np.ones_like(x)
            w[x == eps] = zero_weight + eps
            X_smooth[i] = fn(x, axis=0, weights=w)
        else:
            X_smooth[i] = fn(x, axis=0)
    return X_smooth - eps


def _data(seed, n, ndim):
    """x on a 1/64 lattice (ties, values exactly on grid edges) plus uniform
    draws, with a gap (empty windows); y with many exact zeros."""
    rng = np.random.default_rng(seed)
    t = np.r_[rng.integers(0, 65, n // 2) / 64, rng.uniform(0, 1, n - n // 2)]
    t = t[(t < 0.40) | (t > 0.47)]
    rng.shuffle(t)
    shape = (t.size,) if ndim == 1 else (t.size, 3)
    X = rng.gamma(2, 3, shape) * (rng.random(shape) < 0.5)
    return t, X


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("ndim", [1, 2])
@pytest.mark.parametrize("window_width", [None, 1 / 64, 0.1, 0.3])
@pytest.mark.parametrize("zero_weight", [1, 0.5, 0, 2])
@pytest.mark.parametrize("fn", [np.average, np.mean])
@pytest.mark.parametrize("grid", [64, 128, None])
def test_smoothen_matches_loop(seed, periodic, ndim, window_width, zero_weight, fn, grid):
    t, X = _data(seed, 1500, ndim)
    t_grid = None if grid is None else np.linspace(0, 1, grid + 1)
    kw = dict(
        t_range=(0, 1), t_grid=t_grid, fn=fn, window_width=window_width,
        zero_weight=zero_weight, periodic=periodic,
    )  # fmt: skip
    old = old_smoothen_data(t, X, **kw)
    new = smoothen_data(t, X, quiet=True, **kw)
    assert new.shape == old.shape
    np.testing.assert_array_equal(np.isnan(new), np.isnan(old))
    if grid == 128 and window_width in (None, 1 / 64):
        assert np.isnan(old).any()  # the gap leaves empty windows
    np.testing.assert_allclose(new, old, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("periodic", [False, True])
def test_smoothen_overlapping_wrap_and_other_fns_use_loop(periodic):
    t, X = _data(2, 600, 2)
    kw = dict(t_range=(0, 1), t_grid=np.linspace(0, 1, 33), periodic=periodic)
    # windows wider than the period overlap their wrapped copies (a union)
    for extra in [dict(window_width=1.0), dict(window_width=1.5), dict(fn=np.median)]:
        old = old_smoothen_data(t, X, **kw, **extra)
        new = smoothen_data(t, X, **kw, **extra)
        np.testing.assert_allclose(new, old, rtol=1e-12, atol=1e-12)


def test_counts_and_grid_size_match_loop():
    for seed in range(3):
        t, _ = _data(seed, 2000, 1)
        for size in [4, 64, 128, 1024]:
            t_grid = np.linspace(0, 1, size + 1)
            np.testing.assert_array_equal(
                count_data_in_intervals(t, t_grid), old_count_data_in_intervals(t, t_grid)
            )
        assert choose_grid_size(t, (0, 1)) == old_choose_grid_size(t, (0, 1))
