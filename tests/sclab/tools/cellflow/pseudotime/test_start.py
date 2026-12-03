import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy.sparse import csr_matrix

from sclab.tools.cellflow import apply_start, estimate_start
from sclab.tools.cellflow._pseudotime._pseudotime import (
    LOG_COUNTS,
    LOW_CONFIDENCE,
    estimate_periodic_pseudotime_start,
)


def cycle(offset=0.0, reverse=False, n=3000, flat=False, seed=0) -> AnnData:
    """Cells through a cycle: counts double from division (phase 0) to the
    next, the pseudotime puts division at ``offset`` (running backwards if
    ``reverse``); half the cells without a pseudotime are not used."""
    rng = np.random.default_rng(seed)
    phase = rng.random(n)
    mean = 2000.0 if flat else 2000.0 * 2**phase
    counts = np.round(mean * rng.lognormal(0, 0.3, n))
    t = ((-phase if reverse else phase) + offset) % 1
    obs = pd.DataFrame({"pseudotime": t, "total_counts": counts})
    obs.index = obs.index.astype(str)
    adata = AnnData(obs=obs)
    adata.uns["pseudotime"] = {"params": {"periodic": True}, "periodic": True}
    adata.obsm["pseudotime_path_derivative"] = np.ones((n, 2))
    return adata


def circular_distance(a, b):
    d = abs(a - b) % 1
    return min(d, 1 - d)


@pytest.mark.parametrize("offset", [0.0, 0.13, 0.5, 0.91])
@pytest.mark.parametrize("reverse", [False, True])
def test_estimate_start_finds_the_division(offset, reverse):
    adata = cycle(offset, reverse)
    before = adata.obs.copy()
    start = estimate_start(adata)
    pd.testing.assert_frame_equal(adata.obs, before)  # not modified
    assert start.flip is reverse
    assert circular_distance(start.position, offset) < 0.02
    assert start.confidence >= LOW_CONFIDENCE and not start.low_confidence

    apply_start(adata, "pseudotime", start.offset, start.flip)
    t = adata.obs["pseudotime"].to_numpy()
    rng = np.random.default_rng(0)  # the phases cycle() drew
    truth = rng.random(adata.n_obs)
    error = np.abs(t - truth) % 1
    assert np.median(np.minimum(error, 1 - error)) < 0.02
    assert adata.uns["pseudotime"]["params"]["start"] == {
        "offset": start.offset,
        "flip": start.flip,
    }
    sign = -1 if reverse else 1
    np.testing.assert_array_equal(adata.obsm["pseudotime_path_derivative"], sign)


def test_estimate_start_on_flat_counts_has_low_confidence():
    start = estimate_start(cycle(flat=True))
    assert start.confidence < LOW_CONFIDENCE and start.low_confidence


def test_estimate_start_returns_the_plot_data():
    adata = cycle(0.3)
    adata.obs.loc[adata.obs_names[:10], "pseudotime"] = np.nan
    start = estimate_start(adata)
    assert list(start.cells.columns) == ["pseudotime", LOG_COUNTS]
    assert start.cells.index.equals(adata.obs_names[10:])
    np.testing.assert_allclose(
        start.cells[LOG_COUNTS], np.log1p(adata.obs["total_counts"][10:])
    )
    assert start.curve.index.name == "pseudotime" and len(start.curve) == 201
    assert start.curve.index[0] == 0 and start.curve.index[-1] == 1
    # the curve falls at the drop: from near its top to near its bottom
    i = int(round(start.position * 200))
    curve = start.curve[LOG_COUNTS].to_numpy()
    assert curve[i - 10] - curve[(i + 10) % 201] > 0.5 * (curve.max() - curve.min())


def test_apply_start_replaces_a_previous_start():
    adata = cycle(0.4, reverse=True)
    computed = adata.obs["pseudotime"].to_numpy().copy()
    apply_start(adata, "pseudotime", 0.25, flip=True)
    np.testing.assert_allclose(adata.obs["pseudotime"], (-computed - 0.25) % 1)
    first = estimate_start(adata)  # relative to the computed pseudotime
    apply_start(adata, "pseudotime", first.offset, first.flip)
    apply_start(adata, "pseudotime", first.offset, first.flip)  # idempotent
    fresh = cycle(0.4, reverse=True)
    second = estimate_start(fresh)
    assert (first.offset, first.flip) == (second.offset, second.flip)
    apply_start(fresh, "pseudotime", second.offset, second.flip)
    np.testing.assert_allclose(adata.obs["pseudotime"], fresh.obs["pseudotime"])
    np.testing.assert_array_equal(
        adata.obsm["pseudotime_path_derivative"],
        fresh.obsm["pseudotime_path_derivative"],
    )
    apply_start(adata, "pseudotime", 0.0, False)  # back to the computed one
    np.testing.assert_allclose(adata.obs["pseudotime"], computed % 1, atol=1e-12)
    np.testing.assert_array_equal(adata.obsm["pseudotime_path_derivative"], 1)


def test_apply_start_records_extra_items_verbatim():
    adata = cycle()
    apply_start(adata, "pseudotime", 0.25, mode="Manual", confidence=float("nan"))
    start = adata.uns["pseudotime"]["params"]["start"]
    np.testing.assert_equal(
        start, {"mode": "Manual", "confidence": np.nan, "offset": 0.25, "flip": False}
    )


def test_estimate_start_sums_the_counts_layer_or_raw_x():
    adata = cycle(0.6, n=2000)
    counts = adata.obs.pop("total_counts").to_numpy()
    X = csr_matrix(np.column_stack([counts - counts // 2, counts // 2]))
    expected = estimate_start(cycle(0.6, n=2000))
    in_layer = AnnData(X=csr_matrix(X.shape), obs=adata.obs, layers={"counts": X})
    for b in (in_layer, AnnData(X=X, obs=adata.obs)):
        b.uns["pseudotime"] = adata.uns["pseudotime"]
        start = estimate_start(b)
        assert (start.offset, start.flip) == (expected.offset, expected.flip)
    b = AnnData(X=X * 0.5, obs=adata.obs, uns=adata.uns)  # not counts
    with pytest.raises(ValueError, match="X does not look like raw counts"):
        estimate_start(b)


def test_estimate_periodic_pseudotime_start_is_deprecated():
    adata = cycle()
    with pytest.warns(DeprecationWarning, match="estimate_start"):
        estimate_periodic_pseudotime_start(adata)


def test_estimate_start_of_the_cells_taking_part():
    adata = cycle(0.3)
    cells = np.arange(adata.n_obs) % 3 > 0
    found = estimate_start(adata, cells=cells)
    alone = estimate_start(adata[cells].copy())
    assert (found.offset, found.flip, found.confidence) == (
        alone.offset,
        alone.flip,
        alone.confidence,
    )
    pd.testing.assert_frame_equal(found.cells, alone.cells)
