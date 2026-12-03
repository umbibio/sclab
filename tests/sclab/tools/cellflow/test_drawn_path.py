"""The drawn path of Guided Pseudotime: smoothing, projection, automatic path."""

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from sclab.tools.cellflow import (
    _drawn_path,
    drawn_path,
    path_signal,
    pseudotime,
    pseudotime_curve,
)
from sclab.tools.cellflow._drawn_path import auto_path, project_path, smooth_path
from sclab.tools.cellflow.pseudotime_tools import normalized_snr

from ...test_utils import simple_loop_adata

CIRCLE = "M1,0L0.7,0.7L0,1L-0.7,0.7L-1,0L-0.7,-0.7L0,-1L0.7,-0.7L1,0"


def test_projection_by_chunks_equals_one_chunk(monkeypatch):
    adata = simple_loop_adata(n_obs=1000, n_vars=10)  # auto needs 1000 cells here
    for path in (CIRCLE, "auto"):
        whole = project_path(adata, path, "Y_array2")
        monkeypatch.setattr(_drawn_path, "_CHUNK_BYTES", 32 * 1025 * 7)  # 7 cells
        chunked = project_path(adata, path, "Y_array2")
        monkeypatch.undo()
        for a, b in zip(whole[:2], chunked[:2]):
            pd.testing.assert_series_equal(a, b, check_exact=True)
        assert whole[2] == chunked[2]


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


def test_auto_path_on_separate_clusters_says_to_draw_by_hand():
    rng = np.random.default_rng(0)
    centers = np.array([[0, 0], [10, 0], [0, 10], [10, 10]])
    Y = np.concatenate([c + rng.normal(size=(250, 2)) for c in centers])
    adata = AnnData(np.zeros((1000, 1)), obsm={"X_umap": Y})
    with pytest.raises(ValueError, match="could not find a path.*draw it by hand"):
        drawn_path(adata, "auto", "X_umap")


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
