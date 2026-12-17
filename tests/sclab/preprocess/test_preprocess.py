import json

import anndata
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy.sparse import issparse

import sclab.preprocess
from sclab.preprocess._scanpy_port import get_pp
from sclab.utils import layer_keys, unscaled_layer, x_name, x_scaled

from ..test_utils import simple_loop_adata
from .test_qc import _assert_identical, _counts_adata


@pytest.fixture
def adata():
    return simple_loop_adata()


def test_default_effects(adata: AnnData):
    sclab.preprocess.preprocess(adata)

    # not scaled by default (since 0.5.0.dev78): no layer but the counts
    assert layer_keys(adata) == ["counts"]
    assert x_name(adata) == "counts_normt_log1p"
    assert x_scaled(adata) is False

    assert "highly_variable" in adata.var
    assert "total_counts" in adata.obs
    assert "n_genes" in adata.obs
    assert "n_genes_by_counts" in adata.obs


def test_groupby(adata: AnnData):
    sclab.preprocess.preprocess(adata, group_by="quadrant")

    assert "highly_variable" in adata.var
    assert "highly_variable_I" in adata.var
    assert "highly_variable_II" in adata.var
    assert "highly_variable_III" in adata.var
    assert "highly_variable_IV" in adata.var


def test_mormw(adata: AnnData):
    sclab.preprocess.preprocess(adata, normalization_method="weighted", scale=True)

    assert layer_keys(adata) == ["counts", "counts_normw_log1p"]
    assert x_name(adata) == "counts_normw_log1p_scale"


@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_scale_per_group_integer_counts(adata: AnnData, dtype):
    adata.layers["counts"] = adata.X.astype(dtype)  # integer counts, no other step
    sclab.preprocess.preprocess(
        adata,
        group_by="quadrant",
        compute_hvg=False,
        normalization_method="none",
        log1p=False,
        scale=True,
    )

    assert x_name(adata) == "counts_scale" and layer_keys(adata) == ["counts"]
    scaled = adata.X
    scaled = scaled.toarray() if hasattr(scaled, "toarray") else scaled
    assert scaled.dtype.kind == "f"
    counts = adata.layers["counts"]
    counts = counts.toarray() if hasattr(counts, "toarray") else counts
    for idx in adata.obs.groupby("quadrant", observed=True).indices.values():
        block, raw = scaled[idx], counts[idx].astype(float)
        sd = raw.std(axis=0, ddof=1)
        keep = sd > 0
        # scale(zero_center=False) divides by the per-group std: not truncated
        np.testing.assert_allclose(block[:, keep], raw[:, keep] / sd[keep], rtol=1e-4)


def _dense(X):
    return X.toarray() if issparse(X) else np.asarray(X)


@pytest.mark.parametrize(
    "kwargs, unscaled",
    [
        ({}, "counts_normt_log1p"),
        ({"group_by": "quadrant"}, "counts_normt_log1p"),
        ({"regress_total_counts": True}, "counts_normt_log1p_regr"),
        ({"normalization_method": "weighted"}, "counts_normw_log1p"),
    ],
)
def test_unscaled_layer_only_with_scale(adata: AnnData, kwargs, unscaled):
    unscaled_run = adata.copy()
    sclab.preprocess.preprocess(unscaled_run, scale=False, **kwargs)
    assert layer_keys(unscaled_run) == ["counts"]  # X is not duplicated
    assert x_name(unscaled_run) == unscaled

    sclab.preprocess.preprocess(adata, scale=True, **kwargs)
    assert layer_keys(adata) == ["counts", unscaled]
    assert x_name(adata) == f"{unscaled}_scale"
    layer = adata.layers[unscaled]
    assert layer.dtype == np.float32
    assert issparse(layer) == issparse(unscaled_run.X)  # sparse unless regressed
    assert issparse(layer) or "regress_total_counts" in kwargs
    # the data before scaling: X of a run without scaling
    np.testing.assert_array_equal(_dense(layer), _dense(unscaled_run.X))


@pytest.mark.parametrize("group_by", [None, "quadrant"])
def test_old_style_layers_kept_and_results_unchanged(adata: AnnData, group_by):
    """A dataset preprocessed by older sclab has ``counts_log1p`` and a copy of
    X; preprocessing it again keeps them and gives the same results."""
    new = adata.copy()
    sclab.preprocess.preprocess(new, group_by=group_by, scale=True)

    old = adata.copy()
    old.layers["counts_log1p"] = np.log1p(old.layers.get("counts", old.X))
    old.layers["counts_normt_log1p_scale"] = old.X.copy()
    sclab.preprocess.preprocess(old, group_by=group_by, scale=True)

    assert layer_keys(old) == [
        "counts_log1p",
        "counts_normt_log1p_scale",
        "counts",
        "counts_normt_log1p",
    ]
    np.testing.assert_array_equal(_dense(old.X), _dense(new.X))
    hv = [c for c in new.var if c.startswith("highly_variable")]
    assert len(hv) > 1
    for column in hv:  # HVGs on the old layer and on log1p computed on the fly
        np.testing.assert_array_equal(old.var[column], new.var[column])


def test_x_name_survives_h5ad_round_trip(adata: AnnData, tmp_path):
    sclab.preprocess.preprocess(adata, scale=True)
    path = tmp_path / "a.h5ad"
    adata.write_h5ad(path)
    read = anndata.read_h5ad(path)
    assert x_name(read) == "counts_normt_log1p_scale"
    assert list(read.uns["sclab"]["citations"]) == list(adata.uns["sclab"]["citations"])


@pytest.mark.parametrize(
    "kwargs, scaled, unscaled",
    [
        ({"scale": True}, True, "counts_normt_log1p"),
        ({"group_by": "quadrant", "scale": True}, "quadrant", "counts_normt_log1p"),
        ({}, False, "X"),
    ],
)
def test_scaling_recorded_and_survives_h5ad_round_trip(
    adata: AnnData, tmp_path, kwargs, scaled, unscaled
):
    sclab.preprocess.preprocess(adata, **kwargs)
    assert x_scaled(adata) == scaled
    assert unscaled_layer(adata) == unscaled
    path = tmp_path / "a.h5ad"
    adata.write_h5ad(path)
    read = anndata.read_h5ad(path)
    assert x_scaled(read) == scaled and type(x_scaled(read)) is type(scaled)
    assert unscaled_layer(read) == unscaled


def _old_style(adata: AnnData, history: list | None) -> AnnData:
    """``adata`` as older sclab left it: no X record, no unscaled layer."""
    adata.uns["sclab"] = {} if history is None else {"history": json.dumps(history)}
    del adata.layers["counts_normt_log1p"]
    return adata


@pytest.mark.parametrize(
    "history, scaled",
    [
        (None, None),
        ([], None),
        (  # pre-0.5 entry, then a failed run that is ignored
            [
                {"step_description": "Preprocess", "params": {"scale": True}},
                {"step": "Preprocess", "params": {"scale": False}, "status": "failed"},
            ],
            True,
        ),
        (
            [
                {"step": "QC", "params": {}, "status": "success"},
                {
                    "step": "Preprocess",
                    "params": {"scale": True, "group_by": "quadrant"},
                    "status": "success",
                },
            ],
            "quadrant",
        ),
        ([{"step": "Preprocess", "params": {"scale": False}}], False),
        ([{"step": "Preprocess", "params": {}}], None),
    ],
)
def test_scaling_inferred_from_history_of_older_datasets(adata, history, scaled):
    sclab.preprocess.preprocess(adata, scale=True)
    old = _old_style(adata, history)
    assert x_scaled(old) == scaled
    assert unscaled_layer(old) == "X"  # no unscaled layer to use


# --- filters: one subset, same results as filtering adata at every step -------
def _reference_filters(adata, min_genes=5, min_cells=5, backend="native"):
    """sclab 0.4.3's preprocess up to the HVGs (then X cast to float32)."""
    pp = get_pp(backend)
    if "counts" not in adata.layers:
        adata.layers["counts"] = adata.X.copy()
    adata.X = adata.layers["counts"].copy()
    pp.calculate_qc_metrics(adata, percent_top=None, log1p=False, inplace=True)
    pp.filter_cells(adata, min_genes=min_genes)
    pp.filter_genes(adata, min_cells=min_cells)
    pp.calculate_qc_metrics(adata, percent_top=None, log1p=False, inplace=True)
    adata.X = adata.X.astype(np.float32)


@pytest.mark.parametrize("backend", ["native", "scanpy"])
@pytest.mark.parametrize("explicit_zeros", [False, True])
@pytest.mark.parametrize("counts_layer", [False, True])
@pytest.mark.parametrize("kwargs", [{}, dict(min_genes=0, min_cells=0)])
def test_filters_same_as_filtering_at_every_step(
    backend, explicit_zeros, counts_layer, kwargs
):
    if backend == "scanpy":
        pytest.importorskip("scanpy")
    got = _counts_adata(explicit_zeros, counts_layer)
    expected = _counts_adata(explicit_zeros, counts_layer)
    sclab.preprocess.preprocess(
        got,
        compute_hvg=False,
        normalization_method="none",
        log1p=False,
        scale=False,
        backend=backend,
        **kwargs,
    )
    got.uns.pop("sclab")
    _reference_filters(expected, backend=backend, **kwargs)
    _assert_identical(got, expected)


def test_nothing_filtered_keeps_the_counts_layer():
    adata = _counts_adata(counts_layer=True)
    counts, other = adata.layers["counts"], adata.layers["other"]
    sclab.preprocess.preprocess(adata, min_genes=0, min_cells=0)
    assert adata.layers["counts"] is counts and adata.layers["other"] is other


def _subset_input(matrix):
    adata = _counts_adata(explicit_zeros=matrix == "explicit_zeros")
    if matrix == "dense":
        adata.X = adata.X.toarray()
    elif matrix == "int":
        adata.X = adata.X.astype(np.int64)
    return adata


@pytest.mark.parametrize("backend", ["native", "scanpy"])
@pytest.mark.parametrize("matrix", ["sparse", "explicit_zeros", "dense", "int"])
@pytest.mark.parametrize("group_by", [None, "batch"])
@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        dict(normalization_method="weighted"),
        dict(normalization_method="none", log1p=False),
        dict(regress_total_counts=True, regress_n_genes=True),
        dict(hvg_methods="cell_ranger", n_top_genes=20),
    ],
)
def test_subset_hvg_keeps_the_values_of_a_full_run(backend, matrix, group_by, kwargs):
    """subset_hvg=True: the kept genes' X, layers and var are those of a run
    without it, bit for bit (normalization uses totals over all genes)."""
    if backend == "scanpy":
        pytest.importorskip("scanpy")
    kwargs = dict(group_by=group_by, backend=backend, **kwargs)
    full, sub = _subset_input(matrix), _subset_input(matrix)
    sclab.preprocess.preprocess(full, **kwargs)
    sclab.preprocess.preprocess(sub, subset_hvg=True, **kwargs)

    hvg = full.var["highly_variable"].to_numpy()
    assert 0 < hvg.sum() < full.n_vars
    assert list(sub.var_names) == list(full.var_names[hvg])
    assert sub.uns["sclab"]["subset_hvg"] == {
        "n_dropped": int((~hvg).sum()),
        "n_kept": int(hvg.sum()),
    }
    assert x_name(sub) == x_name(full) and x_scaled(sub) == x_scaled(full)
    pd.testing.assert_frame_equal(sub.obs, full.obs)
    pd.testing.assert_frame_equal(sub.var, full.var[hvg])
    assert layer_keys(sub) == layer_keys(full)
    pairs = [(full.X, sub.X)] + [
        (full.layers[k], sub.layers[k]) for k in layer_keys(full)
    ]
    for x, y in pairs:
        assert x.dtype == y.dtype and issparse(x) == issparse(y)
        np.testing.assert_array_equal(_dense(x)[:, hvg], _dense(y))


def test_subset_hvg_false_is_the_default(adata: AnnData):
    default, explicit = adata.copy(), adata.copy()
    sclab.preprocess.preprocess(default)
    sclab.preprocess.preprocess(explicit, subset_hvg=False)
    assert "subset_hvg" not in explicit.uns["sclab"]
    assert explicit.shape == default.shape
    for k in [None, *layer_keys(default)]:
        x = default.X if k is None else default.layers[k]
        y = explicit.X if k is None else explicit.layers[k]
        np.testing.assert_array_equal(_dense(x), _dense(y))


@pytest.mark.parametrize("kwargs", [dict(compute_hvg=False), dict(hvg_methods=())])
def test_subset_hvg_needs_hvg_methods(adata: AnnData, kwargs):
    before = adata.copy()
    with pytest.raises(ValueError, match="HVG method"):
        sclab.preprocess.preprocess(adata, subset_hvg=True, **kwargs)
    assert adata.shape == before.shape and layer_keys(adata) == layer_keys(before)
