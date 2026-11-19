import json

import anndata
import numpy as np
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

    # no copy of X nor log1p(counts): only the counts and the data before scaling
    assert layer_keys(adata) == ["counts", "counts_normt_log1p"]
    assert x_name(adata) == "counts_normt_log1p_scale"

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
    sclab.preprocess.preprocess(adata, normalization_method="weighted")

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
    sclab.preprocess.preprocess(new, group_by=group_by)

    old = adata.copy()
    old.layers["counts_log1p"] = np.log1p(old.layers.get("counts", old.X))
    old.layers["counts_normt_log1p_scale"] = old.X.copy()
    sclab.preprocess.preprocess(old, group_by=group_by)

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
    sclab.preprocess.preprocess(adata)
    path = tmp_path / "a.h5ad"
    adata.write_h5ad(path)
    read = anndata.read_h5ad(path)
    assert x_name(read) == "counts_normt_log1p_scale"
    assert list(read.uns["sclab"]["citations"]) == list(adata.uns["sclab"]["citations"])


@pytest.mark.parametrize(
    "kwargs, scaled, unscaled",
    [
        ({}, True, "counts_normt_log1p"),
        ({"group_by": "quadrant"}, "quadrant", "counts_normt_log1p"),
        ({"scale": False}, False, "X"),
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
    sclab.preprocess.preprocess(adata)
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
