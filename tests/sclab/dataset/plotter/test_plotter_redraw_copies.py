"""Redraws without deep copies of the cell ids, and the figure they draw."""

import copy

import numpy as np
import pandas as pd
import pytest

from sclab import SCLabDashboard
from sclab.dataset.plotter import _plotter

from ...test_utils import simple_loop_adata


def _gene_plot(dash, gene):
    adata, meta = dash.dataset.adata, dash.dataset.metadata
    values = np.asarray(adata[:, gene].X.sum(axis=1)).ravel()
    metadata = meta.join(pd.DataFrame({gene: values}, index=adata.obs_names))
    dash.broker.publish(
        "dplt_plot_figure_request",
        metadata=metadata,
        colorby=gene,
        color_continuous_scale="Viridis",
    )


def _redraws(dash):
    """The main redraws: (name, change) in order, each on the previous plot."""
    c, ds = dash.plotter.controls, dash.dataset
    gene = ds.adata.var_names[3]
    return [
        ("categorical color", lambda: setattr(c.color, "value", "quadrant")),
        ("numeric color", lambda: setattr(c.color, "value", "time")),
        ("numeric recolor", lambda: setattr(c.color, "value", "poisson")),
        ("marker size", lambda: setattr(c.marker_size, "value", 1.7)),
        ("size by", lambda: setattr(c.sizeby, "value", "poisson")),
        ("opacity", lambda: setattr(c.marker_opacity, "value", 0.6)),
        ("selection", lambda: setattr(ds, "selected_rows", ds.metadata.index[:60])),
        ("recolor selected", lambda: setattr(c.color, "value", "quadrant")),
        ("no selection", lambda: setattr(ds, "selected_rows", None)),
        # last: a new figure of a gene's plot draws its metadata, as it was
        ("gene", lambda: _gene_plot(dash, gene)),
        ("gene marker size", lambda: setattr(c.marker_size, "value", 2.0)),
        ("no color", lambda: setattr(c.color, "value", None)),
    ]


def _figure(plotter) -> dict:
    figure = plotter.g.to_dict()
    for trace in figure["data"]:
        trace.pop("uid")  # random
    return figure


def _figures(ndims: str, rebuild=False) -> dict:
    """The figure after each redraw; ``rebuild``: also drawn anew, all traces
    replaced, which must give the same figure."""
    dash = SCLabDashboard(simple_loop_adata(n_obs=300))
    dash.broker.coalescing = False
    p = dash.plotter
    p.max_3d_points = 250  # 3D: a subsample
    p.controls.data_key.value = "Y_array2" if ndims == "2D" else "Y_array4"
    p.controls.n_dimensions.value = ndims
    figures = {}
    for name, change in _redraws(dash):
        change()
        figures[name] = _figure(p)
        if rebuild:
            p._structure = None
            p.make_new_figure(**p._last_call)
            np.testing.assert_equal(_figure(p), figures[name], err_msg=name)
    assert not dash.broker.exceptions_log
    return figures


@pytest.mark.parametrize("ndims", ["2D", "3D"])
def test_redraws_in_place_draw_what_a_new_figure_draws(ndims):
    _figures(ndims, rebuild=True)


@pytest.mark.parametrize("ndims", ["2D", "3D"])
def test_redraws_draw_what_deep_copied_cell_ids_drew(ndims, monkeypatch):
    shared = _figures(ndims)
    monkeypatch.setattr(_plotter, "SharedArray", np.ndarray)  # the copied ids
    copied = _figures(ndims)
    assert shared.keys() == copied.keys()
    for name in shared:
        np.testing.assert_equal(shared[name], copied[name], err_msg=name)


def test_cell_ids_are_not_deep_copied():
    dash = SCLabDashboard(simple_loop_adata(n_obs=300))
    dash.plotter.controls.data_key.value = "Y_array2"
    dash.plotter.controls.color.value = "quadrant"
    for trace in dash.plotter.g.data:
        ids = trace.customdata
        assert ids.dtype == object and not ids.flags.writeable
        assert copy.deepcopy(ids) is ids
