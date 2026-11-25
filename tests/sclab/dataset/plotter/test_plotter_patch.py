"""Patched redraws, the cell index map, and 3D subsampling/chunking."""

import contextlib
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from sclab import SCLabDashboard
from sclab.dataset.plotter import _plotter

from ...test_utils import simple_loop_adata


def _has_pyarrow() -> bool:
    try:
        import pyarrow  # noqa: F401
    except ImportError:  # absent, or built for another numpy
        return False
    return True


@pytest.fixture
def dash() -> SCLabDashboard:
    d = SCLabDashboard(simple_loop_adata(n_obs=300))
    d.plotter.controls.data_key.value = "Y_array2"
    return d


@pytest.fixture
def sent(dash) -> Counter:
    """Messages to the frontend: add/delete traces, and the restyled properties."""
    g, counts = dash.plotter.g, Counter()
    add, delete, update = (
        g._send_addTraces_msg,
        g._send_deleteTraces_msg,
        g._send_update_msg,
    )

    def on_add(*args):
        counts["add"] += 1
        return add(*args)

    def on_delete(*args):
        counts["delete"] += 1
        return delete(*args)

    def on_update(*args, **kwargs):
        counts.update(f"restyle {k}" for k in kwargs.get("restyle_data", {}))
        return update(*args, **kwargs)

    g._send_addTraces_msg = on_add
    g._send_deleteTraces_msg = on_delete
    g._send_update_msg = on_update
    return counts


def cells(plotter) -> list:
    return [
        list(plotter._rows[rows]) for rows in plotter._trace_rows if rows is not None
    ]


def test_index_map_and_hover_ids(dash):
    p = dash.plotter
    p.controls.color.value = "quadrant"
    shown = [c for trace in cells(p) for c in trace]
    assert sorted(shown) == sorted(dash.dataset.adata.obs_names)
    for trace, rows in zip(p.g.data, p._trace_rows):
        assert trace.hovertext is None
        assert list(trace.customdata) == list(p._rows[rows])
        assert trace.hovertemplate.startswith("<b>%{customdata}</b>")
        assert np.asarray(trace.x).dtype == np.float32


def test_hover_keeps_the_cell_id_after_size_by(dash):
    p = dash.plotter
    p.controls.color.value = "quadrant"
    for trace in p.g.data:  # plotly.js echoes the trace defaults: hovertext ''
        trace._prop_defaults["hovertext"] = ""
    assert all(t.hovertext == "" for t in p.g.data)

    for sizeby in ["poisson", None]:
        p.controls.sizeby.value = sizeby
        for trace, rows in zip(p.g.data, p._trace_rows):
            assert trace.hovertemplate.startswith("<b>%{customdata}</b>")
            assert list(trace.customdata) == list(p._rows[rows])
    p.controls.enable_hover_info.value = False
    p.controls.enable_hover_info.value = True
    assert all(t.hovertemplate.startswith("<b>%{customdata}</b>") for t in p.g.data)

    # custom (px) figures name their cells by hovertext, an array
    import plotly.express as px

    md = dash.dataset.metadata
    fig = px.scatter(md, x="time", y="poisson", hover_name=md.index)
    dash.broker.publish("dplt_plot_figure_request", figure=fig)
    p.controls.sizeby.value = "poisson"
    (trace,) = p.g.data
    assert trace.hovertemplate.startswith("<b>%{hovertext}</b>")
    assert list(trace.hovertext) == list(md.index)
    assert not dash.broker.exceptions_log


@pytest.mark.parametrize("color", [None, "time", "poisson"])
def test_gene_hover_labels_show_their_own_values(dash, color):
    p = dash.plotter
    p.controls.color.value = color
    p.controls.sizeby.value = "poisson"
    gene = np.arange(300.0)
    metadata = dash.dataset.metadata.assign(gene5=gene)
    dash.broker.publish("dplt_plot_figure_request", metadata=metadata, colorby="gene5")

    def check():
        for trace, rows in zip(p.g.data, p._trace_rows):
            head, extra = trace.hovertemplate.split("<extra>")
            assert head == (
                "<b>%{customdata}</b><br>"
                "gene5 = %{marker.color}<br>poisson = %{marker.size}"
            )
            assert "gene5" not in extra and "poisson" not in extra
            cells = p._rows[rows]
            assert list(trace.customdata) == list(cells)
            np.testing.assert_allclose(trace.marker.color, metadata.loc[cells, "gene5"])
            np.testing.assert_allclose(
                trace.marker.size, metadata.loc[cells, "poisson"], rtol=1e-6
            )

    check()
    p.controls.sizeby.value = None
    p.controls.sizeby.value = "poisson"  # a Size by change keeps the gene's labels
    check()
    p.controls.enable_hover_info.value = False
    p.controls.enable_hover_info.value = True
    check()
    assert not dash.broker.exceptions_log


@pytest.mark.parametrize("ndims", ["1D", "2D"])
def test_missing_categories_are_drawn_as_na(dash, ndims):
    p = dash.plotter
    p.controls.n_dimensions.value = ndims
    missing = dash.dataset.metadata["quadrant"].isna()
    assert missing.sum() == 150
    # pandas 3's str dtype (pandas 2: future.infer_string, needs pyarrow) keeps NaN
    # in astype(str)
    infer_string = (
        contextlib.nullcontext()
        if int(pd.__version__.split(".")[0]) >= 3
        or not _has_pyarrow()
        else pd.option_context("future.infer_string", True)
    )
    with infer_string:
        p.controls.color.value = "quadrant"
    (na,) = [t for t in p.g.data if t.name == "NA"]
    if ndims == "2D":
        shown = [c for trace in cells(p) for c in trace]
        assert sorted(shown) == sorted(dash.dataset.adata.obs_names)
        assert sorted(na.customdata) == sorted(missing.index[missing])
    else:  # histogram bars: the NA trace counts the missing cells
        assert len(na.x) == 150


def test_selected_points_from_trace_selections(dash):
    p = dash.plotter
    p.controls.color.value = "quadrant"
    first, second = p.g.data[0], p.g.data[1]
    first.selectedpoints, second.selectedpoints = [0, 2], [1]
    expected = {cells(p)[0][0], cells(p)[0][2], cells(p)[1][1]}
    assert set(p.selected_points) == expected


def test_point_click_grows_the_marker(dash):
    p = dash.plotter
    name = cells(p)[0][5]
    dash.broker.publish("dplt_point_click", row_name=name, device_state=None)
    sizes = np.asarray(p.g.data[0].marker.size)
    assert sizes.shape == (len(cells(p)[0]),)
    assert sizes[5] == 3.0  # area: 3 times the others'
    assert (np.delete(sizes, 5) == 1.0).all()
    dash.broker.publish("dplt_point_click", row_name=name, device_state=None)
    assert (np.asarray(p.g.data[0].marker.size) == 1.0).all()  # toggled back
    assert not dash.broker.exceptions_log


def test_marker_size_is_scalar_without_size_by_or_selection(dash):
    p = dash.plotter
    # a scalar is the px diameter: plotly.js applies sizeref to arrays only
    assert all(t.marker.size == p._drawn_px for t in p.g.data)
    dash.dataset.selected_rows = dash.dataset.metadata.index[:10]
    sizes = np.concatenate([np.asarray(t.marker.size) for t in p.g.data])
    assert sizes.dtype == np.float32 and set(sizes) == {0.5, 3.0}
    dash.dataset.selected_rows = None
    assert all(t.marker.size == p._drawn_px for t in p.g.data)


def test_size_and_selection_only_send_sizes(dash, sent):
    p = dash.plotter
    p.controls.marker_size.value = 3.0
    dash.dataset.selected_rows = dash.dataset.metadata.index[:10]
    assert not sent["add"] and not sent["delete"]
    assert not sent["restyle x"] and not sent["restyle customdata"]
    assert sent["restyle marker.sizeref"] and sent["restyle marker.size"]


def test_recolor_patches_traces_of_the_same_kind(dash, sent):
    p = dash.plotter
    p.controls.color.value = "time"
    sent.clear()
    p.controls.color.value = "poisson"  # continuous -> continuous: patched
    assert not sent["add"] and not sent["delete"]
    assert sent["restyle marker.color"]

    p.controls.color.value = "quadrant"  # continuous -> categorical: rebuilt
    assert sent["add"] == 1 and sent["delete"] == 1


def test_patched_figure_equals_a_rebuilt_one(dash):
    p = dash.plotter
    p.controls.color.value = "time"
    p.controls.color.value = "poisson"  # patched
    patched = p.g.to_plotly_json()
    p._structure = None
    p.make_new_figure()  # rebuilt
    rebuilt = p.g.to_plotly_json()
    for a, b in zip(patched["data"], rebuilt["data"]):
        a.pop("uid"), b.pop("uid")
        assert a.keys() == b.keys()
        for key in a:
            np.testing.assert_equal(a[key], b[key])


def test_extra_traces_force_a_rebuild(dash, sent):
    p = dash.plotter
    dash.broker.publish(
        "dplt_add_data_as_line_trace_request",
        "Y_array2",
        dash.dataset.data.iloc[:5],
    )
    n = len(p.g.data)
    sent.clear()
    p.controls.refresh_button.click()
    assert sent["add"] == 1 and len(p.g.data) == n - 1


@pytest.fixture
def dash3d(dash, monkeypatch) -> SCLabDashboard:
    dash.plotter.max_3d_points = 50
    monkeypatch.setattr(_plotter, "MAX_TRACE_POINTS", 40)
    dash.plotter.controls.data_key.value = "Y_array4"
    dash.plotter.controls.n_dimensions.value = "3D"
    return dash


def test_3d_draws_a_stable_seeded_subsample(dash3d):
    p = dash3d.plotter
    shown = sorted(c for trace in cells(p) for c in trace)
    assert len(shown) == 50
    assert "50 of 300 cells" in p.g.layout.title.text

    p.controls.color.value = "time"  # same cells after a recolor
    assert sorted(c for trace in cells(p) for c in trace) == shown
    assert not dash3d.broker.exceptions_log


def test_3d_subsample_keeps_the_selection(dash3d):
    p, obs_names = dash3d.plotter, dash3d.dataset.metadata.index
    p.controls.full_resolution.value = True  # all 300 cells, 3D shows selected only
    dash3d.dataset.selected_rows = obs_names[:80]
    assert sorted(c for t in cells(p) for c in t) == sorted(obs_names[:80])

    p.controls.full_resolution.value = False
    shown = [c for t in cells(p) for c in t]
    assert len(shown) == 50 and set(shown) <= set(obs_names[:80])
    assert all(set(np.asarray(t.marker.size)) == {3.0} for t in p.g.data)


def test_3d_full_resolution_splits_traces_into_chunks(dash3d):
    p = dash3d.plotter
    p.controls.full_resolution.value = True
    sizes = [len(rows) for rows in p._trace_rows]
    assert sum(sizes) == 300 and max(sizes) <= 40
    assert [t.showlegend for t in p.g.data][1:] == [False] * (len(sizes) - 1)
    assert p.g.layout.title.text == "Y_array4"


def test_3d_camera_survives_a_redraw_on_the_same_basis(dash3d):
    p = dash3d.plotter
    camera = {"eye": {"x": 0.5, "y": -2.0, "z": 0.7}}
    p.g._js2py_relayout = {
        "relayout_data": {"scene.camera": camera},
        "source_view_id": "test",
    }
    p.controls.color.value = "quadrant"
    assert p.g.layout.scene.camera.eye.to_plotly_json() == camera["eye"]
    assert p.g.layout.scene.uirevision == "Y_array4"


def test_3d_numeric_recolor_sends_only_colors_and_sizes(dash3d, sent):
    p = dash3d.plotter
    p.controls.color.value = "time"
    sent.clear()
    p.controls.color.value = "poisson"
    assert sent["restyle marker.color"] and sent["restyle marker.size"]
    assert {k for k in sent if k.startswith("restyle")} <= {
        "restyle marker.color",
        "restyle marker.size",
        "restyle hovertemplate",
    }
    assert not sent["add"] and not sent["delete"]


def test_2d_draws_high_values_on_top_3d_keeps_the_cell_order(dash):
    p = dash.plotter
    p.controls.color.value = "time"
    (trace,) = p.g.data
    assert (np.diff(np.asarray(trace.marker.color)) >= 0).all()  # last drawn: highest
    p.controls.data_key.value = "Y_array4"
    p.controls.n_dimensions.value = "3D"
    (trace,) = p.g.data
    assert (np.diff(p._trace_rows[0]) > 0).all()


def test_3d_notice_for_opacity_below_1(dash3d):
    p = dash3d.plotter
    assert p.notice.value == ""
    p.controls.marker_opacity.value = 0.7
    assert _plotter.OPACITY_3D_NOTE in p.notice.value
    p.controls.marker_opacity.value = 1.0
    assert p.notice.value == ""
    p.controls.marker_opacity.value = 0.7
    p.controls.n_dimensions.value = "2D"  # 2D draws in order: no notice
    assert p.notice.value == ""
    p.controls.n_dimensions.value = "3D"
    assert _plotter.OPACITY_3D_NOTE in p.notice.value
