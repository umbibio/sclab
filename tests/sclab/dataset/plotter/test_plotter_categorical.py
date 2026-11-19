"""Categorical metadata on the plot axes: violins, cell counts, proportions,
overlaid histograms per color group, pins and code of these plots."""

import io

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from sclab import SCLabDashboard
from sclab.dataset.plotter import _views
from sclab.dataset.plotter._backends import PALETTE, _hex, color_spec
from sclab.dataset.plotter._categorical import category_frame, render_category_png
from sclab.dataset.plotter._plotter import COLOR_NOTE

from ...test_utils import simple_loop_adata


@pytest.fixture
def dash() -> SCLabDashboard:
    adata = simple_loop_adata(n_obs=300)
    adata.obs["late"] = adata.obs["time"] > 3
    adata.obs["batch"] = np.where(np.arange(300) % 3, "b1", "b2")  # text: category
    d = SCLabDashboard(adata)
    d.plotter.controls.data_key.value = "metadata"
    return d


def plot(dash, x, y=None, color=None):
    c = dash.plotter.controls
    c.n_dimensions.value = "2D" if y else "1D"
    c.selected_axes.children[0].value = x
    if y:
        c.selected_axes.children[1].value = y
    c.color.value = color
    assert not dash.broker.exceptions_log
    return dash.plotter.g


def labels(series: pd.Series) -> pd.Series:
    return series.astype(object).where(series.notna(), "NA").astype(str)


def test_category_colors_and_violin_densities():
    series = pd.Series(pd.Categorical(["b", None, "b", "d"], categories=list("abcd")))
    spec = color_spec(series)
    assert spec["colors"] == {"b": PALETTE[1], "d": PALETTE[3], "NA": "lightgray"}
    assert list(spec["values"]) == ["b", "NA", "b", "d"]

    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "cat": pd.Categorical(np.repeat(["u", "v"], 5000)),
            "value": np.r_[rng.normal(0, 1, 5000), rng.normal(5, 2, 5000)],
        }
    )
    frame = category_frame(df, "cat", "value", None)
    for violin, mean in zip(frame["violins"], [0, 5]):
        peak = violin["grid"][np.argmax(violin["half_width"])]
        assert abs(peak - mean) < 0.5
        assert violin["median"] == pytest.approx(mean, abs=0.1)


def test_metadata_axes_offer_categorical_columns(dash):
    c = dash.plotter.controls
    options = list(c.selected_axes.children[0].options)
    assert options[:2] == ["time", "poisson"]  # numeric first: default axes
    assert {"quadrant", "late", "batch"} <= set(options)
    assert "is_selected" not in options
    assert c.n_dimensions.options == ("1D", "2D")  # 3D needs 3 numeric axes

    c.data_key.value = "Y_array2"
    assert "quadrant" not in c.selected_axes.children[0].options


def test_violins_per_category_in_the_scatter_colors(dash):
    g = plot(dash, "quadrant", "time")
    metadata = dash.dataset.metadata
    names = ["I", "II", "III", "IV", "NA"]
    assert [(t.type, t.name) for t in g.data[::2]] == [("scatter", n) for n in names]
    assert {t.type for t in g.data[1::2]} == {"box"}
    assert not g.layout.showlegend
    assert list(g.layout.xaxis.ticktext) == names
    medians = metadata.groupby(labels(metadata["quadrant"]))["time"].median()
    for box in g.data[1::2]:
        assert box.median[0] == pytest.approx(medians[box.name])
        assert box.x[0] == names.index(box.name)
    # as the scatter plots color the categories
    expected = dict(zip(names, PALETTE[:4] + ["lightgray"]))
    assert {t.name: t.fillcolor for t in g.data[::2]} == expected

    g = plot(dash, "time", "quadrant")  # categories on y
    assert {t.orientation for t in g.data[1::2]} == {"h"}
    assert list(g.layout.yaxis.ticktext) == names


def test_categorical_color_splits_violins_and_numeric_is_ignored(dash):
    g = plot(dash, "quadrant", "time", color="late")
    assert [t.name for t in g.data] == ["True", "True", "False", "False"]
    assert g.layout.showlegend
    late, early = g.data[1].x, g.data[3].x  # box positions, side by side
    assert np.allclose(np.asarray(late) % 1, 0.8)  # category - 0.2
    assert np.allclose(np.asarray(early) % 1, 0.2)
    assert COLOR_NOTE not in dash.plotter.notice.value

    plot(dash, "quadrant", "time", color="poisson")
    assert COLOR_NOTE in dash.plotter.notice.value
    assert len(dash.plotter.g.data) == 10  # per category
    plot(dash, "time", "poisson", color="poisson")
    assert COLOR_NOTE not in dash.plotter.notice.value


def test_cell_counts_per_category_and_stacked_groups(dash):
    metadata = dash.dataset.metadata
    counts = labels(metadata["quadrant"]).value_counts()
    g = plot(dash, "quadrant")
    assert {t.type for t in g.data} == {"bar"} and g.layout.barmode == "stack"
    assert {t.name: sum(t.y) for t in g.data} == counts.to_dict()

    g = plot(dash, "quadrant", color="batch")
    assert [t.name for t in g.data] == ["b1", "b2"] and g.layout.showlegend
    totals = np.sum([t.y for t in g.data], axis=0)
    assert dict(zip(g.data[0].x, totals)) == counts.to_dict()
    expected = pd.crosstab(labels(metadata["quadrant"]), metadata["batch"])
    assert list(g.data[1].y) == list(expected.loc[list(g.data[1].x), "b2"])

    dash.dataset.selected_rows = metadata.index[:50]  # as 1D: the selected cells
    assert np.sum([t.y for t in dash.plotter.g.data]) == 50


def test_normalized_counts_are_fractions_of_each_color_group(dash):
    metadata = dash.dataset.metadata
    dash.plotter.controls.histogram_normalize.value = True
    g = plot(dash, "quadrant", color="batch")
    assert g.layout.barmode == "group"
    assert [t.name for t in g.data] == ["b1", "b2"]
    assert np.allclose([sum(t.y) for t in g.data], 1.0)  # per group, not per bar
    expected = pd.crosstab(
        labels(metadata["quadrant"]), metadata["batch"], normalize="columns"
    )
    assert np.allclose(g.data[1].y, expected.loc[list(g.data[1].x), "b2"])
    assert g.layout.yaxis.title.text == "fraction of cells in each batch group"

    g = plot(dash, "quadrant")  # no groups: nothing to normalize
    assert g.layout.barmode == "stack" and g.layout.yaxis.title.text == "cells"
    g = plot(dash, "quadrant", color="poisson")  # numeric color: ignored
    assert g.layout.barmode == "stack"

    frame = category_frame(metadata, "quadrant", None, "batch", normalize=True)
    png = render_category_png({**frame, "width": 600, "height": 300, "title": ""})
    assert png.startswith(b"\x89PNG")


def test_proportions_of_one_category_within_another(dash):
    metadata = dash.dataset.metadata
    g = plot(dash, "quadrant", "batch", color="late")
    assert [t.name for t in g.data] == ["b1", "b2"]
    assert np.allclose(np.sum([t.y for t in g.data], axis=0), 1.0)
    expected = pd.crosstab(
        labels(metadata["quadrant"]), metadata["batch"], normalize="index"
    )
    assert np.allclose(g.data[0].y, expected.loc[list(g.data[0].x), "b1"])
    assert COLOR_NOTE in dash.plotter.notice.value  # the color does not group
    assert g.layout.yaxis.title.text == "fraction of cells per quadrant"  # of each bar


def test_violin_thumbnails_are_wide_and_opaque():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "cat": pd.Categorical(rng.choice(list("abcdef"), 2000)),
            "value": rng.normal(size=2000),
        }
    )
    frame = category_frame(df, "cat", "value", None)
    # an automatic plot height can be taller than the plot is wide
    frame.update(width=0, height=1300, title="")
    png = render_category_png(frame, dpi=100 * 320 / 900, minimal=True)
    image = Image.open(io.BytesIO(png)).convert("RGB")
    assert image.size == (320, 240)  # the full thumbnail width, 3:4 at most
    pixels = {rgb for _, rgb in image.getcolors(maxcolors=100_000)}
    assert tuple(int(PALETTE[1][i : i + 2], 16) for i in (1, 3, 5)) in pixels  # opaque

    frame.update(height=300)  # a plot wider than tall keeps its shape
    png = render_category_png(frame, dpi=100 * 320 / 900, minimal=True)
    assert Image.open(io.BytesIO(png)).size == (320, 106)
    assert Image.open(io.BytesIO(render_category_png(frame))).size == (900, 300)


def test_histograms_per_color_group_overlay_and_normalize(dash):
    c = dash.plotter.controls
    g = plot(dash, "time", color="quadrant")
    assert {t.type for t in g.data} == {"histogram"} and len(g.data) == 5
    assert g.layout.barmode == "overlay"
    assert {t.histnorm for t in g.data} == {None}
    c.histogram_normalize.value = True
    assert {t.histnorm for t in dash.plotter.g.data} == {"probability"}
    g = plot(dash, "time", color="late")
    assert {t.name for t in g.data} == {"False", "True"}
    assert g.layout.barmode == "overlay"
    g = plot(dash, "time", color="poisson")  # numeric: binned, stacked
    assert g.layout.barmode == "relative"
    c.n_dimensions.value = "2D"
    assert c.histogram_normalize.disabled


def test_switching_back_to_a_scatter_keeps_selections_working(dash):
    p = dash.plotter
    published = []
    dash.broker.subscribe("dplt_selected_points_change", published.append)
    selected = dash.dataset.selected_rows
    plot(dash, "quadrant", "time")
    assert p.state["categorical"] and p._trace_rows == [None] * len(p.g.data)
    # a box drawn on violins selects nothing and keeps the selection state
    p.g._js2py_relayout = {
        "relayout_data": {"selections": [{"type": "rect", "x0": 0, "x1": 1}]},
        "source_view_id": "test",
    }
    assert published == [] and dash.dataset.selected_rows.equals(selected)

    g = plot(dash, "time", "poisson")
    assert not p.state["categorical"]
    assert {t.type for t in g.data} == {"scattergl"}
    assert p.get_dragmode() == "lasso" and g.layout.dragmode == "lasso"
    assert sorted(p._rows[np.concatenate(p._trace_rows)]) == sorted(
        dash.dataset.metadata.index
    )
    box = {"type": "rect", "x0": 0.0, "x1": 7.0, "y0": 0.0, "y1": 4.5}
    p.g._js2py_relayout = {
        "relayout_data": {"selections": [box]},
        "source_view_id": "test",
    }
    assert len(published) == 1 and len(published[0]) > 0
    assert not dash.broker.exceptions_log


@pytest.mark.parametrize(
    "x, y, color, kind",
    [
        ("quadrant", "time", "late", "violin"),
        ("time", "quadrant", None, "violin"),
        ("quadrant", None, "batch", "bar"),
        ("quadrant", None, "batch", "bar-normalized"),
        ("quadrant", "batch", None, "bar"),
        ("time", None, "quadrant", "histogram"),
    ],
)
def test_pins_restore_draw_and_code_categorical_views(dash, x, y, color, kind):
    p, c = dash.plotter, dash.plotter.controls
    c.histogram_normalize.value = kind in ("histogram", "bar-normalized")
    kind = kind.removesuffix("-normalized")
    plot(dash, x, y, color)
    expected = {k: w.value for k, w in c.dict.items() if hasattr(w, "value")}
    traces = [(t.type, t.name) for t in p.g.data]
    spec = p.views.pin()

    c.data_key.value = "Y_array2"
    assert {t.type for t in p.g.data} == {"scattergl"}
    assert p.views.restore(spec["id"]) == []
    assert {k: w.value for k, w in c.dict.items() if hasattr(w, "value")} == expected
    assert [(t.type, t.name) for t in p.g.data] == traces
    assert p.g.layout.dragmode == ("zoom" if y or kind == "bar" else False)

    frame = _views.view_frame(p, spec)
    assert frame.get("kind", "histogram") == kind
    assert p.views.png(spec["id"], dpi=30).startswith(b"\x89PNG")
    thumb = p.views._cards[spec["id"]]["thumb"].value
    assert thumb != _views.placeholder("no preview", _views.thumb_format())

    namespace = {"adata": dash.dataset.adata}
    exec(p.views.code_for(spec["id"]), namespace)
    fig = namespace["fig"]
    assert {t.type for t in fig.data} == {"histogram" if y is None else kind}
    if kind == "bar" and y:  # proportions
        assert np.allclose(np.sum([t.y for t in fig.data], axis=0), 1.0)
    if kind == "bar" and c.histogram_normalize.value:
        assert fig.layout.barmode == "group"
        assert {t.histnorm for t in fig.data} == {"probability"}
    if kind == "histogram":
        assert fig.layout.barmode == "overlay"
        assert {t.histnorm for t in fig.data} == {"probability"}
    if kind == "violin":
        colors = {t.name: _hex(t.marker.color) for t in fig.data}
        drawn = {t.name: t.fillcolor for t in p.g.data if t.type == "scatter"}
        assert colors == {k: v for k, v in drawn.items() if k != "NA"}
    assert not dash.broker.exceptions_log
