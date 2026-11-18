"""Automatic plot height and marker size."""

import numpy as np
import pytest

from sclab import SCLabDashboard
from sclab.dataset.plotter._backends import auto_marker_size
from sclab.dataset.plotter._plotter import MIN_AUTO_HEIGHT

from ...test_utils import simple_loop_adata
from .test_plotter_patch import dash, sent  # noqa: F401 (fixtures)


def report(plotter, width=900, viewport_height=1000, top=40):
    """What the frontend's ResizeNotifier sends after a resize."""
    notifier = plotter._resize_notifier
    with notifier.hold_trait_notifications():
        notifier.width, notifier.viewport_height, notifier.top = (
            width,
            viewport_height,
            top,
        )


def test_auto_marker_size():
    sizes = [auto_marker_size(n, 600, 600) for n in (10**3, 10**4, 10**5, 10**6)]
    assert sizes == pytest.approx([20.0, 7.217, 2.282, 1.0], abs=1e-3)  # clamped ends
    # area ∝ 1/n: 10x the cells, a sqrt(10) smaller diameter
    assert auto_marker_size(4000, 600, 600) / auto_marker_size(40_000, 600, 600) == (
        pytest.approx(np.sqrt(10))
    )
    # follows the plot side: twice the width and height, twice the diameter
    assert auto_marker_size(10**5, 1200, 1200) == pytest.approx(2 * sizes[2])
    assert auto_marker_size(0, 600, 600) == 20.0  # no cells: no error


def test_auto_height_follows_the_window_until_moved(dash):  # noqa: F811
    p, ctrl = dash.plotter, dash.plotter.controls
    assert ctrl.plot_height_auto.value  # the default
    report(p, viewport_height=1000, top=40)
    assert ctrl.plot_height.value == 1000 - 40 - 16
    assert p.g.layout.height == ctrl.plot_height.value
    assert p.graph_box.layout.height == f"{ctrl.plot_height.value}px"
    report(p, viewport_height=300)
    assert ctrl.plot_height.value == MIN_AUTO_HEIGHT
    assert ctrl.plot_height_auto.value  # set by the auto mode: still auto

    ctrl.plot_height.value = 700  # the user's: manual
    assert not ctrl.plot_height_auto.value
    report(p, viewport_height=1200)
    assert ctrl.plot_height.value == 700
    ctrl.plot_height_auto.value = True  # back to auto: fitted now
    assert ctrl.plot_height.value == 1200 - 40 - 16
    assert not dash.broker.exceptions_log


def test_marker_size_follows_cells_area_and_multiplier(dash, sent):  # noqa: F811
    p, ctrl = dash.plotter, dash.plotter.controls
    ctrl.plot_height_auto.value = False
    ctrl.plot_height.value = 600
    report(p, width=600)
    n = dash.dataset.adata.n_obs
    big = auto_marker_size(n, 600, 600)  # 300 cells: the largest size
    assert p._drawn_px == big == 20.0
    assert all(t.marker.size == big for t in p.g.data)

    # many cells: smaller, and resizing updates the sizes in place
    p._n_shown = 100_000
    sent.clear()
    report(p, width=1200)
    expected = auto_marker_size(100_000, 1200, 600)
    assert p._drawn_px == pytest.approx(expected)
    assert all(t.marker.size == pytest.approx(expected) for t in p.g.data)
    assert sent["restyle marker.size"] and not sent["add"] and not sent["restyle x"]

    sent.clear()
    report(p, width=1205)  # under 2%: nothing sent
    assert not sent

    # array sizes (a selection): the scale is sizeref, also kept in place
    dash.dataset.selected_rows = dash.dataset.metadata.index[:10]
    p._n_shown = 100_000
    report(p, width=600)
    ref = auto_marker_size(100_000, 600, 600)
    assert all(t.marker.sizeref == pytest.approx(1 / ref**2) for t in p.g.data)
    dash.dataset.selected_rows = None

    ctrl.marker_size.value = 2.0  # a multiplier of the automatic size
    assert p._drawn_px == pytest.approx(2.0 * ref)
    assert not dash.broker.exceptions_log


def test_marker_size_follows_the_cells_shown():
    d = SCLabDashboard(simple_loop_adata(n_obs=3000))
    p, ctrl = d.plotter, d.plotter.controls
    ctrl.data_key.value = "Y_array4"
    report(p, width=600)
    ctrl.plot_height_auto.value = False
    ctrl.plot_height.value = 600
    all_cells = p._drawn_px
    assert all_cells == pytest.approx(auto_marker_size(3000, 600, 600))
    ctrl.n_dimensions.value = "3D"
    d.dataset.selected_rows = d.dataset.metadata.index[:300]  # 3D draws these only
    assert p._n_shown == 300
    assert p._drawn_px == pytest.approx(auto_marker_size(300, 600, 600))
    assert not d.broker.exceptions_log


def test_plot_is_found_by_the_resize_notifier():
    d = SCLabDashboard(simple_loop_adata(n_obs=300))
    # ResizeNotifier measures the plot's top from the dashboard's
    assert "sclab-dashboard" in d._dom_classes
    assert "sclab-plot" in d.plotter.graph_box._dom_classes


def test_pins_keep_the_auto_height(dash):  # noqa: F811
    p, ctrl = dash.plotter, dash.plotter.controls
    report(p, viewport_height=1000, top=40)
    spec = p.views.pin()
    assert spec["controls"]["plot_height_auto"] and spec["controls"]["marker_size"] == 1
    ctrl.plot_height.value = 500  # manual
    ctrl.marker_size.value = 2.0
    report(p, viewport_height=900)
    assert p.views.restore(spec["id"]) == []
    assert ctrl.plot_height_auto.value and ctrl.marker_size.value == 1.0
    assert ctrl.plot_height.value == 900 - 40 - 16  # fitted to the window now
