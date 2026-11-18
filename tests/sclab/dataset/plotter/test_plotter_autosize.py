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
    assert ctrl.plot_height.value == 940  # 944, down to the slider's step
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
    assert ctrl.plot_height.value == 1140  # 1144
    assert not dash.broker.exceptions_log


def test_auto_height_survives_the_slider_echo(dash):  # noqa: F811
    """The frontend slider snaps the height we set to its step and sends the snapped
    value back, as a user's move: that must not turn the auto mode off (as when
    entering full screen, which reports a height off the step)."""
    p, ctrl = dash.plotter, dash.plotter.controls
    slider = ctrl.plot_height
    for viewport_height in (1003, 1317, 1399, 2500, 300):
        report(p, viewport_height=viewport_height, top=37)
        height = slider.value
        assert (height - slider.min) % slider.step == 0
        slider.value = height  # the frontend's echo of what it was sent
        assert ctrl.plot_height_auto.value and slider.value == height
    ctrl.set_auto_height(1263)
    assert slider.value == 1260 and ctrl.plot_height_auto.value
    slider.value = 1270  # the user's
    assert not ctrl.plot_height_auto.value


def test_reported_height_is_the_scroll_container_or_full_screen(dash):  # noqa: F811
    """The frontend measures the plot's room, not the window: JupyterLab's toolbar
    and tab bar above the notebook panel are not available to the plot (needs a
    browser to run: see the ResizeNotifier script)."""
    script = dash.plotter._resize_notifier._esm
    assert "fullscreenElement" in script and "overflowY" in script
    assert "viewport_height" in script and "innerHeight" in script  # the fallback
    p = dash.plotter
    report(p, viewport_height=860, top=60)  # a 860px notebook panel under the toolbar
    assert p.controls.plot_height.value + 60 + 16 <= 860  # the plot's bottom is visible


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
    assert ctrl.plot_height.value == 840  # fitted to the window now (844)
