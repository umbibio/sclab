"""Drawers (collapsible steps and plot controls) and the full-screen button."""

from sclab import SCLabDashboard

from ...test_utils import simple_loop_adata


def test_drawers_collapse_and_persist():
    d = SCLabDashboard(simple_loop_adata(n_obs=300))
    p = d.plotter
    assert d.layout.grid_template_columns == "350px auto"
    d.steps_toggle.value = True
    assert d.layout.grid_template_columns == "40px auto"
    assert d._steps_body.layout.display == "none"
    p.controls_toggle.value = True
    assert p.layout.grid_template_columns == "minmax(400px, 1fr) 40px"
    assert p.controls.layout.display == "none"
    settings = d.dataset.adata.uns["sclab"]["settings"]
    assert settings["hide_steps"] and settings["hide_plot_controls"]

    new = SCLabDashboard(d.dataset.adata)
    assert new.steps_toggle.value and new.plotter.controls_toggle.value
    assert new.layout.grid_template_columns == "40px auto"
    assert new.plotter.layout.grid_template_columns == "minmax(400px, 1fr) 40px"
    new.steps_toggle.value = False
    assert new.layout.grid_template_columns == "350px auto"
    assert new._steps_body.layout.display == ""


def test_fullscreen_targets():
    d = SCLabDashboard(simple_loop_adata(n_obs=300))
    # the button shows the outermost .sclab-fullscreen: the dashboard
    assert {"sclab-dashboard", "sclab-fullscreen"} <= set(d._dom_classes)
    assert "sclab-fullscreen" in d.plotter._dom_classes
    assert ":fullscreen" in d.plotter.fullscreen_button._css
