"""sclab.plot_presets: plot views plugins register, listed while their
``when`` holds (Session.plot_presets) and applied by the dashboard's Views."""

import json

import numpy as np
import pytest

from sclab import plot_presets
from sclab.session import Session

from .dataset.test_codegen import make_adata


@pytest.fixture(autouse=True)
def restore_presets():
    saved = dict(plot_presets._registry)
    yield
    plot_presets._registry.clear()
    plot_presets._registry.update(saved)


def register_all():
    plot_presets.register("by_batch", "By batch", plot={"color": "batch"})
    plot_presets.register(
        "spatial",
        "Spatial",
        plot={"data_key": "X_spatial", "aspect_equal": True},
        when="obsm:X_spatial",
    )
    plot_presets.register("grp", "Groups", plot={"color": "grp"}, when="obs:grp")
    plot_presets.register(
        "batches", "Batches", plot={"color": "batch"}, when="has_batches"
    )


def test_register_checks_and_repeats():
    register_all()
    register_all()  # the same again: no-op
    (entry,) = [p for p in plot_presets.available() if p["name"] == "by_batch"]
    assert entry == {
        "name": "by_batch",
        "label": "By batch",
        "plot": {"color": "batch"},
        "when": None,
        "plugin": "tests",
    }
    with pytest.raises(ValueError, match="plot preset 'by_batch'"):
        plot_presets.register("by_batch", "Other", plot={"color": "grp"})
    with pytest.raises(ValueError, match="Unknown plot control 'colour'"):
        plot_presets.register("x", "X", plot={"colour": "grp"})
    with pytest.raises(ValueError, match="Must be text"):
        plot_presets.register("x", "X", plot={"color": ["a"]})
    with pytest.raises(ValueError, match="when must be"):
        plot_presets.register("x", "X", plot={}, when="var:gene")
    plot_presets.unregister("by_batch")
    assert "by_batch" not in [p["name"] for p in plot_presets.available()]


def test_session_lists_those_whose_when_holds():
    register_all()
    adata = make_adata()
    session = Session(adata, batch_key="")
    names = [p["name"] for p in json.loads(json.dumps(session.plot_presets()))]
    assert names == ["by_batch", "grp"]
    adata.obsm["X_spatial"] = np.zeros((adata.n_obs, 2))
    session.processor.set_batch_key("batch")
    names = [p["name"] for p in session.plot_presets()]
    assert names == ["by_batch", "spatial", "grp", "batches"]


def test_dashboard_views_apply_a_preset():
    from sclab import SCLabDashboard

    dash = SCLabDashboard(make_adata(), workflow="")
    views = dash.processor.views_dropdown
    assert views.layout.display == "none"  # none registered
    assert dash.plotter.controls.children[0] is views

    register_all()
    dash = SCLabDashboard(make_adata(), workflow="")
    views = dash.processor.views_dropdown
    assert views.layout.display is None
    assert views.options == (
        ("—", None),
        ("By batch", "by_batch"),
        ("Groups", "grp"),
        ("Batches", "batches"),
    )
    controls = dash.plotter.controls.dict
    views.value = "grp"
    assert controls["color"].value == "grp"
    views.value = "by_batch"
    assert controls["color"].value == "batch"
    assert not dash.broker.exceptions_log
