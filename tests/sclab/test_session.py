"""Headless sessions: the same results, history and code as the dashboard."""

import json

import numpy as np
import pandas as pd
import pytest

import sclab
from sclab import SCLabDashboard, _compat
from sclab.dataset.processor import schema
from sclab.dataset.processor._codegen import LOAD_PLACEHOLDER
from sclab.dataset.processor.step import ProcessorStepBase
from sclab.session import Session
from sclab.tools.differential_expression import pylimma_is_available

from .dataset.test_codegen import assert_same_adata, exec_code, make_adata, run_steps
from .dataset.test_combine_doublets_step import fake_scrublet, with_calls  # noqa: F401
from .test_imports import run_without_ui
from .test_utils import simple_loop_adata, u_shape

PIPELINE = [
    ("QC", {}),
    ("Preprocess", {}),
    ("PCA", {}),
    ("Neighbors", {}),
    ("UMAP", {"n_components": 3}),
    ("Cluster", {"resolution": 0.5}),
]


def without_time(history):
    return [{k: v for k, v in e.items() if k != "time"} for e in history]


class WidgetStep(ProcessorStepBase):
    """A step that builds its own widgets (no params): notebook only."""

    name = "widget_step"
    description = "Widget Step"
    category = "Analysis"

    def __init__(self, parent):
        from ipywidgets import IntText

        super().__init__(parent, {}, {"n": IntText()})

    def function(self, n):
        pass


@pytest.fixture
def widget_step(monkeypatch):
    """WidgetStep registered, as a plugin's step."""
    from sclab._methods_registry import methods_registry

    steps = [*methods_registry["Analysis"], WidgetStep]
    monkeypatch.setitem(methods_registry, "Analysis", steps)


def test_headless_runs_equal_dashboard_runs():
    adata = make_adata()
    dash = SCLabDashboard(adata.copy())
    run_steps(dash, PIPELINE)

    session = Session(adata.copy())
    for name, params in PIPELINE:
        assert session.panel_state(name, params)["reason"] is None
        entry = session.run(name, params)
        assert entry["step"] == name and entry["status"] == "success"

    assert_same_adata(dash.dataset.adata, session.adata)
    for key in ("X_pca", "X_3Dumap"):  # same computation, same numbers
        np.testing.assert_array_equal(
            dash.dataset.adata.obsm[key], session.adata.obsm[key]
        )
    assert without_time(session.history()) == without_time(dash.processor.step_history)
    assert session.to_code() == dash.generate_code()


DE = "Differential Expression"
DE_RUNS = [  # each run's changes; the other params keep their values
    (DE, {"groupby": "grp", "groups": ("B", "C"), "reference": "A", "name": "x"}),
    (DE, {"method": "t-test", "groups": (), "cell_identity": "batch"}),
    (DE, {"method": "logreg", "override_layer": True, "layer": "X"}),
]
if pylimma_is_available():  # without edgepython too
    DE_RUNS.append((DE, {"method": "pseudobulk_limma", "override_layer": False}))


def test_headless_differential_expression_equals_dashboard_runs():
    adata = make_adata()
    dash = SCLabDashboard(adata.copy())
    run_steps(dash, [("QC", {}), ("Preprocess", {}), *DE_RUNS])

    session = Session(adata.copy())
    session.run("QC")
    session.run("Preprocess")
    for name, params in DE_RUNS:
        assert session.panel_state(name, params)["reason"] is None
        assert session.run(name, params)["status"] == "success"

    assert_same_adata(dash.dataset.adata, session.adata)
    keys = [e["params"]["key_added"] for e in session.history()[2:]]
    assert len(set(keys)) == len(DE_RUNS)
    for key in keys:  # where the step stores its results: adata.uns[key_added]
        result, expected = session.adata.uns[key], dash.dataset.adata.uns[key]
        assert set(result) == {"params", "table"}
        pd.testing.assert_frame_equal(result["table"], expected["table"])
    assert without_time(session.history()) == without_time(dash.processor.step_history)
    assert session.to_code() == dash.generate_code()


GE = "Gene Expression"
GE_RUNS = [  # a view: recorded, no data changed, no code
    (GE, {"gene_input": "var_0003", "time_key": "time"}),
    (GE, {"layer": "counts", "colorscale": "Viridis", "time_key": None}),
]


def test_headless_gene_expression_equals_dashboard_runs():
    adata = make_adata()
    dash = SCLabDashboard(adata.copy())
    steps = [("QC", {}), ("Preprocess", {"scale": True}), *GE_RUNS]
    run_steps(dash, steps)

    session = Session(adata.copy())
    state = session.panel_state(GE)
    assert state["reason"] == "Choose a gene"
    assert ["var_0003", "var_0003"] in state["params"]["gene_input"]["options"]
    for name, params in steps:
        assert session.panel_state(name, params)["reason"] is None
        assert session.run(name, params)["status"] == "success"

    assert_same_adata(dash.dataset.adata, session.adata)
    assert without_time(session.history()) == without_time(dash.processor.step_history)
    assert session.history()[2]["params"] == {
        "gene_input": "var_0003",
        "layer": "counts_normt_log1p",  # the default: the unscaled data
        "time_key": "time",
        "colorscale": "Oryel",
    }
    assert session.to_code() == dash.generate_code()
    assert GE not in session.to_code()
    # what the dashboard plots, for another UI to plot
    values = sclab.utils.gene_values(session.adata, "var_0003", "counts")
    np.testing.assert_array_equal(
        values, session.adata[:, "var_0003"].layers["counts"].toarray().ravel()
    )
    # the history replays headless
    target = Session(adata.copy())
    target.replay(session.history())
    assert without_time(target.history()) == without_time(session.history())


AM = "Attach Metadata"


def test_headless_attach_metadata_equals_dashboard_runs(tmp_path, monkeypatch):
    # what the web app does: write the table where Python reads it, pass its path
    monkeypatch.chdir(tmp_path)
    table = pd.DataFrame({"grp": ["A", "B"], "site": ["x", "y"], "age": [1, 2]})
    table.to_csv("meta.csv", index=False)
    adata = make_adata()
    dash = SCLabDashboard(adata.copy())
    dash.processor.steps[AM].variable_controls["path"]._on_file(tmp_path / "meta.csv")
    with pytest.warns(UserWarning, match="of 300 cells"):  # grp C has no row
        run_steps(dash, [(AM, {"key": "grp"})])

    session = Session(adata.copy())
    assert session.panel_state(AM)["reason"].startswith("Pick a table file")
    params = {"path": "meta.csv", "key": "grp"}
    state = session.panel_state(AM, params)
    assert state["reason"] is None
    assert state["params"]["on"]["value"] == "grp"  # the first column
    assert state["params"]["columns"]["value"] == ("site", "age")  # the others
    with pytest.warns(UserWarning, match="of 300 cells"):
        assert session.run(AM, params)["status"] == "success"

    assert_same_adata(dash.dataset.adata, session.adata)
    assert without_time(session.history()) == without_time(dash.processor.step_history)
    assert session.to_code() == dash.generate_code()
    (result,) = [r for r in session.results() if r["step"] == AM]
    assert result["kind"] == "obs_columns"
    assert result["location"] == {"obs": ["site", "age"]}
    assert result["title"] == "Metadata from meta.csv"

    target = Session(adata.copy())  # the history replays
    with pytest.warns(UserWarning, match="of 300 cells"):
        target.replay(session.history())
    pd.testing.assert_frame_equal(target.adata.obs, session.adata.obs)
    namespace = {"input_adata": adata.copy()}  # and so does the generated code
    code = session.to_code().replace(LOAD_PLACEHOLDER, "adata = input_adata")
    with pytest.warns(UserWarning, match="of 300 cells"):
        exec(code, namespace)
    pd.testing.assert_frame_equal(namespace["adata"].obs, session.adata.obs)


def test_attach_metadata_says_why_a_table_cannot_be_used(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    session = Session(make_adata())
    state = session.panel_state(AM, {"path": "missing.csv"})
    assert state["reason"].startswith("Cannot use missing.csv:")
    assert state["params"]["on"]["options"] == [["", None]]


def test_attach_metadata_xlsx_without_openpyxl_is_a_reason(tmp_path, monkeypatch):
    import sclab._compat

    monkeypatch.chdir(tmp_path)
    (tmp_path / "meta.xlsx").write_bytes(b"PK")
    find_spec = sclab._compat.find_spec
    monkeypatch.setattr(
        sclab._compat, "find_spec", lambda m: None if m == "openpyxl" else find_spec(m)
    )
    session = Session(make_adata())
    reason = "Reading .xlsx needs openpyxl (pip install openpyxl)"
    assert session.panel_state(AM, {"path": "meta.xlsx"})["reason"] == reason
    with pytest.raises(ValueError, match=r"needs openpyxl \(pip"):
        session.run(AM, {"path": "meta.xlsx"})


def test_gene_expression_unknown_values_are_reasons():
    session = Session(make_adata())
    state = session.panel_state(GE, {"gene_input": "var_0003"})
    assert state["reason"] is None  # the layer defaults to X before Preprocess
    assert state["params"]["layer"]["value"] == "X"
    # the color scales are listed without plotly (the web app has none)
    state = session.panel_state(GE, {"colorscale": "Viridis"})
    assert state["reason"] is None and state["params"]["colorscale"]["value"] == "Viridis"
    state = session.panel_state(GE, {"colorscale": "NoSuchScale"})
    assert state["reason"] == "Color scale 'NoSuchScale' not found"
    assert state["params"]["colorscale"]["reason"] == state["reason"]
    with pytest.raises(ValueError, match="'NoSuchScale' not found"):
        session.run(GE)
    state = session.panel_state(GE, {"colorscale": "Oryel", "gene_input": "XYZ"})
    assert state["reason"] == "Gene 'XYZ' not found"
    assert session.history() == []


GP = "Guided Pseudotime"
# a closed path drawn around the loop of Y_array2 (as plotly's drawopenpath gives it)
CIRCLE = "M1,0L0.7,0.7L0,1L-0.7,0.7L-1,0L-0.7,-0.7L0,-1L0.7,-0.7L1,0"


def draw(dash, path: str):
    """Draw ``path`` on the dashboard's plot of Y_array2, as a user would."""
    gp = dash.processor.steps[GP]
    dash.plotter.controls.dict["data_key"].value = "Y_array2"
    gp.start_drawing_button.click()
    dash.plotter.dplt_layout_shapes_change_callback([{"name": "", "path": path}])
    gp.start_drawing_button.click()
    return gp


def assert_same_start(*adatas, key="pseudotime"):
    """The same uns[key]["params"]["start"] (mode, smoothing, offset, flip,
    confidence; NaN equal to NaN), or none in all (As drawn)."""
    first, *others = (a.uns[key]["params"].get("start") for a in adatas)
    if first is None:
        assert others == [None] * len(others)
        return
    assert set(first) == {"mode", "smoothing", "offset", "flip", "confidence"}
    for other in others:
        np.testing.assert_equal(other, first)


@pytest.mark.parametrize("path", [CIRCLE, "auto"])
def test_headless_guided_pseudotime_equals_dashboard_runs(path):
    adata = simple_loop_adata(n_obs=1000, n_vars=50)  # auto needs 1000 cells here
    dash = SCLabDashboard(adata.copy())
    if path == "auto":
        dash.plotter.controls.dict["data_key"].value = "Y_array2"
        dash.processor.steps[GP].auto_drawing_button.click()
    else:
        draw(dash, path)
    preview = dash.dataset.adata.obs["drawn_path"].copy()
    guide = {"path": path, "basis": "Y_array2", "dims": [0, 1]}
    shown = adata.copy()  # drawing shows the positions the guide gives
    sclab.tools.cellflow.drawn_path(shown, **guide)
    pd.testing.assert_series_equal(shown.obs["drawn_path"], preview)
    runs = [(GP, {"use_rep": "Y_array4", "residue_threshold": 0.5})]
    run_steps(dash, runs)
    assert dash.processor.step_history[-1]["params"]["guide"] == guide
    # the run recomputes the path from the guide: the positions drawing showed
    filtered = dash.dataset.adata.obs["drawn_path"]
    assert filtered.notna().sum() <= preview.notna().sum()

    session = Session(adata.copy())
    state = session.panel_state(GP)
    assert state["reason"] == "Choose a 'Use representation'"
    assert state["params"]["guide"]["value"] is None
    params = {"use_rep": "Y_array4", "residue_threshold": 0.5, "guide": guide}
    assert session.panel_state(GP, params)["reason"] is None
    assert session.run(GP, params)["status"] == "success"

    assert_same_adata(dash.dataset.adata, session.adata)
    for key in ("drawn_path", "pseudotime"):
        np.testing.assert_array_equal(
            dash.dataset.adata.obs[key], session.adata.obs[key]
        )
    assert without_time(session.history()) == without_time(dash.processor.step_history)
    assert session.history()[-1]["params"]["periodic"] is True
    assert session.to_code() == dash.generate_code()
    (result,) = [r for r in session.results() if r["step"] == GP]
    assert result["location"] == {"obs": ["pseudotime"], "obsm": "pseudotime_path"}

    target = Session(adata.copy())  # the history replays
    target.replay(session.history())
    np.testing.assert_array_equal(
        target.adata.obs["pseudotime"], session.adata.obs["pseudotime"]
    )
    namespace = {"input_adata": adata.copy()}  # and so does the generated code
    exec(session.to_code().replace(LOAD_PLACEHOLDER, "adata = input_adata"), namespace)
    np.testing.assert_array_equal(
        namespace["adata"].obs["pseudotime"], session.adata.obs["pseudotime"]
    )
    assert_same_start(namespace["adata"], session.adata, dash.dataset.adata)
    assert "start" not in session.adata.uns["pseudotime"]["params"]  # As drawn
    assert "apply_start" not in session.to_code()


def cycling_adata(n_obs=600):
    """The loop's cells with total counts doubling from ``time`` 0 (division)."""
    adata = simple_loop_adata(n_obs=n_obs, n_vars=50)
    rng = np.random.default_rng(1)
    phase = adata.obs["time"].to_numpy() / (2 * np.pi)
    noise = rng.lognormal(0, 0.2, adata.n_obs)
    adata.obs["total_counts"] = np.round(2000 * 2**phase * noise)
    return adata, phase


@pytest.mark.parametrize(
    "start",
    [
        {"start": "Total counts drop", "smoothing": 1e-4},
        {"start": "Manual", "start_offset": 0.3, "flip": True},
    ],
    ids=["counts-drop", "manual"],
)
def test_headless_guided_pseudotime_start_equals_dashboard_runs(start):
    from sclab.tools.cellflow import apply_start, estimate_start

    adata, phase = cycling_adata()
    dash = SCLabDashboard(adata.copy())
    draw(dash, CIRCLE)
    params = {"use_rep": "Y_array4", **start}
    run_steps(dash, [(GP, params)])
    guide = {"path": CIRCLE, "basis": "Y_array2", "dims": [0, 1]}

    session = Session(adata.copy())
    assert session.run(GP, {**params, "guide": guide})["status"] == "success"
    assert_same_adata(dash.dataset.adata, session.adata)
    t = session.adata.obs["pseudotime"]
    np.testing.assert_array_equal(dash.dataset.adata.obs["pseudotime"], t)
    assert without_time(session.history()) == without_time(dash.processor.step_history)
    assert session.to_code() == dash.generate_code()
    record = session.adata.uns["pseudotime"]["params"]["start"]
    assert record["mode"] == start["start"]

    computed = adata.copy()  # the pseudotime as computed, without a start
    sclab.tools.cellflow.drawn_path(computed, **guide)
    sclab.tools.cellflow.pseudotime(
        computed, "Y_array4", "drawn_path", (0.0, 1.0), periodic=True, roughness=0.0
    )
    if start["start"] == "Manual":
        assert record == {**record, "offset": 0.3, "flip": True, "smoothing": 1e-4}
        assert np.isnan(record["confidence"])
    else:
        found = estimate_start(computed)
        assert record["offset"] == found.offset and record["flip"] == found.flip
        assert record["confidence"] == found.confidence > 0.6
        # the start is at division: the pseudotime is the cells' phase
        error = np.abs(t.to_numpy() - phase) % 1
        assert np.median(np.minimum(error, 1 - error)) < 0.05
    apply_start(computed, "pseudotime", record["offset"], record["flip"])
    np.testing.assert_array_equal(computed.obs["pseudotime"], t)
    np.testing.assert_array_equal(
        computed.obsm["pseudotime_path_derivative"],
        session.adata.obsm["pseudotime_path_derivative"],
    )

    target = Session(adata.copy())  # the history replays
    target.replay(session.history())
    np.testing.assert_array_equal(target.adata.obs["pseudotime"], t)
    namespace = {"input_adata": adata.copy()}  # and so does the generated code
    exec(session.to_code().replace(LOAD_PLACEHOLDER, "adata = input_adata"), namespace)
    np.testing.assert_array_equal(namespace["adata"].obs["pseudotime"], t)
    assert_same_start(namespace["adata"], session.adata, dash.dataset.adata)


def test_guided_pseudotime_counts_drop_sums_the_counts_layer():
    """Without obs["total_counts"], the dataset's counts layer, as recorded."""
    from sclab.tools.cellflow import estimate_start

    adata, _ = cycling_adata()
    raw = np.zeros(adata.shape)
    raw[:, 0] = adata.obs.pop("total_counts")
    adata.layers["raw"] = raw  # X is not counts: estimate_start would refuse it
    guide = {"path": CIRCLE, "basis": "Y_array2", "dims": [0, 1]}
    params = {"use_rep": "Y_array4", "guide": guide, "start": "Total counts drop"}
    session = Session(adata.copy(), counts_layer="raw")
    assert session.run(GP, params)["status"] == "success"
    assert session.history()[-1]["params"]["layer"] == "raw"
    code = session.to_code()
    assert 'counts_layer = "raw"' in code and "layer=counts_layer" in code

    computed = adata.copy()
    sclab.tools.cellflow.drawn_path(computed, **guide)
    sclab.tools.cellflow.pseudotime(
        computed, "Y_array4", "drawn_path", (0.0, 1.0), periodic=True, roughness=0.0
    )
    found = estimate_start(computed, layer="raw")
    record = session.adata.uns["pseudotime"]["params"]["start"]
    assert (record["offset"], record["flip"]) == (found.offset, found.flip)
    namespace = {"input_adata": adata.copy()}
    exec(code.replace(LOAD_PLACEHOLDER, "adata = input_adata"), namespace)
    np.testing.assert_array_equal(
        namespace["adata"].obs["pseudotime"], session.adata.obs["pseudotime"]
    )

    adata.layers["counts"] = adata.layers.pop("raw")  # the default: not recorded
    session = Session(adata)
    assert session.run(GP, params)["status"] == "success"
    assert "layer" not in session.history()[-1]["params"]
    assert "layer=" not in session.to_code()


def test_guided_pseudotime_start_needs_a_closed_path():
    session = Session(make_adata())
    open_path = {"path": "M1,0L0,1L-1,0L0,-1", "basis": "Y_array2", "dims": [0, 1]}
    params = {"use_rep": "Y_array4", "guide": open_path}
    assert session.panel_state(GP, params)["reason"] is None
    for start in ("Total counts drop", "Manual"):
        state = session.panel_state(GP, {**params, "start": start})
        assert state["reason"] == "Path is open · set Start to 'As drawn'"
    state = session.panel_state(GP, {"guide": None})  # start: still Manual
    assert state["reason"] is None  # make_adata's drawn path is closed
    run = {**params, "start": "As drawn"}
    assert session.run(GP, run)["status"] == "success"
    assert "start" not in session.adata.uns["pseudotime"]["params"]  # As drawn


def test_guided_pseudotime_start_plot():
    """Plot start draws the counts along the pseudotime, live; switching from
    the detected start to Manual starts from it."""
    adata, _ = cycling_adata()
    dash = SCLabDashboard(adata)
    gp = draw(dash, CIRCLE)
    figures = []
    dash.broker.subscribe("dplt_plot_figure_request", lambda **kw: figures.append(kw))
    gp.plot_start.click()  # no pseudotime yet
    assert figures == [] and gp.plot_start.description == "Plot start"

    run_steps(dash, [(GP, {"use_rep": "Y_array4", "start": "Total counts drop"})])
    record = dash.dataset.adata.uns["pseudotime"]["params"]["start"]
    gp.plot_start.click()
    assert gp.plot_start.description == "Close start plot"
    fig = figures[-1]["figure"]
    assert "confidence" in fig.layout.title.text
    assert "unclear" not in fig.layout.title.text
    cells, curve = fig.data
    assert len(cells.x) == adata.n_obs and len(curve.x) == 201
    # on the pseudotime as computed: the start (t = 0) is where the drop is
    (line,) = fig.layout.shapes
    position = (-record["offset"]) % 1 if record["flip"] else record["offset"]
    assert line.x0 == pytest.approx(position)

    n = len(figures)
    gp.variable_controls["smoothing"].value = 1e-2  # redrawn
    assert len(figures) == n + 1 and figures[-1]["figure"] is not None
    gp.variable_controls["smoothing"].value = 1e-4
    gp.variable_controls["start"].value = "Manual"
    c = gp.variable_controls
    assert (c["start_offset"].value, c["flip"].value) == pytest.approx(
        (record["offset"], record["flip"]), abs=1e-3
    )
    c["start_offset"].value = 0.25
    (line,) = figures[-1]["figure"].layout.shapes
    assert line.x0 == pytest.approx(0.75 if c["flip"].value else 0.25)

    gp.plot_start.click()  # closes it
    assert figures[-1]["figure"] is None
    assert gp.plot_start.description == "Plot start"
    assert not hasattr(gp, "estimate_start_time_button")


def test_guided_pseudotime_preview_equals_the_guides_positions():
    """The drawing's preview (from the plotter's points) and a run (from the
    recorded guide) put the cells at the same positions."""
    from sclab.tools.cellflow import drawn_path

    adata = make_adata()
    dash = SCLabDashboard(adata.copy())
    gp = draw(dash, CIRCLE)
    preview = dash.dataset.adata.obs["drawn_path"].copy()
    guide = gp.variable_controls["guide"].value
    drawn_path(adata, **guide)
    pd.testing.assert_series_equal(adata.obs["drawn_path"], preview)
    assert adata.uns["drawn_path"]["path_is_closed"]


def test_guided_pseudotime_says_why_a_guide_cannot_be_used():
    session = Session(make_adata())
    base = {"use_rep": "Y_array4"}
    for guide, reason in [
        ({"path": CIRCLE, "basis": "nope", "dims": [0, 1]}, "No representation"),
        ({"path": CIRCLE, "basis": "Y_array2", "dims": [0, 5]}, "'dims' must be"),
        ({"path": CIRCLE, "basis": None, "dims": ["time", "x"]}, "No obs column 'x'"),
        ("M0,0L1,1", "The path must be a dict"),
        ({"path": CIRCLE, "basis": "Y_array2", "dims": 5}, "The path needs 2 'dims'"),
        ({"path": CIRCLE, "basis": ["Y"], "dims": [0, 1]}, "No representation"),
        ({"path": CIRCLE, "basis": None, "dims": [[0], 1]}, "No obs column [0]"),
        ({"path": "M0,0L1,1", "basis": "Y_array2"}, "The path needs at least 2"),
        ({"path": "M0,0Lx", "basis": "Y_array2"}, "Cannot use the path:"),
    ]:
        state = session.panel_state(GP, {**base, "guide": guide})
        assert state["reason"].startswith(reason), state["reason"]
    # a repeated point (a zero-length segment) is dropped, not an error
    guide = {"path": "M1,0L0,1L0,1L-1,0L0,-1L0.5,-0.5", "basis": "Y_array2"}
    state = session.panel_state(GP, {**base, "guide": guide})
    assert state["reason"] is None and state["estimate"] is not None


def halves_adata():
    """The loop's cells, half of them all around it (even) in ``obs["half"]``."""
    adata = simple_loop_adata(n_obs=2000, n_vars=10)  # auto: 1000 cells taking part
    half = np.where(np.arange(adata.n_obs) % 2 == 0, "even", "odd")
    adata.obs["half"] = pd.Categorical(half)
    return adata, half == "even"


@pytest.mark.parametrize("method", ["Draw", "Auto"])
def test_guided_pseudotime_on_a_subset_of_cells(method):
    """Order and Fit on the cells taking part only, NaN for the others; the
    history replays it and the generated code reproduces it."""
    from sclab.tools.cellflow import apply_start, drawn_path, pseudotime

    adata, cells = halves_adata()
    order = {"order_method": method, "order_rep": "Y_array2", "order_dims": [0, 1]}
    params = {"use_rep": "Y_array4", "cells_key": "half", "cells_values": ["even"]}
    params.update(order, residue_threshold=0.5, start="Manual", start_offset=0.3)
    path = CIRCLE if method == "Draw" else "auto"
    if method == "Draw":
        params["guide"] = {"path": CIRCLE, "basis": "Y_array2", "dims": [0, 1]}
    session = Session(adata.copy())
    assert session.panel_state(GP, params)["reason"] is None
    assert session.run(GP, params)["status"] == "success"
    recorded = session.history()[-1]["params"]
    assert {k: recorded[k] for k in order} == order
    assert recorded["cells_values"] == ["even"]

    t = session.adata.obs["pseudotime"]
    assert t[~cells].isna().all() and t[cells].notna().sum() > 500
    for key in ("pseudotime_path", "pseudotime_path_derivative"):
        assert np.isnan(session.adata.obsm[key][~cells]).all()
    alone = adata[cells].copy()  # the same as on the cells taking part alone
    drawn_path(alone, path, "Y_array2", residue_threshold=0.5)
    pseudotime(alone, "Y_array4", "drawn_path", (0.0, 1.0), periodic=True, roughness=0)
    apply_start(alone, "pseudotime", 0.3, False)
    np.testing.assert_array_equal(t[cells], alone.obs["pseudotime"])

    target = Session(adata.copy())  # the history replays
    target.replay(session.history())
    np.testing.assert_array_equal(target.adata.obs["pseudotime"], t)
    code = session.to_code()
    assert 'cells = adata.obs["half"].isin(["even"]).to_numpy()' in code
    namespace = {"input_adata": adata.copy()}  # and so does the generated code
    exec(code.replace(LOAD_PLACEHOLDER, "adata = input_adata"), namespace)
    np.testing.assert_array_equal(namespace["adata"].obs["pseudotime"], t)
    for key in ("pseudotime_path", "pseudotime_path_derivative"):
        np.testing.assert_array_equal(
            namespace["adata"].obsm[key], session.adata.obsm[key]
        )
    assert_same_start(namespace["adata"], session.adata)

    del adata.obs["half"]  # a replay on data without the column says so
    with pytest.raises(RuntimeError, match="Subset by 'half' not found"):
        Session(adata).replay(session.history())


def test_guided_pseudotime_says_why_its_stages_cannot_run():
    guide = {"path": CIRCLE, "basis": "Y_array2", "dims": [0, 1]}
    auto = {"order_method": "Auto", "order_rep": "Y_array4"}
    plane = {"order_method": "Auto", "order_auto": "Principal curve"}
    plane["order_rep"] = "Y_array4"
    fit = {"order_fit_key": "grp", "order_fit_values": ["B"]}
    opened = {**plane, "order_shape": "Open"}
    root = {"root_key": "grp", "root_values": ["A"]}
    for params, reason in [
        ({"cells_key": "grp", "cells_values": []}, "No cells selected"),
        ({"cells_key": "nope"}, "Subset by 'nope' not found"),
        ({"cells_key": "grp", "cells_values": ["A", "Z"]}, "Categories 'Z' not found"),
        ({"order_rep": "Y_array4"}, "Embedding changed · redraw the path"),
        ({"order_dims": [1, 0]}, "Embedding changed · redraw the path"),
        ({"order_dims": [0, 1, 2]}, "Draw needs exactly 2 components"),
        ({"order_rep": "nope"}, "Embedding 'nope' not found"),
        ({**auto, "order_dims": [0, 1, 2]}, "Polar uses 2 components"),
        ({**auto, "order_dims": [0, 9]}, "'dims' must be 2 column positions"),
        ({"order_method": "Auto", "guide": None}, "Choose an 'Embedding'"),
        ({"cells_key": "grp", "cells_values": ["A"]}, None),
        ({**auto, "order_dims": [1, 2]}, None),  # the guide is not used
        ({**auto, "order_fit_key": "nope"}, None),  # no fit subset: not passed
        ({**auto, "order_auto": "Polar", "order_dims": [0, 1, 2]}, "Polar uses 2"),
        ({**plane, "order_dims": [0]}, "Principal curve needs 2+ components"),
        ({**plane, "order_dims": [0, 9]}, "'dims' must be 2 or more column positions"),
        ({**plane, "order_rep": "Y_array2"}, None),  # its 2 columns, all of them
        ({**plane, "order_rep": "Y_array2", "order_dims": [0, 1, 2]}, "'dims' must"),
        ({**plane, "order_rep": None, "guide": None}, "Choose an 'Embedding'"),
        ({**plane, "order_fit_key": "nope"}, "Fit subset by 'nope' not found"),
        ({**plane, **fit, "order_fit_values": ["Z"]}, "Fit categories 'Z' not found"),
        (
            {**plane, **fit, "cells_key": "grp", "cells_values": ["A"]},
            "Principal curve needs 10+ cells in the fit subset (got 0)",
        ),
        ({**plane, "order_dims": [2, 0]}, None),
        ({**plane, **fit}, None),
        ({**plane, "root_key": "nope"}, None),  # Closed: no start cells passed
        ({**opened, **fit}, None),
        ({**opened, "root_key": "nope"}, "Start at 'nope' not found"),
        ({**opened, **root, "root_values": ["Z"]}, "Start categories 'Z' not found"),
        ({**opened, **root}, None),
        ({**opened, "root_key": "grp"}, None),  # no start categories: allowed
        ({**opened, "start": "Manual"}, "Path is open · set Start to 'As drawn'"),
        ({**opened, "order_dims": [0]}, "Principal curve needs 2+ components"),
    ]:
        base = {"use_rep": "Y_array4", "guide": guide}
        got = Session(make_adata()).panel_state(GP, {**base, **params})["reason"]
        assert got is None if reason is None else str(got).startswith(reason), got


def selection_adata():
    """``halves_adata`` with ``obs["total_counts"]`` and ``obs["big"]`` (the
    cells of total_counts >= 5, as a category)."""
    adata, even = halves_adata()
    adata.obs["total_counts"] = (np.arange(adata.n_obs) % 10).astype(float)
    big = adata.obs["total_counts"] >= 5
    adata.obs["big"] = pd.Categorical(np.where(big, "yes", "no"))
    return adata, even, big.to_numpy()


GP_ORDER = {"order_method": "Draw", "order_rep": "Y_array2", "order_dims": [0, 1]}
GP_ORDER |= {"guide": {"path": CIRCLE, "basis": "Y_array2", "dims": [0, 1]}}
GP_ORDER |= {"use_rep": "Y_array4", "residue_threshold": 0.5}
BIG = {"filters": {"total_counts": {"ge": 5}}}


def test_guided_pseudotime_cells_selection_equals_the_subset_by_a_column():
    """``cells_selection`` {filters ge} takes the same cells as ``cells_key``;
    with it, the subset is the intersection; no selection records nothing new;
    the history replays and the generated code reproduces it."""
    adata, even, big = selection_adata()
    column = {"cells_key": "big", "cells_values": ["yes"]}
    by_column = Session(adata.copy())
    assert by_column.run(GP, {**GP_ORDER, **column})["status"] == "success"
    assert "cells_selection" not in by_column.history()[-1]["params"]
    t = by_column.adata.obs["pseudotime"]
    assert t[~big].isna().all() and t[big].notna().sum() > 100

    session = Session(adata.copy())
    assert session.panel_state(GP, {**GP_ORDER, "cells_selection": BIG})["reason"] is None
    assert session.run(GP, {**GP_ORDER, "cells_selection": BIG})["status"] == "success"
    recorded = session.history()[-1]["params"]
    assert recorded["cells_selection"] == BIG and recorded["cells_key"] is None
    np.testing.assert_array_equal(session.adata.obs["pseudotime"], t)
    np.testing.assert_array_equal(
        session.adata.obsm["pseudotime_path"], by_column.adata.obsm["pseudotime_path"]
    )

    both = {"cells_key": "half", "cells_values": ["even"], "cells_selection": BIG}
    session.run(GP, {**GP_ORDER, **both})
    keep = big & even  # the intersection
    t_both = session.adata.obs["pseudotime"]
    assert t_both[~keep].isna().all() and t_both[keep].notna().sum() > 100

    target = Session(adata.copy())  # the history replays
    target.replay(session.history())
    np.testing.assert_array_equal(target.adata.obs["pseudotime"], t_both)
    code = session.to_code()
    assert "mask = adata.obs[\"total_counts\"] >= 5" in code
    assert "dashboard.h5ad" not in code  # code-only: no saved adata needed
    out = exec_code(code, adata.copy())
    np.testing.assert_array_equal(out.obs["pseudotime"], t_both)
    assert out.obs["pseudotime"].notna().sum() == t_both.notna().sum()


def test_guided_pseudotime_cells_selection_not():
    """``{"not": {ge 5}}`` takes the other cells; the history replays and the
    generated code reproduces it; an empty ``not`` is a reason."""
    adata, _, big = selection_adata()
    session = Session(adata.copy())
    empty = {**GP_ORDER, "cells_selection": {"not": {}}}
    assert "not: takes a selection" in session.panel_state(GP, empty)["reason"]
    params = {**GP_ORDER, "cells_selection": {"not": {"not": BIG}}}
    assert session.run(GP, params)["status"] == "success"
    assert session.history()[-1]["params"]["cells_selection"] == {"not": {"not": BIG}}
    t = session.adata.obs["pseudotime"]
    assert t[~big].isna().all() and t[big].notna().sum() > 100
    target = Session(adata.copy())
    target.replay(session.history())
    np.testing.assert_array_equal(target.adata.obs["pseudotime"], t)
    out = exec_code(session.to_code(), adata.copy())
    np.testing.assert_array_equal(out.obs["pseudotime"], t)


def test_guided_pseudotime_cells_selection_mask_replays_from_the_history():
    """A stored mask id is recorded as ``{"id", "n_obs", "bits"}``; the history
    replays it on data without ``uns`` selections, the code reads the saved adata."""
    adata, _, big = selection_adata()
    session = Session(adata.copy())
    mask_id = session.store_selection(big)
    for params in (  # the actions take it too
        {**GP_ORDER, "cells_selection": {"mask": mask_id}},
        {**GP_ORDER, "cells_selection": {"mask": mask_id, "n": int(big.sum())}},
    ):
        assert session.panel_state(GP, params)["reason"] is None
        assert session.run_action(GP, "preview_order", params) == {"plot": None}
        assert session.adata.obs["drawn_path"][~big].isna().all()
        assert session.history() == []
    assert session.run(GP, params)["status"] == "success"
    recorded = session.history()[-1]["params"]["cells_selection"]
    assert set(recorded["mask"]) == {"id", "n_obs", "bits"}
    assert recorded["mask"]["id"] == mask_id and recorded["mask"]["n_obs"] == adata.n_obs
    t = session.adata.obs["pseudotime"]
    assert t[~big].isna().all() and t[big].notna().sum() > 100

    fresh = Session(adata.copy())  # no uns selections: the history alone
    assert "selections" not in fresh.adata.uns.get("sclab", {})
    fresh.replay(session.history())
    np.testing.assert_array_equal(fresh.adata.obs["pseudotime"], t)
    code = fresh.to_code()
    assert "dashboard.h5ad" in code and f'["{mask_id}"]["mask"]' in code
    out = exec_code(code, adata.copy(), saved=fresh.adata)
    np.testing.assert_array_equal(out.obs["pseudotime"], t)

    other = Session(adata[:100].copy())  # a stale mask is a reason, nothing is recorded
    reason = other.panel_state(GP, {**GP_ORDER, "cells_selection": recorded})["reason"]
    assert reason == f"mask was made on {adata.n_obs} cells, data has 100"
    with pytest.raises(ValueError, match="data has 100"):
        other.run(GP, {**GP_ORDER, "cells_selection": recorded})
    assert other.history() == []


def test_guided_pseudotime_selection_previews_equal_the_subset_by_a_column():
    adata, _, big = selection_adata()
    params = {**GP_ORDER, "order_method": "Auto", "min_snr": 0.5}
    previews = []
    for subset in ({"cells_key": "big", "cells_values": ["yes"]}, {"cells_selection": BIG}):
        session = Session(adata.copy())
        session.run_action(GP, "preview_order", {**params, **subset})
        session.run_action(GP, "preview_fits", {**params, **subset})
        previews.append((session.adata.obs["drawn_path"], session.panel_state(GP)))
    (order, state), (order_s, state_s) = previews
    pd.testing.assert_series_equal(order, order_s)
    assert order[~big].isna().all() and order[big].notna().sum() > 100
    assert state["polar_fit"] == state_s["polar_fit"]
    assert state["fit_preview"] == state_s["fit_preview"]


def test_guided_pseudotime_order_fit_selection_equals_the_fit_subset():
    adata, _, big = selection_adata()
    params = {"use_rep": "Y_array4", "order_method": "Auto", "order_rep": "Y_array4"}
    params |= {"order_auto": "Principal curve", "start": "Manual", "start_offset": 0.3}
    by_column = Session(adata.copy())
    fit = {"order_fit_key": "big", "order_fit_values": ["yes"]}
    assert by_column.run(GP, {**params, **fit})["status"] == "success"
    session = Session(adata.copy())
    selection = {"order_fit_selection": BIG}
    assert session.run(GP, {**params, **selection})["status"] == "success"
    assert session.history()[-1]["params"]["order_fit_selection"] == BIG
    for key in ("drawn_path", "pseudotime"):
        np.testing.assert_array_equal(
            session.adata.obs[key], by_column.adata.obs[key]
        )
    assert session.adata.obs["drawn_path"].notna().all()  # every cell gets an order

    target = Session(adata.copy())
    target.replay(session.history())
    np.testing.assert_array_equal(
        target.adata.obs["pseudotime"], session.adata.obs["pseudotime"]
    )
    code = session.to_code()
    assert "fit_cells = np.array(mask, dtype=bool)" in code
    out = exec_code(code, adata.copy())
    np.testing.assert_array_equal(
        out.obs["pseudotime"], session.adata.obs["pseudotime"]
    )

    # with the fit subset by a column too: the intersection
    both = {**selection, "order_fit_key": "half", "order_fit_values": ["even"]}
    state = Session(adata.copy()).panel_state(GP, {**params, **both})
    assert state["reason"] is None
    # Polar ignores it, as the fit subset
    polar = {**params, "order_auto": "Polar", "order_rep": "Y_array2"}
    assert Session(adata.copy()).panel_state(GP, {**polar, **selection})["reason"] is None


def test_guided_pseudotime_records_order_fit_selection_only_for_principal_curve():
    adata, _, _ = selection_adata()
    params = {"use_rep": "Y_array4", "order_method": "Auto", "start": "Manual"}
    params |= {"start_offset": 0.3, "order_fit_selection": BIG}
    polar = {"order_auto": "Polar", "order_rep": "Y_array2"}
    curve = {"order_auto": "Principal curve", "order_rep": "Y_array4"}
    for order, recorded in ((polar, False), (curve, True)):
        session = Session(adata.copy())
        assert session.run(GP, {**params, **order})["status"] == "success"
        assert ("order_fit_selection" in session.history()[-1]["params"]) is recorded


def test_guided_pseudotime_says_why_a_selection_cannot_be_used():
    adata, _, _ = selection_adata()
    plane = {"use_rep": "Y_array4", "order_method": "Auto", "order_rep": "Y_array4"}
    plane["order_auto"] = "Principal curve"
    stale = {"id": "sel1", "n_obs": 7, "bits": "AA=="}
    for params, reason in [
        ({"cells_selection": {"filters": {"total_counts": {"ge": 99}}}}, "No cells selected"),
        ({"cells_selection": {"filters": {"nope": {"ge": 1}}}}, "column 'nope' not in adata.obs"),
        ({"cells_selection": {"mask": "sel9"}}, "selection 'sel9' not in adata.uns"),
        ({"cells_selection": {"mask": stale}}, f"mask was made on 7 cells, data has {adata.n_obs}"),
        ({"cells_selection": {}}, None),  # picks nothing: all cells
        ({"cells_selection": None}, None),
        (  # the empty intersection with the subset by a column
            {
                "cells_key": "half",
                "cells_values": ["even"],
                "cells_selection": {"filters": {"half": {"isin": ["odd"]}}},
            },
            "No cells selected",
        ),
        (
            {**plane, "order_fit_selection": {"filters": {"total_counts": {"ge": 99}}}},
            "Principal curve needs 10+ cells in the fit subset (got 0)",
        ),
        (
            {**plane, "order_fit_selection": {"filters": {"nope": {"ge": 1}}}},
            "column 'nope' not in adata.obs",
        ),
        ({**plane, "order_fit_selection": {"filters": {"total_counts": {"ge": 5}}}}, None),
    ]:
        base = {"guide": GP_ORDER["guide"], "use_rep": "Y_array4"}
        got = Session(adata.copy()).panel_state(GP, {**base, **params})["reason"]
        assert got is None if reason is None else str(got).startswith(reason), got
    session = Session(adata.copy())
    with pytest.raises(ValueError, match="No cells selected"):
        session.run(GP, {**GP_ORDER, "cells_selection": {"filters": {"total_counts": {"ge": 99}}}})
    assert session.history() == []


def test_guided_pseudotime_principal_curve(monkeypatch):
    """Auto's Principal curve orders the cells in 3 components, fitted to its
    fit subset (shown only for it); a run reuses the order while it is the same;
    the history replays it and the generated code reproduces it."""
    import sclab.tools.cellflow as cellflow
    import sclab.tools.cellflow._drawn_path as drawn_path_module

    adata, even = halves_adata()
    params = {"use_rep": "Y_array4", "order_method": "Auto"}
    params["order_auto"] = "Principal curve"
    params.update(order_rep="Y_array4", order_fit_key="half")
    params.update(order_fit_values=["even"], start="Manual", start_offset=0.3)
    session = Session(adata.copy())
    state = session.panel_state(GP, params)
    assert state["reason"] is None
    assert state["params"]["order_fit_values"]["visible"]
    assert state["params"]["order_method"]["options"] == [
        ["Draw", "Draw"],
        ["Auto", "Auto"],
    ]
    method = state["params"]["order_auto"]
    assert method["options"] == [
        ["Polar", "Polar"],
        ["Principal curve", "Principal curve"],
    ]
    assert method["visible"] and method["value"] == "Principal curve"
    for other in ({"order_auto": "Polar"}, {"order_method": "Draw"}):
        hidden = session.panel_state(GP, {**params, **other})["params"]
        assert not hidden["order_fit_key"]["visible"]
        assert not hidden["order_fit_values"]["visible"]
    draw = session.panel_state(GP, {**params, "order_method": "Draw"})["params"]
    assert not draw["order_auto"]["visible"]

    calls = []
    original, inner = cellflow.drawn_path, drawn_path_module._drawn_path
    wrapped = lambda *a, **k: calls.append(1) or inner(*a, **k)
    monkeypatch.setattr(drawn_path_module, "_drawn_path", wrapped)
    assert session.run(GP, params)["status"] == "success"
    loop = session.panel_state(GP)["loop_fit"]
    assert session.run(GP, {**params, "residue_threshold": 0.5})["status"] == "success"
    assert len(calls) == 1  # the order is reused: no distance filter
    assert session.panel_state(GP)["loop_fit"] == loop  # and its curve
    recorded = session.history()[-1]["params"]
    assert recorded["order_dims"] == [0, 1, 2]
    fit = (recorded["order_fit_key"], recorded["order_fit_values"])
    assert fit == ("half", ["even"])

    expected = adata.copy()
    original(expected, "principal_curve", "Y_array4", [0, 1, 2], fit_cells=even)
    order = session.adata.obs["drawn_path"]
    np.testing.assert_array_equal(order, expected.obs["drawn_path"])
    assert order.notna().all() and session.adata.uns["drawn_path"]["path_is_closed"]

    t = session.adata.obs["pseudotime"]
    target = Session(adata.copy())  # the history replays
    target.replay(session.history())
    np.testing.assert_array_equal(target.adata.obs["pseudotime"], t)
    code = session.to_code()
    assert 'fit_cells = adata.obs["half"].isin(["even"]).to_numpy()' in code
    namespace = {"input_adata": adata.copy()}  # and so does the generated code
    exec(code.replace(LOAD_PLACEHOLDER, "adata = input_adata"), namespace)
    np.testing.assert_array_equal(namespace["adata"].obs["pseudotime"], t)
    assert_same_start(namespace["adata"], session.adata)


def test_guided_pseudotime_principal_curve_searches_the_first_10_columns():
    """Without ``order_dims``, Principal curve searches the first 10 columns
    (recorded); its curve is in ``panel_state()["loop_fit"]`` until an Order
    of another method; the history and the generated code reproduce the
    order exactly."""
    adata = simple_loop_adata(n_obs=1000, n_vars=10)
    noise = np.random.default_rng(0).normal(size=(adata.n_obs, 9)) * 0.1
    adata.obsm["wide"] = np.c_[noise[:, :3], adata.obsm["Y_array4"], noise[:, 3:]]
    params = {"use_rep": "Y_array4", "order_method": "Auto", "order_rep": "wide"}
    params["order_auto"] = "Principal curve"
    session = Session(adata.copy())
    assert session.panel_state(GP, params)["loop_fit"] is None
    assert session.run(GP, params)["status"] == "success"
    assert session.history()[-1]["params"]["order_dims"] == list(range(10))
    loop = session.panel_state(GP)["loop_fit"]
    assert (loop["rep"], loop["columns"]) == ("wide", list(range(10)))
    assert set(loop["plane"]) <= {3, 4, 5} and set(loop["plane"]) <= set(loop["dims"])
    curve, axes = np.array(loop["curve"]), np.array(loop["axes"])
    assert curve.shape == (256, 10) and axes.shape == (2, 10)
    assert np.isfinite(curve).all() and np.isfinite(axes).all()
    # display-only: 4 significant digits, so the JSON stays small
    assert all(float(f"{v:.4g}") == v for v in np.r_[curve.ravel(), axes.ravel(), loop["centre"]])
    assert len(json.dumps(loop)) < 26_000, len(json.dumps(loop))

    order = session.adata.obs["drawn_path"]
    target = Session(adata.copy())  # the history replays it
    target.replay(session.history())
    np.testing.assert_array_equal(target.adata.obs["drawn_path"], order)
    assert target.panel_state(GP)["loop_fit"] == loop
    namespace = {"input_adata": adata.copy()}  # and so does the generated code
    exec(session.to_code().replace(LOAD_PLACEHOLDER, "adata = input_adata"), namespace)
    np.testing.assert_array_equal(namespace["adata"].obs["drawn_path"], order)
    np.testing.assert_array_equal(
        namespace["adata"].obs["pseudotime"], session.adata.obs["pseudotime"]
    )

    polar = {**params, "order_auto": "Polar", "order_rep": "Y_array2"}
    assert session.run(GP, polar)["status"] == "success"
    assert session.panel_state(GP)["loop_fit"] is None


def open_adata(n_obs=1000):
    """simple_loop_adata's cells with an open U in ``obsm["U"]`` (10 dims),
    its thirds along it in ``obs["stage"]``: ``(adata, truth)``."""
    adata = simple_loop_adata(n_obs=n_obs, n_vars=10)
    X, truth = u_shape(n_obs)
    adata.obsm["U"] = X
    adata.obs["stage"] = pd.cut(truth, 3, labels=["early", "mid", "late"])
    return adata, truth


def test_session_run_reports_open_principal_curve_progress():
    """``Session.run(progress=...)`` is called as ``(i, 3)`` after each of
    Open's 3 initialisations; the results and the history are those of a run
    without it, and the step keeps no callback afterwards."""
    adata, _ = open_adata(600)
    params = {"use_rep": "U", "order_method": "Auto", "order_rep": "U"}
    params |= {"order_auto": "Principal curve", "order_shape": "Open"}
    calls = []
    with_progress = Session(adata.copy())
    entry = with_progress.run(GP, params, progress=lambda i, n: calls.append((i, n)))
    assert calls == [(1, 3), (2, 3), (3, 3)]
    assert with_progress._step(GP)._progress is None
    plain = Session(adata.copy())
    assert plain.run(GP, params)["params"] == entry["params"]
    np.testing.assert_array_equal(
        with_progress.adata.obs["drawn_path"], plain.adata.obs["drawn_path"]
    )
    assert with_progress.to_code() == plain.to_code()


def test_guided_pseudotime_principal_curve_open(monkeypatch):
    """Principal curve's Shape: Closed (default) or Open, an open order in
    the first 10 columns (recorded), not periodic, its curve in
    ``panel_state()["path_fit"]``; Start at (Open only) sets its direction
    without refitting; the history replays it and the generated code
    reproduces it."""
    from scipy.stats import spearmanr

    import sclab.tools.cellflow._drawn_path as drawn_path_module
    from sclab.methods import GuidedPseudotime

    labels = {p.name: p.label for p in GuidedPseudotime.params}
    assert labels["order_shape"] == "Shape"
    assert (labels["root_key"], labels["root_values"]) == ("Start at", "Start categories")

    adata, truth = open_adata()
    params = {"use_rep": "U", "order_method": "Auto", "order_rep": "U"}
    params["order_auto"] = "Principal curve"
    session = Session(adata.copy())
    state = session.panel_state(GP, params)["params"]
    shape = state["order_shape"]
    assert shape["visible"] and shape["value"] == "Closed"
    assert shape["options"] == [["Closed", "Closed"], ["Open", "Open"]]
    assert not state["root_key"]["visible"] and not state["root_values"]["visible"]
    for other in ({"order_auto": "Polar"}, {"order_method": "Draw"}):
        assert not session.panel_state(GP, {**params, **other})["params"]["order_shape"][
            "visible"
        ]
    opened = {**params, "order_shape": "Open"}
    state = session.panel_state(GP, opened)
    assert state["reason"] is None
    assert state["params"]["root_key"]["visible"]
    assert not state["params"]["root_values"]["visible"]
    early = {**opened, "root_key": "stage", "root_values": ["early"]}
    state = session.panel_state(GP, early)["params"]["root_values"]
    assert state["visible"] and state["options"][0] == ["early", "early"]

    closed = {**params, "order_shape": "Closed"}  # panel_state kept Open
    assert session.run(GP, closed)["status"] == "success"
    recorded = session.history()[-1]["params"]
    assert recorded["order_shape"] == "Closed" and recorded["periodic"]
    state = session.panel_state(GP)
    assert state["loop_fit"] is not None and state["path_fit"] is None

    calls = []
    inner = drawn_path_module._drawn_path
    wrapped = lambda *a, **k: calls.append(1) or inner(*a, **k)
    monkeypatch.setattr(drawn_path_module, "_drawn_path", wrapped)
    assert session.run(GP, early)["status"] == "success"  # Open
    recorded = session.history()[-1]["params"]
    assert recorded["order_shape"] == "Open" and not recorded["periodic"]
    assert recorded["order_dims"] == list(range(10))
    assert (recorded["root_key"], recorded["root_values"]) == ("stage", ["early"])
    assert not session.adata.uns["drawn_path"]["path_is_closed"]
    order = session.adata.obs["drawn_path"].to_numpy()
    assert spearmanr(order, truth)[0] > 0.95  # starts at the early cells
    assert spearmanr(session.adata.obs["pseudotime"], truth)[0] > 0.95
    state = session.panel_state(GP)
    assert state["loop_fit"] is None
    path = state["path_fit"]
    assert set(path) == {"rep", "columns", "dims", "curve", "init"}
    assert (path["rep"], path["columns"], path["dims"]) == ("U", [*range(10)], [*range(10)])
    curve = np.array(path["curve"])
    assert curve.shape == (256, 10) and np.isfinite(curve).all()
    assert all(float(f"{v:.4g}") == v for v in curve.ravel())  # display-only
    assert path["init"] in ("diffusion", "geodesic_km", "robust_pc")

    late = {**early, "root_values": ["late"]}
    assert session.run(GP, late)["status"] == "success"
    assert len(calls) == 1  # the order is reused: only its direction changes
    np.testing.assert_array_equal(session.adata.obs["drawn_path"], 1 - order)
    assert session.panel_state(GP)["path_fit"]["curve"] == path["curve"][::-1]

    t = session.adata.obs["pseudotime"]
    target = Session(adata.copy())  # the history replays
    target.replay(session.history())
    np.testing.assert_array_equal(target.adata.obs["drawn_path"], 1 - order)
    np.testing.assert_array_equal(target.adata.obs["pseudotime"], t)
    assert target.panel_state(GP)["path_fit"] == session.panel_state(GP)["path_fit"]
    code = session.to_code()
    assert 'root_cells = adata.obs["stage"].isin(["late"]).to_numpy()' in code
    assert '"principal_curve_open"' in code and "root_cells=root_cells" in code
    namespace = {"input_adata": adata.copy()}  # and so does the generated code
    exec(code.replace(LOAD_PLACEHOLDER, "adata = input_adata"), namespace)
    np.testing.assert_array_equal(namespace["adata"].obs["drawn_path"], 1 - order)
    np.testing.assert_array_equal(namespace["adata"].obs["pseudotime"], t)
    for key in ("pseudotime_path", "pseudotime_path_derivative"):
        np.testing.assert_array_equal(
            namespace["adata"].obsm[key], session.adata.obsm[key]
        )

    polar = {**params, "order_auto": "Polar", "order_rep": "Y_array2"}
    polar["order_dims"] = [0, 1]
    assert session.run(GP, polar)["status"] == "success"
    assert session.panel_state(GP)["path_fit"] is None

    del adata.obs["stage"]  # a replay on data without the column says so
    with pytest.raises(RuntimeError, match="Start at 'stage' not found"):
        Session(adata).replay(session.history()[:-1])


def test_guided_pseudotime_principal_curve_without_order_shape_is_closed():
    """A history from before ``order_shape`` replays as Closed, bit for bit;
    so does the generated code."""
    adata, _ = halves_adata()
    params = {"use_rep": "Y_array4", "order_method": "Auto", "order_rep": "Y_array4"}
    params.update(order_auto="Principal curve", order_dims=[0, 1, 2])
    session = Session(adata.copy())
    assert session.run(GP, params)["status"] == "success"
    entry = session.history()[-1]
    new = ("order_shape", "root_key", "root_values")
    recorded = {k: v for k, v in entry["params"].items() if k not in new}
    target = Session(adata.copy())
    target.replay([{**entry, "params": recorded}])
    assert target.history()[-1]["params"]["order_shape"] == "Closed"
    for key in ("drawn_path", "pseudotime"):
        np.testing.assert_array_equal(target.adata.obs[key], session.adata.obs[key])
    assert target.adata.uns["drawn_path"]["path_is_closed"]
    assert target.panel_state(GP)["loop_fit"] == session.panel_state(GP)["loop_fit"]
    assert target.to_code() == session.to_code()
    assert "principal_curve_open" not in session.to_code()


def test_guided_pseudotime_auto_ignores_the_fit_subset():
    """Polar's order and record are those of a run without Principal curve's
    params."""
    adata, _ = halves_adata()
    params = {"use_rep": "Y_array4", "order_method": "Auto", "order_rep": "Y_array2"}
    plain = Session(adata.copy())
    assert plain.run(GP, params)["status"] == "success"
    fit = {"order_fit_key": "half", "order_fit_values": ["even"]}
    session = Session(adata.copy())
    assert session.run(GP, {**params, **fit})["status"] == "success"
    assert session.history()[-1]["params"]["order_fit_key"] is None
    for key in ("drawn_path", "pseudotime"):
        np.testing.assert_array_equal(session.adata.obs[key], plain.adata.obs[key])
    assert session.to_code() == plain.to_code()


def test_guided_pseudotime_auto_without_order_auto_is_polar():
    """A history from before ``order_auto`` (``order_method="Auto"`` only)
    replays as Polar, bit for bit; so does the generated code."""
    from sclab.tools.cellflow import drawn_path

    adata, _ = halves_adata()
    params = {"use_rep": "Y_array4", "order_method": "Auto", "order_rep": "Y_array2"}
    old = Session(adata.copy())
    assert old.run(GP, params)["status"] == "success"
    assert old.history()[-1]["params"]["order_auto"] == "Polar"
    polar = Session(adata.copy())
    assert polar.run(GP, {**params, "order_auto": "Polar"})["status"] == "success"
    expected = adata.copy()
    drawn_path(expected, "auto", "Y_array2", [0, 1])
    for key in ("drawn_path", "pseudotime"):
        np.testing.assert_array_equal(polar.adata.obs[key], old.adata.obs[key])
    np.testing.assert_array_equal(
        old.adata.obs["drawn_path"], expected.obs["drawn_path"]
    )
    entry = old.history()[-1]
    recorded = {k: v for k, v in entry["params"].items() if k != "order_auto"}
    target = Session(adata.copy())
    target.replay([{**entry, "params": recorded}])
    assert target.history()[-1]["params"]["order_auto"] == "Polar"
    np.testing.assert_array_equal(
        target.adata.obs["pseudotime"], old.adata.obs["pseudotime"]
    )
    assert target.to_code() == old.to_code() == polar.to_code()
    assert "principal_curve" not in old.to_code()


def test_guided_pseudotime_old_history_orders_on_its_guide():
    """An entry without order_rep/order_dims (before them) takes its guide's."""
    session = Session(make_adata())
    guide = {"path": CIRCLE, "basis": "Y_array2", "dims": [1, 0]}
    entry = session.run(GP, {"use_rep": "Y_array4", "guide": guide})
    assert entry["status"] == "success"
    params = entry["params"]
    assert (params["order_method"], params["order_rep"]) == ("Draw", "Y_array2")
    assert params["order_dims"] == [1, 0]
    old = {k: v for k, v in params.items() if not k.startswith(("order_", "cells_"))}
    target = Session(make_adata())
    target.replay([{**entry, "params": old}])
    assert target.history()[-1]["params"]["order_dims"] == [1, 0]
    np.testing.assert_array_equal(
        target.adata.obs["pseudotime"], session.adata.obs["pseudotime"]
    )


def test_guided_pseudotime_reruns_only_the_stages_changed(monkeypatch):
    """Changing Start does not refit nor redo Order; changing Fit does not
    redo Order; the results are those of a run from scratch, bit for bit."""
    import sclab.tools.cellflow as cellflow
    import sclab.tools.cellflow._drawn_path as drawn_path_module

    calls = []
    for module, name, label in [
        (drawn_path_module, "_drawn_path", "drawn_path"),
        (cellflow, "pseudotime", "pseudotime"),
    ]:
        original = getattr(module, name)
        wrapped = lambda *a, _f=original, _n=label, **k: calls.append(_n) or _f(*a, **k)
        monkeypatch.setattr(module, name, wrapped)

    adata, _ = cycling_adata()
    adata.obs["grp"] = pd.cut(adata.obs["time"], bins=3, labels=["A", "B", "C"])
    guide = {"path": CIRCLE, "basis": "Y_array2", "dims": [0, 1]}
    params = {"use_rep": "Y_array4", "guide": guide, "cells_key": "grp"}
    session = Session(adata.copy())
    for change, stages in [
        ({}, ["drawn_path", "pseudotime"]),
        ({"start": "Manual", "start_offset": 0.3, "flip": True}, []),
        ({"start": "Total counts drop"}, []),
        ({"roughness": 0.5}, ["pseudotime"]),
        ({"start": "As drawn"}, []),
        ({"cells_values": ["A", "B"]}, ["drawn_path", "pseudotime"]),
        ({"residue_threshold": 0.5}, ["drawn_path", "pseudotime"]),
    ]:
        params.update(change)
        calls.clear()
        assert session.run(GP, params)["status"] == "success"
        assert calls == stages, change
        scratch = Session(adata.copy())
        assert scratch.run(GP, params)["status"] == "success"
        assert_same_adata(session.adata, scratch.adata)
        for key in ("drawn_path", "pseudotime", "pseudotime_path_residue"):
            np.testing.assert_array_equal(
                session.adata.obs[key], scratch.adata.obs[key], err_msg=key
            )
        for key in ("pseudotime_path", "pseudotime_path_derivative"):
            np.testing.assert_array_equal(
                session.adata.obsm[key], scratch.adata.obsm[key], err_msg=key
            )
        assert_same_start(session.adata, scratch.adata)


def test_guided_pseudotime_previews(monkeypatch):
    """``preview_order`` runs stages Cells and Order as a run does (sharing its
    Order cache) and ``preview_fits`` fits along that order, both recording
    no history; their results are in ``panel_state``; a run afterwards gives
    the results, history and code of a run without them."""
    import sclab.tools.cellflow._drawn_path as drawn_path_module

    adata, _ = halves_adata()
    params = {"use_rep": "Y_array4", "order_method": "Auto", "order_rep": "Y_array2"}
    params |= {"cells_key": "half", "cells_values": ["even"], "min_snr": 0.5}
    session = Session(adata.copy())
    state = session.panel_state(GP, params)
    assert state["actions"]["preview_order"]["enabled"]
    fits = state["actions"]["preview_fits"]
    assert (fits["enabled"], fits["tooltip"]) == (False, "Preview the order first")
    with pytest.raises(ValueError, match="Preview the order first"):
        session.run_action(GP, "preview_fits")
    assert state["polar_fit"] is None and state["fit_preview"] is None
    no_cells = session.panel_state(GP, {**params, "cells_values": []})["actions"]
    assert no_cells["preview_order"] == {"enabled": False, "tooltip": "No cells selected"}

    calls = []
    inner = drawn_path_module._drawn_path
    wrapped = lambda *a, **k: calls.append(1) or inner(*a, **k)
    monkeypatch.setattr(drawn_path_module, "_drawn_path", wrapped)
    assert session.run_action(GP, "preview_order", params) == {"plot": None}
    assert session.history() == [] and "pseudotime" not in session.adata.obs
    preview = session.adata.obs["drawn_path"].copy()
    polar = session.panel_state(GP)["polar_fit"]
    assert set(polar) == {"rep", "columns", "centre", "curve", "zero_angle", "direction"}
    assert (polar["rep"], polar["columns"]) == ("Y_array2", [0, 1])
    assert (polar["zero_angle"], polar["direction"]) == ([1.0, 0.0], "counterclockwise")
    curve = np.array(polar["curve"])
    assert curve.shape == (256, 2) and len(polar["centre"]) == 2
    assert all(float(f"{v:.4g}") == v for v in np.r_[curve.ravel(), polar["centre"]])

    state = session.panel_state(GP)
    assert state["actions"]["preview_fits"]["enabled"]
    assert session.run_action(GP, "preview_fits") == {"plot": None}
    assert session.history() == [] and "pseudotime" not in session.adata.obs
    pd.testing.assert_series_equal(session.adata.obs["drawn_path"], preview)
    fit = session.panel_state(GP)["fit_preview"]
    n = adata.obsm["Y_array4"].shape[1]
    assert (fit["rep"], fit["columns"]) == ("Y_array4", [f"Dim {i + 1}" for i in range(n)])
    assert len(fit["t"]) == 101 and (fit["t"][0], fit["t"][-1]) == (0.0, 1.0)
    assert np.array(fit["curves"]).shape == (101, n) and len(fit["snr"]) == n
    assert fit["min_snr"] == 0.5
    assert fit["kept"] == [s >= 0.5 for s in fit["snr"]] and 0 < sum(fit["kept"]) < n
    rounded = np.r_[fit["t"], np.ravel(fit["curves"]), fit["snr"]]
    assert all(float(f"{v:.4g}") == v for v in rounded)

    assert session.run(GP, params)["status"] == "success"
    assert len(calls) == 1  # the run reuses the preview's order
    state = session.panel_state(GP)
    assert state["fit_preview"] is None and state["polar_fit"] == polar
    pd.testing.assert_series_equal(session.adata.obs["drawn_path"], preview)
    scratch = Session(adata.copy())
    assert scratch.run(GP, params)["status"] == "success"
    assert_same_adata(session.adata, scratch.adata)
    for key in ("drawn_path", "pseudotime"):
        np.testing.assert_array_equal(session.adata.obs[key], scratch.adata.obs[key])
    assert without_time(session.history()) == without_time(scratch.history())
    assert session.to_code() == scratch.to_code()

    session.run_action(GP, "preview_fits")  # a new order makes it stale
    curve = {**params, "order_auto": "Principal curve", "order_rep": "Y_array4"}
    session.run_action(GP, "preview_order", curve)
    state = session.panel_state(GP)
    assert state["fit_preview"] is None and state["polar_fit"] is None
    assert state["loop_fit"] is not None and len(session.history()) == 1


def test_guided_pseudotime_preview_order_open_with_its_start():
    """Open with Start at: ``preview_order`` gives the run's order (the
    direction too) and reports progress as ``Session.run`` does."""
    adata, _ = open_adata(600)
    params = {"use_rep": "U", "order_method": "Auto", "order_rep": "U"}
    params |= {"order_auto": "Principal curve", "order_shape": "Open"}
    params |= {"root_key": "stage", "root_values": ["late"]}
    calls = []
    session = Session(adata.copy())
    progress = lambda i, n: calls.append((i, n))
    result = session.run_action(GP, "preview_order", params, progress=progress)
    assert result == {"plot": None}
    assert calls == [(1, 3), (2, 3), (3, 3)]
    assert session._step(GP)._progress is None and session.history() == []
    scratch = Session(adata.copy())
    assert scratch.run(GP, params)["status"] == "success"
    np.testing.assert_array_equal(
        session.adata.obs["drawn_path"], scratch.adata.obs["drawn_path"]
    )
    assert session.adata.uns["drawn_path"] == scratch.adata.uns["drawn_path"]
    assert session.panel_state(GP)["path_fit"] == scratch.panel_state(GP)["path_fit"]
    assert session.panel_state(GP)["polar_fit"] is None


def test_guided_pseudotime_dashboard_previews_the_subset():
    """The drawing's preview and the Signal plot use the cells taking part."""
    from sclab.tools.cellflow import drawn_path

    adata = make_adata()
    cells = adata.obs["grp"].isin(["A", "B"]).to_numpy()
    dash = SCLabDashboard(adata.copy())
    controls = dash.processor.steps[GP].variable_controls
    controls["cells_key"].value = "grp"
    assert controls["cells_values"].value == ("A", "B", "C")  # all, by default
    controls["cells_values"].value = ("A", "B")
    gp = draw(dash, CIRCLE)
    preview = dash.dataset.adata.obs["drawn_path"].copy()
    drawn_path(adata, **gp.variable_controls["guide"].value, cells=cells)
    pd.testing.assert_series_equal(adata.obs["drawn_path"], preview)
    assert preview[~cells].isna().all() and preview[cells].notna().any()

    figures = []
    dash.broker.subscribe("dplt_plot_figure_request", lambda **kw: figures.append(kw))
    gp.variable_controls["use_rep"].value = "Y_array4"
    gp.plot_signal.click()
    traces = [t for t in figures[-1]["figure"].data if t.hovertext is not None]
    shown = {name for trace in traces for name in trace.hovertext}
    assert shown and shown <= set(adata.obs_names[cells])
    controls["cells_values"].value = ("A",)  # closes the plot, previews again
    assert figures[-1]["figure"] is None
    preview = dash.dataset.adata.obs["drawn_path"]
    assert preview[~adata.obs["grp"].eq("A").to_numpy()].isna().all()


def test_differential_expression_says_why_it_cannot_run(monkeypatch):
    from sclab.examples.processor_steps import _differential_expression as de

    monkeypatch.setattr(de, "pylimma_is_available", lambda: False)
    session = Session(make_adata())  # X: raw counts
    state = session.panel_state(DE, {"groupby": "grp", "method": "pseudobulk_limma"})
    assert "pylimma" in state["unavailable"] and state["reason"] is None
    state = session.panel_state(DE, {"method": "wilcoxon"})
    assert state["unavailable"] is None
    assert state["reason"].startswith("adata.X looks like raw counts")


def test_unset_forgets_a_stale_value():
    session = Session(make_adata())
    session.run("QC")
    session.run("Preprocess")
    params = {"groupby": "grp", "groups": ("B",), "reference": "A"}
    assert session.panel_state(DE, params)["reason"] is None
    state = session.panel_state(DE, {"groupby": "batch", "groups": ("b1",)})
    assert state["reason"] == "Reference 'A' not found"
    with pytest.raises(KeyError, match="no_such"):
        session.unset(DE, ["reference", "no_such"])
    session.unset(DE, ["reference"])
    state = session.panel_state(DE)
    assert state["reason"] is None
    assert state["params"]["reference"]["value"] == "rest"
    assert state["params"]["groupby"]["value"] == "batch"  # still set


@pytest.mark.parametrize(
    "method, check, needs",
    [
        ("pseudobulk_limma", "pylimma_is_available", "pylimma"),
        ("pseudobulk_edger", "edgepython_is_available", "edgepython"),
        ("pseudobulk_deseq2", "pydeseq2_is_available", "pydeseq2"),
    ],
)
def test_panel_state_needs_the_methods_packages(monkeypatch, method, check, needs):
    from sclab.examples.processor_steps import _differential_expression as de

    monkeypatch.setattr(de, check, lambda: False)
    session = Session(make_adata())
    state = session.panel_state(DE, {"groupby": "grp", "method": method})
    assert state["needs"] == [needs] and needs in state["unavailable"]
    assert type(state["unavailable"]) is str  # plain data
    state = session.panel_state(DE, {"method": "wilcoxon"})  # available
    assert state["needs"] == [] and state["unavailable"] is None


def test_panel_state_needs_a_doublet_flavors_package(monkeypatch):
    from sclab import _compat
    from sclab.examples.processor_steps import _doublet_detection as dd

    find_spec = _compat.find_spec
    monkeypatch.setattr(dd, "scrublet_is_available", lambda: True)  # listed, but
    monkeypatch.setattr(  # not importable (e.g. uninstalled since)
        _compat, "find_spec", lambda m: None if m == "scrublet" else find_spec(m)
    )
    session = Session(make_adata())
    state = session.panel_state("Doublet Detection", {"flavor": "scrublet"})
    assert state["needs"] == ["scrublet"] and "scrublet" in state["unavailable"]
    assert session.panel_state("QC")["needs"] == []


def test_steps_lists_categories_and_unavailable_steps(widget_step):
    steps = {st["description"]: st for st in Session(make_adata()).steps()}
    assert steps["QC"]["category"] == "pipeline" and steps["QC"]["available"]
    assert steps["Doublet Detection"]["category"] == "processing"
    assert "Combine Doublet Calls" not in steps  # hidden: in Doublet Detection's panel
    assert "filter_rows" not in steps
    step = steps["Widget Step"]
    assert not step["available"] and "Notebook only" in step["unavailable"]
    assert step["category"] == "analysis"
    with pytest.raises(RuntimeError, match="not available"):
        Session(make_adata()).run("Widget Step")
    migrated = ("Gene Expression", "Attach Metadata", "Guided Pseudotime")
    for name in migrated:  # they declare params
        assert steps[name]["available"] and steps[name]["needs"] == []
        assert steps[name]["unavailable"] is None


def test_steps_resolve_by_name():
    session = Session(make_adata())
    for entry in session.steps():
        if entry["available"]:
            assert "reason" in session.panel_state(entry["name"])
        else:  # the reason, not a KeyError
            with pytest.raises(RuntimeError, match="not available"):
                session.panel_state(entry["name"])
    assert session.run("qc")["status"] == "success"


def test_run_refuses_invalid_params():
    session = Session(make_adata())
    assert session.panel_state("PCA")["reason"]  # X is raw counts
    with pytest.raises(ValueError):
        session.run("PCA")
    assert session.history() == []


def test_run_action_drops_doublets_as_the_button():
    adata = with_calls()
    session = Session(adata.copy())
    with pytest.raises(ValueError, match="disabled"):
        session.run_action("Combine Doublet Calls", "drop_doublets")
    session.run("Combine Doublet Calls")
    n = int((session.adata.obs["doublet_label"] == "doublet").sum())
    entry = session.run_action("Combine Doublet Calls", "drop_doublets")
    assert entry["step"] == "filter_rows" and entry["status"] == "success"
    assert entry["params"] == {
        "filters": {"doublet_label": {"isin": ["doublet"]}},
        "n": n,
        "drop": True,
    }
    assert session.adata.n_obs == adata.n_obs - n
    assert '# filter_rows\nmask = adata.obs["doublet_label"].isin(["doublet"])' in (
        session.to_code()
    )


def test_run_returns_the_steps_own_entry_not_a_follow_up(fake_scrublet):  # noqa: F811
    session = Session(with_calls(("scDblFinder",)))
    entry = session.run("Doublet Detection", {"flavor": "scrublet"})
    steps = [e["step"] for e in session.history()]
    assert steps == ["Doublet Detection", "Combine Doublet Calls"]  # two appended
    assert entry["step"] == "Doublet Detection"


class PlotStep(ProcessorStepBase):
    """A plugin's plot-only step: its run and actions ask for a plot."""

    name = "plot_step"
    description = "Plot Step"
    category = "Analysis"
    plot_only = True
    background = True
    params = []
    actions = [
        schema.Action("show_bins", "Show bins"),
        schema.Action("nothing", "Nothing"),
    ]

    def function(self):
        def work(adata):  # in a job's worker thread on the dashboard
            self.broker.publish("ctrl_value_change_request", data_key="metadata")

        yield from self.compute(work)
        self.broker.publish("ctrl_value_change_request", selected_axes_1="total_counts")

    def show_bins(self):
        request = "ctrl_value_change_request"
        self.broker.publish(request, data_key="metadata", selected_axes_1="x")
        self.broker.publish(request, selected_axes_1="rank_bin", not_a_control=1)
        self.broker.publish(request, selected_axes_2="mean_clip_frac")

    def nothing(self):
        pass


@pytest.fixture
def plot_step(monkeypatch):
    from sclab._methods_registry import methods_registry

    steps = [*methods_registry["Analysis"], PlotStep]
    monkeypatch.setitem(methods_registry, "Analysis", steps)


def test_runs_report_the_plot_the_step_requested(plot_step):
    session = Session(make_adata())
    shown = session.run_action("Plot Step", "show_bins")
    assert shown == {  # merged in order, PLOT_KEYS only; no entry recorded
        "plot": {
            "data_key": "metadata",
            "selected_axes_1": "rank_bin",
            "selected_axes_2": "mean_clip_frac",
        }
    }
    assert session.run_action("Plot Step", "nothing") == {"plot": None}
    entry = session.run("Plot Step")  # also from the work of a background step
    assert entry["status"] == "success"
    assert entry["plot"] == {"data_key": "metadata", "selected_axes_1": "total_counts"}
    assert "plot" not in session.history()[-1]  # not recorded
    assert session.run("Preprocess")["plot"] == {
        "data_key": "metadata",
        "selected_axes_1": "n_genes_by_counts",
        "selected_axes_2": "total_counts",
    }
    assert session.run("PCA")["plot"] is None


def test_a_slots_plot_wins_over_the_steps_request():
    workflow = """
    name = "plots"
    [[steps]]
    step = "qc"
    plot = { selected_axes_2 = "n_genes_by_counts", aspect_equal = true }
    """
    session = Session(make_adata(), workflow=workflow)
    assert session.run("QC")["plot"] == {
        "data_key": "metadata",
        "selected_axes_1": "barcode_rank",
        "selected_axes_2": "n_genes_by_counts",  # the slot's, applied after the run
        "log_axes_2": True,
        "aspect_equal": True,
    }


def test_read_step_history():
    session = Session(make_adata())
    session.run("QC")
    assert sclab.read_step_history(session.adata) == session.history()
    assert sclab.read_step_history(make_adata()) == []


def test_session_without_ui_libraries():
    run_without_ui(
        """
import sclab
from sclab.session import Session
from sclab.examples.processor_steps import CombineDoublets  # noqa: F401
import numpy as np
from anndata import AnnData
counts = np.random.default_rng(0).poisson(2.0, (100, 50)).astype("float32")
session = Session(AnnData(counts))
assert session.run("QC")["status"] == "success"
assert "# QC" in session.to_code()
loaded = [m for m in UI if m in sys.modules]
assert not loaded, loaded
"""
    )


def test_keyboard_interrupt_propagates_and_is_recorded_as_cancelled(monkeypatch):
    session = Session(make_adata())
    step = session._step("QC")

    def interrupted(**kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(step, "function", interrupted)
    with pytest.raises(KeyboardInterrupt):
        session.run("QC")
    assert [(e["step"], e["status"]) for e in session.history()] == [
        ("QC", "cancelled")
    ]
    assert not step._running


def test_replay_reproduces_the_history_and_reports_progress():
    pipeline = PIPELINE[:3]
    source = Session(make_adata())
    for name, params in pipeline:
        source.run(name, params)

    calls = []
    target = Session(make_adata())
    new = target.replay(source.history(), on_step=lambda *a: calls.append(a))
    assert [(i, n, e["step"]) for i, n, e in calls] == [
        (0, 3, "QC"),
        (1, 3, "Preprocess"),
        (2, 3, "PCA"),
    ]
    assert [e["step"] for e in new] == ["QC", "Preprocess", "PCA"]
    np.testing.assert_array_equal(
        source.adata.obsm["X_pca"], target.adata.obsm["X_pca"]
    )


def test_keep_only_hvgs_replays_and_needs_hvg_methods():
    source = Session(make_adata())
    source.run("QC")
    blocked = source.panel_state("Preprocess", {"subset_hvg": True, "hvg_methods": ()})
    assert blocked["reason"] == "'Keep only HVGs' needs at least one HVG method"
    assert blocked["unavailable"] is None and blocked["needs"] == []
    assert blocked["estimate"] is None
    state = source.panel_state("Preprocess", {"hvg_methods": ("seurat",)})
    assert "HVGs" in state["estimate"]["basis"]
    source.run("Preprocess")

    target = Session(make_adata())
    target.replay(source.history())
    assert source.adata.n_vars < make_adata().n_vars
    assert target.adata.var_names.equals(source.adata.var_names)
    assert_same_adata(source.adata, target.adata)


class NeedsScrublet(ProcessorStepBase):
    """A plugin's step whose constructor needs a package (scrublet)."""

    name = "needs_scrublet"
    description = "Needs Scrublet"
    category = "Analysis"
    params = []

    def __init__(self, parent):
        sclab._compat.require("scrublet")
        super().__init__(parent)

    def function(self):
        pass


def nothing_installed(monkeypatch) -> dict:
    """No optional package installed (as in a fresh browser). Returns the
    flags to "install" one (``installed["scrublet"] = True``, then
    ``Session.refresh``): module names, and "r"/"python" for scDblFinder."""
    from sclab import _compat
    from sclab.examples.processor_steps import _differential_expression as de
    from sclab.examples.processor_steps import _doublet_detection as dd

    modules = {m for f in _compat.FEATURES.values() for m in f.modules}
    installed = dict.fromkeys([*modules, "r", "python"], False)
    find_spec = _compat.find_spec
    monkeypatch.setattr(
        _compat,
        "find_spec",
        lambda m: None if m in modules and not installed[m] else find_spec(m),
    )
    for name, key in [
        ("doubletdetection_is_available", "doubletdetection"),
        ("scrublet_is_available", "scrublet"),
        ("_r_available", "r"),
        ("_pyscdblfinder_available", "python"),
    ]:
        monkeypatch.setattr(dd, name, lambda key=key: installed[key])
    for name in [
        "pylimma_is_available",
        "edgepython_is_available",
        "pydeseq2_is_available",
    ]:
        monkeypatch.setattr(de, name, lambda: False)
    return installed


def test_refresh_makes_steps_available_after_install(monkeypatch, widget_step):
    from sclab._methods_registry import methods_registry

    steps = [*methods_registry["Analysis"], NeedsScrublet]
    monkeypatch.setitem(methods_registry, "Analysis", steps)
    installed = nothing_installed(monkeypatch)

    session = Session(make_adata())
    steps = {st["description"]: st for st in session.steps()}
    entry = steps["Needs Scrublet"]
    assert not entry["available"] and entry["needs"] == ["scrublet"]
    # listed and built: what it needs is in its panel, by flavor
    assert steps["Doublet Detection"]["available"]
    state = session.panel_state("Doublet Detection", {"flavor": "scrublet"})
    assert state["needs"] == ["scrublet"] and state["unavailable"]
    assert steps["QC"]["available"] and steps["QC"]["needs"] == []
    assert not steps["Widget Step"]["available"]  # notebook only: no package
    assert steps["Widget Step"]["needs"] == []

    session.run("QC")
    history = session.history()
    # as after micropip.install("scrublet")
    installed["scrublet"] = True
    session.refresh()

    entry = {st["description"]: st for st in session.steps()}["Needs Scrublet"]
    assert entry["available"] and entry["needs"] == [] and entry["unavailable"] is None
    state = session.panel_state("Doublet Detection")
    assert state["unavailable"] is None and state["reason"] is None
    assert state["params"]["flavor"]["option_needs"]["scrublet"] == []
    assert session.history() == history
    assert session.run("Doublet Detection")["status"] == "success"


def test_panel_state_lists_options_not_installed(monkeypatch):
    nothing_installed(monkeypatch)
    session = Session(make_adata())
    assert "Doublet Detection" in {st["description"] for st in session.steps()}

    state = session.panel_state("Doublet Detection")
    flavor, backend = state["params"]["flavor"], state["params"]["backend"]
    assert flavor["value"] == "scrublet"  # none installed: the first listed
    assert [v for _, v in flavor["options"]] == [
        "scrublet",
        "scDblFinder",
        "doubletdetection",
    ]
    assert flavor["option_needs"] == {
        "doubletdetection": ["doubletdetection"],
        "scDblFinder": ["pyscdblfinder", "igraph"],  # its Backend's: Python first
        "scrublet": ["scrublet"],
    }
    assert backend["value"] == "python" and not backend["visible"]
    # R is off (sclab.settings.use_r): not listed
    assert backend["option_needs"] == {"python": ["pyscdblfinder", "igraph"]}
    assert state["needs"] == ["scrublet"]
    assert "sclab[doublets]" in state["unavailable"] and state["reason"] is None

    # an option not installed chosen: its reason and needs, flavor fields follow
    state = session.panel_state(
        "Doublet Detection", {"flavor": "scDblFinder", "backend": "python"}
    )
    assert state["params"]["backend"]["visible"]
    assert state["needs"] == ["pyscdblfinder", "igraph"]
    assert state["params"]["flavor"]["option_needs"]["scDblFinder"] == state["needs"]
    assert "scdblfinder-py" in state["unavailable"] and state["reason"] is None
    with pytest.raises(ValueError, match="scdblfinder-py"):
        session.run("Doublet Detection")
    state = session.panel_state("Doublet Detection", {"flavor": "doubletdetection"})
    assert state["params"]["n_iters"]["visible"]

    de = session.panel_state(DE)["params"]["method"]
    assert de["option_needs"] == {
        "wilcoxon": [],
        "t-test": [],
        "logreg": [],
        "pseudobulk_limma": ["pylimma"],
        "pseudobulk_edger": ["edgepython"],
        "pseudobulk_deseq2": ["pydeseq2"],
    }
    hvg = session.panel_state("Preprocess")["params"]["hvg_methods"]
    assert hvg["option_needs"] == {
        "seurat": [],
        "cell_ranger": [],
        "seurat_v3": ["scikit-misc"],
        "seurat_v3_paper": ["scikit-misc"],
    }
    flavors = session.panel_state("Integration")["params"]["flavor"]["option_needs"]
    assert flavors["scanorama"] == ["scanorama", "scanpy"]
    assert not any(v for k, v in flavors.items() if k != "scanorama")


def test_defaults_where_nothing_is_installed_follow_the_platform(monkeypatch):
    # native: the first listed (scrublet, Python); the browser: the first
    # that micropip can install, from _compat.FEATURES (no R, not NOT_IN_PYODIDE)
    nothing_installed(monkeypatch)
    native = Session(make_adata()).panel_state("Doublet Detection")["params"]
    assert native["flavor"]["value"] == "scrublet"
    assert native["backend"]["value"] == "python"  # Python before R everywhere

    monkeypatch.setattr(_compat, "IS_WASM", True)
    session = Session(make_adata())
    state = session.panel_state("Doublet Detection")
    flavor, backend = state["params"]["flavor"], state["params"]["backend"]
    assert flavor["value"] == "scrublet"  # micropip installs it
    assert backend["value"] == "python"  # both backends: Python first
    assert backend["option_needs"] == native["backend"]["option_needs"]
    assert flavor["option_needs"].keys() == native["flavor"]["option_needs"].keys()
    assert flavor["option_needs"]["scrublet"] == ["scrublet"]
    assert state["needs"] == ["scrublet"]
    # scrublet not installable: the next one that is (not doubletdetection,
    # NOT_IN_PYODIDE)
    monkeypatch.setitem(_compat.NOT_IN_PYODIDE, "scrublet", "test")
    state = Session(make_adata()).panel_state("Doublet Detection")
    assert state["params"]["flavor"]["value"] == "scDblFinder"
    assert state["needs"] == ["pyscdblfinder", "igraph"]
    # nothing installable either: the first listed
    monkeypatch.setitem(_compat.NOT_IN_PYODIDE, "scDblFinder-py", "test")
    state = Session(make_adata()).panel_state("Doublet Detection")
    assert state["params"]["flavor"]["value"] == "scrublet"


def test_refresh_relists_methods_of_an_available_step(monkeypatch):
    from sclab.examples.processor_steps import _doublet_detection as dd

    installed = {"scrublet": False}
    monkeypatch.setattr(dd, "doubletdetection_is_available", lambda: True)
    monkeypatch.setattr(dd, "_r_available", lambda: False)
    monkeypatch.setattr(dd, "_pyscdblfinder_available", lambda: False)
    monkeypatch.setattr(dd, "scrublet_is_available", lambda: installed["scrublet"])

    session = Session(make_adata())
    step = session.processor.steps["Doublet Detection"]
    assert step.methods_available == ["doubletdetection"]
    installed["scrublet"] = True
    session.refresh()
    assert step.methods_available == ["scrublet", "doubletdetection"]


def test_require_names_the_missing_distributions(monkeypatch):
    from sclab import _compat

    monkeypatch.setattr(_compat, "find_spec", lambda name: None)
    with pytest.raises(ImportError) as error:
        _compat.require("skmisc")
    assert error.value.needs == ["scikit-misc"]


# --------------------------------------------------------------------------
# data read with sclab.io.read_adata(..., lazy=True): X not loaded yet
# --------------------------------------------------------------------------
LOAD_FIRST = "Load the data into memory first"
NEEDS_X = [  # read X or the layers, or change the cells
    "QC",
    "Preprocess",
    "PCA",
    "Integration",
    "Doublet Detection",
    "Differential Expression",
    "Subsample Cells",
]
WITHOUT_X = [  # read obs, obsm and obsp only
    ("Neighbors", {"n_neighbors": 10}),
    ("UMAP", {}),
    ("Cluster", {"resolution": 0.5}),
    (
        "Transfer Metadata",
        {"group_key": "batch", "source_group": "b1", "column": "grp"},
    ),
    ("Guided Pseudotime", {"use_rep": "Y_array4"}),
]


@pytest.fixture(scope="module")
def web_zarr(tmp_path_factory):
    """A preprocessed dataset written by write_web_zarr (X scaled, the
    log-normalized layer with a gene-major copy, counts without one)."""
    pytest.importorskip("zarr")  # not a dependency of old anndata
    session = Session(make_adata())
    for name in ("QC", "Preprocess", "PCA", "Neighbors"):
        session.run(name, {"scale": True} if name == "Preprocess" else None)
    path = tmp_path_factory.mktemp("lazy") / "web.zarr"
    sclab.io.write_web_zarr(session.adata, path)
    return path


def lazy_and_eager(path) -> tuple[Session, Session]:
    from sclab.io import read_adata

    return Session(read_adata(path, lazy=True)), Session(read_adata(path))


def test_lazy_session_runs_what_needs_no_x(web_zarr, tmp_path):
    table = tmp_path / "meta.csv"
    pd.DataFrame({"grp": ["A", "B", "C"], "site": ["x", "y", "z"]}).to_csv(
        table, index=False
    )
    without_x = [*WITHOUT_X, (AM, {"path": str(table), "key": "grp"})]
    lazy, eager = lazy_and_eager(web_zarr)
    assert lazy.adata.X is None and lazy.bytes_to_load > 0
    assert eager.bytes_to_load is None
    assert lazy.dataset.counts_layer == eager.dataset.counts_layer == "counts"
    with pytest.raises(ValueError, match="copy=True"):
        Session(sclab.io.read_adata(web_zarr, lazy=True), copy=True)

    for name in NEEDS_X:
        state = lazy.panel_state(name)
        assert state["reason"] == LOAD_FIRST and state["estimate"] is None, name
        with pytest.raises(ValueError, match=LOAD_FIRST):
            lazy.run(name)
        # from the store's metadata: as with X loaded
        assert lazy.estimate(name) == eager.estimate(name), name
    with pytest.raises(ValueError, match=LOAD_FIRST):  # Keep/Drop selected
        lazy.dataset.filter_rows(lazy.adata.obs_names[:10])

    for name, params in without_x:
        state = lazy.panel_state(name, params)
        assert state["reason"] is None, (name, state["reason"])
        assert state["estimate"] == lazy.estimate(name, params)
        assert lazy.run(name, params)["status"] == "success", name
    assert lazy.adata.X is None and lazy.adata.n_obs == eager.adata.n_obs
    assert {"leiden", "transferred_grp", "site"} <= set(lazy.adata.obs)
    assert "X_2Dumap" in lazy.adata.obsm

    # Gene Expression: X and the layers with a gene-major copy in the store
    gene = {"gene_input": "var_0003"}
    state = lazy.panel_state(GE, gene)
    assert state["params"]["layer"]["value"] == "counts_normt_log1p"  # as eager
    assert lazy.run(GE, gene)["status"] == "success"
    for layer in ("X", "counts_normt_log1p"):
        np.testing.assert_array_equal(
            sclab.utils.gene_values(lazy.adata, "var_0003", layer),
            sclab.utils.gene_values(eager.adata, "var_0003", layer),
        )
    reason = lazy.panel_state(GE, {**gene, "layer": "counts"})["reason"]
    assert reason.startswith(LOAD_FIRST)


def test_lazy_guided_pseudotime_counts_drop_needs_total_counts(web_zarr):
    """Total counts drop sums the counts layer, still in the store, unless
    obs has "total_counts" (QC's); the other starts read obs and obsm only."""
    lazy, _ = lazy_and_eager(web_zarr)
    params = {"use_rep": "Y_array4", "start": "Total counts drop"}
    assert "total_counts" in lazy.adata.obs
    assert lazy.panel_state(GP, params)["reason"] is None
    del lazy.adata.obs["total_counts"]
    assert lazy.panel_state(GP, params)["reason"] == LOAD_FIRST
    with pytest.raises(ValueError, match=LOAD_FIRST):
        lazy.run(GP, params)
    for start in ("As drawn", "Manual"):
        state = lazy.panel_state(GP, {**params, "start": start})
        assert state["reason"] is None, start
        assert lazy.run(GP, {**params, "start": start})["status"] == "success"
    assert lazy.adata.X is None


def test_lazy_h5ad_session(tmp_path):
    """As from a .zarr store, without gene-major copies: Gene Expression waits
    for load_x too; load_x closes the file."""
    import h5py

    session = Session(make_adata())
    for name in ("QC", "Preprocess", "PCA", "Neighbors"):
        session.run(name, {"scale": True} if name == "Preprocess" else None)
    path = tmp_path / "x.h5ad"
    session.adata.write_h5ad(path)
    lazy, eager = lazy_and_eager(path)
    store = sclab._io._lazy_store(lazy.adata)
    assert lazy.adata.X is None and lazy.bytes_to_load > 0 and store
    assert lazy.dataset.counts_layer == eager.dataset.counts_layer == "counts"

    for name in NEEDS_X:
        state = lazy.panel_state(name)
        assert state["reason"] == LOAD_FIRST and state["estimate"] is None, name
        assert lazy.estimate(name) == eager.estimate(name), name
    for name, params in WITHOUT_X[:3]:  # Neighbors, UMAP, Cluster
        assert lazy.panel_state(name, params)["reason"] is None, name
        assert lazy.run(name, params)["status"] == "success", name
        eager.run(name, params)
    for layer in ("X", "counts_normt_log1p"):
        gene = {"gene_input": "var_0003", "layer": layer}
        assert lazy.panel_state(GE, gene)["reason"].startswith(LOAD_FIRST)
        assert eager.panel_state(GE, gene)["reason"] is None  # same panel values

    lazy.load_x()
    assert not store and lazy.bytes_to_load is None
    h5py.File(path, "r+").close()  # no handle left open
    for st in eager.steps():
        name = st["description"]
        assert lazy.panel_state(name) == eager.panel_state(name), name
    assert_same_adata(lazy.adata, eager.adata)


def test_lazy_session_after_load_x_equals_eager(web_zarr):
    lazy, eager = lazy_and_eager(web_zarr)
    memory = lazy.bytes_to_load
    calls = []
    lazy.load_x(progress=lambda *a: calls.append(a))
    total = calls[0][1]  # the decoded stored bytes: memory has index arrays upcast
    assert calls[-1] == (total, total) and 0 < total <= memory
    assert lazy.bytes_to_load is None
    with pytest.raises(ValueError, match="no X to load"):
        lazy.load_x()

    assert lazy.steps() == eager.steps()
    for st in eager.steps():
        name = st["description"]
        assert lazy.panel_state(name) == eager.panel_state(name), name
    assert_same_adata(lazy.adata, eager.adata)


@pytest.mark.parametrize("use_rep, used", [("X_pca", 10), ("X_pca_pcs_1-12", 12)])
def test_guided_pseudotime_n_dims(use_rep, used):
    """``n_dims`` unset: all columns of a PC subset (12 here), else 10; set, it
    is recorded and in the generated code."""
    from sclab.tools.pca import select_pcs

    adata, _ = open_adata(600)
    noise = np.random.default_rng(0).normal(0, 0.3, (adata.n_obs, 14))
    adata.obsm["X_pca"] = np.tile(adata.obsm["U"][:, :2], 7) + noise
    select_pcs(adata, range(1, 13))

    params = {"use_rep": use_rep, "order_method": "Auto", "order_rep": "U"}
    params |= {"order_auto": "Principal curve", "order_shape": "Open", "min_snr": 0.0}

    def run(**extra):
        session = Session(adata.copy())
        assert session.run(GP, {**params, **extra})["status"] == "success"
        return session

    default, ten, twelve = run(), run(n_dims=10), run(n_dims=12)
    got = default.adata.obs["pseudotime"]
    assert not np.array_equal(ten.adata.obs["pseudotime"], twelve.adata.obs["pseudotime"])
    np.testing.assert_array_equal(
        got, {10: ten, 12: twelve}[used].adata.obs["pseudotime"]
    )
    assert "n_dims" not in default.history()[-1]["params"]
    assert "n_dims" not in default.to_code()
    assert twelve.history()[-1]["params"]["n_dims"] == 12
    assert "n_dims=12" in twelve.to_code()
