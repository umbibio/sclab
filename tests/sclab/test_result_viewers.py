"""Results viewers: plugins show a step's results as tables, figures, text."""

import json
import logging

import numpy as np
import pytest

from sclab import SCLabDashboard
from sclab._methods_registry import methods_registry, register_step
from sclab.dataset.processor import viewers
from sclab.dataset.processor._results_panel import StepViews
from sclab.dataset.processor.viewers import Figure, Group, Markdown, Table
from sclab.methods import register_viewer
from sclab.session import Session

from .dataset.test_codegen import make_adata, run_step
from .test_imports import run_without_ui
from .test_plugin_registry import make_step


@pytest.fixture(autouse=True)
def restore_registries():
    saved = {k: list(v) for k, v in methods_registry.items()}
    saved_viewers = dict(viewers._registered)
    yield
    methods_registry.clear()
    methods_registry.update(saved)
    viewers._registered.clear()
    viewers._registered.update(saved_viewers)


def function(self):
    adata = self.parent.dataset.adata
    adata.obs["plug_score"] = np.arange(adata.n_obs, dtype=float)
    adata.obs.loc[adata.obs_names[0], "plug_score"] = np.nan


def outputs(params, adata):
    location = {"obs": ["plug_score"]}
    return [{"kind": "obs_columns", "location": location, "title": "Plug scores"}]


def results_view(adata, result):  # the step's own viewer
    return Markdown(
        f"{len(result['location']['obs'])} column, params {result['params']}"
    )


def scores(adata, result):
    df = adata.obs[result["location"]["obs"]]
    fig = {"data": [{"type": "histogram", "x": df["plug_score"].to_numpy()}]}
    return Group(
        [Table(df, title="Scores", download_name="scores.csv"), Figure(fig)],
        title="Plug A",
    )


def plug_step():
    return register_step("Plugin")(
        make_step(
            "plug_a",
            "Plug A",
            function=function,
            outputs=staticmethod(outputs),
            results_view=staticmethod(results_view),
        )
    )


def test_session_result_views_json(caplog):
    plug_step()
    register_viewer("plug_a", scores, label="Score table")

    def broken(adata, result):
        raise ValueError("boom")

    register_viewer("Plug A", broken)
    register_viewer("Plug A", lambda adata, result: "not a view", name="wrong")
    register_viewer("Plug A", lambda adata, result: None, name="nothing")
    session = Session(make_adata())
    assert session.result_views() == []
    session.run("QC")
    session.run("plug_a")
    with caplog.at_level(logging.WARNING):
        views = session.result_views(max_rows=10)
    assert "boom" in caplog.text and "not a view" in caplog.text
    json.dumps(views, allow_nan=False)  # strict JSON
    assert [(v["step"], v["viewer"], v["label"]) for v in views] == [
        ("Plug A", "results_view", "Plug scores"),
        ("Plug A", "scores", "Score table"),
    ]
    meta = {k: v for k, v in views[1].items() if k != "view"}
    assert meta == {
        "step": "Plug A",
        "result": "obs:plug_score",
        "entry_index": 1,
        "viewer": "scores",
        "label": "Score table",
        "plugin": "tests",  # the calling module's package
    }
    assert views[0]["plugin"] == "tests"  # the step class's package
    assert views[0]["view"] == {"type": "markdown", "text": "1 column, params {}"}
    group = views[1]["view"]
    assert group["type"] == "group" and group["title"] == "Plug A"
    table, figure = group["views"]
    n_obs, names = session.adata.n_obs, session.adata.obs_names[:10]
    assert table == {
        "type": "table",
        "title": "Scores",
        "columns": ["index", "plug_score"],  # the obs names, then the column
        "rows": [[n, None if i == 0 else float(i)] for i, n in enumerate(names)],
        "total_rows": n_obs,
        "download_name": "scores.csv",
    }
    assert figure["type"] == "figure" and figure["title"] is None
    x = figure["figure"]["data"][0]["x"]
    assert len(x) == n_obs and x[0] is None and x[1] == 1.0
    full = session.result_views("plug_a", max_rows=None)
    assert len(full[1]["view"]["views"][0]["rows"]) == n_obs
    assert session.result_views("QC") == []  # by step; QC has no viewer


def test_records_view_types_to_json():
    records = Table([{"a": 1, "b": "x"}, {"a": 2, "b": "y"}], columns=["b"])
    assert records.to_json()["rows"] == [["x"], ["y"]]
    assert Markdown("**hi**").to_json() == {"type": "markdown", "text": "**hi**"}
    with pytest.raises(TypeError, match="Group views must be"):
        Group([Markdown("a"), "b"])


def test_dashboard_results_panel_shows_the_views(monkeypatch):
    import itables

    rendered = []
    monkeypatch.setattr(
        itables, "to_html_datatable", lambda df, **k: rendered.append(df) or "<t/>"
    )
    plug_step()
    register_viewer("plug_a", scores)
    register_viewer("plug_a", lambda adata, result: 1 / 0, name="broken")
    dash = SCLabDashboard(make_adata())
    panel = dash.processor.results_panel
    assert "Plug A" not in panel.available_results.options
    run_step(dash, "Plug A")
    dash.broker.flush()
    page = panel.results_stack.children[panel.available_results.options["Plug A"]]
    assert isinstance(page, StepViews)
    assert [label for label, _ in page.selector.options] == ["Plug scores"] * 2
    assert page.selector.value == 1  # the last view
    assert rendered == []  # hidden: nothing built
    panel.available_results.value = panel.available_results.options["Plug A"]
    dash.main_content.selected_index = 1  # open the Results tab
    data = [o["data"] for o in page.table_output.outputs]
    assert data[0] == {"text/markdown": "### Plug A"}
    assert data[2] == {"text/html": "<t/>"} and len(rendered) == 1
    assert "application/vnd.plotly.v1+json" in data[3]
    page.selector.value = 0  # the step's own viewer
    assert page.table_output.outputs[0]["data"]["text/markdown"].startswith("1 column")
    run_step(dash, "Plug A")  # a re-run: rendered again
    dash.broker.flush()
    assert page.selector.value == 1 and len(rendered) == 2


def test_viewers_stay_light():
    run_without_ui(
        """
from sclab.methods import register_viewer
from sclab.dataset.processor.viewers import Figure, Group, Markdown, Table
view = Group([Table([{"a": 1.5}]), Figure({"data": []}), Markdown("x")])
assert view.to_json()["views"][0]["rows"] == [[1.5]]
loaded = [m for m in UI if m in sys.modules]
assert not loaded, loaded
"""
    )
