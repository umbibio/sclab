"""schema.File: a plugin step's file input, its schema, History record,
replay check, generated code and dashboard picker."""

import hashlib
import json

import pandas as pd
import pytest

from sclab._methods_registry import methods_registry, register_step
from sclab.dataset.processor import schema
from sclab.dataset.processor._codegen import ADATA, call
from sclab.dataset.processor.step import ProcessorStepBase
from sclab.session import Session

from .test_codegen import exec_code, make_adata

STEP = "Plug Table"
CHANGED = "File 'meta.csv' is missing or changed \\(sha256 differs\\)"


class PlugTable(ProcessorStepBase):
    name = "plug_table"
    description = STEP
    params = [
        schema.File("path", "Table", (".csv", ".csv.gz"), kind="table"),
        schema.Choice("key", "Dataset key", schema.ObsColumns(), "grp"),
    ]

    def validate(self, params):
        return None if params.get("path") else "Pick a table"

    def to_code(self, params):
        return call(
            "sclab.preprocess.add_metadata",
            ADATA,
            params["path"],
            on="grp",
            key=params["key"],
            columns=["v"],
        )

    def function(self, path: str, key: str):
        from sclab.preprocess import add_metadata

        add_metadata(self.parent.dataset.adata, path, on="grp", key=key, columns=["v"])


@pytest.fixture
def plug(tmp_path, monkeypatch):
    saved = {k: list(v) for k, v in methods_registry.items()}
    register_step("Plugins")(PlugTable)
    monkeypatch.chdir(tmp_path)
    pd.DataFrame({"grp": list("ABC"), "v": [1, 2, 3]}).to_csv("meta.csv", index=False)
    yield tmp_path / "meta.csv"
    methods_registry.clear()
    methods_registry.update(saved)


def test_schema():
    (path, _) = json.loads(json.dumps(schema.step_schema(PlugTable)))["params"]
    assert path["type"] == "File" and path["default"] is None
    assert path["accept"] == [".csv", ".csv.gz"] and path["kind"] == "table"
    assert (path["record_as"], path["what"]) == (None, "File")


def test_prefix():
    assert schema.File("path", "T", (".csv",)).prefix == "path"
    assert schema.File("markers_path", "T", (".csv",)).prefix == "markers"
    assert schema.File("table", "T", (".csv",)).prefix == "table"
    assert schema.File("path", "T", (".csv",), record_as="meta").prefix == "meta"


def test_record_replay_and_code(plug):
    session = Session(make_adata())
    assert session.panel_state(STEP)["reason"] == "Pick a table"
    entry = session.run(STEP, {"path": "meta.csv"})
    assert entry["status"] == "success"
    recorded = entry["params"]
    assert recorded["path_file"] == "meta.csv"
    assert recorded["path_sha256"] == hashlib.sha256(plug.read_bytes()).hexdigest()
    assert recorded["path_size"] == plug.stat().st_size

    code = session.to_code()
    assert 'sclab.preprocess.add_metadata(adata, "meta.csv"' in code
    pd.testing.assert_frame_equal(
        exec_code(code, make_adata()).obs, session.adata.obs
    )

    history = json.loads(json.dumps(session.history()))
    target = Session(make_adata())  # the unchanged file replays
    target.replay(history)
    pd.testing.assert_frame_equal(target.adata.obs, session.adata.obs)

    plug.write_text(plug.read_text().replace("3", "4"))
    with pytest.raises(ValueError, match=CHANGED):
        Session(make_adata()).replay(history)
    plug.unlink()
    with pytest.raises(ValueError, match=CHANGED):
        Session(make_adata()).replay(history)


def test_record_as(plug, monkeypatch):
    monkeypatch.setattr(
        PlugTable,
        "params",
        [
            schema.File("path", "Table", (".csv",), record_as="meta", what="Table"),
            PlugTable.params[1],
        ],
    )
    session = Session(make_adata())
    entry = session.run(STEP, {"path": "meta.csv"})
    recorded = entry["params"]
    assert entry["status"] == "success"
    assert {"meta_file", "meta_sha256", "meta_size"} <= recorded.keys()
    assert "path_sha256" not in recorded
    plug.unlink()
    with pytest.raises(ValueError, match="Table 'meta.csv' is missing or changed"):
        Session(make_adata()).replay(session.history())


def test_dashboard_picker(plug):
    from sclab import SCLabDashboard
    from sclab.dataset.processor.step._param_widgets import FilePicker

    step = SCLabDashboard(make_adata()).processor.steps[STEP]
    control = step.variable_controls["path"]
    assert isinstance(control, FilePicker) and control.value is None
    assert control.loader.tabs.titles == ("Files", "URL", "Upload")
    assert control.loader.suffixes == (".csv", ".csv.gz")
    (picked,) = [p for _, p in control.loader.files.options if p.name == "meta.csv"]
    control.loader.files.value = picked
    control.loader.add_button.click()
    assert control.value == "meta.csv" and control.path.value == "meta.csv"
    assert not step.run_button.disabled  # the step refreshed
