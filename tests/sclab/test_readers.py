"""sclab.io.register_reader: a plugin's file types for read_adata and for
the obs/var tables (Attach Metadata), and the File params' "table" token."""

import json
import warnings

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

import sclab.methods  # noqa: F401 - the built-in steps exist before the tests
from sclab import _readers, io
from sclab.dataset.processor import schema
from sclab.gui.components import AttachMetadata
from sclab.session import Session

from .gui.test_attach_metadata import make_adata


def read_foo(path):
    """A '.foo' file: a JSON matrix."""
    return AnnData(np.asarray(json.loads(path.read_text()), dtype=np.float32))


def read_bar(path, **kwargs):
    """A '.bar' table: JSON records; honours nrows, as read_csv."""
    table = pd.DataFrame(json.loads(path.read_text()))
    return table.head(kwargs["nrows"]) if "nrows" in kwargs else table


@pytest.fixture(autouse=True)
def restore_readers():
    saved = {k: dict(v) for k, v in _readers._readers.items()}
    yield
    for kind, readers in saved.items():
        _readers._readers[kind].clear()
        _readers._readers[kind].update(readers)


def test_read_adata_uses_a_plugin_reader(tmp_path):
    path = tmp_path / "data.FOO"
    path.write_text(json.dumps([[1, 2], [3, 4], [5, 6]]))
    with pytest.raises(ValueError, match="10x mtx files$"):
        io.read_adata(path)
    io.register_reader(".foo", read_foo, label="Foo matrix")
    adata = io.read_adata(path)
    assert adata.shape == (3, 2) and adata.X[2, 1] == 6
    io.unregister_reader(".foo")
    with pytest.raises(ValueError, match="Input file must be"):
        io.read_adata(path)


def test_clashes_and_repeats():
    io.register_reader((".foo", ".foo.gz"), read_foo)
    io.register_reader((".foo", ".foo.gz"), read_foo)  # the same: a no-op
    (entry,) = set(_readers._readers["adata"].values())
    assert entry.plugin == "tests" and entry.label == "read_foo"
    with pytest.raises(ValueError, match="'.foo'.*'read_foo'"):
        io.register_reader(".foo", read_bar)
    with pytest.raises(ValueError, match="sclab's own"):
        io.register_reader(".h5ad", read_foo)
    with pytest.raises(ValueError, match="sclab's own"):
        io.register_reader(".csv", read_bar, kind="table")
    with pytest.raises(ValueError, match="kind"):
        io.register_reader(".x", read_bar, kind="matrix")
    with pytest.raises(ValueError, match="start with"):
        io.register_reader("foo", read_bar)
    assert _readers.reader_for("A.FOO.GZ", "adata") is entry
    assert _readers.reader_for("a.foo", "table") is None


def test_table_reader_in_attach_metadata(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    records = [{"id": "1", "donor": "x"}, {"id": "2", "donor": "y"}]
    (tmp_path / "meta.bar").write_text(json.dumps(records))
    accept = schema.step_schema(AttachMetadata)["params"][0]["accept"]
    assert ".csv" in accept and ".bar" not in accept

    io.register_reader(".bar", read_bar, kind="table", label="Bar table")
    accept = schema.step_schema(AttachMetadata)["params"][0]["accept"]
    assert accept[-1] == ".bar" and AttachMetadata.params[0].accept == ("table",)
    session = Session(make_adata())
    state = session.panel_state("Attach Metadata", {"path": "meta.bar"})
    assert state["params"]["on"]["value"] == "id"  # the header, read with nrows=0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # sample 3 has no row
        entry = session.run("Attach Metadata", {"path": "meta.bar", "key": "sample"})
    assert entry["status"] == "success"
    assert session.adata.obs["donor"].iloc[[0, 20]].tolist() == ["x", "y"]


def test_dashboard_picker_offers_table_suffixes(tmp_path, monkeypatch):
    from sclab import SCLabDashboard

    monkeypatch.chdir(tmp_path)
    io.register_reader(".bar", read_bar, kind="table")
    step = SCLabDashboard(make_adata()).processor.steps["Attach Metadata"]
    assert step.variable_controls["path"].loader.suffixes[-1] == ".bar"
