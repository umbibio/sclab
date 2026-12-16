"""The Attach Metadata step: a table picked or uploaded, matched and added."""

import gzip
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from sclab import SCLabDashboard
from sclab.dataset.processor._codegen import LOAD_PLACEHOLDER

from ..test_utils import run_step, simple_loop_adata


def make_adata():
    adata = simple_loop_adata(n_obs=60, n_vars=20)
    adata.obs["sample"] = pd.Categorical(np.repeat(["1", "2", "3"], 20))
    return adata


@pytest.fixture
def nb(tmp_path, monkeypatch):
    """The notebook folder (cwd), with a per-sample table: samples 1 and 2 only."""
    monkeypatch.chdir(tmp_path)
    table = pd.DataFrame({"id": [1, 2], "donor": ["x", "y"], "age": [30, 40]})
    table.to_csv(tmp_path / "meta.csv", index=False)
    return tmp_path


def step_of(dash):
    return dash.processor.steps["Attach Metadata"]


def picker(step):
    """The file picker of the 'path' param (a schema.File)."""
    return step.variable_controls["path"].loader


def pick(step, name: str):
    """Pick ``name`` in the file browser of the step, as a user would."""
    (path,) = [p for label, p in picker(step).files.options if p.name == name]
    picker(step).files.value = path
    picker(step).add_button.click()
    assert picker(step).status.value == ""


def test_per_sample_table_from_the_file_browser(nb):
    dash = SCLabDashboard(make_adata())
    step = step_of(dash)
    assert "Pick a table file" in step.status.value and step.run_button.disabled
    assert picker(step).tabs.titles == ("Files", "URL", "Upload")
    pick(step, "meta.csv")
    c = step.variable_controls
    assert c["path"].value == "meta.csv"  # relative: the generated code runs here
    assert c["on"].value == "id" and c["columns"].value == ("donor", "age")
    assert "No cells match the table" in step.status.value  # obs_names vs ids
    assert step.run_button.disabled

    c["key"].value = "sample"
    assert step.status.value == "" and not step.run_button.disabled
    preview = step.preview.value
    assert "Matches 40 of 60 cells; 20 have no row" in preview
    assert preview.endswith("&#x27;3&#x27;</span>")  # the key absent from the table

    with pytest.warns(UserWarning, match="20 of 60 cells"):
        run_step(dash, "Attach Metadata")
    obs = dash.dataset.adata.obs
    assert obs["donor"].tolist() == ["x"] * 20 + ["y"] * 20 + [np.nan] * 20
    assert "donor" in dash.plotter.controls.color.options  # color menu updated
    assert "donor" in c["key"].options  # the new column can be a key too

    code = dash.generate_code()
    assert '"meta.csv",' in code and 'columns=["donor", "age"]' in code
    namespace = {"input_adata": make_adata()}
    with pytest.warns(UserWarning):
        exec(code.replace(LOAD_PLACEHOLDER, "adata = input_adata"), namespace)
    pd.testing.assert_frame_equal(namespace["adata"].obs, obs)


def test_upload_lands_in_uploads_and_name_clash_gets_a_suffix(nb):
    dash = SCLabDashboard(make_adata())
    step = step_of(dash)
    content = b"sample\tdonor\n1\ta\n2\tb\n3\tc\n"
    picker(step).upload.value = (
        {
            "name": "samples.tsv",
            "type": "text/tab-separated-values",
            "size": len(content),
            "last_modified": datetime.now(timezone.utc),
            "content": memoryview(content),
        },
    )
    assert (nb / "uploads" / "samples.tsv").read_bytes() == content
    c = step.variable_controls
    assert c["path"].value == "uploads/samples.tsv"
    c["key"].value = "sample"
    c["columns"].value = ("donor",)
    assert "Matches 60 of 60 cells" in step.preview.value
    dash.dataset.adata.obs["donor"] = 0
    run_step(dash, "Attach Metadata")
    obs = dash.dataset.adata.obs
    assert obs["donor"].eq(0).all()
    assert obs["donor_1"].iloc[[0, 59]].tolist() == ["a", "c"]
    c["overwrite"].value = True
    run_step(dash, "Attach Metadata")
    assert obs["donor"].iloc[[0, 59]].tolist() == ["a", "c"]


def test_gzipped_table_upload_and_pick(nb):
    (nb / "m.tsv.gz").write_bytes(gzip.compress(b"id\tx\n1\t2\n"))
    step = step_of(SCLabDashboard(make_adata()))
    assert ".gz" in picker(step).upload.accept.split(",")
    content = gzip.compress(b"id,donor\n1,a\n2,b\n")
    picker(step).upload.value = (
        {
            "name": "samples.csv.gz",
            "type": "application/gzip",
            "size": len(content),
            "last_modified": datetime.now(timezone.utc),
            "content": memoryview(content),
        },
    )
    assert (nb / "uploads" / "samples.csv.gz").read_bytes() == content
    assert step.variable_controls["path"].value == "uploads/samples.csv.gz"
    labels = [label for label, _ in picker(step).files.options]
    assert [lb for lb in labels if lb.startswith("m.tsv.gz · tsv.gz · ")]
    pick(step, "m.tsv.gz")
    assert step.variable_controls["path"].value == "m.tsv.gz"


def test_upload_of_another_type_is_refused(nb):
    step = step_of(SCLabDashboard(make_adata()))
    content = b"x"
    picker(step).upload.value = (
        {
            "name": "data.h5ad",
            "type": "application/octet-stream",
            "size": 1,
            "last_modified": datetime.now(timezone.utc),
            "content": memoryview(content),
        },
    )
    assert "upload a .csv, .tsv, .txt, .xlsx, .csv.gz, .tsv.gz, .txt.gz file" in picker(step).status.value
    assert step.variable_controls["path"].value is None


def test_genes_target(nb):
    adata = make_adata()
    genes = adata.var_names[:5]
    pd.DataFrame({"gene": genes, "kind": list("abcde")}).to_csv(
        nb / "genes.csv", index=False
    )
    dash = SCLabDashboard(adata)
    step = step_of(dash)
    pick(step, "genes.csv")
    c = step.variable_controls
    c["target"].value = "var"
    assert None in c["key"].options.values() and "var_names (index)" in c["key"].options
    assert "Matches 5 of 20 genes; 15 have no row" in step.preview.value
    with pytest.warns(UserWarning, match="15 of 20 genes"):
        run_step(dash, "Attach Metadata")
    assert dash.dataset.adata.var["kind"].iloc[:5].tolist() == list("abcde")
    assert "kind" not in dash.dataset.adata.obs


def test_table_errors_disable_the_step(nb):
    pd.DataFrame({"id": [1, 1], "v": [1, 2]}).to_csv(nb / "dup.csv", index=False)
    step = step_of(SCLabDashboard(make_adata()))
    pick(step, "dup.csv")
    step.variable_controls["key"].value = "sample"
    assert "1 key appears more than once" in step.status.value
    assert step.run_button.disabled and step.preview.value == ""


def test_table_parsed_once_keys_as_read_table_reads_them(nb, monkeypatch):
    from sclab.gui.components import _attach_metadata as module
    from sclab.preprocess._add_metadata import read_table

    (nb / "t.csv").write_text("s,i,f,b,na\nx,001,1.50,True,\ny,2,2.0,False,\n,3,,True,\n")
    reads = []
    monkeypatch.setattr(
        module, "read_table", lambda *a, **k: reads.append(k) or read_table(*a, **k)
    )
    step = step_of(SCLabDashboard(make_adata()))
    pick(step, "t.csv")
    step.variable_controls["key"].value = "sample"
    step.variable_controls["overwrite"].value = True  # another refresh
    assert [k for k in reads if k != {"nrows": 0}] == [{}]  # the rest: headers
    for on in ("s", "i", "f", "b", "na"):  # numbers: that column read again
        pd.testing.assert_frame_equal(
            step._table("t.csv", on), read_table("t.csv", on=on), check_exact=True
        )
    assert step._table("t.csv")["i"].tolist() == [1, 2, 3]  # the cache unchanged
    assert [k for k in reads if "usecols" in k] == [
        {"usecols": [on]} for on in ("i", "f", "b", "na")
    ]
    step.clear_cache()
    assert step._cache[1] is None


def test_clear_cache_frees_the_table_and_the_next_refresh_reads_it(nb):
    from sclab.session import Session

    session = Session(make_adata())
    step = session._step("Attach Metadata")
    state = session.panel_state("Attach Metadata", {"path": "meta.csv", "key": "sample"})
    assert state["reason"] is None and step._cache[1] is not None
    with pytest.warns(UserWarning):
        session.run("Attach Metadata")
    assert step._cache[1] is not None  # kept: the dashboard's panel refreshes
    step.clear_cache()
    assert step._cache == (None, None, {})
    assert session.panel_state("Attach Metadata")["reason"] is None
    assert step._cache[1]["donor"].tolist() == ["x", "y"]  # parsed again
