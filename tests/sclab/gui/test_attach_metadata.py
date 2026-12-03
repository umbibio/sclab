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


def pick(step, name: str):
    """Pick ``name`` in the file browser of the step, as a user would."""
    (path,) = [p for label, p in step.picker.files.options if p.name == name]
    step.picker.files.value = path
    step.picker.add_button.click()
    assert step.picker.status.value == ""


def test_per_sample_table_from_the_file_browser(nb):
    dash = SCLabDashboard(make_adata())
    step = step_of(dash)
    assert "Pick a table file" in step.status.value and step.run_button.disabled
    assert step.picker.tabs.titles == ("Files", "URL", "Upload")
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
    step.picker.upload.value = (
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
    assert ".gz" in step.picker.upload.accept.split(",")
    content = gzip.compress(b"id,donor\n1,a\n2,b\n")
    step.picker.upload.value = (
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
    labels = [label for label, _ in step.picker.files.options]
    assert [lb for lb in labels if lb.startswith("m.tsv.gz · tsv.gz · ")]
    pick(step, "m.tsv.gz")
    assert step.variable_controls["path"].value == "m.tsv.gz"


def test_upload_of_another_type_is_refused(nb):
    step = step_of(SCLabDashboard(make_adata()))
    content = b"x"
    step.picker.upload.value = (
        {
            "name": "data.h5ad",
            "type": "application/octet-stream",
            "size": 1,
            "last_modified": datetime.now(timezone.utc),
            "content": memoryview(content),
        },
    )
    assert "upload a .csv, .tsv, .txt, .xlsx, .csv.gz, .tsv.gz, .txt.gz file" in step.picker.status.value
    assert step.variable_controls["path"].value == ""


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
