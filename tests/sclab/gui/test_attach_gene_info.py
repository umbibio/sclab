"""The Attach Gene Info step: a GTF / GFF3 or a gene table read, matched and
added to var."""

import gzip

import anndata
import numpy as np
import pandas as pd
import pytest

from sclab.dataset.processor._codegen import LOAD_PLACEHOLDER
from sclab.session import Session

STEP = "Attach Gene Info"
T = "\t"
GTF = "".join(
    f'1{T}x{T}gene{T}{i}00{T}{i}50{T}.{T}+{T}.{T}gene_id "G{i}.2"; '
    f'gene_name "Sym{i}"; gene_biotype "protein_coding"; tag "t{i}";\n'
    f'1{T}x{T}exon{T}{i}00{T}{i}50{T}.{T}+{T}.{T}gene_id "G{i}.2"; exon_number "1";\n'
    for i in range(1, 9)
)


def make_adata():
    """10 genes, G1..G8 in the annotation (without their versions)."""
    var = pd.DataFrame({"symbol": ["old"] * 10}, index=[f"G{i}" for i in range(1, 11)])
    return anndata.AnnData(np.ones((4, 10), dtype=np.float32), var=var)


@pytest.fixture
def nb(tmp_path, monkeypatch):
    """The notebook folder (cwd), with genes.gtf.gz."""
    monkeypatch.chdir(tmp_path)
    with gzip.open(tmp_path / "genes.gtf.gz", "wt") as f:
        f.write(GTF)
    return tmp_path


def test_run_history_code_and_replay(nb):
    session = Session(make_adata(), workflow="")
    params = {"path": "genes.gtf.gz", "fields": "tag", "on_conflict": "keep_both"}
    state = session.panel_state(STEP, params)
    assert state["reason"] is None
    columns = state["params"]["columns"]["value"]
    assert columns == ("symbol", "biotype", "description", "tag")
    messages = []
    step = session.processor.steps[STEP]
    step.update_output = lambda message, clear=True: messages.append(message)

    entry = session.run(STEP, params)
    assert entry["status"] == "success"
    assert messages == ["8 of 10 genes matched; added: symbol_2, biotype, tag"]
    recorded = entry["params"]
    assert recorded["path_file"] == "genes.gtf.gz"
    assert len(recorded["path_sha256"]) == 64
    assert recorded["fields"] == ["tag"] and recorded["id_attr"] is None
    assert (recorded["matched"], recorded["total"]) == (8, 10)
    assert recorded["added"] == ["symbol_2", "biotype", "tag"]
    assert recorded["strip_version"] is True
    var = session.adata.var
    assert var["symbol"].tolist() == ["old"] * 10  # kept
    assert var["symbol_2"].tolist()[:2] == ["Sym1", "Sym2"]
    assert var["symbol_2"].iloc[8:].isna().all()  # unmatched: missing
    (result,) = [r for r in session.results() if r["step"] == STEP]
    assert result["location"] == {"var": ["symbol_2", "biotype", "tag"]}

    code = session.to_code()
    assert "genes = sclab.io.read_gene_annotation(" in code
    assert "sclab.tools.annotate.attach_gene_info(" in code
    namespace = {"input_adata": make_adata()}
    exec(code.replace(LOAD_PLACEHOLDER, "adata = input_adata"), namespace)
    pd.testing.assert_frame_equal(namespace["adata"].var, var)

    target = Session(make_adata(), workflow="")
    (new,) = target.replay(session.history())
    assert new["params"] == recorded
    pd.testing.assert_frame_equal(target.adata.var, var)

    with gzip.open(nb / "genes.gtf.gz", "at") as f:  # the file changed: refused
        f.write("# edited\n")
    with pytest.raises(ValueError, match="missing or changed"):
        Session(make_adata(), workflow="").replay(session.history())


def test_params_id_attr_key_and_id_column(nb):
    adata = make_adata()
    adata.var["name"] = [f"Sym{i}" for i in range(1, 11)]
    session = Session(adata, workflow="")
    params = {
        "path": "genes.gtf.gz",
        "id_attr": "gene_name",
        "key": "name",
        "id_column": "gene_id",
        "columns": ("biotype", "start"),
    }
    state = session.panel_state(STEP, params)
    assert state["inputs"] == [{"location": {"var": ["name"]}}]
    assert state["outputs"][0]["location"] == {"var": ["biotype", "start"]}
    entry = session.run(STEP, params)
    assert entry["status"] == "success" and entry["params"]["matched"] == 8
    assert session.adata.var["start"].tolist()[:2] == [100, 200]
    code = session.to_code()
    assert 'id_attr="gene_name"' in code and "location=False" not in code

    # nothing matched: the run fails, nothing is added
    entry = session.run(STEP, {**params, "key": None, "on_conflict": "replace"})
    assert entry["status"] == "failed" and "No genes match" in entry["error"]


def test_on_conflict_error_fails_the_run(nb):
    session = Session(make_adata(), workflow="")
    entry = session.run(STEP, {"path": "genes.gtf.gz"})
    assert entry["status"] == "failed" and "already has" in entry["error"]
    assert list(session.adata.var.columns) == ["symbol"]
    entry = session.run(STEP, {"path": "genes.gtf.gz", "on_conflict": "skip"})
    assert entry["params"]["added"] == ["biotype"]
    reason = Session(make_adata(), workflow="").panel_state(STEP)["reason"]
    assert reason.startswith("Pick an annotation file")


def test_accepts_annotation_suffixes():
    from sclab._io import suffix_of
    from sclab.gui.components import AttachGeneInfo

    (file_param,) = [p for p in AttachGeneInfo.params if p.name == "path"]
    assert file_param.kind == "annotation"
    names = ["Homo_sapiens.GRCh38.115.gtf.gz", "a.gff3", "b.GFF.gz", "c.gtf"]
    assert all(suffix_of(n).lower() in file_param.suffixes for n in names)
    assert suffix_of("genes.h5ad") not in file_param.suffixes


def make_tables(nb):
    """The same genes as a TSV and a CSV.gz, the (versioned) ids in the 2nd column."""
    table = pd.DataFrame(
        {
            "name": [f"Sym{i}" for i in range(1, 9)],
            "ensembl": [f"G{i}.2" for i in range(1, 9)],
            "kind": [f"k{i}" for i in range(1, 9)],
        }
    )
    table.to_csv(nb / "genes.tsv", sep=T, index=False)
    table.to_csv(nb / "genes.csv.gz", index=False)
    return table


@pytest.mark.parametrize("name", ["genes.tsv", "genes.csv.gz"])
def test_table_run_history_code_and_replay(nb, name):
    make_tables(nb)
    session = Session(make_adata(), workflow="")
    params = {"path": name, "on_conflict": "replace"}
    state = session.panel_state(STEP, params)
    assert state["reason"] is None
    shown = {k: p["visible"] for k, p in state["params"].items()}
    assert not any(shown[k] for k in ("feature", "id_attr", "fields"))
    assert all(shown[k] for k in ("columns", "key", "id_column", "on_conflict"))
    assert state["params"]["columns"]["value"] == ("name", "ensembl", "kind")
    id_options = state["params"]["id_column"]["options"]
    assert [o[0] for o in id_options] == ["auto (best match)", "name", "ensembl", "kind"]
    messages = []
    session.processor.steps[STEP].update_output = lambda m, clear=True: messages.append(m)

    entry = session.run(STEP, params)
    assert entry["status"] == "success"
    assert messages == ["8 of 10 genes matched on 'ensembl'; added: name, ensembl, kind"]
    recorded = entry["params"]
    assert recorded["path_file"] == name and len(recorded["path_sha256"]) == 64
    assert (recorded["matched"], recorded["added"]) == (8, ["name", "ensembl", "kind"])
    var = session.adata.var
    assert var["name"].tolist()[:2] == ["Sym1", "Sym2"]
    assert var["name"].iloc[8:].isna().all()
    (result,) = [r for r in session.results() if r["step"] == STEP]
    assert result["location"] == {"var": ["name", "ensembl", "kind"]}

    code = session.to_code()
    assert f'genes = sclab.io.read_table("{name}")' in code
    assert "read_gene_annotation" not in code
    namespace = {"input_adata": make_adata()}
    exec(code.replace(LOAD_PLACEHOLDER, "adata = input_adata"), namespace)
    pd.testing.assert_frame_equal(namespace["adata"].var, var)

    target = Session(make_adata(), workflow="")
    (new,) = target.replay(session.history())
    assert new["params"] == recorded
    pd.testing.assert_frame_equal(target.adata.var, var)

    (nb / name).write_bytes((nb / name).read_bytes() + b"\n\n")  # changed: refused
    with pytest.raises(ValueError, match="missing or changed"):
        Session(make_adata(), workflow="").replay(session.history())


def test_table_id_column_columns_and_no_match(nb):
    make_tables(nb)
    session = Session(make_adata(), workflow="")
    params = {"path": "genes.tsv", "id_column": "ensembl", "on_conflict": "replace"}
    state = session.panel_state(STEP, params)
    assert state["params"]["columns"]["value"] == ("name", "kind")  # not the id
    code = session.run(STEP, {**params, "columns": ("name",)})["params"]
    assert code["added"] == ["name"] and code["matched"] == 8
    assert 'read_table("genes.tsv", on="ensembl")' in session.to_code()

    entry = session.run(STEP, {**params, "id_column": "kind"})  # ids: no match
    assert entry["status"] == "failed" and "No genes match" in entry["error"]
    assert "'ID attribute'" not in entry["error"]


def test_table_unreadable_and_gff_params_visible(nb):
    (nb / "bad.csv").write_bytes(b"")  # no columns
    session = Session(make_adata(), workflow="")
    reason = session.panel_state(STEP, {"path": "bad.csv"})["reason"]
    assert reason.startswith("Cannot use bad.csv")
    shown = session.panel_state(STEP, {"path": "genes.gtf.gz"})["params"]
    assert all(shown[k]["visible"] for k in ("feature", "id_attr", "fields"))
    shown = session.panel_state(STEP)["params"]  # no file yet
    assert all(shown[k]["visible"] for k in ("feature", "id_attr", "fields"))


def test_accepts_table_suffixes():
    from sclab._io import suffix_of
    from sclab.gui.components import AttachGeneInfo

    (file_param,) = [p for p in AttachGeneInfo.params if p.name == "path"]
    names = ["a.tsv", "b.CSV.gz", "c.txt", "d.txt.gz", "e.xlsx", "f.gtf.gz", "g.gff3"]
    assert all(suffix_of(n).lower() in file_param.suffixes for n in names)
    assert suffix_of("genes.h5ad") not in file_param.suffixes
