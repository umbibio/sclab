"""The Split genomes step: registration, prefilled prefixes, History replay
after an h5ad round trip, generated code, then Attach Gene Info per genome."""

import json

import anndata
import numpy as np
import pandas as pd
import pytest

import sclab.methods
from sclab import SCLabDashboard
from sclab.dataset.processor import schema
from sclab.dataset.processor._codegen import LOAD_PLACEHOLDER
from sclab.gui.components._split_genomes import NO_SPLIT
from sclab.methods import SplitGenomes
from sclab.session import Session, read_step_history
from sclab.tools.annotate import split_genomes
from sclab.workflows import builtin

STEP = "Split Genomes"
HUMAN = {"genome": "builtin:GRCh38", "code": "Homo_sapiens.GRCh38"}
MOUSE = {"genome": "builtin:GRCm38", "code": "Mus_musculus.GRCm38"}
NAMES = ["GRCh38_ENSG00000000001", "GRCh38_ENSG00000000002",
         "mm10___ENSMUSG00000000001", "mm10___ENSMUSG00000000002"]  # fmt: skip


def listed(values) -> list:
    return [None if pd.isna(v) else v for v in values]


def make_adata():
    """Cell Ranger multi-genome: prefixed names and a genome column."""
    var = pd.DataFrame(
        {"genome": pd.Categorical(["GRCh38"] * 2 + ["mm10"] * 2)}, index=NAMES
    )
    return anndata.AnnData(np.ones((3, 4), dtype=np.float32), var=var)


def test_registered_hidden_not_in_any_builtin_workflow():
    out = schema.step_schema(SplitGenomes)
    assert out["name"] == "split_genomes" and out["description"] == STEP
    assert out["category"] == "processing"
    names = [s["name"] for s in sclab.methods.list_steps()]
    assert names.index("split_genomes") == names.index("attach_gene_info") - 1
    (listed_,) = [s for s in sclab.methods.list_steps() if s["name"] == "split_genomes"]
    assert listed_["hidden"] and out["hidden"]
    session = Session(make_adata(), workflow="")
    assert STEP not in [s["description"] for s in session.steps()]
    dash = SCLabDashboard(make_adata())
    assert STEP in dash.processor.steps
    for group in dash.processor.main_accordion.children[1:]:
        assert "Split genomes" not in group.titles
    for workflow in builtin().values():
        assert "split_genomes" not in [s.step for s in workflow.steps]


def test_reasons():
    plain = anndata.AnnData(np.ones((2, 3), dtype=np.float32))
    plain.var_names = ["ENSG00000000001", "ENSG00000000002", "ENSG00000000003"]
    state = Session(plain, workflow="").panel_state(STEP)
    assert state["params"]["prefixes"]["value"] == {"": None}
    assert state["reason"] == NO_SPLIT
    reads = make_adata()
    reads.var["gene_id"] = ["a", "b", "c", "d"]
    reads.var["gene_genome"] = pd.Categorical(["x"] * 4)
    session = Session(reads, workflow="")
    assert "already has gene_id and gene_genome" in session.panel_state(STEP)["reason"]
    assert session.panel_state(STEP, {"on_conflict": "replace"})["reason"] is None
    bad = session.panel_state(STEP, {"prefixes": {"GRCh38_": 3}})["reason"]
    assert bad.startswith("prefixes['GRCh38_'] must be")


@pytest.mark.parametrize("column", ["gene_id", "gene_genome"])
def test_one_existing_column_follows_on_conflict(column):
    adata = make_adata()
    adata.var[column] = list("abcd")
    before = adata.var.copy()
    session = Session(adata, workflow="")
    assert f"already has {column}:" in session.panel_state(STEP)["reason"]
    with pytest.raises(ValueError, match=f"already has {column}:"):
        session.run(STEP)
    prefixes = {"GRCh38_": HUMAN, "mm10___": MOUSE}
    with pytest.raises(ValueError, match=rf"already has \['{column}'\]"):
        split_genomes(session.adata, prefixes)
    pd.testing.assert_frame_equal(session.adata.var, before)

    skipped = session.run(STEP, {"on_conflict": "skip"})
    assert skipped["status"] == "success", skipped.get("error")
    pd.testing.assert_frame_equal(session.adata.var, before)

    replaced = session.run(STEP, {"on_conflict": "replace"})
    assert replaced["status"] == "success", replaced.get("error")
    assert session.adata.var["gene_id"].tolist() == [n.split("_")[-1] for n in NAMES]
    expected = [HUMAN["code"]] * 2 + [MOUSE["code"]] * 2
    assert session.adata.var["gene_genome"].tolist() == expected


def test_name_column_off_kept_and_recorded(tmp_path):
    session = Session(make_adata(), workflow="")
    entry = session.run(STEP, {"name_column": False})
    assert entry["status"] == "success", entry.get("error")
    assert entry["params"]["name_column"] is False
    assert entry["params"]["added"] == ["gene_id", "gene_genome"]
    assert "gene_name" not in session.adata.var
    record = json.loads(session.adata.uns["sclab"]["split_genomes"])
    assert record["name_column"] is False and "gene_name" not in record["added"]
    code = session.to_code()
    assert "name_column=False" in code
    namespace = {"input_adata": make_adata()}
    exec(code.replace(LOAD_PLACEHOLDER, "adata = input_adata"), namespace)
    assert "gene_name" not in namespace["adata"].var

    def named():
        adata = make_adata()
        adata.var["symbol"] = ["A", "B", "C", "D"]
        return adata

    session = Session(named(), workflow="")
    messages = []
    session.processor.steps[STEP].update_output = lambda m, clear=True: messages.append(m)
    assert session.panel_state(STEP)["outputs"][0]["location"] == {
        "var": ["gene_id", "gene_genome"]
    }
    entry = session.run(STEP)
    assert entry["status"] == "success", entry.get("error")
    assert entry["params"]["added"] == ["gene_id", "gene_genome"]
    assert messages[-1].endswith("; kept existing symbol")
    assert "gene_name" not in session.adata.var
    assert session.adata.var["symbol"].tolist() == ["A", "B", "C", "D"]
    session.adata.write_h5ad(tmp_path / "named.h5ad")
    saved = anndata.read_h5ad(tmp_path / "named.h5ad")
    target = Session(named(), workflow="")
    (new,) = target.replay(read_step_history(saved))
    assert new["params"] == entry["params"]


def test_an_entry_recorded_without_name_column_replays_without_it():
    session = Session(make_adata(), workflow="")
    session.run(STEP, {"name_column": False})
    (old,) = session.history()
    del old["params"]["name_column"]  # recorded before name_column existed
    target = Session(make_adata(), workflow="")
    (new,) = target.replay([old])
    assert new["status"] == "success" and new["params"]["name_column"] is False
    assert "gene_name" not in target.adata.var
    assert "name_column=False" in target.processor.steps[STEP].to_code(old["params"])


def barnyard():
    """Symbols as var_names (CD3E in both genomes), ``gene_ids`` prefixed."""
    names = ["GRCh38_CD3E", "GRCh38_ACTB", "mm10___CD3E", "mm10___Gapdh"]
    var = pd.DataFrame(
        {"gene_ids": NAMES, "genome": pd.Categorical(["GRCh38"] * 2 + ["mm10"] * 2)},
        index=names,
    )
    return anndata.AnnData(np.ones((3, 4), dtype=np.float32), var=var)


def test_id_column_auto_recorded_as_used_h5ad_replay_and_code(tmp_path):
    session = Session(barnyard(), workflow="")
    state = session.panel_state(STEP)
    assert state["params"]["id_column"]["value"] == "auto"
    messages = []
    session.processor.steps[STEP].update_output = lambda m, clear=True: messages.append(m)
    entry = session.run(STEP)
    assert entry["status"] == "success", entry.get("error")
    assert messages[-1].endswith("; gene_id from gene_ids")
    recorded = entry["params"]
    assert (recorded["id_column"], recorded["n_id_fallback"]) == ("gene_ids", 0)
    step = session.processor.steps[STEP]
    assert "gene_ids" in step.inputs(recorded, session.adata)[0]["location"]["var"]
    assert recorded["duplicates"] == {"n": 0, "examples": []}
    var = session.adata.var.copy()
    assert var["gene_id"].tolist() == [n.split("_")[-1] for n in NAMES]
    assert var["gene_name"].tolist() == ["CD3E", "ACTB", "CD3E", "Gapdh"]

    code = session.to_code()
    assert 'id_column="gene_ids"' in code
    namespace = {"input_adata": barnyard()}
    exec(code.replace(LOAD_PLACEHOLDER, "adata = input_adata"), namespace)
    pd.testing.assert_frame_equal(namespace["adata"].var, var)

    session.adata.write_h5ad(tmp_path / "barnyard.h5ad")
    saved = anndata.read_h5ad(tmp_path / "barnyard.h5ad")
    assert json.loads(saved.uns["sclab"]["split_genomes"])["id_column"] == "gene_ids"
    target = Session(barnyard(), workflow="")
    (new,) = target.replay(read_step_history(saved))
    assert new["params"] == recorded
    pd.testing.assert_frame_equal(target.adata.var, var)

    none = Session(barnyard(), workflow="").run(STEP, {"id_column": None})
    assert none["status"] == "success" and none["params"]["id_column"] is None
    assert "id_column=None" in session.processor.steps[STEP].to_code(none["params"])


def test_a_dev120_entry_replays_with_ids_from_var_names():
    session = Session(barnyard(), workflow="")
    assert session.run(STEP, {"id_column": None})["status"] == "success"
    (old,) = session.history()
    for k in ("id_column", "n_id_fallback", "name_source"):  # not recorded then
        del old["params"][k]
    target = Session(barnyard(), workflow="")
    (new,) = target.replay([old])
    assert new["status"] == "success" and new["params"]["id_column"] is None
    assert target.adata.var["gene_id"].tolist() == ["CD3E", "ACTB", "CD3E", "Gapdh"]
    assert "id_column=None" in target.processor.steps[STEP].to_code(old["params"])


def test_plain_string_targets_resolve_against_the_steps_registry():
    registry = {"organisms": [{"id": "o", "name": "Fooia barii"}],
                "genomes": [{"id": "g", "name": "FB1", "organism": "o"}]}  # fmt: skip
    session = Session(make_adata(), workflow="")
    prefixes = {"GRCh38_": "Fooia_barii.FB1", "mm10___": "builtin:GRCm38"}
    entry = session.run(STEP, {"prefixes": prefixes, "registry": registry})
    assert entry["status"] == "success", entry.get("error")
    expected = {"GRCh38_": {"genome": "g", "code": "Fooia_barii.FB1"},
                "mm10___": {"genome": "builtin:GRCm38", "code": "builtin:GRCm38"}}  # fmt: skip
    recorded = entry["params"]
    assert recorded["prefixes"] == expected
    assert [r["target"] for r in recorded["rows"]] == list(expected.values())
    assert set(recorded["genome_entries"]) == {"g", "builtin:GRCm38"}
    record = json.loads(session.adata.uns["sclab"]["split_genomes"])
    assert record["prefixes"] == expected


def test_run_history_h5ad_replay_code_then_attach(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    session = Session(make_adata(), workflow="")
    state = session.panel_state(STEP)
    assert state["reason"] is None
    assert state["params"]["genome_column"]["value"] == "genome"
    assert state["params"]["prefixes"]["value"] == {"GRCh38_": HUMAN, "mm10___": MOUSE}
    location = {"var": ["gene_id", "gene_genome", "gene_name"]}
    assert state["outputs"][0]["location"] == location
    messages = []
    session.processor.steps[STEP].update_output = lambda m, clear=True: messages.append(m)

    entry = session.run(STEP)
    assert entry["status"] == "success", entry.get("error")
    assert messages == ["2 Homo_sapiens.GRCh38, 2 Mus_musculus.GRCm38; 0 unmapped"]
    recorded = entry["params"]
    assert recorded["prefixes"] == {"GRCh38_": HUMAN, "mm10___": MOUSE}
    entries = recorded["genome_entries"]
    assert set(entries) == {"builtin:GRCh38", "builtin:GRCm38"}
    assert entries["builtin:GRCh38"]["accession"] == "GCA_000001405.15"
    assert [r["n"] for r in recorded["rows"]] == [2, 2]
    assert recorded["counts"] == {"Homo_sapiens.GRCh38": 2, "Mus_musculus.GRCm38": 2}
    assert recorded["duplicates"] == {"n": 0, "examples": []}
    assert recorded["name_column"] is True
    assert recorded["added"] == ["gene_id", "gene_genome", "gene_name"]
    var = session.adata.var.copy()
    assert var["gene_id"].tolist() == [n.split("_")[-1] for n in NAMES]
    assert var["gene_name"].tolist() == var["gene_id"].tolist()

    code = session.to_code()
    assert "sclab.tools.annotate.split_genomes(" in code
    assert 'genome_column="genome"' in code
    assert "name_column" not in code
    namespace = {"input_adata": make_adata()}
    exec(code.replace(LOAD_PLACEHOLDER, "adata = input_adata"), namespace)
    pd.testing.assert_frame_equal(namespace["adata"].var, var)

    session.adata.write_h5ad(tmp_path / "split.h5ad")
    saved = anndata.read_h5ad(tmp_path / "split.h5ad")
    target = Session(make_adata(), workflow="")
    (new,) = target.replay(read_step_history(saved))
    assert new["params"] == recorded
    pd.testing.assert_frame_equal(target.adata.var, var)

    # then Attach Gene Info per genome: matched on gene_id, selected by tag
    (tmp_path / "human.tsv").write_text(
        "gene_id\tname\nENSG00000000001\tTP53\nENSG00000000002\tGAPDH\n"
    )
    (tmp_path / "mouse.tsv").write_text("gene_id\tname\nENSMUSG00000000001\tTrp53\n")
    loaded = Session(saved, workflow="")
    attach = "Attach Gene Info"
    human = {"path": "human.tsv", "genome": HUMAN["code"], "columns": ("name",)}
    assert loaded.panel_state(attach, human)["params"]["key"]["value"] == "gene_id"
    first = loaded.run(attach, human)
    assert first["status"] == "success", first.get("error")
    assert first["params"]["key"] == "gene_id"
    assert first["params"]["provenance"]["n_selected"] == 2
    mouse = {"path": "mouse.tsv", "genome": MOUSE["code"], "columns": ("name",)}
    second = loaded.run(attach, mouse)
    assert second["status"] == "success", second.get("error")
    assert listed(loaded.adata.var["symbol"]) == ["TP53", "GAPDH", "Trp53", None]
    assert loaded.adata.var["gene_genome"].tolist() == var["gene_genome"].tolist()
    assert 'key="gene_id"' in loaded.to_code()
