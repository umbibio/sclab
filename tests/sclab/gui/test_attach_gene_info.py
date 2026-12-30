"""The Attach Gene Info step: a GTF / GFF3 or a gene table read, matched and
added to var."""

import gzip
import json

import anndata
import numpy as np
import pandas as pd
import pytest

from sclab.dataset.processor._codegen import LOAD_PLACEHOLDER
from sclab.session import Session, read_step_history

STEP = "Attach Gene Info"
T = "\t"
GTF = "".join(
    f'1{T}x{T}gene{T}{i}00{T}{i}50{T}.{T}+{T}.{T}gene_id "G{i}.2"; '
    f'gene_name "Sym{i}"; gene_biotype "protein_coding"; tag "t{i}";\n'
    f'1{T}x{T}exon{T}{i}00{T}{i}50{T}.{T}+{T}.{T}gene_id "G{i}.2"; exon_number "1";\n'
    for i in range(1, 9)
)


def listed(values) -> list:
    """Values as a list, missing ones None (pandas 3 strings give NaN)."""
    return [None if pd.isna(v) else v for v in values]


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


# -- gene aliases: data aligned to an older release ---------------------------

PF_GFF = "".join(
    f"c1{T}VEuPathDB{T}protein_coding_gene{T}{i}00{T}{i}50{T}.{T}+{T}.{T}"
    f"ID=PFX_{i:02d};Name=PfSym{i};description=protein {i}%2C putative"
    f";ebi_biotype=protein_coding\n"
    for i in range(1, 4)
)
TG_GFF = (
    f"c2{T}VEuPathDB{T}protein_coding_gene{T}1{T}50{T}.{T}+{T}.{T}"
    "ID=TGY_01;Name=SAG1;description=surface antigen;ebi_biotype=protein_coding\n"
)


def alias_adata():
    """PFX_01 current, PfOld_2 / TgOld_1 renamed, PfOld_split ambiguous."""
    names = ["PFX_01", "PfOld_2", "PfOld_split", "TgOld_1", "TGY_01", "GFP"]
    var = pd.DataFrame(index=names)
    var["pf"] = [True, True, True, False, False, False]
    var["tg"] = [False, False, False, True, True, False]
    return anndata.AnnData(np.ones((3, 6), dtype=np.float32), var=var)


@pytest.fixture
def alias_files(nb):
    (nb / "PlasmoDB-72_PfakeX.gff").write_text(PF_GFF)
    (nb / "ToxoDB-72_TfakeY.gff").write_text(TG_GFF)
    (nb / "PlasmoDB-72_PfakeX_GeneAliases.txt").write_text(
        "PFX_02\tPfOld_2\nPFX_02\tPfOld_split\nPFX_03\tPfOld_split\n"
    )
    (nb / "ToxoDB-72_TfakeY_GeneAliases.txt").write_text("TGY_01\tTgOld_1\n")
    return nb


def test_aliases_per_genome_history_h5ad_code_and_replay(alias_files, tmp_path):
    session = Session(alias_adata(), workflow="")
    pf = {"path": "PlasmoDB-72_PfakeX.gff", "aliases": "PlasmoDB-72_PfakeX_GeneAliases.txt",
          "alignment_release": "68", "genes": "pf", "columns": ("symbol", "description")}  # fmt: skip
    tg = {"path": "ToxoDB-72_TfakeY.gff", "aliases": "ToxoDB-72_TfakeY_GeneAliases.txt",
          "genes": "tg", "columns": ("symbol", "description"), "on_conflict": "replace"}  # fmt: skip
    state = session.panel_state(STEP, pf)
    assert state["reason"] is None and state["params"]["alignment_release"]["visible"]
    assert [o[1] for o in state["params"]["genes"]["options"]] == [None, "pf", "tg"]
    fresh = Session(alias_adata(), workflow="").panel_state(STEP)
    assert not fresh["params"]["alignment_release"]["visible"]
    messages = []
    session.processor.steps[STEP].update_output = lambda m, clear=True: messages.append(m)
    entry = session.run(STEP, pf)
    assert entry["status"] == "success", entry.get("error")
    assert messages[-1] == (
        "2 of 3 genes matched; ids 1 same, 1 renamed, 1 ambiguous, 0 unknown; "
        "added: symbol, description, gene_id_current, gene_id_status, gene_id_targets"
    )
    recorded = entry["params"]
    provenance = recorded["provenance"]
    assert provenance["genome"] == "PfakeX" and provenance["alignment_release"] == "68"
    assert provenance["gene_info"]["source"] == "PlasmoDB-72_PfakeX.gff"
    assert provenance["gene_info"]["release"] == "72"
    assert {k: provenance["aliases"][k] for k in ("source", "release", "n")} == {
        "source": "PlasmoDB-72_PfakeX_GeneAliases.txt", "release": "72", "n": 3
    }  # fmt: skip
    assert session.run(STEP, tg)["status"] == "success"
    var = session.adata.var.copy()  # writing an h5ad makes its text categorical
    assert var.index.tolist() == alias_adata().var_names.tolist()
    assert listed(var["gene_id_status"]) == [
        "same", "renamed", "ambiguous", "renamed", "same", None
    ]  # fmt: skip
    assert listed(var["symbol"]) == ["PfSym1", "PfSym2", None, "SAG1", "SAG1", None]
    assert listed(var["description"])[1:4] == [
        "protein 2, putative · now PFX_02",
        "now one of PFX_02, PFX_03",
        "surface antigen · now TGY_01",
    ]
    records = json.loads(session.adata.uns["sclab"]["gene_info"])
    assert set(records) == {"PfakeX", "TfakeY"}

    code = session.to_code()
    assert 'aliases="PlasmoDB-72_PfakeX_GeneAliases.txt"' in code
    assert 'alignment_release="68"' in code and 'genes="tg"' in code
    namespace = {"input_adata": alias_adata()}
    exec(code.replace(LOAD_PLACEHOLDER, "adata = input_adata"), namespace)
    pd.testing.assert_frame_equal(namespace["adata"].var, var)

    # through an h5ad: the history (and uns record) survive, and replay
    session.adata.write_h5ad(tmp_path / "a.h5ad")
    saved = anndata.read_h5ad(tmp_path / "a.h5ad")
    assert json.loads(saved.uns["sclab"]["gene_info"]) == records
    assert saved.var["gene_id_status"].astype(object).tolist()[:5] == (
        listed(var["gene_id_status"])[:5]
    )
    history = read_step_history(saved)
    target = Session(alias_adata(), workflow="")
    new = target.replay(history)
    assert [e["params"] for e in new] == [e["params"] for e in session.history()]
    pd.testing.assert_frame_equal(target.adata.var, var)

    # an alias table that changed: refused, nothing applied
    with open(alias_files / "ToxoDB-72_TfakeY_GeneAliases.txt", "a") as f:
        f.write("TGY_01\tTgOld_9\n")
    refused = Session(alias_adata(), workflow="")
    with pytest.raises(ValueError, match="gene alias table .*changed"):
        refused.replay(history)
    assert "symbol" not in refused.adata.var
    (alias_files / "ToxoDB-72_TfakeY_GeneAliases.txt").unlink()
    with pytest.raises(ValueError, match="cannot be read"):
        Session(alias_adata(), workflow="").replay(history)


def test_hosted_genes_table_genome_and_code(alias_files):
    """A hosted-shaped genes table picked as a file: genes without an alias row
    are current, name is written as symbol, genome names the record."""
    (alias_files / "g.genes.tsv").write_text(
        "gene_id\tname\tdescription\nPFX_01\tPfSym1\t\nPFX_02\tPfSym2\t\n"
    )
    session = Session(alias_adata(), workflow="")
    params = {"path": "g.genes.tsv", "id_column": "gene_id", "genes": "pf",
              "aliases": "PlasmoDB-72_PfakeX_GeneAliases.txt", "genome": "mine"}  # fmt: skip
    state = session.panel_state(STEP, params)
    assert state["params"]["columns"]["value"] == ("name", "description")
    assert state["params"]["genome"]["visible"]
    entry = session.run(STEP, params)
    assert entry["status"] == "success", entry.get("error")
    assert entry["params"]["provenance"]["genome"] == "mine"
    assert entry["params"]["added"][0] == "symbol"
    var = session.adata.var
    assert listed(var["symbol"])[:2] == ["PfSym1", "PfSym2"]
    assert listed(var["gene_id_status"])[:2] == ["same", "renamed"]
    assert listed(var["description"])[1] == "now PFX_02"
    code = session.to_code()
    assert 'genome="mine"' in code
    namespace = {"input_adata": alias_adata()}
    exec(code.replace(LOAD_PLACEHOLDER, "adata = input_adata"), namespace)
    pd.testing.assert_frame_equal(namespace["adata"].var, var)
    (new,) = Session(alias_adata(), workflow="").replay(session.history())
    assert new["params"] == entry["params"]


# -- genome=: a human + parasite dataset, each genome's genes tagged ----------


def mixed_adata():
    """SHARED is in both genes tables, GFP in none."""
    names = ["PFX_01", "PfOld_2", "PfOld_split", "ENSGF1", "ENSGF2", "SHARED", "GFP"]
    var = pd.DataFrame({"note": list("abcdefg")}, index=names)
    return anndata.AnnData(np.ones((3, 7), dtype=np.float32), var=var)


@pytest.fixture
def mixed_files(alias_files):
    with open(alias_files / "PlasmoDB-72_PfakeX.gff", "a") as f:
        f.write(
            f"c1{T}VEuPathDB{T}protein_coding_gene{T}900{T}950{T}.{T}+{T}.{T}"
            "ID=SHARED;Name=PfShared;description=parasite side\n"
        )
    (alias_files / "human.tsv").write_text(  # ENSGF2 is versioned here only
        "gene_id\tname\tdescription\n"
        "ENSGF1\tHA\thuman a\nENSGF2.5\tHB\t\nSHARED\tHS\thuman side\n"
    )
    return alias_files


PARASITE = {"path": "PlasmoDB-72_PfakeX.gff", "genome": "Pf",
            "aliases": "PlasmoDB-72_PfakeX_GeneAliases.txt",
            "columns": ("symbol", "description")}  # fmt: skip
# aliases "": a session keeps the values set by its previous run
HUMAN = {"path": "human.tsv", "genome": "human", "aliases": "",
         "columns": ("name", "description")}  # fmt: skip


def check_mixed(var):
    assert listed(var["gene_genome"]) == [
        "Pf", "Pf", "Pf", "human", "human", "Pf", None
    ]  # fmt: skip
    assert listed(var["symbol"]) == [
        "PfSym1", "PfSym2", None, "HA", "HB", "PfShared", None
    ]  # fmt: skip
    assert listed(var["description"]) == [
        "protein 1, putative", "protein 2, putative · now PFX_02",
        "now one of PFX_02, PFX_03", "human a", None, "parasite side", None,
    ]  # fmt: skip
    # the human run has no aliases: the status columns stay the parasite's
    assert listed(var["gene_id_status"]) == [
        "same", "renamed", "ambiguous", None, None, "same", None
    ]  # fmt: skip
    assert listed(var["gene_id_targets"]) == [
        "", "PFX_02", "PFX_02;PFX_03", None, None, "", None
    ]  # fmt: skip
    assert var["note"].astype(str).tolist() == list("abcdefg")


def test_genome_tags_history_h5ad_code_and_replay(mixed_files, tmp_path):
    session = Session(mixed_adata(), workflow="")
    fresh = session.panel_state(STEP)["params"]["genome"]
    assert fresh["visible"]  # also without aliases
    messages = []
    session.processor.steps[STEP].update_output = lambda m, clear=True: messages.append(m)
    first = session.run(STEP, PARASITE)
    assert first["status"] == "success", first.get("error")
    assert messages[-1] == (
        "3 of 4 genes matched; ids 2 same, 1 renamed, 1 ambiguous, 0 unknown; "
        "4 tagged Pf; added: symbol, description, gene_id_current, "
        "gene_id_status, gene_id_targets, gene_genome"
    )
    # through an h5ad (categorical columns): the second run, with "error"
    session.adata.copy().write_h5ad(tmp_path / "one.h5ad")
    loaded = anndata.read_h5ad(tmp_path / "one.h5ad")
    second_session = Session(loaded, workflow="")
    reloaded = second_session.run(STEP, HUMAN)
    assert reloaded["status"] == "success", reloaded.get("error")
    check_mixed(second_session.adata.var)

    state = session.panel_state(STEP, HUMAN)
    assert state["inputs"] == [{"location": {"var": ["gene_genome"]}}]
    second = session.run(STEP, HUMAN)
    assert second["status"] == "success", second.get("error")
    assert messages[-1] == (
        "2 of 2 genes matched on 'gene_id'; 2 tagged human, 1 skipped "
        "(another genome's); added: symbol, description, gene_genome"
    )
    var = session.adata.var.copy()
    check_mixed(var)
    assert isinstance(var["gene_genome"].dtype, pd.CategoricalDtype)
    records = json.loads(session.adata.uns["sclab"]["gene_info"])
    assert set(records) == {"Pf", "human"}
    assert (records["Pf"]["n_tagged"], records["Pf"]["n_conflict"]) == (4, 0)
    assert records["Pf"]["status_counts"] == {
        "same": 2, "renamed": 1, "ambiguous": 1, "unknown": 0
    }  # fmt: skip
    human = records["human"]
    assert (human["n_tagged"], human["n_conflict"]) == (2, 1)
    assert human["aliases"] is None and "status_counts" not in human
    assert human["gene_info"]["source"] == "human.tsv"

    code = session.to_code()
    assert 'genome="Pf"' in code and 'genome="human"' in code
    namespace = {"input_adata": mixed_adata()}
    exec(code.replace(LOAD_PLACEHOLDER, "adata = input_adata"), namespace)
    pd.testing.assert_frame_equal(namespace["adata"].var, var)

    session.adata.write_h5ad(tmp_path / "two.h5ad")
    saved = anndata.read_h5ad(tmp_path / "two.h5ad")
    check_mixed(saved.var)
    target = Session(mixed_adata(), workflow="")
    new = target.replay(read_step_history(saved))
    assert [e["params"] for e in new] == [e["params"] for e in session.history()]
    pd.testing.assert_frame_equal(target.adata.var, var)


def test_without_aliases_records_and_code_unchanged(nb):
    session = Session(make_adata(), workflow="")
    entry = session.run(STEP, {"path": "genes.gtf.gz", "on_conflict": "replace"})
    assert "provenance" not in entry["params"]
    assert entry["params"]["aliases"] is None and entry["params"]["genes"] is None
    code = session.to_code()
    assert "aliases=" not in code and "genes=" not in code and "genome=" not in code
    assert "gene_info" not in session.adata.uns.get("sclab", {})
