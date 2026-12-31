"""sclab.dataset_info: the publication metadata record, its checks and its step."""

import json
import subprocess
import sys
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import pytest

from sclab import dataset_info as di
from sclab.dataset.processor._codegen import LOAD_PLACEHOLDER
from sclab.session import Session

STEP = "Edit Dataset Info"
ETHNICITIES = "HANCESTRO:0005 || HANCESTRO:0014"
SAMPLES = ["s1", "s1", "s2", "s2", "s3", "s3"]
INFO = {
    "tissue_ontology_term_id": {
        "from": "sample",
        "map": {"s1": "UBERON:0002048", "s2": "UBERON:0002107", "s3": "UBERON:0002048"},
    },
    "tissue_type": "tissue",
    "is_primary_data": True,
    "donor_id": {"from": "sample"},
    "feature_reference": "NCBITaxon:5811",
    "organism_ontology_term_id": "NCBITaxon:5811",
    "title": "Tachyzoites",
    "batch_condition": ["sample"],
    "genome": [{"assembly": "ME49", "annotation": "ToxoDB 68"}],
    "accessions": [{"db": "GEO", "id": "GSE1"}],
    "description": "A test",
}


def make_adata(n_genes: int = 4) -> anndata.AnnData:
    obs = pd.DataFrame(
        {"sample": pd.Categorical(SAMPLES), "lane": [1, 1, 2, 2, 3, 3]},
        index=[f"c{i}" for i in range(6)],
    )
    var = pd.DataFrame(index=[f"ENSG{i:011d}" for i in range(n_genes)])
    X = np.arange(6 * n_genes, dtype=np.float32).reshape(6, n_genes) + 1
    return anndata.AnnData(X, obs=obs, var=var)


def by_field(items: list[dict]) -> dict:
    return {i["field"]: i for i in items}


def test_constants_and_mappings():
    adata = make_adata()
    di.write(adata, INFO)
    obs = adata.obs
    assert obs["tissue_ontology_term_id"].tolist()[::2] == [
        "UBERON:0002048",
        "UBERON:0002107",
        "UBERON:0002048",
    ]
    assert isinstance(obs["tissue_type"].dtype, pd.CategoricalDtype)
    assert obs["is_primary_data"].dtype == bool and obs["is_primary_data"].all()
    assert obs["donor_id"].tolist() == SAMPLES  # copied as text
    assert (adata.var["feature_reference"] == "NCBITaxon:5811").all()
    assert adata.uns["title"] == "Tachyzoites"
    stored = json.loads(adata.uns["sclab"]["dataset_info"])
    assert stored == {k: INFO[k] for k in ("genome", "accessions", "description")}

    # numbers mapped by their text; values not mapped are left empty
    di.write(adata, {"condition": {"from": "lane", "map": {"1": "ctrl", "2": "IFN"}}})
    assert obs["condition"].tolist()[:4] == ["ctrl", "ctrl", "IFN", "IFN"]
    assert obs["condition"].isna().tolist() == [False] * 4 + [True] * 2
    # the cells' strain, per sample (sclab's own: CELLxGENE has none)
    di.write(adata, {"strain": {"from": "sample", "map": {"s1": "RH", "s2": "ME49"}}})
    assert obs["strain"].tolist()[:4:2] == ["RH", "ME49"]
    assert obs["strain"].isna().sum() == 2
    assert di.BY_NAME["strain"].cellxgene is None
    di.write(adata, {"is_primary_data": {"from": "sample", "map": {"s1": False}}})
    assert obs["is_primary_data"].dtype == "boolean"
    assert obs["is_primary_data"].isna().sum() == 4

    info = di.read(adata)
    assert info["tissue_type"] == "tissue"
    assert info["tissue_ontology_term_id"] == {
        "values": {"UBERON:0002048": 4, "UBERON:0002107": 2},
        "n_values": 2,
        "missing": 0,
    }
    assert info["condition"]["missing"] == 2
    assert info["genome"] == INFO["genome"]

    # None removes; the other fields are kept
    di.write(adata, {"tissue_type": None, "title": None, "description": None})
    assert "tissue_type" not in obs and "title" not in adata.uns
    assert "description" not in di.read(adata) and "genome" in di.read(adata)


@pytest.mark.parametrize(
    "info, match",
    [
        ({"tissue_label": "lung"}, "Unknown dataset info fields"),
        ({"batch": "x"}, "Unknown dataset info fields"),  # use batch_condition
        ({"tissue": {"from": "nope"}}, "no column 'nope'"),
        ({"tissue": {"map": {}}}, "a mapping is"),
        ({"is_primary_data": "yes"}, "must be bool"),
        ({"is_primary_data": {"from": "sample", "map": {"s1": "y"}}}, "map values"),
        ({"batch_condition": "sample"}, "must be list"),
        ({"genome": "GRCh38"}, "must be dict"),
    ],
)
def test_write_refuses_malformed_info(info, match):
    adata = make_adata()
    before = adata.copy()
    with pytest.raises(ValueError, match=match):
        di.write(adata, {"title": "kept out", **info})
    assert "title" not in adata.uns and adata.obs.equals(before.obs)


def test_h5ad_round_trip(tmp_path):
    adata = make_adata()
    di.write(adata, INFO)
    di.write(adata, {"is_primary_data": {"from": "sample", "map": {"s1": False}}})
    path = tmp_path / "info.h5ad"
    adata.write_h5ad(path)
    back = anndata.read_h5ad(path)
    assert di.read(back) == di.read(adata)
    assert di.check(back) == di.check(adata)
    assert isinstance(back.uns["sclab"]["dataset_info"], str)  # JSON, no pickle


def test_checklist_states():
    adata = make_adata()
    adata.obsm["X_umap"] = np.zeros((6, 2))
    di.write(
        adata,
        {
            "assay_ontology_term_id": "EFO:0009922",
            "tissue_ontology_term_id": {
                "from": "sample",
                "map": {"s1": "UBERON:0002048"},
            },
            "cell_type_ontology_term_id": "UBERON:0002048",  # not a CL term
            "development_stage_ontology_term_id": "HsapDv:abc",  # malformed
            "disease_ontology_term_id": "MONDO:0043004 || MONDO:0004604",  # unsorted
            "sex_ontology_term_id": "unknown",
            "self_reported_ethnicity_ontology_term_id": ETHNICITIES,
            "suspension_type": "cells",
            "default_embedding": "X_tsne",
            "batch_condition": ["sample", "lane", "nope"],
            "organism_ontology_term_id": "NCBITaxon:5811",
            "genome": {"annotation": "Ensembl 116"},
        },
    )
    adata.obs["tissue_type"] = pd.Categorical(["tissue"] * 5 + [np.nan])
    items = di.check(adata)
    assert [i["field"] for i in items] == [f.name for f in di.FIELDS]
    assert all(set(i) == {"field", "location", "status", "message"} for i in items)
    status = {k: v["status"] for k, v in by_field(items).items()}
    assert status["assay_ontology_term_id"] == "present"
    assert status["assay"] == "missing"
    assert status["tissue_ontology_term_id"] == "partial"
    assert status["tissue_type"] == "partial"
    assert status["cell_type_ontology_term_id"] == "invalid"
    assert status["development_stage_ontology_term_id"] == "invalid"
    assert status["disease_ontology_term_id"] == "invalid"
    assert status["sex_ontology_term_id"] == "present"
    assert status["self_reported_ethnicity_ontology_term_id"] == "present"
    assert status["suspension_type"] == "invalid"
    assert status["default_embedding"] == "invalid"
    assert status["batch_condition"] == "invalid"
    assert status["organism_ontology_term_id"] == "present"  # any NCBITaxon
    assert status["genome"] == "invalid"
    message = by_field(items)["cell_type_ontology_term_id"]["message"]
    assert "'UBERON:0002048' is not a CL / ZFA / FBbt / WBbt term id" == message
    assert by_field(items)["batch_condition"]["message"] == "no obs columns ['nope']"


def test_batch_column_hint():
    adata = make_adata()
    assert by_field(di.check(adata))["batch_condition"]["message"] == ""
    adata.obs["batch"] = "b1"
    item = by_field(di.check(adata))["batch_condition"]
    assert item["status"] == "missing"
    assert item["message"] == (
        "the 'batch' column looks like one; add it to batch_condition"
    )
    assert "batch" not in [f.name for f in di.FIELDS]
    di.write(adata, {"batch_condition": ["batch"]})
    assert by_field(di.check(adata))["batch_condition"]["status"] == "present"


def test_check_never_raises():
    adata = make_adata()
    adata.uns["sclab"] = {"dataset_info": "{not json"}
    adata.uns["title"] = 5
    adata.obs["donor_id"] = [{"a": 1}] * 6  # unhashable values
    status = {i["field"]: i["status"] for i in di.check(adata)}
    assert status["title"] == "invalid" and status["donor_id"] == "invalid"
    assert status["description"] == "missing"
    assert di.cellxgene_check(adata)


def compliant() -> anndata.AnnData:
    adata = make_adata()
    adata.obsm["X_umap"] = np.zeros((6, 2), dtype=np.float32)
    di.write(
        adata,
        {
            "assay_ontology_term_id": "EFO:0009922",
            "tissue_ontology_term_id": "UBERON:0002048",
            "tissue_type": "tissue",
            "disease_ontology_term_id": "PATO:0000461",
            "development_stage_ontology_term_id": "HsapDv:0000087",
            "sex_ontology_term_id": "PATO:0000383",
            "self_reported_ethnicity_ontology_term_id": "unknown",
            "cell_type_ontology_term_id": "CL:0000057",
            "donor_id": {"from": "sample"},
            "suspension_type": "cell",
            "is_primary_data": True,
            "feature_is_filtered": False,
            "organism_ontology_term_id": "NCBITaxon:9606",
            "title": "Lung",
            "default_embedding": "X_umap",
            "batch_condition": ["sample"],
            "genome": {"assembly": "GRCh38", "annotation": "GENCODE v48"},
        },
    )
    return adata


def test_cellxgene_check_compliant():
    adata = compliant()
    before = adata.copy()
    assert di.cellxgene_check(adata) == []
    assert adata.obs.equals(before.obs) and adata.uns.keys() == before.uns.keys()


def test_cellxgene_check_bare():
    adata = make_adata()
    adata.var_names = [f"Gene{i}" for i in range(adata.n_vars)]
    adata.layers["counts"] = adata.X.copy()
    adata.X = adata.X / 3  # normalized: no counts in X, no raw
    problems = by_field(di.cellxgene_check(adata))
    required = {f.name for f in di.FIELDS if f.cellxgene == "required"}
    assert required <= set(problems)
    assert all(problems[k]["status"] == "missing" for k in required)
    assert problems["X_*"]["status"] == "missing"
    assert "move the counts layer to adata.raw" in problems["raw"]["message"]
    assert "Ensembl" in problems["index"]["message"]


def test_cellxgene_check_flags_what_cellxgene_adds_or_forbids():
    adata = compliant()
    adata.raw = adata.copy()
    adata.X = adata.X / 2
    adata.obsm["X_1bad"] = np.zeros((6, 2))
    di.write(
        adata,
        {
            "tissue": "lung",
            "feature_name": "A",
            "organism": "Homo sapiens",
            "organism_ontology_term_id": "NCBITaxon:5811",
            "contributors": ["A. Person"],
        },
    )
    adata.obs["organism"] = "human"  # retired from obs in 6.0.0
    adata.uns["schema_version"] = "5.0.0"
    problems = by_field(di.cellxgene_check(adata))
    assert set(problems) == {
        "tissue",
        "feature_name",
        "organism",
        "organism_ontology_term_id",
        "contributors",
        "schema_version",
        "X_1bad",
    }
    assert all(p["status"] == "invalid" for p in problems.values())
    assert (
        "moved to uns"
        in [
            p["message"]
            for p in di.cellxgene_check(adata)
            if p["field"] == "organism" and p["location"] == "obs"
        ][0]
    )


def test_step_history_code_and_replay():
    session = Session(make_adata(), workflow="")
    state = session.panel_state(STEP)
    assert state["reason"] == "Set the dataset info fields to save"
    bad = session.panel_state(STEP, {"info": {"tissue": {"from": "nope"}}})
    assert "no column 'nope'" in bad["reason"]

    entry = session.run("dataset_info", {"info": INFO})
    assert entry["status"] == "success"
    assert entry["params"] == {"info": INFO}  # constants and mappings only
    assert json.loads(json.dumps(session.history()[-1])) == session.history()[-1]
    inputs = session.panel_state(STEP, {"info": INFO})["inputs"]
    assert inputs == [{"location": {"obs": ["sample"]}}]

    code = session.to_code()
    assert "import sclab.dataset_info" in code
    assert "sclab.dataset_info.write(" in code
    namespace = {"input_adata": make_adata()}
    exec(code.replace(LOAD_PLACEHOLDER, "adata = input_adata"), namespace)
    assert di.read(namespace["adata"]) == di.read(session.adata)
    pd.testing.assert_frame_equal(namespace["adata"].obs, session.adata.obs)

    target = Session(make_adata(), workflow="")
    (new,) = target.replay(session.history())
    assert new["params"] == entry["params"]
    assert di.read(target.adata) == di.read(session.adata)


def test_session_dataset_info_is_json():
    adata = make_adata()
    adata.var["genome"] = "GRCh38"  # Cell Ranger's column: a genome suggestion
    session = Session(adata, workflow="")
    session.run(STEP, {"info": {"title": "T"}})
    out = session.dataset_info()
    assert json.loads(json.dumps(out)) == out
    assert out["info"] == {"title": "T"}
    assert len(out["checklist"]) == len(out["fields"]) == len(di.FIELDS)
    assert out["suggested"]["genome"] == [
        {
            "assembly": "GRCh38",
            "annotation": None,
            "organism": "Homo sapiens",
            "accession": "GCA_000001405.15",
        }
    ]
    session.adata.var["genome"] = "GRCh38.p14"  # a patch: not GRCh38's accession
    (genome,) = session.dataset_info()["suggested"]["genome"]
    assert genome["assembly"] == "GRCh38.p14" and "accession" not in genome
    assert out["suggested"]["organism_ontology_term_id"] == "NCBITaxon:9606"
    assert "genome" not in di.read(session.adata)  # suggested, not written


def test_import_is_light():
    src = Path(__file__).resolve().parents[2] / "src"
    code = (
        f"import sys; sys.path.insert(0, {str(src)!r}); "
        "import sclab.dataset_info; "
        "heavy = ['anndata', 'scipy', 'matplotlib', 'scanpy', 'ipywidgets', "
        "'plotly', 'sclab.dataset', 'sclab.utils']; "
        "loaded = [m for m in heavy if m in sys.modules]; assert not loaded, loaded"
    )
    subprocess.run([sys.executable, "-I", "-c", code], check=True)


def test_organisms_taxon_id(tmp_path):
    strain = {"id": "me49", "name": "ME49", "organism": "tg", "taxon_id": "508771"}
    registry = {
        "version": 2,
        "organisms": [{"id": "tg", "name": "T. gondii", "taxon_id": "5811"}],
        "strains": [{**strain, "aliases": ["Me-49"]}],
    }

    def item(value, registry=None):
        adata = make_adata()
        di.write(adata, {"organisms": [{"organism": "tg", **value}]})
        path = tmp_path / "taxon.h5ad"
        adata.write_h5ad(path)
        back = anndata.read_h5ad(path)
        assert di.read(back)["organisms"] == [{"organism": "tg", **value}]
        return by_field(di.check(back, registry))["organisms"]

    for value in ({}, {"taxon_id": None}, {"taxon_id": "5811"}):
        assert item(value)["status"] == "present"
        out = item(value, registry)
        assert (out["status"], out["message"]) == ("present", "")
    for bad in (5811, "NCBITaxon:5811", "58a", "", "\u00b2"):
        out = item({"taxon_id": bad})
        assert out["status"] == "invalid" and "as text" in out["message"]
    out = item({"taxon_id": "9606"}, registry)
    assert out["status"] == "present"
    assert out["message"] == "taxon_id '9606' is not T. gondii's (5811)"
    for name in ("me49", "ME49", "Me-49"):
        for taxon in ("5811", "508771"):
            assert item({"strain": name, "taxon_id": taxon}, registry)["message"] == ""
        assert item({"strain": name, "taxon_id": "9606"}, registry)["message"]
    assert item({"taxon_id": "508771"}, registry)["message"]  # strain not given
