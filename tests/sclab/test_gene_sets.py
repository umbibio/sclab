"""sclab.gene_sets: shapes, gene lists, OBO / GAF reading with the lab's GO
method (parity with ``tgrn.ontology`` when it can be imported), and the Gene
Set Scores step."""

import gzip
import io
import json
import sys
import warnings
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sclab import gene_sets as gs
from sclab.dataset.processor._codegen import LOAD_PLACEHOLDER
from sclab.preprocess import gene_set_scores
from sclab.preprocess._gene_set_scores import score_columns
from sclab.session import Session, read_step_history

LAB_SRC = "/home/agent/work/20260821-pipeline-design/src"  # read-only
REAL_OBO = Path("/exchange/inbox/go.obo")
REAL_GAF = Path("/exchange/inbox/ToxoDB-68_TgondiiME49_Curated_GO.gaf")

# -- a synthetic ontology and annotation file ---------------------------------

OBO = """format-version: 1.2
data-version: releases/2026-01-01
ontology: go

[Term]
id: GO:0008150
name: biological_process
namespace: biological_process

[Term]
id: GO:0003674
name: molecular_function
namespace: molecular_function

[Term]
id: GO:0005575
name: cellular_component
namespace: cellular_component

[Term]
id: GO:0000001
name: process A
namespace: biological_process
is_a: GO:0008150 ! biological_process

[Term]
id: GO:0000002
name: process B
namespace: biological_process
alt_id: GO:0000102
is_a: GO:0000001 ! process A

[Term]
id: GO:0000003
name: process C
namespace: biological_process
is_a: GO:0008150 ! biological_process
relationship: part_of GO:0000002 ! process B

[Term]
id: GO:0000004
name: regulation of process B
namespace: biological_process
is_a: GO:0008150 ! biological_process
relationship: regulates GO:0000002 ! process B

[Term]
id: GO:0000005
name: obsolete X
namespace: biological_process
is_obsolete: true
replaced_by: GO:0000003

[Term]
id: GO:0000006
name: obsolete Y
namespace: biological_process
is_obsolete: true
consider: GO:0000001

[Term]
id: GO:0000010
name: activity M
namespace: molecular_function
is_a: GO:0003674 ! molecular_function
relationship: part_of GO:0000001 ! process A

[Term]
id: GO:0000020
name: compartment K
namespace: cellular_component
is_a: GO:0005575 ! cellular_component

[Term]
id: GO:0000021
name: part of K
namespace: cellular_component
is_a: GO:0005575 ! cellular_component
relationship: part_of GO:0000020 ! compartment K

[Typedef]
id: part_of
name: part of
"""


def _row(gene, go, evidence, aspect, qualifier="involved_in"):
    cols = ["DB", gene, f"sym_{gene}", qualifier, go, "PMID:1", evidence, ""]
    cols += [aspect, "name", "", "protein", "taxon:5811", "20240403", "DB", "", ""]
    return "\t".join(cols) + "\n"


GAF = "!gaf-version: 2.2\n!generated-by: test\n" + "".join(
    [
        _row("g1", "GO:0000102", "IDA", "P"),  # alt_id -> GO:0000002
        _row("g2", "GO:0000003", "IEA", "P"),  # IEA kept; part_of B
        _row("g3", "GO:0000004", "IMP", "P"),  # regulates B: not an ancestor
        _row("g4", "GO:0000005", "TAS", "P"),  # obsolete -> replaced_by C
        _row("g5", "GO:0000006", "IDA", "P"),  # obsolete, no replaced_by: dropped
        _row("g5", "GO:0000020", "IDA", "C", "located_in"),
        _row("g6", "GO:0000001", "IDA", "P", "NOT|involved_in"),  # NOT: dropped
        _row("g6", "GO:0000010", "IDA", "F", "enables"),  # MF part_of BP
        _row("g7", "GO:0000021", "ND", "C", "located_in"),  # ND: dropped
        _row("g7", "GO:0000021", "IEA", "C", "located_in"),
        _row("g8", "GO:0005575", "ND", "C", "is_active_in"),  # only ND: no gene
        _row("g9", "GO:9999999", "IDA", "P"),  # not in the ontology: dropped
    ]
)

BP, MF, CC = "GO:0008150", "GO:0003674", "GO:0005575"
A, B, C, REG = "GO:0000001", "GO:0000002", "GO:0000003", "GO:0000004"
EXPECTED = {  # propagated over is_a + part_of
    "g1": {B, A, BP},
    "g2": {C, B, A, BP},
    "g3": {REG, BP},
    "g4": {C, B, A, BP},
    "g5": {"GO:0000020", CC},
    "g6": {"GO:0000010", MF, A, BP},
    "g7": {"GO:0000021", "GO:0000020", CC},
}


@pytest.fixture
def files(tmp_path):
    (tmp_path / "go.obo").write_text(OBO)
    (tmp_path / "test.gaf").write_text(GAF)
    return tmp_path / "go.obo", tmp_path / "test.gaf"


def propagated(collections) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for c in collections:
        for s in c["sets"]:
            for g in s["genes"]:
                out.setdefault(g, set()).add(s["id"])
    return out


def ours(obo, gaf, **kwargs):
    ontology = gs.read_obo(obo)
    annotations = gs.read_gaf(gaf, ontology=ontology)
    return gs.go_collections(annotations, ontology, **kwargs)


# -- shapes -------------------------------------------------------------------

CUSTOM = {
    "id": "ribo",
    "name": "Ribosomal proteins",
    "kind": "qc",
    "component": None,
    "genes": ["RPL3", "RPS6"],
    "source": {"kind": "custom"},
}


def test_validate_set_and_collection():
    gs.validate(CUSTOM)
    annotations = {"g": {A}, "h": {A}, "i": {A}}
    (bp, *_) = gs.go_collections(annotations, gs.read_obo(OBO.encode()))
    gs.validate(bp)
    assert json.loads(gs.to_json(bp)) == bp
    assert bp["sets"][0]["source"] == {
        "kind": "gaf",
        "gaf": None,
        "go_release": "releases/2026-01-01",
        "namespace": "BP",
        "term": A,
    }


@pytest.mark.parametrize(
    "change, message",
    [
        ({"kind": "other"}, "'kind' must be one of"),
        ({"genes": "RPL3"}, "'genes' must be a list of strings"),
        ({"extra": 1}, "unknown keys"),
        ({"source": {"kind": "url"}}, "must be 'custom' or 'gaf'"),
        ({"source": {"kind": "gaf", "gaf": "x"}}, "a gaf source has the keys"),
        ({"id": ""}, "'id' must be a non-empty string"),
    ],
)
def test_validate_refuses(change, message):
    with pytest.raises(ValueError, match=message):
        gs.validate({**CUSTOM, **change})
    with pytest.raises(ValueError, match="missing"):
        gs.validate({k: v for k, v in CUSTOM.items() if k != "component"})


def test_validate_refuses_repeated_ids_in_a_collection():
    coll = {"id": "c", "name": "C", "source": {"kind": "custom"}}
    gs.validate({**coll, "sets": [CUSTOM]})
    with pytest.raises(ValueError, match="repeated"):
        gs.validate({**coll, "sets": [CUSTOM, CUSTOM]})


def test_parse_gene_list():
    text = "RPL3, RPS6;RPL3\n# a comment line\nMT-CO1\tMT-ND1  # trailing\n\n  ACTB "
    assert gs.parse_gene_list(text) == ["RPL3", "RPS6", "MT-CO1", "MT-ND1", "ACTB"]
    assert gs.parse_gene_list("") == []


def test_match_strips_versions_on_both_sides():
    var_names = ["ENSG01.5", "ENSG02", "TGME49_200010", "ENSG01.6"]
    got = gs.match(["ENSG01", "ENSG02.3", "TGME49_200010.1", "NOPE"], var_names)
    assert got == {
        "matched": ["ENSG01.5", "ENSG02", "TGME49_200010", "ENSG01.6"],
        "unmatched": ["NOPE"],
    }
    assert gs.match([], var_names) == {"matched": [], "unmatched": []}


# -- OBO / GAF ----------------------------------------------------------------


def test_read_obo(files):
    obo, _ = files
    o = gs.read_obo(obo)
    assert o.data_version == "releases/2026-01-01"
    assert "part_of" not in o.terms  # a Typedef
    assert o.terms[C]["parents"] == [BP, B]
    assert o.terms[REG]["parents"] == [BP]  # regulates is not a parent
    assert o.terms[MF]["namespace"] == "MF"
    assert o.resolve("GO:0000102") == B
    assert o.resolve("GO:0000005") == C
    assert o.resolve("GO:0000006") is None
    assert o.resolve("GO:9999999") is None
    assert o.ancestors(C) == {B, A, BP}
    assert o.roots() == {BP, MF, CC}


@pytest.mark.parametrize("form", ["path", "bytes", "gzip_bytes", "buffer", "gzip_path"])
def test_readers_take_paths_bytes_buffers_and_gzip(files, tmp_path, form):
    obo, gaf = files
    if form == "path":
        srcs = (obo, gaf)
    elif form == "bytes":
        srcs = (obo.read_bytes(), gaf.read_bytes())
    elif form == "gzip_bytes":
        srcs = (gzip.compress(obo.read_bytes()), gzip.compress(gaf.read_bytes()))
    elif form == "buffer":
        srcs = (io.StringIO(OBO), io.BytesIO(GAF.encode()))
    else:
        srcs = []
        for p in (obo, gaf):
            out = tmp_path / (p.name + ".gz")
            out.write_bytes(gzip.compress(p.read_bytes()))
            srcs.append(out)
    assert propagated(ours(*srcs, min_size=1, remove_roots=False)) == EXPECTED


def test_read_gaf_defaults_and_options(files):
    _, gaf = files
    raw = gs.read_gaf(gaf)
    assert raw["g1"] == {"GO:0000102"}  # as written without an ontology
    assert raw["g5"] == {"GO:0000006", "GO:0000020"}
    assert raw["g6"] == {"GO:0000010"}  # the NOT row dropped
    assert raw["g7"] == {"GO:0000021"} and "g8" not in raw  # ND dropped
    assert raw["g2"] == {C}  # IEA kept
    keep_all = gs.read_gaf(gaf, exclude_evidence=(), exclude_not=False)
    assert keep_all["g6"] == {A, "GO:0000010"} and "g8" in keep_all
    assert "sym_g1" in gs.read_gaf(gaf, id_column=3)
    resolved = gs.read_gaf(gaf, ontology=gs.read_obo(OBO.encode()))
    assert resolved["g1"] == {B} and resolved["g4"] == {C}
    assert resolved["g5"] == {"GO:0000020"} and "g9" not in resolved


def test_propagated_gene_terms_equal_the_expected_sets(files):
    assert propagated(ours(*files, min_size=1, remove_roots=False)) == EXPECTED
    # without propagation: the resolved direct terms
    direct = propagated(ours(*files, propagate=False, min_size=1, remove_roots=False))
    assert direct["g1"] == {B} and direct["g6"] == {"GO:0000010"}


def test_go_collections_split_size_and_roots(files):
    obo, gaf = files
    bp, mf, cc = ours(obo, gaf, gaf_name="test.gaf", component="builtin:ME49")
    assert [c["id"] for c in (bp, mf, cc)] == [
        "go:BP:test.gaf",
        "go:MF:test.gaf",
        "go:CC:test.gaf",
    ]
    for c in (bp, mf, cc):
        gs.validate(c)
    # min_size 3, roots removed: A (g1 g2 g4 g6) and B (g1 g2 g4)
    assert {s["id"]: s["genes"] for s in bp["sets"]} == {
        A: ["g1", "g2", "g4", "g6"],
        B: ["g1", "g2", "g4"],
    }
    assert bp["sets"][0]["name"] == "process A"
    assert bp["sets"][0]["component"] == "builtin:ME49"
    assert bp["sets"][0]["source"]["gaf"] == "test.gaf"
    assert mf["sets"] == cc["sets"] == []
    with_roots = ours(obo, gaf, remove_roots=False)
    assert [s["id"] for s in with_roots[0]["sets"]] == [A, B, BP]
    capped = ours(obo, gaf, min_size=2, max_size=3)
    assert [s["id"] for s in capped[0]["sets"]] == [B, C]
    assert [s["id"] for s in capped[2]["sets"]] == ["GO:0000020"]


# -- parity with the lab's code -----------------------------------------------


def lab_modules():
    """``(tgrn.ontology, tgrn.enrichment)``, or skip: they need GOATOOLS."""
    pytest.importorskip("goatools")
    if not Path(LAB_SRC).is_dir():
        pytest.skip("the lab's tgrn sources are not here")
    if LAB_SRC not in sys.path:
        sys.path.insert(0, LAB_SRC)
    dont_write, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # read-only
    try:
        from tgrn import enrichment, ontology
    except ImportError as e:
        pytest.skip(f"tgrn not importable: {e}")
    finally:
        sys.dont_write_bytecode = dont_write
    return ontology, enrichment


def lab_sets(obo, gaf, min_genes: int = 3) -> tuple[dict, dict]:
    """The lab's propagated gene -> terms (as ``build_studies`` makes them)
    and its testable terms per namespace (universe: every annotated gene)."""
    O, E = lab_modules()
    godag = O.load_godag(obo)
    ann = O.load_associations(gaf, godag)
    merged = O.propagate({"all": ann.gene2gos()}, godag)["all"]
    by_ns = E.namespace_split(merged, godag)
    roots = O.ontology_roots(godag)
    testable = E.testable_terms(set(merged), by_ns, roots, min_genes=min_genes)
    return merged, testable


def our_sets(obo, gaf, min_size: int = 3) -> tuple[dict, dict]:
    everything = propagated(ours(obo, gaf, min_size=1, remove_roots=False))
    testable = {
        c["source"]["namespace"]: {s["id"] for s in c["sets"]}
        for c in ours(obo, gaf, min_size=min_size)
        if c["sets"]
    }
    return everything, testable


def test_parity_with_the_lab_code(files):
    merged, testable = lab_sets(*files)
    assert merged == EXPECTED
    assert our_sets(*files) == (merged, testable)


@pytest.mark.skipif(
    not (REAL_OBO.is_file() and REAL_GAF.is_file()),
    reason="the real go.obo / ToxoDB GAF are not here",
)
def test_parity_with_the_lab_code_on_the_real_files():
    merged, testable = lab_sets(REAL_OBO, REAL_GAF)
    everything, ours_testable = our_sets(REAL_OBO, REAL_GAF)
    assert len(everything) == len(merged)
    assert everything == merged
    assert ours_testable == testable


# -- the Gene Set Scores step -------------------------------------------------

STEP = "Gene Set Scores"


def qc_set(id, genes, kind="qc"):
    return {**CUSTOM, "id": id, "name": id, "kind": kind, "genes": genes}


def make_adata():
    rng = np.random.default_rng(0)
    X = sparse.random(30, 8, density=0.6, format="csr", random_state=rng)
    X.data = np.round(X.data * 20) + 1
    names = ["mt-Co1", "mt-Nd1", "Actb", "Gapdh", "TGME49_200010", "TGME49_200020"]
    var = pd.DataFrame(index=[*names, "TGME49_200030.1", "GFP"])
    adata = anndata.AnnData(X, var=var)
    adata.layers["counts"] = adata.X.copy()
    adata.X = adata.X.multiply(0.5).tocsr()  # not the counts: the layer is used
    return adata


SETS = [
    qc_set("mt", ["mt-Co1", "mt-Nd1"]),
    qc_set("GO:0006412", ["Actb", "TGME49_200030", "missing"]),
    qc_set("GO_0006412", ["Gapdh"]),  # the same column name: _2
]


def manual_pct(adata, genes, layer="counts"):
    X = adata.layers[layer].toarray()
    mask = adata.var_names.isin(genes)
    return 100 * X[:, mask].sum(1) / X.sum(1)


def test_score_columns_names_and_collisions():
    assert score_columns(["builtin:ME49", "GO:0006412", "GO_0006412", "a b"]) == {
        "pct_counts_builtin_ME49": "builtin:ME49",
        "pct_counts_GO_0006412": "GO:0006412",
        "pct_counts_GO_0006412_2": "GO_0006412",
        "pct_counts_a_b": "a b",
    }


def test_scores_equal_the_manual_and_pct_counts_mt_formula():
    adata = make_adata()
    columns = gene_set_scores(adata, SETS)
    assert columns == {
        "pct_counts_mt": "mt",
        "pct_counts_GO_0006412": "GO:0006412",
        "pct_counts_GO_0006412_2": "GO_0006412",
    }
    obs = adata.obs
    mt = manual_pct(adata, ["mt-Co1", "mt-Nd1"])
    np.testing.assert_allclose(obs["pct_counts_mt"], mt)
    np.testing.assert_allclose(
        obs["pct_counts_GO_0006412"],
        manual_pct(adata, ["Actb", "TGME49_200030.1"]),  # versions stripped
    )
    gapdh = manual_pct(adata, ["Gapdh"])
    np.testing.assert_allclose(obs["pct_counts_GO_0006412_2"], gapdh)
    assert json.loads(adata.uns["sclab"]["gene_set_scores"]) == columns

    sc = pytest.importorskip("scanpy")
    ref = anndata.AnnData(adata.layers["counts"].copy(), var=adata.var.copy())
    ref.var["mt"] = ref.var_names.str.startswith("mt-")
    sc.pp.calculate_qc_metrics(ref, qc_vars=["mt"], percent_top=None, inplace=True)
    np.testing.assert_allclose(obs["pct_counts_mt"], ref.obs["pct_counts_mt"])


def test_scores_on_x_dense_and_idempotent():
    adata = make_adata()
    adata.X = adata.X.toarray()
    adata.X[0] = 0  # a cell without counts
    gene_set_scores(adata, SETS[:1], layer="X")
    with np.errstate(invalid="ignore"):
        expected = 100 * adata.X[:, :2].sum(1) / adata.X.sum(1)
    np.testing.assert_allclose(adata.obs["pct_counts_mt"], expected)
    assert np.isnan(adata.obs["pct_counts_mt"].iloc[0])  # no counts: NaN
    before = adata.obs.copy()
    gene_set_scores(adata, SETS[:1], layer="X")
    pd.testing.assert_frame_equal(adata.obs, before)
    with pytest.raises(ValueError, match="No layer 'nope'"):
        gene_set_scores(adata, SETS, layer="nope")
    with pytest.raises(ValueError, match="unique"):
        gene_set_scores(adata, [SETS[0], SETS[0]])


def test_step_history_code_and_replay():
    session = Session(make_adata(), workflow="")
    assert session.panel_state(STEP)["reason"] == "Choose the gene sets to score"
    entry = session.run(STEP, {"sets": SETS})
    assert entry["status"] == "success"
    columns = entry["params"]["columns"]
    assert list(columns) == [
        "pct_counts_mt",
        "pct_counts_GO_0006412",
        "pct_counts_GO_0006412_2",
    ]
    assert entry["params"]["layer"] == "counts"
    assert json.loads(session.adata.uns["sclab"]["gene_set_scores"]) == columns
    assert json.loads(json.dumps(session.history()[-1])) == session.history()[-1]
    obs = session.adata.obs[list(columns)].copy()

    code = session.to_code()
    assert "sclab.preprocess.gene_set_scores(" in code
    namespace = {"input_adata": make_adata()}
    exec(code.replace(LOAD_PLACEHOLDER, "adata = input_adata"), namespace)
    pd.testing.assert_frame_equal(namespace["adata"].obs[list(columns)], obs)

    target = Session(make_adata(), workflow="")
    (new,) = target.replay(session.history())
    assert new["params"] == entry["params"]
    pd.testing.assert_frame_equal(target.adata.obs[list(columns)], obs)

    again = session.run(STEP, {"sets": SETS})  # recomputed: the same columns
    assert again["params"]["columns"] == columns
    pd.testing.assert_frame_equal(session.adata.obs[list(columns)], obs)


REGISTRY = {
    "version": 2,
    "references": [
        {
            "id": "tg-hs",
            "name": "ME49 + human",
            "components": [
                {"genome": "builtin:ME49"},
                {"genome": "builtin:homo-sapiens-ensembl"},
            ],
            "extras": [{"id": "gfp", "genes": ["GFP"]}],
        }
    ],
}


def test_per_component_scores():
    from sclab import genomes

    if not hasattr(genomes, "assign_components"):
        pytest.skip("sclab.genomes.assign_components is not available yet")
    adata = make_adata()
    columns = gene_set_scores(adata, SETS[:1], reference="tg-hs", registry=REGISTRY)
    assert columns == {
        "pct_counts_mt": "mt",
        "pct_counts_builtin_ME49": "builtin:ME49",
        "pct_counts_gfp": "gfp",  # no human genes in the data: no human column
    }
    tg = [n for n in adata.var_names if n.startswith("TGME49_")]
    obs = adata.obs
    np.testing.assert_allclose(obs["pct_counts_builtin_ME49"], manual_pct(adata, tg))
    np.testing.assert_allclose(adata.obs["pct_counts_gfp"], manual_pct(adata, ["GFP"]))


def test_per_component_scores_with_gene_tables():
    adata = make_adata()
    before = gene_set_scores(make_adata(), [], reference="tg-hs", registry=REGISTRY)
    # ME49 by its table (names too, versions stripped); human: no ENSG genes
    table = pd.DataFrame({"gene_id": ["TGME49_200010", "TGME49_200030.2"],
                          "gene_name": ["SAG1", "Actb"]})  # fmt: skip
    tables = {"builtin:ME49": table}
    columns = gene_set_scores(
        adata, [], reference="tg-hs", registry=REGISTRY, gene_tables=tables
    )
    assert columns == before
    me49 = ["TGME49_200010", "TGME49_200030.1", "Actb"]
    obs = adata.obs["pct_counts_builtin_ME49"]
    np.testing.assert_allclose(obs, manual_pct(adata, me49))
    by_pattern = [n for n in adata.var_names if n.startswith("TGME49_")]
    assert not np.allclose(obs, manual_pct(adata, by_pattern))
    np.testing.assert_allclose(adata.obs["pct_counts_gfp"], manual_pct(adata, ["GFP"]))


def test_step_records_gene_tables_by_reference():
    from sclab import genomes

    big = pd.DataFrame({"gene_id": [f"TGME49_{i}" for i in range(200000, 200100)],
                        "gene_name": ["Actb"] + [None] * 99})  # fmt: skip
    params = {"sets": [], "reference": "tg-hs", "registry": REGISTRY,
              "gene_tables": {"builtin:ME49": big}}  # fmt: skip
    session = Session(make_adata(), workflow="")
    entry = session.run(STEP, params)
    assert entry["status"] == "success"
    # no source known: recorded as its size and sha only, never inlined
    sha = genomes.gene_table_sha(big)
    ref = {"source": None, "n": 100, "sha": sha}
    assert entry["params"]["gene_tables"] == {"builtin:ME49": ref}
    assert "gene_table_sources" not in entry["params"]
    me49 = ["TGME49_200010", "TGME49_200020", "TGME49_200030.1", "Actb"]
    obs = session.adata.obs["pct_counts_builtin_ME49"]
    np.testing.assert_allclose(obs, manual_pct(session.adata, me49))
    uns = session.adata.uns["sclab"]
    stored = json.loads(uns["history"])[-1]["params"]
    assert stored["gene_tables"] == {"builtin:ME49": ref}
    assert "TGME49_200050" not in uns["history"]
    assert json.loads(uns["gene_set_scores"]) == entry["params"]["columns"]

    # the table cannot be read again: replay and the code refuse
    target = Session(make_adata(), workflow="")
    with pytest.raises(ValueError, match="recorded without its source"):
        target.replay(session.history())
    assert target.history() == []
    code = session.to_code()
    assert "supply it as gene_tables['builtin:ME49']" in code
    namespace = {"input_adata": make_adata()}
    with pytest.raises(ValueError, match="without its source"):
        exec(code.replace(LOAD_PLACEHOLDER, "adata = input_adata"), namespace)


GTF_ROWS = [("TGME49_200010", "SAG1"), ("TGME49_200030.2", "Actb")]


def write_gtf(path, rows=GTF_ROWS):
    path.write_text("".join(
        f'chr1\tsrc\tgene\t1\t9\t.\t+\t.\tgene_id "{g}"; gene_name "{n}";\n'
        for g, n in rows
    ))  # fmt: skip
    return path


def registry_with_table(table):
    reference = REGISTRY["references"][0]
    return {
        **REGISTRY,
        "annotations": [{"id": "me49-68", "genome": "builtin:ME49",
                         "release": "68", "table": table}],
        "references": [{**reference, "components": [
            {"genome": "builtin:ME49", "annotation": "me49-68"},
            *reference["components"][1:],
        ]}],
    }  # fmt: skip


@pytest.mark.parametrize("given", ["sources", "registry"])
def test_gene_table_source_code_and_replay(tmp_path, given):
    from sclab import genomes

    gtf = write_gtf(tmp_path / "me49.gtf")
    table = genomes.gtf_genes(gtf)
    params = {"sets": [], "reference": "tg-hs", "registry": REGISTRY,
              "gene_tables": {"builtin:ME49": table}}  # fmt: skip
    if given == "sources":
        params["gene_table_sources"] = {"builtin:ME49": str(gtf)}
    else:
        params["registry"] = registry_with_table(str(gtf))
    session = Session(make_adata(), workflow="")
    entry = session.run(STEP, params)
    assert entry["status"] == "success"
    ref = {"source": str(gtf), "n": 2, "sha": genomes.gene_table_sha(table)}
    assert entry["params"]["gene_tables"] == {"builtin:ME49": ref}
    columns = list(entry["params"]["columns"])
    obs = session.adata.obs[columns].copy()
    # results as the live call with the table
    direct = make_adata()
    gene_set_scores(direct, [], reference="tg-hs", registry=REGISTRY,
                    gene_tables={"builtin:ME49": table})  # fmt: skip
    pd.testing.assert_frame_equal(direct.obs[columns], obs)

    code = session.to_code()
    assert "sclab.genomes.read_gene_source(" in code and "gene_table_sha(" in code
    namespace = {"input_adata": make_adata()}
    exec(code.replace(LOAD_PLACEHOLDER, "adata = input_adata"), namespace)
    pd.testing.assert_frame_equal(namespace["adata"].obs[columns], obs)

    target = Session(make_adata(), workflow="")
    (new,) = target.replay(session.history())
    assert new["params"] == entry["params"]
    pd.testing.assert_frame_equal(target.adata.obs[columns], obs)


def test_history_with_an_inlined_table_replays_as_before():
    table = {"gene_id": ["TGME49_200010", "TGME49_200030.2"],
             "gene_name": ["SAG1", "Actb"]}  # fmt: skip
    session = Session(make_adata(), workflow="")
    params = {"sets": [], "reference": "tg-hs", "registry": REGISTRY,
              "gene_tables": {"builtin:ME49": table}}  # fmt: skip
    entry = session.run(STEP, params)
    columns = list(entry["params"]["columns"])
    inlined = {**entry["params"], "gene_tables": {"builtin:ME49": table}}
    old = {**entry, "params": inlined}
    target = Session(make_adata(), workflow="")
    (new,) = target.replay([old])  # as an older sclab recorded it
    assert new["params"] == old["params"]
    pd.testing.assert_frame_equal(target.adata.obs[columns], session.adata.obs[columns])


def recorded_with_source(tmp_path):
    from sclab import genomes

    gtf = write_gtf(tmp_path / "me49.gtf")
    params = {"sets": [], "reference": "tg-hs", "registry": REGISTRY,
              "gene_tables": {"builtin:ME49": genomes.gtf_genes(gtf)},
              "gene_table_sources": {"builtin:ME49": str(gtf)}}  # fmt: skip
    session = Session(make_adata(), workflow="")
    assert session.run(STEP, params)["status"] == "success"
    return gtf, session


def test_replay_refuses_a_missing_gene_table_source(tmp_path):
    gtf, session = recorded_with_source(tmp_path)
    gtf.unlink()
    target = Session(make_adata(), workflow="")
    with pytest.raises(ValueError, match=r"gene table of 'builtin:ME49' .*cannot be"):
        target.replay(session.history())
    assert target.history() == []  # nothing applied, no pattern fallback


def test_replay_refuses_a_changed_gene_table(tmp_path):
    from sclab import __version__, genomes

    gtf, session = recorded_with_source(tmp_path)
    sha = genomes.gene_table_sha(genomes.gtf_genes(gtf))
    write_gtf(gtf, [*GTF_ROWS, ("TGME49_200020", "X")])
    got = genomes.gene_table_sha(genomes.gtf_genes(gtf))
    message = (
        f"The gene table of 'builtin:ME49' (2 rows, {sha}) at '{gtf}' does not "
        f"match the recorded table: it has 3 rows, sha {got}. The file changed, "
        "or this sclab version reads it differently"
    )
    history = session.history()
    target = Session(make_adata(), workflow="")
    with pytest.raises(ValueError) as e:
        target.replay(history)
    assert f"step 1 (Gene Set Scores): {message} (recorded with sclab " \
        f"{__version__})" in str(e.value)  # fmt: skip
    assert target.history() == []
    # an entry without its versions: no parenthesis
    del history[-1]["versions"]
    with pytest.raises(ValueError) as e:
        target.replay(history)
    assert str(e.value).endswith(f"step 1 (Gene Set Scores): {message}")
    code = session.to_code()
    namespace = {"input_adata": make_adata()}
    with pytest.raises(ValueError) as e:
        exec(code.replace(LOAD_PLACEHOLDER, "adata = input_adata"), namespace)
    assert str(e.value) == message.replace(f" (2 rows, {sha})", "")


def test_explicit_gene_table_source_must_hold_the_table(tmp_path):
    from sclab import genomes

    gtf = write_gtf(tmp_path / "me49.gtf")
    other = pd.DataFrame({"gene_id": ["TGME49_200010"], "gene_name": ["SAG1"]})
    params = {"sets": [], "reference": "tg-hs", "registry": REGISTRY,
              "gene_tables": {"builtin:ME49": other},
              "gene_table_sources": {"builtin:ME49": str(gtf)}}  # fmt: skip
    session = Session(make_adata(), workflow="")
    before = session.adata.obs.copy()
    sha = genomes.gene_table_sha(genomes.gtf_genes(gtf))
    message = (
        f"The gene table source of 'builtin:ME49' ('{gtf}') does not hold the "
        f"table given: it has 2 rows, sha {sha}; the table given has 1 rows, "
        f"sha {genomes.gene_table_sha(other)}"
    )
    with pytest.raises(ValueError) as e:
        session.run(STEP, params)
    assert str(e.value) == message
    assert session.history() == []  # raised before anything ran or was recorded
    pd.testing.assert_frame_equal(session.adata.obs, before)
    # a source that cannot be read
    params["gene_table_sources"] = {"builtin:ME49": str(tmp_path / "missing.gtf")}
    with pytest.raises(ValueError, match=r"source of 'builtin:ME49' .* cannot be read"):
        session.run(STEP, params)
    assert session.history() == []


def test_explicit_gene_table_source_mismatch_record_null(tmp_path):
    from sclab import genomes

    gtf = write_gtf(tmp_path / "me49.gtf")
    other = pd.DataFrame({"gene_id": ["TGME49_200010"], "gene_name": ["SAG1"]})
    params = {"sets": [], "reference": "tg-hs", "registry": REGISTRY,
              "gene_tables": {"builtin:ME49": other},
              "gene_table_sources": {"builtin:ME49": str(gtf)},
              "gene_table_source_mismatch": "record_null"}  # fmt: skip
    session = Session(make_adata(), workflow="")
    message = r"does not hold the table given.*'record_null': the table is recorded"
    with pytest.warns(UserWarning, match=message):
        entry = session.run(STEP, params)
    assert entry["status"] == "success"
    ref = {"source": None, "n": 1, "sha": genomes.gene_table_sha(other)}
    assert entry["params"]["gene_tables"] == {"builtin:ME49": ref}
    assert "gene_table_source_mismatch" not in entry["params"]
    # a source that holds the table is still recorded
    params["gene_tables"] = {"builtin:ME49": genomes.gtf_genes(gtf)}
    entry = Session(make_adata(), workflow="").run(STEP, params)
    assert entry["params"]["gene_tables"]["builtin:ME49"]["source"] == str(gtf)


def test_registry_gene_table_that_differs_is_not_recorded(tmp_path):
    from sclab import genomes

    gtf = write_gtf(tmp_path / "me49.gtf")
    other = pd.DataFrame({"gene_id": ["TGME49_200010"], "gene_name": ["SAG1"]})
    params = {"sets": [], "reference": "tg-hs",
              "registry": registry_with_table(str(gtf)),
              "gene_tables": {"builtin:ME49": other}}  # fmt: skip
    session = Session(make_adata(), workflow="")
    with pytest.warns(UserWarning, match=r"does not hold the table given.*recorded "
                      "without a source"):  # fmt: skip
        entry = session.run(STEP, params)
    assert entry["status"] == "success"
    ref = {"source": None, "n": 1, "sha": genomes.gene_table_sha(other)}
    assert entry["params"]["gene_tables"] == {"builtin:ME49": ref}
    # the run used the table given
    direct = make_adata()
    gene_set_scores(direct, [], reference="tg-hs", registry=REGISTRY,
                    gene_tables={"builtin:ME49": other})  # fmt: skip
    column = "pct_counts_builtin_ME49"
    pd.testing.assert_series_equal(session.adata.obs[column], direct.obs[column])


def test_gene_table_source_of_a_tsv(tmp_path):
    from sclab import genomes

    tsv = tmp_path / "me49.tsv"
    tsv.write_text("gene_id\tgene_name\tdescription\ngene:TGME49_200010\tSAG1\t"
                   "surface antigen\nTGME49_200030.2\tActb\t\n")  # fmt: skip
    table = genomes.read_gene_source(tsv)
    params = {"sets": [], "reference": "tg-hs", "registry": REGISTRY,
              "gene_tables": {"builtin:ME49": table},
              "gene_table_sources": {"builtin:ME49": str(tsv)}}  # fmt: skip
    session = Session(make_adata(), workflow="")
    entry = session.run(STEP, params)
    assert entry["status"] == "success"
    # the GTF of the same genes has the same sha (ids without gene:)
    sha = genomes.gene_table_sha(genomes.gtf_genes(write_gtf(tmp_path / "m.gtf")))
    assert entry["params"]["gene_tables"] == {
        "builtin:ME49": {"source": str(tsv), "n": 2, "sha": sha}
    }
    columns = list(entry["params"]["columns"])
    obs = session.adata.obs[columns].copy()
    code = session.to_code()
    assert "sclab.genomes.read_gene_source(" in code and "me49.tsv" in code
    namespace = {"input_adata": make_adata()}
    exec(code.replace(LOAD_PLACEHOLDER, "adata = input_adata"), namespace)
    pd.testing.assert_frame_equal(namespace["adata"].obs[columns], obs)
    target = Session(make_adata(), workflow="")
    (new,) = target.replay(session.history())
    assert new["params"] == entry["params"]
    pd.testing.assert_frame_equal(target.adata.obs[columns], obs)


def test_replay_accepts_a_dev97_sha_of_prefixed_ids(tmp_path):
    from sclab import genomes

    # 0.5.0.dev97 read gene_id=gene:… as is, and hashed the prefixed ids
    T = "\t"
    gff = tmp_path / "me49.gff3"
    gff.write_text("##gff-version 3\n" + "".join(
        f"c{T}s{T}exon{T}1{T}9{T}.{T}+{T}.{T}ID=e{i};gene_id=gene:{g}\n"
        for i, (g, _) in enumerate(GTF_ROWS)
    ))  # fmt: skip
    dev97 = pd.DataFrame({"gene_id": [f"gene:{g}" for g, _ in GTF_ROWS],
                          "gene_name": [None, None]}, dtype=object)  # fmt: skip
    old_sha = genomes._table_sha(dev97, normalize_ids=False)
    assert old_sha != genomes.gene_table_sha(genomes.gtf_genes(gff))
    session = Session(make_adata(), workflow="")
    params = {"sets": [], "reference": "tg-hs", "registry": REGISTRY,
              "gene_tables": {"builtin:ME49": genomes.gtf_genes(gff)},
              "gene_table_sources": {"builtin:ME49": str(gff)}}  # fmt: skip
    entry = session.run(STEP, params)
    history = session.history()
    history[-1]["params"]["gene_tables"]["builtin:ME49"]["sha"] = old_sha
    target = Session(make_adata(), workflow="")
    (new,) = target.replay(history)
    assert new["status"] == "success"
    columns = list(entry["params"]["columns"])
    pd.testing.assert_frame_equal(target.adata.obs[columns], session.adata.obs[columns])
    # the generated code checks today's sha only
    code = target.to_code()
    assert old_sha in code
    namespace = {"input_adata": make_adata()}
    with pytest.raises(ValueError, match="does not match the recorded table"):
        exec(code.replace(LOAD_PLACEHOLDER, "adata = input_adata"), namespace)
    # another prefixed sha is still refused
    history[-1]["params"]["gene_tables"]["builtin:ME49"]["sha"] = "sha256:" + "0" * 64
    with pytest.raises(ValueError, match="does not match the recorded table"):
        Session(make_adata(), workflow="").replay(history)


def test_replay_accepts_a_dev98_sha_of_a_tsv(tmp_path):
    from sclab import genomes

    # 0.5.0.dev98 read only exact aliases: of this TSV, gene_id and not
    # "Gene name"; its sha, computed with that code (as in test_genomes.py)
    tsv = tmp_path / "me49.tsv"
    tsv.write_text("gene_id\tGene name\ngene:TGME49_200010\tSAG1\n"
                   "TGME49_200030.2\tActb\n")  # fmt: skip
    dev98_sha = ("sha256:f0a09e822a52319609adced151f084887fcca3f593417f21b883c39"
                 "968ee9a98")  # fmt: skip
    table = genomes.read_gene_source(tsv)
    assert list(table.columns) == ["gene_id", "gene_name"]
    assert genomes.gene_table_sha(table) != dev98_sha
    session = Session(make_adata(), workflow="")
    params = {"sets": [], "reference": "tg-hs", "registry": REGISTRY,
              "gene_tables": {"builtin:ME49": table},
              "gene_table_sources": {"builtin:ME49": str(tsv)}}  # fmt: skip
    entry = session.run(STEP, params)
    history = session.history()  # as dev98 recorded it
    history[-1]["params"]["gene_tables"]["builtin:ME49"]["sha"] = dev98_sha
    history[-1]["versions"]["sclab"] = "0.5.0.dev98"
    target = Session(make_adata(), workflow="")
    (new,) = target.replay(history)
    assert new["status"] == "success"
    assert new["params"]["gene_tables"]["builtin:ME49"]["sha"] == dev98_sha
    columns = list(entry["params"]["columns"])  # run with today's table
    pd.testing.assert_frame_equal(target.adata.obs[columns], session.adata.obs[columns])
    # the generated code checks today's sha only
    code = target.to_code()
    namespace = {"input_adata": make_adata()}
    with pytest.raises(ValueError, match="does not match the recorded table"):
        exec(code.replace(LOAD_PLACEHOLDER, "adata = input_adata"), namespace)
    # another sha is still refused, naming the version that recorded it
    history[-1]["params"]["gene_tables"]["builtin:ME49"]["sha"] = "sha256:" + "0" * 64
    with pytest.raises(ValueError, match=r"reads it differently \(recorded with "
                       r"sclab 0\.5\.0\.dev98\)"):  # fmt: skip
        Session(make_adata(), workflow="").replay(history)


def test_per_component_scores_skipped_without_assign_components(monkeypatch):
    from sclab import genomes

    monkeypatch.delattr(genomes, "assign_components", raising=False)
    adata = make_adata()
    with pytest.warns(UserWarning, match="per-component scores skipped"):
        columns = gene_set_scores(adata, SETS[:1], reference="tg-hs", registry=REGISTRY)
    assert columns == {"pct_counts_mt": "mt"}
    assert [c for c in adata.obs if c.startswith("pct_counts_")] == ["pct_counts_mt"]


def test_go_sets_record_their_citations(files):
    adata = make_adata()
    (bp, *_) = ours(*files, min_size=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        gene_set_scores(adata, bp["sets"][:1])
    assert {"gene_ontology", "goatools"} <= set(adata.uns["sclab"]["citations"])


SPLIT_REFERENCE = {
    "id": "hs-mm",
    "name": "human + mouse",
    "components": [
        {"genome": "builtin:homo-sapiens-ensembl"},
        {"genome": "builtin:mus-musculus-ensembl"},
    ],
    "extras": [{"id": "gfp", "genes": ["GFP"]}],
}
HS, MM = (c["genome"] for c in SPLIT_REFERENCE["components"])


def split_adata():
    names = ["GRCh38_ENSG00000000001", "GRCh38_ENSG00000000002",
             "mm10_ENSMUSG00000000001", "mm10_ENSMUSG00000000002"]  # fmt: skip
    counts = sparse.csr_matrix(np.arange(1.0, 13.0).reshape(3, 4))
    adata = anndata.AnnData(counts, var=pd.DataFrame(index=names))
    adata.var["gene_id"] = [n.split("_", 1)[1] for n in names]
    adata.var["gene_genome"] = pd.Categorical(["GRCh38"] * 2 + ["mm10"] * 2)
    adata.layers["counts"] = counts.copy()
    return adata


def split_params(hs=("ENSG00000000001",), mm=("ENSMUSG00000000404",)):
    """``set_a`` of each genome; by default the data has no mouse set_a gene."""
    sets = [
        {"id": i, "name": i, "kind": "qc", "component": genome,
         "genes": list(genes), "source": {"kind": "custom"}}
        for i, genome, genes in (("set_a_hs", HS, hs), ("set_a_mm", MM, mm))
    ]  # fmt: skip
    registry = {"version": 2, "references": [SPLIT_REFERENCE]}
    return {"sets": sets, "reference": "hs-mm", "registry": registry}


def score_obs(adata):
    return adata.obs[[c for c in adata.obs if c.startswith("pct_counts_")]]


ALL_SPLIT_COLUMNS = [
    "pct_counts_set_a_hs",
    "pct_counts_set_a_mm",
    "pct_counts_builtin_homo_sapiens_ensembl",
    "pct_counts_builtin_mus_musculus_ensembl",
    "pct_counts_gfp",  # an extra: no GFP in the data, written all the same
]


def test_empty_genome_columns_are_skipped_recorded_and_replayed(tmp_path):
    session = Session(split_adata(), workflow="")
    messages = []
    step = session.processor.steps[STEP]
    step.update_output = lambda message, **_: messages.append(message)
    entry = session.run(STEP, split_params())
    assert entry["status"] == "success", entry.get("error")
    kept = [c for c in ALL_SPLIT_COLUMNS if c != "pct_counts_set_a_mm"]
    assert list(entry["params"]["columns"]) == kept
    assert entry["params"]["skipped"] == [{"genome": MM, "set": "set_a_mm"}]
    assert messages[-1].endswith(f"Skipped 1 empty genome column: {MM} × set_a_mm")
    obs = score_obs(session.adata)
    assert list(obs) == kept

    code = session.to_code()
    namespace = {"input_adata": split_adata()}
    exec(code.replace(LOAD_PLACEHOLDER, "adata = input_adata"), namespace)
    pd.testing.assert_frame_equal(score_obs(namespace["adata"]), obs)

    session.adata.write_h5ad(tmp_path / "scored.h5ad")
    saved = anndata.read_h5ad(tmp_path / "scored.h5ad")
    target = Session(split_adata(), workflow="")
    (new,) = target.replay(read_step_history(saved))
    assert new["params"] == entry["params"]
    pd.testing.assert_frame_equal(score_obs(target.adata), obs)


def test_replay_on_data_with_other_empty_columns_warns():
    session = Session(split_adata(), workflow="")
    session.run(STEP, split_params(mm=("ENSMUSG00000000001",)))
    other = split_adata()[:, :2].copy()  # human only
    target = Session(other, workflow="")
    with pytest.warns(UserWarning, match="skipped .*replay continued"):
        (new,) = target.replay(session.history())
    assert new["params"]["skipped"] == [
        {"genome": MM, "set": "set_a_mm"},
        {"genome": MM, "set": None},
    ]
    # an entry from before "skipped" skips the same way
    (old,) = session.history()
    del old["params"]["skipped"]
    target = Session(split_adata()[:, :2].copy(), workflow="")
    with pytest.warns(UserWarning, match="columns .*replay continued"):
        (new,) = target.replay([old])
    assert list(score_obs(target.adata)) == list(new["params"]["columns"])
    assert "pct_counts_set_a_mm" not in target.adata.obs


def test_genome_column_skipped_only_without_the_genomes_genes():
    # mouse genes in the data, none of set_a: its "%" column stays
    adata = split_adata()
    gene_set_scores(adata, **split_params(), key="gene_id")
    assert "pct_counts_builtin_mus_musculus_ensembl" in adata.obs
    # human only: no mouse set column, no mouse "%" column; the extra stays
    adata = split_adata()[:, :2].copy()
    columns = gene_set_scores(adata, **split_params(), key="gene_id")
    assert list(columns) == [
        "pct_counts_set_a_hs",
        "pct_counts_builtin_homo_sapiens_ensembl",
        "pct_counts_gfp",
    ]
    assert list(score_obs(adata)) == list(columns)


def test_set_genes_of_another_genome_and_unknown_genome_genes():
    # tied to mouse, matching human genes only: empty for mouse
    adata = split_adata()
    params = split_params(mm=("ENSG00000000001",))
    columns = gene_set_scores(adata, **params, key="gene_id")
    assert "pct_counts_set_a_mm" not in columns
    # symbols no id pattern assigns: a matching set is not dropped
    adata = split_adata()
    adata.var_names = ["A", "B", "C", "D"]
    columns = gene_set_scores(adata, **split_params(hs=("A",), mm=("C",)))
    assert list(columns) == [
        "pct_counts_set_a_hs",
        "pct_counts_set_a_mm",
        "pct_counts_gfp",
    ]


def test_rerun_removes_only_its_own_now_empty_columns():
    adata = split_adata()
    params = split_params(mm=("ENSMUSG00000000001",))
    gene_set_scores(adata, **params, key="gene_id")
    assert list(score_obs(adata)) == ALL_SPLIT_COLUMNS
    # not written by this step, though named like a column it would write
    other = split_adata()[:, :2].copy()
    other.obs["pct_counts_set_a_mm"] = 1.0
    gene_set_scores(other, **params, key="gene_id")
    assert "pct_counts_set_a_mm" in other.obs
    # the mouse genes gone: the columns of the first run are removed
    human = adata[:, :2].copy()
    human.obs["pct_counts_mine"] = 1.0
    columns = gene_set_scores(human, **params, key="gene_id")
    assert list(score_obs(human)) == [*columns, "pct_counts_mine"]
    stored = json.loads(human.uns["sclab"]["gene_set_scores"])
    assert stored == columns and "pct_counts_set_a_mm" not in stored
