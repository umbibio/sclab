"""Gene lists match on var["gene_id"] when it came with the file or a split
(sclab.gene_sets.match_key): gene_sets.match / GeneSets.matched, Gene Set
Scores, Enrichment and scType, their History's gene_key, code and replay."""

import anndata
import numpy as np
import pandas as pd
import pytest

from sclab.dataset.processor import schema
from sclab.gene_sets import match, match_key
from sclab.preprocess import gene_set_scores
from sclab.session import Session, read_step_history
from sclab.tools.annotate import attach_gene_info, split_genomes
from sclab.tools.enrichment import ora
from sclab.tools.labeling.sctype import classify_cells, describe_markers, read_markers

from .dataset.test_codegen import exec_code

PF = [f"PF3D7_000000{i}" for i in range(1, 5)]
HS = [f"ENSG0000000000{i}" for i in range(1, 5)]
NAMES = [f"Pf_{g}" for g in PF] + [f"Hs-{g}" for g in HS]
PREFIXES = {"Pf_": {"genome": None, "code": "Pf"},
            "Hs-": {"genome": None, "code": "Hs"}}  # fmt: skip
SET = {"id": "pf12", "name": "Pf 1-2", "kind": "qc", "component": None,
       "genes": PF[:2], "source": {"kind": "custom"}}  # fmt: skip


def counts_adata(split: bool = True) -> anndata.AnnData:
    """Raw counts of prefixed genes (a combined reference), split or not."""
    rng = np.random.default_rng(0)
    X = rng.poisson(3.0, (40, len(NAMES))).astype(np.float32)
    adata = anndata.AnnData(X, var=pd.DataFrame(index=NAMES))
    adata.obs_names = [f"c{i}" for i in range(40)]
    adata.layers["counts"] = X.copy()
    if split:
        split_genomes(adata, PREFIXES)
    return adata


def pct(adata, genes) -> np.ndarray:
    X = adata.layers["counts"]
    return X[:, adata.var_names.isin(genes)].sum(1) / X.sum(1) * 100


def test_match_key_match_and_matched():
    adata = counts_adata()
    assert match_key(adata) == "gene_id" and match_key(counts_adata(False)) is None
    ids = adata.var["gene_id"]
    assert match(PF[:2], adata.var_names)["matched"] == []
    got = match([f"{PF[0]}.2", PF[1], "nope"], adata.var_names, ids)
    assert got == {"matched": NAMES[:2], "unmatched": ["nope"]}  # versions stripped
    assert schema.GeneSets.matched([SET], adata.var_names) == {"pf12": 0}
    assert schema.GeneSets.matched([SET], adata.var_names, ids) == {"pf12": 2}
    with pytest.raises(ValueError, match="ids: 1 values for 8 var_names"):
        match(PF, adata.var_names, ["x"])
    # gene_set_scores: the library default stays var_names; key= the ids
    assert gene_set_scores(adata, [SET]) == {"pct_counts_pf12": "pf12"}
    assert np.all(adata.obs["pct_counts_pf12"] == 0)
    gene_set_scores(adata, [SET], key="gene_id")
    np.testing.assert_allclose(adata.obs["pct_counts_pf12"], pct(adata, NAMES[:2]))


def test_gene_set_scores_step_records_the_key_code_and_h5ad_replay(tmp_path):
    session = Session(counts_adata(), workflow="")
    entry = session.run("Gene Set Scores", {"sets": [SET]})
    assert entry["status"] == "success", entry.get("error")
    assert entry["params"]["gene_key"] == "gene_id"
    expected = pct(session.adata, NAMES[:2])
    np.testing.assert_allclose(session.adata.obs["pct_counts_pf12"], expected)
    assert session.panel_state("Gene Set Scores", entry["params"])["inputs"] == [
        {"location": {"layers": ["counts"], "var": ["gene_id"]}}
    ]

    code = session.to_code()
    assert 'key="gene_id"' in code
    scripted = exec_code(code, counts_adata())
    np.testing.assert_allclose(scripted.obs["pct_counts_pf12"], expected)

    session.adata.write_h5ad(tmp_path / "scored.h5ad")
    saved = anndata.read_h5ad(tmp_path / "scored.h5ad")
    target = Session(counts_adata(), workflow="")
    (new,) = target.replay(read_step_history(saved))
    assert new["params"] == entry["params"]
    np.testing.assert_allclose(target.adata.obs["pct_counts_pf12"], expected)


def test_old_history_without_the_key_replays_on_var_names():
    session = Session(counts_adata(), workflow="")
    session.run("Gene Set Scores", {"sets": [SET]})
    (old,) = session.history()
    for k in ("gene_key", "n_listed", "n_matched"):  # recorded before them
        del old["params"][k]
    target = Session(counts_adata(), workflow="")
    (new,) = target.replay([old])
    assert new["status"] == "success" and new["params"]["gene_key"] is None
    assert np.all(target.adata.obs["pct_counts_pf12"] == 0)  # as it ran then
    assert "key=" not in target.to_code()


def test_without_gene_id_the_key_is_none_and_results_unchanged():
    plain = counts_adata(split=False)
    plain.var_names = PF + HS
    session = Session(plain, workflow="")
    entry = session.run("Gene Set Scores", {"sets": [SET]})
    assert entry["params"]["gene_key"] is None
    np.testing.assert_allclose(
        session.adata.obs["pct_counts_pf12"], pct(session.adata, PF[:2])
    )
    assert "key=" not in session.to_code()


COLLECTION = {
    "id": "c", "name": "C", "source": {"kind": "custom"},
    "sets": [{"id": "s1", "name": "Pf", "kind": "enrichment", "component": None,
              "genes": PF, "source": {"kind": "custom"}},
             {"id": "s2", "name": "Hs", "kind": "enrichment", "component": None,
              "genes": HS, "source": {"kind": "custom"}}],
}  # fmt: skip


def test_ora_key_matches_sets_lists_and_background_on_ids():
    adata = counts_adata()
    lists = {"pasted": PF[:3]}
    table = ora(adata, [COLLECTION], gene_lists=lists, background=PF + HS,
                min_size=1, key="gene_id")  # fmt: skip
    s1 = table.set_index("set_id").loc["s1"]
    assert (s1["k"], s1["n"], s1["K"], s1["N"]) == (3, 3, 4, 8)
    assert s1["genes"] == NAMES[:3]  # var_names
    assert adata.uns["enrichment"]["params"]["key"] == "gene_id"
    with pytest.warns(UserWarning, match="Lists without a gene"):
        ora(adata, [COLLECTION], gene_lists=lists, background="all", min_size=1)
    assert "key" not in adata.uns["enrichment"]["params"]


def test_enrichment_step_records_the_key_code_and_replay(tmp_path):
    session = Session(counts_adata(), workflow="")
    params = {"collections": [COLLECTION], "gene_lists": {"pasted": PF[:3]},
              "background": "all", "min_size": 1}  # fmt: skip
    assert session.panel_state("Enrichment", params)["reason"] is None
    entry = session.run("Enrichment", params)
    assert entry["status"] == "success", entry.get("error")
    assert entry["params"]["gene_key"] == "gene_id"
    table = session.adata.uns["enrichment"]["table"]
    assert table.set_index("set_id").loc["s1", "k"] == 3
    code = session.to_code()
    assert 'key="gene_id"' in code
    scripted = exec_code(code, counts_adata())
    pd.testing.assert_frame_equal(scripted.uns["enrichment"]["table"], table)
    session.adata.write_h5ad(tmp_path / "e.h5ad")
    target = Session(counts_adata(), workflow="")
    (new,) = target.replay(read_step_history(anndata.read_h5ad(tmp_path / "e.h5ad")))
    assert new["params"] == entry["params"]
    pd.testing.assert_frame_equal(target.adata.uns["enrichment"]["table"], table)


def sctype_adata(prefixed: bool):
    """Two cell types: A expresses g0-g3, B g4-g7 (log-normalized); with
    ``prefixed``, split names ``Pf_g0``, ... and their gene_id."""
    rng = np.random.default_rng(0)
    labels = np.repeat(["A", "B"], 30)
    X = rng.poisson(1.0, (labels.size, 10)).astype(float)
    for i, t in enumerate("AB"):
        X[labels == t, i * 4 : (i + 1) * 4] += rng.poisson(8, (30, 4))
    obs = pd.DataFrame({"clusters": labels.astype(object)},
                       index=[f"c{i}" for i in range(labels.size)])  # fmt: skip
    genes = [f"g{i}" for i in range(10)]
    names = [f"Pf_{g}" for g in genes] if prefixed else genes
    adata = anndata.AnnData(np.log1p(X), obs=obs, var=pd.DataFrame(index=names))
    if prefixed:
        split_genomes(adata, {"Pf_": {"genome": None, "code": "Pf"}})
    return adata


def write_markers(path):
    markers = {"group": ["A", "A", "B", "B"], "names": ["g0", "G1", "g4", "g5"],
               "logfoldchanges": [2.0, 1.0, 2.0, 1.0]}  # fmt: skip
    pd.DataFrame(markers).to_csv(path, index=False)


def test_sctype_markers_match_on_ids(tmp_path):
    path = tmp_path / "markers.csv"
    write_markers(path)
    plain, split = sctype_adata(False), sctype_adata(True)
    assert describe_markers(path, var_names=split.var_names)["n_found"] == 0
    ids = split.var["gene_id"]
    assert describe_markers(path, var_names=split.var_names, ids=ids)["n_found"] == 4
    classify_cells(plain, read_markers(path), "cell_type", cluster_key="clusters")
    classify_cells(split, read_markers(path), "cell_type", cluster_key="clusters",
                   key="gene_id")  # fmt: skip
    assert split.obs["cell_type"].astype(str).tolist() == ["A"] * 30 + ["B"] * 30
    pd.testing.assert_series_equal(split.obs["cell_type"], plain.obs["cell_type"])

    session = Session(sctype_adata(True), workflow="")
    params = {"markers_path": str(path), "cluster_key": "clusters"}
    assert session.panel_state("Cell type (scType)", params)["reason"] is None
    entry = session.run("Cell type (scType)", params)
    assert entry["status"] == "success", entry.get("error")
    assert entry["params"]["gene_key"] == "gene_id"
    pd.testing.assert_series_equal(session.adata.obs["sctype"].rename("cell_type"),
                                   plain.obs["cell_type"])  # fmt: skip
    assert 'key="gene_id"' in session.to_code()
    target = Session(sctype_adata(True), workflow="")
    (new,) = target.replay(session.history())
    assert new["params"] == entry["params"]


# -- the key by content: "Match on" ---------------------------------------------

SYMBOLS = ["CD3E", "CD4", "CD8A", "MS4A1"]
SYM_SET = {**SET, "id": "t", "name": "T", "genes": SYMBOLS[:2]}


def file_adata() -> anndata.AnnData:
    """sclab-reads' shape: gene_id + gene_genome came with the file (no
    split), var_names are symbols."""
    rng = np.random.default_rng(1)
    X = rng.poisson(3.0, (40, len(SYMBOLS))).astype(np.float32)
    var = pd.DataFrame({"gene_id": HS, "gene_genome": pd.Categorical(["Hs"] * 4)},
                       index=SYMBOLS)  # fmt: skip
    adata = anndata.AnnData(X, var=var)
    adata.obs_names = [f"c{i}" for i in range(40)]
    adata.layers["counts"] = X.copy()
    return adata


def test_match_key_with_genes_lets_content_decide():
    file = file_adata()
    assert match_key(file) == "gene_id"  # the rule, without genes
    assert match_key(file, SYMBOLS[:2]) is None  # symbols: var_names
    assert match_key(file, HS[:2]) == "gene_id"
    assert match_key(file, ["nope"]) == "gene_id"  # a tie: the rule's
    split = counts_adata()
    assert match_key(split, PF[:2]) == "gene_id"  # gene_id = gene_name: the rule's
    assert match_key(split, NAMES[:2]) is None  # a prefixed list: var_names
    named = file_adata()
    named.var["symbol"] = [s.lower() for s in SYMBOLS]
    named.var_names = [f"x{i}" for i in range(4)]
    assert match_key(named, ["cd3e", "cd4"]) == "symbol"  # the name column
    assert match_key(counts_adata(False), ["nope"]) is None
    # symbols as var_names after a split: gene_id now holds the old names
    renamed = counts_adata()
    table = pd.DataFrame({"symbol": [f"S{i}" for i in range(8)]},
                         index=pd.Index(PF + HS, name="gene_id"))  # fmt: skip
    attach_gene_info(renamed, table, key="gene_id", use_symbols=True,
                     on_conflict="replace")  # fmt: skip
    assert match_key(renamed) == "gene_id"  # the rule trusts provenance
    assert match_key(renamed, PF[:2]) == "gene_name"  # content: the split's names
    assert match_key(renamed, ["S0", "S1"]) is None


def test_file_gene_id_with_symbol_var_names_matches_symbols_as_dev118(tmp_path):
    session = Session(file_adata(), workflow="")
    entry = session.run("Gene Set Scores", {"sets": [SYM_SET]})
    assert entry["status"] == "success", entry.get("error")
    params = entry["params"]
    assert (params["gene_key"], params["n_listed"], params["n_matched"]) == (None, 2, 2)
    expected = pct(session.adata, SYMBOLS[:2])
    np.testing.assert_allclose(session.adata.obs["pct_counts_t"], expected)
    assert "key=" not in session.to_code()
    # an h5ad round-trip replays as recorded
    session.adata.write_h5ad(tmp_path / "file.h5ad")
    target = Session(file_adata(), workflow="")
    (new,) = target.replay(read_step_history(anndata.read_h5ad(tmp_path / "file.h5ad")))
    assert new["params"] == params
    np.testing.assert_allclose(target.adata.obs["pct_counts_t"], expected)


def test_a_prefixed_list_matches_var_names_after_a_split():
    session = Session(counts_adata(), workflow="")
    prefixed = {**SET, "genes": NAMES[:2]}
    entry = session.run("Gene Set Scores", {"sets": [prefixed]})
    assert entry["params"]["gene_key"] is None and entry["params"]["n_matched"] == 2
    expected = pct(session.adata, NAMES[:2])
    np.testing.assert_allclose(session.adata.obs["pct_counts_pf12"], expected)
    lists = {"collections": [COLLECTION], "gene_lists": {"pasted": NAMES[:3]},
             "background": "all", "min_size": 1}  # fmt: skip
    state = session.panel_state("Enrichment", lists)  # the sets name ids: 8 of 11
    assert state["params"]["gene_key"]["value"] == "gene_id"


def test_session_run_takes_gene_key_and_names_the_columns_on_no_match():
    session = Session(counts_adata(), workflow="")
    state = session.panel_state("Gene Set Scores", {"sets": [SET]})["params"]
    assert state["gene_key"]["value"] == "gene_id"
    assert state["gene_key"]["options"][:2] == [["var_names (index)", None],
                                                ["gene_id", "gene_id"]]  # fmt: skip
    messages = []
    step = session.processor.steps["Gene Set Scores"]
    step.update_output = lambda m, clear=True: messages.append(m)
    entry = session.run("Gene Set Scores", {"sets": [SET], "gene_key": None})
    params = entry["params"]
    assert (params["gene_key"], params["n_listed"], params["n_matched"]) == (None, 2, 0)
    assert np.all(session.adata.obs["pct_counts_pf12"] == 0)
    assert messages[-1] == (
        "Added 1 column(s): pct_counts_pf12. None of the 2 genes listed match "
        "var_names; some match var['gene_id'] (2), var['gene_name'] (2): choose "
        "it in 'Match on'"
    )
    assert "key=" not in session.to_code()
    entry = session.run("Gene Set Scores", {"gene_key": "gene_name"})
    assert entry["params"]["gene_key"] == "gene_name"
    assert entry["params"]["n_matched"] == 2
    assert 'key="gene_name"' in session.to_code()


def test_entries_replay_on_their_recorded_gene_key_or_var_names():
    session = Session(file_adata(), workflow="")
    session.run("Gene Set Scores", {"sets": [SYM_SET]})
    (entry,) = session.history()
    for k in ("n_listed", "n_matched"):  # not recorded before
        del entry["params"][k]
    dev119 = {**entry, "params": {**entry["params"], "gene_key": "gene_id"}}
    target = Session(file_adata(), workflow="")
    (new,) = target.replay([dev119])  # as it ran: 0 matched on gene_id
    assert new["status"] == "success" and new["params"]["gene_key"] == "gene_id"
    assert new["params"]["n_matched"] == 0
    assert np.all(target.adata.obs["pct_counts_t"] == 0)
    assert 'key="gene_id"' in target.to_code()
    dev118 = {**entry, "params": dict(entry["params"])}
    del dev118["params"]["gene_key"]
    target = Session(file_adata(), workflow="")
    (new,) = target.replay([dev118])
    assert new["params"]["gene_key"] is None and new["params"]["n_matched"] == 2


def test_sctype_matches_on_the_key_only(tmp_path):
    path = tmp_path / "markers.csv"
    write_markers(path)  # g0, G1 (A), g4, g5 (B)
    adata = sctype_adata(False)
    adata.var["gene_id"] = [f"g{i}.1" if i < 2 else f"ID{i}" for i in range(10)]
    ids = adata.var["gene_id"]
    var_names = adata.var_names
    # g0.1 and G1 (versions stripped, case ignored); g4, g5 do not fall through
    assert describe_markers(path, var_names=var_names, ids=ids)["n_found"] == 2
    info = describe_markers(path, var_names=var_names, ids=ids, match_case=True)
    assert info["n_found"] == 1

    session = Session(adata, workflow="")
    params = {"markers_path": str(path), "cluster_key": "clusters"}
    state = session.panel_state("Cell type (scType)", params)
    assert state["params"]["gene_key"]["value"] is None  # 4 of 4 vs 2 of 4
    entry = session.run("Cell type (scType)", {**params, "gene_key": "gene_id"})
    assert entry["status"] == "success", entry.get("error")
    assert (entry["params"]["n_listed"], entry["params"]["n_matched"]) == (4, 2)
    session.adata.var["gene_id"] = [f"ID{i}" for i in range(10)]
    reason = session.panel_state("Cell type (scType)", params)["reason"]
    assert reason == (
        "None of the marker genes of 'markers.csv' match var['gene_id']; some "
        "match var_names (4): choose it in 'Match on'"
    )


def test_replay_onto_other_matches_warns_and_goes_on():
    session = Session(counts_adata(), workflow="")
    session.run("Gene Set Scores", {"sets": [SET]})
    target = Session(counts_adata()[:, 1:].copy(), workflow="")  # one gene less
    with pytest.warns(UserWarning, match="n_matched 1, recorded 2; replay continued"):
        (new,) = target.replay(session.history())
    assert new["status"] == "success" and new["params"]["n_matched"] == 1
    target.processor.apply_step_history()  # already applied: no mismatch
    assert len(target.history()) == 1


def test_steps_hint_at_listed_genes_that_hit_several_genes(tmp_path):
    names = [f"{g}_{s}" for g in ("GRCh38", "Mmul") for s in ("CD3E", "CD4")]
    prefixes = {"GRCh38_": {"genome": None, "code": "Hs"},
                "Mmul_": {"genome": None, "code": "Mm"}}  # fmt: skip
    adata = counts_adata(split=False)[:, :5].copy()
    adata.var_names = [*names, "GRCh38_MS4A1"]
    split_genomes(adata, prefixes)
    path = tmp_path / "markers.csv"
    path.write_text("cluster,names\nT,CD3E\nT,CD4\nT,GRCh38_CD3E\n")
    X = adata.layers["counts"]
    adata.X = np.log1p(X / X.sum(1, keepdims=True) * 1e4)
    session = Session(adata, workflow="")

    def message(step, params):
        messages = []
        session.processor.steps[step].update_output = lambda m, clear=True: (
            messages.append(m)
        )
        entry = session.run(step, params)
        assert entry["status"] == "success", entry.get("error")
        return "".join(messages)

    hint = (
        "{} on var['gene_name'] (e.g. CD3E); use unique ids: Split genomes' id "
        "column, Attach Gene Info or gene alias tables"
    )
    genes = {**SET, "genes": ["CD3E", "CD4"]}
    two = hint.format("2 listed genes match several genes")
    assert message("Gene Set Scores", {"sets": [genes], "gene_key": "gene_name"}).endswith(f". {two}")
    lists = {"collections": [], "gene_lists": {"pasted": ["CD3E"]},
             "background": "all", "min_size": 1, "gene_key": "gene_name"}  # fmt: skip
    collection = {**COLLECTION, "sets": [{**COLLECTION["sets"][0], "genes": ["CD3E"]}]}
    lists["collections"] = [collection]
    one = hint.format("1 listed gene matches several genes")
    assert message("Enrichment", lists).endswith(f". {one}")
    # scType: the ambiguous markers are left out, a prefixed name is not one
    params = {"markers_path": str(path), "gene_key": "gene_name"}
    reason = session.panel_state("Cell type (scType)", params)["reason"]
    assert reason.startswith("None of the marker genes of 'markers.csv' match")
    assert reason.endswith(f"; {two}")
    path.write_text("cluster,names\nT,CD3E\nT,MS4A1\n")
    assert message("Cell type (scType)", params) == one
    params["gene_key"] = None
    path.write_text("cluster,names\nT,GRCh38_CD3E\nT,Mmul_CD4\n")
    assert message("Cell type (scType)", params) == ""

    # unique ids: no hint
    session = Session(counts_adata(), workflow="")
    assert "several" not in message("Gene Set Scores", {"sets": [SET]})
