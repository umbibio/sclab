"""sclab.tools.enrichment: ORA (against hand-computed hypergeometric values,
scipy's Fisher test and, if its venv is here, GOATOOLS) and preranked GSEA
(a hand-computed ES, a planted set, seeds), and the Enrichment step."""

import json
import os
import subprocess
from math import comb
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import pytest
from scipy.stats import fisher_exact, kstest

from sclab import gene_sets as gs
from sclab.dataset.processor import _results
from sclab.dataset.processor._codegen import LOAD_PLACEHOLDER
from sclab.session import Session
from sclab.tools import enrichment
from sclab.tools.enrichment import COLUMNS, _es, _fisher

GOATOOLS_PYTHON = Path(
    "/home/agent/work/20260910-network-front-consensus/.venv/bin/python"
)


def gene_set(id, genes, term=None, name=None):
    source = {"kind": "custom"}
    if term:
        source = {"kind": "gaf", "gaf": None, "go_release": "r1", "namespace": "BP"}
        source["term"] = term
    return {
        "id": id,
        "name": name or id,
        "kind": "enrichment",
        "component": None,
        "genes": list(genes),
        "source": source,
    }


def collection(id, sets, go=False):
    source = {"kind": "custom"}
    if go:
        source = {"kind": "gaf", "gaf": None, "go_release": "r1", "namespace": "BP"}
    return {"id": id, "name": id, "source": source, "sets": sets}


def make_adata(n=20):
    adata = anndata.AnnData(np.zeros((2, n), dtype=np.float32))
    adata.var_names = [f"g{i}" for i in range(n)]
    return adata


def hand_sf(k, n, K, N):
    """P(X >= k), X hypergeometric: n draws from N, K successes."""
    total = comb(N, n)
    return sum(comb(K, x) * comb(N - K, n - x) for x in range(k, min(n, K) + 1)) / total


def bh(p):
    """Benjamini-Hochberg, written out (checks false_discovery_control)."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    q = p[order] * len(p) / np.arange(1, len(p) + 1)
    out = np.empty_like(p)
    out[order] = np.minimum.accumulate(q[::-1])[::-1]
    return np.minimum(out, 1)


# -- ORA ----------------------------------------------------------------------


def test_ora_against_hand_computed_hypergeometric():
    adata = make_adata()
    sets = [
        gene_set("A", ["g0", "g1", "g2", "g3", "g4"]),
        gene_set("B", ["g3", "g4", "g5", "g6", "g7", "g8"]),
        gene_set("C", ["g10", "g11", "g12", "g13"]),
    ]
    df = enrichment.ora(
        adata,
        collection("c", sets),
        gene_lists={"L": ["g0", "g1", "g2", "g5", "g10"]},
        background="all",
        key_added=None,
    )
    assert list(df.columns) == COLUMNS
    got = df.set_index("set_id")
    N, n = 20, 5
    for sid, k, K in (("A", 3, 5), ("B", 1, 6), ("C", 1, 4)):
        row = got.loc[sid]
        assert (row["k"], row["n"], row["K"], row["N"]) == (k, n, K, N)
        assert row["p"] == pytest.approx(hand_sf(k, n, K, N), rel=1e-12)
        a, b, c, d = k, n - k, K - k, N - K - n + k
        assert row["odds_ratio"] == pytest.approx(a * d / (b * c))
    assert got.loc["A", "genes"] == ["g0", "g1", "g2"]  # the overlap, var order
    assert got.loc["C", "genes"] == ["g10"]
    assert set(df["method"]) == {"ora"} and df["direction"].isna().all()
    assert df[["ES", "NES", "size", "leading_edge", "rank_metric"]].isna().all().all()
    assert df["leaf"].isna().all()  # no ontology


def test_one_sided_and_two_sided_match_fisher_exact():
    adata = make_adata(60)
    rng = np.random.default_rng(0)
    sets = [
        gene_set(f"S{i}", adata.var_names[rng.choice(60, 12, replace=False)])
        for i in range(15)
    ]
    lists = {"L": list(adata.var_names[:15])}
    one = enrichment.ora(
        adata, collection("c", sets), gene_lists=lists, background="all"
    )
    two = enrichment.ora(
        adata,
        collection("c", sets),
        gene_lists=lists,
        background="all",
        alternative="two-sided",
        key_added=None,
    )
    assert one["effect"].isna().all()
    for (_, r1), (_, r2) in zip(one.iterrows(), two.iterrows()):
        table = [
            [r1["k"], r1["n"] - r1["k"]],
            [r1["K"] - r1["k"], 60 - r1["K"] - 15 + r1["k"]],
        ]
        assert r1["p"] == pytest.approx(fisher_exact(table, "greater")[1], rel=1e-12)
        assert r2["p"] == fisher_exact(table)[1]  # the same float
        assert r2["effect"] == (
            "enriched" if r1["k"] / 15 > r1["K"] / 60 else "depleted"
        )
    assert {"enriched", "depleted"} == set(two["effect"])


def test_fisher_port_equals_scipy_on_a_grid():
    rng = np.random.default_rng(1)
    for N in (7, 40, 300, 5000):
        for n in sorted({0, 1, N, *rng.integers(0, N + 1, 4).tolist()}):
            K = np.clip(np.concatenate([rng.integers(0, N + 1, 30), [0, 1, N]]), 0, N)
            lo, hi = np.maximum(0, n + K - N), np.minimum(n, K)
            k = lo + (rng.random(len(K)) * (hi - lo + 1)).astype(int).clip(0, hi - lo)
            odds, p = _fisher(k, K, n, N, "two-sided")
            for i in range(len(K)):
                table = [[k[i], n - k[i]], [K[i] - k[i], N - K[i] - n + k[i]]]
                ref = fisher_exact(table)
                assert p[i] == ref.pvalue, (N, n, K[i], k[i])
                assert (
                    odds[i] == ref.statistic
                    or np.isnan(odds[i])
                    and np.isnan(ref.statistic)
                )


def test_q_within_list_and_collection_and_q_global_pooled():
    adata = make_adata(80)
    rng = np.random.default_rng(2)

    def sets(prefix):
        return [
            gene_set(f"{prefix}{i}", adata.var_names[rng.choice(80, 10, replace=False)])
            for i in range(8)
        ]

    cols = [collection("X", sets("x")), collection("Y", sets("y"))]
    lists = {"L1": list(adata.var_names[:20]), "L2": list(adata.var_names[30:45])}
    df = enrichment.ora(adata, cols, gene_lists=lists, background="all", min_size=1)
    for (_, _), sub in df.groupby(["list", "collection"], observed=True):
        np.testing.assert_allclose(sub["q"], bh(sub["p"]), rtol=1e-12)
    np.testing.assert_allclose(df["q_global"], bh(df["p"]), rtol=1e-12)
    assert (df["significant"] == (df["q_global"] < 0.05)).all()

    two = enrichment.ora(
        adata,
        cols,
        gene_lists=lists,
        background="all",
        min_size=1,
        alternative="two-sided",
    )
    for _, sub in two.groupby("effect", observed=True):  # per direction
        np.testing.assert_allclose(sub["q_global"], bh(sub["p"]), rtol=1e-12)
    for _, sub in two.groupby(["list", "collection"], observed=True):  # both
        np.testing.assert_allclose(sub["q"], bh(sub["p"]), rtol=1e-12)


def de_adata():
    """30 genes; a DE result where g0-g9 were tested (g10-g29 filtered out)."""
    adata = make_adata(30)
    genes = [f"g{i}" for i in range(10)]
    table = pd.DataFrame(
        {
            "contrast": "B_vs_A",
            "gene": genes,
            "logFC": [3, 2, 1.5, -2, -3, 0.5, -0.5, 2, 0.1, -1.2],
            "score": np.arange(10, 0, -1.0),
            "pval": [1e-5, 1e-4, 1e-3, 1e-4, 1e-6, 0.5, 0.6, 0.2, 0.9, 1e-3],
            "padj": [1e-4, 1e-3, 0.01, 1e-3, 1e-5, 0.7, 0.7, 0.3, 0.9, 0.01],
        }
    )
    adata.uns["differential_expression"] = {
        "params": {"method": "wilcoxon"},
        "table": table,
    }
    return adata


def test_background_of_a_de_result_and_of_explicit_lists():
    adata = de_adata()
    # annotated: g0-g5 and g20-g24 (the latter not tested)
    sets = [
        gene_set("S1", ["g0", "g1", "g2", "g20", "g21"]),
        gene_set("S2", ["g3", "g4", "g5", "g22", "g23", "g24"]),
    ]
    c = collection("c", sets)
    df = enrichment.ora(adata, c, min_size=1)
    # background: tested (g0-g9) and annotated (g0-g24 in sets) = g0-g5
    assert set(df["N"]) == {6}
    up = df[df["direction"] == "up"].set_index("set_id")
    down = df[df["direction"] == "down"].set_index("set_id")
    assert (up.loc["S1", "k"], up.loc["S1", "n"], up.loc["S1", "K"]) == (3, 3, 3)
    assert up.loc["S1", "genes"] == ["g0", "g1", "g2"]
    assert (down.loc["S2", "k"], down.loc["S2", "n"], down.loc["S2", "K"]) == (2, 2, 3)
    assert set(df["list"]) == {"B_vs_A"}
    params = adata.uns["enrichment"]["params"]
    assert params["background"] == "de_tested_annotated"
    assert params["direction"] == "both" and params["padj"] == 0.05

    only_up = enrichment.ora(
        adata, c, direction="up", logfc=2, min_size=1, key_added=None
    )
    assert set(only_up["direction"]) == {"up"}
    assert only_up.set_index("set_id").loc["S1", "genes"] == [
        "g0",
        "g1",
    ]  # |logFC| >= 2

    lists = {"L": ["g0", "g1", "g20", "g29"]}
    annotated = enrichment.ora(adata, c, gene_lists=lists, min_size=1, key_added="e1")
    assert set(annotated["N"]) == {11}  # g0-g5, g20-g24
    assert set(annotated["n"]) == {3}  # g29 is not annotated
    assert adata.uns["e1"]["params"]["background"] == "annotated"
    every = enrichment.ora(
        adata, c, gene_lists=lists, background="all", min_size=1, key_added="e2"
    )
    assert set(every["N"]) == {30} and set(every["n"]) == {4}
    assert adata.uns["e2"]["params"]["background"] == "all"
    given = enrichment.ora(
        adata,
        c,
        gene_lists=lists,
        background=["g0", "g1", "g2", "g3", "g20.1"],
        min_size=1,
        key_added="e3",
    )
    assert set(given["N"]) == {5} and set(given["n"]) == {3}  # versions stripped
    assert adata.uns["e3"]["params"]["background"] == "list"
    with pytest.raises(ValueError, match="background only with gene_lists"):
        enrichment.ora(adata, c, background="all")


def test_set_size_within_the_background():
    adata = de_adata()
    sets = [
        gene_set("in", ["g0", "g1", "g2", "g3"]),
        gene_set("half", ["g0", "g1", "g20", "g21"]),  # g20, g21 not tested: K = 2
    ]
    c = collection("c", sets)
    df = enrichment.ora(adata, c, direction="up", key_added=None)  # min_size 3
    assert df["set_id"].tolist() == ["in"]
    df = enrichment.ora(adata, c, direction="up", min_size=2, key_added=None)
    assert df.set_index("set_id").loc["half", "K"] == 2
    df = enrichment.ora(
        adata, c, direction="up", min_size=2, max_size=3, key_added=None
    )
    assert df["set_id"].tolist() == ["half"]


def test_genes_match_with_versions_stripped():
    adata = make_adata()
    adata.var_names = [f"ENSG{i:04d}.{i % 3 + 1}" for i in range(20)]
    sets = [gene_set("A", ["ENSG0000", "ENSG0001.9", "ENSG0002"])]
    df = enrichment.ora(
        adata,
        collection("c", sets),
        gene_lists={"L": ["ENSG0000.7", "ENSG0001"]},
        background="all",
        min_size=1,
        key_added=None,
    )
    assert df.loc[0, "genes"] == ["ENSG0000.1", "ENSG0001.2"]
    assert (df.loc[0, "k"], df.loc[0, "K"]) == (2, 3)


OBO = """format-version: 1.2
data-version: releases/2026-02-02

[Term]
id: GO:0000100
name: root
namespace: biological_process

[Term]
id: GO:0000001
name: A
namespace: biological_process
is_a: GO:0000100

[Term]
id: GO:0000002
name: B
namespace: biological_process
is_a: GO:0000001

[Term]
id: GO:0000003
name: C
namespace: biological_process
relationship: part_of GO:0000002

[Term]
id: GO:0000004
name: D
namespace: biological_process
is_a: GO:0000100
"""


def test_leaf_flag_on_a_small_ontology(tmp_path):
    adata = make_adata(40)
    hits = [f"g{i}" for i in range(6)]
    sets = [  # A > B > C (part_of), D apart; all enriched in the list
        gene_set("GO:0000001", hits + ["g20"], term="GO:0000001"),
        gene_set("GO:0000002", hits[:5] + ["g21"], term="GO:0000002"),
        gene_set("GO:0000003", hits[:4], term="GO:0000003"),
        gene_set("GO:0000004", hits[:4] + ["g22"], term="GO:0000004"),
        gene_set(
            "GO:0000009", ["g30", "g31", "g32"], term="GO:0000009"
        ),  # not significant
        gene_set("custom", hits[:4]),  # no GO term
    ]
    cols = [collection("go", sets[:5], go=True), collection("mine", sets[5:])]
    (tmp_path / "go.obo").write_text(OBO)
    lists = {"L": hits, "M": ["g30", "g31", "g32", "g33"]}
    df = enrichment.ora(
        adata,
        cols,
        gene_lists=lists,
        background="all",
        ontology=str(tmp_path / "go.obo"),
    )
    got = df[df["list"] == "L"].set_index("set_id")
    assert (
        got["significant"]
        .loc[["GO:0000001", "GO:0000002", "GO:0000003", "GO:0000004"]]
        .all()
    )
    assert pd.isna(got["leaf"].loc["custom"])  # not a GO set
    leaf = got["leaf"].drop("custom").astype(bool).to_dict()
    assert leaf == {
        "GO:0000001": False,  # B and C below it are significant
        "GO:0000002": False,  # C is part_of B
        "GO:0000003": True,
        "GO:0000004": True,
        "GO:0000009": False,  # not significant
    }
    # list M: GO:0000009 significant on its own list, a leaf there
    other = df[df["list"] == "M"].set_index("set_id")
    assert bool(other.loc["GO:0000009", "leaf"]) is bool(
        other.loc["GO:0000009", "significant"]
    )
    assert adata.uns["enrichment"]["params"]["ontology"] == "releases/2026-02-02"
    # an Ontology works the same; without one leaf is NA
    again = enrichment.ora(
        adata,
        cols,
        gene_lists=lists,
        background="all",
        ontology=gs.read_obo(OBO.encode()),
        key_added=None,
    )
    pd.testing.assert_series_equal(again["leaf"], df["leaf"])
    none = enrichment.ora(
        adata, cols, gene_lists=lists, background="all", key_added=None
    )
    assert none["leaf"].isna().all()


def test_stored_table_survives_h5ad(tmp_path):
    adata = de_adata()
    c = collection("c", [gene_set("S1", ["g0", "g1", "g2", "g3"])])
    df = enrichment.ora(adata, c, min_size=1)
    stored = adata.uns["enrichment"]["table"]
    assert stored["genes"].tolist() == [";".join(g) for g in df["genes"]]
    enrichment.ora(adata, c, min_size=1, alternative="two-sided", key_added="two")
    enrichment.gsea(adata, c, min_size=2, nperm=20, key_added="gsea")
    assert adata.uns["gsea"]["table"]["leading_edge"].str.len().gt(0).all()
    adata.write_h5ad(tmp_path / "a.h5ad")
    back = anndata.read_h5ad(tmp_path / "a.h5ad").uns["enrichment"]
    pd.testing.assert_frame_equal(
        back["table"][["k", "n", "K", "N", "p", "q", "q_global"]],
        stored[["k", "n", "K", "N", "p", "q", "q_global"]],
    )
    assert list(back["table"]["genes"]) == list(stored["genes"])
    assert back["params"]["collections"]["c"]["n_sets"] == 1
    assert {"goatools", "benjamini1995"} <= set(adata.uns["sclab"]["citations"])


def test_refusals():
    adata = de_adata()
    c = collection("c", [gene_set("S1", ["g0", "g1", "g2"])])
    adata.uns["differential_expression"]["table"]["padj"] = np.nan  # as logreg
    with pytest.raises(ValueError, match="no adjusted p-values"):
        enrichment.ora(adata, c)
    with pytest.raises(ValueError, match="not in the DE table"):
        enrichment.gsea(adata, c, contrasts="nope")
    adata.uns["differential_expression"]["params"]["method"] = "pseudobulk_edger"
    with pytest.raises(ValueError, match="no sign"):
        enrichment.gsea(adata, c, rank_by="score")
    with pytest.raises(ValueError, match="de_key or gene_lists"):
        enrichment.ora(adata, c, de_key="x", gene_lists={"a": ["g0"]})
    with pytest.raises(ValueError, match="repeated"):
        enrichment.ora(adata, [c, c])


# -- GOATOOLS parity ----------------------------------------------------------

GOATOOLS_SCRIPT = """
import json, sys
from goatools.obo_parser import GODag
from goatools.go_enrichment import GOEnrichmentStudy
obo, data, out = sys.argv[1:4]
d = json.load(open(data))
dag = GODag(obo, optional_attrs={"relationship"}, prt=None)
assoc = {g: set(t) for g, t in d["assoc"].items()}
study = GOEnrichmentStudy(
    d["pop"], assoc, dag, propagate_counts=True, alpha=0.05, methods=["fdr_bh"],
    pvalcalc="fisher_scipy_stats", relationships={"part_of"}, log=None,
)
res = study.run_study(d["study"], log=None, selected_goids=set(d["selected"]), prt=None)
json.dump({r.GO: [r.p_uncorrected, r.p_fdr_bh, r.enrichment, r.ratio_in_study[0],
                  r.ratio_in_pop[0]] for r in res}, open(out, "w"))
"""


def synthetic_go(rng, n_terms=40, n_genes=300):
    """A random BP DAG (is_a and part_of) and gene annotations."""
    ids = [f"GO:{i:07d}" for i in range(1, n_terms + 1)]
    root = "GO:0008150"
    lines = ["format-version: 1.2", "data-version: releases/test", ""]
    lines += ["[Term]", f"id: {root}", "name: biological_process"]
    lines += ["namespace: biological_process", ""]
    for i, t in enumerate(ids):
        lines += [
            "[Term]",
            f"id: {t}",
            f"name: term {i}",
            "namespace: biological_process",
        ]
        parents = (
            [root]
            if i < 4
            else [ids[j] for j in rng.choice(i, 1 + (i % 3 == 0), replace=False)]
        )
        lines.append(f"is_a: {parents[0]}")
        lines += [f"relationship: part_of {p}" for p in parents[1:]]
        lines.append("")
    genes = [f"TG_{i:04d}" for i in range(n_genes)]
    annotations = {
        g: {ids[j] for j in rng.choice(n_terms, rng.integers(1, 3), replace=False)}
        for g in genes[: int(n_genes * 0.8)]  # the rest unannotated
    }
    return "\n".join(lines), genes, annotations


@pytest.mark.skipif(
    not GOATOOLS_PYTHON.exists(), reason="the GOATOOLS venv is not here"
)
def test_parity_with_goatools_two_sided_and_bh(tmp_path):
    rng = np.random.default_rng(7)
    obo, genes, annotations = synthetic_go(rng)
    (tmp_path / "go.obo").write_text(obo)
    ontology = gs.read_obo(obo.encode())
    bp = gs.go_collections(annotations, ontology)[0]
    universe = sorted(annotations)
    # a study biased to the genes of one term
    favoured = next(s for s in bp["sets"] if 15 <= len(s["genes"]) <= 60)["genes"]
    study = sorted(set(favoured[:12]) | set(rng.choice(universe, 25, replace=False)))

    adata = make_adata(len(genes))
    adata.var_names = genes
    ours = enrichment.ora(
        adata,
        bp,
        gene_lists={"study": study},
        background=universe,
        alternative="two-sided",
        min_size=3,
        key_added=None,
    )
    data = {
        "pop": universe,
        "assoc": {g: sorted(t) for g, t in annotations.items()},
        "study": study,
        "selected": ours["set_id"].tolist(),
    }
    (tmp_path / "data.json").write_text(json.dumps(data))
    (tmp_path / "run.py").write_text(GOATOOLS_SCRIPT)
    subprocess.run(
        [
            str(GOATOOLS_PYTHON),
            "-I",
            str(tmp_path / "run.py"),
            str(tmp_path / "go.obo"),
            str(tmp_path / "data.json"),
            str(tmp_path / "out.json"),
        ],
        check=True,
        cwd=tmp_path,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
    )
    theirs = json.loads((tmp_path / "out.json").read_text())
    assert set(theirs) == set(ours["set_id"])
    got = ours.set_index("set_id")
    for term, (p, q, e, k, K) in theirs.items():
        assert (got.loc[term, "k"], got.loc[term, "K"]) == (k, K), term
        assert got.loc[term, "p"] == pytest.approx(p, rel=1e-12, abs=0), term
        assert got.loc[term, "q"] == pytest.approx(q, rel=1e-12, abs=0), term
        assert got.loc[term, "effect"] == {"e": "enriched", "p": "depleted"}[e], term
    assert got["p"].min() < 1e-3  # the favoured term stands out


# -- GSEA ---------------------------------------------------------------------


def ranked_adata(metric, genes=None, logfc=None):
    """A DE result whose signed_p ranking is ``metric`` (for logFC > 0)."""
    metric = np.asarray(metric, dtype=float)
    genes = genes or [f"g{i}" for i in range(len(metric))]
    adata = make_adata(len(genes))
    adata.var_names = genes
    lfc = np.sign(metric) if logfc is None else np.asarray(logfc, dtype=float)
    table = pd.DataFrame(
        {
            "contrast": "B_vs_A",
            "gene": genes,
            "logFC": lfc,
            "score": metric,
            "pval": 10.0 ** -np.abs(metric),
            "padj": 10.0 ** -np.abs(metric),
        }
    )
    adata.uns["differential_expression"] = {
        "params": {"method": "t-test"},
        "table": table,
    }
    return adata


def test_es_by_hand():
    # ranking a..e with metric 3, 2, 1, -1, -2
    weights = np.array([3, 2, 1, 1, 2.0])
    es, peak = _es(np.array([[0, 2]]), weights, 5)
    # running sum after a: 3/4; before c: 3/4 - 1/3; after c: 1 - 1/3
    assert es[0] == pytest.approx(0.75) and peak[0] == 0
    es, peak = _es(np.array([[3, 4]]), weights, 5)
    # before d: 0 - 3/3 = -1 (the minimum); after d: 1/3 - 1; after e: 0
    assert es[0] == pytest.approx(-1.0) and peak[0] == 0

    adata = ranked_adata([3, 2, 1, -1, -2], genes=list("abcde"))
    c = collection("c", [gene_set("up", "ac"), gene_set("down", "de")])
    df = enrichment.gsea(adata, c, min_size=2, nperm=200, key_added=None).set_index(
        "set_id"
    )
    assert df.loc["up", "ES"] == pytest.approx(0.75)
    assert df.loc["up", "leading_edge"] == ["a"]
    assert df.loc["down", "ES"] == pytest.approx(-1.0)
    assert df.loc["down", "leading_edge"] == ["e", "d"]  # from the bottom
    assert (
        df.loc["up", "effect"] == "positive" and df.loc["down", "effect"] == "negative"
    )
    assert (df["N"] == 5).all() and (df["size"] == 2).all()
    assert df[["k", "n", "K", "odds_ratio", "genes", "direction"]].isna().all().all()
    assert set(df["rank_metric"]) == {"signed_p"}


def test_planted_set_and_random_sets():
    rng = np.random.default_rng(3)
    n = 600
    metric = np.sort(rng.normal(0, 2, n))[::-1]
    genes = [f"g{i}" for i in range(n)]
    adata = ranked_adata(metric, genes)
    planted = gene_set("planted", genes[:30])
    bottom = gene_set("bottom", genes[-30:])
    randoms = [
        gene_set(f"r{i}", rng.choice(genes, 30, replace=False)) for i in range(150)
    ]
    df = enrichment.gsea(
        adata, collection("c", [planted, bottom, *randoms]), nperm=10000, seed=1
    ).set_index("set_id")
    assert df.loc["planted", "NES"] > 1 and df.loc["planted", "p"] < 0.001
    assert df.loc["planted", "significant"]
    assert df.loc["bottom", "NES"] < -1 and df.loc["bottom", "p"] < 0.001
    p = df.loc[[f"r{i}" for i in range(150)], "p"]
    assert kstest(p, "uniform").pvalue > 0.001  # uniform-ish
    assert p.min() > 1e-3
    assert adata.uns["enrichment"]["params"]["seed"] == 1
    assert {"gsea", "fgsea"} <= set(adata.uns["sclab"]["citations"])


def test_seed_reproducibility():
    rng = np.random.default_rng(4)
    genes = [f"g{i}" for i in range(200)]
    adata = ranked_adata(rng.normal(0, 2, 200), genes)
    table = adata.uns["differential_expression"]["table"]
    other = table.assign(contrast="C_vs_A", logFC=-table["logFC"])
    adata.uns["differential_expression"]["table"] = pd.concat(
        [table, other], ignore_index=True
    )
    c = collection(
        "c",
        [gene_set(f"s{i}", rng.choice(genes, 20, replace=False)) for i in range(20)],
    )
    a = enrichment.gsea(adata, c, nperm=300, seed=5, key_added=None)
    b = enrichment.gsea(adata, c, nperm=300, seed=5, key_added=None)
    pd.testing.assert_frame_equal(a, b)
    other_seed = enrichment.gsea(adata, c, nperm=300, seed=6, key_added=None)
    assert not np.array_equal(a["p"], other_seed["p"])
    np.testing.assert_array_equal(a["ES"], other_seed["ES"])
    # a contrast's result does not depend on the other contrasts run
    alone = enrichment.gsea(
        adata, c, contrasts="C_vs_A", nperm=300, seed=5, key_added=None
    )
    both = a[a["list"] == "C_vs_A"].reset_index(drop=True)
    np.testing.assert_array_equal(alone["p"], both["p"])
    # batching the permutations does not change them
    import sclab.tools.enrichment as module

    saved = module._MAX_ELEMENTS
    try:
        module._MAX_ELEMENTS = 200 * 7  # 7 permutations per batch
        batched = enrichment.gsea(adata, c, nperm=300, seed=5, key_added=None)
    finally:
        module._MAX_ELEMENTS = saved
    np.testing.assert_array_equal(batched["p"], a["p"])


def test_ranking_metric_and_ties():
    genes = ["t1", "t2", "t3", "x", "y", "z", "w"]
    # t1-t3: p = 0 (clipped: the same -log10 p), logFC 1, 3, 2: ranked t2, t3, t1
    adata = ranked_adata(
        [1, 1, 1, 0.5, -0.4, -0.6, -2], genes, logfc=[1, 3, 2, 1, -1, -1, -1]
    )
    adata.uns["differential_expression"]["table"].loc[:2, "pval"] = 0.0
    c = collection("c", [gene_set("tied", ["t1", "t2", "t3", "x"])])
    df = enrichment.gsea(adata, c, min_size=2, nperm=100, key_added=None)
    assert df.loc[0, "leading_edge"] == ["t2", "t3", "t1", "x"]
    assert df.loc[0, "ES"] == pytest.approx(1.0)
    # by logFC: t2 (3), t3 (2), t1 (1) and x (1), tied: table order
    by_lfc = enrichment.gsea(
        adata, c, rank_by="logFC", min_size=2, nperm=100, key_added=None
    )
    assert by_lfc.loc[0, "leading_edge"] == ["t2", "t3", "t1", "x"]
    assert set(by_lfc["rank_metric"]) == {"logFC"}
    # by score (1, 1, 1, 0.5, ...): ties broken by logFC
    by_score = enrichment.gsea(
        adata, c, rank_by="score", min_size=2, nperm=100, key_added=None
    )
    assert by_score.loc[0, "leading_edge"] == ["t2", "t3", "t1", "x"]
    # genes the DE did not test are not ranked
    adata2 = ranked_adata([3, 2, 1, -1, -2], genes=list("abcde"))
    adata2.uns["differential_expression"]["table"] = adata2.uns[
        "differential_expression"
    ]["table"].iloc[:4]
    df = enrichment.gsea(
        adata2,
        collection("c", [gene_set("s", "abe")]),
        min_size=1,
        nperm=50,
        key_added=None,
    )
    assert df.loc[0, "N"] == 4 and df.loc[0, "size"] == 2


def test_gsea_size_filters():
    genes = [f"g{i}" for i in range(100)]
    adata = ranked_adata(np.linspace(3, -3, 100), genes)
    sets = [
        gene_set("s10", genes[:10]),
        gene_set("s20", genes[:20]),
        gene_set("all", genes),
    ]
    df = enrichment.gsea(adata, collection("c", sets), nperm=50, key_added=None)
    assert df["set_id"].tolist() == ["s20"]  # 15 <= size <= 500, smaller than N
    df = enrichment.gsea(
        adata, collection("c", sets), nperm=50, min_size=5, max_size=15, key_added=None
    )
    assert df["set_id"].tolist() == ["s10"]
    enrichment.gsea(adata, collection("c", sets), nperm=50)
    assert adata.uns["enrichment"]["params"]["min_size"] == 15
    assert adata.uns["enrichment"]["params"]["max_size"] == 500


# -- the step -----------------------------------------------------------------


def step_adata():
    rng = np.random.default_rng(5)
    adata = anndata.AnnData(rng.poisson(1, (20, 60)).astype(np.float32))
    adata.var_names = [f"g{i}" for i in range(60)]
    rows = []
    for contrast, sign in (("B_vs_A", 1), ("C_vs_A", -1)):
        lfc = sign * np.linspace(3, -3, 60)
        pval = 10.0 ** -np.abs(lfc * 2)
        rows.append(
            pd.DataFrame(
                {
                    "contrast": contrast,
                    "gene": adata.var_names,
                    "logFC": lfc,
                    "score": lfc,
                    "pval": pval,
                    "padj": np.minimum(pval * 5, 1),
                }
            )
        )
    adata.uns["differential_expression"] = {
        "params": {"method": "wilcoxon"},
        "table": pd.concat(rows, ignore_index=True),
    }
    return adata


COLLECTION = collection(
    "c",
    [
        gene_set("top", [f"g{i}" for i in range(8)]),
        gene_set("bottom", [f"g{i}" for i in range(52, 60)]),
        gene_set("mid", [f"g{i}" for i in range(26, 34)]),
    ],
)
STEP = "Enrichment"


@pytest.mark.parametrize(
    "params",
    [
        {"collections": [COLLECTION]},
        {
            "collections": [COLLECTION],
            "alternative": "two-sided",
            "contrasts": ["B_vs_A"],
        },
        {"collections": [COLLECTION], "method": "gsea", "nperm": 200, "min_size": 5},
    ],
    ids=["ora", "ora-two-sided", "gsea"],
)
def test_step_history_code_replay_and_results(params):
    session = Session(step_adata(), workflow="")
    entry = session.run(STEP, params)
    assert entry["status"] == "success", entry
    key = entry["params"]["key_added"]
    assert key == "enrichment"
    table = session.adata.uns[key]["table"]
    assert len(table) and set(table["method"]) == {params.get("method", "ora")}
    assert json.loads(json.dumps(session.history()[-1])) == session.history()[-1]

    records = _results.read(session.adata)
    record = next(r for r in records if r["step"] == STEP)
    assert record["kind"] == "table"
    assert record["location"] == {"uns": key, "table": "table"}
    views = session.result_views()
    assert any(STEP in json.dumps(v) for v in views) or views

    code = session.to_code()
    assert f"sclab.tools.enrichment.{params.get('method', 'ora')}(" in code
    namespace = {"input_adata": step_adata()}
    exec(code.replace(LOAD_PLACEHOLDER, "adata = input_adata"), namespace)
    pd.testing.assert_frame_equal(namespace["adata"].uns[key]["table"], table)

    target = Session(step_adata(), workflow="")
    (new,) = target.replay(session.history())
    assert new["params"] == entry["params"]
    pd.testing.assert_frame_equal(target.adata.uns[key]["table"], table)

    again = session.run(STEP, params)  # a second run: a new key
    assert again["params"]["key_added"] == "enrichment_2"
    assert {
        r["location"]["uns"] for r in _results.read(session.adata) if r["step"] == STEP
    } == {
        "enrichment",
        "enrichment_2",
    }


def test_step_defaults_follow_the_method_and_refusals(tmp_path):
    session = Session(step_adata(), workflow="")
    state = session.panel_state(STEP)
    assert state["reason"] == "Choose the gene-set collections to test"
    values = {k: p["value"] for k, p in state["params"].items()}
    assert (values["min_size"], values["max_size"], values["de_key"]) == (
        3,
        0,
        "differential_expression",
    )
    state = session.panel_state(STEP, {"method": "gsea"})
    values = {k: p["value"] for k, p in state["params"].items()}
    assert (values["min_size"], values["max_size"]) == (15, 500)
    assert (
        state["params"]["nperm"]["visible"] and not state["params"]["padj"]["visible"]
    )

    bare = Session(make_adata(), workflow="")
    reason = bare.panel_state(STEP, {"collections": [COLLECTION]})["reason"]
    assert reason == "Run Differential Expression first"
    reason = session.panel_state(
        STEP, {"collections": [COLLECTION], "ontology_path": "no.obo"}
    )["reason"]
    assert reason == "Ontology 'no.obo' not found"

    (tmp_path / "go.obo").write_text(OBO)
    entry = session.run(
        STEP, {"collections": [COLLECTION], "ontology_path": str(tmp_path / "go.obo")}
    )
    assert entry["status"] == "success"
    assert entry["params"]["ontology_sha256"]
    assert (
        session.adata.uns["enrichment"]["params"]["ontology"] == "releases/2026-02-02"
    )
    assert "ontology=" in session.to_code()


LISTS = {"one": {"L1": ["g0", "g1", "g2", "g3", "g30"]}}
LISTS["two"] = {**LISTS["one"], "L2": ["g53", "g54", "g55", "g27"]}


@pytest.mark.parametrize("background", ["annotated", "all"])
@pytest.mark.parametrize("gene_lists", LISTS.values(), ids=LISTS)
def test_step_gene_lists_history_and_code_replay(gene_lists, background):
    adata = step_adata()
    del adata.uns["differential_expression"]  # none is needed
    session = Session(adata.copy(), workflow="")
    params = {"collections": [COLLECTION], "gene_lists": gene_lists}
    if background != "annotated":  # the default
        params["background"] = background
    state = session.panel_state(STEP, params)
    assert state["reason"] is None and state["estimate"]["seconds_hint"] > 0
    assert not state["params"]["padj"]["visible"]

    entry = session.run(STEP, params)
    assert entry["status"] == "success", entry
    assert entry["params"]["gene_lists"] == gene_lists
    assert entry["params"]["background"] == background
    table = session.adata.uns["enrichment"]["table"]
    assert set(table["list"]) == set(gene_lists)
    assert session.adata.uns["enrichment"]["params"]["background"] == background
    expected = enrichment.ora(
        adata.copy(), COLLECTION, gene_lists=gene_lists, background=background
    )
    assert table["N"].tolist() == expected["N"].tolist()
    assert table["p"].tolist() == expected["p"].tolist()

    code = session.to_code()
    assert "sclab.tools.enrichment.ora(" in code and "gene_lists={" in code
    assert f'background="{background}"' in code and "de_key" not in code
    namespace = {"input_adata": adata.copy()}
    exec(code.replace(LOAD_PLACEHOLDER, "adata = input_adata"), namespace)
    pd.testing.assert_frame_equal(namespace["adata"].uns["enrichment"]["table"], table)

    target = Session(adata.copy(), workflow="")
    (new,) = target.replay(session.history())
    assert new["params"] == entry["params"]
    pd.testing.assert_frame_equal(target.adata.uns["enrichment"]["table"], table)


def test_step_gene_lists_background_genes_and_refusals():
    session = Session(step_adata(), workflow="")
    params = {"collections": [COLLECTION], "gene_lists": LISTS["one"]}
    for bad, word in [
        ({"method": "gsea"}, "ORA only"),
        ({"method": "ora", "gene_lists": {}}, "Gene lists must be"),
        ({"gene_lists": {"L": []}}, "Gene lists must be"),
        ({"background": "genome"}, "Background must be"),
    ]:
        assert word in session.panel_state(STEP, {**params, **bad})["reason"]
    with pytest.raises(ValueError, match="ORA only"):
        session.run(STEP, {**params, "method": "gsea"})

    genes = [f"g{i}" for i in range(40)]
    entry = session.run(STEP, {**params, "method": "ora", "background": genes})
    assert entry["status"] == "success", entry
    assert set(session.adata.uns["enrichment"]["table"]["N"]) == {40}


def test_enrichment_tables_are_not_listed_as_de_results():
    from sclab.examples.processor_steps._differential_expression import is_de_result

    adata = de_adata()
    enrichment.ora(
        adata, collection("c", [gene_set("S1", ["g0", "g1", "g2"])]), direction="up"
    )
    assert is_de_result(adata.uns["differential_expression"])
    assert not is_de_result(adata.uns["enrichment"])
