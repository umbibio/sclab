"""Run by smoke.mjs inside Pyodide, after sclab and its dependencies are installed.

Builds a headless Session (QC) and the dashboard without scanpy, and runs the
steps that work natively (QC through Neighbors, also with Group by batch, Cluster
and UMAP), pseudobulk limma, edgeR (edgepython without numba) and DESeq2
(pydeseq2, skipped if micropip cannot install it), scrublet
(installed without its annoy, umap-learn and numba dependencies), scDblFinder
(pyscdblfinder), reference libraries (sclab.genomes), GO gene sets and per-cell
gene set scores, ORA and GSEA, and
read_adata/write_web_zarr/gene_values from paths and URLs served by smoke.mjs.
Any failed assertion fails the smoke test.
"""

import os
import sys
import time
from importlib.util import find_spec

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

import sclab
import sclab.tools.cluster
from sclab import SCLabDashboard, _compat
from sclab._io import gene_values, read_adata, write_web_zarr
from sclab.tools.differential_expression import _edgepython_kernels, _pseudobulk_pylimma


def ok(label, value=""):
    print(f"[OK] {label} {value}".rstrip())


assert sys.platform == "emscripten" and _compat.IS_WASM
assert find_spec("scanpy") is None, "the smoke test is meant to run without scanpy"
ok("import sclab", sclab.__version__)
sclab.optional_dependencies()

rng = np.random.default_rng(0)
n_obs, n_vars = 400, 200
obs = pd.DataFrame(
    {
        "batch": pd.Categorical(rng.choice(["b1", "b2"], n_obs)),
        "grp": pd.Categorical(rng.choice(["A", "B"], n_obs)),
    },
    index=[f"c{i}" for i in range(n_obs)],
)
X = sp.csr_matrix(rng.poisson(1.0, (n_obs, n_vars)).astype(np.float32))
adata = ad.AnnData(X, obs=obs, var=pd.DataFrame(index=[f"g{i}" for i in range(n_vars)]))
adata.layers["counts"] = adata.X.copy()
adata.obsm["X_pca"] = rng.normal(size=(n_obs, 20))

session = sclab.session.Session(adata.copy(), batch_key="batch")
assert session.run("QC", {"min_genes": 1})["status"] == "success", session.history()
assert "# QC" in session.to_code()
ok("headless Session QC", f"({session.adata.n_obs} cells)")

d = SCLabDashboard(adata, counts_layer="counts", batch_key="batch")
steps = d.processor.steps
assert steps["UMAP"]._reason == "Run the Neighbors step first"  # sclab's port
assert steps["QC"]._reason is steps["Preprocess"]._reason is None  # sclab's port
assert "Doublet Detection" in steps
assert d.background_checkbox.disabled and not d.background_checkbox.value
flavors = steps["Integration"].variable_controls["flavor"].options
assert flavors[-1] == "scanorama", flavors  # shown, but cannot run
ok("dashboard built", f"({len(steps)} steps)")


def run(name, **params):
    n_exc = len(d.broker.exceptions_log)
    t0 = time.perf_counter()
    steps[name].run(**params)
    assert d.broker.exceptions_log[n_exc:] == [], d.broker.exceptions_log[n_exc:]
    assert steps[name].run_button.button_style == "success", steps[name].status.value
    return f"({time.perf_counter() - t0:.2f} s)"


ok("QC", run("QC"))
c = steps["Preprocess"].variable_controls
c["hvg_methods"].value = ("seurat", "seurat_v3")
c["hvg_combine"].value = "union"
elapsed = run("Preprocess")
var = d.dataset.adata.var
hvg = var["highly_variable_seurat"] | var["highly_variable_seurat_v3"]
assert (var["highly_variable"] == hvg).all() and hvg.any()
ok("Preprocess seurat | seurat_v3", elapsed)
elapsed = run("PCA", n_comps=10, mask_var="highly_variable")
assert d.dataset.adata.obsm["X_pca"].shape == (d.dataset.adata.n_obs, 10)
ok("PCA", elapsed)
assert find_spec("bbknn") is None
neighbors_kw = dict(use_rep="X_pca", dims=(1, 10), n_neighbors=5, group_by_batch=True)
assert "sclab (port of bbknn" in steps["Neighbors"].tool(neighbors_kw)
elapsed = run("Neighbors", **neighbors_kw)
params = d.dataset.adata.uns["neighbors"]["params"]
assert params["n_neighbors"] == 10 and params["bbknn"]["batch_key"] == "batch"
assert d.dataset.adata.obsp["connectivities"].nnz > 0
ok("Neighbors Group by batch (sclab's port of bbknn)", elapsed)
neighbors_kw = dict(use_rep="X_pca", dims=(1, 10), n_neighbors=15, group_by_batch=False)
elapsed = run("Neighbors", **neighbors_kw)
assert d.dataset.adata.obsp["connectivities"].nnz > 0
ok("Neighbors", elapsed)
elapsed = run("Cluster", resolution=1.0)
assert d.dataset.adata.obs["leiden"].nunique() > 0
ok("Cluster", elapsed)
backends = [e["params"]["backend"] for e in d.processor.step_history]
assert backends == ["native"] * 6, backends
assert d.generate_code().count('backend="native"') == 6
ok("history and code: backend native")

# timings of the native neighbors, Leiden and bbknn on 10k cells (30 dims)
big = ad.AnnData(np.zeros((10_000, 1), np.float32))
centers = rng.normal(0, 3, (15, 30))
big.obsm["X_pca"] = (
    centers[rng.integers(0, 15, big.n_obs)] + rng.normal(size=(big.n_obs, 30))
).astype(np.float32)
t0 = time.perf_counter()
sclab.preprocess.neighbors(big, dims=(1, 30), n_neighbors=20)
t1 = time.perf_counter()
sclab.tools.cluster.leiden(big)
t2 = time.perf_counter()
n_clusters = big.obs["leiden"].nunique()
ok(
    "10k cells: neighbors, leiden",
    f"({t1 - t0:.2f} s, {t2 - t1:.2f} s; {n_clusters} clusters)",
)
big.obs["batch"] = pd.Categorical(rng.choice(["b1", "b2", "b3"], big.n_obs))
t0 = time.perf_counter()
sclab.preprocess.neighbors(big, dims=(1, 30), n_neighbors=20, batch_key="batch")
assert big.uns["neighbors"]["params"]["bbknn"]["computation"] == "brute"
ok("10k cells, 3 batches: bbknn port", f"({time.perf_counter() - t0:.2f} s)")


elapsed = run("UMAP", n_components=2)
xy = d.dataset.adata.obsm["X_2Dumap"]
assert xy.shape == (d.dataset.adata.n_obs, 2) and np.isfinite(xy).all()
assert d.processor.step_history[-1]["params"]["backend"] == "native"
assert d.generate_code().count('backend="native"') == 7
ok("UMAP (sclab's port of umap-learn)", elapsed)


integration = dict(group_by="batch", reference_batch=None, max_iters=10)
run("Integration", use_rep=None, flavor="cca", **integration)
assert "X_cca" in d.dataset.adata.obsm
ok("Integration cca")
run("Integration", use_rep="X_pca", flavor="harmony", **integration)
assert "X_pca_harmony" in d.dataset.adata.obsm
ok("Integration harmony")
for flavor in ("rpca", "cca_anchors"):  # sclab's port of Seurat's anchors
    run("Integration", use_rep="X_pca", flavor=flavor, **integration)
    Z = d.dataset.adata.obsm[f"X_pca_{flavor}"]
    assert Z.shape == d.dataset.adata.obsm["X_pca"].shape and np.isfinite(Z).all()
    ok(f"Integration {flavor}")

c = steps["Gene Expression"].variable_controls
c["layer"].value = "counts"
c["gene_input"].value = c["gene_input"].options[0]
run("Gene Expression")
assert d.plotter.state["source"] == "gene"
ok("Gene Expression")

pc = d.plotter.controls  # categorical axes: violins (KDE in Python) and bars
pc.data_key.value = "metadata"
pc.n_dimensions.value = "2D"
pc.selected_axes.children[0].value = "grp"
pc.color.value = "batch"
assert {t.type for t in d.plotter.g.data} == {"scatter", "box"}
pc.selected_axes.children[1].value = "batch"
assert {t.type for t in d.plotter.g.data} == {"bar"}
assert not d.broker.exceptions_log
ok("categorical plot axes")

steps["Integration"].variable_controls["flavor"].value = "scanorama"
assert "not available under Pyodide" in steps["Integration"]._reason
ok("Integration scanorama disabled", f"({steps['Integration']._reason})")

# scrublet installed with deps=False: no annoy, umap-learn or numba; exact neighbors
assert not any(find_spec(m) for m in ("annoy", "umap", "numba"))
# more genes than above: scrublet keeps the top 15% variable genes for 30 PCs
X2 = sp.csr_matrix(rng.negative_binomial(2, 0.5, (n_obs, 1000)).astype(np.float32))
d2 = SCLabDashboard(ad.AnnData(X2, layers={"counts": X2.copy()}), counts_layer="counts")
doublets = d2.processor.steps["Doublet Detection"]
assert doublets.variable_controls["flavor"].options == ("scrublet", "scDblFinder", "doubletdetection")
assert doublets.variable_controls["backend"].value == "python"  # no R here
scores = []
for _ in range(2):
    t0 = time.perf_counter()
    doublets.run(flavor="scrublet")
    assert d2.broker.exceptions_log == [], d2.broker.exceptions_log
    assert doublets.run_button.button_style == "success", doublets.status.value
    scores.append(d2.dataset.adata.obs["scrublet_score"].to_numpy())
    elapsed = f"({time.perf_counter() - t0:.2f} s)"
assert (scores[0] == scores[1]).all() and ((0 <= scores[0]) & (scores[0] <= 1)).all()
assert sp.issparse(d2.dataset.adata.layers["counts"])
ok("Doublet Detection scrublet (exact neighbors, reproducible)", elapsed)

# combine the calls, then drop the doublets through the Keep/Drop filter (pure pandas)
adata2 = d2.dataset.adata
adata2.obs.iloc[:5, adata2.obs.columns.get_loc("scrublet_label")] = "doublet"  # >= 1
combine = d2.processor.steps["Combine Doublet Calls"]
assert combine.variable_controls["methods"].value == ("scrublet",)
combine.run(rule="majority", methods=("scrublet",))
assert combine.run_button.button_style == "success", combine.status.value
n_doublets = int((adata2.obs["doublet_label"] == "doublet").sum())
assert n_doublets >= 5 and not combine.drop_button.disabled
n_cells = adata2.n_obs
combine.drop_button.click()
assert d2.broker.exceptions_log == [], d2.broker.exceptions_log
adata2 = d2.dataset.adata
assert adata2.n_obs == n_cells - n_doublets
assert (adata2.obs["doublet_label"] == "singlet").all()
assert d2.processor.step_history[-1]["step"] == "filter_rows"
assert 'adata.obs["doublet_label"].isin(["doublet"])' in d2.generate_code()
ok("Combine Doublet Calls + Drop doublets", f"({n_doublets} cells dropped)")

# scDblFinder, Python backend (pyscdblfinder + Pyodide's xgboost), on the cells left
adata2.obs["leiden"] = pd.Categorical(rng.choice(["0", "1", "2"], adata2.n_obs))
t0 = time.perf_counter()
doublets.run(flavor="scDblFinder")
assert d2.broker.exceptions_log == [], d2.broker.exceptions_log
assert doublets.run_button.button_style == "success", doublets.status.value
obs2 = d2.dataset.adata.obs
assert set(obs2["scDblFinder_label"].unique()) <= {"singlet", "doublet"}
assert ((0 <= obs2["scDblFinder_score"]) & (obs2["scDblFinder_score"] <= 1)).all()
ok("Doublet Detection scDblFinder (pyscdblfinder)", f"({time.perf_counter() - t0:.2f} s)")

de_kw = dict(reference_group="A", layer="counts", replicas_per_group=3, random_state=0)
assert find_spec("edgepython") is not None and find_spec("numba") is None
table = sclab.tools.de(adata.copy(), "grp", method="pseudobulk_limma", **de_kw)
assert {"gene", "logFC", "pval", "padj"} <= set(table.columns), table.columns
ok(
    "sclab.tools.de pseudobulk_limma (edgepython filterByExpr, TMM)",
    f"({len(table)} rows)",
)

# sclab's own filterByExpr and TMM, used when edgepython is not installed
_pseudobulk_pylimma.edgepython_is_available = lambda: False
port = sclab.tools.de(adata.copy(), "grp", method="pseudobulk_limma", **de_kw)
_pseudobulk_pylimma.edgepython_is_available = lambda: True
pd.testing.assert_frame_equal(port, table)
ok("sclab.tools.de pseudobulk_limma (sclab filterByExpr, TMM)", "(same table)")

table = sclab.tools.de(adata.copy(), "grp", method="pseudobulk_edger", **de_kw)
assert {"gene", "logFC", "pval", "padj", "F"} <= set(table.columns), table.columns
assert len(table) > 0 and table["pval"].between(0, 1).all()
import edgepython.glm_kernels  # noqa: E402  (imported by sclab without numba)

assert edgepython.glm_kernels.fit_leven_mat is _edgepython_kernels.fit_leven_mat
ok(
    "sclab.tools.de pseudobulk_edger (edgepython, NumPy kernels)",
    f"({len(table)} rows)",
)

if find_spec("pydeseq2") is not None:  # skipped when micropip could not install it
    table = sclab.tools.de(adata.copy(), "grp", method="pseudobulk_deseq2", **de_kw)
    assert {"gene", "logFC", "pval", "padj", "baseMean", "lfcSE"} <= set(table.columns)
    assert len(table) > 0 and table["pval"].dropna().between(0, 1).all()
    ok("sclab.tools.de pseudobulk_deseq2 (pydeseq2)", f"({len(table)} rows)")
else:
    print("[SKIP] sclab.tools.de pseudobulk_deseq2: pydeseq2 not installed")

de = steps["Differential Expression"]
c = de.variable_controls
c["groupby"].value = "grp"
assert "scanpy" not in (de._reason or ""), de._reason  # sclab's port of it
c["method"].value = "pseudobulk_limma"
c["reference"].value = "A"
assert de._reason is None, de._reason
de.run_button.click()  # a background step: runs inline under wasm
assert not d.broker.jobs.busy
assert de.run_button.button_style == "success", de.status.value
table = d.dataset.adata.uns["differential_expression"]["table"]
assert set(table["contrast"]) == {"B_vs_A"} and len(table) > 0
ok("Differential Expression step pseudobulk_limma", f"({len(table)} rows)")

pd.DataFrame({"id": ["b1", "b2"], "site": ["s1", "s2"]}).to_csv("meta.csv", index=False)
c = steps["Attach Metadata"].variable_controls
c["path"].value = "meta.csv"
c["key"].value = "batch"
elapsed = run("Attach Metadata")
obs = d.dataset.adata.obs
assert (obs["site"].astype(str) == obs["batch"].astype(str).str.replace("b", "s")).all()
ok("Attach Metadata", elapsed)

# read_adata from a path and URLs (smoke.mjs serves the file system), write_web_zarr
base = os.environ["SCLAB_SMOKE_HTTP"]
os.makedirs("/srv", exist_ok=True)
web = ad.AnnData(
    sp.csr_matrix(rng.poisson(1.0, (300, 50)).astype(np.float32)),
    var=pd.DataFrame(index=[f"g{i}" for i in range(50)]),
)
write_web_zarr(web, "/srv/web.zarr")
web.write_h5ad("/srv/gz.h5ad", compression="gzip")
for src in ["/srv/web.zarr", f"{base}/srv/web.zarr", f"{base}/srv/gz.h5ad"]:
    t0 = time.perf_counter()
    back = read_adata(src)
    assert back.shape == web.shape and (back.X != web.X).nnz == 0, src
    ok(f"read_adata {src.removeprefix(base)}", f"({time.perf_counter() - t0:.2f} s)")
for src in ["/srv/web.zarr", f"{base}/srv/web.zarr"]:
    values = gene_values(src, "g3")
    assert np.array_equal(values, web.X[:, 3].toarray().ravel()), src
ok("gene_values from a path and a URL")

# max_barcodes on a raw 10x v3 h5 with int64 indptr/indices (np.intp is int32 here)
import h5py  # noqa: E402

m = sp.csc_matrix(rng.poisson(1.0, (6, 40)).astype(np.int32))  # genes x barcodes
with h5py.File("/srv/raw.h5", "w") as f:
    g = f.create_group("matrix")
    g["data"] = m.data
    g["indices"] = m.indices.astype(np.int64)
    g["indptr"] = m.indptr.astype(np.int64)
    g["shape"] = np.array(m.shape, dtype=np.int32)
    g["barcodes"] = np.array([f"BC{i}-1" for i in range(m.shape[1])], dtype="S")
    feat = g.create_group("features")
    feat["id"] = np.array([f"ENSG{i}" for i in range(6)], dtype="S")
    feat["name"] = np.array([f"G{i}" for i in range(6)], dtype="S")
    feat["feature_type"] = np.array(["Gene Expression"] * 6, dtype="S")
    feat["genome"] = np.array(["hg"] * 6, dtype="S")
top = read_adata("/srv/raw.h5", max_barcodes=10)
assert top.shape == (10, 6), top.shape
ok("read_adata(max_barcodes) on a raw 10x h5", f"{top.shape}")

# a prefixed 10x mtx folder (GEO style): scipy.io.mmread starts threads unless
# serial (mmwrite does too, so the file is written by hand)
import gzip  # noqa: E402

os.makedirs("/srv/mtx", exist_ok=True)
mtx = sp.coo_matrix(rng.poisson(1.0, (25, 40)).astype(np.int32))  # genes x barcodes
mtx.eliminate_zeros()
header = ["%%MatrixMarket matrix coordinate integer general", f"{mtx.shape[0]} {mtx.shape[1]} {mtx.nnz}"]
entries = [f"{r + 1} {c + 1} {v}" for r, c, v in zip(mtx.row, mtx.col, mtx.data)]
for name, lines in {
    "matrix.mtx": header + entries,
    "features.tsv": [f"ENSG{i}\tG{i}\tGene Expression" for i in range(25)],
    "barcodes.tsv": [f"BC{i}-1" for i in range(40)],
}.items():
    with gzip.open(f"/srv/mtx/GSM1_{name}.gz", "wt") as f:
        f.write("\n".join(lines) + "\n")
got = read_adata("/srv/mtx")
assert got.shape == (40, 25), got.shape
assert (got.X != mtx.T.tocsr()).nnz == 0
ok("read_adata of a prefixed 10x mtx folder", f"{got.shape}")

# dataset lineage: records on read, peek without the matrix, merge / split, PROV
import json  # noqa: E402

from sclab import lineage  # noqa: E402
from sclab.io import peek_sclab  # noqa: E402

record = lineage.read(got)
assert record["activity"]["type"] == "load" and record["sources"][0]["file_sha256"], record
assert lineage.validate(record) == [], lineage.validate(record)
back = read_adata(f"{base}/srv/web.zarr")  # a URL: no file hash, still signed
assert lineage.read(back)["sources"][0]["file_sha256"] is None
assert lineage.read(back)["content_signature"] == lineage.content_signature(web)
saved = read_adata("/srv/gz.h5ad")
write_web_zarr(saved, "/srv/lineage.zarr")
for src in ["/srv/lineage.zarr", f"{base}/srv/lineage.zarr"]:
    peek = peek_sclab(src)
    assert peek["lineage"] == lineage.read(saved) and peek["shape"] == saved.shape, src
ok("lineage on read, peek_sclab from a path and a URL")
first, second = read_adata("/srv/mtx"), read_adata("/srv/mtx")
for x in (first, second):
    x.layers["counts"] = x.X.copy()
merged = sclab.preprocess.merge_datasets({"A": first, "B": second})
parts = sclab.preprocess.split_by_input(merged)
assert [d["relation"] for d in lineage.read(parts["B"])["derived_from"]] == ["split_of", "processed"]
assert parts["A"].obs_names.tolist() == first.obs_names.tolist()
json.dumps(lineage.to_prov(parts["A"]))
ok("lineage merge, split_by_input, to_prov")

lognorm = adata.copy()
lognorm.X = lognorm.X.log1p()
for method in ["wilcoxon", "t-test", "logreg"]:
    t0 = time.perf_counter()
    table = sclab.tools.de(lognorm, "grp", method=method, reference_group="A")
    backend = lognorm.uns["differential_expression"]["params"]["backend"]
    assert backend.startswith("sclab port"), backend
    assert set(table["contrast"]) == {"B_vs_A"} and len(table) == n_vars
    elapsed = f"({time.perf_counter() - t0:.2f} s)"
    ok(f"sclab.tools.de {method} (port of rank_genes_groups)", elapsed)

# reference library, gene sets, per-cell scores and enrichment, on a tiny
# barnyard: 30 human genes, 30 parasite genes, one construct and one gene of none
construct = sclab.genomes.gtf_gene_ids(
    b'gfp\tx\texon\t1\t9\t.\t+\t.\tgene_id "GFP";\n'
    b'gfp\tx\texon\t20\t30\t.\t+\t.\tgene_id "GFP";\n'
)
assert construct == ["GFP"]
registry = sclab.genomes.load(
    {
        "references": [
            {
                "id": "hg38-me49",
                "name": "hg38 + ME49",
                "components": [
                    {"genome": "builtin:GRCh38"},
                    {"genome": "builtin:ME49"},
                ],
                "extras": [{"id": "gfp", "flag": "marker", "genes": construct}],
            }
        ]
    }
)
human = [f"ENSG{i:011d}" for i in range(30)]
parasite = [f"TGME49_{200000 + i}" for i in range(30)]
genes = [*human, *parasite, "GFP", "other"]
labels = sclab.genomes.assign_components(genes, "hg38-me49", registry)
assert labels.iloc[[0, 30, 60]].tolist() == ["builtin:GRCh38", "builtin:ME49", "gfp"]
summary = sclab.genomes.assign_summary(genes, "hg38-me49", registry)
assert [r["n_genes"] for r in summary] == [30, 30, 1, 1], summary
ok("sclab.genomes load references, gtf_gene_ids, assign_components, assign_summary")

# GO: root <- GO:0000001 <- GO:0000002 (parasite genes 0-9); GO:0000003 (human 0-9)
obo = "data-version: releases/test\n" + "".join(
    f"\n[Term]\nid: GO:{i}\nname: t{i}\nnamespace: biological_process\n"
    + (f"is_a: GO:{parent}\n" if parent else "")
    for i, parent in [
        ("0008150", None),
        ("0000001", "0008150"),
        ("0000002", "0000001"),
        ("0000003", "0008150"),
    ]
)
gaf = "!gaf-version: 2.2\n" + "".join(
    f"DB\t{gene}\t{gene}\t\t{term}\tREF\tIEA\n"
    for term, members in [("GO:0000002", parasite[:10]), ("GO:0000003", human[:10])]
    for gene in members
)
ontology = sclab.gene_sets.read_obo(obo.encode())
annotations = sclab.gene_sets.read_gaf(gaf.encode(), ontology=ontology)
bp, mf, cc = sclab.gene_sets.go_collections(annotations, ontology)
assert [s["id"] for s in bp["sets"]] == ["GO:0000001", "GO:0000002", "GO:0000003"]
assert bp["sets"][0]["genes"] == parasite[:10] and mf["sets"] == cc["sets"] == []
matched = sclab.gene_sets.match(["ENSG00000000001.5", "nope"], genes)
assert matched == {"matched": [human[1]], "unmatched": ["nope"]}, matched
ok("sclab.gene_sets read_obo, read_gaf, go_collections, match")

counts = sp.csr_matrix(np.ones((5, len(genes)), np.float32))
tiny = ad.AnnData(counts, var=pd.DataFrame(index=genes), layers={"counts": counts})
columns = sclab.preprocess.gene_set_scores(tiny, bp["sets"])
assert list(columns.values()) == ["GO:0000001", "GO:0000002", "GO:0000003"]
assert np.allclose(tiny.obs["pct_counts_GO_0000002"], 100 * 10 / 62)
ok("sclab.preprocess.gene_set_scores")
columns = sclab.preprocess.gene_set_scores(
    tiny, bp["sets"], reference="hg38-me49", registry=registry
)
assert list(columns.values())[3:] == ["builtin:GRCh38", "builtin:ME49", "gfp"]
assert np.allclose(tiny.obs["pct_counts_builtin_ME49"], 100 * 30 / 62)
assert np.allclose(tiny.obs["pct_counts_gfp"], 100 / 62)
ok("sclab.preprocess.gene_set_scores with a reference")

# parasite genes 0-9 up, human genes 0-9 down, the rest unchanged
lfc = np.zeros(len(genes))
lfc[30:40], lfc[:10] = 3.0, -3.0
pval = np.where(lfc != 0, 1e-6, 0.9)
tiny.uns["differential_expression"] = {
    "params": {"method": "pseudobulk_limma"},
    "table": pd.DataFrame(
        {"gene": genes, "contrast": "B_vs_A", "logFC": lfc, "pval": pval, "padj": pval}
    ),
}
table = sclab.tools.enrichment.ora(tiny, bp, ontology=ontology)
hits = table[table["significant"]]
assert set(zip(hits["direction"], hits["set_id"])) == {
    ("up", "GO:0000001"),
    ("up", "GO:0000002"),
    ("down", "GO:0000003"),
}, table
assert set(hits["set_id"][hits["leaf"]]) == {"GO:0000002", "GO:0000003"}, table
ok("sclab.tools.enrichment.ora", f"({len(table)} rows)")

t0 = time.perf_counter()
table = sclab.tools.enrichment.gsea(tiny, bp, min_size=3, nperm=200, ontology=ontology)
elapsed = time.perf_counter() - t0
assert table["set_id"].tolist() == ["GO:0000001", "GO:0000002", "GO:0000003"]
assert np.allclose(table["ES"], [1, 1, -1]) and (table["NES"] * table["ES"] > 0).all()
assert table["significant"].all(), table
assert tiny.uns["enrichment"]["params"]["method"] == "gsea"
ok("sclab.tools.enrichment.gsea (nperm=200)", f"({elapsed:.3f} s)")

print("SMOKE TEST PASSED")
