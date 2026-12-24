# Pyodide smoke test

Checks that sclab installs and works in [Pyodide](https://pyodide.org)
(JupyterLite, browser apps) without scanpy: it builds the sclab wheel, installs
it with micropip in Pyodide under node, builds `SCLabDashboard` on a small
synthetic AnnData and runs QC, Preprocess (two HVG methods, union), PCA,
Neighbors (also with Group by batch: sclab's port of bbknn), Cluster and UMAP
(sclab's native ports of the scanpy, bbknn and umap-learn functions; it also
times neighbors, Leiden and the bbknn port on 10,000 cells), CCA, Harmony and
Seurat anchor (rpca, cca_anchors) integration, Gene Expression, cell-level
differential expression (wilcoxon,
t-test, logreg: sclab's port of `scanpy.tl.rank_genes_groups`), pseudobulk
limma differential expression (function and dashboard step), Attach Metadata
(a per-batch .csv table), reference libraries and gene-to-component assignment
(`sclab.genomes`), GO gene sets from a small OBO and GAF, per-cell gene set
scores, ORA and GSEA (`sclab.tools.enrichment`), pseudobulk edgeR
(edgepython installed without numba), pseudobulk DESeq2 (pydeseq2; skipped
if micropip cannot install it), scrublet doublet detection (installed
without annoy, umap-learn and numba), scDblFinder doublet detection
(pyscdblfinder with Pyodide's own xgboost build), `read_adata` of a prefixed 10x mtx folder, and `read_adata` /
`write_web_zarr` / `gene_values` on a path and on URLs that smoke.mjs serves from
a local HTTP server (needs JSPI, on by default in recent node), and dataset
lineage (records on read, `peek_sclab` on a path and a URL, merge,
`split_by_input`, `to_prov`).

It is not part of the pytest run. It needs node, [uv](https://docs.astral.sh/uv/)
(to build the wheel) and network access to the Pyodide CDN (cdn.jsdelivr.net)
and PyPI (pypi.org, files.pythonhosted.org).

```bash
npm install --prefix "$TMPDIR/pyodide-smoke" pyodide@314.0.7  # the version tested
PYODIDE_JS="$TMPDIR/pyodide-smoke/node_modules/pyodide/pyodide.mjs" \
    node tests/pyodide/smoke.mjs
```

It prints `SMOKE TEST PASSED` and exits 0, or prints the error and exits 1.

Optional environment variables:

- `PYODIDE_CACHE`: a directory to keep downloaded Pyodide packages between runs.
- `SCLAB_WHEEL`: a prebuilt sclab wheel, instead of building one.
- `NODE_USE_ENV_PROXY=1`: behind an HTTP proxy, makes node use `HTTPS_PROXY`.
