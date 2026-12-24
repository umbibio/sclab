# Enrichment

`sclab.tools.enrichment` tests gene lists against gene-set collections
(see [Gene Sets](gene-sets.md)). It offers two methods:

- **ORA** (`ora`): over-representation of a gene list in each set, with
  Fisher's exact test.
- **GSEA** (`gsea`): preranked gene set enrichment analysis of a DE result.

Both write one long table to `adata.uns[key_added]` as
`{"params", "table"}`, the same way [differential expression](differential-expression.md)
stores its tables. The **Enrichment** step (Analysis, after Differential
Expression) runs either method on a DE result, or ORA on gene lists. The step records the run in
the History, adds it to the generated code and lists the table in the
results registry.

```python
from sclab import gene_sets
from sclab.tools import enrichment

go = gene_sets.read_obo("go.obo")
annotations = gene_sets.read_gaf("ToxoDB-68_TgondiiME49_Curated_GO.gaf", ontology=go)
collections = gene_sets.go_collections(annotations, go)  # BP, MF, CC

ora = enrichment.ora(adata, collections, de_key="differential_expression", ontology=go)
gsea = enrichment.gsea(adata, collections, de_key="differential_expression", seed=0)
```

Genes are matched to `adata.var_names` as `gene_sets.match` does, with
version suffixes stripped on both sides.

## ORA

### Gene lists

- **From a DE result** (`de_key`, `contrasts`): a gene is in a contrast's
  list when `padj <= padj` (default 0.05) and `|logFC| >= logfc` (default
  1). With `direction="both"` (the default), the up genes (`logFC > 0`) and
  the down genes (`logFC < 0`) are two separate lists. `"up"` or `"down"`
  tests only one of them.
- **Explicit lists** (`gene_lists={"name": [genes]}`): for example a
  cluster's markers or members.

### Background

The background is the set of genes that a list is tested within. A list's
genes outside its background are not counted.

| Lists | Background |
|-------|------------|
| DE result | the genes that the contrast's DE tested (the rows of its table) and that are annotated |
| Explicit, `background="annotated"` (default) | the dataset's genes that are annotated |
| Explicit, `background="all"` | all of the dataset's genes |
| Explicit, `background=[genes]` | the genes given |

A gene is *annotated* when it is in at least one set of the collections
passed to the call. With the three GO collections (BP, MF, CC), these are the
genes with any GO annotation. The rule used is recorded as
`params["background"]` (`"de_tested_annotated"`, `"annotated"`, `"all"` or
`"list"`).

### Set sizes and the test

Each set is restricted to the background first. `K` is the number of the
set's genes in the background, and `N` is the background size. A set is
tested when `min_size <= K` (default 3) and, if `max_size` is given,
`K <= max_size` (default: no maximum). Sets with no list gene (`k = 0`)
are still tested.

- `alternative="greater"` (default): one-sided enrichment,
  `p = hypergeom.sf(k - 1, N, K, n)`.
- `alternative="two-sided"`: two-sided Fisher's exact test, the same
  p-values as `scipy.stats.fisher_exact`. `effect` is `"enriched"` when
  `k / n > K / N`, and `"depleted"` otherwise.

### Multiple testing and the leaf flag

- `q`: Benjamini-Hochberg (BH) correction within each list and collection.
  For DE lists, the up and down lists of a contrast are separate lists.
- `q_global`: BH correction over all of the call's tests with the same
  `effect`. All lists, directions and collections are pooled.
- `significant`: `q_global < alpha` (default 0.05).
- `leaf`: needs `ontology=` (an `Ontology` or an OBO file). A significant GO
  set is a leaf when no other significant set in the same list (and
  effect) is one of its descendants, along `is_a` and `part_of` and across
  namespaces. `leaf` is NA without an ontology and for sets that are not GO
  terms.

Nothing is removed from the table. Filter on `significant` and `leaf`.

### Which defaults are whose

The background rule, the set filter (at least 3 genes within the background,
no maximum), `q`, `q_global` with its 0.05 threshold and the leaf flag are
the GO method of the *T. gondii* GRN paper. The lab ran that method with
GOATOOLS. The lab ran the two-sided test. The one-sided default and the DE
cut-offs (`padj <= 0.05`, `|logFC| >= 1`) are this package's choices.

On a synthetic study, the two-sided p-values, `q` and the enriched or
depleted flag match GOATOOLS' `GOEnrichmentStudy` (with
`pvalcalc="fisher_scipy_stats"` and `fdr_bh`).

## GSEA

For each contrast, the genes that its DE tested are ranked by `rank_by`:

- `"signed_p"` (default): `sign(logFC) × −log10(pval)`. The p-value is
  clipped at the smallest positive normal float.
- `"logFC"`.
- `"score"`: the DE method's test statistic. edgeR's F statistic has no
  sign, so it is refused.

Ties are broken by `logFC` (larger `|logFC|` further out), then by the
table's order. A gene with a missing metric is not ranked.

- **ES**: the enrichment score of each set. It is the weighted
  Kolmogorov–Smirnov running sum of Subramanian et al. (2005), with
  weight p = 1.
- **Significance**: computed from `nperm` (default 10000) random gene sets
  of the same size, as in fgsea's simple mode (Korotkevich et al.).
- **NES**: `ES` divided by the mean random ES of the same sign.
- **p**: `(count + 1) / (n + 1)` on the side of ES's sign.
- **q** and **q_global**: as for ORA, with `effect` being the sign of ES
  (`"positive"` / `"negative"`).
- **Seed**: `seed` (default 0) is recorded in the params. Each contrast
  draws from its own random stream, so its result does not depend on the
  other contrasts in the run.
- **leading_edge**: the set's genes at or before the running sum's peak,
  counted from the end that ES points to.

Sets are tested when their size within the ranking is between `min_size`
and `max_size`. The defaults, 15 and 500, are fgsea's.

## The table

The table has one row per list and set. The columns are the same for both
methods (`enrichment.COLUMNS`):

| Column | ORA | GSEA |
|--------|-----|------|
| `method` | `"ora"` | `"gsea"` |
| `list` | contrast or list name (`"<identity>: <contrast>"` with a cell identity) | contrast |
| `direction` | `"up"` / `"down"` for DE lists, else NA | NA |
| `effect` | two-sided: `"enriched"` / `"depleted"`; one-sided: NA | `"positive"` / `"negative"` |
| `collection`, `set_id`, `set_name` | the set | the set |
| `k`, `n`, `K`, `N` | hits in set, list size, set size, background size (all within the background) | `N`: ranked genes; the rest NA |
| `size` | NA | set size in the ranking |
| `odds_ratio` | as `fisher_exact` | NA |
| `ES`, `NES` | NA | scores |
| `p`, `q`, `q_global`, `significant`, `leaf` | as above | as above |
| `genes` | the overlap (a list) | NA |
| `leading_edge` | NA | the leading edge (a list) |
| `rank_metric` | NA | `rank_by` |

The returned DataFrame holds `genes` and `leading_edge` as lists. The copy
stored in `adata.uns[key_added]["table"]` joins them with `;` (an empty string
when missing), because h5ad cannot store list columns. To split them back:

```python
table = adata.uns["enrichment"]["table"].copy()
for column in ("genes", "leading_edge"):
    table[column] = table[column].map(lambda v: v.split(";") if v else [])
```

`params` records the method, the arguments, the
background rule, the collections (`{id: {name, n_sets, go_release, gaf}}`),
the ontology's `data-version`, `seed` and `nperm` (GSEA) and the package
versions.

## The Enrichment step

| Param | Default | Notes |
|-------|---------|-------|
| `method` | `"ora"` | `"ora"` or `"gsea"` |
| `collections` | — | a list of collections (set by the app or `Session.run`) |
| `gene_lists` | none | `{name: [genes]}`: ORA of these lists (see below) |
| `background` | `"annotated"` | gene lists only: `"annotated"`, `"all"` or a list of genes |
| `de_key` | the latest DE result | |
| `contrasts` | all | |
| `direction`, `padj`, `logfc`, `alternative` | `"both"`, 0.05, 1, `"greater"` | ORA |
| `rank_by`, `nperm`, `seed` | `"signed_p"`, 10000, 0 | GSEA |
| `min_size`, `max_size` | 3 / 0 (ORA), 15 / 500 (GSEA) | 0: no maximum |
| `alpha` | 0.05 | `q_global` threshold |
| `ontology_path` | none | an OBO file, for `leaf` |
| `name` | `""` | the table goes to `uns["enrichment[_<name>]"]`, numbered when taken |

### Gene lists in the step

With `gene_lists`, the step runs `ora(gene_lists=..., background=...)` and
ignores `de_key`, `contrasts`, `direction`, `padj` and `logfc`; no DE result
is needed. The `list` column holds each list's name, and `background` is one
of the [options above](#background). Gene lists are ORA only:
`method="gsea"` with `gene_lists` is refused.

```python
from sclab.session import Session

session = Session(adata)
session.run(
    "Enrichment",
    {
        "collections": collections,
        "gene_lists": {"cluster 1": ["TGME49_200010", "TGME49_200320"]},
        "background": "all",
    },
)
```

Before a run, `session.estimate("Enrichment", params)` gives a rough expected
time and memory.

## References

- Subramanian, A., et al. (2005). Gene set enrichment analysis: A
  knowledge-based approach for interpreting genome-wide expression
  profiles. *PNAS*, 102(43), 15545–15550.
  https://doi.org/10.1073/pnas.0506580102
- Korotkevich, G., et al. (2016). Fast gene set enrichment analysis.
  *bioRxiv*. https://doi.org/10.1101/060012
- Klopfenstein, D. V., et al. (2018). GOATOOLS: A Python library for Gene
  Ontology analyses. *Scientific Reports*, 8, 10872.
  https://doi.org/10.1038/s41598-018-28948-z
- Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery
  rate: a practical and powerful approach to multiple testing. *J. R.
  Stat. Soc. B*, 57(1), 289–300.
