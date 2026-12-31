# Gene Sets

`sclab.gene_sets` holds gene sets as plain JSON. A set is either a list
that you paste or GO terms read from an ontology (`go.obo`) and an
annotation file (GAF). The **Gene Set Scores** step scores sets per cell,
as QC metrics.

## Sets and collections

A set:

```json
{"id": "ribo", "name": "Ribosomal proteins", "kind": "qc",
 "component": null, "genes": ["RPL3", "RPS6"], "source": {"kind": "custom"}}
```

- `kind`: `"qc"`, a set to score per cell, or `"enrichment"`, a set to test.
- `component`: the genome (or extra) of a reference that the genes belong
  to, or null.
- `source`: `{"kind": "custom"}`, or for a GO set
  `{"kind": "gaf", "gaf": "<file name>", "go_release": "releases/2026-05-19",
  "namespace": "BP", "term": "GO:0006412"}`.

A collection is `{"id", "name", "component"?, "source", "sets": [...]}`.
`validate(obj)` raises `ValueError` for a malformed set or collection, and
`to_json(obj)` validates and returns JSON text. Ids may contain `:`.

```python
from sclab import gene_sets

genes = gene_sets.parse_gene_list("RPL3, RPS6; RPL4  # ribosomal")
gene_sets.match(genes, adata.var_names)
# {"matched": [...names in adata.var_names...], "unmatched": [...]}
```

`parse_gene_list` splits on whitespace, commas, semicolons and newlines,
drops `#` comments and repeats. `match` strips version suffixes on both
sides (`ENSG00000141510.5` matches `ENSG00000141510`), as Attach Gene Info
does.

### Matching on gene_id

Data from a combined reference has prefixed gene names (`Pf_PF3D7_0100100`,
`GRCh38_ENSG…`), so sets listing plain ids would not match them; data from
sclab-reads may have symbols as `var_names` and Ensembl ids in
`var["gene_id"]`. The steps that take gene lists have a **Match on** param
(`gene_key`): `var_names (index)` (None) or a text or categorical `var`
column. By default each run picks, from `var["gene_id"]`, the first name
column (`gene_name`, `symbol`, `gene_symbols`, `Name`, `feature_name`) and
`var_names`, the one that most of its listed genes match (versions
stripped). A tie goes to `gene_id` when `var["gene_id"]` and
`var["gene_genome"]` came with the file (sclab-reads) or from
[`split_genomes`](gene-annotation.md), otherwise to `var_names`. So a symbol
list matches symbol `var_names`, a list of ids matches `var["gene_id"]`,
and a prefixed list (`GRCh38_CD3E`) still matches prefixed `var_names` after
a split. `gene_sets.match_key(adata, genes)` makes the same pick;
`gene_sets.match_key(adata)` (no genes) gives the tie rule alone (`"gene_id"`
or None, as Attach Gene Info's `key` default).

```python
key = gene_sets.match_key(adata, ["PF3D7_0100100"])  # "gene_id" after split_genomes
ids = adata.var[key] if key else None
gene_sets.match(["PF3D7_0100100"], adata.var_names, ids)
# {"matched": ["Pf_PF3D7_0100100"], "unmatched": []}
```

- **Steps:** Gene Set Scores (its sets), Enrichment (its sets, gene lists
  and background list) and scType (its markers, ignoring case unless
  **Match gene case exactly**) record the column used as `gene_key` in the
  History (None for `var_names`), with `n_listed` (the distinct genes
  listed) and `n_matched` (those found). A replay uses the recorded
  column; on data where the counts differ it warns and goes on. An entry
  from before `gene_key` existed replays on `var_names`, as it ran. The
  generated code passes `key=` when it is a column.
- **No match:** when none of the listed genes match, Gene Set Scores and
  Enrichment say so after the run, naming the column used and the columns
  some of them do match; scType will not run, with the same message.
- **scType:** a marker matches `var_names` or the chosen column only:
  exactly, then with versions stripped (as `match`), then ignoring case,
  each where one gene does. With a column, a marker it lacks is dropped,
  not matched to `var_names`.
- **Library:** `gene_set_scores`, `sclab.tools.enrichment.ora` / `gsea`,
  `sclab.tools.pca.pc_enrichment` and
  `sclab.tools.labeling.sctype.classify_cells` take `key=` (a `var`
  column). The default, None, matches `var_names`. `match` and
  `schema.GeneSets.matched` take `ids=` (one value per var_name).
  `describe_markers` also takes `ids=`.
- **Outputs:** only the membership test changes. Score columns, enrichment
  tables (`genes`, `leading_edge`) and labels still use `var_names`.

## GO sets

```python
go = gene_sets.read_obo("go.obo")
annotations = gene_sets.read_gaf("ToxoDB-68_TgondiiME49_Curated_GO.gaf", ontology=go)
bp, mf, cc = gene_sets.go_collections(
    annotations, go, gaf_name="ToxoDB-68_TgondiiME49_Curated_GO.gaf"
)
```

Both readers take a path, bytes or an open file, plain or gzip.

The defaults are the GO method of the *T. gondii* GRN paper. The lab ran it
with GOATOOLS, and on its files sclab gives the same sets:

| Step | Default |
|------|---------|
| Gene id | GAF column 2 (DB Object ID), as written (`id_column=2`) |
| Qualifier `NOT` (column 4) | row dropped (`exclude_not=True`) |
| Evidence `ND` (column 7) | row dropped (`exclude_evidence=("ND",)`); IEA is kept |
| `alt_id` | mapped to its primary term |
| Obsolete term | mapped to its single `replaced_by` (one hop), otherwise dropped; `consider` is not followed |
| Namespace | the ontology's, not the GAF's aspect column |
| Propagation | along `is_a` and `part_of` only; `regulates` and `has_part` are not followed |
| Set size | at least 3 annotated genes (`min_size=3`), no maximum |
| Roots | the three namespace roots are removed |

Propagation runs on all three namespaces together and then splits by term,
so a function that is `part_of` a process gives its genes that process.
`min_size` counts the genes in the annotation file. An enrichment test
checks sizes against the dataset's genes later.

Each collection's `source.go_release` is the OBO's `data-version`. Record
the GAF and OBO releases when you report results.

## Gene Set Scores

The step (`gene_set_scores`, under Processing after QC) writes one obs
column per set: the percentage of the cell's counts in the set's genes,
computed as `pct_counts_mt`:

```
pct_counts_<id> = 100 * (counts in the set's genes) / (total counts)
```

It reads the counts layer by default, or the layer that you choose. A cell
without counts gets NaN.

- **Column names:** every character outside `[A-Za-z0-9_]` becomes `_`
  (`GO:0006412` gives `pct_counts_GO_0006412`, `builtin:ME49` gives
  `pct_counts_builtin_ME49`). A name that is already taken in the same
  run gets `_2`, `_3`, ...
- **Labels:** the column to id map is in the History entry (`columns`) and
  in `adata.uns["sclab"]["gene_set_scores"]` (JSON text).
- **Gene ids:** the sets' genes match `var_names` or a `var` column such
  as `gene_id` (**Match on**, see [Matching on
  gene_id](#matching-on-gene_id)); the History records `gene_key`.
- **Sets in the History:** `session.history()` and
  `sclab.read_step_history(adata)` give them in full. In the `.h5ad`, the
  stored history refers to them (`ref`, `id`, `name`, `kind`, `n`, `sha`) and
  `adata.uns["sclab"]["gene_sets"]` holds each set once.
- **Per genome:** with a `reference` and a `registry` (see
  [Genomes](genomes.md)), the step also writes one column per component
  genome and extra of the reference, for example % host and % parasite.
  `gene_tables` (`{component genome id: gene table}`) matches a
  component's genes by its annotation's table instead of its id patterns.
- **Gene tables in the History:** a table is recorded by reference, not
  inlined: `{"source": <path or URL or null>, "n": <rows>, "sha":
  "sha256:<hex>"}` (`sha`: `sclab.genomes.gene_table_sha`, see
  [Genomes](genomes.md)). `source` is the file given in
  `gene_table_sources` (`{component genome id: path or URL}`), else the
  `table` of the component's annotation in the registry, else null. The run
  itself uses the table you pass. Descriptions are not recorded.
- **Checking the source when it is recorded:** before it runs, the step
  reads the source with `sclab.genomes.read_gene_source` (a GTF / GFF3 or a
  TSV / CSV table) and compares its `gene_table_sha` with the table you
  pass (`sclab.genomes.source_holds`). A file in `gene_table_sources` that
  does not hold that table, or cannot be read, raises `ValueError` naming
  the component, the source and both row counts and shas; nothing runs or
  is recorded. With `gene_table_source_mismatch="record_null"` (default
  `"raise"`) the step warns instead, records that table's `source` as null
  and runs. The annotation's
  `table` from the registry applies without being asked for, so when it
  does not hold the table the step warns, records `source` as null and
  runs. A table recorded without a source is not checked. A local file is
  read once while its path, modification time and size stay the same; a URL
  is downloaded each time.
- **Replay and code with gene tables:** a replay reads `source` again with
  `sclab.genomes.read_gene_source` and checks `sha`, and the generated code
  does the same before it calls `gene_set_scores`. A replay also accepts the
  sha sclab 0.5.0.dev97 and earlier recorded for a GTF / GFF3 whose ids it
  read with a prefix (`gene_id=gene:X1`), and the sha sclab 0.5.0.dev98
  recorded for a TSV / CSV with a column only later versions read (such as
  `Gene name` or `GENE_ID`), and then runs with today's table; the
  generated code accepts only today's sha. A replay refuses, before it
  applies any step, when the source is null, when it cannot be read, or
  when its sha differs under every reading: "… at '<source>' does not
  match the recorded table: it has M rows, sha …. The file changed, or
  this sclab version reads it differently (recorded with sclab
  <version>)", the version left out when the History entry does not
  record it (the generated code's message never has it). It never falls
  back to the id patterns. A table
  recorded without a source must be supplied again: run the step with the
  table, and with its file in `gene_table_sources` so that it is recorded.
- **Recomputing:** running the step again overwrites the same columns.
- **Filtering:** the columns are ordinary obs columns, so the Keep / Drop
  filters can use them.

```python
from sclab.preprocess import gene_set_scores

gene_set_scores(adata, [ribo_set], layer="counts")
```

## References

- Ashburner, M., et al. (2000). Gene Ontology: tool for the unification of
  biology. *Nature Genetics*, 25(1), 25–29.
  https://doi.org/10.1038/75556
- The Gene Ontology Consortium (2023). The Gene Ontology knowledgebase in
  2023. *Genetics*, 224(1), iyad031.
  https://doi.org/10.1093/genetics/iyad031
- Klopfenstein, D. V., et al. (2018). GOATOOLS: A Python library for Gene
  Ontology analyses. *Scientific Reports*, 8, 10872.
  https://doi.org/10.1038/s41598-018-28948-z
