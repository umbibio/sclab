# Gene Annotation

Count matrices often name genes by id (`ENSG00000141510`). A genome
annotation file (GTF or GFF3, as Ensembl, GENCODE, NCBI RefSeq or VEuPathDB
publish them) gives their symbols, biotypes and descriptions.

```python
from sclab.io import read_gene_annotation
from sclab.tools.annotate import attach_gene_info, guess_genomes

genes = read_gene_annotation("Homo_sapiens.GRCh38.115.gtf.gz")
genes.attrs  # {"genome-build": "GRCh38.p14", "genome-version": "GRCh38", ...}

summary = attach_gene_info(adata, genes)
# {"matched": 17812, "total": 18210, "on": "gene_id", ...}
```

The file is read line by line, keeping only the genes, so a 1.5 GB GTF needs
little memory. `attach_gene_info` adds `symbol`, `biotype` and `description`
(when the file has them) to `adata.var`. It matches the gene names (or a
`var` column, `key=`) to the file's ids or symbols, with or without version
suffixes (`.12`), whichever matches more genes. To name genes by symbol
instead, pass `use_symbols=True`: repeated symbols get `-1`, `-2`, ... and the
ids are kept in `var["gene_id"]`. Pass `inplace=False` to see the match
without changing the data.

Any attribute can be the id (`id_attr="locus_tag"`) or a column
(`fields=["gene_version"]`), for any feature type (`feature="mRNA"`);
`location=False` leaves out `seqid`, `start`, `end` and `strand`. The
reader's `genes.attrs["stats"]` says what the file holds:

```python
{"features": {"gene": 62700, "transcript": 252989, "exon": 1650000, ...},
 "rows": 62700,            # the rows kept (feature="gene")
 "filled": {"gene_id": 1.0, "gene_name": 0.73, ...},  # share of those rows
 "missing_ids": 0,
 "repeated_ids": 45}       # attach_gene_info uses the first row of each
```

To match another column of the table, pass `id_column=` (e.g. `"symbol"`,
or the id column of any gene table). A column `adata.var` already has
raises, unless `on_conflict="replace"`, `"keep_both"` (the new one becomes
`symbol_2`) or `"skip"`. Genes without a match get missing values; the
summary's `"added"` lists the `var` columns written.

## In the dashboard

The step **Attach gene info** (Processing, next to Attach metadata) does the
same from a picked `.gtf`, `.gff` or `.gff3` file (optionally `.gz`): choose
the feature, the id attribute, extra attributes, the columns, what to match
(the gene names or a `var` column) and what to do with an existing column.
After a run its panel shows "17,812 of 18,210 genes matched". The History
records the file's sha256 (a replay refuses a changed file) and the code
calls `read_gene_annotation` and `attach_gene_info`. Renaming genes by
symbol (`use_symbols`) is library-only.

`guess_genomes(adata)` suggests the organism and genome from the gene ids
(`ENSG`: human, `ENSMUSG`: mouse, `TGME49_`: *T. gondii* ME49, ...), Cell
Ranger's `var["genome"]` column, or an annotation's header. Mixed-species
(barnyard) data gives one entry per species.
