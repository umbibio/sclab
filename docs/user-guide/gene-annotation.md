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
suffixes (`.12`) and id prefixes (`gene:`), whichever matches more genes. To name genes by symbol
instead, pass `use_symbols=True`: repeated symbols get `-1`, `-2`, ... and the
ids are kept in `var["gene_id"]`. Pass `inplace=False` to see the match
without changing the data.

Any attribute can be the id (`id_attr="locus_tag"`) or a column
(`fields=["gene_version"]`), for any feature type (`feature="mRNA"`).
When the id attribute holds ids (the default id, or an `id_attr` of `ID`,
`Parent` or a name ending in `_id`), a leading `gene:`, `gene-`,
`transcript:`, `transcript-`, `rna-` or `cds-` is stripped from it
(`ID=gene:ENSG…` gives `ENSG…`; see [Genomes](genomes.md#gene-tables)).
Other attributes (`Name`, `locus_tag`) are kept whole; `strip_prefix=True`
or `False` decides instead. This applies to the id column only: attributes
requested as `fields` are kept as written (a field `ID` keeps its `gene-`). An NCBI GFF3 gene often has no
`description=`: it then takes the `product=` of the first feature under
it (its mRNA, ncRNA, ...). `description_source=True` adds a
`description_source` column saying where each came from (`"description"`
or `"product (mRNA)"`);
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
or the id column of any gene table).

`attach_gene_info` also takes an ordinary gene table: a CSV or TSV (plain or
`.gz`) with one id column and any others, read with `sclab.io.read_table`.
Without `id_column`, it tries the table's index and every text column, and
matches on the one with the most genes (with or without versions):

```python
from sclab.io import read_table

genes = read_table("genes.tsv")  # columns: name, ensembl_id, biotype
attach_gene_info(adata, genes, columns=["name", "biotype"])
```

A column `adata.var` already has
raises, unless `on_conflict="replace"`, `"keep_both"` (the new one becomes
`symbol_2`) or `"skip"`. Genes without a match get missing values; the
summary's `"added"` lists the `var` columns written.

## In the dashboard

The step **Attach gene info** (Processing, next to Attach metadata) does the
same from a picked `.gtf`, `.gff` or `.gff3` file (optionally `.gz`), or from
a gene table (`.csv`, `.tsv`, `.txt`, their `.gz` forms or `.xlsx`). For a
GTF / GFF3, choose the feature, the id attribute and extra attributes; they
are hidden for a table. Then choose the columns to add (a table's are its
own columns), what to match (the gene names or a `var` column), the ID column
(for a table, "auto" picks the column with the best match, and the panel
shows it after the run: "17,812 of 18,210 genes matched on 'ensembl_id'") and
what to do with an existing column. The History records the file's sha256 (a
replay refuses a changed file) and the code calls `read_gene_annotation` (or
`read_table`) and `attach_gene_info`. Renaming genes by symbol
(`use_symbols`) is library-only.

`guess_genomes(adata)` suggests the organism and reference genome from the
gene ids (`ENSG`: human, `ENSMUSG`: mouse, `TGME49_`: the *T. gondii* ME49
genome, ...), Cell Ranger's `var["genome"]` column, or an annotation's
header. The genome is the reference that the reads were aligned to, not the
strain of the cells: RH-strain cells aligned to the ME49 genome give ME49.
Mixed-species (barnyard) data gives one entry per species. The organisms and genomes it
knows come from a [genome registry](genomes.md): pass your own entries as
`guess_genomes(adata, registry)`.
