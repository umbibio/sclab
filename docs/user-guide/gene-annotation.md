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

`guess_genomes(adata)` suggests the organism and genome from the gene ids
(`ENSG`: human, `ENSMUSG`: mouse, `TGME49_`: *T. gondii* ME49, ...), Cell
Ranger's `var["genome"]` column, or an annotation's header. Mixed-species
(barnyard) data gives one entry per species.
