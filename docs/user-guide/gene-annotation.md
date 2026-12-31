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

## Data aligned to an older release

A dataset aligned to an older genome release can show the current gene names
and descriptions. An alias table of the newer release maps past gene ids,
symbols and synonyms to current gene ids:

```python
from sclab.genomes import read_gene_aliases, resolve_gene_ids

aliases = read_gene_aliases("PlasmoDB-72_Pfalciparum3D7_GeneAliases.txt")
resolve_gene_ids(["PF3D7_0100100", "PFA0005w", "PF02_0090", "XYZ"], aliases)
#                      gene_id     status                      targets
# PF3D7_0100100  PF3D7_0100100       same                PF3D7_0100100
# PFA0005w       PF3D7_0100100    renamed                PF3D7_0100100
# PF02_0090               None  ambiguous  PF3D7_0209400;PF3D7_0209500
# XYZ                     None    unknown
```

`resolve_gene_ids` compares the ids without id prefixes (`gene:`), and then
across a version suffix (`.1`) that only one side has: an id with a version
never matches an alias or current id with another one (`MAL13P1.200` is not
`MAL13P1.100`). An id without a version also matches a
versioned current id (`ENSG00000141510` is `ENSG00000141510.18`, returned as
the gene table writes it), if only one has that base. An id that is a current
gene id is
`same`, even when it is also an alias of another gene. Otherwise its aliases
give the targets. Targets that differ only by a transcript suffix (`X.1`,
`X.2`) count as one. One target is `renamed`, several are `ambiguous` and
none is `unknown`. Every alias kind resolves: `old_id`, `symbol` and
`synonym`. The current gene ids are those in the alias table. Pass
`genes=` (a gene table) to add the newer release's genes too, since an alias
table lists only genes that have aliases.

`attach_gene_info` does this itself: the gene table's `gene_id` (its index or
id column, also of a table read with `read_table`) counts as current.

`attach_gene_info(..., aliases=)` does this before the match:

```python
attach_gene_info(
    adata,
    "PlasmoDB-72_Pfalciparum3D7.gff",            # names, descriptions: the newer release
    aliases="PlasmoDB-72_Pfalciparum3D7_GeneAliases.txt",
    alignment_release="68",                       # what the data was aligned to, if known
)
```

The `var_names` never change. Names, descriptions and biotypes come from
the newer release, through the resolved id. Three `var` columns are added:
`gene_id_current` (the resolved id, missing when ambiguous or unknown),
`gene_id_status` and `gene_id_targets` (the new id of a renamed gene, the
`;`-joined candidates of an ambiguous one, empty otherwise). A renamed gene's
description ends with its new id (`"rifin · now PF3D7_0100200"`, or only
`"now PF3D7_0100200"` without a description). An ambiguous gene gets no name,
only `"now one of A, B"` as its description. The run is recorded per genome in
`adata.uns["sclab"]["gene_info"]` (JSON text) and in the summary's
`"provenance"`: the aligned release, the gene table's and the alias table's
source, release, rows and sha, and the genes per status.

The record's genome comes from the alias table, else from the gene table's
file name (a browser's `" (2)"` on a second download is ignored).

### Several genomes

For a mixed-species dataset, run it once per genome and name each with
`genome=`:

```python
attach_gene_info(adata, "PlasmoDB-72_Pfalciparum3D7", aliases="PlasmoDB-72_Pfalciparum3D7",
                 genome="Pfalciparum3D7")
attach_gene_info(adata, "Ensembl-116_Homo_sapiens.GRCh38", genome="GRCh38")
```

A run with `genome=` handles only that genome's genes: those whose id is in
the gene table's `gene_id` or, with `aliases=`, among the aliases or their
`gene_id`. Ids are compared without id prefixes, then without version
suffixes. Membership is by id only: for `var_names` that are symbols, pass
`key=` with the id column (symbols listed as aliases also count). No column
changes for the other genes.

- The handled genes are tagged in the categorical `var["gene_genome"]`.
- **A gene in two genomes' tables stays with the genome that ran first.** A
  later run skips it and counts it as a conflict. To move it, clear its
  `gene_genome` value first.
- A column that is empty for all the run's genes is written, so a second genome
  needs no `on_conflict="replace"`. If it holds a value for any of them,
  `on_conflict` applies (the default raises).
- The summary and the genome's record have `n_tagged` and `n_conflict`;
  `total` and `status_counts` count the handled genes only. The record is kept
  without `aliases=` too (`"aliases": None`). Nothing is written or tagged if
  no gene matches the table.

`genes=` (a boolean mask or the name of a boolean `var` column) limits a run
further. Without `genome=`, it is the only limit: nothing is tagged, and a
second run needs `on_conflict="replace"`.

### Combined references (prefixed gene ids)

Reads aligned to a combined reference (human + *Plasmodium*, human + mouse)
give one count matrix for all genomes. How the genes say which genome they
belong to depends on who made the file:

- **sclab-reads** writes two clean `var` columns: `gene_id` (the id without a
  prefix) and `gene_genome`, a genome code such as `Pfalciparum3D7` or
  `Homo_sapiens.GRCh38` (`"extra"` for its extra sequences: markers and
  constructs, flagged in `var["gene_extra_flag"]`).
- **Other tools** prefix the ids with the genome: Cell Ranger's `mkref` gives
  `GRCh38_ENSG…` and `mm10___ENSMUSG…` (a 10x `.h5` also has
  `var["genome"]`; MTX files have only the prefix). Hand-made references use
  any prefix (`Pf_`, `Hs-`, `TG_`).

`split_genomes` turns prefixed ids into the sclab-reads columns, so both
kinds of file are annotated the same way. Find the prefixes first:

```python
from sclab.genomes import detect_prefixes
from sclab.tools.annotate import attach_gene_info, split_genomes

detect_prefixes(adata.var_names, var=adata.var)
# [{"prefix": "GRCh38_", "genome": "builtin:GRCh38", "n": 36601,
#   "examples": [...], "how": "genome column", "needs_split": True,
#   "column": "genome"},
#  {"prefix": "mm10___", "genome": "builtin:GRCm38", "n": 33696, ...}]
```

Each row is a prefix, with its separator, and the registry genome it
belongs to if known. `column` names the `var` column the prefix came from
(`how` `"genome column"`), else it is None. A dataset that needs no split gives one row: `prefix`
`""`, `how` `"none"`, `needs_split` False. The check is quick, under 0.2 s
for 60,000 genes. Prefixes are found, in order:

1. From `var["genome"]`, if it is there.
2. From registry gene ids that follow 1 to 3 leading tokens (`Pf_PF3D7_…`,
   `Hs-ENSG…`). At least 90% of the names with the prefix must resolve to
   one genome.
3. From a leading token that at least 1% of the genes share (`TG_`), with
   no genome. Symbol stems (`MT-CO1`, `HLA-A`) and locus names
   (`RP11-34P13.7`) are not prefixes.

Then map each prefix and split:

```python
split_genomes(adata, {
    "GRCh38_": {"genome": "builtin:GRCh38", "code": "Homo_sapiens.GRCh38"},
    "mm10___": {"genome": "builtin:GRCm38", "code": "Mus_musculus.GRCm38"},
})
```

A target is `{"genome", "code"}` (the code is what `gene_genome` holds), a
plain string (the genome's code or registry id, recorded as
`{"genome", "code"}`, `genome` None if no built-in genome matches),
`"extra"` or None (not a prefix: the names stay as they are, with no
genome). The key `""` stands for the genes without a listed prefix.
`var["gene_id"]` gets each name without its prefix and `var["gene_genome"]`
gets the code. `var_names` do not change. Other points:

- `var["gene_name"]` also gets each name without its prefix (a name whose
  prefix is not mapped stays as it is). If `var` already has a name column
  (`gene_name`, `symbol`, `gene_symbols`, `Name` or `feature_name`), that
  column is kept and the summary's `name_column` is `"kept existing
  <column>"`. Pass `name_column=False` to write no `gene_name`. A
  `gene_name` written by an earlier split follows `on_conflict`.
- **Names as var_names, prefixed ids in a column.** Read with symbols as
  `var_names` (`GRCh38_CD3E`), a Cell Ranger file keeps its ids in
  `var["gene_ids"]` (`GRCh38_ENSG00000198851`). By default
  (`id_column="auto"`) that column is used when most of the mapped genes
  carry the same prefixes there: `gene_id` gets the id without its prefix,
  `gene_name` the symbol without its prefix, so a symbol shared by two
  genomes (`CD3E`) no longer gives repeated ids. The genome still comes
  from the name's prefix. A gene whose id has no prefix, or another
  genome's (a warning), gets its `gene_id` from the name; the summary's
  `n_id_fallback` counts them. Pass `id_column=None` to split `var_names`
  only, or name another column. The summary and the record say which
  column was used (`id_column`, None for `var_names`).
- **Ids as var_names, prefixed names in a column.** If a name column other
  than `gene_name` (`gene_symbols`, `feature_name`, ...) carries the same
  prefixes, `gene_name` is written from it without the prefix; the column
  itself is kept. The summary's and the record's `name_source` name it.

- `genome_column="genome"` reads each gene's prefix from that column.
- A gene already tagged `"extra"` keeps its tag and id. With
  `on_conflict="replace"`, an extra made by an earlier split follows the new
  mapping; one from the file (`var["gene_extra_flag"]` set) is still kept.
- If `gene_id` or `gene_genome` already exists, the call raises, unless you
  pass `on_conflict="replace"` or `"skip"`.
- Gene sets then match on `gene_id`, so sets listing unprefixed ids work in
  the steps. See [Gene sets](gene-sets.md).
- Ids that repeat after the split are reported (a warning, and the
  summary's `duplicates`) but not refused. `duplicates["n"]` counts genes,
  not distinct ids.
- The run is recorded in `adata.uns["sclab"]["split_genomes"]`, with
  `name_column`, `id_column`, `name_source` and the columns written
  (`added`). A `gene_genome` column without this record came with the file.

`sclab.genomes.find_genome(code)` gives the registry genome of a code
(`Pfalciparum3D7`, `Homo_sapiens.GRCh38`, `HsapiensGRCh38`, `mm10`): it
matches by id, code, name, alias or build name.

Then annotate one genome at a time:

```python
attach_gene_info(adata, "Ensembl-116_Homo_sapiens.GRCh38", genome="Homo_sapiens.GRCh38")
attach_gene_info(adata, "Ensembl-102_Mus_musculus.GRCm38", genome="Mus_musculus.GRCm38")
```

When `gene_genome` comes from sclab-reads or `split_genomes`:

- `key` defaults to `"gene_id"`. Pass `key=None` to match `var_names`.
- A run with `genome=` handles exactly the genes tagged with that genome,
  whether or not the table has them. With `aliases=`, a gene missing from
  both tables is `unknown`. Nothing is re-tagged. The summary and the
  record have `n_selected` and `"selected_by": "tag"` instead of `n_tagged`
  and `n_conflict`.

Without a `gene_genome` column, `genome=` picks the genome's genes from the
table and tags them, as described above. Records with `n_tagged` show that
`attach_gene_info` wrote the tags.

Genes tagged `"extra"` are never annotated, with or without `genome=`. The
summary counts them as `n_extra`.

### Hosted tables

`read_gene_aliases`, `read_gene_source` and `attach_gene_info` take a path,
a URL or a hosted table's stem. A stem is `<Source>-<release>_<Genome>`, for
example `PlasmoDB-72_Pfalciparum3D7` or `Ensembl-116_Homo_sapiens.GRCh38`.
Its files are at `https://ref.sclab.bio/v1/<Stem>/<Stem>.<kind>`:

- `genes.tsv.gz`: a gzipped TSV with a header and the columns `gene_id`,
  `name`, `description` and `biotype`. `read_gene_table` reads it as is
  (`name` becomes `gene_name`; `attach_gene_info` names it `symbol`).
  `attach_gene_info` does the same for any table with a `gene_id` and a `name`
  but no `symbol`, however it was read, so genomes from a GFF and from a gene
  table share the `symbol` column.
- `aliases.tsv.gz`: a gzipped TSV with a header and the columns `alias`,
  `gene_id`, `kind` (`old_id`, `symbol` or `synonym`) and `source`.
- `meta.json`: the source, release, source URL, date, row counts and
  licence note.

`read_gene_aliases` also reads your own files. `format="long"` reads a TSV
like `aliases.tsv.gz`, plain or gzipped, with at least `alias` and
`gene_id`. `format="veupathdb"` reads VEuPathDB's
`<Site>-<N>_<Genome>_GeneAliases.txt`: no header, the current gene id first
and then its past ids. These are read as kind `old_id`, with source `<Site>`.
`format="auto"`, the default, picks one from the first line. The release
and genome come from the stem or file name when the file lacks them. A
VEuPathDB GFF (`protein_coding_gene`, `ncRNA_gene` and `pseudogene`
features, URL-encoded descriptions) is read by `read_gene_annotation`.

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

**Gene aliases** takes an alias table (a path, URL or hosted stem), and
**Aligned to release** the older release. For several genomes, add one step per
genome and fill in **Genome**: the step handles and tags only that genome's
genes, as `genome=` above. A step keeps the values of its previous run, so
clear **Gene aliases** for a genome that has none. A table with a `gene_id`
and a `name` column writes `name` as `symbol`. **Genes** limits the step to a
boolean `var` column. The History
records the provenance. A replay refuses an alias table that cannot be read
or has changed.

The step **Split genomes** (Processing, before Attach gene info) runs
`split_genomes`. Its **Prefixes** start as `detect_prefixes` finds them, each
mapped to its registry genome's code, or to the prefix itself if the genome
is unknown. **Gene name column** (on by default) writes `gene_name`, as
`name_column` above. The History records the
mapping, the registry entries of its genomes (so a replay does not need
that registry), `name_column` and the columns written (`added`). The code
passes `name_column=False` only when it is off. The step is hidden: the
dashboard and the step lists leave it out. Run it with `Session.run("Split Genomes", ...)` or by replaying a
History. Attach gene info's **Match on** starts at `gene_id` when `var` has
the sclab-reads columns.

`guess_genomes(adata)` suggests the organism and reference genome from the
gene ids (`ENSG`: human, `ENSMUSG`: mouse, `TGME49_`: the *T. gondii* ME49
genome, ...), Cell Ranger's `var["genome"]` column, or an annotation's
header. The genome is the reference that the reads were aligned to, not the
strain of the cells: RH-strain cells aligned to the ME49 genome give ME49.
Mixed-species (barnyard) data gives one entry per species. The organisms and genomes it
knows come from a [genome registry](genomes.md): pass your own entries as
`guess_genomes(adata, registry)`.
