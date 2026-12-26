# Genomes

`sclab.genomes` is a registry of organisms, strains, genomes (reference
assemblies) and annotation releases. It tells
[`guess_genomes`](gene-annotation.md) which gene ids and build names belong
to which reference genome, and it lets the [dataset info](dataset-info.md)
checklist name a known genome.

The entries form a hierarchy:

```
species (organisms)  ->  strain  ->  assembly (genomes, accession)  ->  annotation release
Toxoplasma gondii        ME49        ME49, GCA_000006565.2              ToxoDB 68
```

## Sample strain and reference genome

A genome's strain is the strain that its assembly was built from. It is not
the strain of the cells that you sequenced. Cells of one strain are often
aligned to another strain's genome: RH-strain *T. gondii* reads are usually
aligned to the ME49 genome. Record the two facts in different places:

- the cells' strain: the dataset info field `strain` (per sample);
- the reference: the dataset info field `genome` (`assembly`, `accession`).

`guess_genomes` finds the reference genome from gene-id prefixes and build
names. It cannot tell the cells' strain, and it never reports it. A sample
strain that differs from the genome's strain is normal and is not flagged.

sclab ships built-in entries. Your own entries live with you (in a JSON file,
or in the web app) and are passed in explicitly. Nothing is registered
globally, so a result depends only on the registry that you pass in. A
replay or the generated code gives the same answer.

```python
from sclab import genomes
from sclab.tools.annotate import guess_genomes

mine = {
    "version": 2,
    "genomes": [{
        "id": "anka-v3", "name": "ANKA v3",
        "organism": "builtin:plasmodium-berghei",
        "strain": "builtin:plasmodium-berghei-anka",
        "id_patterns": [{"prefix": "PBANKA_"}],
    }],
}
registry = genomes.load(mine)           # merged over the built-ins
guess_genomes(adata, registry)          # [{"organism", "genome", ..., "genome_id"}]
genomes.count_matches(registry.genomes[0], adata.var_names)
# {"matched": 4980, "total": 5245}
```

## The format (version 2)

A registry is plain JSON. Every entry has an `id` that is unique within its
section. Entries refer to each other by id. `name` is only for display.

```json
{"version": 2,
 "organisms": [{"id": "builtin:toxoplasma-gondii", "name": "Toxoplasma gondii",
                "taxon_id": "5811"}],
 "strains": [{"id": "builtin:toxoplasma-gondii-me49", "name": "ME49",
              "organism": "builtin:toxoplasma-gondii", "taxon_id": "508771"}],
 "genomes": [{"id": "builtin:ME49", "name": "ME49",
              "organism": "builtin:toxoplasma-gondii",
              "strain": "builtin:toxoplasma-gondii-me49",
              "accession": "GCA_000006565.2",
              "refseq_accession": "GCF_000006565.2",
              "id_patterns": [{"prefix": "TGME49_"}], "source": "VEuPathDB"}],
 "annotations": [{"id": "toxodb-68", "genome": "builtin:ME49",
                  "release": "ToxoDB 68", "date": "2024-06",
                  "url": "https://toxodb.org/"}]}
```

| Section | Keys (`?`: optional) |
|-|-|
| `organisms` | `id`, `name`, `taxon_id?` (the NCBI species, text) |
| `strains` | `id`, `name`, `organism` (an organism id), `taxon_id?` (the NCBI strain or isolate, where there is one), `aliases?` |
| `genomes` | `id`, `name`, `organism` (an organism id), `strain?` (a strain id: the strain the assembly was built from), `accession?`, `refseq_accession?`, `aliases?`, `build_regex?`, `id_patterns?`, `organism_level?`, `source?` |
| `annotations` | `id`, `genome` (a genome id), `release`, `date?`, `source?`, `url?`, `table?` |
| `references` | `id`, `name`, `components` (`[{"genome", "annotation?"}]`), `extras?` (`[{"id", "name?", "flag?", "genes?"}]`): see [References](#references) |

- `accession`: the NCBI assembly accession with its version, such as
  `GCA_000001405.15`. It must match `GC[AF]_` and 9 digits, a dot and a
  version. Prefer the GenBank (`GCA_`) one. `refseq_accession` holds the
  paired RefSeq (`GCF_`) one. A genome's `strain` must be a strain of its
  `organism`.

- `id_patterns`: each one is `{"prefix": "TGME49_"}` or `{"regex": "..."}`,
  with an optional `"label"` that names the evidence (`"TGME49_ prefix"`).
  A prefix matches ids that start with it and continue with a digit: `TGME49_`
  matches `TGME49_200010` but not `TGME49_API01`. Both kinds also match after
  a character that is not a letter or digit, so barnyard ids such as
  `GRCh38_ENSG…` count. Use `regex` for anything else.
- `build_regex`: a build name (Cell Ranger's `var["genome"]`, an
  annotation's `#!genome-version`) that matches it at its start, in any
  case, belongs to this genome.
- `organism_level: true`: the genome stands for an organism's gene ids in
  any assembly (Ensembl's `ENSG…`). A match reports the organism without a
  genome. Such an entry has no `strain` and no accession. Assemblies with
  their own gene ids (`ME49` for `TGME49_…`) report their name.

## Loading

`genomes.load(obj, presets=True)` takes a dict (full or partial, for
example one genome and its organism), a JSON string or a `.json` path. It
returns a `Registry`, and `registry.to_dict()` gives the JSON back (always
version 2). It checks every entry and raises `ValueError` in these cases:

- an unknown key;
- an id listed twice in a section;
- a regex that does not compile (the message names the entry);
- an accession that is not a versioned `GCA_` / `GCF_` accession;
- an organism-level genome with a strain or an accession;
- a reference to an unknown id, or a genome whose strain belongs to
  another organism.

Each entry gets every key of its section and `"source_kind"`, which is
`"preset"` or `"user"`. Strains also get `organism_name`. Genomes also get
`organism_name`, `taxon_id` (the organism's), `strain_name` and
`strain_taxon_id`. Annotations get `genome_name`, `organism_id`, `taxon_id`
and `accession` (the genome's).

Your entries come first, then the built-ins. An entry with a built-in's id
replaces that built-in. An entry that equals a built-in is that built-in,
so a step that stores the entries it used reloads to the same registry.
`presets=False` loads your entries alone.

### Version 1

Registries saved in version 1 (sclab 0.5.0.dev85 to dev89) still load, and
so do dicts without a `"version"`. They are migrated as they load:

- an organism with a `strain` becomes a strain with the same id, of the
  organism with the same name (or of a new `<id>-species` organism);
- a genome whose `organism` was such an entry refers to the organism and
  the strain. `builtin:saccharomyces-cerevisiae-s288c` is now the built-in
  S288C strain, so a v1 genome on it moves to `builtin:saccharomyces-cerevisiae`
  with that strain;
- a built-in organism or genome stored as is becomes the current built-in,
  with its strain and accessions.

## Priority

Guessing tries the genomes in registry order, so your entries come before
the built-ins. Each gene id counts once, for the first id pattern that
matches it. Ties between your own entries go to the one listed first. If you
copy the built-in ME49 as "ME49 (copy)" with the same prefix, your copy takes
every `TGME49_` id and the built-in is not reported. Builds and taxon ids
also go to the first entry that matches.

## Built-in entries

The built-in ids start with `builtin:` and never change.

- Organisms: `builtin:homo-sapiens`, `builtin:mus-musculus`,
  `builtin:toxoplasma-gondii`, and so on (`genomes.presets().organisms`).
- Named assemblies: `builtin:GRCh38` (alias `hg38`), `builtin:GRCh37`,
  `builtin:GRCm39`, `builtin:GRCm38` (alias `mm10`), `builtin:mRatBN7.2`,
  `builtin:GRCz11`, `builtin:BDGP6`, `builtin:WBcel235`, `builtin:TAIR10`,
  `builtin:R64` and `builtin:Mmul_10`.
- Organism-level gene ids, such as `builtin:homo-sapiens-ensembl` (`ENSG`),
  `builtin:drosophila-melanogaster-flybase` (`FBgn`) and
  `builtin:arabidopsis-thaliana-tair` (`AT1G…`).
- Strain genomes, the reference assemblies named after the strain they were
  built from: `builtin:3D7`, `builtin:ANKA`, `builtin:17X`, `builtin:P01`,
  `builtin:H`, `builtin:ME49`, `builtin:GT1`, `builtin:Friedlin` and
  `builtin:TREU927`.
- Strains, the ones these assemblies (and `R64`) were built from:
  `builtin:saccharomyces-cerevisiae-s288c`, `builtin:plasmodium-falciparum-3d7`,
  `builtin:toxoplasma-gondii-me49`, and so on (`genomes.presets().strains`).

Every built-in organism has its NCBI Taxonomy id (the species; NCBI ranks
the dog a subspecies). Every built-in strain has its NCBI strain or isolate
id, except *P. vivax* P01, which has none. A strain's id, such as 36329 for
*P. falciparum* 3D7, is recognized as its organism.

Every named assembly and strain genome has its NCBI accession, the version
that the entry names. `builtin:GRCh38` is `GCA_000001405.15`; its patches,
such as GRCh38.p14 (`GCA_000001405.29`), are later versions of the same
accession and are not the entry's.

## Reading an annotation's head

`genomes.sniff_annotation(path_or_buffer)` reads only the header and the
first few hundred genes of a GTF or GFF3 file (plain or `.gz`). It returns
these keys:

- `taxon_id`, from `##species …id=NNN`;
- `build`, from `#!genome-version` or `#!genome-build`;
- `id_prefix`, the common start of the gene ids up to their digits
  (`TGME49_`);
- `source`, the second column of the first row;
- `organism`, only when the taxon id or the build is known;
- `strain`, only when the taxon id is a known strain's (`508771`: ME49).

Use it to pre-fill a new genome entry.

## References

A reference is what the reads were aligned to: one or more genome
components, each with an optional annotation, plus optional extra
sequences such as transgenes, selection markers or GFP. The `references`
section is the library of them. It is optional, so a version 2 registry
without it still loads. There are no built-in references.

```json
{"version": 2,
 "references": [{
   "id": "lab:hs-tg-gfp", "name": "Human + T. gondii ME49 + GFP",
   "components": [{"genome": "builtin:GRCh38", "annotation": "ensembl-115"},
                  {"genome": "builtin:ME49", "annotation": null}],
   "extras": [{"id": "gfp", "name": "eGFP", "flag": "marker", "genes": ["eGFP"]},
              {"id": "dhfr-ts", "name": "DHFR-TS*", "flag": "construct",
               "genes": ["DHFR-TS-M2M3"]}]}]}
```

- `components`: at least one, each a different genome of the registry.
  `annotation` is an annotation id of that genome, or `null`.
- `extras`: each `id` is unique within the reference and is not one of its
  genome ids. `flag` is `"marker"`, `"construct"` or `null`. `genes` lists
  the extra's gene ids; a gene id appears in one extra only. The registry
  stores no files.

`load` raises `ValueError` when one of these rules is broken. Each loaded
reference also gets `organisms` (its components' distinct organism ids, in
order), `strains` (their distinct strain ids), `accessions` (one per
component, `None` where unknown) and `source_kind`. An entry with the id of
another one replaces it, as in the other sections.

### Gene tables

A gene table lists the genes of a component's annotation. sclab reads one
from a GTF / GFF3 annotation or from a delimited table. Every reader takes a
path, an http(s) URL (downloaded to a temporary file first), bytes or a
buffer, plain or gzip.

- `genomes.gtf_gene_ids(src)` lists the gene ids of a GTF or GFF3, for
  example a construct's, to fill an extra's `genes`.
- `genomes.gtf_genes(src)` reads a GTF or GFF3 into a DataFrame with
  `gene_id`, `gene_name` and `description`, one row per gene. The name is a
  GTF's `gene_name` or a GFF3 gene's `Name=`. The description is a GTF's
  `gene_description` or `description`, or a GFF3 gene's `description=`
  (URL-decoded; Ensembl and VEuPathDB have it). An NCBI gene feature often
  has none: then it is the `product=` of the first feature under the gene
  (`Parent=`, its mRNA, ncRNA or CDS). Of each, the first non-empty value
  wins.
- `genomes.read_gene_table(src)` reads a TSV, or a CSV (a `.csv` file, or a
  header with commas and no tab). Its header names the columns, as
  `assign_components` reads them: the id is the first of `gene_id`, `id`,
  `ID`, `Gene stable ID`; the name the first of `gene_name`, `name`,
  `symbol`, `Name`, `gene_symbol`, `Gene name`; the description the first
  of `description`, `desc`, `product`, `Gene description`. A header is
  found as written, else ignoring case, spaces and underscores, so
  `GENE_ID`, `Gene Name` and BioMart exports work. It returns those it
  finds, as `gene_id`, `gene_name` and `description`, every row of the
  file. `id_column=`, `name_column=` and `description_column=` name the
  columns when the headers are something else; without an id or a name
  column it raises `ValueError`.
- `genomes.read_gene_source(src)` reads either kind. The extension decides:
  `.gtf`, `.gff`, `.gff3` are annotations; `.tsv`, `.txt`, `.csv` are
  tables (each also `.gz`). Otherwise the content decides: a
  `##gff-version` line, or a first data line of 9 tab-separated columns
  with GTF / GFF3 attributes, is an annotation; anything else is a table.

**Gene id prefixes.** GFF3 files often prefix ids: Ensembl writes
`ID=gene:ENSG…` and `transcript:ENST…`, NCBI `gene-TP53`, `rna-NM_…` and
`cds-NP_…`. Every reader strips one leading `gene:`, `gene-`,
`transcript:`, `transcript-`, `rna-` or `cds-` from the ids it returns
(`sclab._gene_annotation.GENE_ID_PREFIXES`), whichever attribute holds the
id. `sclab.io.read_gene_annotation` does the same, also with an `id_attr`
that holds ids (`ID`, `Parent` or a name ending in `_id`); another
attribute, such as `Name` or `locus_tag`, is kept whole unless
`strip_prefix=True`.
Matching and `gene_table_sha` strip them too, so `gene:ENSG…` and `ENSG…`
are the same gene.

`genomes.assign_components(var_names, reference, registry, gene_tables=None)`
tells which component each gene belongs to. It returns a categorical Series
indexed like `var_names`: a component genome id, an extra id, or NaN. An
extra's genes match exactly. Any other gene goes to the first component, in
the reference's order, that has it:

- **By membership**, for a component with a gene table in `gene_tables`
  (`{component genome id: table}`): the gene is one of the table's ids or
  names. Versions are stripped on both sides, as in `gene_sets.match`
  (`ENSG00000141510.5` matches `ENSG00000141510`). A table is a list of gene
  ids, or a DataFrame with a gene id column (`gene_id`, `id`, `ID` or
  `Gene stable ID`, also its index if so named) and/or a name column
  (`gene_name`, `name`, `symbol`, `Name`, `gene_symbol` or `Gene name`;
  headers compared as in `read_gene_table`), such as the result of
  `gtf_genes` or
  `sclab.io.read_gene_annotation`. A `{column: [values]}` dict works as a
  DataFrame.
- **By pattern**, for a component without a table: its id patterns match
  the gene, as in `count_matches`. A named assembly such as
  `builtin:GRCh38` has no id patterns of its own, so it uses its organism's
  (`ENSG`). A pattern says that a gene id looks like the organism's, not that
  the annotation has the gene: every `ENSG…` id matches, and gene symbols
  match none.

Ids are also compared without a leading id prefix (see above) on both
sides, so a gene named `gene:ENSG…` is in a table of `ENSG…` and the other
way round. Descriptions are not read.

sclab does not read files here. An annotation's `table` field holds a path
or URL as text (a GTF / GFF3 or a TSV / CSV table); load it yourself (for
example with `read_gene_source`) and pass the result in `gene_tables`.

`genomes.gene_table_sha(table)` identifies a table by what matching reads
of it, as `"sha256:<hex>"`. Each row is its id and name values (the columns
picked as above; a list of ids: the id) as text, with a missing value as an
empty string and the id without a leading id prefix, joined by a tab. The
rows are sorted and joined by newlines, and the sha256 is taken of that
text in UTF-8. The row order, other columns, the column names and id
prefixes do not change it. Descriptions are other columns: adding or
editing them never changes the sha, so a recorded table still replays. The
Gene Set Scores step records tables by it (see [Gene Sets](gene-sets.md)).
`genomes.source_holds(source, table)` says whether a file holds a table:
it reads `source` with `read_gene_source` and returns `{"ok", "source_n",
"source_sha", "table_n", "table_sha", "error"}`. A source that cannot be
read gives `ok` False and the reason in `error`; it does not raise.
sclab 0.5.0.dev97 and earlier hashed ids as they were, prefixes included.

`genomes.assign_summary(var_names, reference, registry, gene_tables=None)`
counts them:

```python
genomes.assign_summary(adata.var_names, "lab:hs-tg-gfp", registry,
                       gene_tables={"builtin:GRCh38": genomes.gtf_genes(gtf)})
# [{"component": "builtin:GRCh38", "kind": "genome", "n_genes": 36601, "fraction": 0.81,
#   "method": "table", "n_table": 62700, "ambiguous": 0},
#  {"component": "builtin:ME49", "kind": "genome", "n_genes": 8322, "fraction": 0.18,
#   "method": "pattern", "n_table": None, "ambiguous": 0},
#  {"component": "gfp", "kind": "extra", "n_genes": 1, "fraction": 0.00002,
#   "method": "list", "n_table": None, "ambiguous": 0},
#  ...,
#  {"component": None, "kind": None, "n_genes": 12, "fraction": 0.0003,
#   "method": None, "n_table": None, "ambiguous": 0}]
```

`fraction` is relative to all the genes. A component with few genes means
that the reference matches the data poorly. `method` says how the genes were
matched: `"table"`, `"pattern"` or `"list"` (an extra's genes). `n_table` is
the size of a component's table (else `None`), for "N of M genes in this
annotation". `ambiguous` counts the component's genes that another
component's table also lists; such a gene goes to the first component.

The dataset info records the reference used with the field `reference`, and
the species in the sample with `organisms` (see [Dataset Info](dataset-info.md)).
