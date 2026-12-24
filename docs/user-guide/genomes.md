# Genomes

`sclab.genomes` is a registry of organisms, genomes (assemblies) and
annotation releases. It tells [`guess_genomes`](gene-annotation.md) which
gene ids and build names belong to which organism, and it lets the
[dataset info](dataset-info.md) checklist name a known genome.

sclab ships built-in entries. Your own entries live with you (in a JSON file,
or in the web app) and are passed in explicitly. Nothing is registered
globally, so a result depends only on the registry that you pass in. A
replay or the generated code gives the same answer.

```python
from sclab import genomes
from sclab.tools.annotate import guess_genomes

mine = {
    "organisms": [{"id": "pb", "name": "Plasmodium berghei", "taxon_id": "5821"}],
    "genomes": [{
        "id": "anka-v3", "name": "ANKA v3", "organism": "pb",
        "id_patterns": [{"prefix": "PBANKA_"}],
    }],
}
registry = genomes.load(mine)           # merged over the built-ins
guess_genomes(adata, registry)          # [{"organism", "genome", ..., "genome_id"}]
genomes.count_matches(registry.genomes[0], adata.var_names)
# {"matched": 4980, "total": 5245}
```

## The format (version 1)

A registry is plain JSON. Every entry has an `id` that is unique within its
section. Entries refer to each other by id. `name` is only for display.

```json
{"version": 1,
 "organisms": [{"id": "builtin:toxoplasma-gondii", "name": "Toxoplasma gondii",
                "taxon_id": "5811"}],
 "genomes": [{"id": "builtin:ME49", "name": "ME49",
              "organism": "builtin:toxoplasma-gondii",
              "id_patterns": [{"prefix": "TGME49_"}], "source": "VEuPathDB"}],
 "annotations": [{"id": "toxodb-68", "genome": "builtin:ME49",
                  "release": "ToxoDB 68", "date": "2024-06",
                  "url": "https://toxodb.org/"}]}
```

| Section | Keys (`?`: optional) |
|-|-|
| `organisms` | `id`, `name`, `taxon_id?` (NCBI, text), `strain?` |
| `genomes` | `id`, `name`, `organism` (an organism id), `aliases?`, `build_regex?`, `id_patterns?`, `organism_level?`, `source?` |
| `annotations` | `id`, `genome` (a genome id), `release`, `date?`, `source?`, `url?`, `table?` |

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
  genome. Strain genomes (`ME49` for `TGME49_…`) report their name.

## Loading

`genomes.load(obj, presets=True)` takes a dict (full or partial, for
example one genome and its organism), a JSON string or a `.json` path. It
returns a `Registry`, and `registry.to_dict()` gives the JSON back. It
checks every entry and raises `ValueError` in these cases:

- an unknown key;
- an id listed twice in a section;
- a regex that does not compile (the message names the entry);
- a reference to an unknown id.

Each entry gets every key of its section and `"source_kind"`, which is
`"preset"` or `"user"`. Genomes also get `organism_name` and `taxon_id`.
Annotations get `genome_name`, `organism_id` and `taxon_id`.

Your entries come first, then the built-ins. An entry with a built-in's id
replaces that built-in. An entry that equals a built-in is that built-in,
so a step that stores the entries it used reloads to the same registry.
`presets=False` loads your entries alone.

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
- Strain genomes: `builtin:3D7`, `builtin:ANKA`, `builtin:17X`, `builtin:P01`,
  `builtin:H`, `builtin:ME49`, `builtin:GT1`, `builtin:Friedlin` and
  `builtin:TREU927`.

Every built-in organism has its NCBI Taxonomy id (the species; the S288C
strain of yeast has its own, and NCBI ranks the dog a subspecies). The
*P. falciparum* 3D7 id, 36329, is also recognized as *P. falciparum*.

## Reading an annotation's head

`genomes.sniff_annotation(path_or_buffer)` reads only the header and the
first few hundred genes of a GTF or GFF3 file (plain or `.gz`). It returns
these keys:

- `taxon_id`, from `##species …id=NNN`;
- `build`, from `#!genome-version` or `#!genome-build`;
- `id_prefix`, the common start of the gene ids up to their digits
  (`TGME49_`);
- `source`, the second column of the first row;
- `organism`, only when the taxon id or the build is known.

Use it to pre-fill a new genome entry.
