# Dataset Info

The dataset info is the metadata that a publication or a data portal asks
for: the organism, the tissue, the assay, the donors, the genome, the
accessions. sclab stores it in the AnnData, so it is saved in the `.h5ad`
and read by notebooks, the web app and exports alike.

The field names are those of the
[CELLxGENE schema 7.1.0](https://github.com/chanzuckerberg/single-cell-curation/blob/main/schema/7.1.0/schema.md),
where that schema has the field. Every field is optional. Ontology terms are
plain text: sclab checks their form (`UBERON:0002048`), not whether they
exist. Any NCBITaxon organism is allowed, e.g. `NCBITaxon:5811` for
*Toxoplasma gondii*.

```python
import sclab.dataset_info as di

di.write(adata, {
    "title": "Lung atlas",
    "organism_ontology_term_id": "NCBITaxon:9606",
    "assay_ontology_term_id": "EFO:0009922",          # every cell
    "tissue_ontology_term_id": {                       # per sample
        "from": "sample",
        "map": {"s1": "UBERON:0002048", "s2": "UBERON:0002107"},
    },
    "donor_id": {"from": "patient"},                   # copy a column
    "is_primary_data": True,
    "genome": {"assembly": "GRCh38", "annotation": "Ensembl 116"},
    "accessions": [{"db": "GEO", "id": "GSE123456"}],
})
di.read(adata)    # the fields present
di.check(adata)   # the "ready to publish" checklist
```

`write` changes only the fields you name. A cell (or gene) field takes one
value for all cells, or a mapping from an existing column: `"from"` names
the column, `"map"` gives the value for each of its values (written as
text). Cells whose value has no entry in the map are left empty. Without
`"map"`, the column is copied. `None` removes a field. An unknown field, a
value of the wrong type or a missing column raises `ValueError`, and nothing
is written.

## Fields

| Where | Fields |
|-|-|
| `obs` (per cell) | `assay_ontology_term_id`, `tissue_ontology_term_id`, `tissue_type`, `disease_ontology_term_id`, `development_stage_ontology_term_id`, `sex_ontology_term_id`, `self_reported_ethnicity_ontology_term_id`, `cell_type_ontology_term_id`, `donor_id`, `suspension_type`, `is_primary_data` |
| `obs` labels | `assay`, `tissue`, `disease`, `development_stage`, `sex`, `self_reported_ethnicity`, `cell_type` |
| `obs` (sclab) | `sample_id`, `strain`, `condition`, `timepoint`, `replicate` |
| `var` (per gene) | `feature_is_filtered`, `feature_name`, `feature_biotype`, `feature_reference` |
| `uns` | `organism_ontology_term_id`, `organism`, `title`, `batch_condition`, `default_embedding` |
| `uns["sclab"]["dataset_info"]` | `description`, `genome`, `organisms`, `reference`, `pipeline`, `accessions`, `publication_doi`, `license`, `contributors`, `contact` |

`di.FIELDS` lists each field's label, help text, ontology prefixes and
allowed values; `di.fields()` gives the same as JSON. A few rules from the
schema:

- `tissue_type`: `tissue`, `organoid`, `primary cell culture` or `cell line`.
- `suspension_type`: `cell`, `nucleus` or `na`.
- `disease_ontology_term_id`: `PATO:0000461` (normal) or MONDO terms. Several
  terms are sorted and joined by `" || "`, as are several ethnicity terms.
- `sex`, `development_stage`, `self_reported_ethnicity` and `cell_type`
  also take `unknown`, or `na` for a cell line.
- `batch_condition`: the `obs` columns that define the batches. There is no
  `batch` field: sclab's default batch column `obs["batch"]` is never written
  by dataset info, and `check` hints at adding it to `batch_condition`.
  `default_embedding`: an `obsm` key.
- `strain`: the strain or line the cells came from, such as `RH`, per
  sample. CELLxGENE has no such field, so its checklist ignores it.
- `genome`: the reference the reads were aligned to: `{"assembly",
  "annotation"}`, or a list of them for multi-genome data, each with an
  optional `"organism"`, `"accession"` (the NCBI assembly accession with
  its version, such as `GCA_000006565.2`) and `"id"` (a
  [genome registry](genomes.md) id). An accession in another form makes the
  field `invalid`. `di.check(adata, registry)` hints at an unknown id, an
  assembly that is no genome's name or alias, or an accession that is not
  the registry genome's; the status stays `present`.
- `organisms`: the species in the sample, `[{"organism", "strain",
  "taxon_id"}]`, each a [registry](genomes.md) organism id or name, an
  optional strain id or name (the cells' strain) and an optional NCBI
  Taxonomy id as text, digits only (`"5811"`; a number is `invalid`). With a
  registry, `di.check` hints at a `taxon_id` other than the registry
  organism's and the given strain's; the status stays `present`. `reference`: the id of a
  [reference](genomes.md#references) from the registry's library. Use
  `genome` instead for single-genome data without a library entry. With a
  registry, `di.check` marks an unknown organism, strain or reference
  `invalid`. The `reference` message lists the accessions of its genomes,
  and hints when `organisms` does not list one of its species. The status
  stays `present`, because a barnyard reference can include a species that
  the sample lacks.
- `strain` and `genome` are separate facts. RH-strain cells aligned to the
  ME49 genome have `strain` RH and `genome` ME49, and nothing is flagged.
- `pipeline`: `{"name", "version", "reference"}`. `accessions`: a list of
  `{"db", "id"}`.

## Checklists

`di.check(adata)` returns one item per field:

```python
{"field": "tissue_ontology_term_id", "location": "obs",
 "status": "partial", "message": "120 of 5000 cells have no value"}
```

The `status` is one of the following:

- `present`: the field is set and valid.
- `missing`: the field is not set.
- `partial`: some cells (or genes) have no value.
- `invalid`: an ontology id has the wrong prefix or form, a value is not
  allowed, a `batch_condition` column or the `default_embedding` key is not
  in the data, or a value has the wrong type.

`di.cellxgene_check(adata)` lists only the problems that a CELLxGENE
submission would still have:

- required fields that are missing, partial or invalid;
- an organism that CELLxGENE does not host, or more than one species in
  `organisms` (CELLxGENE allows one organism per dataset);
- raw counts that are missing (`adata.raw.X`, or `X` when there is no
  normalized matrix; CELLxGENE reads no layers) or not stored as float32;
- no `X_<name>` embedding with at least 2 dimensions;
- `var_names` that are not Ensembl ids, or that have version suffixes;
- columns that CELLxGENE adds itself when it publishes: the labels (`tissue`,
  `cell_type`, ...), `uns["organism"]` and the `feature_*` columns other
  than `feature_is_filtered`. Drop them before you submit. sclab keeps them
  so that a published file reads as is;
- names that the schema has retired (`obs["organism"]`), and personal
  information (`contributors`, `contact`).

Rules that compare fields, such as `na` for a cell line or the suspension
type of each assay, are not checked. Neither checklist raises or changes
the data.

## In a session

The step **Edit Dataset Info** (`dataset_info`) writes the fields and
records them in the History. Each entry holds only constants and column
mappings, so it stays small. A replay applies them again, and the generated
code calls `sclab.dataset_info.write`:

```python
session.run("dataset_info", {"info": {"title": "Lung atlas"}})
session.dataset_info()
# {"info": ..., "checklist": ..., "cellxgene": ..., "fields": ...,
#  "suggested": {"genome": [{"assembly": "GRCh38", ...}], ...}}
```

`suggested` holds the genome and organisms guessed from the genes (see
[Gene Annotation](gene-annotation.md)). `organisms` lists the species only,
because the genome's strain is not the cells'. With a registry that has
references, `reference` is the first one whose genomes are the guessed
genomes. When `organisms` is set and names one species with a taxon id,
`organism_ontology_term_id` comes from it. A suggested genome carries the
registry's `accession` when its assembly is a registry genome's name or
alias. They are suggestions: nothing is
written until you save them.
