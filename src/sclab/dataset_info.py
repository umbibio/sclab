"""Dataset info: a publication-oriented metadata record stored in the AnnData.

The fields reuse the names of the CELLxGENE schema 7.1.0
(https://github.com/chanzuckerberg/single-cell-curation/blob/main/schema/7.1.0/schema.md)
where it has them, at the place it puts them:

- ``obs`` columns: the per-cell fields (``tissue_ontology_term_id``,
  ``donor_id``, ...) and sclab's per-sample extras (``sample_id``,
  ``strain``, ``condition``, ...);
- ``var`` columns: ``feature_name``, ``feature_biotype``,
  ``feature_reference``, ``feature_is_filtered``;
- top-level ``uns`` keys: ``title``, ``batch_condition``,
  ``default_embedding``, ``organism_ontology_term_id``, ``organism``;
- sclab's own fields (``description``, ``genome``, ``organisms``,
  ``reference``, ``pipeline``, ``accessions``, ...) in
  ``adata.uns["sclab"]["dataset_info"]``, a JSON string (h5ad stores no
  nested mixed-type values).

An ``organisms`` item is ``{"organism", "strain"?, "taxon_id"?}``;
``taxon_id`` is the NCBI Taxonomy id as text, digits only (``"5811"``), as in
the genome registry (:mod:`sclab.genomes`).

Every field is optional: :func:`check` lists what is present, missing,
partial or invalid; :func:`cellxgene_check` what a CELLxGENE submission
would still need. Neither raises nor changes the data. Ontology terms are
plain text (checked by pattern, not looked up); any ``NCBITaxon`` organism is
allowed.

The ``*_ontology_term_id`` columns are the submission's; the label columns
(``tissue``, ``organism``, ``feature_name``, ...) are those CELLxGENE adds when
it publishes a dataset, so a published file reads as is. A submission must
not have them (:func:`cellxgene_check` says so).

Pure Python and pandas: no AnnData import (any object with ``obs``, ``var``,
``uns``, ``obsm`` works), so it runs in Pyodide.
"""

import json
import re
from dataclasses import asdict, dataclass

import pandas as pd

__all__ = [
    "FIELDS",
    "SCHEMA_URL",
    "SCHEMA_VERSION",
    "Field",
    "cellxgene_check",
    "check",
    "fields",
    "read",
    "write",
]

SCHEMA_VERSION = "7.1.0"
SCHEMA_URL = (
    "https://github.com/chanzuckerberg/single-cell-curation/blob/main/schema/"
    f"{SCHEMA_VERSION}/schema.md"
)
UNS_KEY, INFO_KEY = "sclab", "dataset_info"  # adata.uns["sclab"]["dataset_info"]
MAX_VALUES = 50  # distinct values listed by read() for a non-constant column


@dataclass(frozen=True)
class Field:
    """One dataset info field.

    ``location``: ``"obs"`` / ``"var"`` (a column), ``"uns"`` (a top-level
    key) or ``"sclab"`` (a key of ``uns["sclab"]["dataset_info"]``).
    ``type``: ``"str"``, ``"bool"``, ``"list[str]"``, ``"dict"``,
    ``"list[dict]"``, ``"dict|list[dict]"``, ``"list"``. ``ontology``: the
    term prefixes allowed (``"CVCL"``: a Cellosaurus ``CVCL_xxxx``);
    ``special``: other values allowed (``"unknown"``, ``"na"``); ``values``:
    the only values allowed; ``multi``: terms joined by ``" || "``.
    ``cellxgene``: ``"required"`` (a submission must have it), ``"optional"``,
    ``"added"`` (CELLxGENE adds it at publish time: a submission must not have
    it) or None (not in its schema). ``label_of``: the term id field this
    field is the human-readable label of.
    """

    name: str
    location: str
    label: str
    help: str = ""
    type: str = "str"
    ontology: tuple[str, ...] = ()
    special: tuple[str, ...] = ()
    values: tuple = ()
    multi: bool = False
    cellxgene: str | None = None
    label_of: str | None = None


UNKNOWN_NA = ("unknown", "na")


def _term(name, label, help, ontology, special=(), multi=False, values=()):
    """A required ontology term id field and its label (added by CELLxGENE)."""
    term = Field(
        f"{name}_ontology_term_id",
        "obs",
        f"{label} (ontology term)",
        help,
        ontology=ontology,
        special=special,
        multi=multi,
        values=values,
        cellxgene="required",
    )
    text = Field(
        name,
        "obs",
        label,
        f"The human-readable name of {term.name}",
        cellxgene="added",
        label_of=term.name,
    )
    return term, text


FIELDS: tuple[Field, ...] = (
    # obs: CELLxGENE cell metadata
    *_term("assay", "Assay", "e.g. EFO:0009922 for 10x 3' v3", ("EFO",)),
    *_term(
        "tissue",
        "Tissue",
        "UBERON (tissue, organoid); CL (primary cell culture); Cellosaurus "
        "CVCL_ (cell line); ZFA / FBbt / WBbt for zebrafish, fly, worm",
        ("UBERON", "CL", "CVCL", "ZFA", "FBbt", "WBbt"),
    ),
    Field(
        "tissue_type",
        "obs",
        "Tissue type",
        values=("tissue", "organoid", "primary cell culture", "cell line"),
        cellxgene="required",
    ),
    *_term(
        "disease",
        "Disease",
        "PATO:0000461 (normal) or MONDO terms, sorted, joined by ' || '",
        ("MONDO", "PATO"),
        multi=True,
    ),
    *_term(
        "development_stage",
        "Development stage",
        "HsapDv (human), MmusDv (mouse), UBERON (others; ZFS, FBdv, WBls "
        "for zebrafish, fly, worm); 'unknown', or 'na' for a cell line",
        ("HsapDv", "MmusDv", "UBERON", "ZFS", "FBdv", "WBls"),
        special=UNKNOWN_NA,
    ),
    *_term(
        "sex",
        "Sex",
        "PATO:0000383 female, PATO:0000384 male, PATO:0001340 hermaphrodite; "
        "'unknown', or 'na' for a cell line",
        ("PATO",),
        special=UNKNOWN_NA,
        values=("PATO:0000383", "PATO:0000384", "PATO:0001340"),
    ),
    *_term(
        "self_reported_ethnicity",
        "Self-reported ethnicity",
        "HANCESTRO / AfPO terms, sorted, joined by ' || ' (human); 'na' for "
        "other organisms and cell lines; 'unknown' if unavailable",
        ("HANCESTRO", "AfPO"),
        special=UNKNOWN_NA,
        multi=True,
    ),
    *_term(
        "cell_type",
        "Cell type",
        "CL (ZFA / FBbt / WBbt for zebrafish, fly, worm); 'unknown', or 'na' "
        "for a cell line",
        ("CL", "ZFA", "FBbt", "WBbt"),
        special=UNKNOWN_NA,
    ),
    Field(
        "donor_id",
        "obs",
        "Donor",
        "Free text identifying the individual; 'pooled', 'unknown', or 'na' "
        "for a cell line",
        cellxgene="required",
    ),
    Field(
        "suspension_type",
        "obs",
        "Suspension type",
        values=("cell", "nucleus", "na"),
        cellxgene="required",
    ),
    Field(
        "is_primary_data",
        "obs",
        "Primary data",
        "True for the canonical instance of these cells, False if reused "
        "(e.g. a meta-analysis)",
        type="bool",
        cellxgene="required",
    ),
    # obs: sclab's per-sample extras
    Field("sample_id", "obs", "Sample"),
    # the cells' strain, not the reference genome's (RH cells on ME49)
    Field("strain", "obs", "Strain", "The strain or line the cells came from"),
    Field("condition", "obs", "Condition"),
    Field("timepoint", "obs", "Timepoint"),
    Field("replicate", "obs", "Replicate"),
    # var: CELLxGENE gene metadata
    Field(
        "feature_is_filtered",
        "var",
        "Filtered from X",
        "True for the genes zeroed in X but kept in raw.X; all False without raw",
        type="bool",
        cellxgene="required",
    ),
    Field("feature_name", "var", "Gene name", "The gene symbol", cellxgene="added"),
    Field(
        "feature_biotype",
        "var",
        "Feature biotype",
        values=("gene", "spike-in"),
        cellxgene="added",
    ),
    Field(
        "feature_reference",
        "var",
        "Feature reference",
        "The gene's organism, e.g. NCBITaxon:9606; NCBITaxon:32630 for ERCC spike-ins",
        ontology=("NCBITaxon",),
        cellxgene="added",
    ),
    # uns: CELLxGENE dataset metadata
    Field(
        "organism_ontology_term_id",
        "uns",
        "Organism (ontology term)",
        "NCBITaxon, any organism, e.g. NCBITaxon:9606 human, NCBITaxon:5811 "
        "Toxoplasma gondii",
        ontology=("NCBITaxon",),
        cellxgene="required",
    ),
    Field(
        "organism",
        "uns",
        "Organism",
        "The human-readable name of organism_ontology_term_id",
        cellxgene="added",
        label_of="organism_ontology_term_id",
    ),
    Field(
        "title",
        "uns",
        "Title",
        "Describes and tells the dataset apart from others in its collection",
        cellxgene="required",
    ),
    Field(
        "batch_condition",
        "uns",
        "Batch condition",
        "The obs columns that together define the batches",
        type="list[str]",
        cellxgene="optional",
    ),
    Field(
        "default_embedding",
        "uns",
        "Default embedding",
        "The obsm key shown first, e.g. X_umap",
        cellxgene="optional",
    ),
    # sclab's own, in uns["sclab"]["dataset_info"]
    Field("description", "sclab", "Description"),
    Field(
        "genome",
        "sclab",
        "Genome",
        "The reference the reads were aligned to: "
        '{"assembly": "GRCh38", "annotation": "Ensembl 116"}, a list of them '
        'for multi-genome data (each may add "organism", "accession", the NCBI '
        'assembly accession with its version, e.g. GCA_000001405.15, and "id", '
        "a genome registry id: see sclab.genomes)",
        type="dict|list[dict]",
    ),
    Field(
        "organisms",
        "sclab",
        "Organisms",
        'The species in the sample: [{"organism": <organism id or name>, '
        '"strain": <strain id or name, optional>, "taxon_id": <NCBI Taxonomy '
        'id as text, e.g. "5811", optional>}] (see sclab.genomes); the '
        "cells' strain, not the reference's",
        type="list[dict]",
    ),
    Field(
        "reference",
        "sclab",
        "Reference",
        "The reference the reads were aligned to: a reference id of the "
        "genome registry's library (see sclab.genomes)",
    ),
    Field(
        "pipeline",
        "sclab",
        "Processing pipeline",
        '{"name": "Cell Ranger", "version": "9.0.1", "reference": "<DOI or URL>"}',
        type="dict",
    ),
    Field(
        "accessions",
        "sclab",
        "Accessions",
        '[{"db": "GEO", "id": "GSE123456"}, {"db": "SRA", "id": "SRP000001"}]',
        type="list[dict]",
    ),
    Field(
        "publication_doi", "sclab", "Publication DOI", "e.g. 10.1126/science.abl4896"
    ),
    Field("license", "sclab", "License", "e.g. CC-BY-4.0"),
    Field(
        "contributors",
        "sclab",
        "Contributors",
        'Names, or {"name", "role", "orcid"} dicts',
        type="list",
    ),
    Field("contact", "sclab", "Contact", "Who to contact about the dataset"),
)
BY_NAME = {f.name: f for f in FIELDS}

# CELLxGENE 7.1.0's organisms (descendants of the starred ones are accepted too;
# the schema lists C. elegans as NCBITaxon:6293, a typo of 6239: both accepted)
CELLXGENE_ORGANISMS = {
    "NCBITaxon:6239": "Caenorhabditis elegans",
    "NCBITaxon:6293": "Caenorhabditis elegans",
    "NCBITaxon:9483": "Callithrix jacchus",
    "NCBITaxon:7955": "Danio rerio",
    "NCBITaxon:7227": "Drosophila melanogaster",
    "NCBITaxon:9595": "Gorilla gorilla gorilla",
    "NCBITaxon:9606": "Homo sapiens",
    "NCBITaxon:9541": "Macaca fascicularis*",
    "NCBITaxon:9544": "Macaca mulatta*",
    "NCBITaxon:30608": "Microcebus murinus",
    "NCBITaxon:10090": "Mus musculus*",
    "NCBITaxon:9986": "Oryctolagus cuniculus*",
    "NCBITaxon:9598": "Pan troglodytes*",
    "NCBITaxon:10116": "Rattus norvegicus*",
    "NCBITaxon:9823": "Sus scrofa*",
}
# names CELLxGENE adds or retired: a submission must not have them
CELLXGENE_RESERVED = {
    "obs": {
        "observation_joinid": "added by CELLxGENE",
        "organism": "moved to uns in schema 6.0.0",
        "organism_ontology_term_id": "moved to uns in schema 6.0.0",
        "ethnicity": "retired in schema 3.0.0",
        "ethnicity_ontology_term_id": "retired in schema 3.0.0",
    },
    "var": {
        "feature_length": "added by CELLxGENE",
        "feature_type": "added by CELLxGENE",
    },
    "uns": {
        k: "added by CELLxGENE"
        for k in ("citation", "schema_version", "schema_reference", "is_pre_analysis")
    },
}
_EMBEDDING = re.compile(r"^X_[a-zA-Z][a-zA-Z0-9_.-]*$")
_ENSEMBL_VERSION = re.compile(r"^ENS[A-Z]*G\d+\.\d+$")


def fields() -> list[dict]:
    """The field table as JSON-able dicts (for an editor), in display order."""
    return [
        {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(f).items()}
        for f in FIELDS
    ]


# -- storage ------------------------------------------------------------------


def _record(adata) -> dict:
    raw = adata.uns.get(UNS_KEY, {}).get(INFO_KEY)
    try:
        record = json.loads(raw) if raw else {}
    except (TypeError, ValueError):
        return {}
    return record if isinstance(record, dict) else {}


def _frame(adata, location: str) -> pd.DataFrame:
    return adata.obs if location == "obs" else adata.var


def _missing(s: pd.Series):
    """Bool array: no value (NaN, None, pd.NA or an empty string)."""
    present = s[s.notna()]
    blanks = [v for v in pd.unique(present) if isinstance(v, str) and not v.strip()]
    return (s.isna() | s.isin(blanks)).to_numpy(dtype=bool)


def _plain(value):
    """A JSON type for a numpy / pandas scalar or array."""
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    return value


def _get(adata, field: Field):
    """The stored value (a Series for a column), or None if absent."""
    if field.location in ("obs", "var"):
        frame = _frame(adata, field.location)
        return frame[field.name] if field.name in frame.columns else None
    if field.location == "uns":
        return _plain(adata.uns[field.name]) if field.name in adata.uns else None
    return _record(adata).get(field.name)


def read(adata) -> dict:
    """The dataset info fields present in ``adata``, by name (JSON-able).

    A column holding one value for every cell (gene) reads as that value; any
    other as ``{"values": {value: count}, "n_values": distinct values,
    "missing": cells without one}`` (the ``MAX_VALUES`` most frequent values).
    The other fields read as stored.
    """
    out = {}
    for f in FIELDS:
        value = _get(adata, f)
        if value is None:
            continue
        if isinstance(value, pd.Series):
            miss = _missing(value)
            counts = value[~miss].astype(object).value_counts()
            if len(counts) == 1 and not miss.any():
                value = _plain(counts.index[0])
            else:
                value = {
                    "values": {str(k): int(n) for k, n in counts[:MAX_VALUES].items()},
                    "n_values": int(len(counts)),
                    "missing": int(miss.sum()),
                }
        out[f.name] = value
    return out


def _is_empty(value) -> bool:
    return value is None or (isinstance(value, (str, list, dict)) and not value)


def _type_ok(field: Field, value) -> bool:
    match field.type:
        case "str":
            return isinstance(value, str)
        case "bool":
            return isinstance(value, bool)
        case "list[str]":
            return isinstance(value, list) and all(isinstance(v, str) for v in value)
        case "dict":
            return isinstance(value, dict)
        case "list[dict]":
            return isinstance(value, list) and all(isinstance(v, dict) for v in value)
        case "dict|list[dict]":
            return isinstance(value, dict) or (
                isinstance(value, list) and all(isinstance(v, dict) for v in value)
            )
        case "list":
            return isinstance(value, list)
    return False


def _column(frame: pd.DataFrame, field: Field, spec):
    """The column ``spec`` makes: a constant, or ``{"from": column, "map":
    {value: value}}`` (without ``map``: the column's values). ``ValueError``
    if malformed."""
    where = f"{field.name}: "
    if isinstance(spec, dict):
        if set(spec) - {"from", "map"} or "from" not in spec:
            raise ValueError(where + 'a mapping is {"from": <column>, "map": {...}}')
        source = spec["from"]
        if source not in frame.columns:
            raise ValueError(where + f"no column {source!r} to map from")
        mapping = spec.get("map")
        # each distinct value mapped once (codes -1: no value)
        codes, uniques = pd.factorize(frame[source])
        values = [_plain(u) for u in uniques]
        if mapping is not None:
            if not isinstance(mapping, dict):
                raise ValueError(where + '"map" must be a dict')
            bad = [
                v for v in mapping.values() if v is not None and not _type_ok(field, v)
            ]
            if bad:
                raise ValueError(where + f"map values must be {field.type}: {bad[:3]}")
            mapping = {str(k): v for k, v in mapping.items()}  # JSON keys are text
            values = [mapping.get(str(v)) for v in values]
        if field.type == "bool":
            if not all(v is None or isinstance(v, bool) for v in values):
                raise ValueError(where + "values must be True or False")
        else:
            values = [None if v is None else str(v) for v in values]
        column = pd.Series([*values, None], dtype=object).to_numpy()[codes]
        if field.type == "str":
            return pd.Categorical(column)
        if any(v is None for v in column):
            return pd.array(column, dtype="boolean")
        return column.astype(bool)
    if not _type_ok(field, spec):
        raise ValueError(where + f"must be {field.type} or a mapping, got {spec!r}")
    if field.type == "bool":
        return pd.Series(spec, index=frame.index, dtype=bool).to_numpy()
    return pd.Categorical([spec] * len(frame), categories=[spec])


def _prepare(adata, info: dict) -> list:
    """The changes ``info`` makes, as ``(field, value)`` (None: remove);
    ``ValueError`` if a field is unknown or malformed (nothing changed)."""
    if not isinstance(info, dict):
        raise ValueError("info must be a dict of fields")
    if unknown := [k for k in info if k not in BY_NAME]:
        raise ValueError(
            f"Unknown dataset info fields {unknown}; see sclab.dataset_info.FIELDS"
        )
    changes = []
    for name, value in info.items():
        field = BY_NAME[name]
        if _is_empty(value):
            changes.append((field, None))
        elif field.location in ("obs", "var"):
            changes.append(
                (field, _column(_frame(adata, field.location), field, value))
            )
        elif not _type_ok(field, value):
            raise ValueError(f"{name}: must be {field.type}, got {value!r}")
        else:
            try:
                value = json.loads(json.dumps(value))
            except (TypeError, ValueError) as e:
                raise ValueError(f"{name}: not JSON-able: {e}") from None
            changes.append((field, value))
    return changes


def write(adata, info: dict) -> None:
    """Set dataset info fields in ``adata`` (the others are kept).

    ``info`` maps field names (see :data:`FIELDS`) to values. An ``obs`` /
    ``var`` field takes a constant for every cell (gene), e.g. ``"lung"``, or
    a mapping from an existing column, e.g. ``{"from": "sample", "map":
    {"s1": "UBERON:0002048", "s2": "UBERON:0002107"}}`` (keys are the column's
    values as text; values not mapped are left empty; without ``"map"``, the
    column's values are copied). Text columns are written as categoricals.
    None, "" or an empty list / dict removes the field.

    Raises ``ValueError`` (nothing written) for an unknown field, a value of
    the wrong type or a mapping from a missing column. Values are not
    checked against the ontologies: see :func:`check`.
    """
    changes = _prepare(adata, info)
    record = _record(adata)
    for field, value in changes:
        if field.location in ("obs", "var"):
            frame = _frame(adata, field.location)
            if value is None:
                if field.name in frame.columns:
                    del frame[field.name]
            else:
                frame[field.name] = value
        elif field.location == "uns":
            if value is None:
                adata.uns.pop(field.name, None)
            else:
                adata.uns[field.name] = value
        elif value is None:
            record.pop(field.name, None)
        else:
            record[field.name] = value
    if any(f.location == "sclab" for f, _ in changes):
        sclab = dict(adata.uns.get(UNS_KEY, {}))
        if record:
            sclab[INFO_KEY] = json.dumps(record)
        else:
            sclab.pop(INFO_KEY, None)
        adata.uns[UNS_KEY] = sclab


def written(info: dict) -> dict:
    """The locations ``write(adata, info)`` changes: ``{"obs": [...], "var":
    [...], "uns": [...]}`` (``"sclab/dataset_info"`` for sclab's fields)."""
    out = {"obs": [], "var": [], "uns": []}
    for name in info or {}:
        if field := BY_NAME.get(name):
            key = f"{UNS_KEY}/{INFO_KEY}" if field.location == "sclab" else name
            slot = "uns" if field.location == "sclab" else field.location
            if key not in out[slot]:
                out[slot].append(key)
    return {k: v for k, v in out.items() if v}


def read_from(info: dict) -> dict:
    """The ``obs`` / ``var`` columns the mappings of ``info`` read."""
    out = {"obs": [], "var": []}
    for name, value in (info or {}).items():
        field = BY_NAME.get(name)
        if field and field.location in out and isinstance(value, dict):
            if (source := value.get("from")) and source not in out[field.location]:
                out[field.location].append(source)
    return {k: v for k, v in out.items() if v}


# -- checks -------------------------------------------------------------------


def _term_ok(term: str, prefixes: tuple[str, ...]) -> bool:
    if "CVCL" in prefixes and re.fullmatch(r"CVCL_[A-Z0-9]{4,}", term):
        return True
    m = re.fullmatch(r"([A-Za-z]+):(\d+)", term)
    return bool(m) and m.group(1) in prefixes


def _value_problem(field: Field, value) -> str | None:
    """Why ``value`` is not allowed in ``field``, or None."""
    if field.type == "bool":
        return None if isinstance(value, bool) else f"{value!r} is not True / False"
    if not isinstance(value, str):
        return f"{value!r} is not text"
    if value in field.special:
        return None
    if field.ontology:
        terms = value.split(" || ") if field.multi else [value]
        if bad := [t for t in terms if not _term_ok(t, field.ontology)]:
            return f"{bad[0]!r} is not a {' / '.join(field.ontology)} term id"
        if field.multi and (terms != sorted(set(terms))):
            return f"{value!r}: terms must be unique and sorted"
    if field.values and value not in field.values:
        allowed = [*field.values, *field.special]
        return f"{value!r} is not one of {allowed}"
    return None


def _item(field: Field, status: str, message: str = "") -> dict:
    return {
        "field": field.name,
        "location": field.location,
        "status": status,
        "message": message,
    }


def _check_column(field: Field, s: pd.Series) -> dict:
    noun = "cells" if field.location == "obs" else "genes"
    miss = _missing(s)
    values = pd.unique(s[~miss].astype(object))
    problems = [p for v in values if (p := _value_problem(field, _plain(v)))]
    if problems:
        more = f" (and {len(problems) - 1} more)" if len(problems) > 1 else ""
        return _item(field, "invalid", problems[0] + more)
    if miss.all():
        return _item(field, "missing", f"no {noun} have a value")
    if miss.any():
        return _item(
            field, "partial", f"{int(miss.sum())} of {len(s)} {noun} have no value"
        )
    return _item(field, "present")


_BATCH_HINT = "the 'batch' column looks like one; add it to batch_condition"


def _check_field(adata, field: Field, registry=None) -> dict:
    value = _get(adata, field)
    if field.name == "batch_condition" and "batch" in adata.obs.columns:
        if value is None or _is_empty(value):  # only the message changes
            item = _check_field_value(adata, field, value)
            return {**item, "message": _BATCH_HINT}
    return _check_field_value(adata, field, value, registry)


def _genome_hints(genomes: list[dict], registry) -> str:
    """Hints for genome ids and assemblies the registry does not know, and
    accessions other than the registry genome's."""
    ids = {g["id"]: g for g in registry.genomes}
    names = {}  # name or alias (casefold): the first genome with it
    for g in registry.genomes:
        for n in [g["name"], *g["aliases"]]:
            names.setdefault(n.casefold(), g)
    hints = []
    for g in genomes:
        if g.get("id") is not None and g["id"] not in ids:
            hints.append(f"unknown genome id {g['id']!r}")
            continue
        known = ids.get(g.get("id")) or names.get(str(g["assembly"]).casefold())
        if known is None:
            hints.append(
                f"assembly {g['assembly']!r} is not a known genome name or alias"
            )
        elif g.get("accession") and known["accession"]:
            if g["accession"] not in (known["accession"], known["refseq_accession"]):
                hints.append(
                    f"accession {g['accession']!r} is not genome "
                    f"{known['id']!r}'s ({known['accession']})"
                )
    return "; ".join(hints)


def _strains(registry, organism: dict, strain: str | None) -> list[dict]:
    """The organism's registry strains that ``strain`` (id, name or alias)
    names."""
    return [
        s
        for s in registry.strains
        if s["organism"] == organism["id"]
        and strain in (s["id"], s["name"], *s["aliases"])
    ]


def _organism_entries(registry, items: list[dict]) -> tuple[list, list[str]]:
    """The registry organisms of ``organisms`` items (by id or name, in
    order), and the problems: an unknown organism, or a strain (by id, name
    or alias) that is not one of its organism's."""
    found, problems = [], []
    for item in items:
        name, strain = item["organism"], item.get("strain")
        o = next((o for o in registry.organisms if name in (o["id"], o["name"])), None)
        if o is None:
            problems.append(f"unknown organism {name!r}: add it to the genome registry")
            continue
        found.append(o)
        if strain and not _strains(registry, o, strain):
            problems.append(
                f"unknown strain {strain!r} of {o['name']}: add it to the genome "
                "registry's strains, or leave it out"
            )
    return found, problems


def _organisms_ok(value) -> bool:
    return isinstance(value, list) and all(
        isinstance(o, dict)
        and isinstance(o.get("organism"), str)
        and o["organism"]
        and isinstance(o.get("strain", ""), str)
        and (
            (taxon := o.get("taxon_id")) is None
            or (isinstance(taxon, str) and re.fullmatch("[0-9]+", taxon))
        )
        for o in value
    )


def _reference_hints(adata, reference: dict, registry) -> str:
    """The reference's accessions, and the organisms it has that the
    ``organisms`` field does not list (a hint only: a barnyard reference
    may have a species the sample lacks). Sample strains are never compared
    with the reference's: cells are often aligned to another strain."""
    accessions = ", ".join(a or "unknown" for a in reference["accessions"])
    hints = [f"accessions {accessions} (from the reference)"]
    organisms = _get(adata, BY_NAME["organisms"])
    if _organisms_ok(organisms) and organisms:
        listed = {o["id"] for o in _organism_entries(registry, organisms)[0]}
        names = {o["id"]: o["name"] for o in registry.organisms}
        if missing := [names[i] for i in reference["organisms"] if i not in listed]:
            hints.append(
                f"organisms does not list {', '.join(missing)} of the reference "
                "(fine if the sample has none, e.g. with a barnyard reference)"
            )
    return "; ".join(hints)


def _check_field_value(adata, field: Field, value, registry=None) -> dict:
    if value is None:
        return _item(field, "missing")
    if isinstance(value, pd.Series):
        return _check_column(field, value)
    if not _type_ok(field, value):
        return _item(field, "invalid", f"must be {field.type}, got {value!r}")
    if _is_empty(value):
        return _item(field, "invalid", "empty")
    if field.name == "batch_condition":
        if absent := [c for c in value if c not in adata.obs.columns]:
            return _item(field, "invalid", f"no obs columns {absent}")
    elif field.name == "default_embedding":
        if value not in adata.obsm:
            return _item(field, "invalid", f"no obsm key {value!r}")
    elif field.name == "genome":
        genomes = [value] if isinstance(value, dict) else value
        if not all(g.get("assembly") for g in genomes):
            return _item(field, "invalid", 'each genome needs an "assembly"')
        if not all(isinstance(g.get("id", ""), str) for g in genomes):
            return _item(field, "invalid", 'a genome "id" must be text')
        from .genomes import _ACCESSION

        for g in genomes:
            accession = g.get("accession")
            if accession is not None and not (
                isinstance(accession, str) and _ACCESSION.fullmatch(accession)
            ):
                return _item(
                    field,
                    "invalid",
                    f"accession {accession!r} is not a versioned NCBI assembly "
                    "accession (GCA_000001405.15)",
                )
        if registry is not None:  # hints only: still present
            return _item(field, "present", _genome_hints(genomes, registry))
    elif field.name == "organisms":
        if not _organisms_ok(value):
            return _item(
                field,
                "invalid",
                'each needs an "organism" (text; "strain" text; "taxon_id" '
                'digits as text, e.g. "5811", not a number)',
            )
        if registry is not None:
            found, problems = _organism_entries(registry, value)
            if problems:
                return _item(field, "invalid", "; ".join(problems))
            hints = [  # hints only: still present
                f"taxon_id {item['taxon_id']!r} is not {o['name']}'s ({o['taxon_id']})"
                for item, o in zip(value, found)
                if item.get("taxon_id")
                and o["taxon_id"]
                and item["taxon_id"] != o["taxon_id"]
                and item["taxon_id"]
                not in [s["taxon_id"] for s in _strains(registry, o, item.get("strain"))]
            ]
            return _item(field, "present", "; ".join(hints))
    elif field.name == "reference" and registry is not None:
        reference = next((r for r in registry.references if r["id"] == value), None)
        if reference is None:
            return _item(
                field,
                "invalid",
                f"unknown reference id {value!r}: add it to the genome "
                "registry's references",
            )
        return _item(field, "present", _reference_hints(adata, reference, registry))
    elif field.name == "accessions":
        if not all(a.get("db") and a.get("id") for a in value):
            return _item(field, "invalid", 'each accession needs a "db" and an "id"')
    elif field.ontology or field.values:
        if problem := _value_problem(field, value):
            return _item(field, "invalid", problem)
    return _item(field, "present")


def _safe_check(adata, field: Field, registry=None) -> dict:
    try:
        return _check_field(adata, field, registry)
    except Exception as e:  # never raises: a field that cannot be read is invalid
        return _item(field, "invalid", f"cannot be checked: {type(e).__name__}: {e}")


def check(adata, registry=None) -> list[dict]:
    """The "ready to publish" checklist: one item per field (see
    :data:`FIELDS`), ``{"field", "location", "status", "message"}``.

    ``status``: ``"present"``; ``"missing"``; ``"partial"`` (a column some
    cells, or genes, have no value in); ``"invalid"`` (an ontology term id
    with the wrong prefix or pattern, a value not allowed, a wrong type, a
    ``batch_condition`` column or ``default_embedding`` key not in the data).
    Changes nothing.

    A ``genome`` ``"accession"`` must be a versioned NCBI assembly accession
    (``GCA_`` / ``GCF_``), else the genome is ``"invalid"``.

    ``registry``: the genomes known (anything :func:`sclab.genomes.load`
    takes). With one, a ``genome`` whose ``"id"`` is not a registry genome,
    whose ``"assembly"`` is not a genome's name or alias (any case), or whose
    ``"accession"`` is not that registry genome's, gets a hint in its
    message; its status stays ``"present"``. ``organisms`` items must have
    an ``"organism"`` (and an optional ``"strain"``) of text, and an optional
    ``"taxon_id"`` of digits as text (or None); with a
    registry, an organism that is no registry organism's id or name, or a
    strain that is not one of its organism's strains (id, name or alias),
    makes it ``"invalid"``, and a ``taxon_id`` other than the registry
    organism's and the given strain's gets a hint (status still
    ``"present"``). A ``reference`` that is no registry reference's
    id is ``"invalid"``; else its message gives the accessions the reference
    derives (``"unknown"`` where its genome has none) and hints at the
    reference's organisms that ``organisms`` does not list (status still
    ``"present"``: a barnyard reference may have a species the sample has
    not). The cells' ``strain`` (and an ``organisms`` strain) is never
    compared with the genome's or the reference's: cells of one strain are
    often aligned to another strain's genome.

    Raises ``ValueError`` only for a malformed ``registry``.
    """
    if registry is not None:
        from .genomes import _as_registry

        registry = _as_registry(registry)
    return [_safe_check(adata, f, registry) for f in FIELDS]


def _problem(field: str, location: str, status: str, message: str) -> dict:
    return {"field": field, "location": location, "status": status, "message": message}


def _cellxgene_matrix(adata) -> list[dict]:
    """The raw counts: ``raw.X``, or X when there is no raw (no normalized
    matrix); positive integers stored as float32."""
    from .utils import looks_like_raw_counts

    if adata.raw is not None:
        where, X = "raw", adata.raw.X
        if list(adata.raw.var_names) != list(adata.var_names):
            return [
                _problem("raw", "raw", "invalid", "raw.var_names must equal var_names")
            ]
    else:
        where, X = "X", adata.X
    if X is None:
        return [_problem("raw", "raw", "missing", "no X: load the data first")]
    sample = X[: min(2000, X.shape[0])]  # a sample of the cells: enough to tell
    if not looks_like_raw_counts(sample):
        hint = "set adata.raw to the counts (X the normalized values)"
        if any(k in adata.layers for k in ("counts", "raw")):
            hint = "move the counts layer to adata.raw (CELLxGENE reads no layers)"
        return [_problem("raw", "raw", "missing", f"{where} is not raw counts: {hint}")]
    if str(X.dtype) != "float32":
        return [
            _problem("raw", where, "invalid", f"counts must be float32, not {X.dtype}")
        ]
    return []


def _cellxgene_embeddings(adata) -> list[dict]:
    keys = [k for k in adata.obsm if str(k).startswith("X_")]
    out = [
        _problem(
            k, "obsm", "invalid", "the suffix must match ^[a-zA-Z][a-zA-Z0-9_.-]*$"
        )
        for k in keys
        if not _EMBEDDING.match(k) or k == "X_spatial"
    ]
    two_d = [
        k
        for k in keys
        if getattr(adata.obsm[k], "ndim", 0) == 2 and adata.obsm[k].shape[1] >= 2
    ]
    if not two_d and "spatial" not in adata.obsm:
        out.append(
            _problem(
                "X_*", "obsm", "missing", "no embedding X_<name> with 2+ dimensions"
            )
        )
    for k in two_d:
        if isinstance(adata.obsm[k], pd.DataFrame) or not hasattr(
            adata.obsm[k], "dtype"
        ):
            out.append(_problem(k, "obsm", "invalid", "must be a numpy array"))
    return out


def _cellxgene_genes(adata) -> list[dict]:
    from .utils import gene_id_kind

    kind = gene_id_kind(adata.var_names)
    if kind["kind"] != "ensembl":
        return [
            _problem(
                "index",
                "var",
                "invalid",
                f"var_names must be Ensembl gene ids (they look like {kind['kind']})",
            )
        ]
    versioned = sum(
        bool(_ENSEMBL_VERSION.match(str(g))) for g in adata.var_names[:2000]
    )
    if versioned:
        return [
            _problem(
                "index", "var", "invalid", "remove the Ensembl versions (ENSG...1.2)"
            )
        ]
    return []


def cellxgene_check(adata) -> list[dict]:
    """What a CELLxGENE submission (schema 7.1.0, :data:`SCHEMA_URL`) still
    needs or must not have: the problems only, as :func:`check`'s items
    (status ``"missing"``, ``"partial"`` or ``"invalid"``; ``location`` also
    ``"raw"`` or ``"obsm"``). Empty if nothing was found.

    Covers the required fields (every cell with a value), the organism (one
    CELLxGENE supports), the optional fields' values, the columns and keys
    CELLxGENE adds itself or retired (labels such as ``tissue``,
    ``feature_name``, ``uns["organism"]``: to drop before submitting), the raw
    counts (``raw.X``, or X without a normalized matrix), the ``X_<name>``
    embeddings, Ensembl gene ids as ``var_names`` and personal information in
    sclab's ``contributors`` / ``contact``, and more than one species
    (distinct ``"organism"`` values) in ``organisms``: CELLxGENE allows one
    organism per dataset. Not covered: the cross-field rules
    (e.g. a cell line's "na" values, the assay's suspension type) and whether
    terms exist. Never raises; changes nothing.
    """
    out = []
    for f in FIELDS:
        item = _safe_check(adata, f)
        present = item["status"] != "missing"
        if f.cellxgene == "required" and item["status"] != "present":
            out.append(item)
        elif f.cellxgene == "optional" and present and item["status"] != "present":
            out.append(item)
        elif f.cellxgene == "added" and present:
            out.append(
                _item(f, "invalid", "added by CELLxGENE: drop it before submitting")
            )
        elif f.name in ("contributors", "contact") and present:
            out.append(
                _item(f, "invalid", "CELLxGENE allows no personal information: drop it")
            )
    organism = _get(adata, BY_NAME["organism_ontology_term_id"])
    if isinstance(organism, str) and _term_ok(organism, ("NCBITaxon",)):
        if organism not in CELLXGENE_ORGANISMS:
            names = sorted(set(CELLXGENE_ORGANISMS.values()))
            out.append(
                _problem(
                    "organism_ontology_term_id",
                    "uns",
                    "invalid",
                    f"{organism} is not a CELLxGENE organism ({', '.join(names)}; "
                    "* and their descendants)",
                )
            )
    organisms = _get(adata, BY_NAME["organisms"])
    if _organisms_ok(organisms) and len({o["organism"] for o in organisms}) > 1:
        out.append(
            _problem(
                "organisms",
                "sclab",
                "invalid",
                "CELLxGENE allows one organism per dataset: submit each "
                "species' cells as a dataset of its own",
            )
        )
    for location, names in CELLXGENE_RESERVED.items():
        keys = adata.uns if location == "uns" else _frame(adata, location).columns
        for name, why in names.items():
            if name in keys:
                out.append(_problem(name, location, "invalid", f"{why}: drop it"))
    for location in ("obs", "var"):
        for c in _frame(adata, location).columns:
            if str(c).startswith("__"):
                out.append(
                    _problem(c, location, "invalid", "names must not start with __")
                )
    for part in (_cellxgene_matrix, _cellxgene_embeddings, _cellxgene_genes):
        try:
            out += part(adata)
        except Exception as e:  # never raises
            name = part.__name__.removeprefix("_cellxgene_")
            out.append(
                _problem(
                    name, "", "invalid", f"cannot be checked: {type(e).__name__}: {e}"
                )
            )
    return out
