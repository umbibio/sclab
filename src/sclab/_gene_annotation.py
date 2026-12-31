"""Gene tables from genome annotations (GTF / GFF3), attaching their gene
symbols and descriptions to ``adata.var``, and guessing a dataset's genome.

Pure Python plus numpy / pandas (Pyodide-friendly). A gene table is a
DataFrame indexed by ``gene_id`` with ``symbol``, ``biotype``,
``description``, ...; :func:`attach_gene_info` takes any table of that shape,
so another source of one (e.g. an online service) needs no other change."""

import gzip
import re
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pandas as pd
from pandas.api.types import is_object_dtype, is_string_dtype

_SYMBOL = ("gene_name", "Name", "gene")
_BIOTYPE = ("gene_biotype", "gene_type", "biotype", "ebi_biotype")
_GTF_ATTR = re.compile(r'\s*([^\s;]+)\s+(?:"([^"]*)"|([^;]*?))\s*(?:;|$)')
_VERSION = re.compile(r"\.\d+(_PAR_Y)?$")  # GENCODE: ENSG….15_PAR_Y
_SKIP_HEADERS = {"sequence-region", "FASTA"}
# leading id prefixes GFF3 writers add (Ensembl: gene:, transcript:; NCBI: gene-,
# rna-, cds-): one is stripped from every gene id read, and before comparing ids
GENE_ID_PREFIXES = ("gene:", "gene-", "transcript:", "transcript-", "rna-", "cds-")
_ID_PREFIX = re.compile("^(?:" + "|".join(map(re.escape, GENE_ID_PREFIXES)) + ")")
LOCATION = ("seqid", "start", "end", "strand")
RESOLVE_STATUSES = ("same", "renamed", "ambiguous", "unknown")  # as sclab.genomes
ON_CONFLICT = ("error", "replace", "keep_both", "skip")


def _strip_version(ids: pd.Index) -> pd.Index:
    return pd.Index(ids.astype(str).str.replace(_VERSION, r"\1", regex=True))


def _strip_id_prefix(gene_id):
    """``gene_id`` without a leading :data:`GENE_ID_PREFIXES` entry (one);
    anything but text (None) as is."""
    return _ID_PREFIX.sub("", gene_id, count=1) if isinstance(gene_id, str) else gene_id


def _strip_id_prefixes(ids: pd.Index) -> pd.Index:
    return pd.Index(ids.astype(str).str.replace(_ID_PREFIX, "", n=1, regex=True))


def _open_text(path):
    with open(path, "rb") as f:
        gz = f.read(2) == b"\x1f\x8b"
    opener = gzip.open if gz else open
    return opener(path, "rt", encoding="utf-8", errors="replace")


def _parse_gtf_attrs(text: str) -> dict:
    attrs = {}
    for m in _GTF_ATTR.finditer(text):
        key, value = m.group(1), m.group(2) if m.group(2) is not None else m.group(3)
        # repeated keys (db_xref, tag) are joined as GFF3 lists them
        attrs[key] = f"{attrs[key]},{value}" if key in attrs else value
    return attrs


def _parse_gff3_attrs(text: str) -> dict:
    attrs = {}
    for item in text.split(";"):
        key, sep, value = item.partition("=")
        if sep:
            attrs[key.strip()] = value  # unquoted when read (Dbxref splits first)
    return attrs


def _gene_id(attrs: dict, strip: bool = True) -> str | None:
    for xref in (attrs.get("Dbxref") or attrs.get("db_xref") or "").split(","):
        if xref.startswith("GeneID:"):  # NCBI RefSeq
            return xref[len("GeneID:") :]
    # Ensembl GFF3: ID=gene:ENSG…; NCBI: ID=gene-TP53
    gene_id = attrs.get("gene_id") or attrs.get("ID")
    if not gene_id:
        return None
    return _strip_id_prefix(unquote(gene_id)) if strip else unquote(gene_id)


def _id_like(attr: str) -> bool:
    """An attribute holding ids: ``ID``, ``Parent`` or ``*_id`` (``gene_id``,
    ``transcript_id``), any case; its values may carry an id prefix."""
    attr = attr.lower()
    return attr in ("id", "parent") or attr.endswith("_id")


# a GFF3 row's Parent= value, found without parsing the row's attributes
_PARENT = re.compile(r"[\t;]Parent=([^;\t\r\n]*)")


def _header_item(line: str) -> tuple[str, str] | None:
    """``(key, value)`` of a ``#!key value`` / ``##key value`` line."""
    parts = line[2:].split(None, 1) if line[1:2] in ("!", "#") else None
    return (parts[0].rstrip(":"), "".join(parts[1:]).strip()) if parts else None


def _is_gene(t: str) -> bool:
    """Every gene-level type: gene, pseudogene and *_gene."""
    return t == "gene" or t == "pseudogene" or t.endswith("_gene")


def _first(attrs: dict, keys) -> str | None:
    return next((unquote(attrs[k]) for k in keys if attrs.get(k)), None)


def read_gene_annotation(
    path,
    *,
    feature="gene",
    fields=None,
    strip_version=False,
    id_attr=None,
    location=True,
    strip_prefix: bool | None = None,
    description_source=False,
) -> pd.DataFrame:
    """Read the genes of a GTF or GFF3 file (plain or gzip-compressed).

    The file is streamed line by line (a 1.5 GB human GTF is never loaded
    whole); only its ``feature`` rows are kept. Handles Ensembl (GTF and
    GFF3, ``ID=gene:ENSG…``), GENCODE, NCBI RefSeq (``GeneID`` from
    ``Dbxref`` / ``db_xref`` as the id, the ``gene`` attribute as the symbol)
    and VEuPathDB-style GFF3 (``ID``, optional ``Name`` and ``description``).
    A GFF3 gene without ``description=`` (NCBI's) takes the ``product=`` of
    the first feature under it (``Parent=``, e.g. its mRNA) that has one.
    The format is detected from the attribute column, not the file name.

    Parameters
    ----------
    path
        A local ``.gtf``, ``.gff``, ``.gff3`` file, optionally ``.gz``.
    feature
        The feature type (third column) to keep. The default ``"gene"`` keeps
        every gene-level type: ``gene``, ``pseudogene`` and ``*_gene``
        (Ensembl GFF3's ``ncRNA_gene``, VEuPathDB's ``protein_coding_gene``);
        any other value is matched exactly.
    fields
        Extra attributes to add as columns, e.g. ``["gene_version"]``
        (missing values: None); any attribute, for any ``feature``.
    strip_version
        Remove versions from the ids (``ENSG00000141510.18`` becomes
        ``ENSG00000141510``), keeping the original in ``gene_id_version``.
    id_attr
        The attribute whose value is the id (e.g. ``"locus_tag"``, ``"ID"``,
        ``"gene_name"``), URL-decoded; rows without it get a missing id.
        None: the dialect's id (above).
    location
        False: leave out the ``seqid``, ``start``, ``end`` and ``strand``
        columns.
    strip_prefix
        Strip a leading ``gene:``, ``gene-``, ``transcript:``,
        ``transcript-``, ``rna-`` or ``cds-`` (``GENE_ID_PREFIXES``) from
        the ids. None: when the id attribute holds ids (the dialect's id;
        an ``id_attr`` ``ID``, ``Parent`` or ending in ``_id``, any case),
        not for another ``id_attr`` (``Name``, ``locus_tag``).
    description_source
        True: add a ``description_source`` column after ``description``:
        ``"description"`` (the feature's own), ``"product (<type>)"`` (the
        ``product=`` of a feature of that type under it, e.g.
        ``"product (mRNA)"``), None if none.

    Returns
    -------
    DataFrame indexed by ``gene_id`` (also with ``id_attr``) with ``symbol``
    (``gene_name``, ``Name`` or ``gene``), ``biotype`` (``gene_biotype``,
    ``gene_type``, ``biotype`` or ``ebi_biotype``), ``description`` (if any
    gene has one, URL-decoded; with ``description_source``, then it),
    ``seqid``, ``start``, ``end``, ``strand``,
    then ``fields``. Missing values are None; every ``feature`` row is kept
    (a repeated id too: :func:`attach_gene_info` uses its first row).
    ``df.attrs`` holds the header's metadata lines (``#!genome-build``,
    ``#!genome-version``, ``##species``, ``##description``, ... keyed
    without the ``#!`` / ``##`` and a trailing colon; ``sequence-region``
    lines are skipped) and ``"stats"``, JSON-able: ``{"features": {type:
    rows}`` (every data row of the file, by feature type), ``"rows"`` (the
    rows kept), ``"filled": {attribute: share}`` (of the kept rows with a
    non-empty value, every attribute they have), ``"missing_ids"``,
    ``"repeated_ids"`` (kept rows whose id an earlier row has)``}``.

    Raises
    ------
    ValueError
        If no ``feature`` row is found (e.g. not a GTF / GFF3 file).
    """
    fields = list(fields or [])
    rows, header, gff3, features, filled = [], {}, None, {}, {}
    if strip_prefix is None:
        strip_prefix = _id_like(id_attr) if id_attr else True
    # GFF3 rows without a description, by their ID (no prefix): a feature
    # under one gives its product= (NCBI genes have none; their mRNAs do)
    need, sources = {}, []
    is_gene = _is_gene if feature == "gene" else feature.__eq__
    with _open_text(path) as lines:
        for line in lines:
            if line.startswith("#"):
                if item := _header_item(line):
                    key, value = item
                    if key == "FASTA":  # GFF3: sequences follow
                        break
                    if not key.startswith("#") and key not in _SKIP_HEADERS:
                        header.setdefault(key, value)
                continue
            cols = line.split("\t", 3)
            if len(cols) < 4:
                continue
            features[cols[2]] = features.get(cols[2], 0) + 1
            if not is_gene(cols[2]):
                if need and (m := _PARENT.search(line)):
                    _take_product(line, m.group(1), need, rows, sources)
                continue
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) < 9:
                continue
            if gff3 is None:  # GFF3: key=value; GTF: key "value"
                gff3 = "=" in cols[8].split(";", 1)[0]
            attrs = (_parse_gff3_attrs if gff3 else _parse_gtf_attrs)(cols[8])
            for k, v in attrs.items():
                if v:
                    filled[k] = filled.get(k, 0) + 1
            loc = (cols[0], int(cols[3]), int(cols[4]), cols[6]) if location else ()
            if id_attr:
                gene_id = _first(attrs, (id_attr,))
                gene_id = _strip_id_prefix(gene_id) if strip_prefix else gene_id
            else:
                gene_id = _gene_id(attrs, strip_prefix)
            description = _first(attrs, ("description",))
            sources.append(description and "description")
            if gff3 and not description and attrs.get("ID"):
                need.setdefault(_strip_id_prefix(unquote(attrs["ID"])), len(rows))
            rows.append(
                [
                    gene_id,
                    _first(attrs, _SYMBOL),
                    _first(attrs, _BIOTYPE),
                    description,
                    *loc,
                    *(_first(attrs, (f,)) for f in fields),
                ]
            )
    if not rows:
        raise ValueError(
            f"No {feature!r} rows in {Path(path).name}: is it a GTF or GFF3 file?"
        )
    columns = ["gene_id", "symbol", "biotype", "description"]
    columns += [*(LOCATION if location else ()), *fields]
    df = pd.DataFrame.from_records(rows, columns=columns).set_index("gene_id")
    if df["description"].isna().all():
        df = df.drop(columns="description")
    elif description_source:
        df.insert(df.columns.get_loc("description") + 1, "description_source", sources)
    if strip_version:
        ids = df.index
        df.insert(0, "gene_id_version", ids)
        df.index = _strip_version(ids).where(ids.notna(), None).rename("gene_id")
    has_id = df.index.notna()
    df.attrs.update(header)
    df.attrs["stats"] = {
        "features": features,
        "rows": len(df),
        "filled": {k: n / len(df) for k, n in filled.items()},
        "missing_ids": int((~has_id).sum()),
        "repeated_ids": int(df.index[has_id].duplicated().sum()),
    }
    return df


def _take_product(line: str, parents: str, need: dict, rows: list, sources: list):
    """A GFF3 row under a row in ``need`` (``parents``: its ``Parent=``) with
    a ``product=``: that row's description (and source); taken from need."""
    keys = [_strip_id_prefix(unquote(p)) for p in parents.split(",")]
    if not any(k in need for k in keys):
        return
    cols = line.rstrip("\r\n").split("\t")
    attrs = _parse_gff3_attrs(cols[8]) if len(cols) >= 9 else {}
    if not (product := _first(attrs, ("product",))):
        return
    for k in keys:
        if (i := need.pop(k, None)) is not None:
            rows[i][3], sources[i] = product, f"product ({cols[2]})"


def _targets(existing, columns, on_conflict) -> list[tuple[str, str]]:
    """``(table column, var column)`` per column to write: a name ``existing``
    has is replaced, raises, skipped or made ``<name>_2`` (``_3``, ...)."""
    taken, out = set(existing), []
    clash = [c for c in columns if c in taken]
    if clash and on_conflict == "error":
        raise ValueError(
            f"adata.var already has the column(s) {clash}: drop them first, leave "
            "them out of 'columns', or pass on_conflict='replace', 'keep_both' or "
            "'skip'"
        )
    for c in columns:
        target = c
        if c in taken and on_conflict == "skip":
            continue
        if c in taken and on_conflict == "keep_both":
            n = 2
            while f"{c}_{n}" in taken:
                n += 1
            target = f"{c}_{n}"
        taken.add(target)
        out.append((c, target))
    return out


def _read_gene_info(src) -> pd.DataFrame:
    """A gene table from a source: a GTF / GFF3 path read with
    :func:`read_gene_annotation` (as before); a hosted stem, a URL or a
    ``.tsv`` / ``.txt`` / ``.csv`` path read with
    :func:`sclab.genomes.read_gene_table` (a GTF / GFF3 URL downloaded and
    read as a path), its ``gene_name`` as ``symbol``, indexed by
    ``gene_id``. ``attrs["source"]``: ``src``."""
    from .genomes import _TABLE_SUFFIXES, _hosted, _source, _suffix, read_gene_table

    url = _hosted(src, "genes.tsv.gz")
    with _source(url) as local:
        if _suffix(url) in _TABLE_SUFFIXES:
            table = read_gene_table(local).rename(columns={"gene_name": "symbol"})
            if "gene_id" in table:
                table = table.set_index("gene_id")
        else:
            table = read_gene_annotation(local)
    table.attrs["source"] = str(src)
    return table


def _name_as_symbol(columns, index_name=None) -> dict:
    """``{"name": "symbol"}`` for a gene table shaped like the hosted ones (a
    ``gene_id`` and a ``name``, no ``symbol``), else ``{}``: every source's
    names go to the one ``symbol`` column."""
    has_id = index_name == "gene_id" or "gene_id" in columns
    if has_id and "name" in columns and "symbol" not in columns:
        return {"name": "symbol"}
    return {}


def _genes_mask(adata, genes) -> np.ndarray:
    """``genes`` (None: all; a ``var`` column name; a boolean mask) as a
    boolean array over the genes."""
    n = adata.n_vars
    if genes is None:
        return np.ones(n, dtype=bool)
    if isinstance(genes, str):
        if genes not in adata.var.columns:
            raise ValueError(f"genes: adata.var has no column {genes!r}")
        genes = adata.var[genes]
    values = np.asarray(genes, dtype=object).ravel()
    missing = pd.isna(values)
    if len(values) != n or not all(
        isinstance(v, (bool, np.bool_)) for v in values[~missing]
    ):
        raise ValueError(
            f"genes must be a var column name or a boolean mask of the {n} genes"
        )
    return np.where(missing, False, values).astype(bool)


def _first_value(frame, column):
    if column not in frame:
        return None
    values = frame[column].dropna()
    return str(values.iloc[0]) if len(values) else None


def _provenance(table, aliases, counts, alignment_release, genome=None) -> dict:
    """The record of a run with aliases or a genome (see
    :func:`attach_gene_info`); ``aliases`` and ``counts`` None without."""
    from .genomes import _aliases_sha, _stem_parts, gene_table_sha

    gene_source = table.attrs.get("source")
    try:
        gene_sha = gene_table_sha(table)
    except ValueError:  # no id / name column picked: not a gene table to hash
        gene_sha = None
    alias_source = None if aliases is None else aliases.attrs.get("source")
    alias_stem = _stem_parts(alias_source or "")
    gene_stem = _stem_parts(gene_source or "")
    if genome is None:  # then there are aliases
        genome = _first_value(aliases, "genome") or gene_stem.get("genome")
        genome = genome or "default"
    record = None
    if aliases is not None:
        release = _first_value(aliases, "source_release") or alias_stem.get("release")
        record = {"source": alias_source, "release": release, "n": len(aliases),
                  "sha": _aliases_sha(aliases)}  # fmt: skip
    out = {
        "genome": genome,
        "alignment_release": alignment_release,
        "gene_info": {"source": gene_source, "release": gene_stem.get("release"),
                      "n": len(table), "sha": gene_sha},
        "aliases": record,
    }  # fmt: skip
    if counts is not None:
        out["status_counts"] = counts
    return out


def _note(description, current, status, targets):
    """A description with its id change: ``"<description> · now <id>"``
    (renamed), ``"now one of A, B"`` (ambiguous: no description attached)."""
    if status == "renamed":
        if pd.isna(description) or not str(description).strip():
            return f"now {current}"
        return f"{description} · now {current}"
    if status == "ambiguous":
        return f"now one of {targets.replace(';', ', ')}"
    return description


GENE_INFO_KEY = "gene_info"  # adata.uns["sclab"]["gene_info"]: JSON text
# var column written with aliases -> resolve_gene_ids column
_STATUS_COLUMNS = {
    "gene_id_current": "gene_id",
    "gene_id_status": "status",
    "gene_id_targets": "targets",
}
GENE_GENOME = "gene_genome"  # var column: the genome= run that handled a gene
EXTRA = "extra"  # gene_genome of a sclab-reads extra sequence (gene_extra_flag)
SPLIT_KEY = "split_genomes"  # adata.uns["sclab"]["split_genomes"]: JSON text
_AUTO_KEY = object()  # attach_gene_info's key default: gene_id or var_names


def _json_record(adata, name: str) -> dict:
    """``adata.uns["sclab"][name]`` (JSON text) as a dict; {} if none."""
    import json

    try:
        return json.loads(adata.uns.get("sclab", {}).get(name) or "{}")
    except (TypeError, ValueError):
        return {}


def _tags_given(adata) -> bool:
    """Does ``var["gene_genome"]`` (if any) select a genome's genes, rather
    than record attach_gene_info's own ``genome=`` runs? It does when
    split_genomes wrote it (its record in ``uns``), or when no run of
    attach_gene_info tagged genes (no record with ``n_tagged``): then it
    came with the file (sclab-reads)."""
    if adata.uns.get("sclab", {}).get(SPLIT_KEY):
        return True
    records = _json_record(adata, GENE_INFO_KEY).values()
    return not any(isinstance(r, dict) and "n_tagged" in r for r in records)


def _id_key(adata) -> str | None:
    """``"gene_id"`` when ``var["gene_id"]`` and ``var["gene_genome"]`` came
    with the file or a split (see :func:`_tags_given`): the ids to match genes
    on (attach_gene_info's ``key`` default, gene-set matching in the steps);
    else None: ``var_names``."""
    var = adata.var.columns
    given = GENE_GENOME in var and "gene_id" in var and _tags_given(adata)
    return "gene_id" if given else None


def attach_gene_info(
    adata,
    table,
    *,
    key=_AUTO_KEY,
    id_column=None,
    columns=("symbol", "biotype", "description"),
    on_conflict="error",
    use_symbols=False,
    inplace=True,
    aliases=None,
    genes=None,
    alignment_release=None,
    genome=None,
) -> dict:
    """Attach a gene table's columns (symbols, biotypes, descriptions) to
    ``adata.var``.

    The genes (``var_names``, or the ``var`` column ``key``) are matched to the
    table's ``id_column``; by default to its ``gene_id`` (its index) or its
    ``symbol`` column, whichever covers more genes (ties: ``gene_id``). Ids
    are compared as given and with versions (``.12``) and id prefixes
    (``gene:``, ``rna-``, ...: ``GENE_ID_PREFIXES``) stripped from both
    sides (not for the default's ``symbol``); stripping is used only when it
    matches more genes, so it is the retry when nothing matches as given. A
    key listed twice in the table takes its first row; missing keys match
    nothing.

    Any other table (e.g. a CSV read with :func:`sclab.io.read_table`; one
    whose index is not named ``gene_id``) has no known id column: by default
    its index (unless a plain row number) and every text column are tried,
    and the one that matches most genes wins (ties: the first).

    Parameters
    ----------
    adata
        The AnnData.
    table
        A gene table as :func:`sclab.io.read_gene_annotation` returns, any
        other DataFrame with the gene ids in a column or its index (above), or
        the path of a GTF / GFF3 file to read with it; or a hosted table's
        stem (``"PlasmoDB-72_Pfalciparum3D7"``: its ``genes.tsv.gz``), a URL
        or a ``.tsv`` / ``.txt`` / ``.csv`` path, read with
        :func:`sclab.genomes.read_gene_table` (``gene_name`` as ``symbol``).
        In any table with a ``gene_id`` and a ``name`` but no ``symbol`` (the
        hosted tables' shape), ``name`` is read as ``symbol``, also where
        ``columns`` or ``id_column`` say ``"name"``.
    key
        A ``var`` column to match instead of ``var_names``; None:
        ``var_names``. Not given: ``"gene_id"`` if ``var`` has both
        ``gene_id`` and ``gene_genome`` as sclab-reads and
        :func:`split_genomes` write them (ids without genome prefixes; not
        when this function's own ``genome`` runs tagged the genes, see
        ``genome``), else ``var_names``. The summary's ``"var_key"`` is the
        key used.
    id_column
        The table column to match on (the index's name for the index, e.g.
        ``"gene_id"``). None: ``gene_id`` or ``symbol``, or for another
        table its index and text columns, as above.
    columns
        The table's columns to add (those the table lacks are skipped).
    on_conflict
        For a column ``adata.var`` already has: ``"error"`` (raise
        ``ValueError``, nothing changed), ``"replace"``, ``"keep_both"`` (the
        new column is named ``<name>_2``, or ``_3``, ... if taken) or
        ``"skip"`` (not added). With ``genome``, a column counts as there only
        if it holds a value for one of the run's genes.
    use_symbols
        Make the matched symbols the ``var_names`` (de-duplicated as
        ``anndata``'s ``var_names_make_unique``: ``-1``, ``-2``, ...),
        keeping the old names in ``var["gene_id"]`` (an existing one follows
        ``on_conflict``, except ``"skip"``, which raises); unmatched genes,
        and genes without a symbol, keep their name.
    inplace
        False: change nothing, and return the new columns as ``"var"`` in
        the summary (with ``"var_names"`` for ``use_symbols``), e.g. to
        preview the match.
    aliases
        A gene alias table of the table's release
        (:func:`sclab.genomes.read_gene_aliases`), or its source (a path, URL
        or hosted stem, read with it): for a dataset aligned to an older
        release. Each gene id is resolved first
        (:func:`sclab.genomes.resolve_gene_ids`, the current ids being the
        aliases' and the table's ``gene_id``, its index or id column) and the
        table is matched on the resolved id; ``var_names`` never change. Adds
        ``var`` columns ``gene_id_current`` (the resolved id, None if ambiguous
        or unknown), ``gene_id_status`` (``same``, ``renamed``, ``ambiguous``,
        ``unknown``) and ``gene_id_targets`` (the new id of a renamed gene, the
        ``";"``-joined candidates of an ambiguous one, ``""`` otherwise), as
        ``on_conflict`` says; a renamed gene's
        ``description`` becomes ``"<description> · now <new id>"``, an
        ambiguous gene gets ``"now one of A, B"`` and nothing else. Records
        the run's provenance in the summary and (``inplace``) in
        ``adata.uns["sclab"]["gene_info"]`` (JSON text: ``{genome:
        record}``).
    genes
        Only these genes (a boolean mask, or the name of a boolean ``var``
        column; missing values: False): e.g. one genome of a mixed-species
        dataset, repeating the call per genome with its own table and
        aliases. A ``var`` column written that exists keeps its values for
        the other genes (without ``genome``, pass ``on_conflict="replace"``
        for the second genome). None: all genes.
    alignment_release
        The release the dataset was aligned to, if known (e.g. ``"68"``),
        for the provenance record.
    genome
        The genome's name, for a dataset of several genomes. The run then
        handles only this genome's genes: those whose id (``var_names`` or
        ``key``; prefix, then version stripped on both sides) is in the
        table's ``gene_id`` or, with ``aliases``, among the aliases or their
        ``gene_id``. No column changes for the other genes. It tags them in the
        categorical ``var["gene_genome"]``; a gene tagged with another genome
        is skipped (the first genome keeps it). A column that is empty for all
        the handled genes is written whatever ``on_conflict`` says, so one
        call per genome needs no ``"replace"``. Also the key of the
        provenance record, which is then kept without ``aliases`` too. None:
        all genes of ``genes``, the record (with ``aliases`` only) keyed by
        the aliases' ``genome``, else the table source's stem's, else
        ``"default"``.

        When ``var["gene_genome"]`` came with the data (sclab-reads) or from
        :func:`split_genomes` (it is there, and no earlier run with
        ``genome`` tagged genes), the run instead handles exactly the genes
        tagged ``genome``, whether the table has them or not (with
        ``aliases``, one it lacks is ``unknown``), and tags nothing; the
        summary and the record then have ``"n_selected"`` (those genes) and
        ``"selected_by": "tag"`` instead of ``n_tagged`` and
        ``n_conflict``. Pass ``key="gene_id"`` (the default there) to match
        the ids without prefixes.

    Genes tagged ``"extra"`` in ``var["gene_genome"]`` (sclab-reads' extra
    sequences: markers, constructs) are skipped by every run: no column is
    written for them. With a ``gene_genome`` column, the summary (and a
    record) counts them as ``"n_extra"``.

    Returns
    -------
    A summary: ``{"matched", "total", "on" (the id column matched: ``id_column``,
    or "gene_id" or "symbol"; None if nothing matched), "var_key" (key),
    "strip_version", "columns"`` (the table columns added; with
    ``aliases``, then ``gene_id_current``, ``gene_id_status``,
    ``gene_id_targets``; with ``genome``, then ``gene_genome``), ``"added"``
    (the ``var`` columns they were written to, in the same order)``}``. Genes
    without a match get missing values (None). Nothing is added if no gene
    matched. With ``aliases``, also ``"status_counts"`` (``{status: genes}``
    of the genes considered) and ``"provenance"``: ``{"genome"`` (as the
    ``genome`` parameter), ``"alignment_release"``, ``"gene_info"`` and
    ``"aliases"`` (each ``{"source"`` (a path, URL or stem, if read from
    one), ``"release"`` (of the stem, or the aliases' ``source_release``),
    ``"n"`` (rows), ``"sha"``}``: the table's
    :func:`sclab.genomes.gene_table_sha`, the aliases' ``alias``,
    ``gene_id`` and ``kind`` hashed alike), ``"status_counts"``}``. With
    ``genome``, the summary and the provenance also have ``"n_tagged"`` (the
    genes tagged; ``"total"`` and ``status_counts`` count these) and
    ``"n_conflict"`` (its genes skipped as another genome's); without
    ``aliases``, ``"provenance"`` has ``"aliases": None`` and no
    ``status_counts``.

    Raises
    ------
    ValueError
        With ``on_conflict="error"``, if a column to add (or ``gene_id`` for
        ``use_symbols``) is already in ``adata.var``; if ``id_column`` is not
        in the table.
    """
    if on_conflict not in ON_CONFLICT:
        raise ValueError(
            f"on_conflict must be one of {ON_CONFLICT}, not {on_conflict!r}"
        )
    if not isinstance(table, pd.DataFrame):
        table = _read_gene_info(table)
    if rename := _name_as_symbol(table.columns, table.index.name):
        table = table.rename(columns=rename)
        columns = list(dict.fromkeys(rename.get(c, c) for c in columns))
        id_column = rename.get(id_column, id_column)
    if use_symbols and "symbol" not in table.columns:
        raise ValueError("use_symbols=True needs a 'symbol' column in the table")
    if genome == EXTRA:
        raise ValueError(f"genome={EXTRA!r} is reserved for extra sequences")
    has_tags = GENE_GENOME in adata.var.columns
    if key is _AUTO_KEY:  # sclab-reads' or split_genomes' columns: the ids
        key = _id_key(adata)
    names = pd.Index(
        (adata.var_names if key is None else adata.var[key]).astype(str)
    )
    mask = _genes_mask(adata, genes)
    extra = np.zeros(adata.n_vars, dtype=bool)
    if has_tags:  # never written for extra sequences
        extra = (adata.var[GENE_GENOME].astype(object) == EXTRA).to_numpy(bool)
    mask = mask & ~extra
    by_tag = genome is not None and has_tags and _tags_given(adata)
    resolved, n_conflict = None, 0
    if aliases is not None or genome is not None:
        from .genomes import _TABLE_ID_COLUMNS, _current_ids, _pick
        from .genomes import read_gene_aliases, resolve_gene_ids

        if aliases is not None and not isinstance(aliases, pd.DataFrame):
            aliases = read_gene_aliases(aliases)
        # its ids are current too: indexed by gene_id, or (read_table) a column
        has_ids = table.index.name == "gene_id" or _pick(table, _TABLE_ID_COLUMNS)
        current = _current_ids(table) if has_ids else []
        if genome is not None and not by_tag and not current and aliases is None:
            raise ValueError("genome= needs a gene table with a gene_id column")
        known = aliases
        if known is None:
            known = pd.DataFrame(columns=["alias", "gene_id"], dtype=object)
        resolved = resolve_gene_ids(names, known, genes=current)
        if by_tag:  # the genes tagged with this genome, in the table or not
            tags = adata.var[GENE_GENOME].astype(object)
            mask = mask & (tags == genome).to_numpy(bool)
        elif genome is not None:  # this genome's genes, not yet another's
            mask = mask & (resolved["status"] != "unknown").to_numpy()
            if GENE_GENOME in adata.var.columns:
                tags = adata.var[GENE_GENOME]
                other = (tags.notna() & (tags.astype(object) != genome)).to_numpy()
                n_conflict = int((mask & other).sum())
                mask = mask & ~other
        if aliases is None:
            resolved = None
    valid = mask
    if resolved is not None:
        resolved.loc[resolved["status"] == "same", "targets"] = ""
        resolved.loc[~mask, :] = None
        ids = resolved["gene_id"].to_numpy()
        valid = mask & pd.notna(ids)
        names = pd.Index(np.where(valid, ids, "").astype(str))
    if id_column is None and table.index.name == "gene_id":  # read_gene_annotation's
        lookups = {"gene_id": table.index}
        if "symbol" in table.columns:
            lookups["symbol"] = pd.Index(table["symbol"])
    elif id_column is None:  # any other table: the index, then every text column
        lookups = {}
        if not isinstance(table.index, pd.RangeIndex):
            lookups[table.index.name or "gene_id"] = table.index
        for c in table.columns:
            if is_object_dtype(table[c]) or is_string_dtype(table[c]):
                lookups.setdefault(c, pd.Index(table[c]))
    elif id_column in table.columns:
        lookups = {id_column: pd.Index(table[id_column])}
    elif id_column == table.index.name:
        lookups = {id_column: table.index}
    else:
        raise ValueError(f"No column {id_column!r} in the table")
    best = (0, None, False, None)  # matched, on, strip_version, positions
    for on, keys in lookups.items():
        strips = (False,) if id_column is None and on == "symbol" else (False, True)
        for strip in strips:
            if strip:  # id prefixes too (gene:X1 in var, X1 in the table)
                k = _strip_version(_strip_id_prefixes(pd.Index(keys)))
                n = _strip_version(_strip_id_prefixes(names))
            else:
                k, n = pd.Index(keys).astype(str), names
            first = ~k.duplicated() & pd.notna(keys)
            if not first.any():
                continue
            pos = k[first].get_indexer(n)
            pos = np.where((pos >= 0) & valid, np.flatnonzero(first)[pos], -1)
            if (matched := int((pos >= 0).sum())) > best[0]:
                best = (matched, on, strip, pos)
    matched, on, strip, pos = best
    columns = [c for c in columns if c in table.columns] if matched else []
    summary = {
        "matched": matched,
        "total": int(mask.sum()),  # the genes considered
        "on": on,
        "var_key": key,
        "strip_version": strip,
        "columns": columns,
        "added": [],
    }
    tagged = {}
    if by_tag:
        tagged = {"n_selected": int(mask.sum()), "selected_by": "tag"}
    elif genome is not None:  # nothing is written when nothing matched
        n_tagged = int(mask.sum()) if matched else 0
        tagged = {"n_tagged": n_tagged, "n_conflict": n_conflict}
    if has_tags:
        tagged["n_extra"] = int(extra.sum())
    summary.update(tagged)
    if resolved is not None or genome is not None:
        counts = None
        if resolved is not None:
            considered = resolved["status"].dropna()
            counts = {s: int((considered == s).sum()) for s in RESOLVE_STATUSES}
            summary["status_counts"] = counts
        provenance = _provenance(table, aliases, counts, alignment_release, genome)
        summary["provenance"] = {**provenance, **tagged}
    if not matched:
        return summary

    existing = adata.var.columns
    if genome is not None:  # a column empty for this run's genes is no conflict
        existing = [c for c in existing if adata.var[c][mask].notna().any()]
    if use_symbols and on_conflict == "skip" and "gene_id" in existing:
        raise ValueError(
            "adata.var already has 'gene_id', where use_symbols keeps the old "
            "names: drop it first, or pass another on_conflict than 'skip'"
        )
    status = list(_STATUS_COLUMNS) if resolved is not None else []
    to_write = [*columns, *status, *(["gene_id"] if use_symbols else [])]
    targets = _targets(existing, to_write, on_conflict)
    id_target = targets.pop()[1] if use_symbols else None
    summary["columns"] = [c for c, _ in targets]
    summary["added"] = [t for _, t in targets]
    hit = pos >= 0
    new = pd.DataFrame(index=adata.var_names)
    for c, target in targets:
        if resolved is not None and c in _STATUS_COLUMNS:
            values = resolved[_STATUS_COLUMNS[c]].to_numpy(dtype=object)
        else:
            values = table[c].to_numpy()[np.where(hit, pos, 0)].astype(object)
            values[~hit] = None
        if c == "description" and resolved is not None:
            values = np.array(
                [_note(*row) for row in zip(values, *resolved.to_numpy().T)],
                dtype=object,
            )
        partial = genes is not None or genome is not None or extra.any()
        if partial and target in adata.var.columns:  # other genes: kept
            values = np.where(mask, values, adata.var[target].to_numpy(object))
        new[target] = values
    if genome is not None and not by_tag:
        tags = np.full(adata.n_vars, None)
        if GENE_GENOME in adata.var.columns:
            tags = adata.var[GENE_GENOME].to_numpy(object)
        new[GENE_GENOME] = pd.Categorical(np.where(mask, genome, tags))
        summary["columns"].append(GENE_GENOME)
        summary["added"].append(GENE_GENOME)
    var_names = None
    if use_symbols:
        from anndata.utils import make_index_unique

        symbols = table["symbol"].to_numpy()[np.where(hit, pos, 0)]
        ok = hit & pd.notna(symbols)
        old = adata.var_names.astype(str)
        var_names = make_index_unique(pd.Index(np.where(ok, symbols, old)))
    if not inplace:
        extra = {"var_names": var_names} if use_symbols else {}
        return {**summary, "var": new, **extra}
    for target in new.columns:
        values = new[target]
        categorical = isinstance(values.dtype, pd.CategoricalDtype)
        adata.var[target] = values.values if categorical else values.to_numpy()
    if "provenance" in summary:
        _record(adata, summary["provenance"])
    if var_names is not None:
        old = adata.var_names.to_numpy(object)
        if genome is not None or extra.any():  # other genes keep their value
            kept = adata.var.get(id_target)
            old = np.where(mask, old, None if kept is None else kept.to_numpy(object))
        adata.var[id_target] = old
        adata.var_names = var_names
    return summary


def _record(adata, provenance: dict):
    """Add a run's provenance to ``adata.uns["sclab"]["gene_info"]`` (JSON
    text ``{genome: record}``); ``uns["sclab"]`` is replaced, not modified."""
    import json

    sclab = dict(adata.uns.get("sclab", {}))
    try:
        records = json.loads(sclab.get(GENE_INFO_KEY) or "{}")
    except (TypeError, ValueError):
        records = {}
    records[provenance["genome"]] = provenance
    sclab[GENE_INFO_KEY] = json.dumps(records)
    adata.uns["sclab"] = sclab


SPLIT_ON_CONFLICT = ("error", "replace", "skip")
# var columns of gene names / symbols (files', CELLxGENE's, attach_gene_info's):
# split_genomes writes no gene_name over one (but from one prefixed as the names)
NAME_COLUMNS = ("gene_name", "symbol", "gene_symbols", "Name", "feature_name")


def _split_target(prefix: str, value, registry=None):
    """A ``prefixes`` value, checked: None, ``"extra"`` or ``{"genome",
    "code"}`` (also for a plain string: the genome's code or id)."""
    if value is None or value == EXTRA:
        return value
    if isinstance(value, str) and value:
        from .genomes import find_genome

        genome = find_genome(value, registry)
        return {"genome": genome and genome["id"], "code": value}
    if (
        isinstance(value, dict)
        and set(value) == {"genome", "code"}
        and isinstance(value["code"], str)
        and value["code"]
        and (value["genome"] is None or isinstance(value["genome"], str))
    ):
        if value["code"] == EXTRA:
            raise ValueError(
                f"prefixes[{prefix!r}]: the code {EXTRA!r} is reserved: map "
                f"the prefix to {EXTRA!r} itself"
            )
        return {"genome": value["genome"], "code": value["code"]}
    raise ValueError(
        f'prefixes[{prefix!r}] must be {{"genome": <registry id or None>, '
        f'"code": <text>}}, a genome code, "{EXTRA}" or None (not a prefix), '
        f"not {value!r}"
    )


def _prefix_of(names: pd.Series, prefixes, column=None) -> pd.Series:
    """Each name's prefix among ``prefixes``, else None; ``column``: the
    genome column's values (see :func:`split_genomes`)."""
    if column is not None:
        from .genomes import _column_prefixes

        key = _column_prefixes(names, column)
        return key.where(key.isin(list(prefixes)), None)
    key = pd.Series(None, index=names.index, dtype=object)
    for p in sorted((p for p in prefixes if p), key=len, reverse=True):
        key[key.isna() & names.str.startswith(p)] = p
    if "" in prefixes:
        key[key.isna()] = ""
    return key


def _strip_column(values, key: pd.Series, targets, column=None):
    """A ``var`` column's values with their prefix stripped where it maps to
    the genome of ``key`` (each gene's prefix in var_names): ``(out,
    fallback, other)``. ``out`` is None where the gene's genome needs the
    column's prefix but its value has none (``fallback``) or has another
    genome's (``other``, a subset of ``fallback``); a gene without a genome
    keeps its value as it is (None if missing)."""
    vals = pd.Series(np.asarray(values, dtype=object))
    missing = vals.isna().to_numpy()
    own = _prefix_of(vals.where(~missing, "").astype(str), targets, column)
    own[missing] = None

    def genome(p):
        target = targets.get(p) if pd.notna(p) else None
        return target if target is None or target == EXTRA else target["code"]

    want = np.array([genome(p) for p in key], dtype=object)
    have = np.array([genome(p) for p in own], dtype=object)
    mapped = pd.notna(want)
    agree = mapped & pd.notna(have) & (want == have)
    out = vals.to_numpy(dtype=object).copy()
    out[agree] = [v[len(p) :] for v, p in zip(out[agree], own[agree])]
    out[mapped & ~agree] = None
    return out, mapped & ~agree, mapped & pd.notna(have) & ~agree


def _carries_prefixes(fallback, key, targets) -> bool:
    """Do most (over half) of the genes var_names maps to a genome have the
    same genome's prefix in a column (``fallback``: those that do not)?"""
    mapped = np.array([pd.notna(p) and targets[p] is not None for p in key])
    return bool(mapped.any() and fallback.sum() < 0.5 * mapped.sum())


def _split_extras(adata, names: pd.Series) -> np.ndarray:
    """The genes an earlier split_genomes made extra: no ``gene_extra_flag``
    (sclab-reads sets it on the file's extras) and a prefix its record maps
    to ``"extra"``."""
    record = _json_record(adata, SPLIT_KEY)
    old = record.get("prefixes", {})
    column = record.get("genome_column")
    column = adata.var[column] if column in adata.var.columns else None
    extras = [p for p, target in old.items() if target == EXTRA]
    split = _prefix_of(names, old, column).isin(extras).to_numpy(bool)
    if "gene_extra_flag" in adata.var.columns:
        split = split & adata.var["gene_extra_flag"].isna().to_numpy(bool)
    return split


def split_genomes(
    adata,
    prefixes,
    *,
    genome_column=None,
    id_column="auto",
    name_column=True,
    inplace=True,
    on_conflict="error",
) -> dict:
    """Split genome prefixes off the gene names of a combined (multi-genome)
    reference into ``var["gene_id"]`` and ``var["gene_genome"]``, the
    columns sclab-reads writes, so :func:`attach_gene_info` works the same on
    both (``genome=`` with ``key="gene_id"``, its default there).

    Parameters
    ----------
    adata
        The AnnData; ``var_names`` are not changed.
    prefixes
        ``{prefix: target}``, a prefix with its separator (``"GRCh38_"``,
        as :func:`sclab.genomes.detect_prefixes` gives them; ``""``: the
        genes without a listed prefix). A target is ``{"genome": <registry
        genome id or None>, "code": <the genome's code>}`` (the code is
        written, e.g. ``"Homo_sapiens.GRCh38"``), ``"extra"`` (extra
        sequences: markers, constructs) or None: not a prefix, the names
        unchanged and no genome. A target may also be a plain string, the
        genome's code or registry id (``"Homo_sapiens.GRCh38"``): it is
        written as given and recorded as ``{"genome", "code"}``, ``genome``
        the built-in genome :func:`sclab.genomes.find_genome` finds, else
        None.
    genome_column
        A ``var`` column naming each gene's genome (Cell Ranger's
        ``genome``). With it, a gene's prefix is its value plus the
        underscores (or the hyphen) its name has after it, ``""`` if its
        name does not start so (as ``detect_prefixes`` finds them). None:
        the longest listed prefix the name starts with, else ``""``.
    id_column
        A ``var`` column of unique gene ids, prefixed as the names are (Cell
        Ranger's ``gene_ids``, ``GRCh38_ENSG…``, when the names are symbols,
        ``GRCh38_CD3E``): ``gene_id`` is then that column without its prefix,
        and ``gene_name`` the names without theirs; the genome is still the
        names' prefix. A gene whose id lacks its genome's prefix (none, or
        another genome's: warned about) gets its ``gene_id`` from its name,
        counted in ``n_id_fallback``; a gene without a genome keeps its id as
        it is. ``"auto"`` (default): ``gene_ids`` if ``var`` has it and most
        (over half) of the genes the names map to a genome have that genome's
        prefix there; None: the names (``var_names``).
    name_column
        True (default): also write ``var["gene_name"]``, the name without its
        prefix if its target is a genome or ``"extra"``, else the name (as
        ``gene_id`` from the names, before an extra keeps its id). Not over a
        name column ``var`` already has (``gene_name``, ``symbol``,
        ``gene_symbols``, ``Name``, ``feature_name``): that one is kept, and
        the summary's ``"name_column"`` says so; except that if such a column
        (not ``gene_name``) is prefixed as the names are (over half of the
        mapped genes, the ids then being the names), ``gene_name`` is that
        column without its prefix (the column is kept; ``name_source`` names
        it; a value without its genome's prefix gives the name from the
        names). A ``gene_name`` an earlier split wrote follows
        ``on_conflict``. False: no ``gene_name``.
    inplace
        False: change nothing; return the columns as ``"var"`` in the summary.
    on_conflict
        If ``var`` already has ``gene_id`` or ``gene_genome`` (sclab-reads'
        files have them), or the ``gene_name`` an earlier split wrote:
        ``"error"`` (raise ``ValueError``), ``"replace"`` or ``"skip"``
        (write nothing; ``"added"`` is empty). A gene tagged
        ``"extra"`` keeps its ``gene_genome`` and ``gene_id``, except that
        ``"replace"`` applies the new mapping to the extras an earlier split
        made: those without ``var["gene_extra_flag"]`` (which sclab-reads
        sets on the file's extras) whose prefix that run's record maps to
        ``"extra"``.

    Returns
    -------
    A summary ``{"rows", "counts", "n_unmapped", "n_extra", "duplicates",
    "id_column", "n_id_fallback", "name_column", "name_source", "total",
    "added"}``: ``rows`` one ``{"prefix", "target", "n"}`` per
    prefix (its genes); ``counts`` ``{code: genes}`` of ``gene_genome``
    (``"extra"`` included); ``n_unmapped`` the genes without a genome;
    ``n_extra`` those tagged ``"extra"``; ``duplicates`` ``{"n",
    "examples"}``: ``n`` the genes whose ``gene_id`` repeats (genes, not
    distinct ids: two genes sharing one id count 2; warned about, not
    refused), ``examples`` up to 5 such ids; ``id_column`` the column
    ``gene_id`` came from (None: the names); ``n_id_fallback`` the genes
    whose ``gene_id`` came from the name instead; ``name_column``
    ``"gene_name"`` (written), ``"kept existing <column>"`` or None
    (``name_column=False``, or skipped); ``name_source`` the column
    ``gene_name`` came from (None: the names, or not written); ``added``
    the ``var`` columns written.

    Writes ``var["gene_id"]`` (the name without its prefix if its target is
    a genome or ``"extra"``, else the name) and the categorical
    ``var["gene_genome"]`` (the code, ``"extra"`` or missing), with
    ``name_column`` ``var["gene_name"]``, and (with ``inplace``) records the
    run in ``adata.uns["sclab"]["split_genomes"]`` (JSON text: ``prefixes``,
    ``genome_column``, ``name_column``, the summary's ``id_column``,
    ``name_source``, counts and ``added``),
    so a ``gene_genome`` column without that record came with the file.
    """
    import json
    import warnings

    if on_conflict not in SPLIT_ON_CONFLICT:
        raise ValueError(
            f"on_conflict must be one of {SPLIT_ON_CONFLICT}, not {on_conflict!r}"
        )
    if not isinstance(prefixes, dict):
        raise ValueError("prefixes must be a {prefix: target} dict")
    targets = {str(p): _split_target(p, v) for p, v in prefixes.items()}
    var = adata.var
    names = pd.Series(np.asarray(adata.var_names.astype(str), dtype=object))
    if genome_column is not None and genome_column not in var.columns:
        raise ValueError(f"genome_column: adata.var has no column {genome_column!r}")
    column = None if genome_column is None else var[genome_column]
    key = _prefix_of(names, targets, column)
    if id_column == "auto":
        id_column = "gene_ids" if "gene_ids" in var.columns else None
        auto = True
    elif id_column is not None and id_column not in var.columns:
        raise ValueError(f"id_column: adata.var has no column {id_column!r}")
    else:
        auto = False
    if id_column is not None:
        from_ids, id_fallback, id_other = _strip_column(
            var[id_column], key, targets, column
        )
        if auto and not _carries_prefixes(id_fallback, key, targets):
            id_column = None
    # a gene_name an earlier split wrote is its own, not the file's names
    mine = "gene_name" in _json_record(adata, SPLIT_KEY).get("added", ())
    kept_names = [c for c in NAME_COLUMNS if c in var.columns]
    if mine:
        kept_names = [c for c in kept_names if c != "gene_name"]
    name_source = from_names = None
    if name_column and "gene_name" not in kept_names:  # never over the file's
        for c in kept_names:  # one prefixed as the names (ids) are
            stripped, fallback, _ = _strip_column(var[c], key, targets, column)
            if _carries_prefixes(fallback, key, targets):
                name_source, from_names = c, stripped
                break
    write_name = bool(name_column) and (not kept_names or name_source is not None)
    ours = ("gene_id", GENE_GENOME, *(("gene_name",) if write_name else ()))
    existing = [c for c in ours if c in var.columns]
    if existing and on_conflict == "error":
        raise ValueError(
            f"adata.var already has {existing} (as sclab-reads writes them, or "
            "an earlier split): pass on_conflict='replace' to overwrite them "
            "(the file's 'extra' genes keep theirs), or 'skip'"
        )
    ids = names.to_numpy(dtype=object).copy()
    tags = np.full(len(names), None, dtype=object)
    rows = []
    for p, target in targets.items():
        sel = (key == p).to_numpy(bool)
        rows.append({"prefix": p, "target": target, "n": int(sel.sum())})
        if target is not None:
            ids[sel] = names[sel].str[len(p) :].to_numpy(dtype=object)
            tags[sel] = target if target == EXTRA else target["code"]
    gene_names = ids.copy()  # before an extra keeps its id
    if from_names is not None:
        use = pd.notna(from_names)
        gene_names[use] = from_names[use]
    n_id_fallback = 0
    if id_column is not None:
        use = pd.notna(from_ids)
        ids[use] = from_ids[use]
        n_id_fallback = int(id_fallback.sum())
        if n_other := int(id_other.sum()):
            examples = ", ".join(names[id_other].head(5))
            warnings.warn(
                f"{n_other} genes' {id_column} prefix names another genome than "
                f"their name's; their gene_id comes from the name, e.g. {examples}",
                stacklevel=2,
            )
    if GENE_GENOME in var.columns:  # an extra sequence keeps its tag and id
        kept = (var[GENE_GENOME].astype(object) == EXTRA).to_numpy(bool)
        if on_conflict == "replace":  # but not one an earlier split chose
            kept = kept & ~_split_extras(adata, names)
        tags[kept] = EXTRA
        if "gene_id" in var.columns:
            ids[kept] = var["gene_id"].to_numpy(dtype=object)[kept]
    codes = [t if t == EXTRA else t["code"] for t in targets.values() if t]
    if (tags == EXTRA).any():
        codes.append(EXTRA)
    categories = list(dict.fromkeys(codes))
    genome = pd.Categorical(tags, categories=categories)
    repeated = pd.Series(ids).duplicated(keep=False).to_numpy()
    duplicates = {"n": int(repeated.sum()),
                  "examples": list(dict.fromkeys(ids[repeated]))[:5]}  # fmt: skip
    counts = pd.Series(tags[pd.notna(tags)]).value_counts()
    summary = {
        "rows": rows,
        "counts": {str(c): int(counts.get(c, 0)) for c in categories},
        "n_unmapped": int(pd.isna(tags).sum()),
        "n_extra": int((tags == EXTRA).sum()),
        "duplicates": duplicates,
        "id_column": id_column,
        "n_id_fallback": n_id_fallback,
        "name_column": None,
        "name_source": None,
        "total": len(names),
        "added": [],
    }
    if name_column and kept_names and not write_name:
        summary["name_column"] = f"kept existing {kept_names[0]}"
    if duplicates["n"]:
        warnings.warn(
            f"{duplicates['n']} genes share a gene_id after splitting the "
            f"prefixes, e.g. {', '.join(map(str, duplicates['examples']))}",
            stacklevel=2,
        )
    if existing and on_conflict == "skip":
        return summary
    summary["added"] = ["gene_id", GENE_GENOME]
    new = pd.DataFrame({"gene_id": ids, GENE_GENOME: genome}, index=adata.var_names)
    if write_name:
        summary["added"].append("gene_name")
        summary["name_column"] = "gene_name"
        summary["name_source"] = name_source
        new["gene_name"] = gene_names
    if not inplace:
        return {**summary, "var": new}
    adata.var["gene_id"] = ids
    adata.var[GENE_GENOME] = genome
    if write_name:
        adata.var["gene_name"] = gene_names
    sclab = dict(adata.uns.get("sclab", {}))
    record = {"prefixes": targets, "genome_column": genome_column,
              "name_column": bool(name_column)}  # fmt: skip
    skip = ("name_column", "total")  # the param, not the summary's
    record |= {k: v for k, v in summary.items() if k not in skip}
    sclab[SPLIT_KEY] = json.dumps(record)
    adata.uns["sclab"] = sclab
    return summary


_CONFIDENCE = {"high": 0, "medium": 1, "low": 2}


def guess_genomes(data, registry=None) -> list[dict]:
    """Guess the organisms and reference genomes of a dataset or a gene table.

    The genome is the reference the reads were aligned to (or the gene table
    describes), told by its gene-id prefixes or build names; it is not the
    strain of the cells. A strain genome is a reference assembly named after
    the strain it was built from: RH-strain cells aligned to the ME49 genome
    give ``"ME49"``. Record the cells' strain in the dataset info
    (``strain``), not here.

    Parameters
    ----------
    data
        An AnnData, a ``var`` DataFrame, a gene table from
        :func:`sclab.io.read_gene_annotation` (its header in ``attrs``) or a
        list of gene names / ids.
    registry
        The organisms and genomes to recognize (see :mod:`sclab.genomes`):
        None for the built-ins, or anything :func:`sclab.genomes.load` takes
        (user entries, merged over the built-ins, come first).

    Returns
    -------
    One record per distinct (organism, genome), most confident first:
    ``{"organism", "genome", "evidence", "confidence"}``, and with a
    ``registry`` also ``"genome_id"`` (the id of the genome entry that
    matched; None for a taxon id or an unknown build). Evidence, by rank:

    - the table's header (``"#!genome-version"``, ``"#!genome-build"``,
      ``"##species"``): ``"high"``, ``genome`` the build;
    - the ``var["genome"]`` values (Cell Ranger, barnyard data:
      ``"GRCh38"``, ``"mm10"``): ``"high"``, ``genome`` the value, the
      organism from the genomes' ``build_regex`` (None if none matches);
    - gene id prefixes (``"ENSG prefix"``; the ``var_names`` and the ``var``
      columns ``gene_ids`` / ``gene_id``): ``"medium"``, or ``"low"`` for
      under 5% of the ids; ``genome`` None for an organism-level genome
      entry (Ensembl ids), else its name (assembly-specific prefixes:
      ``TGME49_``: ``"ME49"``, ``TGGT1_``: ``"GT1"``, ``PF3D7_``: ``"3D7"``).

    Each id is counted once, for the first id pattern that matches it (in
    the registry's order: user entries before built-ins), so a user genome
    with a built-in's prefix takes its ids and the built-in is not reported.
    Builds and taxon ids also go to the first entry that matches (a strain's
    taxon id, e.g. 3D7's 36329, to the strain's organism). A record
    without a genome is left out when one of the same organism has one.
    Barnyard data gives two organisms. Empty if nothing is recognized.
    """
    from .genomes import _as_registry, _build_genome, _id_regex, _taxon_organism

    reg = _as_registry(registry)

    def build_record(build, evidence):
        g = _build_genome(reg, build)
        organism = g["organism_name"] if g else None
        return (organism, build, evidence, "high", 0, g["id"] if g else None)

    var = data.var if hasattr(data, "var_names") else data  # AnnData
    attrs = getattr(var, "attrs", {}) or {}
    records = []
    keys = ("genome-version", "genome-build")
    build_key = next((k for k in keys if attrs.get(k)), None)
    if build_key:
        records.append(build_record(attrs[build_key].split()[0], f"#!{build_key}"))
    elif m := re.search(r"id=(\d+)", attrs.get("species", "")):
        if organism := _taxon_organism(reg, m.group(1)):
            records.append((organism["name"], None, "##species", "high", 0, None))

    if isinstance(var, pd.DataFrame):
        ids = [var.index.astype(str)]
        ids += [var[c].astype(str) for c in ("gene_ids", "gene_id") if c in var.columns]
        ids = pd.Series(np.concatenate([np.asarray(i) for i in ids]))
        if "genome" in var.columns:
            for g in pd.unique(var["genome"].dropna().astype(str)):
                records.append(build_record(g, "var['genome']"))
    else:
        ids = pd.Series(list(data), dtype=object).astype(str)
    patterns = [(g, p) for g in reg.genomes for p in g["id_patterns"]]
    if len(ids) and patterns:
        regex = _id_regex([p for _, p in patterns])
        counts = ids.str.extract(regex).notna().sum()
        for i, (g, p) in enumerate(patterns):
            if n := int(counts[f"p{i}"]):
                confidence = "medium" if n >= 0.05 * len(ids) else "low"
                genome = None if g["organism_level"] else g["name"]
                evidence = f"{p['label']} prefix"
                records.append(
                    (g["organism_name"], genome, evidence, confidence, -n, g["id"])
                )

    records.sort(key=lambda r: (_CONFIDENCE[r[3]], r[4]))
    with_genome = {r[0] for r in records if r[1] is not None}
    out, seen = [], set()
    for organism, genome, evidence, confidence, _, genome_id in records:
        if (organism, genome) in seen or (genome is None and organism in with_genome):
            continue
        seen.add((organism, genome))
        record = {
            "organism": organism,
            "genome": genome,
            "evidence": evidence,
            "confidence": confidence,
        }
        if registry is not None:
            record["genome_id"] = genome_id
        out.append(record)
    return out


guess_organisms = guess_genomes
