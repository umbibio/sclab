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

_SYMBOL = ("gene_name", "Name", "gene")
_BIOTYPE = ("gene_biotype", "gene_type", "biotype", "ebi_biotype")
_GTF_ATTR = re.compile(r'\s*([^\s;]+)\s+(?:"([^"]*)"|([^;]*?))\s*(?:;|$)')
_VERSION = re.compile(r"\.\d+(_PAR_Y)?$")  # GENCODE: ENSG….15_PAR_Y
_SKIP_HEADERS = {"sequence-region", "FASTA"}


def _strip_version(ids: pd.Index) -> pd.Index:
    return pd.Index(ids.astype(str).str.replace(_VERSION, r"\1", regex=True))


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


def _gene_id(attrs: dict) -> str | None:
    for xref in (attrs.get("Dbxref") or attrs.get("db_xref") or "").split(","):
        if xref.startswith("GeneID:"):  # NCBI RefSeq
            return xref[len("GeneID:") :]
    if gene_id := attrs.get("gene_id"):
        return unquote(gene_id)
    if gene_id := attrs.get("ID"):  # Ensembl GFF3: gene:ENSG…; NCBI: gene-TP53
        gene_id = unquote(gene_id)
        return gene_id[5:] if gene_id.startswith(("gene:", "gene-")) else gene_id
    return None


def _first(attrs: dict, keys) -> str | None:
    return next((unquote(attrs[k]) for k in keys if attrs.get(k)), None)


def read_gene_annotation(
    path, *, feature="gene", fields=None, strip_version=False
) -> pd.DataFrame:
    """Read the genes of a GTF or GFF3 file (plain or gzip-compressed).

    The file is streamed line by line (a 1.5 GB human GTF is never loaded
    whole); only its ``feature`` rows are kept. Handles Ensembl (GTF and
    GFF3, ``ID=gene:ENSG…``), GENCODE, NCBI RefSeq (``GeneID`` from
    ``Dbxref`` / ``db_xref`` as the id, the ``gene`` attribute as the symbol)
    and VEuPathDB-style GFF3 (``ID``, optional ``Name`` and ``description``).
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
        (missing values: None).
    strip_version
        Remove versions from the ids (``ENSG00000141510.18`` becomes
        ``ENSG00000141510``), keeping the original in ``gene_id_version``.

    Returns
    -------
    DataFrame indexed by ``gene_id`` with ``symbol`` (``gene_name``,
    ``Name`` or ``gene``), ``biotype`` (``gene_biotype``, ``gene_type``,
    ``biotype`` or ``ebi_biotype``), ``description`` (if any gene has one,
    URL-decoded), ``seqid``, ``start``, ``end``, ``strand``, then ``fields``.
    Missing values are None. ``df.attrs`` holds the header's metadata lines
    (``#!genome-build``, ``#!genome-version``, ``##species``,
    ``##description``, ... keyed without the ``#!`` / ``##`` and a trailing
    colon; ``sequence-region`` lines are skipped).

    Raises
    ------
    ValueError
        If no ``feature`` row is found (e.g. not a GTF / GFF3 file).
    """
    fields = list(fields or [])
    rows, header, gff3 = [], {}, None
    is_gene = (
        (lambda t: t == "gene" or t == "pseudogene" or t.endswith("_gene"))
        if feature == "gene"
        else feature.__eq__
    )
    with _open_text(path) as lines:
        for line in lines:
            if line.startswith("#"):
                parts = line[2:].split(None, 1) if line[1:2] in ("!", "#") else None
                if parts:
                    key, value = parts[0].rstrip(":"), "".join(parts[1:]).strip()
                    if key == "FASTA":  # GFF3: sequences follow
                        break
                    if not key.startswith("#") and key not in _SKIP_HEADERS:
                        header.setdefault(key, value)
                continue
            cols = line.split("\t", 3)
            if len(cols) < 4 or not is_gene(cols[2]):
                continue
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) < 9:
                continue
            if gff3 is None:  # GFF3: key=value; GTF: key "value"
                gff3 = "=" in cols[8].split(";", 1)[0]
            attrs = (_parse_gff3_attrs if gff3 else _parse_gtf_attrs)(cols[8])
            rows.append(
                (
                    _gene_id(attrs),
                    _first(attrs, _SYMBOL),
                    _first(attrs, _BIOTYPE),
                    _first(attrs, ("description",)),
                    cols[0],
                    int(cols[3]),
                    int(cols[4]),
                    cols[6],
                    *(_first(attrs, (f,)) for f in fields),
                )
            )
    if not rows:
        raise ValueError(
            f"No {feature!r} rows in {Path(path).name}: is it a GTF or GFF3 file?"
        )
    columns = ["gene_id", "symbol", "biotype", "description"]
    columns += ["seqid", "start", "end", "strand", *fields]
    df = pd.DataFrame.from_records(rows, columns=columns).set_index("gene_id")
    if df["description"].isna().all():
        df = df.drop(columns="description")
    if strip_version:
        df.insert(0, "gene_id_version", df.index)
        df.index = _strip_version(df.index).rename("gene_id")
    df.attrs.update(header)
    return df


def attach_gene_info(
    adata,
    table,
    *,
    key=None,
    columns=("symbol", "biotype", "description"),
    use_symbols=False,
    inplace=True,
) -> dict:
    """Attach a gene table's columns (symbols, biotypes, descriptions) to
    ``adata.var``.

    The genes (``var_names``, or the ``var`` column ``key``) are matched to the
    table's ``gene_id`` (its index) or its ``symbol`` column, as given and with
    versions (``.12``) stripped from both sides' ids; the match covering the
    most genes is used (ties: ``gene_id`` first, then without stripping). A
    key listed twice in the table takes its first row.

    Parameters
    ----------
    adata
        The AnnData.
    table
        A gene table as :func:`sclab.io.read_gene_annotation` returns (any
        DataFrame indexed by gene id with a ``symbol`` column), or the path
        of a GTF / GFF3 file to read with it.
    key
        A ``var`` column to match instead of ``var_names``.
    columns
        The table's columns to add (those the table lacks are skipped).
    use_symbols
        Make the matched symbols the ``var_names`` (de-duplicated as
        ``anndata``'s ``var_names_make_unique``: ``-1``, ``-2``, ...),
        keeping the old names in ``var["gene_id"]``; unmatched genes, and
        genes without a symbol, keep their name.
    inplace
        False: change nothing, and return the new columns as ``"var"`` in
        the summary (with ``"var_names"`` for ``use_symbols``), e.g. to
        preview the match.

    Returns
    -------
    A summary: ``{"matched", "total", "on" ("gene_id", "symbol" or None if
    nothing matched), "var_key" (key), "strip_version", "columns"}`` (the
    columns added). Nothing is added if no gene matched.

    Raises
    ------
    ValueError
        If a column to add (or ``gene_id`` for ``use_symbols``) is already in
        ``adata.var``: drop it first or leave it out of ``columns``.
    """
    if not isinstance(table, pd.DataFrame):
        table = read_gene_annotation(table)
    if use_symbols and "symbol" not in table.columns:
        raise ValueError("use_symbols=True needs a 'symbol' column in the table")
    names = pd.Index(
        (adata.var_names if key is None else adata.var[key]).astype(str)
    )
    lookups = {"gene_id": table.index}
    if "symbol" in table.columns:
        lookups["symbol"] = pd.Index(table["symbol"])
    best = (0, None, False, None)  # matched, on, strip_version, positions
    for on, keys in lookups.items():
        for strip in (False, True) if on == "gene_id" else (False,):
            k, n = (_strip_version(keys), _strip_version(names)) if strip else (
                pd.Index(keys).astype(str), names
            )
            first = ~k.duplicated() & pd.notna(keys)
            if not first.any():
                continue
            pos = k[first].get_indexer(n)
            pos = np.where(pos >= 0, np.flatnonzero(first)[pos], -1)
            if (matched := int((pos >= 0).sum())) > best[0]:
                best = (matched, on, strip, pos)
    matched, on, strip, pos = best
    columns = [c for c in columns if c in table.columns] if matched else []
    summary = {
        "matched": matched,
        "total": len(names),
        "on": on,
        "var_key": key,
        "strip_version": strip,
        "columns": columns,
    }
    if not matched:
        return summary

    clash = [c for c in columns if c in adata.var.columns]
    if use_symbols and "gene_id" in adata.var.columns:
        clash.append("gene_id")
    if clash:
        raise ValueError(
            f"adata.var already has the column(s) {clash}: drop them first, "
            "or leave them out of 'columns'"
        )
    hit = pos >= 0
    new = pd.DataFrame(index=adata.var_names)
    for c in columns:
        values = table[c].to_numpy()[np.where(hit, pos, 0)].astype(object)
        values[~hit] = None
        new[c] = values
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
    for c in columns:
        adata.var[c] = new[c].to_numpy()
    if var_names is not None:
        adata.var["gene_id"] = adata.var_names.to_numpy()
        adata.var_names = var_names
    return summary


# ID patterns: (regex, evidence label, organism, genome for strain-specific ids)
_ID_PATTERNS = [
    (r"ENSG\d{6}", "ENSG", "Homo sapiens", None),
    (r"ENSMUSG\d", "ENSMUSG", "Mus musculus", None),
    (r"ENSRNOG\d", "ENSRNOG", "Rattus norvegicus", None),
    (r"ENSDARG\d", "ENSDARG", "Danio rerio", None),
    (r"ENSGALG\d", "ENSGALG", "Gallus gallus", None),
    (r"ENSSSCG\d", "ENSSSCG", "Sus scrofa", None),
    (r"ENSBTAG\d", "ENSBTAG", "Bos taurus", None),
    (r"ENSMMUG\d", "ENSMMUG", "Macaca mulatta", None),
    (r"ENSMFAG\d", "ENSMFAG", "Macaca fascicularis", None),
    (r"ENSPTRG\d", "ENSPTRG", "Pan troglodytes", None),
    (r"ENSCAFG\d", "ENSCAFG", "Canis lupus familiaris", None),
    (r"ENSXETG\d", "ENSXETG", "Xenopus tropicalis", None),
    (r"FBgn\d", "FBgn", "Drosophila melanogaster", None),
    (r"WBGene\d", "WBGene", "Caenorhabditis elegans", None),
    (r"AT[1-5CM]G\d{5}", "AT#G", "Arabidopsis thaliana", None),
    (r"Y[A-P][LR]\d{3}[WC]", "yeast ORF", "Saccharomyces cerevisiae", None),
    (r"PF3D7_\d", "PF3D7_", "Plasmodium falciparum", "3D7"),
    (r"PBANKA_\d", "PBANKA_", "Plasmodium berghei", "ANKA"),
    (r"PY17X_\d", "PY17X_", "Plasmodium yoelii", "17X"),
    (r"PVP01_\d", "PVP01_", "Plasmodium vivax", "P01"),
    (r"PKNH_\d", "PKNH_", "Plasmodium knowlesi", "H"),
    (r"TGME49_\d", "TGME49_", "Toxoplasma gondii", "ME49"),
    (r"TGGT1_\d", "TGGT1_", "Toxoplasma gondii", "GT1"),
    (r"LmjF\.\d", "LmjF.", "Leishmania major", "Friedlin"),
    (r"Tb927\.\d", "Tb927.", "Trypanosoma brucei", "TREU927"),
]
# preceded by a non-alphanumeric: barnyard ids carry a genome prefix (GRCh38_ENSG…)
_ID_REGEX = "(?<![A-Za-z0-9])(?:" + "|".join(
    f"(?P<p{i}>{p[0]})" for i, p in enumerate(_ID_PATTERNS)
) + ")"

# genome builds (case-insensitive, matched at the start) to organisms
_BUILDS = [
    (r"GRCh|hg\d", "Homo sapiens"),
    (r"GRCm|mm\d", "Mus musculus"),
    (r"mRatBN|Rnor|rn\d", "Rattus norvegicus"),
    (r"GRCz|danRer", "Danio rerio"),
    (r"GRCg|galGal|bGalGal", "Gallus gallus"),
    (r"BDGP|dm\d", "Drosophila melanogaster"),
    (r"WBcel|ce\d", "Caenorhabditis elegans"),
    (r"TAIR", "Arabidopsis thaliana"),
    (r"R64|sacCer", "Saccharomyces cerevisiae"),
    (r"Mmul|rheMac", "Macaca mulatta"),
]
_TAXIDS = {
    "9606": "Homo sapiens",
    "10090": "Mus musculus",
    "10116": "Rattus norvegicus",
    "7955": "Danio rerio",
    "9031": "Gallus gallus",
    "7227": "Drosophila melanogaster",
    "6239": "Caenorhabditis elegans",
    "3702": "Arabidopsis thaliana",
    "559292": "Saccharomyces cerevisiae",
    "4932": "Saccharomyces cerevisiae",
    "36329": "Plasmodium falciparum",
    "5811": "Toxoplasma gondii",
}
_CONFIDENCE = {"high": 0, "medium": 1, "low": 2}


def _build_organism(build: str) -> str | None:
    return next(
        (o for p, o in _BUILDS if re.match(p, build, flags=re.IGNORECASE)), None
    )


def guess_genomes(data) -> list[dict]:
    """Guess the organisms and genomes of a dataset or a gene table.

    Parameters
    ----------
    data
        An AnnData, a ``var`` DataFrame, a gene table from
        :func:`sclab.io.read_gene_annotation` (its header in ``attrs``) or a
        list of gene names / ids.

    Returns
    -------
    One record per distinct (organism, genome), most confident first:
    ``{"organism", "genome", "evidence", "confidence"}``. Evidence, by rank:

    - the table's header (``"#!genome-version"``, ``"#!genome-build"``,
      ``"##species"``): ``"high"``, ``genome`` the build;
    - the ``var["genome"]`` values (Cell Ranger, barnyard data:
      ``"GRCh38"``, ``"mm10"``): ``"high"``, ``genome`` the value, the
      organism from known builds (None if unknown);
    - gene id prefixes (``"ENSG prefix"``; the ``var_names`` and the ``var``
      columns ``gene_ids`` / ``gene_id``): ``"medium"``, or ``"low"`` for
      under 5% of the ids; ``genome`` None unless the prefix is
      strain-specific (``TGME49_``: ``"ME49"``, ``TGGT1_``: ``"GT1"``,
      ``PF3D7_``: ``"3D7"``, ...).

    A record without a genome is left out when one of the same organism has
    one. Barnyard data gives two organisms. Empty if nothing is recognized.
    """
    var = data.var if hasattr(data, "var_names") else data  # AnnData
    attrs = getattr(var, "attrs", {}) or {}
    records = []
    keys = ("genome-version", "genome-build")
    build_key = next((k for k in keys if attrs.get(k)), None)
    if build_key:
        build = attrs[build_key].split()[0]
        records.append((_build_organism(build), build, f"#!{build_key}", "high", 0))
    elif m := re.search(r"id=(\d+)", attrs.get("species", "")):
        if organism := _TAXIDS.get(m.group(1)):
            records.append((organism, None, "##species", "high", 0))

    if isinstance(var, pd.DataFrame):
        ids = [var.index.astype(str)]
        ids += [var[c].astype(str) for c in ("gene_ids", "gene_id") if c in var.columns]
        ids = pd.Series(np.concatenate([np.asarray(i) for i in ids]))
        if "genome" in var.columns:
            for g in pd.unique(var["genome"].dropna().astype(str)):
                records.append((_build_organism(g), g, "var['genome']", "high", 0))
    else:
        ids = pd.Series(list(data), dtype=object).astype(str)
    if len(ids):
        counts = ids.str.extract(_ID_REGEX).notna().sum()
        for i, (_, label, organism, genome) in enumerate(_ID_PATTERNS):
            if n := int(counts[f"p{i}"]):
                confidence = "medium" if n >= 0.05 * len(ids) else "low"
                records.append((organism, genome, f"{label} prefix", confidence, -n))

    records.sort(key=lambda r: (_CONFIDENCE[r[3]], r[4]))
    with_genome = {r[0] for r in records if r[1] is not None}
    out, seen = [], set()
    for organism, genome, evidence, confidence, _ in records:
        if (organism, genome) in seen or (genome is None and organism in with_genome):
            continue
        seen.add((organism, genome))
        out.append(
            {
                "organism": organism,
                "genome": genome,
                "evidence": evidence,
                "confidence": confidence,
            }
        )
    return out


guess_organisms = guess_genomes
