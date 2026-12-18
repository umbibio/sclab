"""Tell gene IDs (Ensembl, locus tags, FlyBase, ...) from gene symbols."""

import re
from collections import Counter

import numpy as np

# Barnyard references prefix the ids with the genome: GRCh38_ENSG..., mm10___ENSMUSG...
_ENSEMBL = re.compile(r"^(?:[A-Za-z0-9.\-]+_+)?ENS[A-Z]*[GTP]\d{6,}(\.\d+)?$")

# (pattern name, regex), first match wins
_ID_CLASSES = [
    ("Entrez", re.compile(r"^\d+$")),
    ("FlyBase", re.compile(r"^FBgn\d+$")),
    ("WormBase", re.compile(r"^WBGene\d+$")),
    ("MGI", re.compile(r"^MGI:\d+$")),
    ("HGNC", re.compile(r"^HGNC:\d+$")),
    ("Arabidopsis AGI", re.compile(r"^AT[1-5CM]G\d{5}")),
    ("yeast systematic", re.compile(r"^Y[A-P][LR]\d{3}[CW](-[A-Z])?$")),
    ("RefSeq", re.compile(r"^[NX][MR]_\d+(\.\d+)?$")),
    ("locus tags", re.compile(r"^[A-Za-z][A-Za-z0-9]*_\d{3,}(\.\d+)?$")),
]
# Tb927.1.100, LmjF.01.0010, SPAC1002.01: gene-model names are at least half digits
_GENE_MODEL = re.compile(r"^[A-Za-z]{2,}\d*\.\d+")
# AL627309.1, AC004556.1: GENCODE clone-based symbols (GenBank accession + version)
_CLONE = re.compile(r"^[A-Z]{1,2}\d{5,6}\.\d+$")


def _id_class(name: str) -> str | None:
    if _ENSEMBL.match(name):
        return "Ensembl"
    for label, rx in _ID_CLASSES:
        if rx.match(name):
            return label
    if (
        _GENE_MODEL.match(name)
        and not _CLONE.match(name)
        and sum(c.isdigit() for c in name) >= len(name) / 2
    ):
        return "locus tags"
    return None


def gene_id_kind(var_names, *, sample: int = 2000) -> dict:
    """Whether gene names are Ensembl IDs, other gene IDs or gene symbols.

    Each name of a deterministic sample (evenly spaced, or all names if there
    are fewer than ``sample``) is classed by pattern, and the majority (more
    than half) decides. Human symbols that look like ids (``C1orf112``,
    ``MT-CO1``, ``RP11-34P13.7``, ``LINC00115``, ``AL627309.1``) and mouse
    ones (``Gm12345``, ``4930562F07Rik``) are symbols.

    Returns
    -------
    dict
        ``"kind"``: ``"ensembl"`` (``ENSG...``, ``ENSMUSG...``, versions and
        barnyard genome prefixes allowed), ``"id"`` (other gene IDs: Entrez,
        FlyBase, WormBase, MGI, HGNC, Arabidopsis AGI, yeast systematic,
        RefSeq, locus tags such as ``TGME49_233460`` and ``PF3D7_0102200``,
        gene-model names such as ``Tb927.1.100`` (at least half digits); Ensembl IDs count too if
        together the ids are the majority), ``"symbol"`` or ``"mixed"``
        (no majority, or no names). ``"share"``: the fraction of the sample
        in that kind (the largest kind's for ``"mixed"``). ``"pattern"``:
        ``"Ensembl"``, or for ``"id"`` the most common id class (``"Entrez"``,
        ``"FlyBase"``, ``"WormBase"``, ``"MGI"``, ``"HGNC"``,
        ``"Arabidopsis AGI"``, ``"yeast systematic"``, ``"RefSeq"``,
        ``"locus tags"``), else None.
    """
    names = np.asarray(var_names, dtype=object)
    if len(names) > sample:
        names = names[np.unique(np.linspace(0, len(names) - 1, sample).astype(int))]
    n = len(names)
    if n == 0:
        return {"kind": "mixed", "share": 0.0, "pattern": None}
    classes = Counter(_id_class(str(name)) for name in names)
    symbols = classes.pop(None, 0)
    ids = sum(classes.values())
    if classes["Ensembl"] > n / 2:
        return {"kind": "ensembl", "share": classes["Ensembl"] / n, "pattern": "Ensembl"}
    if ids > n / 2:
        return {"kind": "id", "share": ids / n, "pattern": classes.most_common(1)[0][0]}
    if symbols > n / 2:
        return {"kind": "symbol", "share": symbols / n, "pattern": None}
    return {"kind": "mixed", "share": max(ids, symbols) / n, "pattern": None}
