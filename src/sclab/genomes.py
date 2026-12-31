"""A registry of organisms, strains, genomes (assemblies) and annotation releases.

sclab owns the JSON format (version 2) and the built-in entries
(:func:`presets`); an app keeps the user's own entries and passes them in
explicitly (:func:`load`). There is no module-level state to register into:
a result depends only on the registry it was given, so History replays and
generated code reproduce it.

The hierarchy: species (``organisms``) -> ``strains`` -> reference assemblies
(``genomes``, with an NCBI ``accession``) -> ``annotations`` (releases). A
genome's ``strain`` is the strain its assembly was built from, not the strain
of a sample aligned to it: RH-strain cells are often aligned to ME49.

Format v2 (plain JSON; every entry has an ``id`` unique within its section,
references between entries use ids, ``name`` is only for display)::

    {"version": 2,
     "organisms":   [{"id", "name", "taxon_id"?: str | None}],
     "strains":     [{"id", "name", "organism": <organism id>,
                      "taxon_id"?: str | None, "aliases"?: [str]}],
     "genomes":     [{"id", "name", "organism": <organism id>,
                      "strain"?: <strain id>, "accession"?: "GCA_000006565.2",
                      "refseq_accession"?: "GCF_000006565.2",
                      "aliases"?: [str], "build_regex"?: str,
                      "id_patterns"?: [{"prefix": "TGME49_"} | {"regex": "..."},
                                       each with an optional "label"],
                      "organism_level"?: bool, "source"?: str}],
     "annotations": [{"id", "genome": <genome id>, "release", "date"?,
                      "source"?, "url"?, "table"?}],
     "references":  [{"id", "name",
                      "components": [{"genome": <genome id>,
                                      "annotation"?: <annotation id> | None}],
                      "extras"?: [{"id", "name"?, "flag"?: "marker" |
                                   "construct" | None, "genes"?: [str]}]}]}

- ``taxon_id``: NCBI Taxonomy, as text: the species for an organism, the
  strain (or isolate) for a strain, where NCBI has one.
- ``strain``: of the genome's organism. ``accession``: an NCBI assembly
  accession with its version (``GCA_`` GenBank, preferred, or ``GCF_``
  RefSeq); ``refseq_accession``: the paired ``GCF_`` one.
- ``prefix``: matches gene ids that start with it, followed by a digit
  (``TGME49_`` matches ``TGME49_200010``), also after a non-alphanumeric
  character (barnyard ids such as ``GRCh38_ENSG…``). ``regex``: any regular
  expression, matched the same way (same guard, ``re.search``).
- ``build_regex``: a build name (``var["genome"]``, an annotation's
  ``#!genome-version``) matching it at its start, case-insensitive, belongs
  to this genome.
- ``organism_level``: the genome stands for the organism's gene ids in any
  assembly (Ensembl's ``ENSG…``, FlyBase's ``FBgn…``): guessing reports the
  organism without a genome. Such entries have no ``strain`` or
  ``accession``. Strain-specific gene ids (``ME49``: ``TGME49_…``) belong to
  one assembly, and guessing reports its name as the genome.
- ``references``: what reads were aligned to, a library entry: one or more
  genome components (distinct genomes, each with an optional annotation of
  that genome) and optional extra sequences (transgenes, selection markers,
  GFP), listed by their gene ids only (the registry stores no files). An
  extra's ``flag`` marks it as a ``"marker"`` or a ``"construct"``. The
  section is optional (still version 2); there are no built-in references.
- ``table`` (an annotation's): where its gene table is, as text (a path or
  URL of a GTF / GFF3 or a TSV / CSV table). :func:`assign_components`
  never reads it: the caller loads the table (e.g. with
  :func:`read_gene_source`) and passes it as ``gene_tables``.

Format v1 (no ``strains``, no ``strain`` / ``accession`` /
``refseq_accession`` in genomes; an organism could carry a ``strain`` name)
still loads: see :func:`load`.

Built-in ids start with ``builtin:`` and never change.

Pure Python (stdlib only at import), so it loads fast and runs in Pyodide.
"""

import copy
import functools
import gzip
import hashlib
import io
import itertools
import json
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "Registry",
    "assign_components",
    "assign_summary",
    "count_matches",
    "detect_prefixes",
    "find_genome",
    "gene_table_sha",
    "gtf_gene_ids",
    "gtf_genes",
    "load",
    "presets",
    "read_gene_aliases",
    "read_gene_source",
    "read_gene_table",
    "resolve_gene_ids",
    "sniff_annotation",
    "source_holds",
]

VERSION = 2
BUILTIN = "builtin:"
# a gene id pattern must not follow a letter or digit: barnyard ids carry a
# genome prefix (GRCh38_ENSG…)
GUARD = "(?<![A-Za-z0-9])"

# -- built-in entries ---------------------------------------------------------

# (slug, name, NCBI taxon id). Ids: NCBI Taxonomy, verified on 2026-12-24
# (https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=taxonomy&id=<id>).
# Species rank, except the dog (NCBI ranks it a subspecies)
_ORGANISMS = [
    ("homo-sapiens", "Homo sapiens", "9606"),
    ("mus-musculus", "Mus musculus", "10090"),
    ("rattus-norvegicus", "Rattus norvegicus", "10116"),
    ("danio-rerio", "Danio rerio", "7955"),
    ("gallus-gallus", "Gallus gallus", "9031"),
    ("sus-scrofa", "Sus scrofa", "9823"),
    ("bos-taurus", "Bos taurus", "9913"),
    ("macaca-mulatta", "Macaca mulatta", "9544"),
    ("macaca-fascicularis", "Macaca fascicularis", "9541"),
    ("pan-troglodytes", "Pan troglodytes", "9598"),
    ("canis-lupus-familiaris", "Canis lupus familiaris", "9615"),
    ("xenopus-tropicalis", "Xenopus tropicalis", "8364"),
    ("drosophila-melanogaster", "Drosophila melanogaster", "7227"),
    ("caenorhabditis-elegans", "Caenorhabditis elegans", "6239"),
    ("arabidopsis-thaliana", "Arabidopsis thaliana", "3702"),
    ("saccharomyces-cerevisiae", "Saccharomyces cerevisiae", "4932"),
    ("plasmodium-falciparum", "Plasmodium falciparum", "5833"),
    ("plasmodium-berghei", "Plasmodium berghei", "5821"),
    ("plasmodium-yoelii", "Plasmodium yoelii", "5861"),
    ("plasmodium-vivax", "Plasmodium vivax", "5855"),
    ("plasmodium-knowlesi", "Plasmodium knowlesi", "5850"),
    ("toxoplasma-gondii", "Toxoplasma gondii", "5811"),
    ("leishmania-major", "Leishmania major", "5664"),
    ("trypanosoma-brucei", "Trypanosoma brucei", "5691"),
]
# the strains built-in assemblies were built from: (slug, name, organism slug,
# NCBI taxon id of the strain or isolate, verified on 2026-12-24; None: none).
# builtin:saccharomyces-cerevisiae-s288c was an organism in format v1
_STRAINS = [
    ("saccharomyces-cerevisiae-s288c", "S288C", "saccharomyces-cerevisiae", "559292"),
    ("plasmodium-falciparum-3d7", "3D7", "plasmodium-falciparum", "36329"),
    ("plasmodium-berghei-anka", "ANKA", "plasmodium-berghei", "5823"),
    ("plasmodium-yoelii-17x", "17X", "plasmodium-yoelii", "1323249"),
    ("plasmodium-vivax-p01", "P01", "plasmodium-vivax", None),
    ("plasmodium-knowlesi-h", "H", "plasmodium-knowlesi", "5851"),
    ("toxoplasma-gondii-me49", "ME49", "toxoplasma-gondii", "508771"),
    ("toxoplasma-gondii-gt1", "GT1", "toxoplasma-gondii", "507601"),
    ("leishmania-major-friedlin", "Friedlin", "leishmania-major", "347515"),
    ("trypanosoma-brucei-treu927", "TREU927", "trypanosoma-brucei", "185431"),
]
# NCBI assembly accessions (GenBank, RefSeq) of the built-in assemblies, each
# checked on 2026-12-24 for its assembly name, organism and strain
# (https://www.ncbi.nlm.nih.gov/datasets/genome/<accession>/). The version is
# the one the entry names: GRCh38 is GCA_000001405.15, its patches (GRCh38.p14:
# GCA_000001405.29) are other versions. Strain genomes: the assembly whose
# NCBI genes carry the entry's gene-id prefix
_ACCESSIONS = {
    "GRCh38": ("GCA_000001405.15", "GCF_000001405.26"),
    "GRCh37": ("GCA_000001405.1", "GCF_000001405.13"),
    "GRCm39": ("GCA_000001635.9", "GCF_000001635.27"),
    "GRCm38": ("GCA_000001635.2", "GCF_000001635.20"),
    "mRatBN7.2": ("GCA_015227675.2", "GCF_015227675.2"),
    "GRCz11": ("GCA_000002035.4", "GCF_000002035.6"),
    "BDGP6": ("GCA_000001215.4", "GCF_000001215.4"),  # NCBI: Release 6 plus ISO1 MT
    "WBcel235": ("GCA_000002985.3", "GCF_000002985.6"),
    "TAIR10": ("GCA_000001735.1", "GCF_000001735.3"),  # TAIR10.1: GCA_000001735.2
    "R64": ("GCA_000146045.2", "GCF_000146045.2"),
    "Mmul_10": ("GCA_003339765.3", "GCF_003339765.1"),
    "3D7": ("GCA_000002765.3", "GCF_000002765.6"),
    "ANKA": ("GCA_900002375.2", "GCF_900002375.2"),
    "17X": ("GCA_900002385.2", "GCF_900002385.2"),
    "P01": ("GCA_900093555.2", None),
    "H": ("GCA_000006355.3", "GCF_000006355.2"),
    "ME49": ("GCA_000006565.2", "GCF_000006565.2"),
    "GT1": ("GCA_000149715.2", None),
    "Friedlin": ("GCA_000002725.2", "GCF_000002725.2"),
    "TREU927": ("GCA_000002445.1", "GCF_000002445.2"),
}
# named assemblies: (name, organism slug, aliases, strain slug or None); their
# build_regex is the name or an alias (each a subset of the organism-level
# entry's below)
_ASSEMBLIES = [
    ("GRCh38", "homo-sapiens", ["hg38"], None),
    ("GRCh37", "homo-sapiens", ["hg19"], None),
    ("GRCm39", "mus-musculus", ["mm39"], None),
    ("GRCm38", "mus-musculus", ["mm10"], None),
    ("mRatBN7.2", "rattus-norvegicus", ["rn7"], None),
    ("GRCz11", "danio-rerio", ["danRer11"], None),
    ("BDGP6", "drosophila-melanogaster", ["dm6"], None),
    ("WBcel235", "caenorhabditis-elegans", ["ce11"], None),
    ("TAIR10", "arabidopsis-thaliana", [], None),
    ("R64", "saccharomyces-cerevisiae", ["sacCer3"], "saccharomyces-cerevisiae-s288c"),
    ("Mmul_10", "macaca-mulatta", ["rheMac10"], None),
]
# organism-level gene ids: (organism slug, source, build regex, id patterns: a
# prefix, or (regex, label)); id builtin:<slug>-<source>
_ORGANISM_LEVEL = [
    ("homo-sapiens", "Ensembl", r"GRCh|hg\d", [(r"ENSG\d{6}", "ENSG")]),
    ("mus-musculus", "Ensembl", r"GRCm|mm\d", ["ENSMUSG"]),
    ("rattus-norvegicus", "Ensembl", r"mRatBN|Rnor|rn\d", ["ENSRNOG"]),
    ("danio-rerio", "Ensembl", r"GRCz|danRer", ["ENSDARG"]),
    ("gallus-gallus", "Ensembl", r"GRCg|galGal|bGalGal", ["ENSGALG"]),
    ("sus-scrofa", "Ensembl", None, ["ENSSSCG"]),
    ("bos-taurus", "Ensembl", None, ["ENSBTAG"]),
    ("macaca-mulatta", "Ensembl", r"Mmul|rheMac", ["ENSMMUG"]),
    ("macaca-fascicularis", "Ensembl", None, ["ENSMFAG"]),
    ("pan-troglodytes", "Ensembl", None, ["ENSPTRG"]),
    ("canis-lupus-familiaris", "Ensembl", None, ["ENSCAFG"]),
    ("xenopus-tropicalis", "Ensembl", None, ["ENSXETG"]),
    ("drosophila-melanogaster", "FlyBase", r"BDGP|dm\d", ["FBgn"]),
    ("caenorhabditis-elegans", "WormBase", r"WBcel|ce\d", ["WBGene"]),
    ("arabidopsis-thaliana", "TAIR", r"TAIR", [(r"AT[1-5CM]G\d{5}", "AT#G")]),
    (
        "saccharomyces-cerevisiae",
        "SGD",
        r"R64|sacCer",
        [(r"Y[A-P][LR]\d{3}[WC]", "yeast ORF")],
    ),
]
# strain genomes, assemblies with strain-specific gene ids: (name, prefix,
# strain slug); the organism is the strain's
_STRAIN_GENOMES = [
    ("3D7", "PF3D7_", "plasmodium-falciparum-3d7"),
    ("ANKA", "PBANKA_", "plasmodium-berghei-anka"),
    ("17X", "PY17X_", "plasmodium-yoelii-17x"),
    ("P01", "PVP01_", "plasmodium-vivax-p01"),
    ("H", "PKNH_", "plasmodium-knowlesi-h"),
    ("ME49", "TGME49_", "toxoplasma-gondii-me49"),
    ("GT1", "TGGT1_", "toxoplasma-gondii-gt1"),
    ("Friedlin", "LmjF.", "leishmania-major-friedlin"),
    ("TREU927", "Tb927.", "trypanosoma-brucei-treu927"),
]


def _accession_keys(name: str, strain: str | None) -> dict:
    accession, refseq = _ACCESSIONS[name]
    strain = BUILTIN + strain if strain else None
    return {"strain": strain, "accession": accession, "refseq_accession": refseq}


def _preset_data() -> dict:
    """The built-in entries in the v2 format (not normalized). The genomes'
    order is the guessing order: named assemblies, organism-level, strains."""
    organisms = [
        {"id": BUILTIN + slug, "name": name, "taxon_id": taxon_id}
        for slug, name, taxon_id in _ORGANISMS
    ]
    strains = [
        {"id": BUILTIN + slug, "name": name, "organism": BUILTIN + organism,
         "taxon_id": taxon_id}
        for slug, name, organism, taxon_id in _STRAINS
    ]  # fmt: skip
    genomes = [
        {
            "id": BUILTIN + name,
            "name": name,
            "organism": BUILTIN + organism,
            **_accession_keys(name, strain),
            "aliases": aliases,
            "build_regex": "|".join(re.escape(n) for n in [name, *aliases]),
        }
        for name, organism, aliases, strain in _ASSEMBLIES
    ]
    names = {slug: name for slug, name, _ in _ORGANISMS}
    for slug, source, build_regex, patterns in _ORGANISM_LEVEL:
        genomes.append(
            {
                "id": f"{BUILTIN}{slug}-{source.lower()}",
                "name": f"{names[slug]} ({source})",
                "organism": BUILTIN + slug,
                "build_regex": build_regex,
                "id_patterns": [
                    {"prefix": p}
                    if isinstance(p, str)
                    else dict(regex=p[0], label=p[1])
                    for p in patterns
                ],
                "organism_level": True,
                "source": source,
            }
        )
    strain_organism = {slug: organism for slug, _, organism, _ in _STRAINS}
    genomes += [
        {
            "id": BUILTIN + name,
            "name": name,
            "organism": BUILTIN + strain_organism[strain],
            **_accession_keys(name, strain),
            "id_patterns": [{"prefix": prefix}],
            "source": "VEuPathDB",
        }
        for name, prefix, strain in _STRAIN_GENOMES
    ]
    return {
        "version": VERSION,
        "organisms": organisms,
        "strains": strains,
        "genomes": genomes,
    }


# -- validation and normalization ---------------------------------------------

_SECTIONS = ("organisms", "strains", "genomes", "annotations", "references")
# section: {key: (type, required)}; values may also be None unless required
_KEYS = {
    "organisms": {
        "id": (str, True),
        "name": (str, True),
        "taxon_id": (str, False),
    },
    "strains": {
        "id": (str, True),
        "name": (str, True),
        "organism": (str, True),
        "taxon_id": (str, False),
        "aliases": (list, False),
    },
    "genomes": {
        "id": (str, True),
        "name": (str, True),
        "organism": (str, True),
        "strain": (str, False),
        "accession": (str, False),
        "refseq_accession": (str, False),
        "aliases": (list, False),
        "build_regex": (str, False),
        "id_patterns": (list, False),
        "organism_level": (bool, False),
        "source": (str, False),
    },
    "annotations": {
        "id": (str, True),
        "genome": (str, True),
        "release": (str, True),
        "date": (str, False),
        "source": (str, False),
        "url": (str, False),
        "table": (str, False),
    },
    "references": {
        "id": (str, True),
        "name": (str, True),
        "components": (list, True),
        "extras": (list, False),
    },
}
_FLAGS = ("marker", "construct")
# keys load() adds; dropped from its input (to_dict() output reloads as is)
_DERIVED = {
    "organisms": ("source_kind",),
    "strains": ("organism_name", "source_kind"),
    "genomes": (
        "organism_name",
        "taxon_id",
        "strain_name",
        "strain_taxon_id",
        "source_kind",
    ),
    "annotations": (
        "genome_name",
        "organism_id",
        "taxon_id",
        "accession",
        "source_kind",
    ),
    "references": ("organisms", "strains", "accessions", "source_kind"),
}
# NCBI assembly accessions, versioned: GenBank (GCA_) or RefSeq (GCF_)
_ACCESSION = re.compile(r"GC[AF]_\d{9}\.\d+")
_REFSEQ = re.compile(r"GCF_\d{9}\.\d+")
# genome keys format v1 did not have
_V2_GENOME_KEYS = ("strain", "accession", "refseq_accession")
# taxon ids of built-in organisms in sclab 0.5.0.dev85-dev88 other than None
_V1_TAXON_IDS = {BUILTIN + "plasmodium-falciparum": "36329"}


def _pattern_body(pattern: dict) -> str:
    """The regex of a normalized id pattern, without the guard."""
    if "prefix" in pattern:
        return re.escape(pattern["prefix"]) + r"\d"
    return pattern["regex"]


def _id_regex(patterns) -> str:
    """One regex for normalized id patterns, a named group ``p<i>`` each:
    at a position, the first pattern listed that matches wins."""
    groups = "|".join(f"(?P<p{i}>{_pattern_body(p)})" for i, p in enumerate(patterns))
    return GUARD + "(?:" + groups + ")"


def _pattern(p, where: str) -> dict:
    if not isinstance(p, dict) or len({"prefix", "regex"} & set(p)) != 1:
        raise ValueError(
            f'{where}: an id pattern is {{"prefix": ...}} or {{"regex": ...}}'
        )
    if unknown := set(p) - {"prefix", "regex", "label"}:
        raise ValueError(f"{where}: unknown id pattern keys {sorted(unknown)}")
    kind = "prefix" if "prefix" in p else "regex"
    value, label = p[kind], p.get("label")
    if not isinstance(value, str) or not value:
        raise ValueError(f"{where}: {kind} must be non-empty text, got {value!r}")
    if label is not None and not isinstance(label, str):
        raise ValueError(f"{where}: label must be text, got {label!r}")
    out = {kind: value, "label": label or value}
    if kind == "regex":
        try:
            # compiled as guessing combines it, so misplaced global flags fail here
            rx = re.compile(_id_regex([out]))
        except re.error as e:
            raise ValueError(f"{where}: invalid regex {value!r}: {e}") from None
        if set(rx.groupindex) != {"p0"}:
            raise ValueError(f"{where}: regex {value!r} must not name its groups")
    return out


def _entry(section: str, e, ids: set) -> dict:
    """``e`` checked and with defaults (derived keys dropped)."""
    if not isinstance(e, dict):
        raise ValueError(f"{section}: each entry must be a dict, got {e!r}")
    keys = _KEYS[section]
    where = f"{section} entry {e.get('id')!r}"
    e = {k: v for k, v in e.items() if k not in _DERIVED[section]}
    if unknown := set(e) - set(keys):
        raise ValueError(f"{where}: unknown keys {sorted(unknown)}")
    for k, (kind, required) in keys.items():
        v = e.get(k)
        if v is None and not required:
            continue
        if not isinstance(v, kind) or (kind is str and required and not v):
            need = "non-empty " + kind.__name__ if required else kind.__name__
            raise ValueError(f"{where}: {k!r} must be {need}, got {v!r}")
    if e["id"] in ids:
        raise ValueError(f"{where}: id listed twice in {section}")
    ids.add(e["id"])
    out = {k: e.get(k) for k in keys}
    if section in ("strains", "genomes"):
        aliases = out["aliases"] or []
        if not all(isinstance(a, str) and a for a in aliases):
            raise ValueError(f"{where}: aliases must be non-empty text")
        out["aliases"] = list(aliases)
    if section == "genomes":
        for key, rx in (("accession", _ACCESSION), ("refseq_accession", _REFSEQ)):
            if out[key] is not None and not rx.fullmatch(out[key]):
                raise ValueError(
                    f"{where}: {key} must be a versioned NCBI assembly accession "
                    f"({rx.pattern}), got {out[key]!r}"
                )
        if out["build_regex"] is not None:
            try:
                re.compile(out["build_regex"], re.IGNORECASE)
            except re.error as e:
                raise ValueError(
                    f"{where}: invalid build_regex {out['build_regex']!r}: {e}"
                ) from None
        out["id_patterns"] = [_pattern(p, where) for p in out["id_patterns"] or []]
        out["organism_level"] = bool(out["organism_level"])
        if out["organism_level"] and any(out[k] for k in _V2_GENOME_KEYS):
            raise ValueError(
                f"{where}: an organism_level genome has no strain or accession"
            )
    if section == "references":
        out["components"] = [_component(c, where) for c in out["components"]]
        out["extras"] = [_extra(x, where) for x in out["extras"] or []]
        if not out["components"]:
            raise ValueError(f"{where}: a reference needs at least one component")
        genomes = [c["genome"] for c in out["components"]]
        if len(set(genomes)) < len(genomes):
            raise ValueError(f"{where}: a genome is listed twice in components")
        extras = [x["id"] for x in out["extras"]]
        # one id space: assign_components labels genes with either
        if len(set(extras)) < len(extras) or set(extras) & set(genomes):
            raise ValueError(f"{where}: extra ids must be unique (and not genome ids)")
        genes = [g for x in out["extras"] for g in x["genes"]]
        if len(set(genes)) < len(genes):
            raise ValueError(f"{where}: a gene id is listed twice in extras")
    return out


def _parts(item, keys: dict, where: str) -> dict:
    """A component / extra dict checked: ``keys`` ``{key: (type, required)}``."""
    if not isinstance(item, dict):
        raise ValueError(f"{where}: components and extras are dicts, got {item!r}")
    if unknown := set(item) - set(keys):
        raise ValueError(f"{where}: unknown keys {sorted(unknown)}")
    for k, (kind, required) in keys.items():
        v = item.get(k)
        if (v is None and required) or not (v is None or isinstance(v, kind)):
            raise ValueError(f"{where}: {k!r} must be {kind.__name__}, got {v!r}")
        if kind is str and v == "":
            raise ValueError(f"{where}: {k!r} must be non-empty text")
    return {k: item.get(k) for k in keys}


def _component(c, where: str) -> dict:
    return _parts(c, {"genome": (str, True), "annotation": (str, False)}, where)


def _extra(x, where: str) -> dict:
    keys = {"id": (str, True), "name": (str, False), "flag": (str, False),
            "genes": (list, False)}  # fmt: skip
    out = _parts(x, keys, where)
    if out["flag"] not in (None, *_FLAGS):
        raise ValueError(f"{where}: flag must be one of {_FLAGS} or None")
    out["genes"] = list(out["genes"] or [])
    if not all(isinstance(g, str) and g for g in out["genes"]):
        raise ValueError(f"{where}: extra {out['id']!r}: genes must be non-empty text")
    return out


def _entries(data: dict) -> dict:
    if not isinstance(data, dict):
        raise ValueError(f"A genome registry is a dict, got {type(data).__name__}")
    if unknown := set(data) - {"version", *_SECTIONS}:
        raise ValueError(f"Unknown genome registry keys {sorted(unknown)}")
    if (version := data.get("version", VERSION)) != VERSION:
        raise ValueError(f"Unsupported genome registry version {version!r}")
    out = {}
    for section in _SECTIONS:
        items = data.get(section) or []
        if not isinstance(items, list):
            raise ValueError(f"{section!r} must be a list")
        ids = set()
        out[section] = [_entry(section, e, ids) for e in items]
    return out


def _same_builtin(genome: dict, preset: dict) -> bool:
    """A v1 genome stored from the built-in of its id (equal in every v1 key)."""
    try:
        genome = _entry("genomes", genome, set())
    except ValueError:
        return False
    v1 = [k for k in _KEYS["genomes"] if k not in _V2_GENOME_KEYS]
    return all(genome[k] == preset[k] for k in v1)


def _migrate(data, base: dict):
    """``data`` in format v2. v1 (also a dict without ``"version"``): an
    organism with a ``strain`` becomes a strain (same id) of the organism of
    its name (else a new ``<id>-species`` one); a genome whose ``organism`` is
    such a strain (or a built-in strain) refers to its organism and the
    strain; a built-in organism or genome stored as is (also with the taxon
    ids of dev85-dev88) becomes the current built-in (genomes with their
    strain and accessions). ``base``: the built-ins, normalized (none for
    ``presets=False``). Anything else, malformed entries too, is left for
    :func:`_entries` to check."""
    if not isinstance(data, dict) or data.get("version", 1) != 1:
        return data
    data = {**data, "version": VERSION}
    lists = [data.get(k) or [] for k in ("organisms", "strains", "genomes")]
    if not all(isinstance(x, list) for x in lists):
        return data
    organisms, strains, genomes = [], list(lists[1]), []
    species = {}  # name: organism id; the input's first, then the built-ins'
    for o in [*lists[0], *base["organisms"]]:
        if isinstance(o, dict) and not o.get("strain"):
            species.setdefault(o.get("name"), o.get("id"))
    moved = {s["id"]: s for s in base["strains"]}  # strain id: strain
    builtin = {o["id"]: o for o in base["organisms"]}
    for o in lists[0]:
        if not isinstance(o, dict) or "strain" not in o:
            organisms.append(o)
            continue
        strain, o = o["strain"], {k: v for k, v in o.items() if k != "strain"}
        if not strain:
            p = builtin.get(o.get("id"))
            stale = (None, p and p["taxon_id"], _V1_TAXON_IDS.get(o.get("id")))
            v1_keys = set(o) <= {"id", "name", "taxon_id", "source_kind"}
            same = p and o.get("name") == p["name"] and o.get("taxon_id") in stale
            if same and v1_keys:
                o = p
            organisms.append(o)
            continue
        if (organism := species.get(o.get("name"))) is None:
            organism = species[o.get("name")] = f"{o.get('id')}-species"
            organisms.append({"id": organism, "name": o.get("name")})
        s = {"id": o.get("id"), "name": strain, "organism": organism,
             "taxon_id": o.get("taxon_id")}  # fmt: skip
        strains.append(s)
        moved[s["id"]] = s
    preset = {g["id"]: g for g in base["genomes"]}
    for g in lists[2]:
        if isinstance(g, dict) and not any(k in g for k in _V2_GENOME_KEYS):
            if s := moved.get(g.get("organism")):
                g = {**g, "organism": s["organism"], "strain": s["id"]}
            if (p := preset.get(g.get("id"))) and _same_builtin(g, p):
                g = p
        genomes.append(g)
    return data | {"organisms": organisms, "strains": strains, "genomes": genomes}


def _read(obj) -> dict:
    if isinstance(obj, Registry):
        return obj.to_dict()
    if isinstance(obj, dict):
        return obj
    if isinstance(obj, (str, os.PathLike)):
        text = str(obj)
        if isinstance(obj, str) and text.lstrip().startswith("{"):
            return json.loads(text)
        return json.loads(Path(obj).read_text(encoding="utf-8"))
    raise ValueError(
        f"Expected a dict, a JSON string or a .json path, got {type(obj).__name__}"
    )


@dataclass(frozen=True)
class Registry:
    """Normalized entries, user entries first (see :func:`load`); the
    order is the guessing priority. JSON-able with :meth:`to_dict`."""

    organisms: tuple
    strains: tuple
    genomes: tuple
    annotations: tuple
    references: tuple = ()

    def to_dict(self) -> dict:
        """The v2 dict of every entry, normalized (``load`` reads it back
        to an equal registry)."""
        return copy.deepcopy(
            {"version": VERSION} | {s: list(getattr(self, s)) for s in _SECTIONS}
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict())


def _registry(user: dict, preset: dict) -> Registry:
    """``user`` entries (first) over ``preset`` ones, references resolved."""
    out = {}
    for section in _SECTIONS:
        builtin = {e["id"]: e for e in preset[section]}
        # an entry equal to the preset of its id (e.g. stored by a step) is
        # that preset, in its place: reloading it changes nothing
        entries = [
            {**e, "source_kind": "user"}
            for e in user[section]
            if builtin.get(e["id"]) != e
        ]
        taken = {e["id"] for e in entries}
        entries += [
            {**e, "source_kind": "preset"}
            for e in preset[section]
            if e["id"] not in taken
        ]
        out[section] = entries

    def resolve(by_id: dict, ref: str, entry: dict, section: str, key: str) -> dict:
        if ref not in by_id:
            raise ValueError(
                f"{section} entry {entry['id']!r}: unknown {key} id {ref!r}"
            )
        return by_id[ref]

    organisms = {o["id"]: o for o in out["organisms"]}
    for s in out["strains"]:
        o = resolve(organisms, s["organism"], s, "strains", "organism")
        s["organism_name"] = o["name"]
    strains = {s["id"]: s for s in out["strains"]}
    for g in out["genomes"]:
        o = resolve(organisms, g["organism"], g, "genomes", "organism")
        g["organism_name"], g["taxon_id"] = o["name"], o["taxon_id"]
        s = g["strain"] and resolve(strains, g["strain"], g, "genomes", "strain")
        if s and s["organism"] != g["organism"]:
            raise ValueError(
                f"genomes entry {g['id']!r}: strain {s['id']!r} is of organism "
                f"{s['organism']!r}, not {g['organism']!r}"
            )
        g["strain_name"] = s["name"] if s else None
        g["strain_taxon_id"] = s["taxon_id"] if s else None
    genomes = {g["id"]: g for g in out["genomes"]}
    for a in out["annotations"]:
        g = resolve(genomes, a["genome"], a, "annotations", "genome")
        a["genome_name"], a["organism_id"] = g["name"], g["organism"]
        a["taxon_id"], a["accession"] = g["taxon_id"], g["accession"]
    annotations = {a["id"]: a for a in out["annotations"]}
    for r in out["references"]:
        parts = []
        for c in r["components"]:
            g = resolve(genomes, c["genome"], r, "references", "genome")
            a = c["annotation"] and resolve(
                annotations, c["annotation"], r, "references", "annotation"
            )
            if a and a["genome"] != g["id"]:
                raise ValueError(
                    f"references entry {r['id']!r}: annotation {a['id']!r} is of "
                    f"genome {a['genome']!r}, not {g['id']!r}"
                )
            parts.append(g)
        r["organisms"] = list(dict.fromkeys(g["organism"] for g in parts))
        r["strains"] = list(dict.fromkeys(g["strain"] for g in parts if g["strain"]))
        r["accessions"] = [g["accession"] for g in parts]
    return Registry(**{s: tuple(out[s]) for s in _SECTIONS})


def presets() -> Registry:
    """The built-in organisms, genomes and annotations, normalized as
    :func:`load` returns them (a new object each call). There are no
    built-in references."""
    return load({})


def load(obj, *, presets=True) -> Registry:
    """Validate and normalize a genome registry, merged over the built-ins.

    Parameters
    ----------
    obj
        A v2 dict (full or partial: e.g. one genome and its organism), a JSON
        string, a path to a ``.json`` file or a :class:`Registry`. Missing
        sections are empty. A v1 dict, or one without ``"version"``, is
        migrated: an organism with a ``strain`` becomes a strain of the same
        id (``builtin:saccharomyces-cerevisiae-s288c`` is now the built-in
        S288C strain), genomes that referred to it as their organism refer to
        the strain and its organism, and a built-in genome stored as is (by
        sclab 0.5.0.dev85 to dev89) is the current built-in, accessions
        included.
    presets
        Merge over the built-in entries (:func:`presets`): an entry whose id
        is a built-in's replaces it, and references may point to built-ins.
        False: ``obj`` alone.

    Returns
    -------
    A :class:`Registry`, ``obj``'s entries first (in order), then the
    built-ins it did not replace (an entry equal to the built-in of its id is
    that built-in, in its place). Every entry has every key of its section
    (missing ones None; ``aliases`` and ``id_patterns`` lists, each pattern
    with a ``label``, by default its prefix or regex; ``organism_level``
    a bool) and ``"source_kind"``: ``"preset"`` or ``"user"``. Strains add
    ``organism_name``; genomes ``organism_name``, ``taxon_id`` (the
    organism's), ``strain_name`` and ``strain_taxon_id``; annotations
    ``genome_name``, ``organism_id``, ``taxon_id`` and ``accession`` (the
    genome's); references ``organisms`` (their components' distinct organism
    ids, in order), ``strains`` (the distinct strain ids) and ``accessions``
    (one per component, None where unknown), with every component's
    ``annotation`` and every extra's ``name``, ``flag`` (None if absent) and
    ``genes`` (``[]``). These derived keys are ignored on input. Output is
    always v2.

    Raises
    ------
    ValueError
        For a malformed entry, an unknown key, an id listed twice in a
        section, a regex that does not compile (naming the entry), a
        malformed accession, an organism-level genome with a strain or an
        accession, a reference to an unknown id, or a genome whose strain is
        of another organism. For a reference: no components, a genome listed
        twice, an annotation of another genome, an extra id listed twice (or
        equal to a component's genome id), a gene id listed twice in its
        extras or a ``flag`` other than ``"marker"`` / ``"construct"``.
    """
    base = _entries(_preset_data()) if presets else dict.fromkeys(_SECTIONS, [])
    user = _entries(_migrate(_read(obj), base))
    return _registry(user, base)


def _as_registry(registry) -> Registry:
    """None: the built-ins; a :class:`Registry` as is; else :func:`load` it."""
    if registry is None:
        return presets()
    return registry if isinstance(registry, Registry) else load(registry)


# -- matching -----------------------------------------------------------------


def _build_genome(registry: Registry, build: str) -> dict | None:
    """The first genome whose ``build_regex`` matches ``build``."""
    return next(
        (
            g
            for g in registry.genomes
            if g["build_regex"] and re.match(g["build_regex"], build, re.IGNORECASE)
        ),
        None,
    )


def _taxon_strain(registry: Registry, taxon_id: str) -> dict | None:
    """The first strain with ``taxon_id``."""
    return next((s for s in registry.strains if s["taxon_id"] == taxon_id), None)


def _taxon_organism(registry: Registry, taxon_id: str) -> dict | None:
    """The first organism with ``taxon_id``, else the organism of the first
    strain with it (3D7's 36329: *P. falciparum*)."""
    if o := next((o for o in registry.organisms if o["taxon_id"] == taxon_id), None):
        return o
    if s := _taxon_strain(registry, taxon_id):
        return next(o for o in registry.organisms if o["id"] == s["organism"])
    return None


def count_matches(genome_entry_or_patterns, var_names) -> dict:
    """How many gene names a genome's id patterns match, as guessing matches
    them (e.g. for "Matches 8,104 of 8,322 genes").

    Parameters
    ----------
    genome_entry_or_patterns
        A genome entry (its ``id_patterns``), or a list of id patterns
        (``{"prefix": ...}`` / ``{"regex": ...}``).
    var_names
        The gene names or ids (any iterable; values are read as text).

    Returns
    -------
    ``{"matched", "total"}``. Raises ``ValueError`` for a malformed pattern.
    """
    patterns = genome_entry_or_patterns
    where = "id_patterns"
    if isinstance(patterns, dict):
        where = f"genome {patterns.get('id')!r}"
        patterns = patterns.get("id_patterns") or []
    patterns = [_pattern(p, where) for p in patterns]
    names = [str(n) for n in var_names]
    if not patterns:
        return {"matched": 0, "total": len(names)}
    search = re.compile(_id_regex(patterns)).search
    return {"matched": sum(1 for n in names if search(n)), "total": len(names)}


def _reference(registry: Registry, reference) -> dict:
    """A normalized reference: ``reference`` itself, or the one of its id."""
    if not isinstance(reference, str):
        return reference
    if r := next((r for r in registry.references if r["id"] == reference), None):
        return r
    raise ValueError(f"Unknown reference id {reference!r}")


def _component_patterns(registry: Registry, genome_id: str) -> list:
    """A component genome's id patterns; a genome without its own (a named
    assembly: GRCh38) has its organism's organism-level ones (``ENSG``)."""
    genome = next((g for g in registry.genomes if g["id"] == genome_id), None)
    if genome is None:
        raise ValueError(f"Unknown genome id {genome_id!r}")
    if genome["id_patterns"]:
        return genome["id_patterns"]
    return [
        p
        for g in registry.genomes
        if g["organism_level"] and g["organism"] == genome["organism"]
        for p in g["id_patterns"]
    ]


# gene table columns read, first found of each (a table's index too, if so
# named), compared ignoring case, spaces and underscores (BioMart's headers)
_TABLE_ID_COLUMNS = ("gene_id", "id", "ID", "Gene stable ID")
_TABLE_NAME_COLUMNS = (
    "gene_name", "name", "symbol", "Name", "gene_symbol", "Gene name"
)  # fmt: skip
# read by read_gene_table only: matching and checksums ignore descriptions
_TABLE_DESCRIPTION_COLUMNS = ("description", "desc", "product", "Gene description")
_TABLE_BIOTYPE_COLUMNS = ("biotype", "gene_biotype", "gene_type", "Gene type")
# the headers sclab 0.5.0.dev98 read, as named only (read_gene_table _dev98)
_DEV98_COLUMNS = {"gene_id": ("gene_id", "id", "ID"),
                  "gene_name": ("gene_name", "name", "symbol", "Name"),
                  "description": ("description", "desc", "product")}  # fmt: skip


def _column_key(name) -> str:
    return str(name).lower().replace(" ", "").replace("_", "")


def _pick(table, names, fuzzy: bool = True) -> str | None:
    """The first of ``names`` that is a column of ``table``; else (``fuzzy``)
    the first of them that one is, ignoring case, spaces and underscores
    (exact names first: a table with ``id`` and ``GENE_ID`` keeps ``id``, as
    before)."""
    columns = list(table.columns)
    exact = next((n for n in names if n in columns), None)
    if exact is not None or not fuzzy:
        return exact
    keys = {}
    for c in columns:
        keys.setdefault(_column_key(c), c)
    return next((keys[k] for k in map(_column_key, names) if k in keys), None)


def _table_frame(table):
    """A DataFrame-like gene table (a DataFrame, or a mapping of columns as
    :meth:`pandas.DataFrame.to_dict` ``"list"`` gives) reduced to its id and
    name columns (the first found of each), or None for a sequence of ids."""
    from collections.abc import Mapping

    import pandas as pd

    if isinstance(table, Mapping):
        table = pd.DataFrame(dict(table))
    if not isinstance(table, pd.DataFrame):
        return None
    index = table.index.name
    if index is not None and index not in table and (
        _column_key(index) in map(_column_key, _TABLE_ID_COLUMNS)
    ):
        table = table.reset_index()  # read_gene_annotation: indexed by gene_id
    columns = [
        c
        for names in (_TABLE_ID_COLUMNS, _TABLE_NAME_COLUMNS)
        if (c := _pick(table, names)) is not None
    ]
    if not columns:
        raise ValueError(
            "A gene table needs a gene id column (one of "
            f"{list(_TABLE_ID_COLUMNS)}) or a name column (one of "
            f"{list(_TABLE_NAME_COLUMNS)}; case, spaces and underscores "
            f"ignored); got {list(table.columns)}"
        )
    return table[columns]


def _table_keys(table) -> tuple[set, int]:
    """A gene table's ids (id prefixes stripped) and names, versions
    stripped, and its size."""
    import pandas as pd

    from ._gene_annotation import _strip_id_prefixes, _strip_version

    if isinstance(table, (str, bytes)):
        raise ValueError(
            "A gene table is a sequence of gene ids or a DataFrame, not text "
            "(sclab does not read files here: load the table first)"
        )
    frame = _table_frame(table)
    if frame is None:  # a sequence: ids
        ids, names = pd.Series(list(table), dtype=object), None
    else:
        id_column, name_column = _pick(frame, _TABLE_ID_COLUMNS), _pick(
            frame, _TABLE_NAME_COLUMNS
        )
        ids = frame[id_column] if id_column else None
        names = frame[name_column] if name_column else None
    keys = pd.Index([], dtype=object)
    for values, is_id in ((ids, True), (names, False)):
        if values is not None:
            values = pd.Index(values[values.notna()].astype(str))
            keys = keys.append(_strip_id_prefixes(values) if is_id else values)
    return set(_strip_version(keys)), len(keys) if frame is None else len(frame)


def gene_table_sha(table) -> str:
    """``"sha256:<hex>"`` of a gene table (as :func:`assign_components`
    takes it) over what matching reads of it: the id and name columns (the
    first found of each, as there; a sequence of ids: the ids).

    Each row is its values as text, None / NaN as ``""``, ids without a
    leading id prefix (``gene:``, ``gene-``, ``transcript:``,
    ``transcript-``, ``rna-``, ``cds-``; one), joined by ``"\t"``; the rows
    are sorted (as Python sorts str) and joined by ``"\n"``; the sha256 is
    of that text in UTF-8. So it does not change with the row order, other
    columns (descriptions), the column names (``gene_id`` or ``id``) or id
    prefixes (``gene:ENSG…`` or ``ENSG…``). The Gene Set Scores step records
    a table by it.
    """
    return _table_sha(table, normalize_ids=True)


def _table_sha(table, normalize_ids: bool) -> str:
    """:func:`gene_table_sha`; ``normalize_ids=False``: ids as they are, as
    sclab 0.5.0.dev97 and earlier hashed them."""
    import pandas as pd

    from ._gene_annotation import _strip_id_prefix

    if isinstance(table, (str, bytes)):
        _table_keys(table)  # raises: text is not a table
    frame = _table_frame(table)
    columns = [list(table)] if frame is None else [frame[c] for c in frame.columns]
    cells = [["" if pd.isna(v) else str(v) for v in col] for col in columns]
    if normalize_ids and (
        frame is None or _pick(frame, _TABLE_ID_COLUMNS) == frame.columns[0]
    ):
        cells[0] = [_strip_id_prefix(v) for v in cells[0]]
    rows = sorted("\t".join(row) for row in zip(*cells))
    return "sha256:" + hashlib.sha256("\n".join(rows).encode()).hexdigest()


def _assign(var_names, ref: dict, reg: Registry, gene_tables):
    """:func:`assign_components`' Series and ``{component id: {"method",
    "n_table", "ambiguous"}}``."""
    import pandas as pd

    from ._gene_annotation import _strip_id_prefixes, _strip_version

    index = pd.Index(var_names)
    names = pd.Series(index.astype(str), dtype=object)
    extras = ref.get("extras") or []
    genome_ids = [c["genome"] for c in ref["components"]]
    tables = {k: v for k, v in (gene_tables or {}).items() if v is not None}
    if unknown := set(tables) - set(genome_ids):
        raise ValueError(
            f"gene_tables: {sorted(unknown)} are not component genomes of "
            f"reference {ref.get('id')!r}"
        )
    out = names.map({g: x["id"] for x in extras for g in x["genes"]}).astype(object)
    patterns = [
        (g, p) for g in genome_ids if g not in tables
        for p in _component_patterns(reg, g)
    ]  # fmt: skip
    rest = out.isna()
    # a candidate matrix (genes x components); without tables a gene has one
    # candidate at most, the pattern winner, so the result is the pattern one
    hits = pd.DataFrame(False, index=names.index[rest], columns=genome_ids)
    if patterns and rest.any():
        hit = names[rest].str.extract(_id_regex([p for _, p in patterns])).notna()
        group = {f"p{i}": genome_id for i, (genome_id, _) in enumerate(patterns)}
        winner = hit.idxmax(axis=1).map(group).where(hit.any(axis=1))
        for g in {g for g, _ in patterns}:
            hits[g] = (winner == g).to_numpy()
    stripped = _strip_version(pd.Index(names[rest]))
    unprefixed = _strip_id_prefixes(stripped)  # gene:ENSG… is in a table of ENSG…
    sizes = {}
    for g, table in tables.items():
        keys, sizes[g] = _table_keys(table)
        hits[g] = stripped.isin(keys) | unprefixed.isin(keys)
    if rest.any():
        out[rest] = hits.idxmax(axis=1).where(hits.any(axis=1))
    # in several tables: the first component's (reference order), counted
    ambiguous = hits[list(tables)].sum(axis=1) > 1
    info = {
        g: {"method": "table" if g in tables else "pattern",
            "n_table": sizes.get(g),
            "ambiguous": int((ambiguous & (out[rest] == g)).sum())}
        for g in genome_ids
    }  # fmt: skip
    info |= {x["id"]: {"method": "list", "n_table": None, "ambiguous": 0}
             for x in extras}  # fmt: skip
    categories = genome_ids + [x["id"] for x in extras]
    s = pd.Series(
        pd.Categorical(out, categories=categories), index=index, name="component"
    )
    return s, info


def assign_components(var_names, reference, registry=None, gene_tables=None):
    """The reference component each gene belongs to.

    Parameters
    ----------
    var_names
        The gene names or ids (any iterable; values are read as text).
    reference
        A reference id of ``registry`` or a normalized reference dict (one of
        ``registry.references``).
    registry
        None for the built-ins (which have no references), or anything
        :func:`load` takes.
    gene_tables
        ``{component genome id: table}`` (None: none), the genes of a
        component's annotation. A table is a sequence of gene ids (or
        names), or a DataFrame (or a ``{column: [values]}`` mapping) with a
        gene id column (the first of ``gene_id``, ``id``, ``ID``,
        ``Gene stable ID``; also its index, if so named) and / or a name
        column (the first of ``gene_name``, ``name``, ``symbol``, ``Name``,
        ``gene_symbol``, ``Gene name``), found as named, else ignoring
        case, spaces and underscores (as :func:`read_gene_table`), e.g. from
        :func:`read_gene_source` or :func:`sclab.io.read_gene_annotation`.
        sclab reads no files here: an annotation's ``table`` (a path or URL)
        is for the caller to load.

    Returns
    -------
    A categorical ``pandas.Series`` indexed like ``var_names``, its
    categories the component genome ids then the extra ids (in the
    reference's order), NaN for a gene of none. A gene listed in an extra's
    ``genes`` (exactly) is that extra's. Any other goes to the first
    component (in the reference's order) that has it:

    - a component with a gene table has the genes whose name, versions
      stripped on both sides as :func:`sclab.gene_sets.match` strips them,
      is one of the table's ids or names; ids are also compared without a
      leading id prefix (``gene:``, ``gene-``, ``transcript:``,
      ``transcript-``, ``rna-``, ``cds-``) on both sides;
    - a component without one has the genes its id patterns match, as
      :func:`count_matches` matches them (searched, no version stripping:
      ``ENSG00000141510.5`` and ``GRCh38_ENSG…`` match ``ENSG``). A
      component genome without id patterns (a named assembly such as
      ``builtin:GRCh38``) uses those of its organism's organism-level
      genomes (``builtin:homo-sapiens-ensembl``).

    Raises ``ValueError`` for an unknown reference or genome id, a
    ``gene_tables`` key that is not one of the reference's component
    genomes, or a DataFrame table without an id or name column.
    """
    reg = _as_registry(registry)
    return _assign(var_names, _reference(reg, reference), reg, gene_tables)[0]


def assign_summary(var_names, reference, registry=None, gene_tables=None) -> list[dict]:
    """How many genes each component of a reference has (see
    :func:`assign_components`, same parameters), e.g. to warn when a
    reference matches the data poorly.

    Returns
    -------
    One ``{"component", "kind", "n_genes", "fraction", "method", "n_table",
    "ambiguous"}`` per component, in the reference's order: ``component`` a
    genome id (``kind`` ``"genome"``) or an extra id (``"extra"``), then
    ``{"component": None, "kind": None, "method": None, ...}`` for the genes
    of none. ``fraction`` is ``n_genes / len(var_names)`` (0.0 without
    genes). ``method``: ``"table"`` (matched by its gene table),
    ``"pattern"`` (by id patterns) or ``"list"`` (an extra's genes);
    ``n_table``: the table's size (its rows, or its entries), else None;
    ``ambiguous``: of the component's genes, those another component's table
    also has (0 if none).
    """
    reg = _as_registry(registry)
    s, info = _assign(var_names, _reference(reg, reference), reg, gene_tables)
    counts = s.value_counts().reindex(s.cat.categories, fill_value=0)
    rows = [
        (c, "extra" if info[c]["method"] == "list" else "genome", int(n), info[c])
        for c, n in counts.items()
    ]
    none = {"method": None, "n_table": None, "ambiguous": 0}
    rows.append((None, None, int(s.isna().sum()), none))
    return [
        {"component": c, "kind": kind, "n_genes": n,
         "fraction": n / len(s) if len(s) else 0.0, **extra}
        for c, kind, n, extra in rows
    ]  # fmt: skip


# -- genome prefixes ----------------------------------------------------------

# detect_prefixes' thresholds: an id-pattern prefix needs this share of its
# genes resolved to one genome; a common prefix this share of all genes
PREFIX_RESOLVED = 0.9
PREFIX_COMMON = 0.01
_FIRST_TOKEN = r"^([^_\-]+(?:_+|-+))"


def _column_prefixes(names, values):
    """Each gene's prefix from a genome column (Cell Ranger's ``genome``): its
    value plus the run of underscores (or the hyphen) its name has after it;
    ``""`` where the name does not start so, or the value is missing."""
    import numpy as np
    import pandas as pd

    values = pd.Series(np.asarray(values, dtype=object), index=names.index)
    out = pd.Series("", index=names.index, dtype=object)
    for v in values.dropna().unique():
        v = str(v)
        if not v:
            continue
        sel = (values == v).to_numpy()
        run = names[sel].str.extract(f"^{re.escape(v)}(_+|-)", expand=False)
        ok = run.notna().to_numpy()
        out.iloc[np.flatnonzero(sel)[ok]] = v + run[ok]
    return out


def _genome_codes(g: dict) -> list[str]:
    """The codes a genome goes by in hosted stems and sclab-reads'
    ``gene_genome``: VEuPathDB's ``<G><species><strain>``
    (``Pfalciparum3D7``) for a strain's genome, Ensembl's
    ``<Genus_species>.<assembly>`` (``Homo_sapiens.GRCh38``) for a named
    assembly, then its compact ``<G><species><assembly>``
    (``HsapiensGRCh38``); the first is its code."""
    genus, _, species = (g.get("organism_name") or "").partition(" ")
    codes = []
    if g.get("strain_name"):
        codes.append(f"{genus[:1]}{species.replace(' ', '')}{g['strain_name']}")
    if not g.get("organism_level") and species:
        codes.append(f"{genus}_{species.replace(' ', '_')}.{g['name']}")
        codes.append(f"{genus[:1]}{species.replace(' ', '')}{g['name']}")
    return codes


def _find_genome(genomes, code: str) -> dict | None:
    code = str(code)
    for g in genomes:
        if code in (g["id"], g["name"], *(g["aliases"] or ()), *_genome_codes(g)):
            return g
    return next(
        (g for g in genomes
         if g["build_regex"] and re.match(g["build_regex"], code, re.IGNORECASE)),
        None,
    )  # fmt: skip


def find_genome(code, registry=None) -> dict | None:
    """The registry genome a genome code names: its id, a code
    (``Pfalciparum3D7``, ``Homo_sapiens.GRCh38``: VEuPathDB's and Ensembl's,
    as sclab-reads writes ``var["gene_genome"]``, or the compact build code
    ``HsapiensGRCh38``), its name or an alias,
    else the first whose ``build_regex`` matches it (``mm10``: GRCm38).

    Parameters
    ----------
    code
        The code (read as text), e.g. a ``var["gene_genome"]`` or Cell
        Ranger ``var["genome"]`` value.
    registry
        None for the built-ins, or anything :func:`load` takes.

    Returns
    -------
    The normalized genome entry (as in ``registry.genomes``), or None.
    """
    return _find_genome(_as_registry(registry).genomes, code)


def _prefix_item(prefix, genome, names, how, column=None) -> dict:
    return {"prefix": prefix, "genome": genome, "n": int(len(names)),
            "examples": [str(n) for n in names[:3]], "how": how,
            "needs_split": prefix != "", "column": column}  # fmt: skip


def _pattern_prefixes(names, patterns, body: str):
    """Tier 2 candidates: ``(prefix, genome)`` Series of the names whose
    remainder after 1, else 2, else 3 leading tokens starts with a registry
    gene id (matched there only, so cheap)."""
    import pandas as pd

    token = re.compile(r"[^_\-]+(?:_{1,3}|-)").match
    gene_id = re.compile(body).match  # its guard sees the separator before
    group = {f"p{i}": g for i, (g, _) in enumerate(patterns)}
    index, pre, genome = [], [], []
    for i, name in zip(names.index, names):
        pos = 0
        for _ in range(3):
            if not (m := token(name, pos)):
                break
            pos = m.end()
            if hit := gene_id(name, pos):
                index.append(i)
                pre.append(name[:pos])
                genome.append(group[next(k for k, v in hit.groupdict().items() if v)])
                break
    return (pd.Series(pre, index=index, dtype=object),
            pd.Series(genome, index=index, dtype=object))  # fmt: skip


def _heads(names, prefixes) -> dict:
    """``{length: value counts of the names' first <length> characters}``
    for the prefixes' lengths."""
    return {n: names.str[:n].value_counts() for n in {len(p) for p in prefixes}}


def _assign_prefixes(names, prefix, rest, accepted: dict, heads: dict):
    """Set ``prefix`` of the ``rest`` names that start with an ``accepted``
    prefix (the longest first), and take them out of ``rest``."""
    for n in sorted(heads, reverse=True):
        mine = [p for p in accepted if len(p) == n]
        if mine:
            sel = rest & names.str[:n].isin(mine).to_numpy()
            prefix[sel] = names[sel].str[:n]
            rest &= ~sel


def _items(names, prefix, accepted: dict, how: str) -> list[dict]:
    return [_prefix_item(p, g, names[(prefix == p).to_numpy()], how)
            for p, g in accepted.items()]  # fmt: skip


def _common_prefixes(names, n_total: int) -> dict:
    """detect_prefixes' common prefixes of ``names`` (tier 3): ``{prefix:
    None}``, the largest first."""
    import pandas as pd

    match = re.compile(_FIRST_TOKEN).match
    token = pd.Series([m[1] if (m := match(n)) else None for n in names],
                      index=names.index, dtype=object)  # fmt: skip
    n_min = max(2, PREFIX_COMMON * n_total)
    counts = token.value_counts()
    common = {}
    for p, n in counts[counts >= n_min].items():
        if _id_like(names[(token == p).to_numpy()].str[len(p) :]):
            common[p] = int(n)
    while common and sum(common.values()) < 100 * len(common):
        common.popitem()  # the smallest: at most 1 prefix per 100 genes
    return dict.fromkeys(common)


_TAIL_MIN_LENGTH = 4  # median: symbol tails (MT-CO1, HLA-A, ...) are shorter
_TAIL_DISTINCT = 0.9


def _id_like(tails) -> bool:
    """Do the names after a candidate prefix look like a genome's gene ids or
    symbols, not the tails of one gene family (``CO1``, ``A``, ``AS1``) or
    locus numbers (``RP11-34P13.7``, ``cgd1_10``)? Long (median at least 4
    characters), distinct (at least 90%), most (over half) not starting with a
    digit."""
    if not len(tails):
        return False
    return bool(
        tails.str.len().median() >= _TAIL_MIN_LENGTH
        and tails.nunique() >= _TAIL_DISTINCT * len(tails)
        and (tails.str[:1].str.isdigit()).mean() <= 0.5
    )


def detect_prefixes(var_names, registry=None, var=None, reference=None) -> list[dict]:
    """Genome prefixes of gene names, as combined (multi-genome) references
    not made by sclab-reads write them: Cell Ranger's ``GRCh38_ENSG…`` and
    ``mm10___ENSMUSG…``, hand-made ``Pf_PF3D7_…`` or ``Hs-TP53``.

    For :func:`sclab.tools.annotate.split_genomes`, which removes them into
    ``var["gene_id"]`` and ``var["gene_genome"]``. Pure Python and pandas.

    Parameters
    ----------
    var_names
        The gene names (any iterable; values are read as text).
    registry
        None for the built-ins, or anything :func:`load` takes: its genomes'
        ``id_patterns`` find prefixes followed by a known gene id.
    var
        ``adata.var``, for its ``"genome"`` column (Cell Ranger's
        ``features/genome``, from a 10x ``.h5``), if any.
    reference
        A reference id of ``registry`` (or a normalized reference): only its
        component genomes' id patterns are used.

    Returns
    -------
    One ``{"prefix", "genome", "n", "examples", "how", "needs_split",
    "column"}`` per prefix, by ``n`` (genes) descending, then one for the genes without a
    prefix: ``prefix`` ``""``, ``genome`` None, ``how`` ``"none"``,
    ``needs_split`` False. ``prefix`` includes its separator (``GRCh38_``,
    ``mm10___``, ``Hs-``); ``genome`` is a registry genome id or None;
    ``examples`` up to 3 names; ``needs_split`` is True for a prefix;
    ``column`` is the ``var`` column used (``"genome"``) when ``how`` is
    ``"genome column"``, else None. ``[]``
    for no names. A dataset that needs no split (one genome, no prefixes)
    gives exactly one item, the ``""`` one, and that answer is cheap: names
    without ``_`` or ``-`` are not searched, and names that start with a
    registry gene id (``ENSG…``, ``PF3D7_…``) have no prefix.

    How (``how``), in order:

    1. ``"genome column"``: ``var`` has a ``"genome"`` column. A gene's prefix
       is its value plus the underscores (or the hyphen) its name has after
       it; ``genome`` the registry genome the value names
       (:func:`find_genome`: ``GRCh38``, ``mm10`` -> ``builtin:GRCm38``). The
       other tiers are then skipped.
    2. ``"id pattern"``: a name whose first registry id-pattern match (as
       :func:`count_matches` matches; the reference's components only, if
       given) starts after 1 to 3 leading tokens, each ending in ``_``,
       ``__``, ``___`` or ``-``: those tokens are a candidate prefix (the
       shortest, as the first match is taken). A candidate is accepted when
       at least 2 names and :data:`PREFIX_RESOLVED` (90%) of all the names
       that start with it resolve to one genome, its ``genome``.
    3. ``"common prefix"``: of the other names, a leading token up to its
       first run of ``_`` or ``-`` that at least :data:`PREFIX_COMMON` (1%)
       of all genes (and 2) start with, whose remainders look like a
       genome's gene names: their median length is at least 4, at least 90%
       are distinct and at most half start with a digit. Symbol stems
       (``MT-CO1``, ``HLA-A``: short tails of one family; ``RPL3`` has no
       separator) and locus names (``RP11-34P13.7``, ``cgd1_10``) are not
       prefixes. At most 1 prefix per 100 genes they cover is kept (the
       smallest dropped first); ``genome`` None.
    4. ``"none"``: the rest.
    """
    import numpy as np
    import pandas as pd

    names = pd.Series(pd.Index(var_names).astype(str), dtype=object)
    n_total = len(names)
    if not n_total:
        return []
    reg = _as_registry(registry)
    prefix = pd.Series("", index=names.index, dtype=object)
    items = []
    if var is not None and "genome" in var.columns:
        prefix = _column_prefixes(names, var["genome"])
        values = pd.Series(np.asarray(var["genome"], dtype=object), index=names.index)
        genomes = reg.genomes
        if reference is not None:
            ids = {c["genome"] for c in _reference(reg, reference)["components"]}
            genomes = [g for g in reg.genomes if g["id"] in ids]
        for p, sel in prefix[prefix != ""].groupby(prefix, sort=False).groups.items():
            genome = _find_genome(genomes, values[sel[0]])
            genome = genome and genome["id"]
            item = _prefix_item(p, genome, names[sel], "genome column", "genome")
            items.append(item)
    else:
        rest = np.fromiter(("_" in n or "-" in n for n in names), bool, n_total)
        if reference is not None:
            ref = _reference(reg, reference)
            patterns = [(c["genome"], p) for c in ref["components"]
                        for p in _component_patterns(reg, c["genome"])]  # fmt: skip
        else:
            patterns = [(g["id"], p) for g in reg.genomes for p in g["id_patterns"]]
        if patterns and rest.any():
            body = _id_regex([p for _, p in patterns])
            # an id at its start (PF3D7_0102200): no prefix; anchored, so cheap
            at_start = re.compile(body).match
            rest[rest] = [at_start(n) is None for n in names[rest]]
        if patterns and rest.any():
            pre, genome = _pattern_prefixes(names[rest], patterns, body)
            pairs = pd.DataFrame({"p": pre, "g": genome})
            top = pairs.value_counts().reset_index(name="count").drop_duplicates("p")
            heads = _heads(names, top["p"])
            n_with = np.array([heads[len(p)].get(p, 0) for p in top["p"]], dtype=int)
            good = (top["count"].to_numpy() >= PREFIX_RESOLVED * n_with) & (n_with > 1)
            accepted = dict(zip(top["p"][good], top["g"][good]))
            _assign_prefixes(names, prefix, rest, accepted, heads)
            items += _items(names, prefix, accepted, "id pattern")
        if rest.any():
            common = _common_prefixes(names[rest], n_total)
            _assign_prefixes(names, prefix, rest, common, _heads(names, common))
            items += _items(names, prefix, common, "common prefix")
    items.sort(key=lambda it: -it["n"])
    none = names[(prefix == "").to_numpy()]
    if len(none):
        items.append(_prefix_item("", None, none, "none"))
    return items


# -- annotation files ---------------------------------------------------------

_SNIFF_GENES = 300  # gene ids read
_SNIFF_LINES = 200_000  # lines read at most (a GTF lists exons between genes)


@contextmanager
def _lines(src):
    """Text lines of a path or a buffer (text or binary, plain or gzip); a
    buffer is returned to its position, and left open."""
    if not hasattr(src, "read"):
        from ._gene_annotation import _open_text

        with _open_text(src) as f:
            yield f
        return
    pos = src.tell() if src.seekable() else None
    if isinstance(src, io.TextIOBase):
        text, wrapper = src, None
    else:
        # shortcut: gzip is detected only in seekable buffers (files, BytesIO)
        magic = src.read(2) if pos is not None else b""
        if pos is not None:
            src.seek(pos)
        raw = gzip.GzipFile(fileobj=src) if magic == b"\x1f\x8b" else src
        text = wrapper = io.TextIOWrapper(raw, encoding="utf-8", errors="replace")
    try:
        yield text
    finally:
        if wrapper is not None:
            wrapper.detach()  # closing the wrapper would close the buffer
        if pos is not None:
            src.seek(pos)


def _id_prefix(ids: list[str]) -> str | None:
    prefix = os.path.commonprefix(ids).rstrip("0123456789") if ids else ""
    return prefix if re.fullmatch(r"[A-Za-z][A-Za-z0-9_.\-]*", prefix) else None


def sniff_annotation(path_or_buffer, *, registry=None) -> dict:
    """What a GTF / GFF3 file says about its genome, from its head only.

    Reads the header lines (as :func:`sclab.io.read_gene_annotation` does)
    and the first few hundred genes.

    Parameters
    ----------
    path_or_buffer
        A path, or an open file / buffer (text or binary; gzip in a binary
        one is detected if it is seekable). A buffer is left open, at its
        position.
    registry
        For ``"organism"``: None for the built-ins, or anything :func:`load`
        takes.

    Returns
    -------
    ``{"taxon_id"`` (``##species …id=NNN``), ``"build"`` (``#!genome-version``
    or ``#!genome-build``, its first word), ``"id_prefix"`` (the common start
    of the first gene ids up to their trailing digits, e.g. ``"TGME49_"``),
    ``"source"`` (column 2 of the first row)``}``, each None if not found,
    and ``"organism"`` (a name) if the taxon id or the build is known, and
    ``"strain"`` (a name) if the taxon id is a strain's.
    """
    from ._gene_annotation import (
        _gene_id,
        _header_item,
        _is_gene,
        _parse_gff3_attrs,
        _parse_gtf_attrs,
    )

    header, ids, source = {}, [], None
    with _lines(path_or_buffer) as lines:
        for i, line in enumerate(lines):
            if i >= _SNIFF_LINES or len(ids) >= _SNIFF_GENES:
                break
            if line.startswith("#"):
                if item := _header_item(line):
                    if item[0] == "FASTA":
                        break
                    header.setdefault(*item)
                continue
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) < 9:
                continue
            if source is None and cols[1] != ".":
                source = cols[1]
            if _is_gene(cols[2]):
                gff3 = "=" in cols[8].split(";", 1)[0]
                attrs = (_parse_gff3_attrs if gff3 else _parse_gtf_attrs)(cols[8])
                if gene_id := _gene_id(attrs):
                    ids.append(gene_id)
    build = header.get("genome-version") or header.get("genome-build")
    build = build.split()[0] if build else None
    m = re.search(r"id=(\d+)", header.get("species", ""))
    out = {
        "taxon_id": m.group(1) if m else None,
        "build": build,
        "id_prefix": _id_prefix(ids),
        "source": source,
    }
    reg = _as_registry(registry)
    organism = out["taxon_id"] and _taxon_organism(reg, out["taxon_id"])
    if organism:
        out["organism"] = organism["name"]
        if organism["taxon_id"] != out["taxon_id"]:  # found through a strain
            out["strain"] = _taxon_strain(reg, out["taxon_id"])["name"]
    elif build and (genome := _build_genome(reg, build)):
        out["organism"] = genome["organism_name"]
    return out


@contextmanager
def _source(src):
    """``src`` as :func:`_lines` reads it: an http(s) URL downloaded to a
    temporary file (removed after), bytes as a buffer."""
    if isinstance(src, str) and src.startswith(("http://", "https://")):
        import tempfile

        from ._io import _download_url

        with tempfile.TemporaryDirectory() as tmpdir:
            yield _download_url(src, tmpdir)
        return
    yield io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src


def _dev97_id(gene_id, gene_feature: bool):
    """A gene id as sclab 0.5.0.dev97 read it: ``gene:`` / ``gene-`` stripped
    from a GFF3 gene feature's ``ID=`` only."""
    if gene_feature and gene_id and gene_id.startswith(("gene:", "gene-")):
        return gene_id[5:]
    return gene_id


def _gtf_rows(src, dev97: bool = False):
    """``(gene id, gene name, description)`` (None if missing) of each row of
    a GTF or GFF3 that names a gene (see :func:`gtf_gene_ids`,
    :func:`gtf_genes`), ids without a leading id prefix (``dev97``: ids as
    sclab 0.5.0.dev97 read them, to check a sha it recorded). A GFF3 feature
    under a gene listed before (``Parent=``, e.g. NCBI's mRNA) gives that
    gene with its own ``description=`` or ``product=``."""
    from urllib.parse import unquote

    from ._gene_annotation import (
        _header_item,
        _is_gene,
        _parse_gff3_attrs,
        _parse_gtf_attrs,
        _strip_id_prefix,
    )

    seen = set()
    with _source(src) as src, _lines(src) as lines:
        for line in lines:
            if line.startswith("#"):
                if (item := _header_item(line)) and item[0] == "FASTA":
                    break
                continue
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) < 9:
                continue
            name, gene_feature = None, False
            if "=" in cols[8].split(";", 1)[0]:  # GFF3
                attrs = _parse_gff3_attrs(cols[8])
                description = attrs.get("description")
                gene_id = attrs.get("ID") if _is_gene(cols[2]) else None
                if gene_id:
                    name, gene_feature = attrs.get("Name"), True
                else:
                    description = description or attrs.get("product")
                    gene_id = attrs.get("gene_id")
                    if not gene_id and (parents := attrs.get("Parent")):
                        ids = (_strip_id_prefix(unquote(p)) for p in parents.split(","))
                        gene_id = next((p for p in ids if p in seen), None)
                gene_id, name, description = (
                    x and unquote(x) for x in (gene_id, name, description)
                )
            else:
                attrs = _parse_gtf_attrs(cols[8])
                gene_id, name = attrs.get("gene_id"), attrs.get("gene_name")
                description = attrs.get("gene_description") or attrs.get("description")
            if dev97:
                gene_id = _dev97_id(gene_id, gene_feature)
            elif gene_id:
                gene_id = _strip_id_prefix(gene_id)
            if gene_id:
                seen.add(gene_id)
                yield gene_id, name or None, description or None


def gtf_gene_ids(src) -> list[str]:
    """The distinct gene ids of a GTF or GFF3 file, in file order: e.g. to
    fill a reference extra's ``genes`` from a construct's GTF.

    Parameters
    ----------
    src
        A path, an http(s) URL (downloaded to a temporary file first), bytes,
        or an open file / buffer (text or binary; gzip is detected, in a
        binary buffer if it is seekable). A buffer is left open, at its
        position.

    Returns
    -------
    A GTF's ``gene_id "…"`` values (every row's: a construct GTF may list only
    exons); a GFF3's gene ids: the ``ID=`` of gene-type features, else a
    ``gene_id=`` attribute of any feature. Without a leading id prefix
    (``gene:``, ``gene-``, ``transcript:``, ``transcript-``, ``rna-``,
    ``cds-``; one).
    """
    return list(dict.fromkeys(gene_id for gene_id, _, _ in _gtf_rows(src)))


def gtf_genes(src):
    """The distinct genes of a GTF or GFF3 file, with their names and
    descriptions: e.g. a component's gene table for
    :func:`assign_components`.

    Parameters
    ----------
    src
        As :func:`gtf_gene_ids`.

    Returns
    -------
    A ``pandas.DataFrame`` with columns ``gene_id`` (as
    :func:`gtf_gene_ids`, in file order), ``gene_name``: a GTF's
    ``gene_name "…"`` (of any row of the gene), a GFF3's ``Name=`` of the
    gene feature; and ``description``: a GTF's ``gene_description "…"`` or
    ``description "…"``, a GFF3's ``description=`` (URL-decoded) of the gene
    feature, else the ``description=`` or ``product=`` of a feature under it
    (``Parent=``: NCBI's mRNA, ncRNA or CDS). Of each, the first non-empty
    value found, None if none.
    """
    return _gtf_genes(src)


def _gtf_genes(src, dev97: bool = False):
    import pandas as pd

    genes = {}
    for gene_id, name, description in _gtf_rows(src, dev97):
        old_name, old_description = genes.get(gene_id, (None, None))
        genes[gene_id] = (old_name or name, old_description or description)
    names, descriptions = zip(*genes.values()) if genes else ((), ())
    return pd.DataFrame(
        {"gene_id": list(genes), "gene_name": list(names),
         "description": list(descriptions)},
        dtype=object,
    )  # fmt: skip


def _suffix(src) -> str:
    """The extension of a path, URL or named buffer, lower-case, a ``.gz``
    skipped; "" if none."""
    name = src if isinstance(src, (str, os.PathLike)) else getattr(src, "name", None)
    if not isinstance(name, (str, os.PathLike)):
        return ""
    name = str(name)
    if name.startswith(("http://", "https://")):
        from urllib.parse import urlparse

        name = urlparse(name).path
    path = Path(name)
    if path.suffix.lower() == ".gz":
        path = Path(path.stem)
    return path.suffix.lower()


def read_gene_table(
    src, *, id_column=None, name_column=None, description_column=None, _dev98=False
):
    """A gene table from a delimited text file (TSV, or CSV), e.g. a
    component's gene table for :func:`assign_components`.

    Parameters
    ----------
    src
        As :func:`gtf_gene_ids`. Tab-separated, or comma-separated for a
        ``.csv`` (``.csv.gz``) or when the header has commas and no tab.
        The first line is the header: an id column (the first of
        ``gene_id``, ``id``, ``ID``, ``Gene stable ID``) and / or a name
        column (``gene_name``, ``name``, ``symbol``, ``Name``,
        ``gene_symbol``, ``Gene name``), as :func:`assign_components` reads
        them, and optionally a description column (``description``,
        ``desc``, ``product``, ``Gene description``) and a biotype column
        (``biotype``, ``gene_biotype``, ``gene_type``, ``Gene type``). A
        name is found as given, else ignoring case, spaces and underscores
        (``Gene_ID``, ``GENE NAME``; BioMart's headers). The hosted
        ``genes.tsv.gz`` tables (``gene_id``, ``name``, ``description``,
        ``biotype``) read as they are.
    id_column, name_column, description_column
        The header of the column to read as such instead (None: found as
        above). ``ValueError`` if the file has no such column.
    _dev98
        Private: find the columns as sclab 0.5.0.dev98 did (its aliases, as
        named only), to check a sha it recorded.

    Returns
    -------
    A ``pandas.DataFrame`` of the columns found, renamed ``gene_id``,
    ``gene_name``, ``description`` and ``biotype`` (in that order), every row as in the
    file, values as text (None if empty), ids without a leading id prefix
    (``gene:``, ``gene-``, ``transcript:``, ``transcript-``, ``rna-``,
    ``cds-``). ``ValueError`` without an id or name column.
    """
    import pandas as pd

    from ._gene_annotation import _strip_id_prefix

    with _source(src) as local, _lines(local) as lines:
        text = lines.read().removeprefix("\ufeff")  # Excel's CSV starts with a BOM
    header = text.split("\n", 1)[0]
    csv = _suffix(src) == ".csv" or ("\t" not in header and "," in header)
    table = pd.read_csv(io.StringIO(text), sep="," if csv else "\t", dtype=str)
    given = {"gene_id": id_column, "gene_name": name_column,
             "description": description_column}  # fmt: skip
    if missing := [c for c in given.values() if c is not None and c not in table]:
        raise ValueError(f"No column(s) {missing} in the gene table: it has "
                         f"{list(table.columns)}")  # fmt: skip
    aliases = _DEV98_COLUMNS if _dev98 else {
        "gene_id": _TABLE_ID_COLUMNS, "gene_name": _TABLE_NAME_COLUMNS,
        "description": _TABLE_DESCRIPTION_COLUMNS,
        "biotype": _TABLE_BIOTYPE_COLUMNS}  # fmt: skip
    if not _dev98:
        given["biotype"] = None
    picked = {k: c if c is not None else _pick(table, aliases[k], not _dev98)
              for k, c in given.items()}  # fmt: skip
    if picked["gene_id"] is None and picked["gene_name"] is None:
        raise ValueError(
            "A gene table needs a gene id column (one of "
            f"{list(_TABLE_ID_COLUMNS)}) or a name column (one of "
            f"{list(_TABLE_NAME_COLUMNS)}; case, spaces and underscores "
            f"ignored); got {list(table.columns)}. Pass id_column= (or "
            "name_column=) to name it"
        )
    out = pd.DataFrame(
        {k: table[c] for k, c in picked.items() if c is not None}, dtype=object
    )
    out = out.where(out.notna(), None)
    if "gene_id" in out:
        out["gene_id"] = out["gene_id"].map(_strip_id_prefix).astype(object)
    return out


_ANNOTATION_SUFFIXES = (".gtf", ".gff", ".gff3")
_TABLE_SUFFIXES = (".tsv", ".txt", ".csv")
# a GTF / GFF3 attribute column starts with a key and "=" (GFF3) or a space (GTF)
_ATTRIBUTES = re.compile(r"\s*[^\s=;\"]+(=|\s)")
_SNIFF_SOURCE_LINES = 1000  # comment lines skipped at most


def _is_annotation(src) -> bool:
    """The head of a path or seekable buffer is a GTF / GFF3: a
    ``##gff-version`` line, or a first data line of 9 tab-separated columns,
    start and end numbers, with attributes."""
    with _lines(src) as lines:
        for line in itertools.islice(lines, _SNIFF_SOURCE_LINES):
            if line.startswith("##gff-version"):
                return True
            if line.startswith("#") or not line.strip():
                continue
            cols = line.rstrip("\r\n").split("\t")
            return (
                len(cols) >= 9
                and cols[3].isdigit()
                and cols[4].isdigit()
                and bool(_ATTRIBUTES.match(cols[8]))
            )
    return False


def read_gene_source(src, *, _dev98=False):
    """A gene table from a GTF / GFF3 annotation (:func:`gtf_genes`) or a
    delimited table (:func:`read_gene_table`), whichever ``src`` is: e.g.
    an annotation's ``table`` in the registry, or a ``source`` the Gene Set
    Scores step recorded.

    Parameters
    ----------
    src
        As :func:`gtf_gene_ids` (a buffer that is not seekable is read into
        memory first), or a hosted table's stem (``"PlasmoDB-72_Pfalciparum3D7"``:
        its ``genes.tsv.gz``, see :data:`HOSTED_URL`). Its extension decides (``.gtf``, ``.gff``, ``.gff3``:
        annotation; ``.tsv``, ``.txt``, ``.csv``: table; each also
        ``.gz``), else its content: a ``##gff-version`` line, or a first
        data line of 9 tab-separated columns with GTF / GFF3 attributes, is
        an annotation; anything else a table.

    Returns
    -------
    The reader's DataFrame: ``gene_id``, ``gene_name`` and ``description``
    (a table: those of its columns found). Private ``_dev98``: a table as
    sclab 0.5.0.dev98 read it (``read_gene_table``'s ``_dev98``), None for
    an annotation.
    """
    src = _hosted(src, "genes.tsv.gz")
    with _source(src) as local:
        if hasattr(local, "read") and not local.seekable():
            data = local.read()
            local = io.StringIO(data) if isinstance(data, str) else io.BytesIO(data)
        suffix = _suffix(src)
        if suffix in _ANNOTATION_SUFFIXES or (
            suffix not in _TABLE_SUFFIXES and _is_annotation(local)
        ):
            return None if _dev98 else gtf_genes(local)
        return read_gene_table(local, _dev98=_dev98)


@functools.lru_cache(maxsize=4)
def _read_file(path: str, mtime_ns: int, size: int):
    """A run and a replay read a table twice (checked, then run): once per
    file version."""
    return read_gene_source(path)


def _read_source(source):
    """:func:`read_gene_source` of a path or URL; a local file once while
    its path, modification time and size stay the same."""
    try:
        st = os.stat(source)
    except (OSError, ValueError):  # a URL, or missing: read_gene_source says
        return read_gene_source(source)
    return _read_file(os.path.abspath(source), st.st_mtime_ns, st.st_size)


def source_holds(source, table) -> dict:
    """Whether a gene table's source file holds that table: e.g. before
    recording the table by its source (the Gene Set Scores step's check).

    Parameters
    ----------
    source
        As :func:`read_gene_source` takes it (a path or URL), read with it
        (a local file once while its path, modification time and size stay
        the same).
    table
        A gene table, as :func:`gene_table_sha` takes it.

    Returns
    -------
    ``{"ok", "source_n", "source_sha", "table_n", "table_sha", "error"}``:
    ``ok`` True if the source's table has the table's
    :func:`gene_table_sha`; the rows and sha of each (the source's None if
    it cannot be read); ``error`` why the source cannot be read
    (``"<exception type>: <message>"``), else None. A source that cannot be
    read is reported, not raised; a ``table`` that is not one raises
    ``ValueError``.
    """
    table_sha = gene_table_sha(table)  # raises for text
    frame = _table_frame(table)
    table_n = len(list(table)) if frame is None else len(frame)
    out = {"ok": False, "source_n": None, "source_sha": None,
           "table_n": table_n, "table_sha": table_sha, "error": None}  # fmt: skip
    try:
        got = _read_source(source)
    except Exception as e:
        return {**out, "error": f"{type(e).__name__}: {e}"}
    source_sha = gene_table_sha(got)
    return {**out, "ok": source_sha == table_sha, "source_n": len(got),
            "source_sha": source_sha}  # fmt: skip


# -- hosted tables and gene aliases -------------------------------------------

#: Where hosted tables live: ``<HOSTED_URL>/<stem>/<stem>.<kind>``, ``kind``
#: one of ``genes.tsv.gz``, ``aliases.tsv.gz``, ``meta.json``; a stem is
#: ``<Source>-<release>_<Genome>`` (``PlasmoDB-72_Pfalciparum3D7``,
#: ``Ensembl-116_Homo_sapiens.GRCh38``).
HOSTED_URL = "https://ref.sclab.bio/v1"
_STEM = re.compile(r"([A-Za-z][A-Za-z0-9]*)-([0-9][^_/\\]*)_([^/\\]+)")
# file name endings after a stem: hosted kinds, VEuPathDB's aliases, GFF / GTF
_STEM_ENDINGS = re.compile(
    r"(?:_GeneAliases\.txt|\.(?:genes|aliases)\.tsv|\.meta\.json|\.gff3?|\.gtf)"
    r"(?:\.gz)?$",
    re.IGNORECASE,
)
# a browser's mark on a second download, before the extensions: "name (2).txt"
_COPY_SUFFIX = re.compile(r" ?\(\d+\)(?=(?:\.[A-Za-z0-9]+)*$)")
ALIAS_COLUMNS = ("alias", "gene_id", "kind", "source", "source_release", "genome")
ALIAS_FORMATS = ("auto", "long", "veupathdb")
RESOLVE_STATUSES = ("same", "renamed", "ambiguous", "unknown")


def _stem_parts(src) -> dict:
    """``{"source", "release", "genome"}`` of a stem, or of a path / URL /
    named buffer whose file name is one plus a known ending
    (``PlasmoDB-68_Pfalciparum3D7_GeneAliases.txt``,
    ``Ensembl-116_Homo_sapiens.GRCh38.aliases.tsv.gz``), a download's
    ``" (2)"`` ignored; {} if not one."""
    name = src if isinstance(src, (str, os.PathLike)) else getattr(src, "name", None)
    if not isinstance(name, (str, os.PathLike)):
        return {}
    name = str(name)
    if name.startswith(("http://", "https://")):
        from urllib.parse import urlparse

        name = urlparse(name).path
    base = _COPY_SUFFIX.sub("", os.path.basename(name))
    m = _STEM.fullmatch(_STEM_ENDINGS.sub("", base))
    return dict(zip(("source", "release", "genome"), m.groups())) if m else {}


def _hosted(src, kind: str):
    """A bare stem (not a URL, a path with a folder or an existing file) as
    the URL of its hosted ``kind``; anything else as is."""
    if (
        isinstance(src, str)
        and _STEM.fullmatch(src)
        and not _STEM_ENDINGS.search(src)
        and not src.startswith(("http://", "https://"))
        and not os.path.exists(src)
    ):
        return f"{HOSTED_URL}/{src}/{src}.{kind}"
    return src


def read_gene_aliases(src, *, format="auto"):
    """A gene alias table: past ids, symbols and synonyms of a release's genes.

    Parameters
    ----------
    src
        As :func:`gtf_gene_ids` (a path, an http(s) URL, bytes or a buffer),
        or a hosted table's stem (``"PlasmoDB-72_Pfalciparum3D7"``: its
        ``aliases.tsv.gz``, see :data:`HOSTED_URL`).
    format
        ``"long"``: a tab-separated table (plain or gzip) with a header and
        at least the columns ``alias`` and ``gene_id``; ``kind``,
        ``source``, ``source_release`` and ``genome`` are read if present
        (the hosted ``aliases.tsv.gz``: ``alias, gene_id, kind, source``).
        ``"veupathdb"``: VEuPathDB's ``<Site>-<N>_<Genome>_GeneAliases.txt``,
        tab-separated without a header: the current gene id, then its past
        ids (any number), each read as kind ``old_id``, source ``<Site>``.
        ``"auto"``: ``"long"`` if the first line has ``alias`` and
        ``gene_id`` columns, else ``"veupathdb"``.

    Returns
    -------
    A ``pandas.DataFrame`` with columns ``alias``, ``gene_id``, ``kind``
    (``old_id``, ``symbol`` or ``synonym``), ``source``, ``source_release``
    and ``genome`` (:data:`ALIAS_COLUMNS`), values as text, None if missing.
    ``source`` (VEuPathDB: always), ``source_release`` and ``genome`` missing
    in the file come from the stem or file name (``<Source>-<release>_<Genome>``,
    e.g. ``ToxoDB-72_TgondiiME49_GeneAliases.txt``: ``ToxoDB``, ``72``,
    ``TgondiiME49``). ``df.attrs["source"]``: ``src`` if text or a path.
    """
    import pandas as pd

    if format not in ALIAS_FORMATS:
        raise ValueError(f"format must be one of {ALIAS_FORMATS}, not {format!r}")
    url = _hosted(src, "aliases.tsv.gz")
    parts = _stem_parts(url)
    with _source(url) as local, _lines(local) as lines:
        text = lines.read().removeprefix("\ufeff")
    header = text.split("\n", 1)[0].rstrip("\r").split("\t")
    if format == "auto":
        format = "long" if {"alias", "gene_id"} <= set(header) else "veupathdb"
    if format == "long":
        table = pd.read_csv(io.StringIO(text), sep="\t", dtype=str)
        if missing := [c for c in ("alias", "gene_id") if c not in table]:
            raise ValueError(
                f"A long alias table needs the columns 'alias' and 'gene_id' "
                f"(missing {missing}); got {list(table.columns)}"
            )
    else:
        rows = []
        for line in text.splitlines():
            current, *past = line.rstrip("\r").split("\t")
            rows += [(old, current) for old in past if old.strip() and current]
        table = pd.DataFrame(rows, columns=["alias", "gene_id"], dtype=object)
        table["kind"] = "old_id"
    fill = {"source": parts.get("source"), "source_release": parts.get("release"),
            "genome": parts.get("genome")}  # fmt: skip
    for c in ALIAS_COLUMNS:
        if c not in table:
            table[c] = fill.get(c)
        elif fill.get(c) is not None:
            table[c] = table[c].fillna(fill[c])
    table = table[list(ALIAS_COLUMNS)].astype(object)
    table = table.where(table.notna(), None)
    table = table[table["alias"].notna() & table["gene_id"].notna()]
    table = table.reset_index(drop=True)
    if isinstance(src, (str, os.PathLike)):
        table.attrs["source"] = str(src)
    return table


def _aliases_sha(aliases) -> str:
    """``"sha256:<hex>"`` of an alias table's ``alias``, ``gene_id`` and
    ``kind`` (as :func:`gene_table_sha`: rows as text joined by tabs,
    sorted, joined by newlines), to record it."""
    import pandas as pd

    cells = [["" if pd.isna(v) else str(v) for v in aliases[c]]
             for c in ("alias", "gene_id", "kind") if c in aliases]  # fmt: skip
    rows = sorted("\t".join(row) for row in zip(*cells))
    return "sha256:" + hashlib.sha256("\n".join(rows).encode()).hexdigest()


def _current_ids(genes) -> list:
    """The gene ids of a gene table (as :func:`assign_components` takes it:
    its id column, or the ids of a sequence)."""
    frame = _table_frame(genes)
    if frame is None:
        return list(genes)
    column = _pick(frame, _TABLE_ID_COLUMNS)
    return [] if column is None else list(frame[column].dropna())


def resolve_gene_ids(ids, aliases, *, genes=None):
    """Resolve gene ids of an older release to the current ones.

    Ids are compared without a leading id prefix (``gene:``, ``rna-``, ...)
    as written first, then across a version suffix (``.1``) that only one side
    has: in this order, the id is a current gene id (``same``), then an alias
    of one or more current genes. An id with a version never matches an alias
    or current id with another one (``ENSG….3`` is not ``ENSG….15``, nor
    ``MAL13P1.200`` ``MAL13P1.100``). An id without a version is also the
    current ``ENSG….15`` if only one current id has that base and the id is
    not itself an alias. A current id is returned as ``genes`` writes it
    (versioned, if it is). Every alias kind resolves (``old_id``, ``symbol``,
    ``synonym``). Targets that differ only by a version / transcript suffix
    (``X.1``, ``X.2``) count as one: ``X`` if it is a current gene id (else
    the suffixed id when it is the only one).

    Parameters
    ----------
    ids
        The ids to resolve (e.g. ``adata.var_names``).
    aliases
        An alias table, as :func:`read_gene_aliases` returns (columns
        ``alias`` and ``gene_id`` at least).
    genes
        Optional: a gene table (as :func:`assign_components` takes it, e.g.
        :func:`read_gene_source`'s) whose ids also count as current; the
        current gene ids are the aliases' ``gene_id`` values plus these.

    Returns
    -------
    A ``pandas.DataFrame`` indexed by ``ids`` with ``gene_id`` (the current
    id; None unless ``same`` or ``renamed``), ``status`` (``same``,
    ``renamed``: one target, ``ambiguous``: several, ``unknown``: none) and
    ``targets`` (the current ids found, sorted, joined by ``";"``; text so
    that it survives h5ad; "" for ``unknown``).
    """
    import pandas as pd

    from ._gene_annotation import _VERSION, _strip_id_prefixes, _strip_version

    index = pd.Index(ids)
    aliases = aliases[aliases["alias"].notna() & aliases["gene_id"].notna()]
    current = set(_strip_id_prefixes(pd.Index(aliases["gene_id"], dtype=object)))
    table_ids = set()
    if genes is not None:
        table_ids = set(
            _strip_id_prefixes(pd.Index(_current_ids(genes), dtype=object))
        )
        current |= table_ids

    def one_version(ids) -> dict:
        """``{id without its version: the versioned id}``, where only one of
        ``ids`` has that base."""
        out = {}
        for c in ids:
            if (base := _VERSION.sub(r"\1", c)) != c:
                out[base] = None if base in out else c
        return {base: c for base, c in out.items() if c is not None}

    in_table = one_version(table_ids)
    versioned = {**one_version(current), **in_table}  # the table's first

    def written(c: str) -> str:
        return c if c in table_ids else in_table.get(c, c)

    names = pd.Index(aliases["alias"], dtype=object)
    keys = _strip_id_prefixes(names)
    targets = _strip_id_prefixes(pd.Index(aliases["gene_id"], dtype=object))
    exact, loose = {}, {}
    for key, loose_key, target in zip(keys, _strip_version(keys), targets):
        exact.setdefault(key, set()).add(target)
        loose.setdefault(loose_key, set()).add(target)

    def collapse(found: set) -> list:
        groups = {}
        for t in found:
            groups.setdefault(_VERSION.sub(r"\1", t), set()).add(t)
        out = {
            base if base in current or len(members) > 1 else next(iter(members))
            for base, members in groups.items()
        }
        return sorted(out)

    raw = _strip_id_prefixes(index)
    rows, cache = [], {}
    for r, loose_r in zip(raw, _strip_version(raw)):
        # a version is only ever dropped from one side: MAL13P1.200 is neither a
        # current MAL13P1.5 nor the alias MAL13P1.100
        bare = loose_r == r
        hit = r if r in current else None
        if hit is None and bare and r not in exact:  # an alias as written wins
            hit = versioned.get(r)
        elif hit is None and loose_r in current and written(loose_r) == loose_r:
            hit = loose_r
        if hit is not None:
            hit = written(hit)
            rows.append((hit, "same", hit))
            continue
        found = exact.get(r) or (loose.get(r) if bare else exact.get(loose_r))
        if not found:
            rows.append((None, "unknown", ""))
            continue
        key = frozenset(found)
        if key not in cache:
            cache[key] = sorted({written(t) for t in collapse(found)})
        hits = cache[key]
        if len(hits) == 1:
            rows.append((hits[0], "renamed", hits[0]))
        else:
            rows.append((None, "ambiguous", ";".join(hits)))
    columns = ["gene_id", "status", "targets"]
    return pd.DataFrame(rows, columns=columns, index=index, dtype=object)

