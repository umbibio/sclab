"""A registry of organisms, genomes (assemblies) and annotation releases.

sclab owns the JSON format (version 1) and the built-in entries
(:func:`presets`); an app keeps the user's own entries and passes them in
explicitly (:func:`load`). There is no module-level state to register into:
a result depends only on the registry it was given, so History replays and
generated code reproduce it.

Format v1 (plain JSON; every entry has an ``id`` unique within its section,
references between entries use ids, ``name`` is only for display)::

    {"version": 1,
     "organisms":   [{"id", "name", "taxon_id"?: str | None, "strain"?: str}],
     "genomes":     [{"id", "name", "organism": <organism id>,
                      "aliases"?: [str], "build_regex"?: str,
                      "id_patterns"?: [{"prefix": "TGME49_"} | {"regex": "..."},
                                       each with an optional "label"],
                      "organism_level"?: bool, "source"?: str}],
     "annotations": [{"id", "genome": <genome id>, "release", "date"?,
                      "source"?, "url"?, "table"?}]}

- ``prefix``: matches gene ids that start with it, followed by a digit
  (``TGME49_`` matches ``TGME49_200010``), also after a non-alphanumeric
  character (barnyard ids such as ``GRCh38_ENSG…``). ``regex``: any regular
  expression, matched the same way (same guard, ``re.search``).
- ``build_regex``: a build name (``var["genome"]``, an annotation's
  ``#!genome-version``) matching it at its start, case-insensitive, belongs
  to this genome.
- ``organism_level``: the genome stands for the organism's gene ids in any
  assembly (Ensembl's ``ENSG…``, FlyBase's ``FBgn…``): guessing reports the
  organism without a genome. Strain genomes (``ME49``: ``TGME49_…``) are not
  organism-level, and guessing reports their name as the genome.

Built-in ids start with ``builtin:`` and never change.

Pure Python (stdlib only at import), so it loads fast and runs in Pyodide.
"""

import copy
import gzip
import io
import json
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "Registry",
    "count_matches",
    "load",
    "presets",
    "sniff_annotation",
]

VERSION = 1
BUILTIN = "builtin:"
# a gene id pattern must not follow a letter or digit: barnyard ids carry a
# genome prefix (GRCh38_ENSG…)
GUARD = "(?<![A-Za-z0-9])"

# -- built-in entries ---------------------------------------------------------

# (slug, name, NCBI taxon id, strain or None). Ids: NCBI Taxonomy, verified on
# 2026-12-24 (https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=taxonomy&id=<id>).
# Species rank, except S288C (strain) and the dog (NCBI ranks it a subspecies)
_ORGANISMS = [
    ("homo-sapiens", "Homo sapiens", "9606", None),
    ("mus-musculus", "Mus musculus", "10090", None),
    ("rattus-norvegicus", "Rattus norvegicus", "10116", None),
    ("danio-rerio", "Danio rerio", "7955", None),
    ("gallus-gallus", "Gallus gallus", "9031", None),
    ("sus-scrofa", "Sus scrofa", "9823", None),
    ("bos-taurus", "Bos taurus", "9913", None),
    ("macaca-mulatta", "Macaca mulatta", "9544", None),
    ("macaca-fascicularis", "Macaca fascicularis", "9541", None),
    ("pan-troglodytes", "Pan troglodytes", "9598", None),
    ("canis-lupus-familiaris", "Canis lupus familiaris", "9615", None),
    ("xenopus-tropicalis", "Xenopus tropicalis", "8364", None),
    ("drosophila-melanogaster", "Drosophila melanogaster", "7227", None),
    ("caenorhabditis-elegans", "Caenorhabditis elegans", "6239", None),
    ("arabidopsis-thaliana", "Arabidopsis thaliana", "3702", None),
    ("saccharomyces-cerevisiae", "Saccharomyces cerevisiae", "4932", None),
    ("saccharomyces-cerevisiae-s288c", "Saccharomyces cerevisiae", "559292", "S288C"),
    ("plasmodium-falciparum", "Plasmodium falciparum", "5833", None),
    ("plasmodium-berghei", "Plasmodium berghei", "5821", None),
    ("plasmodium-yoelii", "Plasmodium yoelii", "5861", None),
    ("plasmodium-vivax", "Plasmodium vivax", "5855", None),
    ("plasmodium-knowlesi", "Plasmodium knowlesi", "5850", None),
    ("toxoplasma-gondii", "Toxoplasma gondii", "5811", None),
    ("leishmania-major", "Leishmania major", "5664", None),
    ("trypanosoma-brucei", "Trypanosoma brucei", "5691", None),
]
# other taxon ids found in annotation headers: id -> the organism's id above
_TAXON_ALIASES = {"36329": "5833"}  # P. falciparum 3D7 (isolate), e.g. PlasmoDB
# named assemblies: (name, organism slug, aliases); their build_regex is the
# name or an alias (each a subset of the organism-level entry's below)
_ASSEMBLIES = [
    ("GRCh38", "homo-sapiens", ["hg38"]),
    ("GRCh37", "homo-sapiens", ["hg19"]),
    ("GRCm39", "mus-musculus", ["mm39"]),
    ("GRCm38", "mus-musculus", ["mm10"]),
    ("mRatBN7.2", "rattus-norvegicus", ["rn7"]),
    ("GRCz11", "danio-rerio", ["danRer11"]),
    ("BDGP6", "drosophila-melanogaster", ["dm6"]),
    ("WBcel235", "caenorhabditis-elegans", ["ce11"]),
    ("TAIR10", "arabidopsis-thaliana", []),
    ("R64", "saccharomyces-cerevisiae-s288c", ["sacCer3"]),
    ("Mmul_10", "macaca-mulatta", ["rheMac10"]),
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
# strain genomes with strain-specific gene ids: (name, organism slug, prefix)
_STRAINS = [
    ("3D7", "plasmodium-falciparum", "PF3D7_"),
    ("ANKA", "plasmodium-berghei", "PBANKA_"),
    ("17X", "plasmodium-yoelii", "PY17X_"),
    ("P01", "plasmodium-vivax", "PVP01_"),
    ("H", "plasmodium-knowlesi", "PKNH_"),
    ("ME49", "toxoplasma-gondii", "TGME49_"),
    ("GT1", "toxoplasma-gondii", "TGGT1_"),
    ("Friedlin", "leishmania-major", "LmjF."),
    ("TREU927", "trypanosoma-brucei", "Tb927."),
]


def _preset_data() -> dict:
    """The built-in entries in the v1 format (not normalized). The genomes'
    order is the guessing order: named assemblies, organism-level, strains."""
    organisms = [
        {"id": BUILTIN + slug, "name": name, "taxon_id": taxon_id}
        | ({"strain": strain} if strain else {})
        for slug, name, taxon_id, strain in _ORGANISMS
    ]
    genomes = [
        {
            "id": BUILTIN + name,
            "name": name,
            "organism": BUILTIN + organism,
            "aliases": aliases,
            "build_regex": "|".join(re.escape(n) for n in [name, *aliases]),
        }
        for name, organism, aliases in _ASSEMBLIES
    ]
    names = {slug: name for slug, name, _, strain in _ORGANISMS if not strain}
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
    genomes += [
        {
            "id": BUILTIN + name,
            "name": name,
            "organism": BUILTIN + organism,
            "id_patterns": [{"prefix": prefix}],
            "source": "VEuPathDB",
        }
        for name, organism, prefix in _STRAINS
    ]
    return {"version": VERSION, "organisms": organisms, "genomes": genomes}


# -- validation and normalization ---------------------------------------------

_SECTIONS = ("organisms", "genomes", "annotations")
# section: {key: (type, required)}; values may also be None unless required
_KEYS = {
    "organisms": {
        "id": (str, True),
        "name": (str, True),
        "taxon_id": (str, False),
        "strain": (str, False),
    },
    "genomes": {
        "id": (str, True),
        "name": (str, True),
        "organism": (str, True),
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
}
# keys load() adds; dropped from its input (to_dict() output reloads as is)
_DERIVED = {
    "organisms": ("source_kind",),
    "genomes": ("organism_name", "taxon_id", "source_kind"),
    "annotations": ("genome_name", "organism_id", "taxon_id", "source_kind"),
}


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
    if section == "genomes":
        aliases = out["aliases"] or []
        if not all(isinstance(a, str) and a for a in aliases):
            raise ValueError(f"{where}: aliases must be non-empty text")
        out["aliases"] = list(aliases)
        if out["build_regex"] is not None:
            try:
                re.compile(out["build_regex"], re.IGNORECASE)
            except re.error as e:
                raise ValueError(
                    f"{where}: invalid build_regex {out['build_regex']!r}: {e}"
                ) from None
        out["id_patterns"] = [_pattern(p, where) for p in out["id_patterns"] or []]
        out["organism_level"] = bool(out["organism_level"])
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
    genomes: tuple
    annotations: tuple

    def to_dict(self) -> dict:
        """The v1 dict of every entry, normalized (``load`` reads it back
        to an equal registry)."""
        return copy.deepcopy(
            {
                "version": VERSION,
                "organisms": list(self.organisms),
                "genomes": list(self.genomes),
                "annotations": list(self.annotations),
            }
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
    for g in out["genomes"]:
        o = resolve(organisms, g["organism"], g, "genomes", "organism")
        g["organism_name"], g["taxon_id"] = o["name"], o["taxon_id"]
    genomes = {g["id"]: g for g in out["genomes"]}
    for a in out["annotations"]:
        g = resolve(genomes, a["genome"], a, "annotations", "genome")
        a["genome_name"], a["organism_id"] = g["name"], g["organism"]
        a["taxon_id"] = g["taxon_id"]
    return Registry(*(tuple(out[s]) for s in _SECTIONS))


def presets() -> Registry:
    """The built-in organisms, genomes and annotations, normalized as
    :func:`load` returns them (a new object each call)."""
    return load({})


def load(obj, *, presets=True) -> Registry:
    """Validate and normalize a genome registry, merged over the built-ins.

    Parameters
    ----------
    obj
        A v1 dict (full or partial: e.g. one genome and its organism), a JSON
        string, a path to a ``.json`` file or a :class:`Registry`. Missing
        sections are empty; ``"version"`` defaults to 1.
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
    a bool) and ``"source_kind"``: ``"preset"`` or ``"user"``. Genomes add
    ``organism_name`` and ``taxon_id``; annotations ``genome_name``,
    ``organism_id`` and ``taxon_id``. These derived keys are ignored on input.

    Raises
    ------
    ValueError
        For a malformed entry, an unknown key, an id listed twice in a
        section, a regex that does not compile (naming the entry), or a
        reference to an unknown id.
    """
    user = _entries(_read(obj))
    base = _entries(_preset_data()) if presets else dict.fromkeys(_SECTIONS, [])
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


def _taxon_organism(registry: Registry, taxon_id: str) -> dict | None:
    """The first organism with ``taxon_id``, else with the id it is an alias
    of (``_TAXON_ALIASES``)."""
    ids = (taxon_id, _TAXON_ALIASES.get(taxon_id, taxon_id))
    return next(
        (o for i in ids for o in registry.organisms if o["taxon_id"] == i), None
    )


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
    and ``"organism"`` (a name) if the taxon id or the build is known.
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
    elif build and (genome := _build_genome(reg, build)):
        out["organism"] = genome["organism_name"]
    return out
