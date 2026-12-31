"""Gene sets: plain JSON shapes, gene lists, and GO sets from an OBO + GAF.

A **set** (``kind`` ``"qc"``: a set to score per cell, e.g. ribosomal
genes; ``"enrichment"``: a set to test)::

    {"id", "name", "kind": "qc" | "enrichment",
     "component": <genome / extra id of a reference> | None,
     "genes": [str], "source": <source>}

A **collection** groups sets from one source::

    {"id", "name", "component"?: str | None, "source": <source>, "sets": [set]}

A **source** is ``{"kind": "custom"}`` or, for a GO set read from a GAF,
``{"kind": "gaf", "gaf": <file name>, "go_release": <the OBO's data-version>,
"namespace": "BP" | "MF" | "CC", "term": "GO:…"}`` (a collection's has no
``"term"``). Ids may contain ``":"`` (``GO:0006412``, ``builtin:ME49``).

GO sets reproduce the method of the *T. gondii* GRN paper (the lab's
``tgrn.ontology``, which reads with GOATOOLS): :func:`read_gaf` keeps GAF
column 2 as the gene id and drops ``NOT``-qualified and ``ND`` rows, as
GOATOOLS' ``GafReader`` does by default (IEA is kept); with an ontology, an
``alt_id`` becomes its primary term and an obsolete term its single
``replaced_by`` (one hop), otherwise it is dropped. :func:`go_collections`
propagates along ``is_a`` and ``part_of`` only (not ``regulates``), splits by
the ontology's namespace, keeps sets of at least 3 genes and removes the
three roots.

The Gene Ontology: Ashburner et al. (2000), Nature Genetics 25, 25–29,
https://doi.org/10.1038/75556; The Gene Ontology Consortium (2023), Genetics
224, iyad031, https://doi.org/10.1093/genetics/iyad031. GOATOOLS:
Klopfenstein et al. (2018), Scientific Reports 8, 10872,
https://doi.org/10.1038/s41598-018-28948-z (BSD-2-Clause; no code copied,
its default filters are reproduced).

Pure Python (stdlib at import; :func:`match` uses pandas), Pyodide-safe.
"""

import io
import json
import re

from ._citations import record_citations
from .genomes import _lines

__all__ = [
    "Ontology",
    "go_collections",
    "match",
    "match_key",
    "parse_gene_list",
    "read_gaf",
    "read_obo",
    "to_json",
    "validate",
]

KINDS = ("qc", "enrichment")
NAMESPACES = {
    "biological_process": "BP",
    "molecular_function": "MF",
    "cellular_component": "CC",
}
_NS_NAMES = {v: k.replace("_", " ") for k, v in NAMESPACES.items()}
_SET_KEYS = {"id", "name", "kind", "component", "genes", "source"}
_COLLECTION_KEYS = {"id", "name", "component", "source", "sets"}
_GAF_KEYS = {"kind", "gaf", "go_release", "namespace", "term"}


# -- shapes -------------------------------------------------------------------


def _text(obj: dict, key: str, where: str, optional: bool = False) -> None:
    value = obj.get(key)
    if value is None and optional:
        return
    if not isinstance(value, str) or (not value and not optional):
        raise ValueError(f"{where}: {key!r} must be a non-empty string, got {value!r}")


def _source(source, where: str, in_set: bool) -> None:
    if not isinstance(source, dict):
        raise ValueError(f"{where}: 'source' must be a dict, got {source!r}")
    if source.get("kind") == "custom":
        if set(source) != {"kind"}:
            raise ValueError(f"{where}: a custom source has only 'kind'")
        return
    if source.get("kind") != "gaf":
        raise ValueError(f"{where}: source 'kind' must be 'custom' or 'gaf'")
    keys = _GAF_KEYS if in_set else _GAF_KEYS - {"term"}
    if set(source) != keys:
        raise ValueError(f"{where}: a gaf source has the keys {sorted(keys)}")
    _text(source, "gaf", where, optional=True)
    _text(source, "go_release", where, optional=True)
    if source["namespace"] not in _NS_NAMES:
        raise ValueError(f"{where}: source 'namespace' must be BP, MF or CC")
    if in_set:
        _text(source, "term", where)


def _validate_set(obj, where: str) -> None:
    if not isinstance(obj, dict):
        raise ValueError(f"{where}: a gene set is a dict, got {type(obj).__name__}")
    if missing := _SET_KEYS - set(obj):
        raise ValueError(f"{where}: missing {sorted(missing)}")
    if unknown := set(obj) - _SET_KEYS:
        raise ValueError(f"{where}: unknown keys {sorted(unknown)}")
    _text(obj, "id", where)
    _text(obj, "name", where)
    _text(obj, "component", where, optional=True)
    if obj["kind"] not in KINDS:
        raise ValueError(f"{where}: 'kind' must be one of {KINDS}")
    genes = obj["genes"]
    if not isinstance(genes, list) or not all(isinstance(g, str) for g in genes):
        raise ValueError(f"{where}: 'genes' must be a list of strings")
    _source(obj["source"], where, in_set=True)


def validate(obj) -> None:
    """Check a gene set or a collection (a dict with ``"sets"``).

    Raises ``ValueError`` naming what is wrong: a missing or unknown key, a
    wrong type, a ``kind`` other than ``"qc"`` / ``"enrichment"``, a
    malformed source, or a set id repeated within a collection.
    """
    if not isinstance(obj, dict) or "sets" not in obj:
        id = obj.get("id") if isinstance(obj, dict) else obj
        _validate_set(obj, f"gene set {id!r}")
        return
    where = f"collection {obj.get('id')!r}"
    if missing := _COLLECTION_KEYS - {"component"} - set(obj):
        raise ValueError(f"{where}: missing {sorted(missing)}")
    if unknown := set(obj) - _COLLECTION_KEYS:
        raise ValueError(f"{where}: unknown keys {sorted(unknown)}")
    _text(obj, "id", where)
    _text(obj, "name", where)
    _text(obj, "component", where, optional=True)
    _source(obj["source"], where, in_set=False)
    if not isinstance(obj["sets"], list):
        raise ValueError(f"{where}: 'sets' must be a list")
    seen = set()
    for s in obj["sets"]:
        _validate_set(s, f"{where}, set {s.get('id') if isinstance(s, dict) else s!r}")
        if s["id"] in seen:
            raise ValueError(f"{where}: set id {s['id']!r} is repeated")
        seen.add(s["id"])


def to_json(obj) -> str:
    """A gene set or collection, validated (:func:`validate`), as JSON text."""
    validate(obj)
    return json.dumps(obj)


# -- gene lists ---------------------------------------------------------------


def parse_gene_list(text: str) -> list[str]:
    """Gene names from pasted text: separated by whitespace, commas,
    semicolons or newlines; ``#`` starts a comment (to the end of its line);
    repeats dropped, first occurrence kept."""
    words = (
        w
        for line in text.splitlines()
        for w in re.split(r"[\s,;]+", line.split("#", 1)[0])
        if w
    )
    return list(dict.fromkeys(words))


def match(genes, var_names, ids=None) -> dict:
    """Which ``var_names`` a gene list names, versions stripped on both sides
    (``ENSG00000141510.5`` matches ``ENSG00000141510``), as Attach Gene Info
    matches ids.

    ``ids``: one value per ``var_names`` entry to compare the list with
    instead, e.g. ``adata.var["gene_id"]`` after
    :func:`sclab.tools.annotate.split_genomes` (``Pf_PF3D7_0100100`` is
    named by ``PF3D7_0100100``; see :func:`match_key`). None (default): the
    ``var_names``.

    Returns ``{"matched": [var_names entries, in their order], "unmatched":
    [genes of the list naming none, in its order]}``.
    """
    import pandas as pd

    from ._gene_annotation import _strip_version

    genes = pd.Index([str(g) for g in genes], dtype=object)
    names = pd.Index([str(n) for n in var_names], dtype=object)
    keys = names if ids is None else pd.Index([str(i) for i in ids], dtype=object)
    if len(keys) != len(names):
        raise ValueError(f"ids: {len(keys)} values for {len(names)} var_names")
    g, n = _strip_version(genes), _strip_version(keys)
    return {
        "matched": names[n.isin(g)].tolist(),
        "unmatched": genes[~g.isin(n)].tolist(),
    }


def match_key(adata, genes=None) -> str | None:
    """The ``var`` column gene lists match on in the steps (Gene Set Scores,
    Enrichment, scType; None: the ``var_names``). Library functions take it
    as ``key=`` (default None).

    ``genes`` (the genes the lists name, pooled; versions stripped, as
    :func:`match` compares them): the candidate that most of them match, of
    ``var["gene_id"]``, the first name column ``var`` has (``gene_name``,
    ``symbol``, ``gene_symbols``, ``Name``, ``feature_name``) and the
    ``var_names``; a tie goes to ``"gene_id"`` when the rule below gives
    it, else to the ``var_names``, then the name column. Content decides,
    so a symbol list matches symbol ``var_names`` (or a name column) also
    when the file came with ``gene_id``, and a prefixed list matches
    prefixed ``var_names`` after a split. The steps pick their default so.

    None (default): ``"gene_id"`` when ``var["gene_id"]`` and
    ``var["gene_genome"]`` came with the file (sclab-reads) or from
    :func:`sclab.tools.annotate.split_genomes`, as for
    :func:`~sclab.tools.annotate.attach_gene_info`'s ``key``; else None."""
    from ._gene_annotation import _id_key

    if genes is None:
        return _id_key(adata)
    return _best_key(adata, genes)


def _best_key(adata, genes, fold: bool = False) -> str | None:
    """:func:`match_key` with ``genes``; ``fold``: also ignoring case
    (scType's rule without ``match_case``)."""
    from ._gene_annotation import NAME_COLUMNS, _id_key

    columns = adata.var.columns
    name = next((c for c in NAME_COLUMNS if c in columns), None)
    first = ["gene_id"] if _id_key(adata) == "gene_id" else []
    order = [*first, None, name, "gene_id"]  # max() keeps the first of a tie
    candidates = [c for c in dict.fromkeys(order) if c is None or c in columns]
    listed = _listed(genes, fold)
    return max(candidates, key=lambda c: _n_matched(adata, listed, c, fold))


def _listed(genes, fold: bool = False):
    """The distinct genes of a list, versions stripped as :func:`match`
    strips them (casefolded if ``fold``)."""
    import pandas as pd

    from ._gene_annotation import _strip_version

    listed = pd.Index(list(dict.fromkeys(map(str, genes))), dtype=object)
    listed = _strip_version(listed)
    return listed.str.casefold().unique() if fold else listed.unique()


def _n_matched(adata, listed, key, fold: bool = False) -> int:
    """How many genes of ``listed`` (:func:`_listed`) name a gene of
    ``var[key]`` (None: the ``var_names``), as :func:`match` matches."""
    import pandas as pd

    values = _var_values(adata, key)
    return int(pd.Index(listed).isin(values.str.casefold() if fold else values).sum())


def _var_values(adata, key):
    """``var[key]`` (None: the ``var_names``) as :func:`match` compares it:
    text, versions stripped."""
    import pandas as pd

    from ._gene_annotation import _strip_version

    values = adata.var_names if key is None else _ids(adata, key)
    return _strip_version(pd.Index(values, dtype=object).astype(str))


def _ids(adata, key):
    """``match``'s ``ids`` for a ``var`` column ``key`` (a missing value: the
    var_name); None for ``key=None``."""
    if key is None:
        return None
    if key not in adata.var.columns:
        raise ValueError(f"key: adata.var has no column {key!r}")
    values = adata.var[key].astype(object)
    return values.where(values.notna(), adata.var_names.to_series(index=values.index))


# -- OBO / GAF ----------------------------------------------------------------


def _open(src):
    return _lines(io.BytesIO(src) if isinstance(src, bytes | bytearray) else src)


def _ref(value: str) -> str:
    """``GO:0000001 {source="x"} ! name`` -> ``GO:0000001``."""
    return value.split("!", 1)[0].split("{", 1)[0].strip()


class Ontology:
    """An OBO ontology, as :func:`read_obo` reads it.

    ``terms``: id -> ``{"name", "namespace"`` (``"BP"`` / ``"MF"`` / ``"CC"``,
    or the OBO's name for another), ``"parents"`` (``is_a`` and ``part_of``
    targets, in file order), ``"obsolete"``, ``"replaced_by"`` (a list)``}``;
    ``alt_ids``: alt_id -> primary id; ``data_version``: the header's
    ``data-version`` (``"releases/2026-05-19"``) or None.
    """

    def __init__(self, terms: dict, alt_ids: dict, data_version: str | None):
        self.terms, self.alt_ids, self.data_version = terms, alt_ids, data_version
        self._ancestors: dict[str, frozenset] = {}

    def __repr__(self) -> str:
        return f"Ontology({len(self.terms)} terms, data_version={self.data_version!r})"

    def resolve(self, term: str) -> str | None:
        """The live primary id ``term`` stands for: itself, the primary of an
        alt_id, or an obsolete term's single ``replaced_by`` (one hop, as the
        lab's ``tgrn.ontology.resolve_go_ids``); None for an obsolete term
        without exactly one replacement (``consider`` is never followed) or an
        unknown id."""
        term = self.alt_ids.get(term, term)
        entry = self.terms.get(term)
        if entry is None:
            return None
        if not entry["obsolete"]:
            return term
        if len(entry["replaced_by"]) != 1:
            return None
        successor = self.alt_ids.get(entry["replaced_by"][0], entry["replaced_by"][0])
        return successor if successor in self.terms else None

    def ancestors(self, term: str) -> frozenset:
        """Every term reached from ``term`` along ``is_a`` and ``part_of``,
        without ``term`` itself (cycle-safe, memoized)."""
        if (hit := self._ancestors.get(term)) is not None:
            return hit
        seen: set[str] = set()
        stack = list(self.terms[term]["parents"]) if term in self.terms else []
        while stack:
            t = stack.pop()
            if t not in seen:
                seen.add(t)
                stack.extend(self.terms[t]["parents"] if t in self.terms else ())
        self._ancestors[term] = out = frozenset(seen)
        return out

    def roots(self) -> set[str]:
        """The live BP / MF / CC terms without parents (the three roots)."""
        return {
            t
            for t, e in self.terms.items()
            if not e["obsolete"] and not e["parents"] and e["namespace"] in _NS_NAMES
        }


def read_obo(src) -> Ontology:
    """Read an OBO file (``go.obo``): a path, bytes or an open file / buffer,
    plain or gzip (detected in a seekable buffer).

    Reads the ``[Term]`` stanzas' ``id``, ``name``, ``namespace``,
    ``alt_id``, ``is_a``, ``relationship: part_of`` (other relationships,
    e.g. ``regulates``, ``has_part``, are not parents), ``is_obsolete`` and
    ``replaced_by``, and the header's ``data-version``. Obsolete terms are
    kept, so :meth:`Ontology.resolve` can map them.
    """
    terms: dict[str, dict] = {}
    alt_ids: dict[str, str] = {}
    data_version = None
    term = None  # the [Term] being read, None in the header or another stanza
    in_header = True
    with _open(src) as lines:
        for line in lines:
            line = line.strip()
            if line.startswith("["):
                in_header = False
                term = {} if line == "[Term]" else None
                if term is not None:
                    term.update(parents=[], obsolete=False, replaced_by=[], alt=[])
                continue
            key, sep, value = line.partition(":")
            if not sep:
                continue
            value = value.strip()
            if in_header:
                if key == "data-version":
                    data_version = value
                continue
            if term is None:
                continue
            if key == "id":
                term["id"] = value
                terms[value] = term
            elif key in ("name", "namespace"):
                term[key] = value
            elif key == "alt_id":
                term["alt"].append(value)
            elif key == "is_a":
                term["parents"].append(_ref(value))
            elif key == "relationship":
                rel, _, target = value.partition(" ")
                if rel == "part_of":
                    term["parents"].append(_ref(target))
            elif key == "is_obsolete":
                term["obsolete"] = value == "true"
            elif key == "replaced_by":
                term["replaced_by"].append(_ref(value))
    out = {}
    for tid, t in terms.items():
        for alt in t.pop("alt"):
            alt_ids[alt] = tid
        ns = t.get("namespace")
        out[tid] = {
            "name": t.get("name", ""),
            "namespace": NAMESPACES.get(ns, ns),
            "parents": t["parents"],
            "obsolete": t["obsolete"],
            "replaced_by": t["replaced_by"],
        }
    return Ontology(out, alt_ids, data_version)


def read_gaf(
    src,
    *,
    ontology: Ontology | None = None,
    exclude_evidence=("ND",),
    exclude_not: bool = True,
    id_column: int = 2,
) -> dict[str, set[str]]:
    """Gene -> GO ids from a GAF file (2.0, 2.1, 2.2): a path, bytes or an
    open file / buffer, plain or gzip.

    The defaults are the lab's method (GOATOOLS ``GafReader`` defaults):

    Parameters
    ----------
    ontology
        From :func:`read_obo`: each GO id becomes the live primary id
        :meth:`Ontology.resolve` gives (alt_id -> primary, obsolete ->
        its single ``replaced_by``), rows it gives none for are dropped, and
        so are terms outside BP / MF / CC. None (default): ids as written.
    exclude_evidence
        Evidence codes (column 7) whose rows are dropped. Default ``("ND"``,
        "no biological data available"); IEA is kept.
    exclude_not
        Drop rows whose qualifier (column 4, ``|``-separated, any case)
        includes ``NOT``. Default True.
    id_column
        The 1-based column of the gene id. Default 2 (DB Object ID, e.g.
        ``TGME49_200010``), taken as written; 3 is the DB Object Symbol.

    Returns
    -------
    ``{gene: {GO id}}``, merged over the three aspects (column 9 is not
    used: :func:`go_collections` takes each term's namespace from the
    ontology). Genes left without a row are absent.
    """
    exclude = set(exclude_evidence or ())
    out: dict[str, set[str]] = {}
    with _open(src) as lines:
        for line in lines:
            if line.startswith("!"):
                continue
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) < max(7, id_column):
                continue
            if cols[6].strip() in exclude:
                continue
            if exclude_not and "not" in cols[3].lower().split("|"):
                continue
            term = cols[4].strip()
            if ontology is not None:
                term = ontology.resolve(term)
                if term is None or ontology.terms[term]["namespace"] not in _NS_NAMES:
                    continue
            out.setdefault(cols[id_column - 1].strip(), set()).add(term)
    return out


def go_collections(
    annotations: dict,
    ontology: Ontology,
    *,
    propagate: bool = True,
    min_size: int = 3,
    max_size: int | None = None,
    remove_roots: bool = True,
    component: str | None = None,
    gaf_name: str | None = None,
) -> list[dict]:
    """GO gene sets, one collection per namespace (BP, MF, CC).

    Parameters
    ----------
    annotations
        ``{gene: {GO id}}`` from :func:`read_gaf` (ids are resolved again
        with ``ontology``, so a read without it works too).
    ontology
        From :func:`read_obo`; each set's namespace is its term's there.
    propagate
        Add every ``is_a`` / ``part_of`` ancestor of each gene's terms
        (the three namespaces merged, then split: a ``part_of`` from a
        function to a process gives the gene that process). Default True.
    min_size, max_size
        Keep sets of at least ``min_size`` (default 3) and, unless None (the
        default), at most ``max_size`` genes of the annotations. Sizes
        against a dataset's genes are an enrichment test's business.
    remove_roots
        Drop the three namespace roots, which hold every annotated gene.
        Default True.
    component
        The reference component (genome id) the genes belong to, recorded
        on the collections and sets.
    gaf_name
        The GAF's file name, recorded in each ``source``.

    Returns
    -------
    ``[collection]`` (``id`` ``"go:BP"``, or ``"go:BP:<gaf_name>"``), BP, MF
    and CC, each with its sets sorted by GO id: ``id`` the GO id, ``name``
    the term's name, ``kind`` ``"enrichment"``, ``genes`` sorted, ``source``
    with ``go_release`` the ontology's ``data_version``.
    """
    term_genes: dict[str, set[str]] = {}
    for gene, gos in annotations.items():
        terms = {r for t in gos if (r := ontology.resolve(t))}
        if propagate:
            terms |= {a for t in list(terms) for a in ontology.ancestors(t)}
        for t in terms:
            term_genes.setdefault(t, set()).add(gene)
    drop = ontology.roots() if remove_roots else set()
    out = []
    for ns, long in _NS_NAMES.items():
        source = {
            "kind": "gaf",
            "gaf": gaf_name,
            "go_release": ontology.data_version,
            "namespace": ns,
        }
        sets = [
            {
                "id": t,
                "name": ontology.terms[t]["name"],
                "kind": "enrichment",
                "component": component,
                "genes": sorted(genes),
                "source": {**source, "term": t},
            }
            for t, genes in sorted(term_genes.items())
            if ontology.terms[t]["namespace"] == ns
            and t not in drop
            and len(genes) >= min_size
            and (max_size is None or len(genes) <= max_size)
        ]
        suffix = f" ({gaf_name})" if gaf_name else ""
        out.append(
            {
                "id": f"go:{ns}:{gaf_name}" if gaf_name else f"go:{ns}",
                "name": f"GO {long}{suffix}",
                "component": component,
                "source": source,
                "sets": sets,
            }
        )
    record_citations(None, "gene_ontology", "gene_ontology_2023", "goatools")
    return out
