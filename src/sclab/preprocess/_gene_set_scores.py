import json
import re
import warnings

import numpy as np
from scipy import sparse

from .. import gene_sets
from .._citations import record_citations

UNS_KEY, MAP_KEY = "sclab", "gene_set_scores"  # adata.uns["sclab"]["gene_set_scores"]


def _safe_id(id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", id)


def score_columns(ids) -> dict[str, str]:
    """``{column: id}``: ``pct_counts_<id>``, every character outside
    ``[A-Za-z0-9_]`` replaced by ``_``; a name taken by an earlier id gets
    ``_2``, ``_3``, ..."""
    out: dict[str, str] = {}
    for id in ids:
        base = column = f"pct_counts_{_safe_id(id)}"
        n = 1
        while column in out:
            n += 1
            column = f"{base}_{n}"
        out[column] = id
    return out


def _components(var_names, reference, registry, gene_tables):
    """``{component id: gene mask}`` from ``sclab.genomes.assign_components``,
    or None when this sclab has no such function."""
    from .. import genomes

    assign = getattr(genomes, "assign_components", None)
    if assign is None:
        warnings.warn(
            "sclab.genomes.assign_components is not available: "
            "per-component scores skipped",
            stacklevel=3,
        )
        return None
    labels = assign(var_names, reference, registry, gene_tables=gene_tables)
    return {c: (labels == c).to_numpy() for c in labels.cat.categories}


def gene_set_scores(
    adata,
    sets: list[dict],
    *,
    layer: str = "counts",
    reference=None,
    registry=None,
    gene_tables=None,
    key: str | None = None,
    _skipped: list | None = None,  # the step's: gets the skipped {"genome", "set"}
) -> dict[str, str]:
    """Per-cell percentage of counts in each gene set, as ``pct_counts_mt``.

    For each set, writes ``adata.obs["pct_counts_<id>"]`` = 100 × (the
    cell's counts in the set's genes) / (the cell's total counts), as
    :func:`scanpy.pp.calculate_qc_metrics` computes ``pct_counts_<qc_var>``
    (NaN for a cell without counts). Column names: see the step's docs
    (``GO:0006412`` -> ``pct_counts_GO_0006412``; a repeat gets ``_2``).
    Genes are matched with :func:`sclab.gene_sets.match` (versions stripped),
    to the ``var_names`` or the ``var`` column ``key``.
    Running again overwrites the same columns.

    With a reference, a genome's empty columns are not written: a set whose
    ``component`` is that genome, when none of its matched genes is in it (no
    gene assigned to the genome: when none is matched at all), and the
    genome's own column when the data has none of its genes. Extras' columns
    are always written. A column left out this way that an earlier run wrote
    is removed from ``obs`` and from the column map.

    Parameters
    ----------
    adata
        Modified in place.
    sets
        Gene sets (``sclab.gene_sets`` shape); each is validated.
    layer
        The raw counts: a layer name, or ``"X"`` / None for ``adata.X``.
        Default ``"counts"``.
    reference, registry
        With a reference (an id of ``registry``'s references, or one of its
        entries), also one column per component genome and extra of that
        reference, from ``sclab.genomes.assign_components`` (e.g. % host vs
        % parasite); skipped, with a warning, if this sclab has no
        ``assign_components``.
    gene_tables
        ``{component genome id: gene table}`` for ``assign_components``: a
        component with a table has the genes in it, one without the genes
        its id patterns match. None: patterns only.
    key
        A ``var`` column to match the sets' genes on instead of the
        ``var_names``, e.g. ``"gene_id"`` after
        :func:`sclab.tools.annotate.split_genomes` (see
        :func:`sclab.gene_sets.match_key`). None (default): the ``var_names``.
        The columns are the same either way.

    Returns
    -------
    ``{column: set or component id}``, also merged into
    ``adata.uns["sclab"]["gene_set_scores"]`` (JSON text), for labels.
    """
    sets = list(sets or ())
    for s in sets:
        gene_sets.validate(s)
    ids = [s["id"] for s in sets]
    if len(set(ids)) < len(ids):
        raise ValueError("gene set ids must be unique")
    if layer in (None, "X"):
        X = adata.X
    elif layer in adata.layers:
        X = adata.layers[layer]
    else:
        raise ValueError(f"No layer {layer!r}")

    masks, gene_ids = [], gene_sets._ids(adata, key)
    for s in sets:
        found = gene_sets.match(s["genes"], adata.var_names, gene_ids)["matched"]
        matched = set(found)
        masks.append(adata.var_names.isin(matched))
    comps = {}
    if reference is not None:
        comps = _components(adata.var_names, reference, registry, gene_tables) or {}
    masks += comps.values()
    columns = score_columns([*ids, *comps])
    empty = []  # the columns not written
    if comps:
        from .. import genomes

        ref = genomes._reference(genomes._as_registry(registry), reference)
        in_genome = {c["genome"]: comps[c["genome"]] for c in ref["components"]}
        pairs = [(s.get("component"), s["id"]) for s in sets]
        pairs += [(c, None) for c in comps]
        keep = []
        for (genome, set_id), mask, column in zip(pairs, masks, columns):
            where = in_genome.get(genome)  # None: an extra, or no genome's set
            if where is not None and set_id is not None and not where.any():
                where = True  # its genes are unknown: skip only an all-zero column
            if where is None or (mask & where).any():
                keep.append((column, mask))
            else:
                empty.append(column)
                if _skipped is not None:
                    _skipped.append({"genome": genome, "set": set_id})
        columns = {column: columns[column] for column, _ in keep}
        masks = [mask for _, mask in keep]

    total = np.asarray(X.sum(axis=1), dtype=np.float64).ravel()
    if masks:
        # one sparse pass for all sets: counts @ (genes x sets indicator)
        rows = [np.flatnonzero(m) for m in masks]
        indptr = np.cumsum([0, *map(len, rows)])
        indicator = sparse.csc_matrix(
            (np.ones(indptr[-1]), np.concatenate(rows), indptr),
            shape=(adata.n_vars, len(rows)),
        )
        in_sets = X @ indicator
        in_sets = in_sets.toarray() if sparse.issparse(in_sets) else np.asarray(in_sets)
        with np.errstate(divide="ignore", invalid="ignore"):
            pct = in_sets / total[:, None] * 100
        for j, column in enumerate(columns):
            adata.obs[column] = pct[:, j]

    sclab = dict(adata.uns.get(UNS_KEY, {}))
    try:
        stored = json.loads(sclab.get(MAP_KEY) or "{}")
    except (TypeError, ValueError):
        stored = {}
    # an earlier run's column, empty now: removed (only the map's, never others)
    if stale := [c for c in empty if stored.pop(c, None) is not None]:
        adata.obs = adata.obs.drop(columns=stale, errors="ignore")
    sclab[MAP_KEY] = json.dumps({**stored, **columns})
    adata.uns[UNS_KEY] = sclab  # replaced, not modified (shallow copies)

    go = any(s["source"]["kind"] == "gaf" for s in sets)
    record_citations(adata, *(("gene_ontology", "goatools") if go else ()))
    return columns
