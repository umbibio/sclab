"""Merge datasets along obs: a pre-merge check, the merge and depth thinning.

The merge keeps the cells of every dataset, one gene set (``join``) and the raw
counts: ``X`` and the counts layer of the result are both the parents' counts
layers concatenated. The obs columns are the union of the inputs' columns,
whatever the ``join``. Other layers, obsm, obsp, varm and uns are dropped; the
result's step history starts with a ``"merge"`` entry naming its parents.
"""

from collections.abc import Mapping

import numpy as np
import pandas as pd
from anndata import AnnData, concat
from pandas.api.types import infer_dtype, is_bool_dtype, is_integer_dtype
from scipy.sparse import issparse

from .. import lineage
from ..dataset.processor import _history
from ..utils import (
    NotRawCountsError,
    check_raw_counts,
    gene_id_kind,
    looks_like_raw_counts,
)
from ..utils._obs_names import INDEX_UNIQUE, ORIGINAL_BARCODE


def _id_label(kind: dict) -> str:
    if kind["kind"] == "id":
        return f"IDs ({kind['pattern']})"
    return {
        "ensembl": "Ensembl IDs",
        "symbol": "Symbols",
        "mixed": "Mixed IDs and symbols",
    }[kind["kind"]]


def _depth(X) -> tuple[float, float]:
    """Median total counts and median detected genes per cell."""
    if X.shape[0] == 0:
        return 0.0, 0.0
    totals = np.asarray(X.sum(axis=1)).ravel()
    genes = np.asarray((X > 0).sum(axis=1)).ravel()
    return float(np.median(totals)), float(np.median(genes))


def _obs_conflicts(adatas: Mapping[str, AnnData]) -> dict[str, str]:
    """obs columns shared by datasets whose dtype or category set differs."""
    dtypes: dict[str, dict[str, object]] = {}
    for name, adata in adatas.items():
        for col, dtype in adata.obs.dtypes.items():
            dtypes.setdefault(col, {})[name] = dtype
    conflicts = {}
    for col, by_name in dtypes.items():
        if len(by_name) < 2:
            continue
        cats = [isinstance(d, pd.CategoricalDtype) for d in by_name.values()]
        if all(cats):
            sets = {frozenset(d.categories) for d in by_name.values()}
            if len(sets) > 1:
                conflicts[col] = "categories differ"
        elif len({str(d) for d in by_name.values()}) > 1:
            conflicts[col] = ", ".join(f"{n}: {d}" for n, d in by_name.items())
    return conflicts


def _partial_columns(adatas: Mapping[str, AnnData]) -> dict[str, list[str]]:
    """obs columns only some datasets have -> the datasets that have them."""
    have: dict[str, list[str]] = {}
    for name, adata in adatas.items():
        for col in adata.obs.columns:
            have.setdefault(col, []).append(name)
    have.pop(ORIGINAL_BARCODE, None)  # the merge gives it to every dataset
    return {col: names for col, names in have.items() if len(names) < len(adatas)}


def _missing_dtype(dtypes: list) -> str | pd.CategoricalDtype | None:
    """dtype able to hold NA where pandas' outer concat would change the kind.

    None: leave the column to pandas.
    """
    categorical = [isinstance(d, pd.CategoricalDtype) for d in dtypes]
    if all(categorical):
        if all(d == dtypes[0] for d in dtypes):
            return dtypes[0]
        categories = dtypes[0].categories
        for dtype in dtypes[1:]:
            categories = categories.union(dtype.categories, sort=False)
        if categories.inferred_type.startswith("mixed"):
            return None
        return pd.CategoricalDtype(categories)
    if any(categorical):
        return None
    if all(is_bool_dtype(d) for d in dtypes):
        return "boolean"
    if all(is_integer_dtype(d) for d in dtypes):
        return "Int64"
    return None


def _concat_column(frames: list[pd.DataFrame], col: str) -> pd.Series:
    """Column ``col`` over ``frames``, NA where a frame does not have it."""
    dtype = _missing_dtype([f[col].dtype for f in frames if col in f])
    parts = [f.filter(items=[col]) for f in frames]
    if dtype is not None:
        parts = [f.reindex(columns=[col]).astype(dtype) for f in parts]
    values = pd.concat(parts, join="outer", ignore_index=True)[col]
    # h5ad cannot store e.g. numbers and strings in one column
    if values.dtype == object and infer_dtype(values).startswith("mixed"):
        values = values.map(str, na_action="ignore")
    return values


def merge_preview(
    adatas: Mapping[str, AnnData],
    *,
    join: str = "inner",
    label: str = "sample",
    counts_layer: str = "counts",
    equalize_depth: bool = False,
) -> dict:
    """What :func:`merge_datasets` would do with ``adatas``, and what blocks it.

    Returns a dict with ``n_obs`` / ``n_vars`` of the result, ``shared_genes``
    (genes in every dataset), per-dataset ``datasets[name]`` stats (``n_obs``,
    ``n_vars``, ``id_kind`` ("ensembl", "id", "symbol" or "mixed", see
    :func:`sclab.utils.gene_id_kind`), ``id_pattern`` (e.g. "locus tags" or
    None), ``id_label`` ("Ensembl IDs", "IDs (locus tags)", "Symbols"),
    ``genes_dropped`` by the
    join, ``genes_filled`` with zeros by an outer join, ``counts`` "ok",
    "missing" or "not integer", ``median_counts`` and ``median_genes`` per
    cell over the genes kept, ``depth_ratio`` to the shallowest dataset),
    ``obs_conflicts`` (column -> how it differs), ``columns_partial`` (obs column
    only some datasets have -> the names of those that have it, e.g.
    ``{"cell_type": ["WT"]}``; ``{}`` if none), and the ``errors`` that block
    the merge and ``warnings`` that do not.
    """
    if join not in ("inner", "outer"):
        raise ValueError(f"join must be 'inner' or 'outer', not {join!r}")
    errors, warnings = [], []
    names = list(adatas)
    if len(names) < 2:
        errors.append("Select at least two datasets to merge.")
    if not label:
        errors.append("The label column name is empty.")

    var_sets = [pd.Index(a.var_names) for a in adatas.values()]
    shared = var_sets[0] if var_sets else pd.Index([])
    union = shared
    for v in var_sets[1:]:
        shared = shared.intersection(v, sort=False)
        union = union.union(v, sort=False)
    kept = shared if join == "inner" else union
    if names and join == "inner" and len(shared) == 0:
        errors.append("The datasets share no genes: an inner join keeps none.")

    datasets = {}
    for name, adata in adatas.items():
        info = {"n_obs": adata.n_obs, "n_vars": adata.n_vars}
        kind = gene_id_kind(adata.var_names)
        info["id_kind"], info["id_pattern"] = kind["kind"], kind["pattern"]
        info["id_label"] = _id_label(kind)
        info["genes_dropped"] = int(adata.n_vars - adata.var_names.isin(kept).sum())
        info["genes_filled"] = int(len(kept) - kept.isin(adata.var_names).sum())
        if not adata.var_names.is_unique:
            errors.append(
                f"{name}: gene names are not unique; "
                "call adata.var_names_make_unique() first."
            )
        if counts_layer not in adata.layers:
            info["counts"] = "missing"
            errors.append(f"{name}: no {counts_layer!r} layer with raw counts.")
        else:
            counts = adata.layers[counts_layer]
            ok = looks_like_raw_counts(counts)
            info["counts"] = "ok" if ok else "not integer"
            if not ok:
                (errors if equalize_depth else warnings).append(
                    f"{name}: the {counts_layer!r} layer is not integer counts"
                    + (", so its depth cannot be equalized." if equalize_depth else ".")
                )
            if adata.var_names.is_unique:
                cols = adata.var_names.get_indexer(adata.var_names.intersection(kept))
                info["median_counts"], info["median_genes"] = _depth(
                    counts[:, np.sort(cols)]
                )
        if label and label in adata.obs:
            errors.append(
                f"{name}: obs already has a {label!r} column; "
                "choose another label or rename it."
            )
        datasets[name] = info

    depths = [i["median_counts"] for i in datasets.values() if "median_counts" in i]
    shallowest = min(depths) if depths else 0
    for info in datasets.values():
        if "median_counts" in info and shallowest > 0:
            info["depth_ratio"] = info["median_counts"] / shallowest
    if equalize_depth and depths and shallowest == 0:
        errors.append("A dataset has a median of 0 counts per cell.")

    # ensembl and other ids match each other, not symbols
    ids = [n for n, i in datasets.items() if i["id_kind"] in ("ensembl", "id")]
    symbols = [n for n, i in datasets.items() if i["id_kind"] == "symbol"]
    if ids and symbols:
        all_ensembl = all(datasets[n]["id_kind"] == "ensembl" for n in ids)
        message = (
            f"Datasets mix {'Ensembl' if all_ensembl else 'gene'} IDs "
            f"({', '.join(ids)}) and gene symbols ({', '.join(symbols)}): "
            "their genes would not match."
        )
        with_ids = [n for n, a in adatas.items() if "gene_ids" in a.var]
        if with_ids:
            message += (
                f" {', '.join(with_ids)} has a var 'gene_ids' column: use it as the "
                "gene names before merging, e.g. adata.var_names = adata.var['gene_ids']."
            )
        errors.append(message)

    for name, info in datasets.items():
        if (
            join == "inner"
            and info["n_vars"]
            and info["genes_dropped"] > info["n_vars"] / 2
        ):
            warnings.append(
                f"{name}: the inner join drops {info['genes_dropped']} of its "
                f"{info['n_vars']} genes."
            )
    conflicts = _obs_conflicts(adatas)
    for col, how in conflicts.items():
        warnings.append(f"obs column {col!r} differs between datasets ({how}).")

    return {
        "join": join,
        "label": label,
        "counts_layer": counts_layer,
        "n_obs": sum(a.n_obs for a in adatas.values()),
        "n_vars": len(kept),
        "shared_genes": len(shared),
        "datasets": datasets,
        "obs_conflicts": conflicts,
        "columns_partial": _partial_columns(adatas),
        "errors": errors,
        "warnings": warnings,
    }


def downsample_counts(
    adata: AnnData,
    fraction: float | Mapping[str, float],
    *,
    by: str | None = None,
    layer: str | None = None,
    random_state: int = 0,
) -> None:
    """Binomial thinning of raw counts, in place.

    Each count is kept with probability ``fraction``, as DropletUtils'
    ``downsampleMatrix`` / ``downsampleBatches`` do, so the result stays
    integer counts with its expected depth scaled by ``fraction``.

    Parameters
    ----------
    adata
        Annotated data matrix; ``X`` (or ``layer``) must hold raw counts.
    fraction
        Probability of keeping each count, or with ``by``, a mapping of
        ``adata.obs[by]`` values to probabilities (absent values: 1, kept).
    by
        obs column grouping the cells for per-group fractions.
    layer
        Layer to thin instead of ``X``.
    random_state
        Seed of the random number generator.
    """
    X = adata.X if layer is None else adata.layers[layer]
    check_raw_counts(X, name=f"layer {layer!r}" if layer else "X")
    if by is None:
        p = np.full(adata.n_obs, float(fraction))
    else:
        groups = adata.obs[by].astype(object)
        p = groups.map(dict(fraction)).astype(float).fillna(1.0).to_numpy()
    if np.any((p < 0) | (p > 1)):
        raise ValueError("fractions must be between 0 and 1")

    rng = np.random.default_rng(random_state)
    if issparse(X):
        if X.format not in ("csr", "csc"):
            X = X.tocsr()
        rows = (
            X.indices
            if X.format == "csc"
            else np.repeat(np.arange(X.shape[0]), np.diff(X.indptr))
        )
        X.data = rng.binomial(X.data.astype(np.int64), p[rows]).astype(X.dtype)
        X.eliminate_zeros()
    else:
        X = np.asarray(X)
        X = rng.binomial(X.astype(np.int64), p[:, None]).astype(X.dtype)
    if layer is None:
        adata.X = X
    else:
        adata.layers[layer] = X


def _parent_source(adata: AnnData) -> str | None:
    """Where ``adata`` was read from, per the ``"load"`` entry of its history."""
    history = _history.loads_uns(adata)
    if history and history[0]["step"] == "load":
        return history[0]["params"].get("source")
    return None


def merge_datasets(
    adatas: Mapping[str, AnnData],
    *,
    join: str = "inner",
    label: str = "sample",
    counts_layer: str = "counts",
    equalize_depth: bool = False,
    random_state: int = 0,
    lineage_ids: Mapping[str, Mapping] | None = None,
) -> AnnData:
    """Concatenate datasets' cells into a new AnnData of raw counts.

    ``anndata.concat`` along obs with ``keys`` = the names in ``adatas``,
    ``label`` naming the obs column of each cell's dataset, ``index_unique="-"``
    and ``merge="same"``; genes missing from a dataset in an outer join are
    filled with zeros. ``X`` and the counts layer of the result are the
    parents' counts layers; the parents are not modified. obs column
    ``"original_barcode"`` keeps each cell's obs name in its dataset (see
    :func:`sclab.utils.original_obs_names`). The result gets a new lineage
    record (:mod:`sclab.lineage`, activity ``"merge"``) with one
    ``"merge_input"`` entry per parent; :func:`split_by_input` undoes the
    merge.

    The obs columns are the union of the parents' columns, with both joins. A
    column that only some parents have is NA in the other cells:

    - categorical: categorical, with the union of the categories;
    - integer: nullable ``Int64``; bool: nullable ``boolean``;
    - float: float (NaN);
    - string / object: object, or the parents' string dtype;
    - dtypes differing between the parents that have it: what pandas' outer
      concat gives; if that mixes types (e.g. numbers and strings), the values
      become strings so that the result can be written to h5ad.

    Parameters
    ----------
    adatas
        Datasets by name; each needs raw counts in ``counts_layer``.
    join
        ``"inner"`` keeps the genes in every dataset, ``"outer"`` all genes.
    label
        obs column of the result naming each cell's dataset (its batch key).
    counts_layer
        Layer with the raw counts, in the parents and the result.
    equalize_depth
        Thin the counts of each deeper dataset (binomially, see
        :func:`downsample_counts`) by the ratio of the shallowest dataset's
        median total counts per cell to its own, over the genes kept.
    random_state
        Seed of the thinning.
    lineage_ids
        ``{name: {"id", "content_signature"?, "name"?}}``: the lineage id
        (``"urn:uuid:<uuid>"``) of inputs whose own record is not theirs,
        e.g. re-read from a file without one (a fresh id). Each given
        ``id``, ``content_signature`` (``"cs1:<64 hex>"``; default the
        input's own) and ``name`` (display name; default the input's name
        in ``adatas``) is recorded in the input's ``merge_input`` entry
        instead of its own. Lineage only: the merge and the parents are the
        same. Default None: the inputs' own records.

    Raises
    ------
    ValueError
        If :func:`merge_preview` reports blocking errors, or ``lineage_ids``
        names a dataset not in ``adatas`` or has a malformed id or signature.
    """
    preview = merge_preview(
        adatas,
        join=join,
        label=label,
        counts_layer=counts_layer,
        equalize_depth=equalize_depth,
    )
    if preview["errors"]:
        refused = ("missing", "not integer") if equalize_depth else ("missing",)
        not_raw = sum(i["counts"] in refused for i in preview["datasets"].values())
        # NotRawCountsError only if the counts are all that blocks the merge
        error = NotRawCountsError if not_raw == len(preview["errors"]) else ValueError
        raise error("Cannot merge: " + " ".join(preview["errors"]))
    lineage_ids = dict(lineage_ids or {})
    _check_lineage_ids(lineage_ids, adatas)
    names = list(adatas)
    parts = [
        AnnData(
            X=a.layers[counts_layer],
            # a parent merged before keeps its cells' first names
            obs=a.obs.assign(
                **{ORIGINAL_BARCODE: a.obs.get(ORIGINAL_BARCODE, a.obs_names)}
            ),
            var=a.var,
        )
        for a in adatas.values()
    ]
    merged = concat(
        parts,
        axis=0,
        join=join,
        label=label,
        keys=names,
        index_unique=INDEX_UNIQUE,
        merge="same",
        uns_merge=None,
        fill_value=0,
    )
    # concat drops (inner) or converts (outer) columns that only some parts have
    frames = [part.obs for part in parts]
    partial = {
        col: _concat_column(frames, col).array for col in _partial_columns(adatas)
    }
    if partial:
        columns = [*merged.obs.columns, *(c for c in partial if c not in merged.obs)]
        kept = merged.obs.drop(columns=list(partial), errors="ignore")
        added = pd.DataFrame(partial, index=merged.obs_names)
        merged.obs = pd.concat([kept, added], axis=1)[columns]
    if equalize_depth:
        totals = pd.Series(np.asarray(merged.X.sum(axis=1)).ravel())
        medians = totals.groupby(merged.obs[label].to_numpy()).median()
        fractions = (medians.min() / medians).to_dict()
        downsample_counts(merged, fractions, by=label, random_state=random_state)
    merged.layers[counts_layer] = merged.X.copy()

    parents = [
        {
            "name": name,
            "history_hash": _history.history_hash(_history.loads_uns(adata)),
            "source": _parent_source(adata),
        }
        for name, adata in adatas.items()
    ]
    params = {
        "parents": parents,
        "join": join,
        "label": label,
        "keys": names,
        "index_unique": INDEX_UNIQUE,
        "counts_layer": counts_layer,
        "equalize_depth": equalize_depth,
        "random_state": random_state,
    }
    entry = _history.make_entry("merge", params, "success", None, None, merged.shape)
    merged.uns[_history.UNS_KEY] = {"history": _history.dumps_uns([entry])}
    _record_merge(merged, adatas, label, lineage_ids)
    return merged


def _check_lineage_ids(lineage_ids: dict, adatas: Mapping[str, AnnData]) -> None:
    """``merge_datasets``' ``lineage_ids``: known names, valid ids and
    signatures (as :func:`sclab.lineage.validate` checks them)."""
    if unknown := [n for n in lineage_ids if n not in adatas]:
        raise ValueError(f"lineage_ids: {unknown} are not datasets being merged")
    for name, given in lineage_ids.items():
        id_ = given.get("id") if isinstance(given, Mapping) else None
        if not (isinstance(id_, str) and lineage._UUID_URN.match(id_)):
            raise ValueError(
                f"lineage_ids[{name!r}]: id must be 'urn:uuid:<uuid>', not {id_!r}"
            )
        cs = given.get("content_signature")
        signed = isinstance(cs, str) and cs.startswith("cs1:")
        if cs is not None and not (signed and lineage._HEX64.match(cs[4:])):
            raise ValueError(
                f"lineage_ids[{name!r}]: content_signature must be 'cs1:<64 hex>', "
                f"not {cs!r}"
            )


def _record_merge(
    merged: AnnData, adatas: Mapping[str, AnnData], label: str, lineage_ids=None
) -> None:
    """The merged dataset's lineage record: a new id, one ``merge_input``
    entry per parent (its id and signature, computed if it has no record,
    or those ``lineage_ids`` gives; its barcodes before the suffix, as
    ``original_barcode`` keeps them)."""
    inputs, records = [], []
    for name, adata in adatas.items():
        record = lineage.read(adata)
        records.append(record)
        given = (lineage_ids or {}).get(name) or {}
        if given.get("content_signature"):  # no need to sign the input
            id_, cs = given["id"], given["content_signature"]
        else:
            id_, cs = lineage._signed(adata, record)
            id_ = given.get("id", id_)
        barcodes = adata.obs.get(ORIGINAL_BARCODE, adata.obs_names)
        cells = {
            "label": label,
            "value": name,
            "barcode": {"suffix": f"{INDEX_UNIQUE}{name}"},  # as concat's index_unique
            "barcode_set": lineage._barcode_set(barcodes),
        }
        inputs.append(
            {
                "id": id_,
                "content_signature": cs,
                "name": given.get("name", name),
                "relation": "merge_input",
                "steps": None,
                "cells": cells,
            }
        )
    record = lineage._new_record(
        merged,
        "merge",
        sources=lineage._union_sources(records),
        derived_from=inputs,
    )
    lineage._write(merged, record)


def split_by_input(adata: AnnData, label: str | None = None) -> dict[str, AnnData]:
    """Split a merged dataset back into its inputs, by its merge record.

    Each part holds the cells of one input of :func:`merge_datasets` (as
    processed since: obs, var, obsm, obsp, layers, X and uns as
    ``adata[cells].copy()`` gives them, as :func:`subset_obs` subsets) with
    the obs names that input gave them: the merge's ``"-<name>"`` suffix
    removed. The label column is dropped, and so is ``"original_barcode"``
    unless the input had it (it was merged itself): its obs are restored.

    Each part gets a new lineage id (activity ``"split"``) with a
    ``derived_from`` entry ``"split_of"`` the merged dataset (``cells``: the
    label, the input's name, its suffix and the part's barcode set). When
    the part's barcodes (before the suffix) are exactly the input's at the
    merge, as recorded in its ``barcode_set`` (no cell of it removed since),
    a second entry ``"processed"`` links the input's own id and signature,
    with ``steps``: the merged dataset's steps after the merge.

    Parameters
    ----------
    adata : AnnData
        A dataset made by :func:`merge_datasets` (its lineage record, or its
        step history's merge entry, names the inputs).
    label : str, optional
        The obs column naming each cell's input. Default None: the merge's.

    Returns
    -------
    dict of str to AnnData
        The parts by input name, in merge order; an input with no cell left
        has none.

    Raises
    ------
    ValueError
        Without a merge record, or if an obs name lacks its input's suffix.
    KeyError
        If the label column is not in ``adata.obs``.
    """
    record = lineage.read(adata) or {}
    inputs = [
        d for d in record.get("derived_from", []) if d.get("relation") == "merge_input"
    ]
    history = _history.loads_uns(adata)
    at = next((i for i, e in enumerate(history) if e["step"] == "merge"), None)
    if not inputs and at is None:
        raise ValueError(
            "No merge record: split_by_input splits a dataset made by merge_datasets "
            "(its lineage record or step history names the inputs)"
        )
    if inputs:
        names = [d["cells"]["value"] if d.get("cells") else d["name"] for d in inputs]
        recorded = (inputs[0].get("cells") or {}).get("label")
    else:
        names, recorded = history[at]["params"]["keys"], history[at]["params"]["label"]
    by_name = {n: d for n, d in zip(names, inputs)}
    label = label or recorded
    if label not in adata.obs:
        raise KeyError(f"No column {label!r} in adata.obs")
    merged_id, merged_cs = lineage._signed(adata, record or None)
    steps = None
    if at is not None and len(history) - 1 > at:
        steps = {"from": at + 1, "to": len(history) - 1}
        steps["history_hash"] = _history.history_hash(history)
    values = adata.obs[label].astype(str).to_numpy()
    parts = {}
    for name in map(str, names):
        mask = values == name
        if not mask.any():
            continue
        part = adata[mask].copy()
        suffix = f"{INDEX_UNIQUE}{name}"
        obs_names = part.obs_names.astype(str).tolist()
        if bad := [n for n in obs_names if not n.endswith(suffix)]:
            raise ValueError(
                f"{len(bad)} obs names of {name!r} do not end with {suffix!r}, "
                f"e.g. {bad[0]!r}"
            )
        restored = [n[: -len(suffix)] for n in obs_names]
        original = part.obs.get(ORIGINAL_BARCODE)
        barcodes = restored if original is None else original.astype(str).tolist()
        part.obs_names = restored
        drop = [label]
        if original is not None and barcodes == restored:  # the merge added it
            drop.append(ORIGINAL_BARCODE)
        part.obs = part.obs.drop(columns=drop)
        barcode_set = lineage._barcode_set(barcodes)
        cells = {"label": label, "value": name, "barcode": {"suffix": suffix}}
        derived = [
            {
                "id": merged_id,
                "content_signature": merged_cs,
                "name": None,
                "relation": "split_of",
                "steps": None,
                "cells": {**cells, "barcode_set": barcode_set},
            }
        ]
        source = by_name.get(name)
        if source and (source.get("cells") or {}).get("barcode_set") == barcode_set:
            derived.append(
                {
                    "id": source["id"],
                    "content_signature": source["content_signature"],
                    "name": source.get("name"),
                    "relation": "processed",
                    "steps": steps,
                    "cells": None,
                }
            )
        lineage._write(part, lineage._new_record(part, "split", derived_from=derived))
        parts[name] = part
    return parts
