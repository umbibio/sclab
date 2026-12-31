# Independent implementation from the paper (Ianevski A, Giri AK, Aittokallio T.
# Nat Commun 13, 1246 (2022). https://doi.org/10.1038/s41467-022-28803-w); no
# code copied from sc-type (https://github.com/IanevskiAleksandr/sc-type,
# GPL-3.0). Evidence: none of its functions (`sctype_score`,
# `gene_sets_prepare`, `auto_detect_tissue_type`), steps or comments are
# mirrored (AnnData input, per-gene z-scores with ddof=0 where R's `scale` uses
# 1, neighbor pooling, expressed-gene filter); the ScTypeDB reader shares only
# the spreadsheet's column names.
import functools
import logging
import os
import re
from typing import Literal, Optional

import numpy as np
import pandas as pd
from anndata import AnnData
from numpy.typing import NDArray
from scipy.sparse import csc_matrix, csr_matrix, issparse

from ..._citations import cites
from ..._io import suffix_of
from ...preprocess import pool_neighbors
from ...utils import looks_like_raw_counts

logger = logging.getLogger(__name__)


def _count_cell_types(markers: pd.DataFrame, marker_class_key: str) -> int:
    """Number of cell-type categories in `markers`, excluding "Unknown"."""
    return int((markers[marker_class_key].cat.categories != "Unknown").sum())


def _match_names(
    names: pd.Series, var_names, match_case: bool, ids=None
) -> pd.Series:
    """``names`` with each symbol replaced by the var_name whose key (``ids``,
    one per var_name, e.g. ``var["gene_id"]``; None: the var_names) equals
    it: exactly, else with version suffixes stripped on both sides (as
    :func:`sclab.gene_sets.match`), else, unless ``match_case``, also
    ignoring case (``str.casefold``); at each stage only a key exactly one
    var_name has (an ambiguous key matches nothing). ``names`` itself when
    nothing is replaced. A symbol that matches no key: kept without ``ids``
    (to be dropped as unmatched, as it is not a var_name), else NA (dropped:
    it does not fall through to the var_names)."""
    from ..._gene_annotation import _strip_version

    var_names = pd.Index(var_names)
    keys = pd.Index((var_names if ids is None else pd.Series(ids)).astype(str))
    if ids is None and names.isin(var_names).all():
        return names
    stages = [lambda k: k, _strip_version]
    if not match_case:
        stages.append(lambda k: _strip_version(k).str.casefold())
    todo, hits = pd.Index(names.unique()), {}
    for stage in stages:
        if not len(todo):
            break
        k = stage(keys)
        unique = ~k.duplicated(keep=False)
        lookup = dict(zip(k[unique], var_names[unique]))
        found = {
            n: lookup[t] for n, t in zip(todo, stage(todo.astype(str))) if t in lookup
        }
        hits |= found
        todo = todo[~todo.isin(list(found))]
    if ids is not None:
        return names.astype(object).map(hits)
    if all(hits[n] == n for n in hits):
        return names
    return names.astype(object).map(lambda n: hits.get(n, n))


def _count_above_gene_min(X: NDArray | csr_matrix | csc_matrix) -> NDArray:
    """Per gene, the number of cells whose value is above that gene's minimum."""
    if not issparse(X):
        return (X > X.min(axis=0)).sum(axis=0)

    X = X.tocsc()
    n_cells = X.shape[0]
    stored = np.diff(X.indptr)
    gene_min = X.min(axis=0).toarray().ravel()
    above = np.bincount(
        np.repeat(np.arange(X.shape[1]), stored),
        weights=X.data > np.repeat(gene_min, stored),
        minlength=X.shape[1],
    )
    # implicit zeros count as above the minimum only when the minimum is negative
    return above + np.where(gene_min < 0, n_cells - stored, 0)


def _get_classification_scores_matrix(
    adata: AnnData,
    markers: pd.DataFrame,
    marker_class_key: str,
    neighbors_key: Optional[str] = None,
    weighted_pooling: bool = False,
    directed_pooling: bool = True,
    layer: Optional[str] = None,
    penalize_non_specific: bool = True,
    specificity: Literal["sctype", "observed_range"] = "sctype",
    n_types: Optional[int] = None,
):
    # Ianevski, A., Giri, A.K. & Aittokallio, T.
    # Fully-automated and ultra-fast cell-type identification using specific
    # marker combinations from single-cell transcriptomic data.
    # Nat Commun 13, 1246 (2022).
    # https://doi.org/10.1038/s41467-022-28803-w

    if layer is not None:
        X = adata.layers[layer]
        X_name = f"layer '{layer}'"

    else:
        X = adata.X
        X_name = "adata.X"

    if looks_like_raw_counts(X):
        raise ValueError(
            f"sctype expects log-normalized expression; {X_name} looks like raw "
            "counts. Use a normalized layer (e.g. adata.X after Preprocess)."
        )

    if specificity not in ("sctype", "observed_range"):
        raise ValueError(
            f"specificity must be 'sctype' or 'observed_range', got {specificity!r}"
        )

    if n_types is None:
        n_types = _count_cell_types(markers, marker_class_key)

    # a gene is expressed in the cells above its own minimum; a global minimum
    # would let nearly every gene pass on z-scored data
    n_cells = _count_above_gene_min(X)
    mask = n_cells > 5
    print(f"using {mask.sum()} genes")

    markers = markers.loc[markers["names"].isin(adata.var_names[mask])].copy()
    classes = markers[marker_class_key].cat.categories

    x = markers[[marker_class_key, "names"]].groupby("names").count()[marker_class_key]
    if penalize_non_specific:
        if specificity == "sctype":
            # published ScType: rescale by the number of cell types in the table
            if n_types > 1:
                S = 1.0 - (x - 1.0) / (n_types - 1.0)
            else:
                S = x * 0.0 + 1.0
        else:
            # legacy: rescale by the range observed in this dataset
            if x.max() > x.min():
                S = 1.0 - (x - x.min()) / (x.max() - x.min())
            else:
                S = x * 0.0 + 1.0
        S = S[S > 0]
    else:
        S = x * 0.0 + 1.0

    X: NDArray | csr_matrix | csc_matrix
    if neighbors_key is not None:
        X = pool_neighbors(
            adata[:, S.index],
            key=layer,
            neighbors_key=neighbors_key,
            weighted=weighted_pooling,
            directed=directed_pooling,
            copy=True,
        )

    elif layer is not None:
        X = adata[:, S.index].layers[layer].copy()

    else:
        X = adata[:, S.index].X.copy()

    if issparse(X):
        X = np.asarray(X.todense("C"))

    # constant genes would be NaN after z-scoring
    nonconstant = X.std(axis=0) > 0
    if not nonconstant.all():
        markers = markers.loc[~markers["names"].isin(S.index[~nonconstant])]
        X, S = X[:, nonconstant], S[nonconstant]

    from scipy import stats

    Z: NDArray
    Z = stats.zscore(X, axis=0)
    Xp = Z * S.values

    Xc = np.zeros((adata.shape[0], len(classes)))
    for c, cell_class in enumerate(classes):
        if cell_class == "Unknown":
            continue
        up_genes = markers.loc[
            (markers[marker_class_key] == cell_class) & (markers["logfoldchanges"] > 0),
            "names",
        ]
        dw_genes = markers.loc[
            (markers[marker_class_key] == cell_class) & (markers["logfoldchanges"] < 0),
            "names",
        ]
        x_up = Xp[:, S.index.isin(up_genes)]
        x_dw = Xp[:, S.index.isin(dw_genes)]
        if len(up_genes) > 0:
            Xc[:, c] += x_up.sum(axis=1) / np.sqrt(len(up_genes))
        if len(dw_genes) > 0:
            Xc[:, c] -= x_dw.sum(axis=1) / np.sqrt(len(dw_genes))

    return Xc


@cites("sctype")
def classify_cells(
    adata: AnnData,
    markers: pd.DataFrame,
    marker_class_key: Optional[str] = None,
    cluster_key: Optional[str] = None,
    layer: Optional[str] = None,
    key_added: Optional[str] = None,
    threshold: float = 0.25,
    penalize_non_specific: bool = True,
    neighbors_key: Optional[str] = None,
    save_scores: bool = False,
    specificity: Literal["sctype", "observed_range"] = "sctype",
    match_case: bool = False,
    key: Optional[str] = None,
):
    """
    Classify cells based on a set of marker genes (ScType).

    Parameters
    ----------
    adata
        AnnData object.
    markers
        Marker genes.
    marker_class_key
        Column in `markers` that contains the cell type information.
    cluster_key
        Column in `adata.obs` that contains the cluster information. If
        not provided, the classification will be performed on a cell by cell
        basis, pooling across neighbor cells. This pooling can be avoided by
        setting `force_pooling` to `False`.
    layer
        Layer to use for classification. Defaults to `X`.
    key_added
        Key under which to add the classification information.
    threshold
        Confidence threshold for classification. Defaults to `0.25`.
    penalize_non_specific
        Whether to penalize non-specific markers. Defaults to `True`. If
        `False`, all markers get weight 1.
    neighbors_key
        If provided, counts will be pooled across neighbor cells using the
        distances in `adata.uns[neighbors_key]["distances"]`. Defaults to `None`.
    save_scores
        Whether to save the classification scores. Defaults to `False`
    specificity
        How marker specificity weights are computed when
        `penalize_non_specific=True`. With `x` the number of cell types that
        list a gene as a marker:

        - `"sctype"` (default): the published ScType weight,
          `1 - (x - 1) / (n_types - 1)`, where `n_types` is the number of cell
          types in `markers` (excluding "Unknown"). Weights depend only on the
          marker table, not on the dataset. Genes with weight <= 0 are dropped.
        - `"observed_range"`: legacy formula
          `1 - (x - x.min()) / (x.max() - x.min())`, with `x` computed only over
          marker genes expressed in the dataset (weight 1 if all counts are
          equal). It is dataset-dependent and kept to reproduce/compare earlier
          results.
    match_case
        A marker symbol not in `adata.var_names` is matched with version
        suffixes stripped on both sides (as `sclab.gene_sets.match`), and,
        if `False` (default), then ignoring case (`str.casefold`), each
        when exactly one var_name equals it that way (e.g. "CD4" matches
        "Cd4" in mouse data); if several do, it is dropped. If `True`, case
        must match. Symbols that match exactly give the same results either
        way. Unmatched symbols are dropped.
    key
        A `var` column to match the marker symbols on instead of
        `adata.var_names` (with the same rule), e.g. `"gene_id"` after
        `sclab.tools.annotate.split_genomes` (see
        `sclab.gene_sets.match_key`); a hit counts as its var_name, and a
        symbol no `var[key]` value matches is dropped (not matched to the
        var_names). Defaults to `None`: the var_names.

    Notes
    -----
    Expression (`layer` or `X`) must be log-normalized, since genes are
    z-scored internally; raw counts raise a `ValueError`.

    Returns
    -------
    None
        Results are written in place to `adata.obs[key_added]` (category
        dtype, `pd.NA` for calls below `threshold`) and
        `adata.obs[key_added + "_noNA"]` (best-guess label regardless of
        confidence). `key_added` defaults to `marker_class_key` when not
        given. If `save_scores=True`, also writes
        `adata.obs[key_added + "_score"]` (max per-cell confidence score) and
        `adata.obsm[key_added + "_scores"]` (full class-by-cell score
        matrix).

    References
    ----------
    Ianevski et al. (2022). Fully-automated and ultra-fast cell-type
    identification using specific marker combinations from single-cell
    transcriptomic data. *Nature Communications*, 13, 1246.
    https://doi.org/10.1038/s41467-022-28803-w
    """
    if marker_class_key is not None:
        marker_class = markers[marker_class_key]
        if not marker_class.dtype.name.startswith("category"):
            markers[marker_class_key] = marker_class.astype("category")
    else:
        col_mask = markers.dtypes == "category"
        assert col_mask.sum() == 1, (
            "markers_df must have exactly one column of type 'category'"
        )
        marker_class_key = markers.loc[:, col_mask].squeeze().name

    from ...gene_sets import _ids

    listed = markers["names"]
    names = _match_names(listed, adata.var_names, match_case, _ids(adata, key))
    if names is not listed:  # hits on keys: the var_names, deduplicated
        sign = np.sign(markers["logfoldchanges"])
        markers = markers.assign(names=names)
        dup = markers[[marker_class_key, "names"]].assign(sign=sign).duplicated()
        markers = markers[~dup & markers["names"].notna()]

    classes = markers[marker_class_key].cat.categories
    dtype = markers[marker_class_key].dtype
    n_types = _count_cell_types(markers, marker_class_key)

    # if doing cell by cell classification, we should pool counts to use cell
    # neighborhood information. This allows to estimate the confidence of the
    # classification. We specify pooling by providing a neighbors_key.
    posXc = _get_classification_scores_matrix(
        adata,
        markers.query("logfoldchanges > 0"),
        marker_class_key,
        neighbors_key,
        weighted_pooling=True,
        directed_pooling=True,
        layer=layer,
        penalize_non_specific=penalize_non_specific,
        specificity=specificity,
        n_types=n_types,
    )
    negXc = _get_classification_scores_matrix(
        adata,
        markers.query("logfoldchanges < 0"),
        marker_class_key,
        neighbors_key,
        weighted_pooling=True,
        directed_pooling=True,
        layer=layer,
        penalize_non_specific=penalize_non_specific,
        specificity=specificity,
        n_types=n_types,
    )
    Xc = posXc + negXc

    if cluster_key is not None:
        mappings = {}
        mappings_nona = {}
        clusters = adata.obs[cluster_key].astype("category")  # also text columns
        for c in clusters.cat.categories:
            cluster_scores_matrix = Xc[clusters == c]
            n_cells_in_cluster = cluster_scores_matrix.shape[0]

            scores = cluster_scores_matrix.sum(axis=0)
            confidence = scores.max() / n_cells_in_cluster
            if confidence >= threshold:
                mappings[c] = classes[np.argmax(scores)]
            else:
                mappings[c] = pd.NA
                logger.warning(
                    f"Cluster {str(c):>5} classified as Unknown with confidence score {confidence: 8.2f}"
                )
            mappings_nona[c] = classes[np.argmax(scores)]
        classifications = clusters.map(mappings).astype(dtype)
        classifications_nona = clusters.map(mappings_nona).astype(dtype)
    else:
        if neighbors_key is not None:
            n_neigs = adata.uns[neighbors_key]["params"]["n_neighbors"]
        else:
            n_neigs = 1
        index = adata.obs_names
        classifications = classes.values[Xc.argmax(axis=1)]
        classifications = pd.Series(classifications, index=index).astype(dtype)
        classifications_nona = classifications.copy()
        classifications.loc[Xc.max(axis=1) < threshold * n_neigs] = pd.NA

        N = len(classifications)
        n_unknowns = pd.isna(classifications).sum()
        n_estimated = N - n_unknowns

        logger.info(f"Estimated types for {n_estimated} cells ({n_estimated / N:.2%})")

    if key_added is None:
        key_added = marker_class_key

    adata.obs[key_added] = classifications
    adata.obs[key_added + "_noNA"] = classifications_nona

    if save_scores:
        adata.obs[key_added + "_score"] = Xc.max(axis=1)
        adata.obsm[key_added + "_scores"] = Xc


# ---- marker files -----------------------------------------------------------
# read_markers' formats: "long" (a table, one gene per row), "sheet" (one cell
# type per row, comma-separated positive/negative genes), "sctype_db" (the
# ScTypeDB spreadsheet) and "gmt" (gene sets: positive markers only)
MARKER_FORMATS = ("auto", "long", "sheet", "sctype_db", "gmt")
MARKER_CLASS_KEY = "cell_type"  # the cell-type column of read_markers' table
SCTYPE_DB_COLUMNS = ("tissueType", "cellName", "geneSymbolmore1", "geneSymbolmore2")

# column names (lowercase, letters and digits only) by preference tier
_GENE_NAMES = (
    ("names", "gene", "genes", "genesymbol", "symbol", "genename", "genenames"),
    ("feature", "featurename", "marker", "markers", "markergene", "geneid"),
)
_CELLTYPE_NAMES = (
    ("celltype", "celltypes", "cellname", "cell"),
    ("group", "cluster", "label", "annotation", "contrast", "set", "geneset", "type"),
)
_WEIGHT_NAMES = (
    ("logfoldchanges", "logfoldchange", "logfc", "log2fc", "avglog2fc", "lfc"),
    ("log2foldchange", "weight", "sign"),
)
_NO_GENE = {"", "nan", "none", "na"}


def _norm(name) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _pick(columns, tiers, exclude=()) -> tuple[str | None, bool]:
    """The column named as in the first tier that names any, and whether
    that is ambiguous (none named, or several in that tier)."""
    columns = [c for c in columns if c not in exclude]
    for tier in tiers:
        found = [c for c in columns if _norm(c) in tier]
        if found:
            return (found[0], False) if len(found) == 1 else (None, True)
    return None, True


def _comma_columns(raw: pd.DataFrame, exclude=()) -> list:
    """Text columns whose values mostly hold comma-separated lists."""
    out = []
    for c in raw.columns:
        values = raw[c].dropna()
        if c in exclude or values.empty or raw[c].dtype.kind not in "OSU":
            continue
        if values.astype(str).str.contains(",").mean() > 0.5:
            out.append(c)
    return out


@functools.lru_cache(maxsize=4)
def _parse_file(path: str, mtime_ns: int, size: int, gmt: bool) -> pd.DataFrame:
    """The file's table, parsed once per version (path, mtime, size).

    GMT: ``cell_type`` and ``names`` columns, one row per gene. Do not modify
    the result: it is shared."""
    if gmt:
        rows = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                name, _, *genes = line.rstrip("\r\n").split("\t") + [""]
                rows.extend((name, g) for g in genes)
        return pd.DataFrame(rows, columns=[MARKER_CLASS_KEY, "names"])
    from ...preprocess._add_metadata import read_table

    return read_table(path)


def _is_gmt(path, format: str) -> bool:
    return format == "gmt" or (format == "auto" and suffix_of(path).lower() == ".gmt")


def _detect_format(path, raw: pd.DataFrame) -> str:
    if suffix_of(path).lower() == ".gmt":
        return "gmt"
    if set(SCTYPE_DB_COLUMNS[:3]) <= set(raw.columns):
        return "sctype_db"
    norms = [_norm(c) for c in raw.columns]
    if any("pos" in n or "neg" in n for n in norms) or _comma_columns(raw):
        return "sheet"
    return "long"


def _columns(raw: pd.DataFrame, fmt: str, gene_col, celltype_col, weight_col):
    """The (gene, cell type, weight) columns given or detected, and whether
    one needed could not be detected. Sheet: gene is the positive genes
    column, weight the negative one. ``weight_col=False``: no weight column
    (the weight comes out False)."""
    given = {"gene": gene_col, "celltype": celltype_col, "weight": weight_col}
    for what, column in given.items():
        if column is False and what != "weight":
            raise ValueError(
                f"{what}_col=False is not allowed: only weight_col can be off"
            )
        if column is not None and column is not False and column not in raw.columns:
            raise ValueError(f"No column {column!r} in the markers file ({what})")
    off = weight_col is False
    if off:
        weight_col = None
    ambiguous = False
    celltype = celltype_col
    if celltype is None:
        celltype, unsure = _pick(raw.columns, _CELLTYPE_NAMES, (gene_col, weight_col))
        ambiguous |= unsure
    taken = (celltype, gene_col, weight_col)
    if fmt == "long":
        gene = gene_col
        if gene is None:
            gene, unsure = _pick(raw.columns, _GENE_NAMES, taken)
            ambiguous |= unsure
        weight = False if off else weight_col
        if weight is None:  # none: all positive markers
            weight, _ = _pick(raw.columns, _WEIGHT_NAMES, (*taken, gene))
        return {"gene": gene, "celltype": celltype, "weight": weight}, ambiguous

    def named(pattern, exact):
        found = [
            c
            for c in raw.columns
            if c not in taken and (pattern in _norm(c) or _norm(c) == exact)
        ]
        return found[0] if len(found) == 1 else None

    negative = False if off else weight_col or named("neg", "genesymbolmore2")
    positive = gene_col or named("pos", "genesymbolmore1")
    if positive is None:  # e.g. "cell type, markers": the comma column
        commas = _comma_columns(raw, (*taken, negative))
        positive = commas[0] if len(commas) == 1 else None
        ambiguous |= positive is None and not negative
    return {"gene": positive, "celltype": celltype, "weight": negative}, ambiguous


def _finish(markers: pd.DataFrame) -> pd.DataFrame:
    names = markers["names"].astype(str).str.strip()
    keep = (
        markers["names"].notna()
        & ~names.str.lower().isin(_NO_GENE)
        & markers[MARKER_CLASS_KEY].notna()
        & (markers["logfoldchanges"] != 0)
        & markers["logfoldchanges"].notna()
    )
    out = pd.DataFrame(
        {
            MARKER_CLASS_KEY: markers[MARKER_CLASS_KEY][keep].astype(str).str.strip(),
            "names": names[keep],
            "logfoldchanges": markers["logfoldchanges"][keep].astype(float),
        }
    )
    sign = np.sign(out["logfoldchanges"])
    out = out[~out.assign(sign=sign).duplicated([MARKER_CLASS_KEY, "names", "sign"])]
    out[MARKER_CLASS_KEY] = out[MARKER_CLASS_KEY].astype("category")
    return out.reset_index(drop=True)


def _gene_lists(raw: pd.DataFrame, celltype, columns_signs) -> pd.DataFrame:
    frames = []
    for column, sign in columns_signs:
        if column is None or column is False:
            continue
        genes = raw[column].fillna("").astype(str).str.split(",")
        frame = pd.DataFrame({MARKER_CLASS_KEY: raw[celltype], "names": genes})
        frames.append(frame.explode("names").assign(logfoldchanges=sign))
    if not frames:
        return pd.DataFrame(columns=[MARKER_CLASS_KEY, "names", "logfoldchanges"])
    return pd.concat(frames, ignore_index=True)


@functools.lru_cache(maxsize=16)
def _build(
    path: str,
    mtime_ns: int,
    size: int,
    format: str,
    tissue,
    gene_col,
    celltype_col,
    weight_col,
) -> tuple[dict, pd.DataFrame | None]:
    """describe_markers' dict (without ``n_found``) and the markers (None if
    the columns or the tissue are undecided). Shared: do not modify them."""
    if format not in MARKER_FORMATS:
        raise ValueError(f"format must be one of {MARKER_FORMATS}, got {format!r}")
    raw = _parse_file(path, mtime_ns, size, _is_gmt(path, format))
    fmt = _detect_format(path, raw) if format == "auto" else format
    info = dict(
        format=fmt,
        columns=None,
        ambiguous_columns=False,
        n_markers=None,
        n_genes=None,
        n_cell_types=None,
        tissues=None,
    )
    markers = None
    if fmt == "gmt":
        markers = raw.assign(logfoldchanges=1.0)
    elif fmt == "sctype_db":
        if missing := [c for c in SCTYPE_DB_COLUMNS[:3] if c not in raw.columns]:
            raise ValueError(f"Not a ScTypeDB file: no column(s) {', '.join(missing)}")
        tissues = list(pd.unique(raw["tissueType"].dropna().astype(str)))
        info["tissues"] = tissues
        if tissue is None and len(tissues) == 1:
            tissue = tissues[0]
        if tissue is not None:
            if tissue not in tissues:
                raise ValueError(f"Tissue {tissue!r} not in the file: {tissues}")
            rows = raw[raw["tissueType"].astype(str) == tissue]
            negative = "geneSymbolmore2" if "geneSymbolmore2" in raw.columns else None
            lists = (("geneSymbolmore1", 1.0), (negative, -1.0))
            markers = _gene_lists(rows, "cellName", lists)
    else:
        columns, ambiguous = _columns(raw, fmt, gene_col, celltype_col, weight_col)
        info["columns"], info["ambiguous_columns"] = columns, ambiguous
        if not ambiguous:
            celltype, gene = columns["celltype"], columns["gene"]
            weight = columns["weight"]
            if fmt == "long":
                values = 1.0
                if weight is not None and weight is not False:
                    values = pd.to_numeric(raw[weight], errors="coerce")
                markers = pd.DataFrame(
                    {MARKER_CLASS_KEY: raw[celltype], "names": raw[gene]}
                ).assign(logfoldchanges=values)
            else:
                markers = _gene_lists(raw, celltype, ((gene, 1.0), (weight, -1.0)))
    if markers is not None:
        markers = _finish(markers)
        info["n_markers"] = len(markers)
        info["n_genes"] = int(markers["names"].nunique())
        info["n_cell_types"] = len(markers[MARKER_CLASS_KEY].cat.categories)
    return info, markers


def _built(path, format, tissue, gene_col, celltype_col, weight_col):
    stat = os.stat(path)
    return _build(
        os.fspath(path),
        stat.st_mtime_ns,
        stat.st_size,
        format,
        tissue,
        gene_col,
        celltype_col,
        weight_col,
    )


def describe_markers(
    path: str | os.PathLike,
    format: str = "auto",
    tissue: str | None = None,
    var_names=None,
    gene_col: str | None = None,
    celltype_col: str | None = None,
    weight_col: str | bool | None = None,
    match_case: bool = False,
    ids=None,
) -> dict:
    """What :func:`read_markers` finds in a marker file, without failing on
    undecided columns or tissue: for a UI to show, and to ask what it cannot tell.

    The file is parsed once per version (path, modification time and size),
    so calling this again is cheap. The parameters are those of
    :func:`read_markers`; ``var_names``: the dataset's gene names, to count
    the markers present, matched as :func:`classify_cells` does with
    ``match_case``; ``ids``: one per var_name, to match on instead (as
    ``classify_cells``' ``key``: ``adata.var[key]``).

    Returns
    -------
    dict
        ``format`` (the detected one for ``"auto"``); ``columns``, for the
        ``"long"`` and ``"sheet"`` formats ``{"gene", "celltype", "weight"}``
        (given or detected, None if not found; sheet: ``gene`` is the
        positive genes column, ``weight`` the negative one; ``weight`` is
        False when ``weight_col=False`` turned it off), else None;
        ``ambiguous_columns``, True when a needed column could not be
        detected (pass it); ``n_markers`` (rows of the marker table),
        ``n_genes`` (distinct marker gene symbols, a gene listed for
        several cell types counts once), ``n_cell_types`` and, with
        ``var_names``, ``n_found`` (those of the ``n_genes`` genes among
        ``var_names``, so "``n_found`` of ``n_genes`` genes found"), all
        None until the columns and, for ScTypeDB, the tissue are decided;
        ``n_genes`` is always present, ``n_found`` only with ``var_names``;
        ``tissues``, the file's
        tissues for ScTypeDB, else None.

    Raises
    ------
    OSError
        If the file cannot be read.
    ValueError
        If it cannot be parsed, a given column or tissue is not in it, or
        ``format`` is unknown.
    ImportError
        For a .xlsx file without openpyxl.
    """
    info, markers = _built(path, format, tissue, gene_col, celltype_col, weight_col)
    info = {k: list(v) if isinstance(v, list) else v for k, v in info.items()}
    if isinstance(info["columns"], dict):
        info["columns"] = dict(info["columns"])
    if var_names is not None:
        info["n_found"] = None
        if markers is not None:
            names = _match_names(markers["names"], var_names, match_case, ids)
            genes = pd.Index(names.unique())
            info["n_found"] = int(genes.isin(var_names).sum())
    return info


def read_markers(
    path: str | os.PathLike,
    format: str = "auto",
    tissue: str | None = None,
    gene_col: str | None = None,
    celltype_col: str | None = None,
    weight_col: str | bool | None = None,
) -> pd.DataFrame:
    """Read a marker gene file into the table :func:`classify_cells` takes.

    Parameters
    ----------
    path
        A .csv, .tsv/.txt (optionally .gz) or .xlsx table (.xlsx needs
        openpyxl), or a .gmt file.
    format
        - ``"long"``: one marker per row: a gene column (e.g. ``names``,
          ``gene``), a cell-type column (e.g. ``cell_type``, ``group``,
          ``cluster``) and optionally a weight column (e.g.
          ``logfoldchanges``, ``logFC``) whose sign makes a positive or
          negative marker (without one, all are positive), as a
          ``rank_genes_groups`` or :func:`sclab.tools.de` export. Every row
          is a marker: filter the table first.
        - ``"sheet"``: one cell type per row, with comma-separated positive
          and negative genes (columns named e.g. ``positive genes`` /
          ``negative genes``).
        - ``"sctype_db"``: the ScTypeDB spreadsheet (columns ``tissueType``,
          ``cellName``, ``geneSymbolmore1`` (positive), ``geneSymbolmore2``
          (negative)).
        - ``"gmt"``: gene sets (set name, description, genes, tab-separated):
          positive markers.
        - ``"auto"`` (default): .gmt files are GMT; tables with the ScTypeDB
          columns are ScTypeDB; tables with columns named "pos..."/"neg...",
          or holding comma-separated lists, are sheets; others long tables.
    tissue
        ScTypeDB: the ``tissueType`` to use; may be None if the file has one.
    gene_col, celltype_col, weight_col
        Long table: the gene, cell-type and weight columns (None: detected
        by name). Sheet: ``celltype_col``, and the positive (``gene_col``)
        and negative (``weight_col``) genes columns. ``weight_col=False``
        means no weight column: a long table's markers are all positive, a
        sheet has no negative markers. ``gene_col`` and ``celltype_col``
        have no off value: False raises ValueError.

    Returns
    -------
    pandas.DataFrame
        One row per (cell type, gene, sign): ``cell_type`` (categorical),
        ``names`` (the gene symbol as in the file; :func:`classify_cells`
        matches it to the var_names, ignoring case if there is no exact hit
        unless ``match_case``) and ``logfoldchanges`` (the weight; its sign
        makes a positive or negative marker). Use with
        ``classify_cells(adata, markers, "cell_type")``. Empty gene names,
        zero weights and duplicate markers are dropped.

    Raises
    ------
    ValueError
        If a column cannot be detected (pass it), ``gene_col`` or
        ``celltype_col`` is False, the tissue is needed or unknown, or the
        file has no markers. See also :func:`describe_markers`.
    """
    info, markers = _built(path, format, tissue, gene_col, celltype_col, weight_col)
    name = os.path.basename(os.fspath(path))
    if info["ambiguous_columns"]:
        found = {k: v for k, v in info["columns"].items() if v is not None}
        raise ValueError(
            f"Cannot tell the marker columns of {name!r} (found {found}): pass "
            "gene_col and celltype_col"
        )
    if markers is None:
        raise ValueError(f"Choose a tissue of {name!r}: {info['tissues']}")
    if markers.empty:
        raise ValueError(f"No markers in {name!r}")
    return markers.copy()
