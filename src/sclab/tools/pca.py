"""Helpers to read a PCA: each component's top genes, its association with obs
columns, gene-set enrichment of its poles, and a chosen subset of components
for later steps.

They read what :func:`sclab.preprocess.pca` writes (``obsm["X_pca"]``,
``varm["PCs"]``) and change none of it. PCs are numbered from 1, as
:func:`sclab.preprocess.neighbors`'s ``dims``.

numpy, scipy and pandas only (Pyodide-safe).
"""

import numpy as np
import pandas as pd
from anndata import AnnData

__all__ = [
    "drop_pc_subset",
    "pc_enrichment",
    "pc_obs_association",
    "pc_top_genes",
    "select_pcs",
]

_MAX_LEVELS = 50  # keys=None: categorical columns with 2 to 50 levels


def _matrix(adata: AnnData, slot: str, key: str) -> np.ndarray:
    store = getattr(adata, slot)
    if key not in store:
        raise ValueError(
            f"No adata.{slot}[{key!r}]: run sclab.preprocess.pca first "
            f"(adata.{slot} has {list(store)})"
        )
    return np.asarray(store[key])


def _pcs(pcs, n_comps: int) -> list[int]:
    """1-based PC numbers, checked against ``n_comps``; None: all."""
    if pcs is None:
        return list(range(1, n_comps + 1))
    pcs = [pcs] if np.isscalar(pcs) else list(pcs)
    if not pcs:
        raise ValueError("pcs is empty")
    out = []
    for pc in pcs:
        if isinstance(pc, (bool, np.bool_)) or not isinstance(pc, (int, np.integer)):
            raise ValueError(f"PCs are integers (1-based), got {pc!r}")
        if not 1 <= pc <= n_comps:
            raise ValueError(f"PC {pc} out of range: there are PCs 1 to {n_comps}")
        out.append(int(pc))
    if len(set(out)) < len(out):
        raise ValueError(f"PCs are repeated: {out}")
    return out


def pc_top_genes(
    adata: AnnData, n: int = 20, pcs=None, key: str = "PCs"
) -> pd.DataFrame:
    """The genes with the largest loadings on each PC, per sign.

    Parameters
    ----------
    adata
        Annotated data matrix after :func:`sclab.preprocess.pca`.
    n
        Genes per PC and sign. Default 20.
    pcs
        PC number(s), 1-based (as :func:`sclab.preprocess.neighbors`'s
        ``dims``). None (default): all.
    key
        The ``adata.varm`` key of the loadings. Default ``"PCs"``.

    Returns
    -------
    pd.DataFrame
        Long format, columns ``pc`` (int), ``sign`` (``"+"``: positive
        loadings, largest first; ``"-"``: negative loadings, most negative
        first), ``rank`` (1 to ``n``), ``gene`` (var_name) and ``loading``
        (signed). Up to ``2 * n`` rows per PC: genes with a zero loading
        (e.g. outside the highly variable genes PCA was fit on) never appear,
        so a pole can have fewer than ``n``. The signs of a PC are arbitrary
        (either can come out of the solver); ``"+"`` genes are those
        expressed higher in cells with a high PC score.
    """
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    loadings = _matrix(adata, "varm", key)
    names = np.asarray(adata.var_names, dtype=object)
    rows = []
    for pc in _pcs(pcs, loadings.shape[1]):
        v = loadings[:, pc - 1]
        for sign, order in (("+", np.argsort(-v)), ("-", np.argsort(v))):
            top = order[(v[order] > 0) if sign == "+" else (v[order] < 0)][:n]
            rows.append(
                pd.DataFrame(
                    {
                        "pc": pc,
                        "sign": sign,
                        "rank": np.arange(1, len(top) + 1),
                        "gene": names[top],
                        "loading": v[top].astype(float),
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


def _corr(x: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Pearson correlation of ``x`` with each column of ``S``."""
    x = x - x.mean()
    S = S - S.mean(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (x @ S) / np.sqrt((x @ x) * (S * S).sum(axis=0))


def _numeric(col: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col)


def _default_keys(obs: pd.DataFrame) -> list:
    keys = []
    for k, col in obs.items():
        if _numeric(col) or 2 <= col.nunique(dropna=True) <= _MAX_LEVELS:
            keys.append(k)
    return keys


def pc_obs_association(adata: AnnData, keys=None, pcs=None) -> pd.DataFrame:
    """How each PC's scores go with obs columns.

    A numeric column: the Pearson and Spearman correlation of the PC scores
    with it. A categorical column (also bool, string or object): R², the
    fraction of the PC scores' variance explained by the categories (one-way
    ANOVA: between-category over total sum of squares). Cells missing the
    value (NaN, or infinite for numeric columns) are left out, per column. No
    p-values.

    Parameters
    ----------
    adata
        Annotated data matrix after :func:`sclab.preprocess.pca`
        (``obsm["X_pca"]``).
    keys
        obs column(s). None (default): every numeric column and every other
        column with 2 to 50 distinct values. Columns all missing or constant
        are skipped.
    pcs
        PC number(s), 1-based. None (default): all.

    Returns
    -------
    pd.DataFrame
        Columns ``pc`` (int), ``key``, ``kind`` (``"numeric"`` /
        ``"categorical"``), ``stat`` (``"pearson"``, ``"spearman"`` or
        ``"r2"``) and ``value``: per column, two rows per PC if numeric, one
        if categorical.
    """
    from scipy.stats import rankdata

    scores = _matrix(adata, "obsm", "X_pca").astype(float)
    pcs = _pcs(pcs, scores.shape[1])
    S = scores[:, [pc - 1 for pc in pcs]]
    if keys is None:
        keys = _default_keys(adata.obs)
    else:
        keys = [keys] if isinstance(keys, str) else list(keys)
        if missing := [k for k in keys if k not in adata.obs]:
            raise ValueError(f"Not in adata.obs: {missing}")

    rows = []
    for k in keys:
        col = adata.obs[k]
        numeric = _numeric(col)
        if numeric:
            x = col.to_numpy(dtype=float, na_value=np.nan)
            ok = np.isfinite(x)
            x, s = x[ok], S[ok]
            if x.size < 2 or np.ptp(x) == 0:
                continue
            stats = {
                "pearson": _corr(x, s),
                "spearman": _corr(rankdata(x), rankdata(s, axis=0)),
            }
        else:
            ok = col.notna().to_numpy()
            codes = pd.factorize(col[ok])[0]
            s = S[ok]
            if codes.size == 0 or codes.max() < 1:  # all missing, or one level
                continue
            counts = np.bincount(codes)
            sums = np.stack([np.bincount(codes, w) for w in s.T], axis=1)
            means = sums / counts[:, None]
            between = (counts[:, None] * (means - s.mean(axis=0)) ** 2).sum(axis=0)
            total = ((s - s.mean(axis=0)) ** 2).sum(axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                stats = {"r2": between / total}
        kind = "numeric" if numeric else "categorical"
        for stat, values in stats.items():
            for pc, value in zip(pcs, values):
                rows.append((pc, k, kind, stat, float(value)))
    return pd.DataFrame(rows, columns=["pc", "key", "kind", "stat", "value"])


def pc_enrichment(
    adata: AnnData, gene_sets, n: int = 100, pcs=None, **ora_kwargs
) -> pd.DataFrame:
    """Over-representation of gene sets among each PC's top genes, with
    :func:`sclab.tools.enrichment.ora`.

    Each PC gives two gene lists, its ``n`` most positive and ``n`` most
    negative genes (:func:`pc_top_genes`), named ``"PC<k>+"`` and
    ``"PC<k>-"``. The poles are tested apart: each is a different program,
    and pooling them would dilute both. All lists go to one ``ora`` call, so
    ``q_global`` is corrected over every PC and pole.

    The background (universe) is, unless ``background`` is passed, ``ora``'s
    rule for a DE result (the genes tested that are annotated) with the
    genes PCA saw as the tested genes: the genes with a non-zero loading on
    any PC (e.g. the highly variable genes PCA was fit on) that are in a set
    of ``gene_sets``. Unannotated PCA genes are not counted, in the
    background or in a list. Testing against all genes would count genes
    that could never be in a list and inflate the enrichment.

    Parameters
    ----------
    adata
        Annotated data matrix after :func:`sclab.preprocess.pca`.
    gene_sets
        A :mod:`sclab.gene_sets` collection or a list of them (``ora``'s
        ``collections``).
    n
        Genes per PC and pole. Default 100.
    pcs
        PC number(s), 1-based. None (default): all.
    **ora_kwargs
        Passed to ``ora`` (``background``, ``alternative``, ``min_size``,
        ``max_size``, ``ontology``, ``alpha``, ``key_added``, ``key``; with
        ``key``, the poles' genes are passed as their ``var[key]`` values).
        ``key_added`` defaults to ``"pc_enrichment"`` here, so a run does
        not replace ``ora``'s default ``adata.uns["enrichment"]``.

    Returns
    -------
    pd.DataFrame
        ``ora``'s table (:data:`sclab.tools.enrichment.COLUMNS`, ``list`` the
        list name) with ``pc`` (int) and ``sign`` (``"+"`` / ``"-"``) first.
    """
    from ..gene_sets import _ids
    from .enrichment import _collections, _incidence, ora

    ids = _ids(adata, ora_kwargs.get("key"))  # ora matches lists on var[key]
    as_keys = (lambda genes: genes) if ids is None else ids.reindex
    top = pc_top_genes(adata, n=n, pcs=pcs)
    lists, poles = {}, {}
    for (pc, sign), rows in top.groupby(["pc", "sign"], sort=False):
        lists[f"PC{pc}{sign}"] = list(as_keys(rows["gene"].tolist()))
        poles[f"PC{pc}{sign}"] = (pc, sign)
    if "background" not in ora_kwargs:
        seen = (np.asarray(adata.varm["PCs"]) != 0).any(axis=1)
        # ora's own matching; a list background is not cut to annotated genes
        _, S = _incidence(_collections(gene_sets), adata.var_names, ids)
        annotated = np.asarray(S.sum(axis=0)).ravel() > 0
        background = adata.var_names[seen & annotated].tolist()
        ora_kwargs["background"] = list(as_keys(background))
    ora_kwargs.setdefault("key_added", "pc_enrichment")
    df = ora(adata, gene_sets, gene_lists=lists, **ora_kwargs)
    pole = df["list"].astype(str).map(poles)
    df.insert(0, "sign", pole.str[1])
    df.insert(0, "pc", pole.str[0].astype(int))
    return df


def _ranges(pcs: list[int]) -> str:
    """Sorted PC numbers as runs: [1, 2, 3, 7] -> "1-3_7"."""
    runs = []
    for pc in pcs:
        if runs and pc == runs[-1][1] + 1:
            runs[-1][1] = pc
        else:
            runs.append([pc, pc])
    return "_".join(str(a) if a == b else f"{a}-{b}" for a, b in runs)


def select_pcs(
    adata: AnnData, pcs, key: str = "X_pca", key_added: str | None = None
) -> str:
    """Store a chosen subset of PCs as a new representation, for later steps'
    ``use_rep``. Several subsets can exist at once.

    Parameters
    ----------
    adata
        Annotated data matrix after :func:`sclab.preprocess.pca`. Modified
        in-place.
    pcs
        PC numbers, 1-based. The order given does not matter: they are sorted,
        and the columns are stored in ascending PC order (a limit on the first
        dimensions, such as pseudotime's ``n_dims``, takes the lowest numbered
        of the chosen PCs).
    key
        The ``adata.obsm`` key to select from. Default ``"X_pca"``.
    key_added
        The ``adata.obsm`` key to store the selection under. Default
        ``f"{key}_pcs_<ranges>"``: consecutive PCs collapsed into ranges,
        joined by ``_`` (PCs 1 to 5 and 7: ``"X_pca_pcs_1-5_7"``).

    Returns
    -------
    str
        ``key_added``. :func:`sclab.preprocess.neighbors` with this
        ``use_rep`` and no ``dims`` uses all its columns.

    Notes
    -----
    Writes ``adata.obsm[key_added]`` (cells x ``len(pcs)``) and
    ``adata.uns["pc_subsets"][key_added] = {"pcs": [...], "source": key}``.
    The same selection again overwrites the same key. Remove one with
    :func:`drop_pc_subset`.
    """
    scores = _matrix(adata, "obsm", key)
    pcs = sorted(_pcs(pcs if pcs is not None else [], scores.shape[1]))
    key_added = f"{key}_pcs_{_ranges(pcs)}" if key_added is None else key_added
    if key_added == key:
        raise ValueError(f"key_added must differ from key ({key!r})")
    adata.obsm[key_added] = scores[:, [pc - 1 for pc in pcs]]
    # a new dict, not a nested write: copies of adata may share the old one
    adata.uns["pc_subsets"] = {
        **adata.uns.get("pc_subsets", {}),
        key_added: {"pcs": pcs, "source": key},
    }
    return key_added


def drop_pc_subset(adata: AnnData, key: str) -> None:
    """Remove a subset of PCs stored by :func:`select_pcs`.

    Parameters
    ----------
    adata
        Annotated data matrix. Modified in-place.
    key
        The key :func:`select_pcs` returned.

    Raises
    ------
    KeyError
        ``key`` is not in ``adata.uns["pc_subsets"]``.

    Notes
    -----
    Removes ``adata.obsm[key]`` and ``adata.uns["pc_subsets"][key]``, and
    ``adata.uns["pc_subsets"]`` with its last entry.
    """
    subsets = dict(adata.uns.get("pc_subsets", {}))
    if key not in subsets:
        raise KeyError(f"No PC subset {key!r} (there are {list(subsets)})")
    del subsets[key]
    if key in adata.obsm:
        del adata.obsm[key]
    if subsets:
        adata.uns["pc_subsets"] = subsets
    else:
        del adata.uns["pc_subsets"]
