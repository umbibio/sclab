import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse

from .._citations import cites
from ._scanpy_port import get_pp


@cites("scanpy")
def qc(
    adata: AnnData,
    counts_layer: str = "counts",
    min_counts: int = 50,
    min_genes: int = 5,
    min_cells: int = 5,
    max_rank: int = 0,
    backend: str = "auto",
):
    """Compute quality-control metrics and apply initial cell/gene filters.

    The metrics and filters are computed on the counts layer; ``adata.X`` is
    kept and subset like the rest of ``adata`` (once). Adds a ``barcode_rank``
    column to ``adata.obs`` (rank by descending total counts).

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix. Modified in-place.
    counts_layer : str, optional
        Layer containing raw counts. Created from ``adata.X`` if absent.
        Default is ``"counts"``.
    min_counts : int, optional
        Minimum total counts per cell. Cells below this threshold are
        removed before QC metrics are computed. Default is 50.
    min_genes : int, optional
        Minimum number of genes detected per cell. Default is 5.
    min_cells : int, optional
        Minimum number of cells a gene must be detected in. Default is 5.
    max_rank : int, optional
        If > 0, keep only cells with ``barcode_rank < max_rank`` (i.e. the
        top *max_rank* cells by total counts). Default is 0 (disabled).
    backend : {"auto", "native", "scanpy"}, optional
        ``"scanpy"`` computes the metrics and filters with scanpy,
        ``"native"`` with sclab's port of those scanpy functions (numpy/scipy;
        same results), ``"auto"`` (default) with scanpy if it is installed.

    Returns
    -------
    None
        Modifies ``adata`` in-place. Adds QC columns to ``adata.obs`` and
        ``adata.var`` as :func:`scanpy.pp.calculate_qc_metrics` does.

    References
    ----------
    Wolf et al. (2018). SCANPY: large-scale single-cell gene expression
    data analysis. *Genome Biology*, 19, 15.
    https://doi.org/10.1186/s13059-017-1382-0
    """
    pp = get_pp(backend)

    if counts_layer not in adata.layers:
        adata.layers[counts_layer] = adata.X  # copied below if it stays X

    counts = adata.layers[counts_layer]
    keep = np.asarray(counts.sum(axis=1)).squeeze() >= min_counts
    del counts
    tmp, reuse = _qc_counts(
        adata, counts_layer, pp, min_genes=min_genes, min_cells=min_cells, keep=keep
    )
    tmp.obs["barcode_rank"] = tmp.obs["total_counts"].rank(ascending=False)
    if max_rank > 0:
        _keep(tmp, tmp.obs["barcode_rank"].to_numpy() < max_rank, axis=0)

    _subset_like(adata, tmp, {counts_layer: tmp.X} if reuse else {})
    if adata.layers[counts_layer] is adata.X:  # nothing was removed
        adata.layers[counts_layer] = adata.X.copy()


def _qc_counts(adata, counts_layer, pp, *, min_genes, min_cells, keep=None):
    """``calculate_qc_metrics``, ``filter_cells``, ``filter_genes`` and
    ``calculate_qc_metrics`` again, as :func:`qc` and ``preprocess`` ran them
    on ``adata`` (its X a copy of the counts), but on an AnnData of the counts
    layer alone: X and the other layers are not copied per filter (the caller
    subsets ``adata`` once with :func:`_subset_like`), nor the counts when no
    filter removes anything.

    ``keep``: cells to keep first. Returns that AnnData (the kept cells and
    genes; obs/var names are positions in ``adata``) and whether its X equals
    the counts layer subset (no explicit zeros: calculate_qc_metrics removes
    them from its X).
    """
    counts = adata.layers[counts_layer]
    reuse = not sparse.issparse(counts) or (
        np.count_nonzero(counts.data[: counts.nnz]) == counts.nnz
    )
    tmp = AnnData(
        counts,
        obs=pd.DataFrame(index=np.arange(adata.n_obs).astype(str)),
        var=pd.DataFrame(index=np.arange(adata.n_vars).astype(str)),
    )
    if keep is not None:
        _keep(tmp, keep, axis=0)
    if tmp.X is counts and not reuse:
        tmp.X = counts.copy()
    del counts

    pp.calculate_qc_metrics(tmp, percent_top=None, log1p=False, inplace=True)
    keep, tmp.obs["n_genes"] = pp.filter_cells(tmp, min_genes=min_genes, inplace=False)
    _keep(tmp, keep, axis=0)
    keep, tmp.var["n_cells"] = pp.filter_genes(tmp, min_cells=min_cells, inplace=False)
    _keep(tmp, keep, axis=1)
    pp.calculate_qc_metrics(tmp, percent_top=None, log1p=False, inplace=True)
    return tmp, reuse


def _keep(adata: AnnData, mask: np.ndarray, axis: int) -> None:
    """Subset ``adata`` in place along ``axis`` unless ``mask`` keeps all."""
    if not mask.all():
        # X subset once: anndata's (a view, then its copy) holds two copies
        X = adata.X[mask] if axis == 0 else adata.X[:, mask]
        adata.X = _empty(adata)
        if axis == 0:
            adata._inplace_subset_obs(mask)
        else:
            adata._inplace_subset_var(mask)
        adata.X = X


def _subset_like(adata: AnnData, tmp: AnnData, new: dict) -> None:
    """Subset ``adata`` in place to the cells and genes of ``tmp`` (from
    :func:`_qc_counts`) in one copy, and add ``tmp``'s obs/var columns.

    ``new``: matrices already subset, set instead of copying the old ones
    (key: layer name, or None for X). X and the layers are not copied at all
    when nothing is removed; the subset still runs, as anndata's does, for
    the rest (it drops unused categories and their ``uns`` colors).
    """
    obs = np.zeros(adata.n_obs, bool)
    obs[tmp.obs_names.astype(int)] = True
    var = np.zeros(adata.n_vars, bool)
    var[tmp.var_names.astype(int)] = True
    if obs.all() and var.all():
        new = {None: adata.X, **adata.layers, **new}

    def set_(key, value):
        if key is None:
            adata.X = value
        else:
            adata.layers[key] = value

    empty = _empty(adata)
    for key in new:  # placeholders keep the layers' order
        set_(key, empty)
    # as AnnData._inplace_subset_obs/_var, for both axes at once
    adata._init_as_actual(adata[obs, var].copy())
    for key, value in new.items():
        set_(key, value)

    for column in tmp.obs:
        adata.obs[column] = tmp.obs[column].to_numpy()
    for column in tmp.var:
        adata.var[column] = tmp.var[column].to_numpy()


def _empty(adata: AnnData):
    """A placeholder for X or a layer (setting X to None would move it last in
    anndata >= 0.13's layers, where X is the layer None)."""
    return sparse.csr_matrix(adata.shape, dtype=np.float32)
