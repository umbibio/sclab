# Port of scanpy's score_genes: src/scanpy/tools/_score_genes.py (scanpy 1.12.6,
# https://github.com/scverse/scanpy), BSD-3-Clause license, Copyright (c) 2017
# F. Alexander Wolf, P. Angerer, Theis Lab, (c) 2025 scverse; see
# THIRD_PARTY_NOTICES.md. Implemented for scanpy by Davide Cittaro. Same
# algorithm, sampling and results (same random_state, same control genes);
# numpy/scipy instead of numba, ``layer`` instead of ``use_raw``.
# Method: Satija et al. (2015), Nat Biotechnol 33:495-502 (Seurat), after
# Tirosh et al. (2016), Science 352:189-196. Wolf et al. (2018), Genome Biol 19:15.
import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse

from .._citations import record_citations


def score_genes(
    adata: AnnData,
    gene_list: Sequence[str] | str,
    *,
    ctrl_as_ref: bool = True,
    ctrl_size: int = 50,
    gene_pool: Sequence[str] | None = None,
    n_bins: int = 25,
    score_name: str = "score",
    random_state: int | None = 0,
    copy: bool = False,
    layer: str | None = None,
) -> AnnData | None:
    """Score a set of genes: its mean expression minus that of control genes.

    A port of :func:`scanpy.tl.score_genes` (same algorithm, same
    parameters, the same scores for the same ``random_state``) that runs
    without scanpy or numba. Genes of the pool are binned by mean expression
    into ``n_bins`` bins; for each bin holding a gene of ``gene_list``,
    ``ctrl_size`` control genes are sampled from that bin. The score of a
    cell is the mean of ``gene_list`` minus the mean of all control genes.
    This is Seurat's approach (``AddModuleScore``), from Tirosh et al. (2016).

    Parameters
    ----------
    adata : AnnData
        The data, e.g. log-normalized expression.
    gene_list : str or sequence of str
        The genes to score (``adata.var_names``); genes not found are ignored
        with a warning.
    ctrl_as_ref : bool, optional
        Allow genes of ``gene_list`` to be sampled as control genes (then
        removed from the controls), as scanpy's default. Default is True.
    ctrl_size : int, optional
        Number of control genes sampled per bin. Default is 50.
    gene_pool : sequence of str or None, optional
        Genes to sample the controls from. None (default): all genes.
    n_bins : int, optional
        Number of expression bins. Default is 25.
    score_name : str, optional
        The ``adata.obs`` column to write. Default is ``"score"``.
    random_state : int or None, optional
        Seed of the sampling (None: numpy's global random state, as scanpy).
        Unlike scanpy, numpy's global seed is not changed. Default is 0.
    copy : bool, optional
        Return a scored copy instead of modifying ``adata``. Default is False.
    layer : str or None, optional
        The layer to score; None or ``"X"``: ``adata.X`` (scanpy's
        ``use_raw=False``; ``adata.raw`` is not used). Default is None.

    Returns
    -------
    AnnData or None
        The scored copy if ``copy``, else None. Sets ``adata.obs[score_name]``
        (float64).

    Raises
    ------
    ValueError
        If no gene of ``gene_list`` or of ``gene_pool`` is in the data.
    RuntimeError
        If no control gene was found in any bin.

    References
    ----------
    Satija, R., Farrell, J. A., Gennert, D., Schier, A. F. & Regev, A. (2015).
    Spatial reconstruction of single-cell gene expression data. *Nature
    Biotechnology*, 33, 495-502. https://doi.org/10.1038/nbt.3192

    Tirosh, I. et al. (2016). Dissecting the multicellular ecosystem of
    metastatic melanoma by single-cell RNA-seq. *Science*, 352, 189-196.
    https://doi.org/10.1126/science.aad0501

    Wolf, F. A., Angerer, P. & Theis, F. J. (2018). SCANPY: large-scale
    single-cell gene expression data analysis. *Genome Biology*, 19, 15.
    https://doi.org/10.1186/s13059-017-1382-0

    Ported from scanpy 1.12.6, ``src/scanpy/tools/_score_genes.py``
    (https://github.com/scverse/scanpy), BSD-3-Clause license.
    """
    adata = adata.copy() if copy else adata
    # scanpy seeds numpy's global state, which DataFrame.sample then uses: a
    # RandomState with the same seed draws the same genes
    rng = None if random_state is None else np.random.RandomState(random_state)
    X = adata.X if layer in (None, "X") else adata.layers[layer]
    var_names = adata.var_names

    gene_list = pd.Index([gene_list] if isinstance(gene_list, str) else gene_list)
    ignored = gene_list.difference(var_names, sort=False)
    gene_list = gene_list.intersection(var_names)
    if len(ignored) > 0:
        warnings.warn(f"genes are not in var_names and ignored: {ignored}")
    if len(gene_list) == 0:
        raise ValueError("No valid genes were passed for scoring.")
    if gene_pool is None:
        gene_pool = var_names.astype("string")
    else:
        gene_pool = pd.Index(gene_pool, dtype="string").intersection(var_names)
    if len(gene_pool) == 0:
        raise ValueError("No valid genes were passed for reference set.")

    def get_subset(genes):
        return X if len(genes) == len(var_names) else X[:, var_names.get_indexer(genes)]

    # bin the pool's genes by mean expression (scanpy's _score_genes_bins)
    obs_avg = pd.Series(_nan_means(get_subset(gene_pool), axis=0), index=gene_pool)
    obs_avg = obs_avg[np.isfinite(obs_avg)]
    n_items = int(np.round(len(obs_avg) / (n_bins - 1)))
    obs_cut = obs_avg.rank(method="min") // n_items
    keep_ctrl_in_obs_cut = np.False_ if ctrl_as_ref else obs_cut.index.isin(gene_list)

    control_genes = pd.Index([], dtype="string")
    for cut in np.unique(obs_cut.loc[gene_list]):
        r_genes = obs_cut[(obs_cut == cut) & ~keep_ctrl_in_obs_cut].index
        if len(r_genes) == 0:
            warnings.warn(
                f"No control genes for {cut=}. You might want to increase "
                f"gene_pool size (current size: {len(gene_pool)})"
            )
        if ctrl_size < len(r_genes):
            r_genes = r_genes.to_series().sample(ctrl_size, random_state=rng).index
        if ctrl_as_ref:  # otherwise r_genes is already filtered
            r_genes = r_genes.difference(gene_list)
        control_genes = control_genes.union(r_genes)

    if len(control_genes) == 0:
        msg = "No control genes found in any cut."
        if ctrl_as_ref:
            msg += " Try setting `ctrl_as_ref=False`."
        raise RuntimeError(msg)

    means_list, means_control = (
        _nan_means(get_subset(genes), axis=1, dtype="float64")
        for genes in (gene_list, control_genes)
    )
    score = means_list - means_control
    adata.obs[score_name] = pd.Series(
        np.array(score).ravel(), index=adata.obs_names, dtype="float64"
    )
    record_citations(adata, "satija2015", "scanpy")
    return adata if copy else None


def _nan_means(x, *, axis: int, dtype=None) -> np.ndarray:
    """``np.nanmean`` of a dense or sparse matrix (scanpy's ``_nan_means``).

    Sparse: float64, implicit zeros count as values and stored NaNs are left
    out, as scanpy's numba kernels; summed in float64 row by row (scanpy sums
    in storage order: the same up to rounding).
    """
    if not sparse.issparse(x):
        return np.nanmean(x, axis=axis, dtype=dtype)
    nan = np.isnan(x.data)
    values = x.astype(np.float64)
    values.data[nan] = 0
    counts = x.copy()
    counts.data = nan.astype(np.float64)
    n_nan = np.asarray(counts.sum(axis=axis)).ravel()
    return np.asarray(values.sum(axis=axis)).ravel() / (x.shape[axis] - n_nan)
