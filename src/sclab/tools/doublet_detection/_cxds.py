# Vendored from pyscdblfinder 0.3.2 (omicverse), pyscdblfinder/cxds.py:
# `cxds_score`, https://github.com/omicverse/py-scDblFinder, GPL-3. Same
# computation, with its two matrix products (`Bp @ notBp.T` and `S @ B`)
# through scipy's BLAS `gemm`: numpy may have no BLAS (Pyodide), where they
# dominate the run.
# It ports `cxds2` of R scDblFinder (Bioconductor,
# https://github.com/plger/scDblFinder, R/cxds2.R, GPL-3), itself an adaptation of
# `cxds` of scds: Bais AS, Kostka D. scds: computational annotation of
# doublets in single-cell RNA sequencing data. Bioinformatics 2020, 36(4):
# 1150-1158. https://doi.org/10.1093/bioinformatics/btz698
# Germain P-L, Lun A, Garcia Meixide C, Macnair W, Robinson MD. Doublet
# identification in single-cell sequencing data using scDblFinder.
# F1000Research 2021, 10:979. https://doi.org/10.12688/f1000research.73600.2
import logging
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import scipy.sparse as sp
from scipy.linalg import get_blas_funcs

logger = logging.getLogger(__name__)

VERIFIED_VERSION = "0.3.2"  # the pyscdblfinder this copy was checked against


def _gemm(a, b, trans_b=False):
    return get_blas_funcs("gemm", (a, b))(1.0, a, b, trans_b=trans_b)


def cxds_score(x, which_dbls=None, n_top=500, bin_thresh=None):
    """Co-expression doublet score (``cxds2``), rescaled to [0, 1].

    ``x`` is genes x cells (dense or sparse counts); ``which_dbls`` are the
    columns (artificial doublets) left out of the expected co-expression.
    Results equal those of ``pyscdblfinder.cxds.cxds_score`` up to the rounding
    of the products (scipy's BLAS is not numpy's): 1e-14 relative.
    """
    if sp.issparse(x):
        dense = x.toarray().astype(np.float64)
    else:
        dense = np.asarray(x, dtype=np.float64)
    dense = np.nan_to_num(dense, nan=0.0)
    n_genes, n_cells = dense.shape
    if bin_thresh is None:
        p_nz = (dense > 0).sum() / dense.size
        if p_nz > 0.5:
            p_per_gene = (dense > 0).sum(axis=1) / n_cells
            sel = np.argsort(p_per_gene)[:n_top]
            dense = dense[sel]
            bin_thresh = max(
                1.0, float(np.quantile(dense[dense > 0], 0.5 * p_per_gene.mean()))
            )
        else:
            bin_thresh = 1.0
    B = (dense >= bin_thresh).astype(np.float64)
    ps = B.mean(axis=1)
    if B.shape[0] > n_top:
        hvg = np.argsort(-(ps * (1 - ps)))[:n_top]
        B = B[hvg]
        ps = ps[hvg]
    Bp = B.copy()
    if which_dbls is not None and len(which_dbls) > 0:
        mask = np.ones(Bp.shape[1], dtype=bool)
        mask[np.asarray(which_dbls, dtype=int)] = False
        Bp = Bp[:, mask]
    from scipy.stats import binom

    n_eff = Bp.shape[1]
    if n_eff < 2:
        return np.zeros(n_cells, dtype=np.float64)
    prb = np.outer(ps, 1 - ps)
    prb = prb + prb.T
    obs = _gemm(Bp, 1.0 - Bp, trans_b=True)
    obs = obs + obs.T
    with np.errstate(divide="ignore", invalid="ignore"):
        S = binom.logsf(np.asarray(obs) - 1, n_eff, prb)
    S = np.where(np.isfinite(S), S, 0.0)
    if np.all(S == 0):
        return np.zeros(n_cells, dtype=np.float64)
    s = -(B * _gemm(S, B)).sum(axis=0)
    s = s - s.min()
    m = s.max()
    if m > 0:
        s = s / m
    return s


@contextmanager
def blas_cxds():
    """Within the block, ``pyscdblfinder.core`` uses `cxds_score` above.

    Restores the original on exit. If the installed pyscdblfinder is not the
    version this copy was checked against, the original stays.
    """
    import pyscdblfinder.core as core

    try:
        installed = version("pyscdblfinder")
    except PackageNotFoundError:
        installed = None
    if installed != VERIFIED_VERSION:
        logger.debug(
            "pyscdblfinder %s is not %s: using its own cxds_score",
            installed,
            VERIFIED_VERSION,
        )
        yield
        return
    original = core.cxds_score
    core.cxds_score = cxds_score
    try:
        yield
    finally:
        core.cxds_score = original
