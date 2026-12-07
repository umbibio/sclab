import warnings

import numpy as np
from anndata import AnnData
from scipy.sparse import csr_matrix, issparse, vstack

from .._citations import cites


@cites()
def normalize_weighted(
    adata: AnnData,
    target_scale: float | None = None,
    batch_key: str | None = None,
    # q: float = 0.99,
    *,
    library_sizes: list[np.ndarray] | None = None,
) -> None:
    """Normalize counts using entropy-weighted library-size normalization.

    A cell's library size is the sum of its counts, each gene's counts
    weighted by the Shannon entropy of that gene's count distribution across
    cells. The weights vary little between genes, so the result stays close to
    total-count normalization; genes detected in more cells and with more
    counts carry somewhat more weight. When ``batch_key`` is provided,
    normalization is applied independently within each batch so that
    cross-batch count differences do not confound the weights.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix with a count matrix in ``adata.X``. Modified
        in-place. Integer counts become float64 (64-bit integers) or float32
        (smaller integers); float dtypes are kept.
    target_scale : float or None, optional
        Target library size after normalization. If None, this is set to
        1e4 by default. Default is None.
    batch_key : str or None, optional
        Column in ``adata.obs`` identifying batches. Normalization is
        applied independently per batch when set. Default is None.
    library_sizes : list of arrays or None, optional
        The per-cell library sizes to divide by, from
        :func:`weighted_library_sizes` (same ``batch_key``), e.g. computed
        before genes were removed: the kept genes then get the values they
        would have with all genes. Default None: computed from ``adata.X``.

    Returns
    -------
    None
        Updates ``adata.X`` in-place with the normalized count matrix.
    """
    X = _float(adata.X)
    if issparse(X):
        normalize_fn = _normalize_weighted_sparse
    else:
        normalize_fn = _normalize_weighted_dense
    # one per batch, in the order apply_by_rows calls normalize_fn
    sizes = None if library_sizes is None else iter(library_sizes)

    def fn(x):
        return normalize_fn(x, target_scale, None if sizes is None else next(sizes))

    if batch_key is not None:
        adata.X = apply_by_rows(X, _batch_masks(adata, batch_key), fn)
    else:
        adata.X = fn(X)


def weighted_library_sizes(adata: AnnData, batch_key: str | None = None) -> list:
    """The per-cell library sizes :func:`normalize_weighted` divides by: one
    array per batch of ``batch_key`` (one for all cells if None)."""
    X = _float(adata.X)
    size_fn = _library_size_sparse if issparse(X) else _library_size_dense
    if batch_key is None:
        return [size_fn(X)]
    return [size_fn(X[mask]) for mask in _batch_masks(adata, batch_key)]


def _float(X):
    if X.dtype.kind in "biu":  # normalized values would be truncated to integers
        X = X.astype(np.float64 if X.dtype.itemsize >= 8 else np.float32)
    return X


def _batch_masks(adata: AnnData, batch_key: str) -> list[np.ndarray]:
    groups = adata.obs.groupby(batch_key, observed=True).groups.values()
    return [adata.obs.index.isin(idx) for idx in groups]


def apply_by_rows(X, masks, fn):
    """``X`` with the rows of each (disjoint) boolean mask replaced by
    ``fn(X[mask])``; other rows are kept. Same result as assigning
    ``X[mask, :] = fn(X[mask])`` in place, also its dtype (so an integer ``X``
    truncates float results; callers pass float ``X``).

    A sparse ``X`` is rebuilt by stacking the blocks: the in-place assignment
    allocates row and column index arrays of mask rows x genes (int64 each).
    """
    if not issparse(X):
        for mask in masks:
            X[mask] = fn(X[mask])
        return X
    rows = [np.flatnonzero(mask) for mask in masks]
    rest = np.flatnonzero(~np.logical_or.reduce([np.zeros(X.shape[0], bool), *masks]))
    blocks = [csr_matrix(fn(X[r])) for r in rows] + [X[rest]]
    order = np.argsort(np.concatenate([*rows, rest]))
    out = vstack(blocks, format="csr")[order]
    return out.astype(X.dtype, copy=False).asformat(X.format)


def _normalize_weighted_sparse(
    X: csr_matrix, target_scale: float | None, scale_safe: np.ndarray | None = None
) -> csr_matrix:
    """Compute entropy-weighted normalization on a sparse matrix."""
    if scale_safe is None:
        scale_safe = _library_size_sparse(X)

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", category=RuntimeWarning, message="divide by zero"
        )
        Z = X.multiply(1 / scale_safe.reshape(-1, 1)).tocsr()

    if target_scale is None:
        target_scale = 1e4

    return Z * target_scale


def _library_size_sparse(X: csr_matrix) -> np.ndarray:
    """The entropy-weighted library size per cell (1 where 0)."""

    Y: csr_matrix
    Z: csr_matrix

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", category=RuntimeWarning, message="divide by zero"
        )
        Y = X.multiply(1 / X.sum(axis=0))

    Y = Y.tocsr()
    Y.eliminate_zeros()
    Y.data = -Y.data * np.log(Y.data)
    entropy = Y.sum(axis=0)

    Z = X.multiply(entropy).tocsr()
    Z.eliminate_zeros()

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", category=RuntimeWarning, message="divide by zero"
        )
        scale = Z.sum(axis=1)
        scale_safe = scale.A1.copy()
        scale_safe[scale_safe == 0] = 1.0
    return scale_safe


def _normalize_weighted_dense(
    X: np.ndarray, target_scale: float | None, scale: np.ndarray | None = None
) -> np.ndarray:
    """Compute entropy-weighted normalization on a dense matrix."""
    if scale is None:
        scale = _library_size_dense(X)

    Z = X / scale

    if target_scale is None:
        target_scale = 1e4

    return Z * target_scale


def _library_size_dense(X: np.ndarray) -> np.ndarray:
    """The entropy-weighted library size per cell (column; 1 where 0)."""
    # Gene-level probability distributions (cells × genes)
    gene_totals = X.sum(axis=0, keepdims=True)
    gene_totals[gene_totals == 0] = 1.0
    Y = X / gene_totals

    # Shannon entropy per gene
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", category=RuntimeWarning, message="divide by zero"
        )
        logY = np.log(Y)
    logY[~np.isfinite(logY)] = 0.0
    entropy = -(Y * logY).sum(axis=0, keepdims=True)

    # Entropy-weighted library size
    scale = (X * entropy).sum(axis=1, keepdims=True)
    scale[scale == 0] = 1.0
    return scale
