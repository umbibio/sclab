import logging
import os

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix, diags, issparse
from scipy.sparse.linalg import LinearOperator, eigsh

from ._cca import _dot

logger = logging.getLogger(__name__)


N_CPUS = os.cpu_count()


def _whiten_dense_with_ridge(
    X: NDArray,
    ridge: float = 0.0,
    center: bool = True,
) -> NDArray:
    """
    Whiten a dense matrix in feature space with ridge regularization.

    Parameters
    ----------
    X : (n, p) ndarray
        Input data, cells x features.
    ridge : float
        Ridge parameter added to the feature variances.
    center : bool
        If True, center columns before scaling.

    Returns
    -------
    Xw : (n, p) ndarray
        Whitened data.
    """
    X = np.asarray(X, dtype=float)
    if center:
        X = X - X.mean(axis=0, keepdims=True)

    # feature-wise variance
    var = X.var(axis=0, ddof=1)
    if ridge > 0:
        var = var + ridge

    eps = np.finfo(X.dtype).eps
    scale = np.sqrt(var) + eps

    Xw = X / scale
    return Xw


def _whiten_sparse_with_ridge(
    X: csr_matrix,
    ridge: float = 0.0,
    center: bool = True,
) -> tuple[csr_matrix, NDArray]:
    """`_whiten_dense_with_ridge` for a sparse matrix, without densifying it.

    Returns ``(A, mu)``: the whitened data is ``A - 1 mu`` (``mu`` is zero if
    ``center`` is False), ``A`` the column-scaled sparse input. Columns that are
    constant within the view are zero after centring, as in the dense case.
    """
    X = csr_matrix(X, dtype=float)
    n = X.shape[0]
    mean = np.asarray(X.mean(axis=0)).ravel()
    var = np.asarray(X.multiply(X).mean(axis=0)).ravel() - mean**2
    var = np.clip(var, 0, None) * n / (n - 1)
    if ridge > 0:
        var = var + ridge
    inv = 1 / (np.sqrt(var) + np.finfo(float).eps)
    if center:  # E[x^2] - mean^2 can round to a tiny positive for constant columns
        constant = X.max(axis=0).toarray().ravel() == X.min(axis=0).toarray().ravel()
        inv[constant] = 0.0
    A = (X @ diags(inv)).tocsr()
    mu = mean * inv if center else np.zeros_like(mean)
    return A, mu


def mcca_sample_space_linear(
    Xs: list[NDArray | csr_matrix],
    *,
    n_components: int = 30,
    ridge: float = 0.0,
    center: bool = True,
    normalize: bool = False,
    tol: float = 1e-5,
    maxiter: int | None = None,
    random_state: int | None = None,
) -> tuple[NDArray, NDArray]:
    """
    Multi-set CCA / SUMCOR-style embedding in sample space using a LinearOperator.

    Same eigenpairs as :func:`sclab.preprocess._mcca.mcca_sample_space`, but
    the block cross-covariance matrix is applied implicitly, never formed, so
    memory scales with the inputs instead of with the squared number of cells.

    Parameters
    ----------
    Xs : list of (n_i, p) ndarrays or sparse matrices
        Each element is a view (batch) with the same number of features p.
        Sparse views are whitened implicitly (their centring is applied inside
        the operator), so they are never densified.
    n_components : int
        Number of leading canonical components.
    ridge : float
        Ridge regularization added to per-view feature variances in whitening.
        ridge = 0.0 corresponds to standard z-scoring.
    center : bool
        Whether to center columns before whitening.
    normalize : bool
        If True, L2-normalize rows of the output embedding.
    tol : float
        Convergence tolerance passed to eigsh.
    maxiter : int or None
        Maximum number of iterations for eigsh.
    random_state : int or None
        Random seed used to initialize eigsh (via v0).

    Returns
    -------
    Z : (sum_i n_i, n_components) ndarray
        Global cell embeddings, stacked in the same order as Xs.
    eigvals : (n_components,) ndarray
        Leading eigenvalues of the MCCA operator.

    References
    ----------
    Kettenring, J. R. (1971). Canonical analysis of several sets of variables.
    *Biometrika*, 58(3), 433-451. https://doi.org/10.1093/biomet/58.3.433
    (SUMCOR: the sum of the between-set correlations is maximized).
    """
    m = len(Xs)
    if m < 2:
        raise ValueError("Need at least two views for MCCA.")

    # whiten each view with ridge regularization: view i is Xs_proc[i] - 1 mus[i]
    Xs_proc: list[NDArray | csr_matrix] = []
    mus: list[NDArray] = []
    n_cells: list[int] = []
    n_features: list[int] = []

    for X in Xs:
        n_i, p_i = X.shape
        n_cells.append(n_i)
        n_features.append(p_i)
        if issparse(X):
            Xw, mu = _whiten_sparse_with_ridge(X, ridge=ridge, center=center)
        else:
            Xw, mu = _whiten_dense_with_ridge(X, ridge=ridge, center=center), 0.0
        Xs_proc.append(Xw)
        mus.append(np.broadcast_to(mu, (p_i,)))

    if len(set(n_features)) != 1:
        raise ValueError("All views must have the same number of features.")
    p = n_features[0]

    N = sum(n_cells)
    logger.info(
        f"MCCA (LinearOperator): {m} views, total cells {N}, features {p}, "
        f"ridge={ridge}, n_components={n_components}"
    )

    # cumulative offsets for splitting/stacking
    offsets = np.cumsum([0] + n_cells)

    # define matvec for the block operator A
    def matvec(v: NDArray) -> NDArray:
        v = np.ravel(v)
        if v.shape[0] != N:
            raise ValueError(f"v must be a 1D array of length {N}.")

        # split v into per-view pieces
        v_blocks = [v[offsets[i] : offsets[i + 1]] for i in range(m)]

        # t_j = X_j^T v_j  (X_j the centered, whitened view)
        # shape: (p,) for each j
        t_list = [
            _dot(Xs_proc[j], v_blocks[j], trans=True) - mus[j] * v_blocks[j].sum()
            for j in range(m)
        ]

        # T = sum_j t_j
        T = np.sum(t_list, axis=0)  # shape (p,)

        # y_i = X_i (T - t_i) / (p - 1)
        y_blocks = []
        for i in range(m):
            u_i = T - t_list[i]
            y_i = _dot(Xs_proc[i], u_i) - mus[i] @ u_i
            y_blocks.append(y_i)

        y = np.concatenate(y_blocks, axis=0)
        y /= p - 1  # scale like cross-covariance
        return y

    A = LinearOperator(
        shape=(N, N),
        matvec=matvec,
        rmatvec=matvec,  # symmetric
        dtype=float,
    )

    # number of components cannot exceed N - 1
    k = min(n_components, N - 1)

    # optional deterministic initial vector
    v0 = None
    if random_state is not None:
        rng = np.random.default_rng(random_state)
        v0 = rng.normal(size=N)
        v0 /= np.linalg.norm(v0)

    logger.info("Running eigsh on MCCA LinearOperator...")
    eigvals, eigvecs = eigsh(
        A,
        k=k,
        which="LA",  # largest algebraic
        tol=tol,
        maxiter=maxiter,
        v0=v0,
    )

    # sort in descending order
    order = np.argsort(-eigvals)
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    Z = eigvecs  # (N, k)

    if normalize:
        logger.info("Normalizing MCCA canonical variables (L2 row norm)...")
        Z = Z / np.linalg.norm(Z, axis=1, keepdims=True)

    logger.info("MCCA (LinearOperator) complete.")
    return Z, eigvals
