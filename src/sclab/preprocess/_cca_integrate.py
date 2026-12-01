from collections.abc import Sequence
from itertools import combinations

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy.linalg import orthogonal_procrustes
from scipy.sparse import issparse

from .._citations import cites
from ._cca import _l2_rows, cca
from ._mcca2 import _whiten_sparse_with_ridge, mcca_sample_space_linear

def cca_integrate(
    adata: AnnData,
    key: str,
    *,
    basis: str = "X",
    adjusted_basis: str | None = None,
    reference_batch: str | list[str] | None = None,
    mask_var: str | None = None,
    n_components: int = 30,
    svd_solver: str = "randomized",
    normalize: bool = True,
    random_state: int | None = 0,
):
    """Integrate two groups of cells with canonical correlation analysis.

    ``reference_batch`` is accepted for API compatibility with
    :func:`~sclab.preprocess.harmony_integrate` but is not supported: CCA is
    symmetric, so passing one raises ``ValueError``. ``random_state`` seeds the
    randomized and partial SVD solvers (default 0, as the dashboard's step).

    ``adata.uns[adjusted_basis]`` holds only ``"{group1}-{group2}"`` with the
    singular values (``sigma``). Earlier versions also stored a copy of each
    group's embedding under ``uns[adjusted_basis][<group>]``; those duplicated
    ``obsm[adjusted_basis]`` and are no longer written.

    References
    ----------
    Stuart et al. (2019). Comprehensive Integration of Single-Cell Data.
    *Cell*, 177, 1888–1902.e21.
    https://doi.org/10.1016/j.cell.2019.05.031
    """
    if reference_batch:
        raise ValueError(
            "reference_batch is not supported by CCA integration (CCA is "
            "symmetric); use flavor='harmony' for reference-based integration"
        )

    n_groups = adata.obs[key].nunique()
    if n_groups == 2:
        cca_integrate_pair(
            adata,
            key,
            adata.obs[key].unique()[0],
            adata.obs[key].unique()[1],
            basis=basis,
            adjusted_basis=adjusted_basis,
            mask_var=mask_var,
            n_components=n_components,
            svd_solver=svd_solver,
            normalize=normalize,
            random_state=random_state,
        )
    else:
        raise NotImplementedError


@cites("stuart2019")
def cca_integrate_pair(
    adata: AnnData,
    key: str,
    group1: str,
    group2: str,
    *,
    basis: str | None = None,
    adjusted_basis: str | None = None,
    mask_var: str | None = None,
    n_components: int = 30,
    svd_solver: str = "randomized",
    normalize: bool = True,
    random_state: int | None = 0,
):
    """CCA-integrate ``group1`` and ``group2``; see :func:`cca_integrate`.

    Writes the embedding to ``obsm[adjusted_basis]`` (NaN for other groups) and
    ``{"sigma": ...}`` to ``uns[adjusted_basis]["{group1}-{group2}"]``.
    """
    if basis is None:
        basis = "X"

    if adjusted_basis is None:
        adjusted_basis = basis + "_cca"

    if mask_var is not None:
        mask = adata.var[mask_var].values
    else:
        mask = np.ones(adata.n_vars, dtype=bool)

    Xs = {}
    groups = adata.obs.groupby(key, observed=True).groups
    for gr, idx in groups.items():
        Xs[gr] = _get_basis(adata[idx, mask], basis)

    Ys = {}
    Ys[group1], sigma, Ys[group2] = cca(
        Xs[group1],
        Xs[group2],
        n_components=n_components,
        svd_solver=svd_solver,
        normalize=normalize,
        random_state=random_state,
    )

    if (
        adjusted_basis not in adata.obsm
        or adata.obsm[adjusted_basis].shape[1] != n_components
    ):
        adata.obsm[adjusted_basis] = np.full((adata.n_obs, n_components), np.nan)

    if adjusted_basis not in adata.uns:
        adata.uns[adjusted_basis] = {}

    uns = adata.uns[adjusted_basis]
    uns[f"{group1}-{group2}"] = {"sigma": sigma}
    for gr, obs_names in groups.items():
        idx = adata.obs_names.get_indexer(obs_names)
        if gr in Ys:
            adata.obsm[adjusted_basis][idx] = Ys[gr]


@cites("kettenring1971")
def mcca_integrate(
    adata: AnnData,
    key: str,
    *,
    basis: str = "X",
    adjusted_basis: str | None = None,
    mask_var: str | None = None,
    n_components: int = 30,
    random_state: int | None = 0,
) -> None:
    """Integrate two or more batches with multi-set CCA (MCCA).

    All batches are embedded jointly by multi-set canonical correlation
    analysis in sample space, Kettenring's SUMCOR criterion: the cell
    coordinates are the leading eigenvectors of the block matrix of the
    cell-by-cell cross-covariances between every two batches (zero diagonal
    blocks), each batch z-scored per feature within itself, as
    :func:`cca_integrate` does for two. The matrix is applied implicitly
    (``scipy.sparse.linalg.eigsh`` on a ``LinearOperator``), never formed, and
    sparse input is not densified. Each component is weighted by the square
    root of its eigenvalue and each cell's coordinates are then L2-normalized.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix. Modified in-place.
    key : str
        Column in ``adata.obs`` with the batch of each cell (at least two
        batches; no missing values). Batches are taken in category order
        (sorted if the column is not categorical).
    basis : str, optional
        Input features: ``"X"``, a layer, or an ``obsm`` key. Default ``"X"``.
        Run it on genes (e.g. the highly variable ones), not on a joint PCA:
        CCA finds the directions the batches share among the input features.
    adjusted_basis : str or None, optional
        ``obsm`` key of the result. Default ``f"{basis}_mcca"``.
    mask_var : str or None, optional
        Boolean ``adata.var`` column with the genes to use (``"X"`` or a layer
        only). None: all genes. Default None.
    n_components : int, optional
        Dimensions of the integrated embedding. Every batch needs more cells
        than this, and the input at least this many features. Default 30.
    random_state : int or None, optional
        Seed of the eigensolver's start vector. Default 0.

    Returns
    -------
    None
        Stores the embedding in ``adata.obsm[adjusted_basis]`` and a summary
        in ``adata.uns[adjusted_basis]``: ``params``, ``batches`` (in order)
        and ``eigvals`` (the leading eigenvalues, descending).

    Notes
    -----
    In a benchmark on simulated counts (2 to 5 batches, batch-specific
    populations, partial overlap) the √eigenvalue weights were what kept
    batch-specific populations apart: unweighted, 30 components mixed the
    batches but also merged distinct cell types. Compared with
    :func:`seurat_integrate`, it mixes batches more and keeps batch-specific
    populations apart less well. With two batches it differs from
    :func:`cca_integrate` (unweighted, L2-normalized) only in the weights.

    References
    ----------
    Kettenring, J. R. (1971). Canonical analysis of several sets of variables.
    *Biometrika*, 58(3), 433-451. https://doi.org/10.1093/biomet/58.3.433
    """
    batches, cells = _batches(adata, key)
    X = _features(adata, basis, mask_var)
    sizes = dict(zip(batches, map(len, cells)))
    if problem := nbatch_problem(sizes, X.shape[1], n_components):
        raise ValueError(problem)
    if adjusted_basis is None:
        adjusted_basis = f"{basis}_mcca"

    Z, eigvals = mcca_sample_space_linear(
        [X[c] for c in cells], n_components=n_components, random_state=random_state
    )
    E = np.empty((adata.n_obs, Z.shape[1]))
    E[np.concatenate(cells)] = _l2_rows(Z * np.sqrt(np.clip(eigvals, 0, None)))

    adata.obsm[adjusted_basis] = E
    params = dict(
        key=key,
        basis=basis,
        mask_var=mask_var,
        n_components=n_components,
        random_state=random_state,
    )
    adata.uns[adjusted_basis] = dict(
        params={k: v for k, v in params.items() if v is not None},  # h5ad: no None
        batches=np.array([str(b) for b in batches]),
        eigvals=eigvals,
    )


@cites("stuart2019", "schonemann1966")
def procrustes_integrate(
    adata: AnnData,
    key: str,
    *,
    basis: str = "X",
    adjusted_basis: str | None = None,
    reference_batch: str | Sequence[str] | None = None,
    mask_var: str | None = None,
    n_components: int = 30,
    random_state: int | None = 0,
) -> None:
    """Integrate two or more batches by chaining pairwise CCA spaces.

    Every pair of batches is integrated with CCA (as :func:`cca_integrate`:
    each batch z-scored per feature within itself, randomized SVD of the
    cell-by-cell cross-covariance). In each pair space the canonical
    variables are weighted by the square roots of their singular values and
    each cell's coordinates L2-normalized. The pair spaces are then rotated
    into one frame, that of the pair with the most cells, by orthogonal
    Procrustes: a space that shares a batch with an already aligned one is
    rotated to best match that batch's coordinates there, breadth-first
    until all are aligned. A cell's coordinates are the mean of its aligned
    coordinates over all the pair spaces it is in.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix. Modified in-place.
    key : str
        Column in ``adata.obs`` with the batch of each cell (at least two
        batches; no missing values). Batches are taken in category order
        (sorted if the column is not categorical).
    basis : str, optional
        Input features: ``"X"``, a layer, or an ``obsm`` key. Default ``"X"``.
        Run it on genes (e.g. the highly variable ones), not on a joint PCA.
    adjusted_basis : str or None, optional
        ``obsm`` key of the result. Default ``f"{basis}_procrustes"``.
    reference_batch : str, list of str or None, optional
        If given, only the pairs with at least one reference batch are
        integrated (a star around a single reference: ``n - 1`` CCAs instead
        of ``n (n - 1) / 2``), as Seurat's ``reference``. Faster with many
        batches; integrating all pairs (default None) mixed batches better in
        our benchmark.
    mask_var : str or None, optional
        Boolean ``adata.var`` column with the genes to use (``"X"`` or a layer
        only). None: all genes. Default None.
    n_components : int, optional
        Dimensions of every pair space and of the result. Every batch needs
        more cells than this, and the input at least this many features.
        Default 30.
    random_state : int or None, optional
        Seed of the randomized SVDs. Default 0.

    Returns
    -------
    None
        Stores the embedding in ``adata.obsm[adjusted_basis]`` and a summary
        in ``adata.uns[adjusted_basis]``: ``params``; ``batches`` (in order);
        ``pairs`` (``(n_pairs, 2)`` batch names, in the order integrated);
        ``sigma`` (``(n_pairs, n_components)`` singular values of each pair);
        ``reference_pair`` (the pair whose frame the result is in).

    Notes
    -----
    With two batches this is :func:`cca_integrate` with √singular-value
    weights. In a benchmark on simulated counts (2 to 5 batches,
    batch-specific populations, partial overlap) the weights kept
    batch-specific populations apart better than unweighted pair spaces, and
    it scored close to :func:`mcca_integrate`. Sparse input is column-scaled
    and centered implicitly, not densified.

    References
    ----------
    Stuart et al. (2019). Comprehensive Integration of Single-Cell Data.
    *Cell*, 177, 1888-1902.e21. https://doi.org/10.1016/j.cell.2019.05.031

    Schönemann, P. H. (1966). A generalized solution of the orthogonal
    Procrustes problem. *Psychometrika*, 31(1), 1-10.
    https://doi.org/10.1007/BF02289451
    """
    batches, cells = _batches(adata, key)
    X = _features(adata, basis, mask_var)
    sizes = [len(c) for c in cells]
    if problem := nbatch_problem(dict(zip(batches, sizes)), X.shape[1], n_components):
        raise ValueError(problem)
    pairs = list(combinations(range(len(batches)), 2))
    if reference_batch is not None:
        names = (
            [reference_batch] if isinstance(reference_batch, str) else reference_batch
        )
        if missing := [r for r in names if r not in batches]:
            raise ValueError(f"Reference batch(es) {missing} not in {key!r}")
        refs = {batches.index(r) for r in names}
        pairs = [p for p in pairs if refs & set(p)]
    if adjusted_basis is None:
        adjusted_basis = f"{basis}_procrustes"

    Xb = [_unit_sd(X[c]) for c in cells]
    native, sigma = {}, []  # (pair, batch) -> weighted, L2-normalized coordinates
    for i, j in pairs:
        U, s, V = cca(
            Xb[i],
            Xb[j],
            n_components=n_components,
            svd_solver="randomized",
            random_state=random_state,
        )
        native[(i, j), i] = _l2_rows(U * np.sqrt(s))
        native[(i, j), j] = _l2_rows(V * np.sqrt(s))
        sigma.append(s)

    # rotations into the frame of the pair with the most cells, breadth-first
    ref_pair = max(pairs, key=lambda p: sizes[p[0]] + sizes[p[1]])
    R = {ref_pair: np.eye(n_components)}
    queue = [ref_pair]
    while queue:
        a = queue.pop(0)
        for b in pairs:
            shared = set(a) & set(b)
            if b in R or not shared:
                continue
            m = min(shared)
            Rab, _ = orthogonal_procrustes(native[b, m], native[a, m])
            R[b] = Rab @ R[a]
            queue.append(b)

    E = np.zeros((adata.n_obs, n_components))
    count = np.zeros(adata.n_obs)
    for (pair, m), Y in native.items():
        E[cells[m]] += Y @ R[pair]
        count[cells[m]] += 1
    adata.obsm[adjusted_basis] = E / count[:, None]

    name = lambda b: str(batches[b])  # noqa: E731
    params = dict(
        key=key,
        basis=basis,
        mask_var=mask_var,
        n_components=n_components,
        random_state=random_state,
        reference_batch=(
            [name(b) for b in sorted(refs)] if reference_batch is not None else None
        ),
    )
    adata.uns[adjusted_basis] = dict(
        params={k: v for k, v in params.items() if v is not None},  # h5ad: no None
        batches=np.array([name(b) for b in range(len(batches))]),
        pairs=np.array([[name(i), name(j)] for i, j in pairs]),
        sigma=np.array(sigma),
        reference_pair=np.array([name(b) for b in ref_pair]),
    )


def nbatch_problem(sizes: dict, n_features: int, n_components: int) -> str | None:
    """The message if :func:`mcca_integrate` or :func:`procrustes_integrate`
    cannot run, else None. ``sizes`` maps each batch to its number of cells;
    ``n_features`` is the number of input features."""
    if n_components < 1:
        return f"n_components must be at least 1, got {n_components}"
    if n_components > n_features:
        return (
            f"n_components={n_components} is more than the {n_features} input "
            "features: lower n_components or use more features"
        )
    small = {b: n for b, n in sizes.items() if n <= n_components}
    if not small:
        return None
    listed = ", ".join(f"{b} ({n} cells)" for b, n in small.items())
    return (
        f"Every batch needs more than n_components={n_components} cells; "
        f"too small: {listed}"
    )


def _batches(adata: AnnData, key: str) -> tuple[list, list[np.ndarray]]:
    """The batches of ``adata.obs[key]`` (category order, or sorted) and the
    row numbers of each."""
    if key not in adata.obs:
        raise KeyError(f"No column {key!r} in adata.obs")
    labels = adata.obs[key]
    if labels.isna().any():
        raise ValueError(f"adata.obs[{key!r}] has missing values")
    if isinstance(labels.dtype, pd.CategoricalDtype):
        batches = [c for c in labels.cat.categories if (labels == c).any()]
    else:
        batches = sorted(labels.unique())
    if len(batches) < 2:
        raise ValueError(f"{key!r} has {len(batches)} batch: need at least 2")
    codes = pd.Categorical(labels, categories=batches).codes
    return batches, [np.flatnonzero(codes == b) for b in range(len(batches))]


def _features(adata: AnnData, basis: str, mask_var: str | None):
    """The cells x features input: ``X``, a layer (genes in ``mask_var``) or an
    ``obsm`` embedding (``mask_var`` must be None)."""
    if basis == "X" or basis in adata.layers:
        X = adata.X if basis == "X" else adata.layers[basis]
        if mask_var is None:
            return X
        if mask_var not in adata.var:
            raise KeyError(f"No column {mask_var!r} in adata.var")
        return X[:, adata.var[mask_var].to_numpy(bool)]
    if basis in adata.obsm:
        if mask_var is not None:
            raise ValueError("mask_var selects genes: not for an obsm basis")
        return np.asarray(adata.obsm[basis])
    raise ValueError(f"Unknown basis {basis}")


def _unit_sd(X):
    """Sparse ``X`` with each column scaled to unit sd (constant ones zeroed),
    so that ``cca``, which only centers sparse input, z-scores it; dense ``X``
    as is (``cca`` z-scores it)."""
    return _whiten_sparse_with_ridge(X)[0] if issparse(X) else X


def _get_basis(adata: AnnData, basis: str):
    if basis == "X":
        X = adata.X

    elif basis in adata.layers:
        X = adata.layers[basis]

    elif basis in adata.obsm:
        X = adata.obsm[basis]

    else:
        raise ValueError(f"Unknown basis {basis}")

    return X
