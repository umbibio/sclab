"""Seurat anchor integration: reciprocal PCA (rpca) and CCA anchors.

A port of Seurat's anchor-based integration as run by ``IntegrateLayers``
with ``RPCAIntegration`` or ``CCAIntegration`` (Seurat v5): anchors are found
between every pair of batches (mutual nearest neighbors in a reciprocal PCA
or a CCA space), optionally filtered, scored, and then used to correct the
joint PCA embedding (``IntegrateEmbeddings``), merging batches along a guide
tree or mapping them onto reference batches. Only the corrected embedding is
computed, not a corrected expression matrix. Exact nearest neighbors
(scikit-learn) replace Seurat's approximate (annoy) search.

Ported from Seurat 6.0.0 (https://github.com/satijalab/seurat; CRAN source
``Seurat_6.0.0.tar.gz``), MIT License, Copyright (c) 2021 Seurat authors:

- ``R/integration5.R``: ``RPCAIntegration``, ``CCAIntegration``;
- ``R/integration.R``: ``FindIntegrationAnchors``, ``FindAnchors_v3``,
  ``FindNN``, ``FindAnchorPairs``, ``TopDimFeatures``, ``FilterAnchors``,
  ``ScoreAnchors``, ``AddDatasetID``, ``ReciprocalProject``, ``ProjectSVD``,
  ``IntegrateEmbeddings.IntegrationAnchorSet``, ``PairwiseIntegrateReference``,
  ``MapQueryData``, ``CountAnchors``, ``BuildSampleTree``,
  ``AdjustSampleTree``, ``ParseMergePair``, ``RunIntegration``,
  ``FindIntegrationMatrix``, ``FindWeights``, ``TransformDataMatrix``;
- ``R/dimensional_reduction.R``: ``RunCCA.default``, ``RunPCA.default``,
  ``L2Dim``, ``L2Norm``; ``R/objects.R``: ``TopFeatures``, ``Top``;
  ``R/preprocessing.R``: ``ScaleData.default``;
- ``src/integration.cpp``: ``CountAnchorSharedNeighbors``, ``FindWeightsC``,
  ``IntegrateDataC``; ``src/data_manipulation.cpp``: ``FastDenseRowScale``,
  ``Standardize``; ``src/pca.cpp``: ``EigenGramPCA``.

Papers: Stuart et al. (2019), Comprehensive Integration of Single-Cell Data,
*Cell* 177, 1888-1902.e21, https://doi.org/10.1016/j.cell.2019.05.031
(anchors, CCA); Hao et al. (2021), Integrated analysis of multimodal
single-cell data, *Cell* 184, 3573-3587.e29,
https://doi.org/10.1016/j.cell.2021.04.048 (Seurat v4, reciprocal PCA);
Hao et al. (2024), Dictionary learning for integrative, multimodal and
scalable single-cell analysis, *Nature Biotechnology* 42, 293-304,
https://doi.org/10.1038/s41587-023-01767-y (Seurat v5, ``IntegrateLayers``).
"""

import warnings
from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy.linalg import eigh, get_blas_funcs
from scipy.sparse import csr_matrix, issparse
from scipy.sparse.linalg import LinearOperator, eigsh

from .._citations import record_citations
from ..utils import unscaled_layer, x_scaled
from ._cca import _dot, _svd_decomposition

SCALE_MAX = 10.0  # Seurat's ScaleData default: scaled values are capped at 10


def seurat_integrate(
    adata: AnnData,
    key: str,
    *,
    method: Literal["rpca", "cca"] = "rpca",
    basis: str = "X_pca",
    adjusted_basis: str | None = None,
    anchor_score_key: str | None = None,
    reference_batch: str | Sequence[str] | None = None,
    mask_var: str | None = "highly_variable",
    dims: int = 30,
    k_anchor: int = 5,
    k_filter: int | None = None,
    k_score: int = 30,
    max_features: int = 200,
    k_weight: int = 100,
    sd_weight: float = 1.0,
    preserve_order: bool = False,
    random_state: int | None = 0,
) -> None:
    """Integrate batches with Seurat's anchors (reciprocal PCA or CCA).

    Python port of Seurat 6.0.0's ``IntegrateLayers(method = RPCAIntegration)``
    and ``IntegrateLayers(method = CCAIntegration)``: anchors (mutual nearest
    neighbors between two batches) are found in a reciprocal PCA space
    (``method="rpca"``) or a CCA space (``method="cca"``), scored by their
    shared neighborhoods, and used to correct the joint embedding
    ``adata.obsm[basis]`` (``IntegrateEmbeddings``). Without
    ``reference_batch`` the batches are merged pairwise along Seurat's guide
    tree (complete-linkage clustering of 1 / anchor density); with it, the
    reference batches are merged that way and every other batch is mapped
    onto them. Reference cells keep their coordinates when there is a single
    reference.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix, after :func:`~sclab.preprocess.preprocess` and
        :func:`~sclab.preprocess.pca`. Modified in-place.
    key : str
        Column in ``adata.obs`` with the batch of each cell (at least two
        batches; no missing values). Batches are taken in category order
        (sorted if the column is not categorical), as Seurat's layers.
    method : {"rpca", "cca"}, optional
        Space where anchors are found. Default ``"rpca"``.
    basis : str, optional
        Joint embedding to correct (Seurat's ``orig.reduction``); all of its
        columns are corrected. Default ``"X_pca"``.
    adjusted_basis : str or None, optional
        ``obsm`` key of the result. Default ``f"{basis}_rpca"`` or
        ``f"{basis}_cca_anchors"``.
    anchor_score_key : str or None, optional
        ``obs`` column with the anchor score of each cell. Default
        ``f"{adjusted_basis}_anchor_score"``.
    reference_batch : str, list of str or None, optional
        Reference batch(es) (Seurat's ``reference``). Default None.
    mask_var : str or None, optional
        Boolean ``adata.var`` column with the features for anchor finding
        (Seurat's ``features``). None: all genes. Default
        ``"highly_variable"``.
    dims : int, optional
        Dimensions of the anchor space: per-batch PCs (rpca) or canonical
        vectors (cca), Seurat's ``dims = 1:dims``. Default 30.
    k_anchor, k_score, max_features : int, optional
        Seurat's ``k.anchor`` (5), ``k.score`` (30), ``max.features`` (200).
    k_filter : int or None, optional
        Seurat's ``k.filter``: keep an anchor only if its query cell is among
        the ``k_filter`` nearest neighbors of its reference cell in the
        (log-normalized, cell-L2-normalized) expression of the top CCA
        loading features. CCA only (Seurat ignores it for rpca). Default None
        (no filtering), as ``IntegrateLayers``.
    k_weight : int, optional
        Seurat's ``k.weight``: anchors used to correct each cell. Default 100.
        If a merge has fewer anchor cells than that (small or very different
        batches), ``k_weight`` is lowered to their number for it, with a warning; the lowest value used is
        recorded as ``k_weight_used`` in the ``adata.uns`` params.
    sd_weight : float, optional
        Seurat's ``sd.weight``: bandwidth of the anchor weights. Default 1.
    preserve_order : bool, optional
        Seurat's ``preserve.order``: if False (default), the larger of the
        two merged groups is the reference at each guide-tree step.
    random_state : int or None, optional
        Seed of the CCA's iterative SVD (ARPACK start vector). The rpca path
        has no randomness. Default 0.

    Returns
    -------
    None
        Stores the corrected embedding in ``adata.obsm[adjusted_basis]``, the
        summed anchor score of each cell in ``adata.obs[anchor_score_key]``
        (float32; see Notes), and a summary in ``adata.uns[adjusted_basis]``:
        ``params``; ``anchor_score_key``; ``batches`` (in order); ``n_anchors``
        (batch x batch anchor counts, after filtering);
        ``merges`` (``"<query batches> into <reference batches>"`` per
        correction step, in order); with two or more reference batches (or
        none), ``sample_tree``: Seurat's guide tree, a ``(n - 1, 2)`` array
        whose negative entries are 1-based batch numbers and positive ones
        earlier rows, after the larger-group-first swap.

    Notes
    -----
    ``adata.obs[anchor_score_key]`` is, for each cell, the sum of the scores of
    the anchors it is part of, over all the pairs of batches (either side of
    an anchor; after filtering); 0 for cells without any. The score of an
    anchor is the one ``FindWeights`` multiplies into the correction weights:
    its shared-neighbor count rescaled between the 1% and 90% quantiles and
    clipped to [0, 1] (``ScoreAnchors``). It is a diagnostic, not a Seurat
    output: low or zero values mean the correction of the cell is
    extrapolated or comes from weak matches (a population present in only
    one batch still gets anchors to the wrong cell type, but with low
    scores). It is a cheap stand-in for the full anchor table, which is not
    stored.

    Input data: Seurat finds anchors on the scaled data (centered, unit
    variance, values capped at 10) of the features. ``rpca`` z-scores
    ``adata.X`` within each batch, as ``RPCAIntegration`` runs ``ScaleData``
    on each layer: this equals Seurat whenever ``X`` is the log-normalized
    data, scaled or not, globally or per batch (any per-gene rescaling of a
    batch is undone). ``cca`` z-scores ``adata.X`` within the groups it was
    scaled in (``adata.uns["sclab"]["X_scaled"]``: globally, or per group of
    that ``obs`` column), as ``CCAIntegration`` uses the object's
    ``scale.data``: with globally scaled (or unscaled) ``X`` this is Seurat's
    default ``ScaleData`` (one scaling over all layers); with ``X`` scaled per
    batch it is Seurat's ``ScaleData(split.by = batch)``. ``k_filter`` reads
    the log-normalized data from the layer :func:`sclab.utils.unscaled_layer`
    names.

    Differences from Seurat: nearest neighbors are exact (Seurat's default
    is annoy, approximate, and ``FindWeights`` always uses annoy); the CCA's
    leading singular vectors come from ARPACK (Seurat: irlba, or RSpectra
    from 10^6 cell pairs), so both agree up to the solvers' tolerance; dims
    are always ``1:dims``; no SCTransform input, ``sample.tree``,
    ``weight.reduction``, ``dims.to.integrate`` or ``l2.norm = FALSE``.

    References
    ----------
    Stuart et al. (2019). Comprehensive Integration of Single-Cell Data.
    *Cell*, 177, 1888-1902.e21. https://doi.org/10.1016/j.cell.2019.05.031

    Hao et al. (2021). Integrated analysis of multimodal single-cell data.
    *Cell*, 184, 3573-3587.e29. https://doi.org/10.1016/j.cell.2021.04.048

    Hao et al. (2024). Dictionary learning for integrative, multimodal and
    scalable single-cell analysis. *Nature Biotechnology*, 42, 293-304.
    https://doi.org/10.1038/s41587-023-01767-y

    Ported from Seurat 6.0.0 (https://github.com/satijalab/seurat, MIT);
    see the module docstring for the functions.
    """
    if method not in ("rpca", "cca"):
        raise ValueError(f"method must be 'rpca' or 'cca', not {method!r}")
    if k_filter is not None and method == "rpca":
        raise ValueError("k_filter applies to method='cca' only (Seurat ignores it)")
    if key not in adata.obs:
        raise KeyError(f"No column {key!r} in adata.obs")
    if basis not in adata.obsm:
        raise KeyError(f"No embedding {basis!r} in adata.obsm")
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
    cells = [np.flatnonzero(codes == b) for b in range(len(batches))]
    sizes = [len(c) for c in cells]
    k_nn = max(k_anchor, k_score)
    if problem := batch_size_problem(dict(zip(batches, sizes)), dims, k_nn):
        raise ValueError(f"{problem}; lower dims, k_anchor or k_score")
    if reference_batch is None:
        refs = list(range(len(batches)))
    else:
        names = (
            [reference_batch] if isinstance(reference_batch, str) else reference_batch
        )
        if missing := [r for r in names if r not in batches]:
            raise ValueError(f"Reference batch(es) {missing} not in {key!r}")
        refs = sorted({batches.index(r) for r in names})
    mask = (
        np.ones(adata.n_vars, bool)
        if mask_var is None
        else adata.var[mask_var].to_numpy(bool)
    )
    if mask.sum() <= dims:
        raise ValueError(f"Need more than dims={dims} features, got {mask.sum()}")
    if adjusted_basis is None:
        adjusted_basis = f"{basis}_{'rpca' if method == 'rpca' else 'cca_anchors'}"

    # kept in its dtype (scaled to float64 per batch), and not copied if all genes
    X = adata.X if mask.all() else adata.X[:, mask]
    pairs = [(i, j) for j in range(len(batches)) for i in range(j)]  # expand.grid
    if len(refs) < len(batches):
        pairs = [(i, j) for i, j in pairs if i in refs or j in refs]
    kw = dict(k_anchor=k_anchor, k_score=k_score)
    if method == "rpca":
        found = _rpca_anchors(X, codes, cells, pairs, dims, **kw)
    else:
        scaled_by = x_scaled(adata)
        groups = (
            pd.factorize(adata.obs[scaled_by])[0]
            if isinstance(scaled_by, str) and scaled_by in adata.obs
            else np.zeros(adata.n_obs, int)
        )
        logdata = None
        if k_filter is not None:
            layer = unscaled_layer(adata)
            logdata = (adata.X if layer == "X" else adata.layers[layer])[:, mask]
        found = _cca_anchors(
            X,
            groups,
            cells,
            pairs,
            dims,
            k_filter,
            max_features,
            logdata,
            random_state,
            **kw,
        )

    # the anchor table in Seurat's order: all pairs, then all pairs swapped
    a1, a2, sc, d1, d2 = [], [], [], [], []
    n_anchors = np.zeros((len(batches),) * 2, int)
    for (i, j), (c1, c2, s) in zip(pairs, found):
        a1.append(cells[i][c1]), a2.append(cells[j][c2]), sc.append(s)
        d1.append(np.full(len(s), i)), d2.append(np.full(len(s), j))
        n_anchors[i, j] = n_anchors[j, i] = len(s)
    a1, a2, sc, d1, d2 = map(np.concatenate, (a1, a2, sc, d1, d2))
    cell_score = np.bincount(a1, sc, adata.n_obs) + np.bincount(a2, sc, adata.n_obs)
    anchors = (
        np.concatenate([a1, a2]),
        np.concatenate([a2, a1]),
        np.concatenate([sc, sc]),
        np.concatenate([d1, d2]),
        np.concatenate([d2, d1]),
    )

    E = np.array(adata.obsm[basis], dtype=np.float64)
    merges, tree, k_used = [], None, []
    run = dict(k_weight=k_weight, sd_weight=sd_weight)
    if len(refs) > 1:  # PairwiseIntegrateReference
        similarity = n_anchors * 2 / np.minimum.outer(sizes, sizes)  # CountAnchors
        sub = similarity[np.ix_(refs, refs)]
        with np.errstate(divide="ignore"):
            tree = _hclust_complete_merge(1 / sub)
        tree = np.where(tree < 0, -(np.asarray(refs)[-tree - 1] + 1), tree)
        groups = {-(b + 1): [b] for b in refs}
        for row in range(len(tree)):
            g1, g2 = groups[tree[row, 0]], groups[tree[row, 1]]
            n1, n2 = sum(sizes[b] for b in g1), sum(sizes[b] for b in g2)
            if not preserve_order and n2 > n1:
                g1, g2 = g2, g1
                tree[row] = tree[row, ::-1]
            k_used.append(_run_integration(E, cells, anchors, g1, g2, **run))
            merges.append(_merge_text(batches, g2, g1))
            groups[row + 1] = g1 + g2
    for q in (b for b in range(len(batches)) if b not in refs):  # MapQueryData
        k_used.append(_run_integration(E, cells, anchors, refs, [q], **run))
        merges.append(_merge_text(batches, [q], refs))

    k_lowest = min(k_used)
    if k_lowest < k_weight:
        warnings.warn(
            f"Some merges have fewer than k_weight={k_weight} anchor cells: "
            f"k_weight was lowered to {k_lowest} for them. Increase k_anchor "
            f"or use more similar batches to keep k_weight={k_weight}.",
            stacklevel=2,
        )
    adata.obsm[adjusted_basis] = E
    anchor_score_key = anchor_score_key or f"{adjusted_basis}_anchor_score"
    adata.obs[anchor_score_key] = cell_score.astype(np.float32)
    params = dict(
        key=key,
        method=method,
        basis=basis,
        mask_var=mask_var,
        dims=dims,
        k_anchor=k_anchor,
        k_filter=k_filter,
        k_score=k_score,
        max_features=max_features,
        k_weight=k_weight,
        k_weight_used=k_lowest if k_lowest < k_weight else None,  # None: dropped
        sd_weight=sd_weight,
        preserve_order=preserve_order,
        random_state=random_state,
        reference_batch=[str(batches[b]) for b in refs] if reference_batch else None,
    )
    info = dict(
        params={k: v for k, v in params.items() if v is not None},  # h5ad: no None
        anchor_score_key=anchor_score_key,
        batches=np.array([str(b) for b in batches]),
        n_anchors=n_anchors,
        merges=np.array(merges),
    )
    if tree is not None:
        info["sample_tree"] = tree
    adata.uns[adjusted_basis] = info
    papers = (
        ("stuart2019", "hao2021", "hao2024")
        if method == "rpca"
        else ("stuart2019", "hao2024")
    )
    record_citations(adata, *papers)


def batch_size_problem(sizes: dict, dims: int, k_nn: int) -> str | None:
    """The message if a batch is too small for ``seurat_integrate``, else None.

    ``sizes`` maps each batch to its number of cells. Every batch (reference
    or not) needs more than ``dims`` cells (the per-batch PCA and the CCA) and
    more than ``k_nn = max(k_anchor, k_score)`` (its nearest neighbors are
    looked up within it). ``k_weight`` is no limit: it is lowered to fit."""
    need = max(dims, k_nn) + 1
    small = {b: n for b, n in sizes.items() if n < need}
    if not small:
        return None
    listed = ", ".join(f"{b} ({n} cells)" for b, n in small.items())
    return (
        f"Every batch needs at least {need} cells (more than dims={dims} and "
        f"more than the {k_nn} neighbors of k_anchor/k_score); too small: {listed}"
    )


def _merge_text(batches, query, reference) -> str:
    names = lambda bs: ", ".join(str(batches[b]) for b in bs)  # noqa: E731
    return f"{names(query)} into {names(reference)}"


# --------------------------------------------------------------------------
# anchor finding (FindIntegrationAnchors)
# --------------------------------------------------------------------------
def _rpca_anchors(X, codes, cells, pairs, dims, k_anchor, k_score):
    """Anchors in reciprocal PCA spaces (``RPCAIntegration``,
    ``ReciprocalProject``), one ``(cell1, cell2, score)`` per pair."""
    k_nn = max(k_anchor, k_score)
    scale = _scaler(X, codes)  # ScaleData on each layer
    loadings, own, internal = [], [], []
    for rows in cells:  # RunPCA on each layer
        Z = None  # free the previous batch before the next is built
        Z = scale(rows)
        L = _pca_loadings(Z, dims)
        loadings.append(L)
        own.append(_project(Z, L))
        internal.append(_knn(own[-1], own[-1], k_nn + 1)[1])
    proj = {}  # ProjectSVD: proj[i, j] = cells of i on the PCs of j
    for i, rows in enumerate(cells):
        partners = {j for p in pairs if i in p for j in p if j != i}
        if partners:
            Z = None
            Z = scale(rows)
            for j in partners:
                proj[i, j] = _project(Z, loadings[j])
    found = []
    for i, j in pairs:
        n1 = len(cells[i])
        ref = _l2_rows(_unit_sd(np.vstack([own[i], proj[j, i]])))  # PCs of i
        qry = _l2_rows(_unit_sd(np.vstack([proj[i, j], own[j]])))  # PCs of j
        nnab = _knn(qry[n1:], qry[:n1], k_nn)[1]
        nnba = _knn(ref[:n1], ref[n1:], k_nn)[1]
        c1, c2 = _anchor_pairs(nnab, nnba, k_anchor)
        s = _score_anchors(c1, c2, internal[i], nnab, nnba, internal[j], k_score)
        found.append((c1, c2, s))
    return found


def _cca_anchors(
    X,
    groups,
    cells,
    pairs,
    dims,
    k_filter,
    max_features,
    logdata,
    random_state,
    k_anchor,
    k_score,
):
    """Anchors in a CCA space per pair (``CCAIntegration``, ``RunCCA``)."""
    k_nn = max(k_anchor, k_score)
    scale = _scaler(X, groups)  # the object's scale.data
    found = []
    for i, j in pairs:
        n1 = len(cells[i])
        Z1 = Z2 = op = None  # free the previous pair's blocks first
        Z1, Z2 = scale(cells[i]), scale(cells[j])
        # the unstandardized blocks are only needed for the k_filter loadings:
        # without it, standardize in place and hold one copy, not two
        inplace = k_filter is None
        op = _cross_operator(
            _standardize_rows(Z1, inplace), _standardize_rows(Z2, inplace)
        )
        U, _, Vt = _svd_decomposition(op, dims, "partial", random_state)
        op = None
        if inplace:
            Z1 = Z2 = None
        cc = np.vstack([U, Vt.T])
        ccl2 = _l2_rows(cc)  # L2Dim
        nnaa = _knn(ccl2[:n1], ccl2[:n1], k_nn + 1)[1]
        nnbb = _knn(ccl2[n1:], ccl2[n1:], k_nn + 1)[1]
        nnab = _knn(ccl2[n1:], ccl2[:n1], k_nn)[1]
        nnba = _knn(ccl2[:n1], ccl2[n1:], k_nn)[1]
        c1, c2 = _anchor_pairs(nnab, nnba, k_anchor)
        if k_filter is not None:  # FilterAnchors
            if min(n1, len(cells[j])) < k_filter:
                warnings.warn(
                    "Number of anchor cells is less than k_filter. Retaining all anchors."
                )
            else:
                # ProjectDim on the scale.data: Z1.T @ U + Z2.T @ Vt.T
                loadings = _dot(Z1, U, trans=True) + _dot(Z2, Vt.T, trans=True)
                top = _top_dim_features(loadings, dims, max_features)
                d1 = _l2_rows(_dense(logdata[cells[i]][:, top]))
                d2 = _l2_rows(_dense(logdata[cells[j]][:, top]))
                nn = _knn(d2, d1, k_filter)[1]
                keep = (nn[c1] == c2[:, None]).any(axis=1)
                c1, c2 = c1[keep], c2[keep]
        s = _score_anchors(c1, c2, nnaa, nnab, nnba, nnbb, k_score)
        found.append((c1, c2, s))
    return found


def _scaler(X, labels):
    """``ScaleData`` (center, unit variance with n - 1, cap at 10, zero for
    constant features) within each label, returned as ``rows -> dense``."""
    n_labels = labels.max() + 1
    mean = np.zeros((n_labels, X.shape[1]))
    inv_sd = np.zeros((n_labels, X.shape[1]))
    step = max(1, 2**23 // X.shape[1])  # rows per ~64 MB float64 chunk
    for g in range(n_labels):
        rows = np.flatnonzero(labels == g)
        n = len(rows)
        total, total_sq = np.zeros(X.shape[1]), np.zeros(X.shape[1])
        for a in range(0, n, step):  # sums over chunks: no copy of the whole group
            C = _dense(X[rows[a : a + step]])
            total += C.sum(axis=0)
            C *= C
            total_sq += C.sum(axis=0)
        mean[g] = total / n
        var = (total_sq / n - mean[g] ** 2) * n / max(n - 1, 1)
        sd = np.sqrt(np.maximum(var, 0))
        inv_sd[g] = np.divide(1, sd, out=np.zeros_like(sd), where=sd > 0)

    def scale(rows):
        Z, lab = _dense(X[rows]), labels[rows]
        for g in np.unique(lab):  # in place: no other cells x features copy
            sel = slice(None) if (lab == g).all() else lab == g
            Z[sel] -= mean[g]
            Z[sel] *= inv_sd[g]
        return np.minimum(Z, SCALE_MAX, out=Z)

    return scale


def _dense(A) -> np.ndarray:
    """``A`` as a float64 dense array; a copy unless it already is one (the
    callers pass fresh slices). Sparse input is upcast before densifying, so
    there is no dense float32 intermediate."""
    if issparse(A):
        return A.astype(np.float64).toarray()
    return np.asarray(A, dtype=np.float64)


def _pca_loadings(Z, n):
    """``RunPCA`` (``EigenGramPCA``): top ``n`` eigenvectors of ``Z.T @ Z``,
    without centring (Z is the scaled data). Lanczos (ARPACK) as Seurat
    (Spectra) unless ``2 n + 1 >= p``: then the full eigendecomposition.

    As Seurat's ``EigenGramPCA`` (``src/pca.cpp``), the Gram matrix is formed
    and the Lanczos products are with it; both go through scipy's BLAS
    (``syrk``, ``symv``): numpy may have no BLAS (Pyodide), where
    ``Z.T @ Z`` took ~99% of rpca."""
    p = Z.shape[1]
    syrk, symv = get_blas_funcs(("syrk", "symv"), (Z,))
    G = syrk(1.0, Z.T)  # upper triangle of Z.T @ Z; Z.T is F-ordered: no copy
    if 2 * n + 1 >= p:  # small p: the full symmetric matrix, as before
        il = np.tril_indices_from(G, -1)
        G[il] = G.T[il]
        vecs = eigh(G, subset_by_index=(p - n, p - 1))[1]
    else:
        matvec = lambda v: symv(1.0, G, np.ravel(v))  # noqa: E731
        op = LinearOperator((p, p), matvec=matvec, dtype=G.dtype)
        v0 = np.random.default_rng(0).standard_normal(p)  # deterministic start
        vals, vecs = eigsh(op, k=n, v0=v0)
        vecs = vecs[:, np.argsort(vals)]
    return vecs[:, ::-1]


def _project(Z, L):
    """``Z @ L`` through scipy's BLAS ``gemm`` (numpy may have none), as
    ``(L.T @ Z.T).T`` so that ``Z`` is read in place (Z.T is F-ordered)."""
    gemm = get_blas_funcs("gemm", (Z, L))
    return gemm(1.0, L, Z.T, trans_a=1).T


def _cross_operator(A, B):
    """``A @ B.T`` as a LinearOperator, never formed; its products go through
    scipy's BLAS (`_dot`): numpy may have none (Pyodide)."""
    mv = lambda v: _dot(A, _dot(B, v, trans=True))  # noqa: E731
    rmv = lambda u: _dot(B, _dot(A, u, trans=True))  # noqa: E731
    return LinearOperator(
        (A.shape[0], B.shape[0]),
        dtype=np.result_type(A, B),
        matvec=mv,
        rmatvec=rmv,
        matmat=mv,
        rmatmat=rmv,
    )


def _standardize_rows(Z, inplace=False, chunk=2048):
    """``Standardize``: z-score each cell across features (sd with n - 1).
    ``inplace`` overwrites ``Z``. Done in row chunks so that the temporaries
    of ``std`` stay small; the result is the same as on the whole matrix."""
    if not inplace:
        Z = Z.copy()
    for a in range(0, len(Z), chunk):
        part = Z[a : a + chunk]
        part -= part.mean(axis=1, keepdims=True)
        part /= part.std(axis=1, ddof=1, keepdims=True)
    return Z


def _unit_sd(E):
    return E / E.std(axis=0, ddof=1, keepdims=True)


def _l2_rows(E):
    """``L2Norm``: unit-length rows, zero rows stay zero."""
    norm = np.linalg.norm(E, axis=1, keepdims=True)
    return np.divide(E, norm, out=np.zeros_like(E), where=norm > 0)


def _knn(data, query, k):
    """Exact Euclidean k nearest neighbors of ``query`` rows among ``data``
    rows (a point is its own first neighbor), as ``(distances, indices)``."""
    from sklearn.neighbors import NearestNeighbors

    return NearestNeighbors(n_neighbors=k).fit(data).kneighbors(query)


def _anchor_pairs(nnab, nnba, k_anchor):
    """``FindAnchorPairs``: mutual ``k_anchor`` nearest neighbors, in
    Seurat's order (by cell 1, then by the rank of cell 1 among cell 2's
    neighbors)."""
    k = min(k_anchor, nnab.shape[1], nnba.shape[1])
    c1 = np.repeat(np.arange(len(nnab)), k)
    pos = np.tile(np.arange(k), len(nnab))
    c2 = nnab[:, :k].ravel()
    match = nnba[c2, :k] == c1[:, None]
    mutual = match.any(axis=1)
    c1, c2, pos, rank = c1[mutual], c2[mutual], pos[mutual], match[mutual].argmax(1)
    order = np.lexsort((pos, rank, c1))
    return c1[order], c2[order]


def _score_anchors(c1, c2, nnaa, nnab, nnba, nnbb, k_score):
    """``ScoreAnchors`` (``CountAnchorSharedNeighbors``): shared neighbors
    of the two anchor cells among their ``k_score`` neighbors in both
    batches, rescaled between the 1% and 90% quantiles and clipped to [0, 1]."""
    n1 = len(nnaa)
    a = np.hstack([nnaa[c1, :k_score], nnab[c1, :k_score] + n1])
    b = np.hstack([nnba[c2, :k_score], nnbb[c2, :k_score] + n1])
    # a k-NN row holds distinct cells: the shared ones are the repeats of the
    # sorted rows of a and b side by side (no np.unique/np.isin over all)
    C = np.sort(np.hstack([a, b]), axis=1)
    shared = (C[:, 1:] == C[:, :-1]).sum(axis=1).astype(float)
    lo, hi = np.quantile(shared, [0.01, 0.9])
    return np.clip((shared - lo) / (hi - lo), 0, 1)


def _top_dim_features(loadings, dims, max_features, features_per_dim=100):
    """``TopDimFeatures`` with ``Top(balanced = TRUE)``: the most positive and
    most negative features of each dimension, as many per dimension as keeps
    the union under ``max_features``."""
    max_features = max(2 * dims, max_features)
    desc = np.argsort(-loadings, axis=0, kind="stable").T
    by_abs = np.argsort(np.abs(loadings), axis=0, kind="stable")[::-1].T

    def top(y):
        if y == 1:  # Top() is not balanced for one feature
            return by_abs[:, 0]
        num = round(y / 2)  # R rounds half to even, as Python
        out = []
        for d in desc:  # one dimension
            pos, neg = d[:num], d[::-1][:num]
            out += [pos, neg[:-1] if pos[-1] == neg[-1] else neg]
        return np.concatenate(out)

    counts = [len(np.unique(top(y))) for y in range(1, features_per_dim + 1)]
    under = [c for c in counts if c < max_features]
    return np.unique(top(int(np.argmax(under)) + 1))


# --------------------------------------------------------------------------
# correction (IntegrateEmbeddings)
# --------------------------------------------------------------------------
def _hclust_complete_merge(D):
    """``hclust(as.dist(D))$merge`` (complete linkage), R's conventions:
    negative entries are 1-based observations, positive ones earlier rows."""
    n = len(D)
    D = np.array(D, dtype=float)
    np.fill_diagonal(D, np.inf)
    active, label = list(range(n)), [-(i + 1) for i in range(n)]
    merge = np.zeros((n - 1, 2), int)
    for step in range(n - 1):
        pairs = [(i, j) for i in active for j in active if j > i]
        i, j = min(pairs, key=lambda p: D[p])  # first minimum, as R's hclust
        row = [label[i], label[j]]
        if row[0] > 0 and row[1] < 0:
            row.reverse()
        elif row[0] > 0 and row[1] > 0:
            row.sort()
        merge[step] = row
        D[i, :] = D[:, i] = np.maximum(D[i], D[j])
        D[i, i] = np.inf
        active.remove(j)
        label[i] = step + 1
    return merge


def _run_integration(
    E, cells, anchors, ref_batches, query_batches, k_weight, sd_weight
):
    """``RunIntegration`` on the embedding ``E``, in place: correct the query
    cells by the weighted anchor vectors (``FindIntegrationMatrix``,
    ``FindWeights``, ``FindWeightsC``, ``IntegrateDataC``). Returns the
    ``k_weight`` used: lowered to the number of anchor cells if fewer."""
    a1, a2, score, d1, d2 = anchors
    use = np.isin(d1, ref_batches) & np.isin(d2, query_batches)
    a1, a2, score = a1[use], a2[use], score[use]
    if len(a1) == 0:
        raise ValueError("No anchors between the batches to merge: cannot correct")
    query = np.concatenate([cells[b] for b in query_batches])
    M = E[a2] - E[a1]  # integration matrix: one row per anchor
    unique, first, inverse = np.unique(a2, return_index=True, return_inverse=True)
    by_first = np.argsort(first)  # anchor cells in order of first appearance
    anchor_cells = unique[by_first]
    owner = np.argsort(by_first)[inverse.ravel()]  # anchor -> its anchor cell
    # the weights come from k anchor cells: lower k to the ones there are
    k = min(k_weight, len(anchor_cells))
    if len(anchor_cells) < 2:  # the farthest of k gets weight 0: one has none to give
        raise ValueError(
            "Fewer than 2 anchor cells between the batches to merge: cannot "
            "correct; increase k_anchor"
        )
    dist, nbr = _knn(E[anchor_cells], E[query], k)
    sim = 1 - dist / dist[:, -1:]
    # the anchors (rows of M) of each anchor cell, in table order
    rows = np.argsort(owner, kind="stable")
    n_rows = np.bincount(owner, minlength=len(anchor_cells))
    start = np.cumsum(n_rows) - n_rows
    # each cell takes the anchors of its nearest anchor cells, k in all
    count = n_rows[nbr]
    take = np.clip(k - (np.cumsum(count, axis=1) - count), 0, count).ravel()
    q = np.repeat(np.repeat(np.arange(len(query)), k), take)
    offset = np.arange(take.sum()) - np.repeat(np.cumsum(take) - take, take)
    anchor = rows[np.repeat(start[nbr.ravel()], take) + offset]
    w = 1 - np.exp(-np.repeat(sim.ravel(), take) * score[anchor] / (2 / sd_weight) ** 2)
    W = csr_matrix((w, (q, anchor)), shape=(len(query), len(a1)))
    W = csr_matrix(W.multiply(1 / np.asarray(W.sum(axis=1))))
    E[query] -= W @ M
    return k
