"""Reference PCA projection: every cell projected onto the principal
components of one or more reference batches."""

import numpy as np
from anndata import AnnData
from numpy.typing import NDArray
from scipy.sparse import issparse

from ._cca import _l2_rows
from ._cca_integrate import _features


def rpca(
    adata: AnnData,
    key: str,
    *,
    basis: str = "X",
    adjusted_basis: str | None = None,
    reference_batch: str | list[str] | None = None,
    mask_var: str | None = None,
    n_components: int = 30,
    min_variance_ratio: float = 0.0005,
    svd_solver: str = "arpack",
    normalize: bool = True,
    random_state: int | None = 0,
) -> None:
    """Reference PCA projection: project all cells onto a reference batch's PCs.

    For each reference batch, a PCA is fitted on the reference cells only
    (centered on their mean) and every cell, of every batch, is projected onto
    its components: ``(x - mean_ref) @ PCs.T``, so the reference cells get
    their own PCA scores. Components explaining no more than
    ``min_variance_ratio`` of the reference's variance are dropped.

    This is not Seurat's reciprocal PCA (``seurat_integrate(method="rpca")``):
    Seurat projects each batch onto the other's PCs only to find anchors
    (mutual nearest neighbors), then corrects a joint embedding with them.
    Here the projection itself is the result: nothing is corrected, the
    batches are only put in the coordinates of the reference, so differences
    between batches along the reference's PCs remain. For batch integration
    use :func:`seurat_integrate`, :func:`mcca_integrate` or
    :func:`procrustes_integrate`.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix. Modified in-place.
    key : str
        Column in ``adata.obs`` with the batch of each cell.
    basis : str, optional
        Input features: ``"X"``, a layer, or an ``obsm`` key. Default ``"X"``.
    adjusted_basis : str or None, optional
        Prefix of the output keys. Default ``f"{basis}_rpca"``.
    reference_batch : str, list of str or None, optional
        Batch(es) to fit a PCA on, one projection each. Default None: every
        batch.
    mask_var : str or None, optional
        Boolean ``adata.var`` column with the genes to use (``"X"`` or a layer
        only). None: all genes.
    n_components : int, optional
        Number of PCs; must be smaller than every reference batch's number of
        cells and the number of features. Default 30.
    min_variance_ratio : float, optional
        Drop the PCs that explain no more than this fraction of the variance.
    svd_solver : str, optional
        Solver of :class:`sklearn.decomposition.PCA`. Default ``"arpack"``.
    normalize : bool, optional
        L2-normalize each cell's coordinates (all-zero rows stay zero).
    random_state : int or None, optional
        Seed of the PCA solver. Default 0.

    Returns
    -------
    None
        For each reference ``ref``: the projection in
        ``adata.obsm[f"{adjusted_basis}_{ref}"]``; the PCs in
        ``adata.varm[f"{adjusted_basis}_{ref}_PCs"]`` (zeros outside
        ``mask_var``; for an ``obsm`` basis, in
        ``adata.uns[adjusted_basis][ref]["PCs"]`` instead); and
        ``n_components``, ``explained_variance_ratio`` and
        ``explained_variance`` in ``adata.uns[adjusted_basis][ref]``. Entries
        of other references from earlier calls are kept.
    """
    if adjusted_basis is None:
        adjusted_basis = basis + "_rpca"

    X = _features(adata, basis, mask_var)
    on_genes = basis not in adata.obsm
    groups = adata.obs.groupby(key, observed=True).indices
    if reference_batch is None:
        reference_batch = list(groups)
    elif isinstance(reference_batch, str):
        reference_batch = [reference_batch]
    if missing := [r for r in reference_batch if r not in groups]:
        raise ValueError(f"Reference batch(es) {missing} not in {key!r}")
    for gr in reference_batch:
        if n_components >= min(len(groups[gr]), X.shape[1]):
            raise ValueError(
                f"n_components={n_components} must be smaller than the number of "
                f"cells of reference batch {gr!r} ({len(groups[gr])}) and of "
                f"features ({X.shape[1]})"
            )

    uns = dict(adata.uns.get(adjusted_basis, {}))
    for gr in reference_batch:
        X_pca, components, ratio, variance = pca_projection(
            X,
            X[groups[gr]],
            n_components=n_components,
            min_variance_ratio=min_variance_ratio,
            svd_solver=svd_solver,
            normalize=normalize,
            random_state=random_state,
        )
        adata.obsm[f"{adjusted_basis}_{gr}"] = X_pca
        info = {
            "n_components": X_pca.shape[1],
            "explained_variance_ratio": ratio,
            "explained_variance": variance,
        }
        if on_genes:
            pcs = np.zeros((adata.n_vars, X_pca.shape[1]))
            genes = adata.var[mask_var].to_numpy(bool) if mask_var else slice(None)
            pcs[genes] = components.T
            adata.varm[f"{adjusted_basis}_{gr}_PCs"] = pcs
        else:  # the features are embedding dimensions, not genes
            info["PCs"] = components.T
        uns[str(gr)] = info
    adata.uns[adjusted_basis] = uns


def pca_projection(
    X: NDArray,
    X_reference: NDArray,
    n_components: int = 30,
    min_variance_ratio: float = 0.0005,
    svd_solver: str = "arpack",
    normalize: bool = False,
    random_state: int | None = 0,
) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """PCA of ``X_reference``, and ``X`` projected onto it (centered on the
    reference mean). Dense or sparse input; sparse is not densified.

    Returns the projection, the components kept (``(k, n_features)``), and
    their explained variance ratio and explained variance."""
    from sklearn.decomposition import PCA

    pca = PCA(n_components, svd_solver=svd_solver, random_state=random_state)
    pca.fit(X_reference)
    keep = pca.explained_variance_ratio_ > min_variance_ratio
    components = pca.components_[keep]

    if issparse(X):  # centered implicitly, not densified
        X_pca = np.asarray(X @ components.T) - pca.mean_ @ components.T
    else:  # exact zeros for cells at the reference mean
        X_pca = (np.asarray(X) - pca.mean_) @ components.T
    if normalize:
        X_pca = _l2_rows(X_pca)

    return (
        X_pca,
        components,
        pca.explained_variance_ratio_[keep],
        pca.explained_variance_[keep],
    )
