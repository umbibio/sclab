import numpy as np
from anndata import AnnData

from ..._citations import cites
from ...preprocess._scanpy_port import resolve_backend


@cites("scanpy", "umap", "umap-learn")
def umap(
    adata: AnnData,
    *,
    n_components: int = 2,
    min_dist: float = 0.5,
    spread: float = 1.0,
    init: str = "spectral",
    n_epochs: int | None = None,
    zero_center: bool = False,
    random_state: int = 0,
    backend: str = "auto",
    key_added: str | None = None,
) -> str:
    """UMAP embedding stored as ``adata.obsm[f"X_{n_components}Dumap"]``.

    Runs :func:`scanpy.tl.umap` (or sclab's port of it, see ``backend``) on
    the precomputed neighbor graph (``adata.obsp["connectivities"]``,
    ``adata.uns["neighbors"]``) with scanpy's defaults and moves the result
    from ``adata.obsm["X_umap"]`` to the key above, so 2D and 3D embeddings
    can coexist.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix with a neighbor graph. Modified in-place.
    n_components : int, optional
        Number of dimensions. Default is 2.
    min_dist : float, optional
        Minimum distance between embedded points (scanpy's default). Default
        is 0.5.
    spread : float, optional
        Scale of the embedded points; with ``min_dist``, how clumped they
        are. Default is 1.0.
    init : {"spectral", "random", "pca"}, optional
        Initial layout: the graph's spectral embedding, uniform random, or a
        PCA of the representation the graph was built on. Default is
        ``"spectral"``.
    n_epochs : int, optional
        Optimization epochs. Default None: 500 up to 10,000 cells, else 200.
    zero_center : bool, optional
        If True, subtract the mean so the embedding is centered at the origin.
        Default is False.
    random_state : int, optional
        Seed of the layout. Default is 0.
    backend : {"auto", "native", "scanpy"}, optional
        ``"scanpy"`` runs :func:`scanpy.tl.umap` (umap-learn), ``"native"``
        sclab's numpy/scipy port of it (umap-learn's
        ``simplicial_set_embedding``: the same spectral initialization, edge
        sampling schedule and gradients, but each epoch's SGD updates are
        applied as one vectorized step, so the layout differs from
        umap-learn's in detail; see :mod:`sclab.tools.embedding._umap_port`),
        ``"auto"`` (default) native.
    key_added : str, optional
        The ``adata.obsm`` key to store the embedding under instead, e.g.
        ``"X_2Dumap_tight"``; an embedding at ``X_{n_components}Dumap`` is then
        left as it is. Default None: ``X_{n_components}Dumap``.

    Returns
    -------
    str
        The ``adata.obsm`` key of the embedding.

    References
    ----------
    Wolf et al. (2018). SCANPY: large-scale single-cell gene expression
    data analysis. *Genome Biology*, 19, 15.
    https://doi.org/10.1186/s13059-017-1382-0

    McInnes et al. (2018). UMAP: Uniform Manifold Approximation and
    Projection for Dimension Reduction. *arXiv*, 1802.03426.
    https://doi.org/10.48550/arXiv.1802.03426

    McInnes et al. (2018). UMAP: Uniform Manifold Approximation and
    Projection. *Journal of Open Source Software*, 3, 861.
    https://doi.org/10.21105/joss.00861
    """
    if resolve_backend(backend) == "scanpy":
        import scanpy as sc

        umap_fn = sc.tl.umap
    else:
        from ._umap_port import umap as umap_fn

    umap_fn(
        adata,
        n_components=n_components,
        min_dist=min_dist,
        spread=spread,
        maxiter=n_epochs,
        init_pos=init,
        random_state=random_state,
    )
    X = adata.obsm.pop("X_umap")
    if zero_center:
        X = X - X.mean(axis=0, keepdims=True)

    key = key_added or f"X_{n_components}Dumap"
    adata.obsm[key] = X
    return key


@cites("umap", "umap-learn")
def umap_layout(
    graph,
    *,
    data=None,
    n_components: int = 2,
    min_dist: float = 0.5,
    spread: float = 1.0,
    init: str = "spectral",
    n_epochs: int | None = None,
    random_state: int = 0,
    metric: str = "euclidean",
) -> np.ndarray:
    """UMAP layout of a neighbor graph, without an AnnData: the layout the
    UMAP step (:func:`umap`, ``backend="native"``) computes, nothing written.

    With the same graph, ``data``, ``metric`` and parameters, the array is
    the one :func:`umap` stores (before ``zero_center``), to the bit.

    Parameters
    ----------
    graph : sparse matrix
        The neighbor graph's connectivities (cells x cells), e.g.
        ``adata.obsp["connectivities"]``.
    data : array or sparse matrix, optional
        The representation the graph was built on (cells x features), e.g.
        ``adata.obsm["X_pca"]`` (cut to the dims the neighbors used). Needed
        by ``init="pca"``, and by ``init="spectral"`` when the graph has more
        than ``2 * n_components`` connected components (to place them).
    n_components, min_dist, spread, init, n_epochs, random_state
        As in :func:`umap`.
    metric : str, optional
        The metric the graph was built with (``adata.uns["neighbors"]
        ["params"]["metric"]``); only used to place disconnected components.
        Default is ``"euclidean"``.

    Returns
    -------
    numpy.ndarray
        The layout, cells x ``n_components``, float32.

    Examples
    --------
    Layouts for several ``min_dist`` on the graph the Neighbors step built
    (on the first 10 PCs), nothing stored in ``adata``:

    >>> from sclab.tools.embedding import umap_layout
    >>> graph, data = adata.obsp["connectivities"], adata.obsm["X_pca"][:, :10]
    >>> layouts = [umap_layout(graph, data=data, min_dist=d) for d in (0.1, 0.5)]
    """
    from sklearn.utils import check_random_state

    from . import _umap_port as port

    if init not in port.INITS:
        raise ValueError(f"init must be one of {port.INITS}, got {init!r}")
    if init == "pca" and data is None:
        raise ValueError("init='pca' needs data")
    a, b = port.find_ab_params(spread, min_dist)
    return port.simplicial_set_embedding(
        data=data,
        graph=graph.tocoo(copy=True),
        n_components=n_components,
        initial_alpha=1.0,
        a=a,
        b=b,
        gamma=1.0,
        negative_sample_rate=5,
        n_epochs=n_epochs,
        init=init,
        random_state=check_random_state(random_state),
        metric=metric,
    )
