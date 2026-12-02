import inspect
import threading
import time
from contextlib import contextmanager
from importlib.util import find_spec
from typing import Any

import numpy as np
import pandas as pd
from anndata import AnnData
from numpy import ndarray

from sclab._citations import cites
from sclab._compat import require
from sclab.utils import check_raw_counts


def scrublet_is_available() -> bool:
    return find_spec("scrublet") is not None


_annoy_lock = threading.Lock()


@contextmanager
def _single_threaded_annoy():
    """Make scrublet build its annoy index on one thread.

    annoy (>= 1.17) builds its trees on all CPUs by default, and scrublet
    cannot change that: even with the seed scrublet sets, the approximate
    neighbors, hence the doublet scores, then vary from run to run. One thread
    is reproducible. ``annoy.AnnoyIndex`` is swapped only during the call,
    under a lock (scrublet imports it when it builds the index).
    """
    if find_spec("annoy") is None:  # scrublet then uses exact neighbors
        yield
        return
    import annoy

    class AnnoyIndex(annoy.AnnoyIndex):
        def build(self, n_trees, n_jobs=-1):
            return super().build(n_trees, n_jobs=1)

    with _annoy_lock:
        original, annoy.AnnoyIndex = annoy.AnnoyIndex, AnnoyIndex
        try:
            yield
        finally:
            annoy.AnnoyIndex = original


# z-score + PCA arguments that _scrub_doublets reproduces without dense copies
_SPARSE_PCA_ARGS = dict(
    log_transform=False, mean_center=True, normalize_variance=True, svd_solver="arpack"
)


def _scrub_doublets(scrub, **kwargs):
    """``scrub.scrub_doublets(**kwargs)``, without its dense z-scored copies.

    Ports ``Scrublet.scrub_doublets`` (scrublet 0.2.3, ``scrublet/scrublet.py``)
    from Scrublet (Wolock, Lopez & Klein 2019, "Scrublet: computational
    identification of cell doublets in single-cell transcriptomic data", Cell
    Systems 8(4):281-291.e9, doi:10.1016/j.cels.2018.11.005;
    https://github.com/swolock/scrublet, MIT License, Copyright (c) 2018
    Samuel Wolock). Every step calls scrublet's own functions, except
    ``pipeline_zscore`` + ``pipeline_pca`` (``scrublet/helper_functions.py``),
    which make dense float64 copies of the observed and simulated cells
    (~3 GB at 38k cells; sklearn's PCA copies the observed ones again).
    Here the genes are only divided by their stdev (sparse) and sklearn's PCA
    (arpack) centers them implicitly: the same PCA up to rounding (mean and
    population stdev of the observed cells, as ``pipeline_zscore``; same arpack
    start vector and sign convention). Other arguments (log transform, no
    centering or scaling, another solver) run ``scrub_doublets`` unchanged.
    """
    from scrublet.helper_functions import (
        pipeline_apply_gene_filter,
        pipeline_get_gene_filter,
        pipeline_normalize,
        print_optional,
        sparse_var,
    )
    from sklearn.decomposition import PCA

    try:
        bound = inspect.signature(scrub.scrub_doublets).bind(**kwargs)
    except TypeError:  # let scrublet raise its own error
        return scrub.scrub_doublets(**kwargs)
    bound.apply_defaults()
    a = bound.arguments
    if any(a.get(k) != v for k, v in _SPARSE_PCA_ARGS.items()):
        return scrub.scrub_doublets(**kwargs)
    verbose = a["verbose"]

    # from Scrublet.scrub_doublets
    t0 = time.time()
    scrub._E_sim = None
    scrub._E_obs_norm = None
    scrub._E_sim_norm = None
    scrub._gene_filter = np.arange(scrub._E_obs.shape[1])

    print_optional("Preprocessing...", verbose)
    pipeline_normalize(scrub)
    pipeline_get_gene_filter(
        scrub,
        min_counts=a["min_counts"],
        min_cells=a["min_cells"],
        min_gene_variability_pctl=a["min_gene_variability_pctl"],
    )
    pipeline_apply_gene_filter(scrub)

    print_optional("Simulating doublets...", verbose)
    scrub.simulate_doublets(
        sim_doublet_ratio=scrub.sim_doublet_ratio,
        synthetic_doublet_umi_subsampling=a["synthetic_doublet_umi_subsampling"],
    )
    pipeline_normalize(scrub, postnorm_total=1e6)

    # replaces pipeline_zscore + pipeline_pca
    print_optional("Embedding transcriptomes using PCA...", verbose)
    inv_stdev = 1 / np.sqrt(sparse_var(scrub._E_obs_norm))
    for name in ("_E_obs_norm", "_E_sim_norm"):  # scaled in place: no copies
        E = getattr(scrub, name).tocsc()  # (scrublet's are csc already)
        E.data *= np.repeat(inv_stdev, np.diff(E.indptr))
        setattr(scrub, name, E)
    X_obs, X_sim = scrub._E_obs_norm, scrub._E_sim_norm
    pca = PCA(
        n_components=a["n_prin_comps"],
        random_state=scrub.random_state,
        svd_solver="arpack",
    ).fit(X_obs)
    scrub.set_manifold(pca.transform(X_obs), pca.transform(X_sim))

    print_optional("Calculating doublet scores...", verbose)
    scrub.calculate_doublet_scores(
        use_approx_neighbors=a["use_approx_neighbors"],
        distance_metric=a["distance_metric"],
        get_doublet_neighbor_parents=a["get_doublet_neighbor_parents"],
    )
    scrub.call_doublets(verbose=verbose)

    print_optional(f"Elapsed time: {time.time() - t0:.1f} seconds", verbose)
    return scrub.doublet_scores_obs_, scrub.predicted_doublets_


@cites("scrublet")
def scrublet(
    adata: AnnData,
    layer: str = "X",
    key_added: str = "scrublet",
    check_counts: bool = True,
    total_counts: ndarray | None = None,
    sim_doublet_ratio: float = 2.0,
    n_neighbors: int = None,
    expected_doublet_rate: float = 0.1,
    stdev_doublet_rate: float = 0.02,
    random_state: int = 0,
    scrub_doublets_kwargs: dict[str, Any] = dict(  # noqa: B006
        synthetic_doublet_umi_subsampling=1.0,
        use_approx_neighbors=True,
        distance_metric="euclidean",
        get_doublet_neighbor_parents=False,
        min_counts=3,
        min_cells=3,
        min_gene_variability_pctl=85,
        log_transform=False,
        mean_center=True,
        normalize_variance=True,
        n_prin_comps=30,
        svd_solver="arpack",
        verbose=True,
    ),
):
    """Detect doublet cells using Scrublet.

    Simulates synthetic doublets from the observed count matrix and uses
    a k-NN classifier to assign each cell a doublet score. Cells are then
    labeled as ``"singlet"`` or ``"doublet"``.

    Requires ``scrublet`` to be installed (``pip install scrublet``).
    Without ``annoy`` (e.g. under Pyodide, where scrublet is installed with
    ``micropip.install('scrublet', deps=False)``) the neighbors are exact
    (``use_approx_neighbors=False``) instead of approximate; scrublet's
    umap-learn and numba dependencies are not used here.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix. Modified in-place.
    layer : str, optional
        Layer to use as the count matrix. Use ``"X"`` for ``adata.X``.
        Default is ``"X"``.
    key_added : str, optional
        Prefix for the columns added to ``adata.obs``. Results are stored
        as ``{key_added}_score`` and ``{key_added}_label``. Default is
        ``"scrublet"``.
    check_counts : bool, optional
        If True, raise ``ValueError`` when the selected matrix does not
        look like raw counts (non-negative integers). Set to False to
        bypass the check, e.g. for non-integer corrected counts. Default
        is True.
    total_counts : ndarray or None, optional
        Pre-computed per-cell total counts. If None, Scrublet computes
        them internally. Default is None.
    sim_doublet_ratio : float, optional
        Number of synthetic doublets to simulate relative to the number of
        observed cells. Default is 2.0.
    n_neighbors : int or None, optional
        Number of neighbors used to classify doublets. If None, Scrublet
        uses a heuristic based on the number of cells. Default is None.
    expected_doublet_rate : float, optional
        Expected fraction of doublets in the dataset. Default is 0.1.
    stdev_doublet_rate : float, optional
        Uncertainty in the expected doublet rate. Default is 0.02.
    random_state : int, optional
        Random seed for reproducibility. Default is 0. The approximate
        (annoy) neighbor index is built on a single thread so that the
        scores are reproducible.
    scrub_doublets_kwargs : dict, optional
        Additional keyword arguments forwarded to
        :meth:`scrublet.Scrublet.scrub_doublets`.
        With the defaults (z-score, arpack PCA, no log transform) the
        z-scoring and PCA run on the sparse matrix instead of dense copies:
        same results up to rounding, less memory.

    Returns
    -------
    None
        Adds the following columns to ``adata.obs``:

        - ``{key_added}_score`` (float): Doublet score for each cell.
        - ``{key_added}_label`` (Categorical): ``"singlet"`` or
          ``"doublet"``.
    """
    require("scrublet")
    from scrublet import Scrublet  # noqa: E402

    if layer == "X":
        X = adata.X
    else:
        X = adata.layers[layer]

    if check_counts:
        check_raw_counts(
            X,
            name=f"layer '{layer}'",
            hint=(
                "Doublet detection needs raw UMI counts; use layer='counts' "
                "(or check_counts=False for non-integer corrected counts)."
            ),
        )

    scrub = Scrublet(
        counts_matrix=X,
        total_counts=total_counts,
        sim_doublet_ratio=sim_doublet_ratio,
        n_neighbors=n_neighbors,
        expected_doublet_rate=expected_doublet_rate,
        stdev_doublet_rate=stdev_doublet_rate,
        random_state=random_state,
    )

    kwargs = dict(scrub_doublets_kwargs)
    if find_spec("annoy") is None:  # e.g. Pyodide; scrublet would print a warning
        kwargs["use_approx_neighbors"] = False  # exact: sklearn NearestNeighbors
    with _single_threaded_annoy():
        _scores, labels = _scrub_doublets(scrub, **kwargs)
    if labels is not None:
        _labels = list(map(lambda v: "doublet" if v else "singlet", labels))
        _labels = pd.Categorical(_labels, ["singlet", "doublet"])
        adata.obs[f"{key_added}_label"] = _labels
    else:
        adata.obs[f"{key_added}_label"] = "singlet"

    adata.obs[f"{key_added}_score"] = _scores
