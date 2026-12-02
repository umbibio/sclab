import numpy as np
import pandas as pd
from anndata import AnnData

from ._subset import subset_obs


def _stratified_counts(sizes: np.ndarray, n: int) -> np.ndarray:
    """Cells to keep per group: proportional to ``sizes``, summing to ``n``
    (largest-remainder rounding), at least 1 per group when ``n >= len(sizes)``."""
    quota = n * sizes / sizes.sum()
    counts = np.floor(quota).astype(int)
    # stable sort: ties go to the earlier group
    order = np.argsort(-(quota - counts), kind="stable")
    counts[order[: n - counts.sum()]] += 1
    if n >= len(sizes):
        for g in np.flatnonzero(counts == 0):
            counts[np.argmax(counts)] -= 1  # the largest group has more than 1
            counts[g] = 1
    return counts


def subsample_obs(
    adata: AnnData,
    n: int,
    groupby: str | None = None,
    random_state: int = 0,
    copy: bool = False,
) -> AnnData | None:
    """Keep ``n`` randomly chosen observations (cells).

    Without ``groupby`` the cells are drawn uniformly at random. With it, the
    draw is stratified: each group of the ``obs`` column keeps cells in
    proportion to its size, with largest-remainder rounding so that exactly
    ``n`` cells are kept, and every non-empty group keeps at least one cell
    when ``n`` is at least the number of groups. Missing values form a group of
    their own.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix. Modified in-place unless ``copy``.
    n : int
        Number of cells to keep. If ``n >= adata.n_obs`` nothing is removed.
    groupby : str or None, optional
        ``obs`` column to stratify by. Default is None (uniform sampling).
    random_state : int, optional
        Seed of the random draw: the same seed gives the same cells.
        Default is 0.
    copy : bool, optional
        Return a subsampled copy instead of modifying ``adata``.
        Default is False.

    Returns
    -------
    AnnData or None
        The subsampled copy if ``copy`` is True, else None.

    Notes
    -----
    The kept cells stay in their original order.

    Examples
    --------
    >>> import anndata
    >>> import numpy as np
    >>> adata = anndata.AnnData(np.ones((10, 2), dtype="float32"))
    >>> subsample_obs(adata, 4)
    >>> adata.n_obs
    4
    """
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    if groupby is not None and groupby not in adata.obs:
        raise KeyError(f"{groupby!r} is not a column of adata.obs")

    if copy:
        adata = adata.copy()

    if n < adata.n_obs:
        rng = np.random.default_rng(random_state)
        if groupby is None:
            keep = rng.choice(adata.n_obs, n, replace=False)
        else:
            codes, _ = pd.factorize(adata.obs[groupby], use_na_sentinel=False)
            members = [np.flatnonzero(codes == g) for g in range(codes.max() + 1)]
            counts = _stratified_counts(np.array([len(m) for m in members]), n)
            keep = np.concatenate(
                [rng.choice(m, c, replace=False) for m, c in zip(members, counts)]
            )
        subset_obs(adata, np.sort(keep))

    return adata if copy else None
