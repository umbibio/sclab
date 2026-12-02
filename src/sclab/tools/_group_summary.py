import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse


def _dense(m) -> np.ndarray:
    return m.toarray() if sparse.issparse(m) else np.asarray(m)


def group_summary(
    adata: AnnData, genes, groupby: str, layer: str | None = None
) -> pd.DataFrame:
    """Mean expression and fraction of expressing cells per group and gene.

    The numbers behind a dot plot. Only the columns of ``genes`` are read, so
    a sparse matrix stays sparse.

    Parameters
    ----------
    adata : AnnData
        The data.
    genes : str or sequence of str
        Gene names (``adata.var_names``), in the order of the output.
    groupby : str
        The ``adata.obs`` column defining the groups. Cells with a missing
        value are left out.
    layer : str or None, optional
        The layer to summarize; None or ``"X"``: ``adata.X``. Default is None.

    Returns
    -------
    pandas.DataFrame
        Long format, one row per group and gene (groups in category order,
        only groups with cells; genes in the given order), with columns:

        - ``group`` — the group (categorical, as ``adata.obs[groupby]``).
        - ``gene`` — the gene name.
        - ``n_cells`` — number of cells in the group.
        - ``mean`` — mean value of the gene in the group's cells.
        - ``fraction`` — fraction of the group's cells with a nonzero value.

    Raises
    ------
    KeyError
        If ``groupby`` is not an obs column, ``layer`` is not a layer, or a
        gene is not in ``adata.var_names``.

    Examples
    --------
    >>> df = sclab.tools.group_summary(adata, ["CD3E", "MS4A1"], "leiden")
    >>> df.pivot(index="group", columns="gene", values="fraction")
    """
    genes = [genes] if isinstance(genes, str) else list(genes)
    idx = adata.var_names.get_indexer(genes)
    if missing := [g for g, i in zip(genes, idx) if i < 0]:
        raise KeyError(f"Genes not in adata.var_names: {missing}")
    X = adata.X if layer in (None, "X") else adata.layers[layer]
    X = sparse.csr_matrix(X[:, idx]) if sparse.issparse(X) else np.asarray(X[:, idx])

    groups = pd.Categorical(adata.obs[groupby])
    codes = groups.codes
    used = np.unique(codes[codes >= 0])
    cells = np.flatnonzero(codes >= 0)
    # group-by-cell indicator: sums per group in one sparse product
    G = sparse.csr_matrix(
        (np.ones(len(cells)), (np.searchsorted(used, codes[cells]), cells)),
        shape=(len(used), adata.n_obs),
    )
    n_cells = np.asarray(G.sum(axis=1)).ravel()
    sums = _dense(G @ X.astype(np.float64))
    nonzero = _dense(G @ (X != 0).astype(np.float64))

    return pd.DataFrame(
        {
            "group": pd.Categorical.from_codes(
                np.repeat(used, len(genes)), groups.categories
            ),
            "gene": np.tile(genes, len(used)),
            "n_cells": np.repeat(n_cells.astype(int), len(genes)),
            "mean": (sums / n_cells[:, None]).ravel(),
            "fraction": (nonzero / n_cells[:, None]).ravel(),
        }
    )
