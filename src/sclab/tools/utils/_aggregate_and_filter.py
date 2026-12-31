import random

import numpy as np
import pandas as pd
from anndata import AnnData
from numpy import ndarray
from scipy.sparse import csr_matrix, issparse


# code inspired from
# https://www.sc-best-practices.org/conditions/differential_gene_expression.html
def aggregate_and_filter(
    adata: AnnData,
    group_key: str = "batch",
    cell_identity_key: str | None = None,
    layer: str | None = None,
    replicas_per_group: int = 3,
    min_cells_per_group: int = 30,
    bootstrap_sampling: bool = False,
    use_cells: dict[str, list[str]] | None = None,
    make_stats: bool = True,
    make_dummies: bool = True,
    sample_key: str | None = None,
    random_state: int | None = 0,
) -> AnnData:
    """
    Aggregate and filter cells in an AnnData object into cell populations.

    Parameters
    ----------
    adata : AnnData
        AnnData object to aggregate and filter.
    group_key : str, optional
        Key to group cells by. Defaults to 'batch'.
    cell_identity_key : str, optional
        Key to use to identify cell identities. Defaults to None.
    layer : str, optional
        Layer in AnnData object to use for aggregation. Defaults to None.
    replicas_per_group : int, optional
        Number of replicas to create for each group. Defaults to 3.
    min_cells_per_group : int, optional
        Minimum number of cells required for a group to be included. Defaults to 30.
    bootstrap_sampling : bool, optional
        Whether to use bootstrap sampling to create replicas. Defaults to False.
    use_cells : dict[str, list[str]], optional
        If not None, only use the specified cells. Defaults to None.
    make_stats : bool, optional
        Whether to create expression statistics for each group. Defaults to True.
    make_dummies : bool, optional
        Whether to make categorical columns into dummies. Defaults to True.
    sample_key : str, optional
        Column in ``adata.obs`` with the real biological samples. If given,
        each group (and cell identity) is aggregated once per sample found in
        it, and ``replicas_per_group``/``bootstrap_sampling`` are ignored. The
        ``replica`` column then holds the sample label. Cells with a missing
        sample label are left out. Defaults to None (random pseudo-replicas).
    random_state : int, optional
        Seed for the random pseudo-replica assignment. None uses the global
        ``random``/``numpy.random`` state. Defaults to 0.

    Returns
    -------
    AnnData
        AnnData object with aggregated and filtered cells. ``adata`` is not
        modified.
    """
    keys = (group_key, cell_identity_key, sample_key)
    columns = list(dict.fromkeys(k for k in keys if k is not None))
    adata = _prepare_dataset(adata, use_cells, columns, layer)
    layer = None  # the layer is the new AnnData's X

    grouping_keys = [group_key]
    if cell_identity_key is not None:
        grouping_keys.append(cell_identity_key)

    groups_to_drop = _get_groups_to_drop(adata, grouping_keys, min_cells_per_group)

    _prepare_categorical_column(adata, group_key)
    group_dtype = adata.obs[group_key].dtype

    if cell_identity_key is not None:
        _prepare_categorical_column(adata, cell_identity_key)
        cell_identity_dtype = adata.obs[cell_identity_key].dtype

    if make_stats:
        var_dataframe = _create_var_dataframe(
            adata, layer, grouping_keys, groups_to_drop
        )
    else:
        var_dataframe = pd.DataFrame(index=adata.var_names)

    py_rng = random if random_state is None else random.Random(random_state)
    np_rng = np.random if random_state is None else np.random.default_rng(random_state)

    data = {}
    meta = {}
    for group, group_idxs in _groups(adata, grouping_keys).items():
        if not isinstance(group, tuple):
            group = (group,)

        if not _including(group, groups_to_drop):
            continue

        sample_id = "_".join(group)
        match group:
            case (gid, cid):
                group_metadata = {group_key: gid, cell_identity_key: cid}
            case (gid,):
                group_metadata = {group_key: gid}

        adata_group = adata[group_idxs]
        if sample_key is None:
            indices = _get_replica_idxs(
                adata_group, replicas_per_group, bootstrap_sampling, py_rng, np_rng
            )
            replicas = [
                (str(i + 1), f"rep{i + 1}", idx) for i, idx in enumerate(indices)
            ]
        else:
            replicas = [
                (str(s), str(s), idx)
                for s, idx in _groups(adata_group, [sample_key]).items()
            ]
        for replica_number, suffix, rep_idx in replicas:
            replica_size = len(rep_idx)
            replica_sample_id = f"{sample_id}_{suffix}"

            adata_group_replica = adata_group[rep_idx]
            X = _get_layer(adata_group_replica, layer)

            data[replica_sample_id] = np.array(X.sum(axis=0)).flatten()
            meta[replica_sample_id] = {
                **group_metadata,
                "replica": replica_number,
                "replica_size": replica_size,
            }

    data = pd.DataFrame(data).T
    meta = pd.DataFrame(meta).T
    meta["replica"] = meta["replica"].astype("category")
    meta["replica_size"] = meta["replica_size"].astype(int)
    meta[group_key] = meta[group_key].astype(group_dtype)
    if cell_identity_key is not None:
        meta[cell_identity_key] = meta[cell_identity_key].astype(cell_identity_dtype)

    aggr_adata = AnnData(
        data.to_numpy(copy=True),
        obs=meta,
        var=var_dataframe,
    )

    if make_dummies:
        _join_dummies(aggr_adata, group_key)

    return aggr_adata


def _prepare_dataset(
    adata: AnnData,
    use_cells: dict[str, list[str]] | None,
    columns: list[str],
    layer: str | None,
) -> AnnData:
    """A private AnnData of what the aggregation reads, so ``adata`` is never
    written: ``layer`` as X (not copied without ``use_cells``) and the obs
    ``columns`` (copied)."""
    X = _get_layer(adata, layer)
    obs = pd.DataFrame(adata.obs[columns], copy=True)
    if use_cells:
        mask = np.ones(adata.n_obs, dtype=bool)
        for key, value in use_cells.items():
            mask &= adata.obs[key].isin(value).to_numpy()
        X, obs = X[mask], obs[mask].copy()
        for column in columns:  # as subsetting an AnnData does
            if isinstance(obs[column].dtype, pd.CategoricalDtype):
                obs[column] = obs[column].cat.remove_unused_categories()
    if isinstance(X, np.ndarray):  # float sums depend on the memory order
        X = np.ascontiguousarray(X)
    return AnnData(X=X, obs=obs, var=pd.DataFrame(index=adata.var_names))


def _get_groups_to_drop(
    adata: AnnData,
    grouping_keys: str | list[str],
    min_cells_per_group: int,
):
    group_sizes = adata.obs.groupby(grouping_keys, observed=True).size()
    groups_to_drop = group_sizes[group_sizes < min_cells_per_group].index.to_list()

    if len(groups_to_drop) > 0:
        print("Dropping the following groups:")
        print(groups_to_drop)

    groups_to_drop = groups_to_drop + [
        (g,) for g in groups_to_drop if not isinstance(g, tuple)
    ]

    return groups_to_drop


def _prepare_categorical_column(adata: AnnData, column: str) -> None:
    if not isinstance(adata.obs[column].dtype, pd.CategoricalDtype):
        adata.obs[column] = adata.obs[column].astype("category")


def _create_var_dataframe(
    adata: AnnData,
    layer: str | None,
    grouping_keys: list[str],
    groups_to_drop: list[str],
):
    columns = _get_var_dataframe_columns(adata, grouping_keys, groups_to_drop)
    var_dataframe = pd.DataFrame(index=adata.var_names, columns=columns, dtype=float)

    # 1. Get the full matrix (Sparse or Dense) ONCE
    # We pass dense=False to preserve memory efficiency
    X_global = _get_layer(adata, layer, dense=False)

    # 2. Compute Global Statistics (to optimize "Rest" calculations)
    # Instead of subsetting the "Rest" cells (which is huge) every time,
    # we calculate Global - Group = Rest.

    global_tot, global_num = _tot_num(X_global)

    total_cells = X_global.shape[0]

    # "rest" of a (group, identity) pair is the rest within that identity
    identity_stats = {}
    if len(grouping_keys) > 1:
        for cid, idx in _groups(adata, grouping_keys[1:]).items():
            X_id = X_global[adata.obs.index.get_indexer(idx)]
            identity_stats[cid] = (*_tot_num(X_id), X_id.shape[0])

    # 3. Iterate through groups
    for group, idx in _groups(adata, grouping_keys).items():
        if not isinstance(group, tuple):
            group = (group,)

        if not _including(group, groups_to_drop):
            continue

        sample_id = "_".join(group)
        rest_id = f"not{sample_id}"

        # Get integer indices for the current group to slice the raw matrix
        # (idx contains the string index names from adata.obs)
        group_indices = adata.obs.index.get_indexer(idx)
        n_subset = len(group_indices)

        # Slice the group (much smaller/faster than slicing the "rest")
        X_subset = X_global[group_indices]

        # Compute Group Statistics
        subset_tot, subset_num = _tot_num(X_subset)

        # Compute "Rest" Statistics via subtraction
        if identity_stats:
            ref_tot, ref_num, ref_n = identity_stats[group[1]]
        else:
            ref_tot, ref_num, ref_n = global_tot, global_num, total_cells
        rest_tot = ref_tot - subset_tot
        rest_num = ref_num - subset_num
        n_rest = ref_n - n_subset

        # 4. Fill DataFrame
        # Handle division by zero if n_subset or n_rest is 0 (though unlikely with filtering)
        if n_subset > 0:
            var_dataframe[f"pct_expr_{sample_id}"] = subset_num / n_subset
        else:
            var_dataframe[f"pct_expr_{sample_id}"] = 0.0

        if n_rest > 0:
            var_dataframe[f"pct_expr_{rest_id}"] = rest_num / n_rest
        else:
            var_dataframe[f"pct_expr_{rest_id}"] = 0.0

        var_dataframe[f"num_expr_{sample_id}"] = subset_num
        var_dataframe[f"num_expr_{rest_id}"] = rest_num

        var_dataframe[f"tot_expr_{sample_id}"] = subset_tot
        var_dataframe[f"tot_expr_{rest_id}"] = rest_tot

    return var_dataframe


def _get_var_dataframe_columns(
    adata: AnnData, grouping_keys: list[str], groups_to_drop: list[str]
) -> list[str]:
    columns = []

    for group in _groups(adata, grouping_keys):
        if not isinstance(group, tuple):
            group = (group,)

        if not _including(group, groups_to_drop):
            continue

        sample_id = "_".join(group)
        rest_id = f"not{sample_id}"

        columns.extend(
            [
                f"pct_expr_{sample_id}",
                f"pct_expr_{rest_id}",
                f"num_expr_{sample_id}",
                f"num_expr_{rest_id}",
                f"tot_expr_{sample_id}",
                f"tot_expr_{rest_id}",
            ]
        )

    return columns


def _groups(adata: AnnData, keys: list[str]) -> dict:
    """``obs.groupby(keys).groups``; scalar keys for a single key.

    pandas 4 returns 1-tuples when grouping by a one-element list.
    """
    by = keys[0] if len(keys) == 1 else keys
    return adata.obs.groupby(by, observed=True).groups


def _tot_num(X) -> tuple[ndarray, ndarray]:
    """Per-gene total and number of cells with expression > 0."""
    tot = np.asarray(X.sum(axis=0)).flatten()
    num = np.asarray((X > 0).sum(axis=0)).flatten()
    return tot, num


def _including(group: tuple | str, groups_to_drop: list[str]) -> bool:
    match group:
        case (gid, cid):
            if isinstance(cid, float) and np.isnan(cid):
                return False

        case (gid,) | gid:
            ...

    if group in groups_to_drop:
        return False

    if gid in groups_to_drop:
        return False

    return True


def _get_replica_idxs(
    adata_group: AnnData,
    replicas_per_group: int,
    bootstrap_sampling: bool,
    py_rng=random,
    np_rng=np.random,
):
    group_size = adata_group.n_obs
    indices = list(adata_group.obs_names)
    if bootstrap_sampling:
        indices = np.array(
            [
                np_rng.choice(indices, size=group_size, replace=True)
                for _ in range(replicas_per_group)
            ]
        )

    else:
        py_rng.shuffle(indices)
        indices = np.array_split(np.array(indices), replicas_per_group)

    return indices


def _get_layer(adata: AnnData, layer: str | None, dense: bool = False):
    X: ndarray | csr_matrix

    if layer is None or layer == "X":
        X = adata.X
    else:
        X = adata.layers[layer]

    if dense:
        if issparse(X):
            X = np.asarray(X.todense())
        else:
            X = np.asarray(X)

    return X


def _join_dummies(aggr_adata: AnnData, group_key: str) -> None:
    dummies = pd.get_dummies(aggr_adata.obs[group_key], prefix=group_key).astype(str)
    dummies = dummies.astype(str).apply(lambda s: s.map({"True": "", "False": "not"}))
    dummies = dummies + aggr_adata.obs[group_key].cat.categories

    aggr_adata.obs = aggr_adata.obs.join(dummies)
