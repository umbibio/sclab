import pandas as pd
from anndata import AnnData

ORIGINAL_BARCODE = "original_barcode"  # obs column a merge stores them in
INDEX_UNIQUE = "-"  # the separator anndata.concat puts before the label


def _merge_label(adata: AnnData) -> str | None:
    """The label column of the merge that made ``adata``, from its history."""
    from ..dataset.processor import _history  # circular import

    history = _history.loads_uns(adata)
    if history and history[0]["step"] == "merge":
        return history[0]["params"]["label"]
    return None


def original_obs_names(adata: AnnData, label: str | None = None) -> pd.Index:
    """The obs names the cells of a merged dataset had in their own dataset,
    in ``adata.obs_names`` order: to match a table of the merged cells back to
    the datasets merged.

    Read from ``adata.obs["original_barcode"]``, which
    :func:`sclab.preprocess.merge_datasets` stores. Without it (merged by an
    older sclab), the ``"-<label>"`` suffix the merge added is stripped from
    each obs name, ``<label>`` being the cell's value in the merge's label
    column (``label``; None: the one the merge entry of the history names).

    Raises
    ------
    ValueError
        Without the column, if the label column is not known (not given and
        no merge in the history) or an obs name does not end with its suffix.
    KeyError
        If the label column is not in ``adata.obs``.
    """
    if ORIGINAL_BARCODE in adata.obs:
        return pd.Index(adata.obs[ORIGINAL_BARCODE].astype(str), name=ORIGINAL_BARCODE)
    label = label or _merge_label(adata)
    if label is None:
        raise ValueError(
            f"No obs column {ORIGINAL_BARCODE!r} and no merge in the history: "
            "pass the label column of the merge as label"
        )
    if label not in adata.obs:
        raise KeyError(f"No column {label!r} in adata.obs")
    suffixes = (INDEX_UNIQUE + adata.obs[label].astype(str)).tolist()
    names = adata.obs_names.astype(str).tolist()
    if bad := [n for n, s in zip(names, suffixes) if not n.endswith(s)]:
        raise ValueError(
            f"{len(bad)} obs names do not end with '{INDEX_UNIQUE}<{label}>', "
            f"e.g. {bad[0]!r}"
        )
    original = [n[: -len(s)] for n, s in zip(names, suffixes)]
    return pd.Index(original, name=ORIGINAL_BARCODE)
