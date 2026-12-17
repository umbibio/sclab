"""Attach a metadata table (one row per cell, per sample or per gene) to an AnnData."""

import os
import warnings
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from anndata import AnnData
from pandas.api.types import is_bool_dtype, is_object_dtype, is_string_dtype

from .. import _compat
from .._citations import cites
from .._io import suffix_of
from .._readers import reader_for, table_suffixes
_N_EXAMPLES = 5


def _examples(keys) -> str:
    keys = list(keys)
    more = ", ..." if len(keys) > _N_EXAMPLES else ""
    return ", ".join(map(repr, keys[:_N_EXAMPLES])) + more


def read_table(
    path: str | os.PathLike, on: str | None = None, **kwargs
) -> pd.DataFrame:
    """Read a metadata table: ``.csv``, ``.tsv``/``.txt`` (tab-separated) or ``.xlsx``.

    The text types may also be gzipped (``.csv.gz``, ``.tsv.gz``, ``.txt.gz``).
    Other types with a plugin's reader (``sclab.io.register_reader(...,
    kind="table")``), which gets ``kwargs``.

    Parameters
    ----------
    path : str or PathLike
        The file; its type is given by its extension.
    on : str or None, optional
        A column read as text (keys such as ``"001"`` keep their zeros).
        Default is None.
    **kwargs
        Passed to :func:`pandas.read_csv` (``.xlsx``:
        :func:`pandas.read_excel`), e.g. ``usecols``, ``nrows`` (``nrows=0``:
        the header only) or ``chunksize`` (``read_csv`` only: then an iterator
        of tables is returned). Not ``sep``, set by the extension, nor
        ``dtype`` with ``on``.

    Returns
    -------
    pandas.DataFrame
        The table, its first row as the header.
    """
    path = Path(path)
    dtype = None if on is None else {on: str}
    # pandas infers gzip from the name
    suffix = suffix_of(path).lower().removesuffix(".gz")
    if suffix == ".csv":
        return pd.read_csv(path, dtype=dtype, **kwargs)
    if suffix in (".tsv", ".txt"):
        return pd.read_csv(path, sep="\t", dtype=dtype, **kwargs)
    if suffix == ".xlsx":
        _compat.require("openpyxl")
        return pd.read_excel(path, dtype=dtype, **kwargs)
    if (reader := reader_for(path.name, "table")) is not None:
        table = reader.fn(path, **kwargs)
        if on is not None and on in table:  # text, as dtype gives the others
            table[on] = table[on].where(table[on].isna(), table[on].astype(str))
        return table
    raise ValueError(
        f"Cannot read {path.name}: use a {', '.join(table_suffixes())} file"
    )


def match_metadata(
    adata: AnnData,
    table: pd.DataFrame,
    on: str,
    key: str | None = None,
    target: Literal["obs", "var"] = "obs",
) -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
    """Match the rows of ``table`` to the cells or genes of ``adata``.

    See :func:`add_metadata` for the parameters. Rows without a key are dropped.

    Returns
    -------
    tuple
        ``table`` indexed by its keys as text, the keys of the cells or genes
        as text (NaN where missing; positional index) and the boolean mask of
        those with a row in the table.

    Raises
    ------
    KeyError
        If ``on`` is not a column of ``table``, or ``key`` one of ``adata.obs``
        (``adata.var``).
    ValueError
        If ``target`` is not "obs" or "var", or a key is in ``table`` twice.
    """
    if target not in ("obs", "var"):
        raise ValueError(f"target must be 'obs' or 'var', not {target!r}")
    if on not in table.columns:
        raise KeyError(f"No column {on!r} in the table")
    frame = getattr(adata, target)
    if key is not None and key not in frame.columns:
        raise KeyError(f"No column {key!r} in adata.{target}")

    blank = table[on].isna()  # e.g. blank rows at the end of a spreadsheet
    if blank.any():  # a copy of the table only then
        table = table[~blank]
    index = pd.Index(table[on].astype(str), name=on)
    if not index.is_unique:  # hashes the keys, once: get_indexer reuses it
        duplicated = index[index.duplicated()].unique()
        n = len(duplicated)
        what = "1 key appears" if n == 1 else f"{n} keys appear"
        raise ValueError(
            f"{what} more than once in table column {on!r}: {_examples(duplicated)}"
        )
    values = pd.Series(frame.index if key is None else frame[key].to_numpy())
    keys = values.astype(str).where(values.notna())
    return table.set_axis(index), keys, index.get_indexer(keys) >= 0


@cites()
def add_metadata(
    adata: AnnData,
    table: pd.DataFrame | str | os.PathLike,
    *,
    on: str,
    key: str | None = None,
    target: Literal["obs", "var"] = "obs",
    columns: list[str] | None = None,
    overwrite: bool = False,
) -> None:
    """Add the columns of a metadata table to ``adata.obs`` or ``adata.var``.

    Each row of ``table`` describes the cells (or genes) whose key matches its
    value in column ``on``: one cell, when matched to ``obs_names``, or all
    the cells of a sample, when matched to e.g. ``adata.obs["sample"]``.

    Keys are matched as text on both sides, so that a table of integer sample
    ids (``1``, ``2``) matches a categorical column of strings (``"1"``,
    ``"2"``). A float column of the dataset is text such as ``"1.0"``: it
    does not match ``1``. Read from a file, column ``on`` is kept as text
    (``"001"`` stays ``"001"``).

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix. Modified in place.
    table : pandas.DataFrame or str or PathLike
        The table, or a ``.csv``, ``.tsv``/``.txt`` (tab-separated) or
        ``.xlsx`` file holding it (header in the first row). ``.xlsx`` needs
        ``openpyxl``.
    on : str
        The column of ``table`` holding the keys. Rows without a key are
        ignored.
    key : str or None, optional
        What the keys match in ``adata``: None for ``obs_names``
        (``var_names``), else the name of a column of ``adata.obs``
        (``adata.var``), whose values may repeat. Default is None.
    target : {"obs", "var"}, optional
        Annotate the cells (``"obs"``) or the genes (``"var"``). Default is
        ``"obs"``.
    columns : list of str or None, optional
        The columns of ``table`` to add. Default is None: all but ``on``.
    overwrite : bool, optional
        If True, a column replaces an ``adata.obs`` (``adata.var``) column of
        the same name; if False it is added with a suffix (``"_1"``,
        ``"_2"``, ...). Default is False.

    Returns
    -------
    None
        Adds the columns to ``adata.obs`` (``adata.var``). Text columns become
        categorical and boolean columns nullable ``"boolean"``; cells (genes)
        without a row in the table get missing values.

    Raises
    ------
    KeyError
        If ``on``, ``key`` or one of ``columns`` is not a column.
    ValueError
        If a key is in ``table`` twice, or no cell (gene) matches the table.

    Warns
    -----
    UserWarning
        If some cells (genes) have no row in the table: how many, and some of
        their keys.
    """
    if not isinstance(table, pd.DataFrame):
        table = read_table(table, on=on)
    indexed, keys, matched = match_metadata(adata, table, on, key, target)
    noun = "cells" if target == "obs" else "genes"
    if not matched.any():
        raise ValueError(
            f"No {noun} match the table: e.g. dataset keys "
            f"{_examples(keys.dropna().unique())}, table keys "
            f"{_examples(indexed.index)}"
        )
    if not matched.all():
        absent = keys[~matched].dropna().unique()
        n_absent = int((~matched).sum())
        have = "has" if n_absent == 1 else "have"
        warnings.warn(
            f"{n_absent} of {len(matched)} {noun} {have} no row in the "
            f"table (their values are missing); keys not in the table: "
            f"{_examples(absent)}",
            UserWarning,
            stacklevel=3,  # the caller of the @cites wrapper
        )

    if columns is None:
        columns = [c for c in indexed.columns if c != on]
    if missing := [c for c in columns if c not in indexed.columns]:
        raise KeyError(f"No columns {missing} in the table")

    # the matched rows only, in table order: categories are made from them
    rows = indexed.index.get_indexer(keys)
    indexed = indexed.iloc[np.unique(rows[rows >= 0])]
    frame = getattr(adata, target)
    for column in columns:
        values = indexed[column]
        if is_bool_dtype(values):
            values = values.astype("boolean")  # can hold the missing values
        elif is_object_dtype(values) or is_string_dtype(values):
            values = values.astype("category")
        values = values.reindex(keys)
        if isinstance(values.dtype, pd.CategoricalDtype):
            values = values.cat.remove_unused_categories()
        name, i = str(column), 0
        while name in frame.columns and not overwrite:
            i += 1
            name = f"{column}_{i}"
        frame[name] = values.array  # positional: obs_names may repeat
