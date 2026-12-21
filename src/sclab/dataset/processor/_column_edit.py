"""Recorded edits of ``adata.obs`` / ``adata.var`` columns.

The steps ``drop_columns``, ``add_column``, ``set_categories`` and
``to_categorical`` of :class:`~._core.ProcessorCore`. The functions here check
an edit's params and compute the new columns of a table without changing it
(``{column: values}``, ``None`` to drop), raising ``ValueError`` if the edit
cannot be made; the ``*_code`` functions render the pandas code that makes it on
``adata``.
"""

import pandas as pd

from ...utils._dtypes import looks_categorical, numeric_to_categorical

__all__ = ["EDITS", "looks_categorical"]  # the rest is for the steps

AXES = ("obs", "var")
DTYPES = {
    "category": "category",
    "bool": "boolean",
    "int": "Int64",
    "float": "float64",
    "string": "string",
}


def _no_duplicates(names: list, what: str):
    if len(set(names)) < len(names):
        raise ValueError(f"duplicate {what} in {list(names)}")


def drop_columns(df: pd.DataFrame, columns: list[str]) -> dict:
    if unknown := [c for c in columns if c not in df.columns]:
        raise ValueError(f"unknown columns: {unknown}")
    return dict.fromkeys(columns)


def _dtype(dtype: str, value, categories: list | None, ordered: bool):
    """The pandas dtype of ``add_column``; checks the params."""
    if dtype not in DTYPES:
        raise ValueError(f"dtype must be one of {list(DTYPES)}, not {dtype!r}")
    if not pd.api.types.is_scalar(value):
        raise ValueError(f"value must be a single value, not {value!r}")
    if dtype != "category":
        if categories is not None or ordered:
            raise ValueError("categories and ordered are for dtype 'category' only")
        return DTYPES[dtype]
    if categories is None:
        categories = [] if value is None else [value]
    _no_duplicates(categories, "categories")
    if value is not None and value not in categories:
        raise ValueError(f"value {value!r} is not one of the categories {categories}")
    return pd.CategoricalDtype(list(categories), ordered=ordered)


def add_column(
    df: pd.DataFrame,
    column: str,
    dtype: str,
    value=None,
    categories: list[str] | None = None,
    ordered: bool = False,
) -> dict:
    if column in df.columns:
        raise ValueError(f"column {column!r} already exists")
    pd_dtype = _dtype(dtype, value, categories, ordered)
    try:
        values = pd.Series(value, index=df.index, dtype=pd_dtype)
    except (TypeError, ValueError) as e:
        raise ValueError(f"cannot make {value!r} a {dtype}: {e}") from e
    return {column: values}


def set_categories(
    df: pd.DataFrame,
    column: str,
    categories: list[str],
    ordered: bool,
    rename: dict[str, str] | None = None,
) -> dict:
    if column not in df.columns:
        raise ValueError(f"unknown column {column!r}")
    values = df[column]
    if not isinstance(values.dtype, pd.CategoricalDtype):
        raise ValueError(f"column {column!r} is {values.dtype}, not categorical")
    old = values.cat.categories.tolist()
    rename = dict(rename or {})
    if unknown := [k for k in rename if k not in old]:
        raise ValueError(f"cannot rename {unknown}: not categories of {column!r}")
    renamed = [rename.get(c, c) for c in old]
    if len(set(renamed)) < len(renamed):  # a merge, not a rename
        raise ValueError(f"renaming {rename} would make duplicate categories")
    _no_duplicates(categories, "categories")
    if rename:
        values = values.cat.rename_categories(rename)
    return {column: values.cat.set_categories(list(categories), ordered=ordered)}


def to_categorical(df: pd.DataFrame, column: str) -> dict:
    if column not in df.columns:
        raise ValueError(f"unknown column {column!r}")
    return {column: numeric_to_categorical(df[column])}


EDITS = {
    f.__name__: f for f in (drop_columns, add_column, set_categories, to_categorical)
}


# ---- generated code ---------------------------------------------------------
def drop_columns_code(params: dict) -> str:
    from ._codegen import literal

    table = f"adata.{params['axis']}"
    return f"{table} = {table}.drop(columns={literal(list(params['columns']))})"


def add_column_code(params: dict) -> str:
    from ._codegen import Name, call, literal

    axis, dtype, value = params["axis"], params["dtype"], params.get("value")
    if dtype == "category":
        categories = params.get("categories")
        if categories is None:
            categories = [] if value is None else [value]
        ordered = params.get("ordered", False)
        pd_dtype = f"pd.CategoricalDtype({literal(categories)}, ordered={ordered!r})"
    else:
        pd_dtype = literal(DTYPES[dtype])
    series = call(
        "pd.Series", value, index=Name(f"adata.{axis}_names"), dtype=Name(pd_dtype)
    )
    return f"adata.{axis}[{literal(params['column'])}] = {series}"


def set_categories_code(params: dict) -> str:
    from ._codegen import call, literal

    col = f"adata.{params['axis']}[{literal(params['column'])}]"
    lines = []
    if rename := params.get("rename"):
        lines.append(f"{col} = " + call(f"{col}.cat.rename_categories", rename))
    categories, ordered = list(params["categories"]), params["ordered"]
    set_categories = call(f"{col}.cat.set_categories", categories, ordered=ordered)
    lines.append(f"{col} = {set_categories}")
    return "\n".join(lines)


def to_categorical_code(params: dict) -> str:
    from ._codegen import Name, call, literal

    col = f"adata.{params['axis']}[{literal(params['column'])}]"
    return f"{col} = " + call("sclab.utils.numeric_to_categorical", Name(col))
