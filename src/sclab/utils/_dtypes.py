import numpy as np
import pandas as pd
from pandas.api.types import is_float_dtype, is_integer_dtype, is_string_dtype


def text_columns(df: pd.DataFrame) -> list:
    """Columns holding text: ``object`` dtype (pandas 2) or ``str`` dtype (pandas 3)."""
    return [c for c, dt in df.dtypes.items() if is_string_dtype(dt)]


def text_or_category_columns(df: pd.DataFrame) -> list:
    """Text and categorical columns of ``df``, in column order."""
    return [
        c
        for c, dt in df.dtypes.items()
        if isinstance(dt, pd.CategoricalDtype) or is_string_dtype(dt)
    ]


def _numbers(values: pd.Series) -> np.ndarray | None:
    """The sorted distinct non-NA values of a numeric, non-bool series; None for
    any other dtype (categorical, string, bool, ...)."""
    dtype = values.dtype
    if not (is_integer_dtype(dtype) or is_float_dtype(dtype)):
        return None
    return np.unique(values.dropna().to_numpy(getattr(dtype, "numpy_dtype", dtype)))


def looks_categorical(series: pd.Series, max_levels: int = 50) -> bool:
    """Whether a numeric series holds labels, such as cluster ids: not bool,
    its non-NA values all whole numbers, with 1 to ``max_levels`` distinct
    values. False for categorical, string, bool and empty series."""
    numbers = _numbers(series)
    if numbers is None or not 1 <= len(numbers) <= max_levels:
        return False
    return bool(np.isfinite(numbers).all() and (numbers == np.round(numbers)).all())


def numeric_to_categorical(values: pd.Series) -> pd.Series:
    """A numeric (int, nullable Int, float; not bool) series as an unordered
    categorical of its values as text, in numeric order ("9" before "10");
    whole numbers without decimals ("1.0" is "1"), other floats as their
    shortest text ("0.5"); NA stays NA. ``ValueError`` for another dtype, or if
    two values would get the same text."""
    numbers = _numbers(values)
    if numbers is None:
        raise ValueError(f"column {values.name!r} is {values.dtype}, not numeric")
    # str(), not repr(): numpy scalars give their shortest text, float32 included
    texts = [str(int(x)) if float(x).is_integer() else str(x) for x in numbers]
    if len(set(texts)) < len(texts):
        raise ValueError(f"values of {values.name!r} would share a text: {texts}")
    codes = np.full(len(values), -1)
    codes[values.notna().to_numpy()] = np.searchsorted(
        numbers, values.dropna().to_numpy(numbers.dtype)
    )
    cat = pd.Categorical.from_codes(codes, categories=texts, ordered=False)
    return pd.Series(cat, index=values.index, name=values.name)
