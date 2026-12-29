import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import issparse


class NotRawCountsError(ValueError):
    """The input is not the raw counts (non-negative integers) that are needed."""

    code = "not_raw_counts"


def looks_like_raw_counts(X: ArrayLike) -> bool:
    """Return True if all values of ``X`` are non-negative integers.

    Works for dense arrays and any scipy sparse matrix or array. For sparse
    input only the stored values are inspected.
    """
    data = X.data if issparse(X) else np.asarray(X)
    if data.size == 0:
        return True
    return bool(np.all(data >= 0) and np.all(np.mod(data, 1) == 0))


def check_raw_counts(X: ArrayLike, name: str = "data", hint: str = "") -> None:
    """Raise :class:`NotRawCountsError` if ``X`` does not look like raw counts.

    Parameters
    ----------
    X : array-like or sparse
        Matrix to check.
    name : str, optional
        How to refer to ``X`` in the error message, e.g. ``"layer 'X'"``.
    hint : str, optional
        Extra guidance appended to the error message.
    """
    if not looks_like_raw_counts(X):
        message = (
            f"{name} does not look like raw counts (expected non-negative integers)."
        )
        if hint:
            message += f" {hint}"
        raise NotRawCountsError(message)


def raw_counts_problem(X: ArrayLike, n_values: int = 1_000_000) -> str | None:
    """Why ``X`` does not look like raw counts, e.g. ``"non-integer values,
    max 8.3"``; None if it does.

    Judged with :func:`looks_like_raw_counts` on about ``n_values`` evenly
    spaced values (stored values for sparse input; whole rows for dense), so
    it stays cheap on big data. shortcut: a few stray non-integers can be
    missed, which is fine for a warning; use looks_like_raw_counts to be sure.
    """
    if issparse(X):
        data = X.data
    else:
        data = np.asarray(X)
        if data.ndim == 2:  # rows: a view, flattened as a small copy
            data = data[:: -(-data.size // n_values) or 1].reshape(-1)
    data = np.ascontiguousarray(data[:: -(-data.size // n_values) or 1])
    if looks_like_raw_counts(data):
        return None
    problems = ["negative values"] * bool(np.any(data < 0))
    problems += ["non-integer values"] * bool(np.any(np.mod(data, 1) != 0))
    return ", ".join([*problems, f"max {np.nanmax(data):.3g}"])
