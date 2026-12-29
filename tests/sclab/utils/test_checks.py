import numpy as np
import pytest
from scipy.sparse import csc_matrix, csr_array, csr_matrix

from sclab.utils import NotRawCountsError, check_raw_counts, looks_like_raw_counts
from sclab.utils._checks import raw_counts_problem

COUNTS = np.array([[0, 1, 2], [3, 0, 5]], dtype=float)


@pytest.mark.parametrize("fmt", [np.asarray, csr_matrix, csc_matrix, csr_array])
def test_raw_counts_accepted(fmt):
    X = fmt(COUNTS)
    assert looks_like_raw_counts(X)
    check_raw_counts(X)


@pytest.mark.parametrize("fmt", [np.asarray, csr_matrix, csr_array])
@pytest.mark.parametrize(
    "bad", [np.log1p(COUNTS), COUNTS - 1, np.where(COUNTS > 0, np.nan, 0)]
)
def test_non_counts_rejected(fmt, bad):
    X = fmt(bad)
    assert not looks_like_raw_counts(X)
    with pytest.raises(
        NotRawCountsError, match="layer 'X' does not look like raw counts.*use counts"
    ):
        check_raw_counts(X, name="layer 'X'", hint="use counts")


def test_empty_is_counts():
    assert looks_like_raw_counts(np.empty((0, 3)))
    assert looks_like_raw_counts(csr_matrix((2, 3)))


@pytest.mark.parametrize("fmt", [np.asarray, csr_matrix, csc_matrix])
def test_raw_counts_problem(fmt):
    assert raw_counts_problem(fmt(COUNTS)) is None  # 3.0: integer-valued floats
    assert raw_counts_problem(fmt(np.log1p(COUNTS))) == "non-integer values, max 1.79"
    assert raw_counts_problem(fmt(COUNTS - 1)) == "negative values, max 4"


def test_raw_counts_problem_samples():
    """About n_values values, spread over the whole matrix."""
    X = np.zeros((1000, 50))
    X[::7] = 0.5  # every 7th row: sampled rows hit some
    assert raw_counts_problem(X, n_values=2000) == "non-integer values, max 0.5"
    sparse = csr_matrix(X + 1)
    assert raw_counts_problem(sparse, n_values=100) == "non-integer values, max 1.5"
