import gzip
import warnings

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from pandas.api.types import is_object_dtype, is_string_dtype

from sclab import _compat
from sclab.preprocess import add_metadata
from sclab.preprocess._add_metadata import read_table


@pytest.fixture
def adata() -> AnnData:
    """6 cells of samples 1, 2 and 3 (a categorical of strings); 3 genes."""
    obs = pd.DataFrame(
        {"sample": pd.Categorical(["1", "1", "2", "2", "3", "3"])},
        index=[f"c{i}" for i in range(6)],
    )
    var = pd.DataFrame(index=["g0", "g1", "g2"])
    return AnnData(np.zeros((6, 3), np.float32), obs=obs, var=var)


def test_per_cell_table_on_obs_names(adata):
    table = pd.DataFrame({"cell": adata.obs_names[::-1], "score": np.arange(6.0)})
    assert add_metadata(adata, table, on="cell") is None
    assert adata.obs["score"].tolist() == [5.0, 4.0, 3.0, 2.0, 1.0, 0.0]
    assert "cell" not in adata.obs


def test_per_sample_table_int_keys_match_str_categories(adata):
    table = pd.DataFrame(
        {"id": [3, 1, 2], "donor": ["d3", "d1", "d2"], "treated": [True, False, True]}
    )
    add_metadata(adata, table, on="id", key="sample")
    obs = adata.obs
    assert obs["donor"].dtype == "category"  # text becomes categorical
    assert obs["donor"].tolist() == ["d1", "d1", "d2", "d2", "d3", "d3"]
    assert obs["treated"].tolist() == [False, False, True, True, True, True]


def test_var_target(adata):
    table = pd.DataFrame({"gene": ["g2", "g0", "g1"], "kind": ["c", "a", "b"]})
    add_metadata(adata, table, on="gene", target="var")
    assert adata.var["kind"].tolist() == ["a", "b", "c"]
    assert adata.var["kind"].dtype == "category"


def test_one_unmatched_is_singular(adata):
    table = pd.DataFrame({"gene": ["g0", "g1"], "kind": ["a", "b"]})
    with pytest.warns(UserWarning, match="^1 of 3 genes has no row"):
        add_metadata(adata, table, on="gene", target="var")


def test_partial_match_warns_once_and_fills_missing(adata):
    table = pd.DataFrame({"id": ["1", "9"], "donor": ["d1", "d9"], "n": [1, 9]})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        add_metadata(adata, table, on="id", key="sample")
    (w,) = [w for w in caught if issubclass(w.category, UserWarning)]
    assert "4 of 6 cells have no row" in str(w.message)
    assert "'2', '3'" in str(w.message)
    assert w.filename == __file__  # points at the caller
    assert adata.obs["donor"].isna().tolist() == [False, False] + [True] * 4
    assert adata.obs["donor"].cat.categories.tolist() == ["d1"]  # unused dropped
    assert adata.obs["n"].iloc[:2].tolist() == [1, 1]
    assert adata.obs["n"].iloc[2:].isna().all()


def test_partial_match_bool_column_is_nullable(adata):
    table = pd.DataFrame({"id": ["1"], "flag": [True]})
    with pytest.warns(UserWarning, match="4 of 6 cells"):
        add_metadata(adata, table, on="id", key="sample")
    assert adata.obs["flag"].dtype == "boolean"
    assert adata.obs["flag"].isna().sum() == 4


def test_no_match_is_an_error(adata):
    table = pd.DataFrame({"id": ["x", "y"], "v": [1, 2]})
    with pytest.raises(ValueError, match="No cells match the table"):
        add_metadata(adata, table, on="id", key="sample")
    assert list(adata.obs.columns) == ["sample"]


def test_duplicate_keys_are_an_error(adata):
    table = pd.DataFrame({"id": [1, 1, 2], "v": [1, 2, 3]})
    with pytest.raises(ValueError, match="^1 key appears more than once.*'1'"):
        add_metadata(adata, table, on="id", key="sample")
    table = pd.DataFrame({"id": [1, 1, 2, 2], "v": [1, 2, 3, 4]})
    with pytest.raises(ValueError, match="^2 keys appear more than once"):
        add_metadata(adata, table, on="id", key="sample")


def test_rows_without_key_are_ignored(adata):
    table = pd.DataFrame({"id": ["1", None, None], "v": [1.0, 2.0, 3.0]})
    with pytest.warns(UserWarning):
        add_metadata(adata, table, on="id", key="sample")
    assert adata.obs["v"].iloc[:2].tolist() == [1.0, 1.0]


def test_missing_columns_are_errors(adata):
    table = pd.DataFrame({"id": ["1", "2", "3"], "v": [1, 2, 3]})
    with pytest.raises(KeyError, match="No column 'nope' in the table"):
        add_metadata(adata, table, on="nope", key="sample")
    with pytest.raises(KeyError, match=r"No column 'nope' in adata.obs"):
        add_metadata(adata, table, on="id", key="nope")
    with pytest.raises(KeyError, match="No columns"):
        add_metadata(adata, table, on="id", key="sample", columns=["w"])
    with pytest.raises(ValueError, match="target must be"):
        add_metadata(adata, table, on="id", key="sample", target="obsm")


def test_name_clashes_get_a_suffix_unless_overwrite(adata):
    adata.obs["v"] = 0
    adata.obs["v_1"] = 0
    table = pd.DataFrame({"id": ["1", "2", "3"], "v": [1, 2, 3], "w": [4, 5, 6]})
    add_metadata(adata, table, on="id", key="sample", columns=["v"])
    assert adata.obs["v"].tolist() == [0] * 6 and "w" not in adata.obs
    assert adata.obs["v_2"].tolist() == [1, 1, 2, 2, 3, 3]
    add_metadata(adata, table, on="id", key="sample", columns=["v"], overwrite=True)
    assert adata.obs["v"].tolist() == [1, 1, 2, 2, 3, 3]
    assert "v_3" not in adata.obs


def test_repeated_obs_names(adata):
    adata.obs_names = ["a", "a", "b", "b", "c", "c"]
    table = pd.DataFrame({"id": ["1", "2", "3"], "v": [1, 2, 3]})
    add_metadata(adata, table, on="id", key="sample")
    assert adata.obs["v"].tolist() == [1, 1, 2, 2, 3, 3]


@pytest.mark.parametrize(
    "suffix, sep",
    [(".csv", ","), (".tsv", "\t"), (".txt", "\t")]
    + [(".csv.gz", ","), (".TSV.GZ", "\t"), (".txt.gz", "\t")],
)
def test_read_text_files_keys_stay_text(adata, tmp_path, suffix, sep):
    adata.obs["sample"] = pd.Categorical(["001", "001", "002", "002", "3", "3"])
    path = tmp_path / f"meta{suffix}"
    rows = [("id", "donor", "age"), ("001", "d1", "30"), ("002", "d2", "40")]
    rows.append(("3", "d3", "50"))
    text = "".join(sep.join(row) + "\n" for row in rows)
    path.write_bytes(gzip.compress(text.encode()) if suffix.lower().endswith("gz") else text.encode())
    add_metadata(adata, str(path), on="id", key="sample")
    assert adata.obs["donor"].tolist() == ["d1", "d1", "d2", "d2", "d3", "d3"]
    assert adata.obs["age"].tolist() == [30, 30, 40, 40, 50, 50]


def test_read_xlsx(adata, tmp_path):
    pytest.importorskip("openpyxl")
    path = tmp_path / "meta.xlsx"
    pd.DataFrame({"id": [1, 2, 3], "donor": ["d1", "d2", "d3"]}).to_excel(
        path, index=False
    )
    add_metadata(adata, path, on="id", key="sample")
    assert adata.obs["donor"].tolist() == ["d1", "d1", "d2", "d2", "d3", "d3"]


def test_xlsx_without_openpyxl_says_what_to_install(adata, tmp_path, monkeypatch):
    monkeypatch.setattr(_compat, "find_spec", lambda name: None)
    with pytest.raises(ImportError, match="Needs openpyxl: pip install openpyxl"):
        add_metadata(adata, tmp_path / "meta.xlsx", on="id", key="sample")


def test_unknown_extension(adata, tmp_path):
    with pytest.raises(ValueError, match="Cannot read meta.json.*\\.csv\\.gz"):
        add_metadata(adata, tmp_path / "meta.json", on="id")
    with pytest.raises(ValueError, match="Cannot read meta.gz"):
        add_metadata(adata, tmp_path / "meta.gz", on="id")


def test_read_table_passes_reader_options(tmp_path):
    path = tmp_path / "meta.tsv.gz"
    path.write_bytes(gzip.compress(b"id\tdonor\tage\n001\td1\t30\n002\td2\t40\n"))
    assert list(read_table(path, nrows=0).columns) == ["id", "donor", "age"]
    only = read_table(path, on="id", usecols=["id"])
    assert only.columns.tolist() == ["id"] and only["id"].tolist() == ["001", "002"]
    chunks = list(read_table(path, chunksize=1))
    assert [len(c) for c in chunks] == [1, 1] and chunks[1]["age"].item() == 40


def _add_metadata_before_0_5(adata, table, on, key):
    """add_metadata as it was: the whole table made categorical, then reindexed."""
    frame = adata.obs
    table = table[table[on].notna()]
    indexed = table.set_axis(pd.Index(table[on].astype(str), name=on))
    values = pd.Series(frame.index if key is None else frame[key].to_numpy())
    keys = values.astype(str).where(values.notna())
    for column in [c for c in indexed.columns if c != on]:
        values = indexed[column]
        if pd.api.types.is_bool_dtype(values):
            values = values.astype("boolean")
        elif is_object_dtype(values) or is_string_dtype(values):
            values = values.astype("category")
        values = values.reindex(keys)
        if isinstance(values.dtype, pd.CategoricalDtype):
            values = values.cat.remove_unused_categories()
        frame[column] = values.array


@pytest.mark.parametrize("key", [None, "sample"])
def test_same_result_as_before_the_matched_rows_cut(adata, key):
    # blank keys, keys repeated in the dataset (samples), dataset keys without
    # a row, and 300 table rows without a cell, of categories used nowhere else
    # (the whole table needs wider category codes than the result)
    on, n = "cell" if key is None else "id", 300
    ids = ["c3", "c0", "c1", "c5"] if key is None else ["3", "1"]
    m, total = len(ids), len(ids) + 2 + n
    table = pd.DataFrame(
        {
            on: ids + [None, None] + [f"x{i}" for i in range(n)],
            "kind": [None, *[f"k{i % 2}" for i in range(m - 1)], "z", "a"]
            + [f"u{i}" for i in range(n)],
            "mixed": [1, "b"] * (m // 2) + [None, "c"] + [3.5] * n,
            "flag": [True, False] * (m // 2) + [True, True] + [False] * n,
            "n": range(total),
            "x": np.linspace(0, 1, total),
        }
    )
    before, after = adata.copy(), adata.copy()
    _add_metadata_before_0_5(before, table, on, key)
    with pytest.warns(UserWarning, match="2 of 6 cells have no row"):
        add_metadata(after, table, on=on, key=key)
    pd.testing.assert_frame_equal(after.obs, before.obs, check_exact=True)
    for column in ("kind", "mixed"):
        new, old = after.obs[column].cat, before.obs[column].cat
        assert new.codes.dtype == old.codes.dtype
        assert new.categories.dtype == old.categories.dtype
    assert table[on].isna().sum() == 2  # the caller's table is not changed
