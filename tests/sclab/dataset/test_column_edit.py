"""Recorded column edits of obs / var: drop_columns, add_column, set_categories,
to_categorical."""

import numpy as np
import pandas as pd
import pytest

import sclab.utils
from sclab import SCLabDashboard
from sclab.dataset.processor._codegen import history_to_code
from sclab.session import Session
from sclab.utils import looks_categorical

from .test_processor import make_adata


def original():
    adata = make_adata()
    adata.var["kind"] = pd.Categorical(["x", "y", "z"] * 2)
    adata.var["score"] = np.arange(6.0)
    return adata


def frame(adata, axis):
    return getattr(adata, axis)


def assert_reproduced(session, start=original):
    """The generated code, run on the original data (``start()``), gives the same
    obs and var."""
    code = history_to_code(session.history(), header=False)
    namespace = {"adata": start(), "pd": pd, "np": np, "sclab": sclab}
    exec(code, namespace)
    for axis in ("obs", "var"):
        pd.testing.assert_frame_equal(
            frame(namespace["adata"], axis), frame(session.adata, axis)
        )
    return code


def run(session, step, **params):
    entry = session.run(step, params)
    assert entry["step"] == step and entry["status"] == "success", entry["error"]
    assert entry["params"] == params
    return entry


@pytest.mark.parametrize("axis", ["obs", "var"])
def test_drop_columns(axis):
    session = Session(original())
    columns = ["num_f", "flag"] if axis == "obs" else ["kind", "score"]
    run(session, "drop_columns", axis=axis, columns=columns)
    assert not set(columns) & set(frame(session.adata, axis).columns)
    code = assert_reproduced(session)
    assert f"adata.{axis} = adata.{axis}.drop(columns=" in code


@pytest.mark.parametrize("axis", ["obs", "var"])
@pytest.mark.parametrize(
    "dtype, value, expected_dtype, expected",
    [
        ("int", None, "Int64", pd.NA),
        ("int", 3, "Int64", 3),
        ("bool", None, "boolean", pd.NA),
        ("bool", True, "boolean", True),
        ("float", None, "float64", np.nan),
        ("float", 1.5, "float64", 1.5),
        ("string", None, "string", pd.NA),
        ("string", 7, "string", "7"),  # cast to the dtype
    ],
)
def test_add_column(axis, dtype, value, expected_dtype, expected):
    session = Session(original())
    run(session, "add_column", axis=axis, column="new", dtype=dtype, value=value)
    values = frame(session.adata, axis)["new"]
    assert values.dtype == expected_dtype
    if expected is pd.NA or expected is np.nan:
        assert values.isna().all()
    else:
        assert (values == expected).all()
    code = assert_reproduced(session)
    assert f'adata.{axis}["new"] = pd.Series(' in code
    assert f"index=adata.{axis}_names" in code


@pytest.mark.parametrize("axis", ["obs", "var"])
def test_add_category_column(axis):
    session = Session(original())
    run(session, "add_column", axis=axis, column="empty", dtype="category")
    run(session, "add_column", axis=axis, column="one", dtype="category", value="a")
    run(
        session,
        "add_column",
        axis=axis,
        column="many",
        dtype="category",
        value="b",
        categories=["a", "b", "c"],
        ordered=True,
    )
    df = frame(session.adata, axis)
    assert df["empty"].isna().all() and df["empty"].cat.categories.tolist() == []
    assert (df["one"] == "a").all() and df["one"].cat.categories.tolist() == ["a"]
    assert (df["many"] == "b").all() and df["many"].cat.ordered
    assert df["many"].cat.categories.tolist() == ["a", "b", "c"]
    assert "pd.CategoricalDtype(" in assert_reproduced(session)


@pytest.mark.parametrize("axis", ["obs", "var"])
def test_set_categories(axis):
    session = Session(original())
    column, before = ("cat", "abcd") if axis == "obs" else ("kind", "xyz")
    old = frame(session.adata, axis)[column].astype(str)
    first, second, *_ = before
    run(
        session,
        "set_categories",
        axis=axis,
        column=column,
        categories=["new", second, "A"],  # first renamed to "A", the rest dropped
        ordered=True,
        rename={first: "A"},
    )
    values = frame(session.adata, axis)[column]
    assert values.cat.categories.tolist() == ["new", second, "A"]
    assert values.cat.ordered
    expected = old.map({first: "A", second: second})  # others become NaN
    pd.testing.assert_series_equal(
        values.astype(object).where(values.notna(), np.nan),
        expected.astype(object),
        check_names=False,
    )
    code = assert_reproduced(session)
    assert ".cat.rename_categories(" in code and ".cat.set_categories(" in code


def test_set_categories_swaps_names_and_unorders():
    session = Session(original())
    run(
        session,
        "set_categories",
        axis="obs",
        column="cat",
        categories=["b", "a", "c", "d"],
        ordered=False,
        rename={"a": "b", "b": "a"},  # a swap is not a merge
    )
    assert session.adata.obs["cat"].tolist()[:4] == ["b", "a", "c", "d"]
    assert "rename" not in run(
        session,
        "set_categories",
        axis="obs",
        column="cat",
        categories=["a", "b", "c", "d"],
        ordered=False,
    )["params"]
    assert_reproduced(session)


def with_numbers(values, dtype, axis):
    """``original()`` with ``values`` (cycled over the rows) as column "num"."""
    adata = original()
    df = frame(adata, axis)
    cycled = [values[i % len(values)] for i in range(len(df))]
    df["num"] = pd.array(cycled, dtype=dtype)
    return adata


@pytest.mark.parametrize("axis", ["obs", "var"])
@pytest.mark.parametrize(
    "dtype, values, categories",
    [
        ("int64", [3, 1, 10, 9, 1, 0], ["0", "1", "3", "9", "10"]),
        ("Int64", [2, None, 10, 9, 2, 9], ["2", "9", "10"]),
        ("Int32", [2, None, 10, 9, 2, 9], ["2", "9", "10"]),
        ("float64", [1.0, 2.0, 12.0, 1.0, 0.0, np.nan], ["0", "1", "2", "12"]),
        ("Float64", [1.0, 2.0, 12.0, pd.NA, -3.0, 2.0], ["-3", "1", "2", "12"]),
        ("float64", [0.5, 1.0, 10.25, -1.5, 1e-05, 9.0], None),
        ("float32", [0.1, 1.0, 0.1, 2.0, 0.25, 3.0], ["0.1", "0.25", "1", "2", "3"]),
    ],
)
def test_to_categorical(axis, dtype, values, categories):
    def start():
        return with_numbers(values, dtype, axis)

    session = Session(start())
    source = frame(session.adata, axis)["num"]
    position = list(frame(session.adata, axis).columns).index("num")
    run(session, "to_categorical", axis=axis, column="num")
    df = frame(session.adata, axis)
    column = df["num"]
    assert list(df.columns).index("num") == position
    assert isinstance(column.dtype, pd.CategoricalDtype) and not column.cat.ordered
    if categories is None:  # mixed floats: numeric order, shortest text
        categories = ["-1.5", "1e-05", "0.5", "1", "9", "10.25"]
    assert column.cat.categories.tolist() == categories
    assert (column.isna().to_numpy() == source.isna().to_numpy()).all()
    both = source.notna().to_numpy()
    assert np.allclose(
        column[both].astype(str).astype(float), source[both].astype(float)
    )
    code = assert_reproduced(session, start)
    assert f'adata.{axis}["num"] = sclab.utils.numeric_to_categorical(' in code


def test_to_categorical_keeps_the_position():
    def start():
        adata = original()
        adata.obs["num_i"] = adata.obs["num_i"] % 3
        return adata

    session = Session(start())
    before = list(session.adata.obs.columns)
    run(session, "to_categorical", axis="obs", column="num_i")
    assert list(session.adata.obs.columns) == before
    assert session.adata.obs["num_i"].cat.categories.tolist() == ["0", "1", "2"]
    assert_reproduced(session, start)


def test_edits_replay(tmp_path):
    session = Session(original())
    run(session, "add_column", axis="obs", column="lab", dtype="category", value="u")
    run(
        session,
        "set_categories",
        axis="obs",
        column="lab",
        categories=["U", "v"],
        ordered=False,
        rename={"u": "U"},
    )
    run(session, "add_column", axis="var", column="n", dtype="int", value=2)
    run(session, "to_categorical", axis="var", column="n")
    run(session, "drop_columns", axis="var", columns=["score"])
    run(session, "drop_columns", axis="obs", columns=["num_i"])
    session.processor.save_step_history(tmp_path / "h.json")

    replay = Session(original())
    replay.processor.load_step_history(tmp_path / "h.json")
    replay.processor.apply_step_history()
    assert [e["step"] for e in replay.history()] == [
        e["step"] for e in session.history()
    ]
    pd.testing.assert_frame_equal(replay.adata.obs, session.adata.obs)
    pd.testing.assert_frame_equal(replay.adata.var, session.adata.var)
    assert replay.adata.var["n"].cat.categories.tolist() == ["2"]


@pytest.mark.parametrize(
    "step, params",
    [
        ("drop_columns", {"axis": "obs", "columns": ["num_f", "batch"]}),
        (
            "set_categories",
            {"axis": "obs", "column": "batch", "categories": ["b1"], "ordered": False},
        ),
    ],
)
def test_batch_key_is_not_edited(step, params):
    session = Session(original())
    assert session.processor.batch_key == "batch"
    before = session.adata.obs.copy()
    with pytest.raises(ValueError, match="'batch' is the batch key: clear"):
        session.run(step, params)
    with pytest.raises(ValueError, match="batch key"):  # also below the Session
        getattr(session.processor, step)(**params)
    assert session.history() == []
    pd.testing.assert_frame_equal(session.adata.obs, before)

    session.processor.set_batch_key(None)
    run(session, step, **params)


def test_a_var_column_named_as_the_batch_key_is_not_blocked():
    adata = original()
    adata.var["batch"] = "v"
    session = Session(adata)
    run(session, "drop_columns", axis="var", columns=["batch"])
    assert "batch" in session.adata.obs and "batch" not in session.adata.var


ADD = {"axis": "obs", "column": "new", "dtype": "category"}
SET = {"axis": "obs", "column": "cat", "categories": ["a", "b"], "ordered": False}


@pytest.mark.parametrize(
    "step, params, match",
    [
        ("drop_columns", {"axis": "obs", "columns": ["nope"]}, "unknown columns"),
        ("drop_columns", {"axis": "var", "columns": ["cat"]}, "unknown columns"),
        ("drop_columns", {"axis": "cells", "columns": ["cat"]}, "axis must be"),
        ("add_column", {**ADD, "column": "cat"}, "already exists"),
        ("add_column", {**ADD, "dtype": "date"}, "dtype must be one of"),
        ("add_column", {**ADD, "dtype": "int", "categories": ["a"]}, "only"),
        ("add_column", {**ADD, "dtype": "string", "ordered": True}, "only"),
        ("add_column", {**ADD, "value": "z", "categories": ["a"]}, "not one of"),
        ("add_column", {**ADD, "categories": ["a", "a"]}, "duplicate categories"),
        ("add_column", {**ADD, "dtype": "int", "value": "x"}, "cannot make 'x'"),
        ("add_column", {**ADD, "dtype": "int", "value": 1.5}, "cannot make 1.5"),
        ("add_column", {**ADD, "dtype": "bool", "value": "yes"}, "cannot make"),
        ("add_column", {**ADD, "value": [1, 2]}, "single value"),
        ("set_categories", {**SET, "column": "nope"}, "unknown column"),
        ("set_categories", {**SET, "column": "num_f"}, "not categorical"),
        ("set_categories", {**SET, "rename": {"zz": "y"}}, "cannot rename"),
        ("set_categories", {**SET, "rename": {"a": "b"}}, "duplicate categories"),
        ("set_categories", {**SET, "categories": ["a", "a"]}, "duplicate categories"),
        ("to_categorical", {"axis": "obs", "column": "nope"}, "unknown column"),
        ("to_categorical", {"axis": "obs", "column": "cat"}, "not numeric"),
        ("to_categorical", {"axis": "obs", "column": "flag"}, "not numeric"),
        ("to_categorical", {"axis": "var", "column": "kind"}, "not numeric"),
        ("to_categorical", {"axis": "cells", "column": "cat"}, "axis must be"),
    ],
)
def test_invalid_edits_raise_and_change_nothing(step, params, match):
    session = Session(original())
    obs, var = session.adata.obs.copy(), session.adata.var.copy()
    with pytest.raises(ValueError, match=match):
        session.run(step, params)
    with pytest.raises(ValueError, match=match):  # also below the Session (replay)
        getattr(session.processor, step)(**params)
    assert session.history() == []
    pd.testing.assert_frame_equal(session.adata.obs, obs)
    pd.testing.assert_frame_equal(session.adata.var, var)


def test_edits_publish_the_dataset_events():
    session = Session(original())
    seen = []
    for event in ("dset_metadata_change", "dset_var_dataframe_change"):
        session.processor.broker.subscribe(
            event, lambda *args, event=event: seen.append((event, args[0]))
        )
    run(session, "drop_columns", axis="obs", columns=["num_f"])
    assert seen[-1][0] == "dset_metadata_change"
    assert "num_f" not in seen[-1][1].columns  # the dataset's metadata
    run(session, "add_column", axis="var", column="v", dtype="float")
    assert seen[-1][0] == "dset_var_dataframe_change" and "v" in seen[-1][1]


def test_dashboard_refreshes_its_controls():
    dash = SCLabDashboard(original())
    dash.plotter.controls.color.value = "cat"
    dash.processor.steps["add_column"].run(axis="obs", column="lab", dtype="category")
    assert "lab" in dash.plotter.controls.color.options
    lab = dash.processor.selection_labeling_controls_dict["existing_metadata_key"]
    assert "lab" in lab.options
    dash.processor.steps["drop_columns"].run(axis="obs", columns=["cat", "lab"])
    assert dash.processor.step_history[-1]["status"] == "success"
    assert "cat" not in dash.plotter.controls.color.options
    assert dash.plotter.controls.color.value is None
    assert "cat" not in dash.processor.selection_controls_dict
    # no panel of their own
    assert dash.processor.steps["add_column"].controls not in (
        dash.processor.main_accordion.children
    )


@pytest.mark.parametrize(
    "series, expected",
    [
        (pd.Series([0, 1, 2, 1]), True),
        (pd.Series([0, 1, None], dtype="Int64"), True),
        (pd.Series([0.0, 1.0, np.nan]), True),
        (pd.Series([0.0, 1.5]), False),
        (pd.Series([np.inf, 1.0]), False),
        (pd.Series(range(51)), False),
        (pd.Series(range(50)), True),
        (pd.Series([], dtype="int64"), False),
        (pd.Series([np.nan, np.nan]), False),
        (pd.Series([True, False]), False),
        (pd.Series([True, None], dtype="boolean"), False),
        (pd.Series(["a", "b"]), False),
        (pd.Series(["a", "b"], dtype="string"), False),
        (pd.Series([1, 2]).astype("category"), False),
        (pd.Series(["a", "b"]).astype("category"), False),
    ],
)
def test_looks_categorical(series, expected):
    assert looks_categorical(series) is expected
    assert looks_categorical(pd.Series(range(5)), max_levels=4) is False
