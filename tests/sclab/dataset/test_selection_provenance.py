"""Keep/Drop/Label record how cells were selected; the emitted code reproduces it."""

import base64
import logging
import re
import tempfile

import anndata
import numpy as np
import pandas as pd
import pytest
from matplotlib.path import Path

import sclab
from sclab import SCLabDashboard, workflows
from sclab._io import LOAD_FIRST
from sclab.dataset.processor._history import format_params
from sclab.dataset.processor._selection_code import (
    MAX_INLINE_VERTICES,
    SELECTIONS_FILE,
    apply_label_code,
    filter_rows_code,
    selection_mask,
)
from sclab.session import Session

from .test_processor import make_adata

_OLD_ANNDATA = tuple(map(int, anndata.__version__.split(".")[:2])) < (0, 12)

CODE = {"filter_rows": filter_rows_code, "apply_label": apply_label_code}
LASSO = [[-1.0, -1.0], [1.5, -0.5], [1.0, 1.5], [-0.5, 1.0]]


def original() -> anndata.AnnData:
    adata = make_adata()
    rng = np.random.default_rng(0)
    adata.obsm["X_umap"] = rng.normal(size=(adata.n_obs, 2))
    return adata


@pytest.fixture
def dash() -> SCLabDashboard:
    d = SCLabDashboard(original())
    d.plotter.controls.data_key.value = "X_umap"
    assert d.plotter.controls.n_dimensions.value == "2D"
    return d


def plot_select(dash, selections: list[dict], inside: np.ndarray):
    """What the frontend sends on a box/lasso: selectedpoints, then a relayout."""
    names = set(dash.dataset.adata.obs_names[inside])
    plotter = dash.plotter
    for trace, rows in zip(plotter.g.data, plotter._trace_rows):
        if rows is not None:
            ids = plotter._rows[rows]
            trace.selectedpoints = [i for i, n in enumerate(ids) if n in names]
    dash.plotter.g._js2py_relayout = {
        "relayout_data": {"selections": selections},
        "source_view_id": "test",
    }


def rect(x, y) -> dict:
    return {"type": "rect", "x0": x[1], "x1": x[0], "y0": y[0], "y1": y[1]}


def box(dash, x, y):
    # selectedpoints stay empty: as for lassos, they may lag behind the relayout
    none = np.zeros(dash.dataset.adata.n_obs, bool)
    plot_select(dash, [{**rect(x, y), "xref": "x", "yref": "y"}], none)


def lasso(dash, polygon=LASSO, inside=None):
    if inside is None:
        inside = np.zeros(dash.dataset.adata.n_obs, bool)
    path = "M" + "L".join(f"{x},{y}" for x, y in polygon) + "Z"
    plot_select(dash, [{"type": "path", "path": path}], inside)


def emitted_code(dash) -> str:
    entries = dash.processor.step_history
    return "\n".join(CODE[e["step"]](e["params"]) for e in entries)


def run_code(code: str, selections: dict) -> anndata.AnnData:
    saved = original()  # what the dashboard saved: its uns holds long polygons, masks
    saved.uns["sclab"] = {"selections": selections}
    with tempfile.TemporaryDirectory() as tmp:
        path = f"{tmp}/saved.h5ad"
        saved.write_h5ad(path)
        code = code.replace(f'"{SELECTIONS_FILE}"', f'"{path}"')
        namespace = {"adata": original(), "np": np, "pd": pd, "sclab": sclab}
        exec(code, namespace)
    return namespace["adata"]


def assert_reproduced(dash, label_columns=()) -> anndata.AnnData:
    adata = dash.dataset.adata
    result = run_code(emitted_code(dash), adata.uns["sclab"].get("selections", {}))
    assert result.obs_names.tolist() == adata.obs_names.tolist()
    for column in label_columns:
        pd.testing.assert_series_equal(result.obs[column], adata.obs[column])
    return result


def keep(dash):
    n_hist = len(dash.processor.step_history)
    dash.processor.dspr_keep_selected_click_callback()
    assert len(dash.processor.step_history) == n_hist + 1
    entry = dash.processor.step_history[-1]
    assert entry["status"] == "success", entry["error"]
    return entry["params"]


def label(dash, column, value, new=True):
    lab = dash.processor.selection_labeling_controls_dict
    lab["create_new_key_checkbox"].value = not new
    lab["create_new_key_checkbox"].value = new  # refreshes the key options
    key, val = (
        ("new_medatadata_key", "new_label")
        if new
        else ("existing_metadata_key", "existing_label")
    )
    lab[key].value = column
    lab[val].value = value
    dash.processor.dspr_apply_label_click_callback()
    entry = dash.processor.step_history[-1]
    assert entry["step"] == "apply_label" and entry["status"] == "success"
    return entry["params"]


def test_category_filter(dash):
    dash.processor.selection_controls_dict["cat"].value = ("a", "c")
    params = keep(dash)
    assert params == {"filters": {"cat": {"isin": ["a", "c"]}}, "n": 20}
    assert 'adata.obs["cat"].isin(["a", "c"])' in emitted_code(dash)
    assert_reproduced(dash)


def test_numeric_ranges_are_inclusive(dash):
    c = dash.processor.selection_controls_dict
    c["num_i"].value = (5, 30)
    c["num_f"].value = (2.0, 6.5)
    params = keep(dash)
    assert params["filters"] == {
        "num_f": {"between": [2.0, 6.5]},
        "num_i": {"between": [5, 30]},
    }
    assert 'adata.obs["num_i"].between(5, 30)' in emitted_code(dash)
    assert_reproduced(dash)


def test_bool_filter_drop(dash):
    dash.processor.selection_controls_dict["flag"].value = (True,)
    dash.processor.dspr_drop_selected_click_callback()
    assert dash.processor.step_history[-1]["params"]["drop"] is True
    assert dash.dataset.adata.n_obs == 20 and not dash.dataset.adata.obs["flag"].any()
    assert "adata = adata[~mask].copy()" in emitted_code(dash)
    assert_reproduced(dash)


def test_box(dash):
    box(dash, x=(-0.5, 1.0), y=(-1.0, 0.8))
    params = keep(dash)
    assert params["shape"] == {
        "id": "sel1",
        "type": "box",
        "basis": "X_umap",
        "dims": [0, 1],
        "x": [-0.5, 1.0],
        "y": [-1.0, 0.8],
    }
    code = emitted_code(dash)
    assert 'select_box(adata, "X_umap", x=(-0.5, 1.0), y=(-1.0, 0.8))' in code
    assert "read_adata" not in code  # a box is written out in full
    assert_reproduced(dash)


def test_box_label_on_existing_column(dash):
    box(dash, x=(-2.0, 0.0), y=(-2.0, 2.0))
    label(dash, "cat", "a", new=False)  # existing category
    box(dash, x=(0.0, 2.0), y=(-2.0, 2.0))
    params = label(dash, "cat", "new", new=True)  # same key: adds a category
    assert params["shape"]["id"] == "sel2" and params["label"] == "new"
    assert_reproduced(dash, ["cat"])


def test_lasso_keep_and_label(dash):
    lasso(dash)
    params = label(dash, "lab", "inside")
    assert params["shape"]["type"] == "lasso" and params["shape"]["polygon"] == LASSO
    keep(dash)  # same lasso: the stored shape is reused
    assert list(dash.dataset.adata.uns["sclab"]["selections"]) == ["sel1"]
    code = emitted_code(dash)
    assert "polygon = [\n    [-1.0, -1.0],\n" in code  # short: inlined
    assert "read_adata" not in code
    result = assert_reproduced(dash, ["lab"])
    assert (result.obs["lab"] == "inside").all()


def test_long_lasso_is_read_from_the_saved_adata(dash):
    t = np.linspace(0, 2 * np.pi, MAX_INLINE_VERTICES + 5, endpoint=False)
    lasso(dash, np.c_[1.5 * np.cos(t), 1.5 * np.sin(t)].round(3).tolist())
    label(dash, "lab", "inside")
    code = emitted_code(dash)
    assert f"# lasso with {len(t)} vertices" in code
    assert '.uns["sclab"]["selections"]["sel1"]["polygon"]' in code
    assert code.count("read_adata") == 1 and SELECTIONS_FILE in code
    result = assert_reproduced(dash, ["lab"])
    assert (result.obs["lab"] == "inside").sum() > 0


def test_filters_intersect_lasso(dash):
    dash.processor.selection_controls_dict["cat"].value = ("a", "b")
    lasso(dash)
    xy = original().obsm["X_umap"]
    expected = Path(LASSO).contains_points(xy) & original().obs["cat"].isin(["a", "b"])
    assert dash.dataset.selected_rows_mask.tolist() == expected.tolist()
    params = keep(dash)
    assert params["filters"] == {"cat": {"isin": ["a", "b"]}} and "shape" in params
    assert params["n"] == expected.sum() > 0
    code = emitted_code(dash)
    assert (
        'mask = adata.obs["cat"].isin(["a", "b"])\nmask &= sclab.tools.select_p' in code
    )
    assert_reproduced(dash)


def test_point_picks_are_recorded_as_a_mask(dash):
    picked = ["c03", "c07", "c11"]
    dash.dataset.selected_rows = pd.Index(picked)  # e.g. set by code
    params = keep(dash)
    assert params["n"] == 3 and params["mask"]["id"] == "sel1"
    assert params["mask"]["n_obs"] == 40 and set(params) == {"mask", "n"}
    stored = dash.dataset.adata.uns["sclab"]["selections"]["sel1"]
    assert stored["type"] == "mask" and stored["mask"].dtype == bool
    assert dash.dataset.adata.obs_names.tolist() == picked
    assert_reproduced(dash)


def test_several_selections_fall_back_to_mask(dash):
    # no single shape: the traces' selectedpoints are used, recorded as a mask
    inside = np.zeros(40, dtype=bool)
    inside[:5] = True
    plot_select(dash, [rect((-9, 0), (-9, 9)), rect((0, 9), (-9, 9))], inside)
    assert dash.processor._plot_shape is None
    params = keep(dash)
    assert set(params) == {"mask", "n"} and params["n"] == 5
    assert_reproduced(dash)


def test_box_on_obs_columns(dash):
    ctrl = dash.plotter.controls
    ctrl.data_key.value = "metadata"
    ctrl.selected_axes.children[0].value = "num_f"
    ctrl.selected_axes.children[1].value = "num_i"
    obs = dash.dataset.adata.obs
    inside = (
        obs["num_f"].between(1, 5).to_numpy() & obs["num_i"].between(0, 15).to_numpy()
    )
    plot_select(dash, [rect((1, 5), (0, 15))], np.zeros(40, bool))
    params = keep(dash)
    assert params["n"] == inside.sum() > 0
    assert (
        params["shape"]["dims"] == ["num_f", "num_i"] and "basis" not in params["shape"]
    )
    assert (
        "select_box(\n    adata,\n    None,\n    x=(1.0, 5.0),\n    y=(0.0, 15.0),\n"
        '    dims=("num_f", "num_i"),\n)' in emitted_code(dash)
    )
    assert_reproduced(dash)


def test_log_axes_selection_has_no_shape(dash):
    dash.plotter.controls.log_axes.children[0].value = True
    inside = np.zeros(40, dtype=bool)
    inside[np.flatnonzero(original().obsm["X_umap"][:, 0] > 0)[:2]] = True  # plotted
    lasso(dash, inside=inside)
    assert len(dash.processor._plot_selection) == 2
    assert dash.processor._plot_shape is None
    params = keep(dash)
    assert params["mask"]["id"] == "sel1" and params["n"] == 2


def test_keep_without_selection_does_nothing(dash):
    dash.processor.dspr_keep_selected_click_callback()
    assert dash.dataset.adata.n_obs == 40 and not dash.processor.step_history


def test_sequence_of_steps_and_h5ad_round_trip(dash, tmp_path):
    dash.processor.selection_controls_dict["cat"].value = ("a", "b", "c")
    keep(dash)
    dash.processor.dspr_clear_selection_click_callback()
    lasso(dash)
    label(dash, "lab", "L")
    dash.dataset.selected_rows = dash.dataset.adata.obs_names[::2]
    dash.processor.dspr_drop_selected_click_callback()

    path = tmp_path / "a.h5ad"
    dash.dataset.adata.write_h5ad(path)
    read = anndata.read_h5ad(path)
    selections = read.uns["sclab"]["selections"]
    assert set(selections) == {"sel1", "sel2"}
    np.testing.assert_array_equal(
        selections["sel1"]["polygon"],
        dash.dataset.adata.uns["sclab"]["selections"]["sel1"]["polygon"],
    )
    result = run_code(emitted_code(dash), selections)
    assert result.obs_names.tolist() == read.obs_names.tolist()
    pd.testing.assert_series_equal(result.obs["lab"], read.obs["lab"])


def test_history_file_replay_and_count_check(dash, tmp_path, caplog):
    dash.processor.selection_controls_dict["num_i"].value = (0, 30)
    lasso(dash)
    keep(dash)
    path = tmp_path / "history.json"
    dash.processor.save_step_history(path)

    d2 = SCLabDashboard(original())
    d2.processor.load_step_history(path)
    d2.processor.apply_step_history()  # shape geometry travels in the params
    assert d2.dataset.adata.obs_names.equals(dash.dataset.adata.obs_names)
    assert emitted_code(d2) == emitted_code(dash)
    assert_reproduced(d2)  # the replay stored the lasso in uns for the code

    other = original()
    other.obs["num_i"] = other.obs["num_i"][::-1].to_numpy()
    d3 = SCLabDashboard(other)
    d3.processor.load_step_history(path)
    with caplog.at_level(logging.WARNING), pytest.warns(UserWarning) as record:
        d3.processor.apply_step_history()
    assert "recorded" in caplog.text
    messages = [str(w.message) for w in record if "Selection matched" in str(w.message)]
    assert len(messages) == 1
    assert re.match(
        r"Replay step \d+/\d+ \(.+\): Selection matched \d+ cells, recorded \d+; "
        "replay continued",
        messages[0],
    )
    assert d3.processor.step_history[-1]["status"] == "success"  # not fatal


def test_legacy_entries_and_mask_without_uns(dash, tmp_path):
    assert filter_rows_code({"index": ["c00"]}).startswith("# filter_rows:")
    assert apply_label_code({"index": ["c00"], "column": "a", "label": "b"})[0] == "#"
    dash.dataset.selected_rows = pd.Index(["c00", "c01"])
    keep(dash)
    path = tmp_path / "history.json"
    dash.processor.save_step_history(path)
    d2 = SCLabDashboard(original())  # its uns lacks the mask: the entry carries it
    d2.processor.load_step_history(path)
    d2.processor.apply_step_history()
    assert d2.dataset.adata.obs_names.tolist() == ["c00", "c01"]
    assert d2.processor.step_history[-1]["status"] == "success"


def test_label_on_bool_column(dash):
    dash.processor.selection_controls_dict["batch"].value = ("b1",)
    label(dash, "flag", True, new=False)
    label(dash, "flag", False, new=False)  # False is a label, not "clear"
    flag = dash.dataset.adata.obs["flag"]
    assert (
        flag.dtype == bool and not flag[dash.dataset.adata.obs["batch"] == "b1"].any()
    )
    assert_reproduced(dash, ["flag"])
    label(dash, "flag", "", new=False)  # clearing makes the column nullable
    assert str(dash.dataset.adata.obs["flag"].dtype) == "boolean"
    assert_reproduced(dash, ["flag"])


def test_long_isin_filter_is_wrapped():
    adata = anndata.AnnData(np.zeros((60, 1)))
    names = [f"a_rather_long_cluster_name_{i}" for i in range(60)]
    adata.obs["cluster_name"] = names
    code = filter_rows_code({"filters": {"cluster_name": {"isin": names[::2]}}})
    assert all(len(line) < 100 for line in code.splitlines())
    assert len(code.splitlines()) > 30  # one value per line
    namespace = {"adata": adata, "np": np, "pd": pd, "sclab": sclab}
    exec(code, namespace)
    assert namespace["adata"].obs_names.tolist() == adata.obs_names[::2].tolist()


OPS = {
    "not_in": ("cat", {"not_in": ["a", "c"]}, lambda o: ~o.cat.isin(["a", "c"])),
    "ge": ("num_f", {"ge": 5.0}, lambda o: o.num_f >= 5.0),
    "le": ("num_i", {"le": 9}, lambda o: o.num_i <= 9),
}


def embedded(sid, mask) -> dict:
    bits = base64.b64encode(np.packbits(mask).tobytes()).decode()
    return {"id": sid, "n_obs": len(mask), "bits": bits}


def save(session, tmp_path):
    session.processor.save_step_history(tmp_path / "h.json")
    return tmp_path / "h.json"


@pytest.mark.parametrize("op", OPS)
def test_new_filter_ops_mask_code_and_replay(op, tmp_path):
    column, f, expected = OPS[op]
    adata = original()
    want = expected(adata.obs).to_numpy()
    np.testing.assert_array_equal(selection_mask(adata, {column: f}), want)
    assert want.sum() not in (0, adata.n_obs)

    session = Session(original())
    params = {"filters": {column: f}, "n": int(want.sum()), "drop": True}
    entry = session.run("filter_rows", params)
    assert entry["status"] == "success" and entry["params"] == params
    assert session.adata.obs_names.tolist() == adata.obs_names[~want].tolist()
    code = filter_rows_code(params)
    assert run_code(code, {}).obs_names.tolist() == session.adata.obs_names.tolist()

    replayed = Session(original())
    replayed.processor.load_step_history(save(session, tmp_path))
    replayed.processor.apply_step_history()
    assert replayed.adata.obs_names.tolist() == session.adata.obs_names.tolist()


def test_new_ops_codegen_text():
    code = filter_rows_code(
        {"filters": {"cat": {"not_in": ["a"]}, "x": {"ge": 1.5}, "y": {"le": 2}}}
    )
    assert code.splitlines()[:3] == [
        'mask = ~adata.obs["cat"].isin(["a"])',
        'mask &= adata.obs["x"] >= 1.5',
        'mask &= adata.obs["y"] <= 2',
    ]
    with pytest.raises(ValueError, match="no op"):
        selection_mask(original(), {"num_i": {"gt": 1}})


def test_store_selection_mask_records_and_replays(tmp_path):
    session = Session(original())
    n_obs = session.adata.n_obs
    picked = np.zeros(n_obs, bool)
    picked[[1, 5, 6, 30]] = True
    sid = session.store_selection(session.adata.obs_names[picked])  # by names
    assert sid == "sel1"
    assert session.store_selection(picked) == "sel2"  # by mask: the same
    np.testing.assert_array_equal(
        session.adata.uns["sclab"]["selections"]["sel1"]["mask"], picked
    )
    with pytest.raises(ValueError, match="shape"):
        session.store_selection(picked[:-1])
    with pytest.raises(ValueError, match="not in adata"):
        session.store_selection(["c01", "ghost"])

    params = {"mask": sid, "n": 4, "drop": True}
    entry = session.run("filter_rows", params)
    assert entry["params"] == {**params, "mask": embedded(sid, picked)}
    assert session.adata.n_obs == n_obs - 4
    assert not session.adata.obs_names.isin(["c01", "c05", "c06", "c30"]).any()

    code = filter_rows_code(params)
    assert "adata[~mask]" in code
    masks = {sid: {"mask": picked}}
    assert run_code(code, masks).obs_names.tolist() == session.adata.obs_names.tolist()

    # a replay on data carrying the stored mask matches exactly
    replay = Session(original())
    assert replay.store_selection(picked) == sid
    replay.processor.load_step_history(save(session, tmp_path))
    replay.processor.apply_step_history()
    assert replay.adata.obs_names.tolist() == session.adata.obs_names.tolist()


def test_selection_count():
    session = Session(original())
    n = session.adata.n_obs
    f = {"cat": {"isin": ["a"]}}
    assert session.selection_count(f) == {"selected": 10, "kept": 10, "reason": None}
    assert session.selection_count(f, drop=True) == {
        "selected": 10,
        "kept": n - 10,
        "reason": None,
    }
    assert session.selection_count({"num_i": {"ge": n}})["reason"] == "No cells left"
    every = {"num_i": {"ge": 0}}
    assert session.selection_count(every, drop=True) == {
        "selected": n,
        "kept": 0,
        "reason": "No cells left",
    }
    assert session.selection_count({"nope": {"ge": 1}}) == {
        "selected": 0,
        "kept": n,
        "reason": "column 'nope' not in adata.obs",
    }
    assert "sel9" in session.selection_count(mask="sel9")["reason"]


def test_selection_count_of_lazy_data_says_to_load_first(monkeypatch):
    session = Session(original())
    monkeypatch.setattr("sclab._io._lazy_store", lambda adata: object())
    count = session.selection_count({"cat": {"isin": ["a"]}})
    assert count == {"selected": 10, "kept": 10, "reason": LOAD_FIRST}
    with pytest.raises(ValueError, match=LOAD_FIRST):
        session.run("filter_rows", {"filters": {"cat": {"isin": ["a"]}}})
    assert session.adata.n_obs == 40 and session.history() == []


@pytest.mark.parametrize("drop", [False, True])
def test_empty_result_raises_and_changes_nothing(drop):
    session = Session(original())
    f = {"num_i": {"ge": 0 if drop else 100}}
    with pytest.raises(ValueError, match="No cells left"):
        session.run("filter_rows", {"filters": f, "drop": drop})
    assert session.history() == [] and session.adata.n_obs == 40
    # also below the Session (dashboard, replay): not an empty dataset
    with pytest.raises(ValueError, match="No cells left"):
        session.processor.filter_rows(index=[])
    assert session.adata.n_obs == 40


def test_apply_label_into_an_unsuitable_column_raises_first():
    session = Session(original())
    session.adata.obs["txt"] = "s"
    for column in ("num_f", "num_i", "txt"):
        before = session.adata.obs[column].copy()
        with pytest.raises(ValueError, match=f"column '{column}' is .*categorical"):
            session.dataset.apply_label(pd.Index(["c00"]), column, "x")
        pd.testing.assert_series_equal(session.adata.obs[column], before)


def masked_session():
    session = Session(original())
    picked = np.zeros(session.adata.n_obs, bool)
    picked[[1, 5, 6, 30]] = True
    return session, session.store_selection(picked), picked


def test_filter_rows_entry_with_mask_replays_without_uns(tmp_path):
    session, sid, picked = masked_session()
    entry = session.run("filter_rows", {"mask": sid, "n": 4})
    assert entry["params"]["mask"] == embedded(sid, picked)
    replay = Session(original())  # no uns selections
    assert "selections" not in replay.adata.uns.get("sclab", {})
    replay.processor.load_step_history(save(session, tmp_path))
    replay.processor.apply_step_history()
    assert replay.adata.obs_names.tolist() == ["c01", "c05", "c06", "c30"]
    assert replay.adata.obs_names.equals(session.adata.obs_names)
    # re-stored under its id, for the generated code
    stored = replay.adata.uns["sclab"]["selections"][sid]["mask"]
    np.testing.assert_array_equal(stored, picked)


def test_apply_label_entry_with_mask_replays_without_uns(tmp_path):
    session, sid, picked = masked_session()
    entry = session.run("apply_label", {"column": "pick", "label": "yes", "mask": sid})
    assert entry["params"]["mask"] == embedded(sid, picked)
    replay = Session(original())
    replay.processor.load_step_history(save(session, tmp_path))
    replay.processor.apply_step_history()
    pd.testing.assert_series_equal(replay.adata.obs["pick"], session.adata.obs["pick"])
    assert replay.adata.obs["pick"].notna().sum() == 4
    np.testing.assert_array_equal(
        replay.adata.uns["sclab"]["selections"][sid]["mask"], picked
    )


def test_mask_n_obs_mismatch_raises_and_string_id_still_replays():
    session, sid, picked = masked_session()
    recorded = embedded(sid, picked)
    other = Session(original()[:30].copy())
    with pytest.raises(ValueError, match="mask was made on 40 cells, data has 30"):
        other.run("filter_rows", {"mask": recorded})
    assert other.adata.n_obs == 30
    count = other.selection_count(mask=recorded)
    assert count["reason"] == "mask was made on 40 cells, data has 30"

    # a plain id, as older histories recorded it, reads the uns entry
    older = Session(original())
    assert older.store_selection(picked) == sid
    step = session.run("filter_rows", {"mask": sid})["step"]
    older.processor._loaded_step_history = [
        {"step": step, "params": {"mask": sid, "n": 4}, "status": "success"}
    ]
    older.processor.apply_step_history()
    assert older.adata.obs_names.tolist() == ["c01", "c05", "c06", "c30"]


def test_selection_count_of_a_stale_length_mask_gives_a_reason():
    session, sid, picked = masked_session()
    session.adata.uns["sclab"]["selections"][sid]["mask"] = picked[:30]
    count = session.selection_count(mask=sid)
    assert count == {
        "selected": 0,
        "kept": 40,
        "reason": "mask was made on 30 cells, data has 40",
    }
    with pytest.raises(ValueError, match="mask was made on 30 cells"):
        session.run("filter_rows", {"mask": sid})


UMAP0, UMAP1 = "obsm:X_umap:0", "obsm:X_umap:1"


def test_obsm_range_filters_count_and_one_axis():
    session = Session(original())
    umap = session.adata.obsm["X_umap"]
    box = {UMAP0: {"between": [-1.0, 1.0]}, UMAP1: {"ge": 0.0}}
    inside = (umap[:, 0] >= -1) & (umap[:, 0] <= 1) & (umap[:, 1] >= 0)
    assert 0 < inside.sum() < session.adata.n_obs
    n = int(inside.sum())
    assert session.selection_count(box) == {"selected": n, "kept": n, "reason": None}
    # one axis only
    one = session.selection_count({UMAP1: {"le": 0.5}})
    assert one["selected"] == int((umap[:, 1] <= 0.5).sum())
    # with an obs column filter, ANDed
    both = {**box, "cat": {"isin": ["a", "b"]}}
    cats = session.adata.obs["cat"].isin(["a", "b"]).to_numpy()
    assert session.selection_count(both)["selected"] == int((inside & cats).sum())


def test_obsm_filter_reasons():
    session = Session(original())
    n = session.adata.n_obs
    missing = session.selection_count({"obsm:X_pca:0": {"ge": 0}})
    assert missing == {
        "selected": 0,
        "kept": n,
        "reason": "Embedding 'X_pca' not found: run the earlier steps first",
    }
    reason = session.selection_count({"obsm:X_umap:2": {"ge": 0}})["reason"]
    assert reason == (
        "filter 'obsm:X_umap:2': dim 2 out of range, 'X_umap' has 2 dimensions "
        "(0 to 1)"
    )
    assert "use between, ge or le" in session.selection_count(
        {UMAP0: {"isin": [0.0]}}
    )["reason"]
    assert "expected 'obsm:<key>:<dim>'" in session.selection_count(
        {"obsm:X_umap": {"ge": 0}}
    )["reason"]
    with pytest.raises(ValueError, match="dim 2 out of range"):
        session.run("filter_rows", {"filters": {"obsm:X_umap:2": {"ge": 0}}})
    assert session.history() == [] and session.adata.n_obs == n


def test_obsm_filters_record_replay_and_code(tmp_path):
    session = Session(original())
    umap, cats = session.adata.obsm["X_umap"], session.adata.obs["cat"]
    filters = {
        "cat": {"not_in": ["d"]},
        UMAP0: {"between": [-1.0, 1.5]},
        UMAP1: {"le": 0.5},
    }
    x, y = umap[:, 0], umap[:, 1]
    want = ~cats.isin(["d"]).to_numpy() & (x >= -1.0) & (x <= 1.5) & (y <= 0.5)
    params = {"filters": filters, "n": int(want.sum())}
    entry = session.run("filter_rows", params)
    assert entry["status"] == "success" and entry["params"] == params
    assert session.history()[-1]["params"] == params
    expected = original().obs_names[want].tolist()
    assert session.adata.obs_names.tolist() == expected

    code = filter_rows_code(params)
    assert code.splitlines()[1] == (
        'mask &= pd.Series(np.asarray(adata.obsm["X_umap"])[:, 0], '
        "index=adata.obs_names).between(-1.0, 1.5)"
    )
    assert run_code(code, {}).obs_names.tolist() == expected
    # an obsm filter first: the code's mask starts as a Series too
    first = {"filters": {UMAP1: {"le": 0.5}, "cat": {"not_in": ["d"]}}}
    assert run_code(filter_rows_code(first), {}).obs_names.tolist() == (
        original().obs_names[(umap[:, 1] <= 0.5) & ~cats.isin(["d"])].tolist()
    )

    replayed = Session(original())
    replayed.processor.load_step_history(save(session, tmp_path))
    replayed.processor.apply_step_history()
    assert replayed.adata.obs_names.tolist() == expected

    # a replay on data without the embedding is refused, the data unchanged
    bare = original()
    del bare.obsm["X_umap"]
    refused = Session(bare)
    refused.processor.load_step_history(save(session, tmp_path))
    with pytest.raises(RuntimeError, match="Embedding 'X_umap' not found"):
        refused.processor.apply_step_history()
    assert refused.adata.n_obs == bare.n_obs


def with_missing() -> anndata.AnnData:
    adata = anndata.AnnData(np.zeros((5, 1)))
    adata.obs_names = [f"c{i}" for i in range(5)]
    # the labels "NA" and "nan" are values; only cells 3 and 4 are missing
    text = ["NA", "nan", "x", None, None]
    adata.obs["cat"] = pd.Categorical(text)
    adata.obs["text"] = pd.Series(text, adata.obs_names, dtype=object)
    adata.obs["flag"] = pd.array([True, False, True, None, None], dtype="boolean")
    adata.obs["num"] = [0.0, 1.0, 2.0, np.nan, np.nan]
    return adata


MISSING = np.array([False, False, False, True, True])


@pytest.mark.parametrize("column", ["cat", "text", "flag", "num"])
@pytest.mark.parametrize("op", ["isna", "notna"])
def test_na_filter_mask_and_code(column, op):
    want = MISSING if op == "isna" else ~MISSING
    f = {column: {op: True}}
    np.testing.assert_array_equal(selection_mask(with_missing(), f), want)
    code = filter_rows_code({"filters": f})
    assert code.splitlines()[0] == f'mask = adata.obs["{column}"].{op}()'
    namespace = {"adata": with_missing()}
    exec(code, namespace)
    assert namespace["adata"].obs_names.tolist() == with_missing().obs_names[want].tolist()


@pytest.mark.parametrize("column", ["cat", "text"])
@pytest.mark.parametrize("label", ["NA", "nan"])
def test_a_category_named_na_is_not_missing(column, label):
    adata = with_missing()
    named = selection_mask(adata, {column: {"isin": [label]}})
    np.testing.assert_array_equal(named, np.array(adata.obs["text"] == label))
    assert named.sum() == 1
    assert not (named & selection_mask(adata, {column: {"isna": True}})).any()
    assert selection_mask(adata, {column: {"notna": True}})[named].all()


@pytest.mark.parametrize("op", ["isna", "notna"])
@pytest.mark.parametrize("value", [False, None, "x", []])
def test_na_filter_takes_no_other_value(op, value):
    f = {"num": {op: value}}
    with pytest.raises(ValueError, match="takes only true"):
        selection_mask(with_missing(), f)
    with pytest.raises(ValueError, match="takes only true"):
        filter_rows_code({"filters": f})


def test_na_filters_record_h5ad_round_trip_and_replay(tmp_path):
    session = Session(with_missing())
    params = {"filters": {"cat": {"isna": True}, "num": {"isna": True}}, "n": 2}
    entry = session.run("filter_rows", params)
    assert entry["status"] == "success" and entry["params"] == params
    assert session.adata.obs_names.tolist() == ["c3", "c4"]

    path = tmp_path / "kept.h5ad"
    del session.adata.obs["text"]  # h5ad cannot write None in an object column
    session.adata.write_h5ad(path)
    history = Session(anndata.read_h5ad(path)).history()
    assert history[-1]["params"] == params

    replayed = Session(with_missing())
    replayed.replay(history)
    assert replayed.adata.obs_names.tolist() == ["c3", "c4"]


def test_na_filter_slot_of_a_workflow():
    workflow = workflows.load(
        'name = "na"\n[[steps]]\nstep = "filter_rows"\n'
        "defaults = { filters = { cat = { isna = true } } }\n"
    )
    session = Session(with_missing(), workflow=workflow)
    state = session.panel_state("filter_rows")
    assert state["selected"] == 2
    assert state["columns"] == [
        {"column": "cat", "op": "isna", "value": True, "default": True}
    ]
    control = SCLabDashboard(with_missing()).processor._filter_column_control
    assert control("filter_rows", state["columns"][0]).value == "cat is NA"


@pytest.mark.parametrize(
    "column, values, hits",
    [
        ("cat", ["NA"], [0]),
        ("cat", [], []),
        ("text", ["nan", "x"], [1, 2]),
        ("text", [], []),
        ("flag", [False], [1]),
        ("flag", [], []),
        ("num", [0.0, 2.0], [0, 2]),
        ("num", [], []),
    ],
)
def test_isin_na_mask_and_code(column, values, hits):
    if column == "flag" and _OLD_ANNDATA:
        # anndata < 0.12 can't index with a nullable-boolean mask, which
        # isin on a nullable-boolean column gives (plain isin too)
        pytest.skip("anndata < 0.12 rejects nullable-boolean masks")
    plain = np.isin(np.arange(5), hits)
    for na, want in [(True, plain | MISSING), (False, plain)]:
        f = {column: {"isin": values, "na": na}}
        np.testing.assert_array_equal(selection_mask(with_missing(), f), want)
        namespace = {"adata": with_missing()}
        exec(filter_rows_code({"filters": f}), namespace)
        kept = namespace["adata"].obs_names.tolist()
        assert kept == with_missing().obs_names[want].tolist()


def test_isin_na_code():
    f = {"leiden": {"isin": [1, 3], "na": True}}
    assert filter_rows_code({"filters": f}).splitlines()[0] == (
        'mask = adata.obs["leiden"].isin([1, 3]) | adata.obs["leiden"].isna()'
    )
    long = {"leiden": {"isin": list(range(40)), "na": True}}
    assert ') | adata.obs["leiden"].isna()\n' in filter_rows_code({"filters": long})


@pytest.mark.parametrize(
    "f",
    [
        {"not_in": [1], "na": True},
        {"between": [0, 1], "na": True},
        {"ge": 1, "na": False},
        {"isna": True, "na": True},
        {"isin": [1], "between": [0, 1], "na": True},
        {"na": True},
        {"isin": [1], "na": 1},
        {"isin": [1], "na": "true"},
        {"isin": [1], "na": None},
    ],
)
def test_na_only_as_a_bool_beside_isin(f):
    filters = {"num": f}
    with pytest.raises(ValueError, match="with isin only"):
        selection_mask(with_missing(), filters)
    with pytest.raises(ValueError, match="with isin only"):
        filter_rows_code({"filters": filters})
    assert workflows._check_selection("filters", filters)


def test_isin_na_records_h5ad_round_trip_and_replay(tmp_path):
    session = Session(with_missing())
    params = {"filters": {"num": {"isin": [1.0], "na": True}}, "n": 3}
    entry = session.run("filter_rows", params)
    assert entry["status"] == "success" and entry["params"] == params
    assert session.adata.obs_names.tolist() == ["c1", "c3", "c4"]

    path = tmp_path / "kept.h5ad"
    del session.adata.obs["text"]  # h5ad cannot write None in an object column
    session.adata.write_h5ad(path)
    history = Session(anndata.read_h5ad(path)).history()
    assert history[-1]["params"]["filters"]["num"]["na"]

    replayed = Session(with_missing())
    replayed.replay(history)
    assert replayed.adata.obs_names.tolist() == ["c1", "c3", "c4"]


def test_isin_na_slot_of_a_workflow():
    workflow = workflows.load(
        'name = "na"\n[[steps]]\nstep = "filter_rows"\n'
        'defaults = { filters = { cat = { isin = ["x"], na = true } } }\n'
    )
    assert not workflow.validate()
    session = Session(with_missing(), workflow=workflow)
    state = session.panel_state("filter_rows")
    assert state["selected"] == 3
    assert state["columns"] == [
        {
            "column": "cat",
            "op": "isin",
            "value": ["x"],
            "default": ["x"],
            "na": True,
            "options": ["NA", "nan", "x"],
        }
    ]

    processor = SCLabDashboard(with_missing(), workflow=workflow).processor
    control = processor._filter_column_control("filter_rows", state["columns"][0])
    assert control.description == "cat in x or NA"
    control.value = ("NA", "x")
    assert control.description == "cat in NA, x or NA"
    edited = processor.filter_slot_state("filter_rows")
    assert edited["params"]["filters"]["value"]["cat"]["na"] is True
    assert edited["selected"] == 4
    control.value = ()
    assert control.description == "cat is NA"
    assert processor.filter_slot_state("filter_rows")["selected"] == 2


@pytest.mark.parametrize("step", ["keep", "drop", "label"])
@pytest.mark.parametrize("f", [{"ge": 1}, {"le": 1}, {"between": [0, 1]}], ids=str)
@pytest.mark.parametrize("dtype", ["Int64", "Float64"])
def test_range_filter_on_nullable_column_code(dtype, f, step):
    """A comparison is NA where a nullable column is missing: the code takes it
    as not selected, as the dashboard does."""

    def data():
        adata = with_missing()
        adata.obs["n"] = pd.array([0, 1, 2, None, None], dtype=dtype)
        return adata

    session = Session(data())
    params = {"filters": {"n": f}}
    if step == "label":
        params |= {"column": "pick", "label": "yes"}
        entry = session.run("apply_label", params)
    else:
        params["drop"] = step == "drop"
        entry = session.run("filter_rows", params)
    assert entry["status"] == "success", entry["error"]

    code = (apply_label_code if step == "label" else filter_rows_code)(params)
    namespace = {"adata": data(), "np": np, "pd": pd}
    exec(code, namespace)
    result = namespace["adata"]
    assert result.obs_names.tolist() == session.adata.obs_names.tolist()
    if step == "label":
        pd.testing.assert_series_equal(result.obs["pick"], session.adata.obs["pick"])
    # as Guided Pseudotime's code takes a selection's mask
    exec("\n".join([*session.mask_lines(params), "np.array(mask, dtype=bool)"]), namespace)


# ---- "not": negated selections ----------------------------------------------


def not_data() -> anndata.AnnData:
    """``original`` plus a nullable int (5 missing) and a nullable bool column."""
    adata = original()
    ints = pd.array(np.arange(40), dtype="Int64")
    ints[::8] = pd.NA
    adata.obs["ni"] = ints
    flags = pd.array([True, False, None, True] * 10, dtype="boolean")
    adata.obs["nb"] = flags
    return adata


def lasso_shape(sid="s1", polygon=LASSO) -> dict:
    return {
        "id": sid,
        "type": "lasso",
        "basis": "X_umap",
        "dims": [0, 1],
        "polygon": polygon,
    }


def inside(polygon=LASSO) -> np.ndarray:
    return Path(polygon).contains_points(original().obsm["X_umap"])


def test_not_mask_and_code():
    obs = not_data().obs
    cat_a = obs["cat"].isin(["a"]).to_numpy()
    low = (obs["ni"] <= 20).to_numpy(dtype=bool, na_value=False)
    true = obs["nb"].isin([True]).to_numpy(dtype=bool)
    box = {"id": "b", "type": "box", "basis": "X_umap", "dims": [0, 1], "x": [0, 9]}
    right = original().obsm["X_umap"][:, 0] >= 0
    square = [[-9.0, -9.0], [9.0, -9.0], [9.0, 0.0], [-9.0, 0.0]]
    is_a, le = {"isin": ["a"]}, {"le": 20}
    cases = [
        ({"not": {"filters": {"cat": is_a}}}, ~cat_a),
        ({"not": {"filters": {"ni": le}}}, ~low),  # missing: picked
        ({"not": {"filters": {"nb": {"isin": [True]}}}}, ~true),
        (
            {"not": {"filters": {"ni": {"between": [0, 20]}, "cat": is_a}}},
            ~(low & cat_a),
        ),
        ({"filters": {"cat": is_a}, "not": {"shape": box}}, cat_a & ~right),
        (
            {"not": {"shape": lasso_shape(), "filters": {"cat": is_a}}},
            ~(inside() & cat_a),
        ),
        ({"not": {"not": {"filters": {"ni": le}}}}, low),
        (  # a polygon at every level, under its own name
            {
                "shape": lasso_shape("s1"),
                "not": {
                    "shape": lasso_shape("s2", square),
                    "not": {
                        "shape": lasso_shape("s3", square[::-1]),
                        "not": {"filters": {"cat": is_a}},
                    },
                },
            },
            inside() & ~(inside(square) & ~(inside(square) & ~cat_a)),
        ),
    ]
    for selection, want in cases:
        np.testing.assert_array_equal(
            selection_mask(not_data(), **selection), want, err_msg=str(selection)
        )
        for drop in (False, True):
            namespace = {"adata": not_data(), "np": np, "pd": pd, "sclab": sclab}
            exec(filter_rows_code({**selection, "drop": drop}), namespace)
            kept = not_data().obs_names[want != drop].tolist()
            assert namespace["adata"].obs_names.tolist() == kept, selection
    code = filter_rows_code(cases[-1][0])
    for name in ("polygon", "not_polygon", "not_not_polygon"):
        assert code.index(f"{name} = [") < code.index(f"{name})")


def test_not_long_polygon_and_mask_code():
    n = MAX_INLINE_VERTICES + 4
    angle = np.linspace(0, 2 * np.pi, n, endpoint=False)
    circle = np.c_[np.cos(angle), np.sin(angle)].tolist()
    picked = np.arange(40) % 3 == 0
    selection = {"not": {"shape": lasso_shape("s9", circle), "mask": "sel1"}}
    adata = original()
    adata.uns["sclab"] = {"selections": {"sel1": {"type": "mask", "mask": picked}}}
    want = ~(inside(circle) & picked)
    np.testing.assert_array_equal(selection_mask(adata, **selection), want)
    saved = {"s9": {"polygon": np.array(circle)}, "sel1": {"mask": picked}}
    kept = run_code(filter_rows_code(selection), saved).obs_names.tolist()
    assert kept == original().obs_names[want].tolist()


@pytest.mark.parametrize("step", ["filter_rows", "apply_label"])
def test_not_record_h5ad_round_trip_and_replay(step, tmp_path):
    session = Session(original())
    picked = np.arange(40) % 2 == 0
    sid = session.store_selection(picked)
    cat_a = session.adata.obs["cat"].isin(["a"]).to_numpy()
    want = cat_a | ~(picked & inside())  # not (not cat a, picked, in the lasso)
    not_a = {"filters": {"cat": {"isin": ["a"]}}}
    nested = {"mask": sid, "shape": lasso_shape(), "not": not_a}
    selection = {"not": nested}
    assert session.selection_count(**selection)["selected"] == want.sum()
    np.testing.assert_array_equal(session.selection_mask(**selection), want)
    assert session.mask_lines(selection)[-1].startswith("mask = ~(")

    column = {"column": "pick", "label": "yes"} if step == "apply_label" else {}
    entry = session.run(step, {**column, **selection, "n": int(want.sum())})
    assert entry["status"] == "success", entry["error"]
    assert entry["params"]["not"] == {**nested, "mask": embedded(sid, picked)}

    path = tmp_path / "done.h5ad"
    session.adata.write_h5ad(path)
    history = Session(anndata.read_h5ad(path)).history()
    assert history[-1]["params"] == entry["params"]

    replayed = Session(original())  # no uns selections: the history alone
    replayed.replay(history)
    assert replayed.adata.obs_names.tolist() == session.adata.obs_names.tolist()
    if step == "apply_label":
        pd.testing.assert_series_equal(
            replayed.adata.obs["pick"], session.adata.obs["pick"]
        )
    else:
        assert session.adata.obs_names.tolist() == original().obs_names[want].tolist()
    stored = replayed.adata.uns["sclab"]["selections"]
    np.testing.assert_array_equal(stored[sid]["mask"], picked)
    assert stored["s1"]["type"] == "lasso"

    # a hand-written entry with the stored id replays too
    by_id = {**entry["params"], "not": nested}
    other = Session(original())
    other.store_selection(picked)
    other.replay([{"step": entry["step"], "params": by_id, "status": "success"}])
    assert other.adata.obs_names.tolist() == session.adata.obs_names.tolist()


@pytest.mark.parametrize("step", ["filter_rows", "apply_label"])
def test_replay_ignores_unknown_params_of_selection_steps(step):
    """A history may hold params this version does not know: dropped on replay."""
    column = {"column": "pick", "label": "yes"} if step == "apply_label" else {}
    params = {**column, "not": {"filters": {"cat": {"isin": ["a"]}}}, "n": 30}
    old = {"step": step, "params": {**params, "gone": 1}, "status": "success"}
    session = Session(original())
    session.replay([old])
    assert session.history()[-1]["params"] == params
    with pytest.raises(TypeError, match="unexpected keyword"):  # a direct call
        session.processor.filter_rows(gone=1)


@pytest.mark.parametrize(
    "inner", [{}, {"filters": {}}, {"not": {}}, {"filter": {"cat": {}}}, "cat", []]
)
def test_not_must_be_a_selection(inner):
    session = Session(original())
    selection = {"not": inner}
    with pytest.raises(ValueError, match="not: takes a selection"):
        session.selection_mask(**selection)
    with pytest.raises(ValueError, match="not: takes a selection"):
        filter_rows_code(selection)
    assert "not: takes a selection" in session.selection_count(**selection)["reason"]
    with pytest.raises(ValueError, match="not: takes a selection"):
        session.run("filter_rows", selection)
    assert session.history() == [] and session.adata.n_obs == 40


def test_unknown_selection_keyword():
    with pytest.raises(TypeError, match="unexpected keyword"):
        Session(original()).selection_mask(nt={"filters": {}})


def test_not_text():
    selection = {
        "shape": lasso_shape(),
        "filters": {"leiden": {"isin": [3]}},
        "not": {"filters": {"x": {"ge": 1.0000000000000002}, "y": {"gt": 1}}},
    }
    text = "not (lasso on UMAP · leiden = 3 · not (x ≥ 1 · y {'gt': 1}))"
    assert format_params({"not": selection, "n": 2}) == f"{text}, n=2"
    assert "not=" in format_params({"not": {"shape": 3}})  # a failed step's
    # a filtered column named "not" is not a negation
    assert format_params({"filters": {"not": {"isin": [1]}}}) == (
        "filters={not={isin=(1)}}"
    )


def test_not_slot_of_a_workflow():
    toml = (
        'name = "n"\n[[steps]]\nstep = "filter_rows"\ndefaults = { not = '
        '{ filters = { cat = { isin = ["a"] } }, not = { filters = '
        "{ num_i = { ge = 20 } } } } }\n"
    )
    workflow = workflows.load(toml)
    assert workflow.errors() == []
    assert workflows.load(workflow.to_toml()).to_dict() == workflow.to_dict()
    session = Session(original(), workflow=workflow)
    obs = session.adata.obs
    want = ~(obs["cat"].isin(["a"]) & ~(obs["num_i"] >= 20))
    state = session.panel_state("filter_rows")
    assert state["selected"] == want.sum() and state["columns"] == []

    dash = SCLabDashboard(original(), workflow=workflow)
    columns = dash.processor._filter_slot_panel("filter_rows").children[1]
    assert [c.value for c in columns.children] == ["not (cat = a · not (num_i ≥ 20))"]

    entry = session.run("filter_rows", slot="filter_rows")
    assert entry["params"]["not"] == workflow.steps[0].defaults["not"]
    assert session.adata.obs_names.tolist() == obs.index[want].tolist()


@pytest.mark.parametrize(
    "value",
    [
        {},
        {"filters": {}},
        {"filter": 1},
        {"shape": 3},
        {"filters": {"cat": {"gt": 1}}},
        {"not": {}},
        {"not": {"not": {"filters": {"cat": {"isin": 1}}}}},
    ],
)
def test_not_workflow_defaults_errors(value):
    bad = workflows.Workflow(name="w")
    bad.add_slot("filter_rows", defaults={"not": value})
    assert [p["field"] for p in bad.errors()] == ["defaults.not"]
