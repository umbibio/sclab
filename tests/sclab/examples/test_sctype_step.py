"""The scType step and its marker files: read_markers / describe_markers for
each format, headless runs, history (sha256), replay and generated code."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from sclab.dataset.processor import schema
from sclab.methods import ScType
from sclab.preprocess import neighbors
from sclab.session import Session
from sclab.tools.labeling.sctype import classify_cells, describe_markers, read_markers

from ..dataset.test_codegen import assert_same_adata, exec_code

STEP = "Cell type (scType)"
TYPES = ["A", "B"]
N_PER = 60


@pytest.fixture
def adata() -> AnnData:
    """Two cell types: A expresses g0-g3, B g4-g7 (log-normalized), and a
    neighbor graph."""
    rng = np.random.default_rng(0)
    labels = np.repeat(TYPES, N_PER)
    X = rng.poisson(1.0, (labels.size, 20)).astype(float)
    for i, t in enumerate(TYPES):
        X[labels == t, i * 4 : (i + 1) * 4] += rng.poisson(8, (N_PER, 4))
    X = np.log1p(X)
    obs = pd.DataFrame(
        {"truth": pd.Categorical(labels), "clusters": labels.astype(object)},
        index=[f"c{i}" for i in range(labels.size)],
    )
    adata = AnnData(X, obs=obs, var=pd.DataFrame(index=[f"g{i}" for i in range(20)]))
    adata.obsm["X_rep"] = X[:, :10]
    neighbors(adata, use_rep="X_rep", dims=(1, 10), n_neighbors=10)
    return adata


def write_long(path):
    pd.DataFrame(
        {
            "group": ["A", "A", "A", "B", "B", "B", "A"],
            "names": ["g0", "g1", "g2", "g4", "g5", "g6", "g5"],
            "logfoldchanges": [2.0, 1.5, 1.0, 2.0, 1.5, 1.0, -1.0],
            "scores": [9, 8, 7, 9, 8, 7, -3],
        }
    ).to_csv(path, index=False)


def write_sheet(path):
    pd.DataFrame(
        {
            "cell type": ["A", "B"],
            "positive genes": ["g0, g1,g2", "g4,g5,g6"],
            "negative genes": ["g5", None],
        }
    ).to_csv(path, sep="\t", index=False)


def write_db(path):
    pd.DataFrame(
        {
            "tissueType": ["Blood", "Blood", "Brain"],
            "cellName": ["A", "B", "Neuron"],
            "geneSymbolmore1": ["g0,g1,g2", "g4,g5,g6", "g9"],
            "geneSymbolmore2": ["g5", None, None],
            "shortName": ["a", "b", "n"],
        }
    ).to_excel(path, index=False)


def write_gmt(path):
    path.write_text("A\tset A\tg0\tg1\tg2\nB\tset B\tg4\tg5\tg6\n")


# file, writer, read_markers kwargs, expected markers (cell type, gene, sign)
FORMATS = {
    "long": ("long.csv", write_long, {}, ["A g0 +", "A g1 +", "A g2 +", "A g5 -"]),
    "sheet": ("sheet.tsv", write_sheet, {}, ["A g0 +", "A g1 +", "A g2 +", "A g5 -"]),
    "sctype_db": (
        "db.xlsx",
        write_db,
        {"tissue": "Blood"},
        ["A g0 +", "A g1 +", "A g2 +", "A g5 -"],
    ),
    "gmt": ("sets.gmt", write_gmt, {}, ["A g0 +", "A g1 +", "A g2 +"]),
}


def _rows(markers, cell_type):
    sub = markers[markers["cell_type"] == cell_type]
    signs = np.where(sub["logfoldchanges"] > 0, "+", "-")
    rows = zip(sub["cell_type"], sub["names"], signs)
    return sorted(f"{c} {g} {s}" for c, g, s in rows)


@pytest.mark.parametrize("fmt", FORMATS)
def test_read_markers_each_format_labels_clusters(tmp_path, adata, fmt):
    if fmt == "sctype_db":
        pytest.importorskip("openpyxl")
    name, write, kwargs, expected = FORMATS[fmt]
    write(tmp_path / name)

    markers = read_markers(tmp_path / name, **kwargs)
    assert list(markers.columns) == ["cell_type", "names", "logfoldchanges"]
    assert list(markers["cell_type"].cat.categories) == TYPES
    assert _rows(markers, "A") == expected
    assert read_markers(tmp_path / name, fmt, **kwargs).equals(markers)  # as detected

    info = describe_markers(tmp_path / name, var_names=adata.var_names, **kwargs)
    assert info["format"] == fmt
    assert info["ambiguous_columns"] is False
    assert (info["n_markers"], info["n_cell_types"]) == (len(markers), 2)
    assert (info["n_genes"], info["n_found"]) == (6, 6)

    classify_cells(adata, markers, "cell_type", cluster_key="clusters", key_added="ct")
    assert (adata.obs["ct"].astype(str) == adata.obs["truth"].astype(str)).all()


def test_describe_markers_columns_tissues_and_ambiguity(tmp_path):
    write_long(tmp_path / "long.csv")
    info = describe_markers(tmp_path / "long.csv")
    assert info["columns"] == {
        "gene": "names",
        "celltype": "group",
        "weight": "logfoldchanges",
    }
    assert info["tissues"] is None and "n_found" not in info
    assert info["n_genes"] == 6  # present without var_names

    pd.DataFrame({"foo": ["A"], "bar": ["g0"]}).to_csv(tmp_path / "odd.csv", index=False)
    info = describe_markers(tmp_path / "odd.csv", var_names=["g0"])
    assert info["ambiguous_columns"] is True
    assert info["n_markers"] is None and info["n_found"] is None
    assert info["n_genes"] is None
    with pytest.raises(ValueError, match="Cannot tell the marker columns"):
        read_markers(tmp_path / "odd.csv")
    info = describe_markers(tmp_path / "odd.csv", gene_col="bar", celltype_col="foo")
    assert not info["ambiguous_columns"] and info["n_markers"] == 1

    pytest.importorskip("openpyxl")
    write_db(tmp_path / "db.xlsx")
    info = describe_markers(tmp_path / "db.xlsx", var_names=["g0"])
    assert info["tissues"] == ["Blood", "Brain"]
    assert info["n_markers"] is None  # until a tissue is chosen
    with pytest.raises(ValueError, match="Choose a tissue"):
        read_markers(tmp_path / "db.xlsx")
    info = describe_markers(tmp_path / "db.xlsx", tissue="Brain", var_names=["g0"])
    assert (info["n_markers"], info["n_cell_types"], info["n_found"]) == (1, 1, 0)
    assert info["n_genes"] == 1


def test_step_schema():
    out = schema.step_schema(ScType)
    assert out["name"] == "sctype" and out["description"] == STEP
    assert out["category"] == "annotation" and out["short_label"] == "scType"
    names = [p["name"] for p in out["params"]]
    assert names[:2] == ["markers_path", "markers_format"]
    assert {"tissue", "cluster_key", "neighbors_key", "layer", "key_added"} <= set(names)


def test_headless_run_history_replay_and_code(tmp_path, adata):
    path = tmp_path / "long.csv"
    write_long(path)
    session = Session(adata.copy())
    params = {"markers_path": str(path), "cluster_key": "clusters"}
    state = session.panel_state(STEP, params)
    assert state["reason"] is None, state["reason"]
    assert state["params"]["layer"]["value"] == "X"
    assert state["params"]["gene_col"]["visible"]
    assert not state["params"]["tissue"]["visible"]
    assert not state["params"]["neighbors_key"]["visible"]

    entry = session.run(STEP, params)
    assert entry["status"] == "success"
    recorded = entry["params"]
    assert recorded["markers_file"] == "long.csv"
    assert recorded["markers_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert recorded["markers_size"] == path.stat().st_size
    assert recorded["markers_format"] == "long"
    assert recorded["gene_col"] == "names" and recorded["celltype_col"] == "group"
    assert recorded["neighbors_key"] is None
    obs = session.adata.obs
    assert (obs["sctype"].astype(str) == obs["truth"].astype(str)).all()
    (result,) = [r for r in session.results() if r["step"] == STEP]
    assert result["location"] == {"obs": ["sctype", "sctype_noNA"]}

    code = session.to_code()
    assert "markers = sclab.tools.labeling.sctype.read_markers(" in code
    assert_same_adata(session.adata, exec_code(code, adata.copy()))

    target = Session(adata.copy())  # the unchanged file replays
    target.replay(session.history())
    pd.testing.assert_frame_equal(target.adata.obs, session.adata.obs)

    path.write_text(path.read_text().replace("g2", "g3"))  # changed: refused
    reason = "Markers file 'long.csv' is missing or changed \\(sha256 differs\\)"
    with pytest.raises(ValueError, match=reason):
        Session(adata.copy()).replay(session.history())
    path.unlink()
    with pytest.raises(ValueError, match=reason):
        Session(adata.copy()).replay(session.history())


def test_per_cell_pools_neighbors(tmp_path, adata):
    write_gmt(tmp_path / "sets.gmt")
    session = Session(adata.copy())
    params = {"markers_path": str(tmp_path / "sets.gmt"), "save_scores": True}
    state = session.panel_state(STEP, params)
    assert state["params"]["neighbors_key"]["value"] == "neighbors"
    assert state["params"]["neighbors_key"]["options"] == [
        ["", None],
        ["neighbors", "neighbors"],
    ]
    entry = session.run(STEP, params)
    assert entry["params"]["neighbors_key"] == "neighbors"
    obs = session.adata.obs
    assert (obs["sctype_noNA"].astype(str) == obs["truth"].astype(str)).mean() > 0.95
    assert "sctype_scores" in session.adata.obsm and "sctype_score" in obs
    code = session.to_code()
    assert 'neighbors_key="neighbors"' in code
    assert_same_adata(session.adata, exec_code(code, adata.copy()))


def test_reasons(tmp_path, adata):
    write_long(tmp_path / "long.csv")
    pd.DataFrame({"cell_type": ["A"], "gene": ["zz"]}).to_csv(
        tmp_path / "none.csv", index=False
    )
    session = Session(adata.copy())

    def reason(**params):
        return session.panel_state(STEP, params)["reason"]

    assert reason() == "Choose a markers file"
    missing = str(tmp_path / "missing.csv")
    assert reason(markers_path=missing) == "Markers file 'missing.csv' not found"
    assert reason(markers_path=str(tmp_path / "none.csv")) == (
        "None of the marker genes of 'none.csv' are in the data"
    )
    (tmp_path / "bad.csv").write_bytes(b"\x00\x01")
    assert reason(markers_path=str(tmp_path / "bad.csv")).startswith(
        "Cannot tell the columns of 'bad.csv'"
    )

    counts = adata.copy()
    counts.X = np.round(np.expm1(counts.X))
    params = {"markers_path": str(tmp_path / "long.csv")}
    state = Session(counts).panel_state(STEP, params)
    assert state["reason"].startswith("Needs log-normalized data")
    assert state["reason"] == "Needs log-normalized data (run Preprocess)"
    with pytest.raises(ValueError, match="Needs log-normalized data"):
        Session(counts).run(STEP, params)


def test_xlsx_without_openpyxl_is_a_reason(tmp_path, adata, monkeypatch):
    import sclab._compat

    (tmp_path / "db.xlsx").write_bytes(b"PK")
    find_spec = sclab._compat.find_spec
    monkeypatch.setattr(
        sclab._compat, "find_spec", lambda m: None if m == "openpyxl" else find_spec(m)
    )
    state = Session(adata).panel_state(STEP, {"markers_path": str(tmp_path / "db.xlsx")})
    assert state["unavailable"].startswith("Needs openpyxl")
    assert state["needs"] == ["openpyxl"]


def test_scaled_layer_warns(tmp_path, adata):
    write_long(tmp_path / "long.csv")
    adata.layers["log_scale"] = adata.X.copy()  # named as Preprocess names scaled data
    params = {"markers_path": str(tmp_path / "long.csv"), "layer": "log_scale"}
    state = Session(adata).panel_state(STEP, params)
    assert state["reason"] is None
    assert state["warning"].startswith("layer 'log_scale' is scaled")
    assert state["warning"].endswith("Use adata.X (unscaled).")


def test_match_case(tmp_path, adata):
    """Uppercase markers on genes of another case (g0, ..., as mouse genes
    are title-case): matched ignoring case by default, not with match_case."""
    path = tmp_path / "sets.gmt"
    path.write_text("A\tset A\tG0\tG1\tG2\nB\tset B\tG4\tG5\tG6\n")
    mouse = adata.copy()
    info = describe_markers(path, var_names=mouse.var_names)
    assert (info["n_genes"], info["n_found"]) == (6, 6)
    info = describe_markers(path, var_names=mouse.var_names, match_case=True)
    assert (info["n_genes"], info["n_found"]) == (6, 0)

    session = Session(mouse.copy())
    params = {"markers_path": str(path), "cluster_key": "clusters"}
    assert session.panel_state(STEP, params)["reason"] is None
    entry = session.run(STEP, params)
    assert entry["params"]["match_case"] is False
    obs = session.adata.obs
    assert (obs["sctype"].astype(str) == obs["truth"].astype(str)).all()
    code = session.to_code()
    assert "match_case=False" in code
    assert_same_adata(session.adata, exec_code(code, mouse.copy()))

    state = session.panel_state(STEP, {**params, "match_case": True})
    assert state["reason"] == "None of the marker genes of 'sets.gmt' are in the data"


def test_describe_markers_counts_a_shared_gene_once(tmp_path):
    """A gene listed for two cell types is one gene (n_markers counts rows)."""
    path = tmp_path / "shared.gmt"
    path.write_text("A\tset A\tg0\tg1\nB\tset B\tg1\tg2\n")
    info = describe_markers(path, var_names=["g0", "g1", "x"])
    assert (info["n_markers"], info["n_genes"], info["n_found"]) == (4, 3, 2)


def test_weight_col_false_turns_the_weight_off(tmp_path, adata):
    write_long(tmp_path / "long.csv")  # has a "logfoldchanges" weight, one negative
    markers = read_markers(tmp_path / "long.csv", weight_col=False)
    assert (markers["logfoldchanges"] > 0).all() and len(markers) == 7
    info = describe_markers(tmp_path / "long.csv", weight_col=False)
    assert info["columns"]["weight"] is False and not info["ambiguous_columns"]

    write_sheet(tmp_path / "sheet.tsv")  # A has the negative gene g5
    markers = read_markers(tmp_path / "sheet.tsv", weight_col=False)
    assert (markers["logfoldchanges"] > 0).all() and len(markers) == 6
    info = describe_markers(tmp_path / "sheet.tsv", weight_col=False)
    assert info["columns"] == {
        "gene": "positive genes",
        "celltype": "cell type",
        "weight": False,
    }
    assert not info["ambiguous_columns"]

    for kwargs in ({"gene_col": False}, {"celltype_col": False}):
        with pytest.raises(ValueError, match="only weight_col can be off"):
            read_markers(tmp_path / "long.csv", **kwargs)

    session = Session(adata.copy())  # the step: the choice, history, code, replay
    params = {"markers_path": str(tmp_path / "long.csv"), "cluster_key": "clusters"}
    options = session.panel_state(STEP, params)["params"]["weight_col"]["options"]
    assert options[:2] == [["", None], ["None", False]]  # detect, then off
    assert json.loads(json.dumps(schema.step_schema(ScType)))["name"] == "sctype"
    state = session.panel_state(STEP, {**params, "weight_col": False})
    json.dumps(state)
    assert state["reason"] is None and state["params"]["weight_col"]["value"] is False
    entry = session.run(STEP, {**params, "weight_col": False})
    assert entry["status"] == "success" and entry["params"]["weight_col"] is False
    assert "weight_col=False" in session.to_code()
    assert_same_adata(session.adata, exec_code(session.to_code(), adata.copy()))
    target = Session(adata.copy())
    target.replay(json.loads(json.dumps(session.history())))
    pd.testing.assert_frame_equal(target.adata.obs, session.adata.obs)
