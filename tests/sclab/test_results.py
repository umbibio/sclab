"""The results registry: each step run records what it produced, and where."""

import json

import pytest
from anndata import read_h5ad

import sclab
from sclab import SCLabDashboard, Workspace
from sclab.dataset.processor import _results
from sclab.session import Session

from .dataset.test_codegen import make_adata, run_steps
from .dataset.test_combine_doublets_step import with_calls

PIPELINE = [
    ("QC", {}),
    ("Preprocess", {}),
    ("PCA", {}),
    ("Integration", {"use_rep": "X_pca", "flavor": "cca"}),
    ("Neighbors", {"use_rep": "X_pca_cca"}),
    ("UMAP", {}),
    ("Cluster", {}),
    ("Differential Expression", {"groupby": "grp"}),
    ("Doublet Detection", {"flavor": "scrublet"}),  # also runs Combine Doublet Calls
    (
        "Transfer Metadata",
        {"group_key": "batch", "source_group": "b1", "column": "grp"},
    ),
    ("Subsample Cells", {"n": 250}),
]
QC_OBS = ["n_genes_by_counts", "total_counts", "n_genes", "barcode_rank"]
QC_VAR = ["n_cells_by_counts", "mean_counts", "pct_dropout_by_counts", "total_counts"]
EXPECTED = {  # id: step, kind, location, history index
    "obs:n_genes_by_counts": ("QC", "obs_columns", {"obs": QC_OBS}, 0),
    "var:n_cells_by_counts": ("QC", "var_columns", {"var": [*QC_VAR, "n_cells"]}, 0),
    "obsm:X_pca": (
        "PCA",
        "embedding",
        {"obsm": "X_pca", "varm": "PCs", "uns": "pca"},
        2,
    ),
    "obsm:X_pca_cca": ("Integration", "embedding", {"obsm": "X_pca_cca"}, 3),
    "obsp:connectivities": (
        "Neighbors",
        "graph",
        {"obsp": ["connectivities", "distances"], "uns": "neighbors"},
        4,
    ),
    "obsm:X_2Dumap": ("UMAP", "embedding", {"obsm": "X_2Dumap"}, 5),
    "obs:leiden": ("Cluster", "obs_columns", {"obs": ["leiden"]}, 6),
    "uns:differential_expression": (
        "Differential Expression",
        "table",
        {"uns": "differential_expression", "table": "table"},
        7,
    ),
    "obs:scrublet_label": (
        "Doublet Detection",
        "obs_columns",
        {"obs": ["scrublet_label"]},  # the fake scrublet adds no score
        8,
    ),
    "obs:doublet_label": (
        "Combine Doublet Calls",
        "obs_columns",
        {"obs": ["doublet_label", "doublet_n_calls"]},
        9,
    ),
    "obs:transferred_grp": (
        "Transfer Metadata",
        "obs_columns",
        {"obs": ["transferred_grp", "transferred_grp_proportion"]},
        10,
    ),
}


def run_pipeline(steps=PIPELINE) -> Session:
    session = Session(make_adata(), batch_key="batch", workflow="")
    for name, params in steps:
        assert session.run(name, params)["status"] == "success", name
    return session


@pytest.fixture(scope="module")
def session():
    import sclab.examples.processor_steps._doublet_detection as detection_mod

    with pytest.MonkeyPatch.context() as mp:  # as fake_scrublet, module-scoped
        labels = with_calls(("scrublet",)).obs["scrublet_label"]

        def scrublet(adata, key_added, **_):
            adata.obs[f"{key_added}_label"] = labels.to_numpy()

        mp.setattr(detection_mod, "scrublet", scrublet)
        yield run_pipeline()


def without_created(records):
    return [{k: v for k, v in r.items() if k != "created"} for r in records]


def test_each_step_records_its_results(session):
    records = session.results()
    got = {
        r["id"]: (r["step"], r["kind"], r["location"], r["history"]) for r in records
    }
    assert got == EXPECTED
    history = session.history()
    for r in records:  # made by the history entry it names, at its time
        assert history[r["history"]]["step"] == r["step"]
        assert r["created"] == history[r["history"]]["time"]
        assert isinstance(r["title"], str) and r["title"]
    de = next(r for r in records if r["kind"] == "table")
    assert de["title"] == "Differential expression: A_vs_rest, B_vs_rest, C_vs_rest"
    assert sclab.read_results(session.adata) == records
    # stored as one JSON string, as the history
    stored = session.adata.uns["sclab"]["results"]
    assert isinstance(stored, str) and json.loads(stored) == records


def test_round_trip_through_h5ad(session, tmp_path):
    session.adata.write_h5ad(tmp_path / "a.h5ad")
    assert sclab.read_results(read_h5ad(tmp_path / "a.h5ad")) == session.results()


def test_backfill_from_history_does_not_write(session):
    adata = session.adata.copy()
    del adata.uns["sclab"]["results"]  # saved before results were recorded
    assert sclab.read_results(adata) == session.results()
    assert "results" not in adata.uns["sclab"]


def test_backfill_from_pre_05_history_then_written_when_a_step_runs():
    session = run_pipeline(PIPELINE[:6])
    adata = session.adata
    expected = session.results()
    del adata.uns["sclab"]["results"]
    history = json.loads(adata.uns["sclab"]["history"])
    old = [{"step_description": e["step"], "params": e["params"]} for e in history]
    adata.uns["sclab"]["history"] = json.dumps(old)
    assert without_created(sclab.read_results(adata)) == without_created(expected)
    assert all(r["created"] is None for r in sclab.read_results(adata))

    later = Session(adata)
    later.run("Cluster")
    assert "results" in adata.uns["sclab"]
    records = sclab.read_results(adata)
    assert [r["id"] for r in records] == [r["id"] for r in expected] + ["obs:leiden"]
    assert records[-1]["history"] == 6


def test_rerun_replaces_the_record():
    session = run_pipeline(PIPELINE[:6])
    before = session.results()
    session.run("UMAP", {"n_components": 2})
    session.run("PCA", {"n_comps": 20})
    records = session.results()
    assert len(records) == len(before)
    assert [r["id"] for r in records][-2:] == ["obsm:X_2Dumap", "obsm:X_pca"]
    assert [r["history"] for r in records][-2:] == [6, 7]
    assert records[-1]["title"] == "PCA (20 components)"
    session.run("UMAP", {"n_components": 3})  # another key: a new record
    assert "obsm:X_3Dumap" in [r["id"] for r in session.results()]


def test_records_of_removed_data_are_left_out():
    session = run_pipeline(PIPELINE[:7])
    ids = [r["id"] for r in session.results()]
    del session.adata.obs["leiden"]
    del session.adata.obsm["X_2Dumap"]
    assert [r["id"] for r in session.results()] == [
        i for i in ids if i not in ("obs:leiden", "obsm:X_2Dumap")
    ]
    session.adata.obs.drop(columns="barcode_rank", inplace=True)  # one of QC's
    assert "obs:n_genes_by_counts" not in [r["id"] for r in session.results()]


def test_steps_without_outputs_record_none():
    session = run_pipeline([("Subsample Cells", {"n": 100}), ("Preprocess", {})])
    assert session.results() == []
    assert "results" not in session.adata.uns["sclab"]


def test_bad_outputs_warn_and_do_not_fail_the_run(monkeypatch):
    session = Session(make_adata())
    step = session._step("QC")

    def bad(params, adata):
        return [
            {"kind": "spreadsheet", "location": {"obs": ["x"]}, "title": "t"},
            {"kind": "table", "location": {"nowhere": "x"}, "title": "t"},
        ]

    monkeypatch.setattr(step, "outputs", bad)
    with pytest.warns(UserWarning, match="result skipped"):
        assert session.run("QC")["status"] == "success"

    def broken(params, adata):
        raise RuntimeError("boom")

    monkeypatch.setattr(step, "outputs", broken)
    with pytest.warns(UserWarning, match="outputs\\(\\) failed"):
        assert session.run("QC")["status"] == "success"
        assert session.results() == []  # rebuilt from the history: warns again
    assert [e["status"] for e in session.history()] == ["success", "success"]


def test_shift_history_follows_a_prepended_entry():
    session = run_pipeline(PIPELINE[:1])
    _results.shift_history(session.adata, 1)
    assert {r["history"] for r in sclab.read_results(session.adata)} == {1}


def test_workspace_load_entry_shifts_history_indices(tmp_path):
    path = tmp_path / "a.h5ad"
    run_pipeline(PIPELINE[:1]).adata.write_h5ad(path)
    ws = Workspace({"a": path})
    assert [e["step"] for e in ws.dash.processor.step_history] == ["load", "QC"]
    assert {r["history"] for r in sclab.read_results(ws.dash.dataset.adata)} == {1}


def test_headless_and_dashboard_record_the_same_results():
    steps = PIPELINE[:8]
    dash = SCLabDashboard(make_adata(), batch_key="batch", workflow="")
    run_steps(dash, steps)
    session = run_pipeline(steps)
    dashboard = sclab.read_results(dash.dataset.adata)
    assert without_created(dashboard) == without_created(session.results())
    assert len(dashboard) == 8  # QC makes two
