"""The recorded drop_embeddings step and ProcessorCore.embedding_dependants."""

import anndata
import numpy as np
import pytest

from sclab.dataset.processor._codegen import history_to_code
from sclab.session import Session

from .test_codegen import make_adata as pipeline_adata
from .test_processor import make_adata


def original():
    adata = make_adata()
    adata.obsm["X_a"] = np.arange(adata.n_obs * 2.0).reshape(-1, 2)
    adata.obsm["X_b"] = np.ones((adata.n_obs, 3))
    return adata


def test_drop_then_replay_also_after_an_h5ad_round_trip(tmp_path):
    session = Session(original())
    seen = []
    session.processor.broker.subscribe(
        "dset_data_dict_change", lambda data, *_: seen.append(list(data))
    )
    entry = session.run("drop_embeddings", {"keys": ["X_a"]})
    assert entry["status"] == "success" and entry["params"] == {"keys": ["X_a"]}
    assert list(session.adata.obsm) == ["X_b"]
    assert seen[-1] == ["metadata", "X_b"]  # the plot's options refresh

    path = tmp_path / "a.h5ad"
    session.adata.write_h5ad(path)
    history = Session(anndata.read_h5ad(path)).history()
    assert [e["step"] for e in history] == ["drop_embeddings"]
    for entries in (session.history(), history):
        replay = Session(original())
        replay.replay(entries)
        assert list(replay.adata.obsm) == ["X_b"]
        assert [e["step"] for e in replay.history()] == ["drop_embeddings"]


def test_codegen_runs():
    session = Session(original())
    session.run("drop_embeddings", {"keys": ["X_b", "X_a"]})
    code = history_to_code(session.history(), header=False)
    assert 'del adata.obsm["X_b"]\ndel adata.obsm["X_a"]' in code
    namespace = {"adata": original()}
    exec(code, namespace)
    assert list(namespace["adata"].obsm) == []


@pytest.mark.parametrize("keys", [["X_a", "nope"], "X_a"])
def test_unknown_key_raises_and_records_nothing(keys):
    session = Session(original())
    with pytest.raises(ValueError, match="unknown embeddings|list of obsm keys"):
        session.run("drop_embeddings", {"keys": keys})
    with pytest.raises(ValueError):  # also below the Session (replay)
        session.processor.drop_embeddings(keys)
    assert session.history() == []
    assert list(session.adata.obsm) == ["X_a", "X_b"]


def test_lazy_data(tmp_path):
    import sclab.io

    path = tmp_path / "a.h5ad"
    original().write_h5ad(path)
    session = Session(sclab.io.read_adata(path, lazy=True))
    assert session.run("drop_embeddings", {"keys": ["X_a"]})["status"] == "success"
    assert list(session.adata.obsm) == ["X_b"]


@pytest.fixture(scope="module")
def pipeline():
    session = Session(pipeline_adata(), batch_key="batch", workflow="")
    for name, params in [
        ("QC", {}),
        ("Preprocess", {}),
        ("PCA", {}),
        ("Neighbors", {"use_rep": "X_pca"}),
        ("UMAP", {}),
        ("Cluster", {}),
    ]:
        assert session.run(name, params)["status"] == "success", name
    return session


def test_dependants_of_pca(pipeline):
    deps = pipeline.processor.embedding_dependants
    assert deps("X_pca") == ["Neighbors", "UMAP", "Cluster"]
    assert deps("X_2Dumap") == []  # nothing built on it
    assert deps("Y_array2") == []  # an unused key
    assert deps("not_a_key") == []


def test_dependants_end_where_the_graph_is_rebuilt(pipeline):
    session = Session(pipeline.adata.copy(), batch_key="batch", workflow="")
    assert len(session.history()) == 6  # stored in adata.uns
    session.run("Neighbors", {"use_rep": "Y_array2"})
    session.run("UMAP", {"n_components": 3})
    deps = session.processor.embedding_dependants
    assert deps("X_pca") == ["Neighbors", "UMAP", "Cluster"]  # the earlier runs
    assert deps("Y_array2") == ["Neighbors", "UMAP"]


def test_dependants_from_uns_params_without_a_history():
    adata = original()
    adata.uns["graph"] = {"params": {"use_rep": "X_a"}, "connectivities_key": "g"}
    adata.uns["layout"] = {"params": {"neighbors_key": "graph"}}
    adata.uns["other"] = {"params": {"use_rep": "X_b"}}
    session = Session(adata)
    assert session.processor.embedding_dependants("X_a") == ["graph", "layout"]
    assert session.processor.embedding_dependants("X_b") == ["other"]


def test_dashboard_drops_the_plotted_embedding():
    from sclab import SCLabDashboard

    dash = SCLabDashboard(original())
    dash.plotter.controls.data_key.value = "X_a"
    dash.processor.steps["drop_embeddings"].run(keys=["X_a"])
    assert dash.processor.step_history[-1]["status"] == "success"
    assert "X_a" not in dash.plotter.controls.data_key.options
    assert dash.plotter.controls.data_key.value is None
