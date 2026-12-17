"""sclab without its optional packages (as under Pyodide), and the WASM guard."""

import json
import subprocess
import sys
import threading
from importlib.util import find_spec

import numpy as np
import pandas as pd
import pytest
import scipy.sparse

import sclab
from sclab import SCLabDashboard, _compat
from sclab.event._jobs import _kernel_loop
from sclab.session import Session
from sclab.tools.differential_expression import pylimma_is_available

from .test_utils import run_step, simple_loop_adata

OPTIONAL = [
    "scanpy",
    "umap",
    "pynndescent",
    "numba",
    "rpy2",
    "anndata2ri",
    "scrublet",
    "doubletdetection",
    "pyscdblfinder",
    "bbknn",
    "edgepython",
    "scanorama",
]
SCANPY_STEPS: list[str] = []  # Neighbors, Cluster, UMAP: sclab ports


def test_import_sclab_without_optional_packages():
    code = f"""
import sys
for m in {OPTIONAL!r}:
    sys.modules[m] = None  # import m raises ImportError
import sclab
loaded = [m for m in {OPTIONAL!r} if sys.modules.get(m) is not None]
assert not loaded, loaded
"""
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.fixture
def without_optional(monkeypatch):
    for m in OPTIONAL:
        monkeypatch.setitem(sys.modules, m, None)


def make_adata():
    adata = simple_loop_adata(n_obs=240, n_vars=120)
    adata.layers["counts"] = adata.X.copy()
    adata.obs["grp"] = pd.cut(adata.obs["time"], bins=3, labels=["A", "B", "C"])
    return adata


def test_dashboard_builds_without_optional_packages(without_optional):
    d = SCLabDashboard(make_adata(), counts_layer="counts")
    steps = d.processor.steps
    for name in SCANPY_STEPS:  # shown, but cannot run
        assert steps[name].run_button.disabled, name
        assert steps[name]._reason == "Needs scanpy: pip install 'sclab[scanpy]'"
        assert "sclab[scanpy]" in steps[name].status.value
    assert steps["QC"]._reason is steps["Preprocess"]._reason is None
    assert steps["Neighbors"]._reason.startswith("Choose a 'Use representation'")
    assert steps["Cluster"]._reason == "Run the Neighbors step first"
    assert steps["PCA"]._reason.endswith("Run the Preprocess step first")
    assert steps["UMAP"]._reason == "Run the Neighbors step first"  # sclab's port

    # every flavor listed, none installed: the reason, what to install, no run
    dd = steps["Doublet Detection"]
    flavor = dd.variable_controls["flavor"]
    assert flavor.options == ("scrublet", "scDblFinder", "doubletdetection")
    assert flavor.value == "scrublet"  # the first listed
    assert dd.run_button.disabled and "sclab[doublets]" in dd.status.value
    processing = d.processor.step_groups["Processing"]
    assert "Doublet detection" in processing.titles
    flavor.value = "doubletdetection"  # its own extra
    assert dd._reason == _compat.missing("doubletdetection")
    assert "sclab[doubletdetection]" in dd.status.value
    with pytest.raises(ValueError, match="sclab\\[doubletdetection\\]"):
        dd.run()
    assert d.processor.step_history == []

    de = steps["Differential Expression"]
    c = de.variable_controls
    c["groupby"].value = "grp"
    assert "scanpy" not in de._reason  # sclab's port; but adata.X holds counts
    c["method"].value = "pseudobulk_limma"
    if pylimma_is_available():
        assert de._reason is None


@pytest.mark.skipif(find_spec("skmisc") is None, reason="scikit-misc not installed")
def test_qc_preprocess_pca_run_without_scanpy(without_optional):
    d = SCLabDashboard(make_adata(), counts_layer="counts", batch_key="grp")
    run_step(d, "QC", min_counts=0, min_genes=0, min_cells=0)
    run_step(d, "Preprocess", hvg_methods=("cell_ranger", "seurat_v3"))
    run_step(d, "PCA", n_comps=5, mask_var="highly_variable", reference_batch="A")
    adata = d.dataset.adata
    var = adata.var
    assert (
        var["highly_variable"]
        == var["highly_variable_cell_ranger"] | var["highly_variable_seurat_v3"]
    ).all()
    assert adata.obsm["X_pca"].shape == (adata.n_obs, 5)
    history = d.processor.step_history
    assert [e["params"]["backend"] for e in history] == ["native"] * 3
    code = d.generate_code()
    assert code.count('backend="native"') == 3 and "import scanpy" not in code
    assert sys.modules["scanpy"] is None  # not imported meanwhile


def test_umap_runs_without_scanpy(without_optional):
    from sklearn.neighbors import kneighbors_graph

    d = SCLabDashboard(make_adata(), counts_layer="counts")
    adata = d.dataset.adata
    graph = kneighbors_graph(adata.obsm["Y_array8"], 10)  # a stand-in for Neighbors
    adata.obsp["connectivities"] = graph.maximum(graph.T).tocsr()
    adata.uns["neighbors"] = {"params": {"method": "umap", "use_rep": "Y_array8"}}
    run_step(d, "UMAP", n_components=2)
    assert adata.obsm["X_2Dumap"].shape == (adata.n_obs, 2)
    assert d.processor.step_history[-1]["params"]["backend"] == "native"
    code = d.generate_code()
    assert "sclab.tools.embedding.umap(" in code
    assert 'backend="native"' in code and "import scanpy" not in code
    assert sys.modules["scanpy"] is None


def test_neighbors_cluster_run_without_scanpy(without_optional):
    d = SCLabDashboard(make_adata(), counts_layer="counts")
    run_step(d, "QC", min_counts=0, min_genes=0, min_cells=0)
    run_step(d, "Preprocess", hvg_methods=("cell_ranger",))
    run_step(d, "PCA", n_comps=10, mask_var="highly_variable")
    run_step(d, "Neighbors", use_rep="X_pca", dims=(1, 10), n_neighbors=15)
    run_step(d, "Cluster", resolution=0.5)
    adata = d.dataset.adata
    assert adata.uns["neighbors"]["params"]["n_neighbors"] == 15
    assert adata.obsp["connectivities"].nnz > 0
    assert adata.obs["leiden"].nunique() > 1
    history = d.processor.step_history
    assert [e["params"]["backend"] for e in history] == ["native"] * 5
    code = d.generate_code()
    assert (
        "sclab.preprocess.neighbors(" in code and "sclab.tools.cluster.leiden(" in code
    )
    assert code.count('backend="native"') == 5 and "import scanpy" not in code
    assert sys.modules["scanpy"] is None  # not imported meanwhile


def test_neighbors_group_by_batch_runs_without_bbknn(without_optional):
    d = SCLabDashboard(make_adata(), batch_key="grp")  # Group by batch: on
    step = d.processor.steps["Neighbors"]
    step.variable_controls["use_rep"].value = "Y_array8"
    assert step._reason is None
    assert "sclab (port of bbknn" in step.tool({"group_by_batch": True})
    run_step(d, "Neighbors", use_rep="Y_array8", dims=(1, 8), n_neighbors=5)
    adata = d.dataset.adata
    params = adata.uns["neighbors"]["params"]
    assert params["n_neighbors"] == 15 and params["bbknn"]["batch_key"] == "grp"
    assert adata.obsp["connectivities"].nnz > 0
    assert d.processor.step_history[-1]["params"]["backend"] == "native"
    code = d.generate_code()
    assert "batch_key=batch_key" in code and 'backend="native"' in code
    assert sys.modules["scanpy"] is None and sys.modules["bbknn"] is None


def test_hvg_falls_back_without_skmisc(monkeypatch):
    monkeypatch.setitem(sys.modules, "skmisc", None)
    adata = make_adata()
    with pytest.warns(UserWarning, match="seurat_v3_paper.*using seurat"):
        df = sclab.preprocess.highly_variable_genes(
            adata, ("seurat", "seurat_v3_paper"), inplace=False, backend="native"
        )
    assert list(df.columns) == ["highly_variable_seurat", "highly_variable"]
    with pytest.warns(UserWarning, match="seurat_v3"):
        df = sclab.preprocess.highly_variable_genes(
            adata, "seurat_v3", inplace=False, backend="native"
        )
    assert list(df.columns) == ["highly_variable_seurat", "highly_variable"]
    with pytest.warns(UserWarning, match="seurat_v3_paper"):
        sclab.preprocess.preprocess(adata, counts_layer="counts", backend="native")
    assert "highly_variable_seurat" in adata.var
    assert "highly_variable_seurat_v3_paper" not in adata.var
    assert "stuart2019" not in adata.uns["sclab"]["citations"]


def test_seurat_v3_hvg_needs_skmisc(monkeypatch):
    monkeypatch.setitem(sys.modules, "skmisc", None)
    fallback = "scikit-misc is not installed: HVG methods seurat"
    d = SCLabDashboard(make_adata(), counts_layer="counts", batch_key="grp")
    step = d.processor.steps["Preprocess"]
    assert step._reason is None  # the default: no HVGs
    # the step falls back as the library does (not blocked), and says so
    step.variable_controls["hvg_methods"].value = ("seurat", "seurat_v3_paper")
    assert (step._reason, step._warning) == (None, fallback)
    step.variable_controls["hvg_methods"].value = ("seurat_v3",)
    assert (step._reason, step._warning) == (None, fallback)
    step.variable_controls["hvg_methods"].value = ("seurat", "cell_ranger")
    assert step._reason is None and step._warning is None
    step.variable_controls["hvg_methods"].value = ()
    assert step._reason is None  # no methods: HVGs are skipped

    pca = d.processor.steps["PCA"]
    pca._X_is_raw, pca._checked_X = False, d.dataset.adata.X
    pca.variable_controls["reference_batch"].value = "A"
    d.dataset.adata.var["highly_variable"] = True
    d.broker.publish("dset_var_dataframe_change", d.dataset.adata.var)
    pca.variable_controls["mask_var"].value = "highly_variable"
    assert pca._reason.endswith("need skmisc: pip install scikit-misc"), pca._reason
    with pytest.raises(ImportError, match="Needs skmisc"):  # not through the fallback
        sclab.preprocess._scanpy_port._hvg_seurat_v3(
            make_adata(),
            flavor="seurat_v3",
            layer="counts",
            n_top_genes=100,
            batch_key=None,
            inplace=False,
        )


def test_preprocess_step_records_the_hvg_fallback(monkeypatch):
    monkeypatch.setitem(sys.modules, "skmisc", None)
    d = SCLabDashboard(make_adata(), counts_layer="counts")
    with pytest.warns(UserWarning, match="seurat_v3_paper"):
        run_step(d, "Preprocess", hvg_methods=("seurat", "seurat_v3_paper"))
    adata = d.dataset.adata
    assert "highly_variable_seurat" in adata.var
    assert "highly_variable_seurat_v3_paper" not in adata.var
    # what ran: a replay or the generated code does the same anywhere
    assert tuple(d.processor.step_history[-1]["params"]["hvg_methods"]) == ("seurat",)
    assert 'hvg_methods=["seurat"],' in d.generate_code()


def test_replay_refuses_hvg_flavors_that_cannot_run(monkeypatch, tmp_path):
    d = SCLabDashboard(make_adata(), counts_layer="counts")
    run_step(d, "QC", min_counts=0, min_genes=0, min_cells=0)
    run_step(d, "Preprocess", hvg_methods=("seurat",))
    path = tmp_path / "history.json"
    d.processor.save_step_history(path)
    history = json.loads(path.read_text())
    history[1]["params"]["hvg_methods"] = ["seurat", "seurat_v3_paper"]  # as recorded
    path.write_text(json.dumps(history))  # with scikit-misc

    monkeypatch.setitem(sys.modules, "skmisc", None)
    d2 = SCLabDashboard(make_adata(), counts_layer="counts")
    d2.processor.load_step_history(path)
    with pytest.raises(ValueError, match="nothing was applied") as error:
        d2.processor.apply_step_history()
    assert (
        "step 2 (Preprocess): HVG flavors seurat_v3_paper need scikit-misc, "
        "which is not installed here"
    ) in str(error.value)
    assert d2.processor.step_history == []  # not even the QC


def test_replay_after_a_substituting_step_says_it_stays_applied(
    monkeypatch, tmp_path
):
    d = SCLabDashboard(make_adata(), counts_layer="counts")
    run_step(d, "Preprocess", hvg_methods=("seurat",))
    path = tmp_path / "history.json"
    d.processor.save_step_history(path)

    d2 = SCLabDashboard(make_adata(), counts_layer="counts")
    d2.processor.load_step_history(path)
    # the preflight does not see it (a step without the hook): the run does
    d2.processor.steps["Preprocess"].replay_problem = lambda params: None
    d2.processor._loaded_step_history[0]["params"]["hvg_methods"] = [
        "seurat",
        "seurat_v3_paper",
    ]
    monkeypatch.setitem(sys.modules, "skmisc", None)
    with pytest.warns(UserWarning, match="seurat_v3_paper"):
        with pytest.raises(RuntimeError) as error:
            d2.processor.apply_step_history()
    message = str(error.value)
    assert "other params than recorded (hvg_methods)" in message
    assert "Steps 1-1 stay applied (step 1 ran with other params)" in message
    assert len(d2.processor.step_history) == 1


@pytest.mark.skipif(not pylimma_is_available(), reason="pylimma not installed")
def test_pseudobulk_de_runs_without_scanpy(without_optional):
    d = SCLabDashboard(make_adata(), counts_layer="counts")
    run_step(
        d,
        "Differential Expression",
        method="pseudobulk_limma",
        groupby="grp",
        groups=(),
        reference="A",
        cell_identity=None,
        sample_key=None,
        replicas_per_group=3,
        override_layer=False,
        layer=None,
        name="",
    )
    res = d.dataset.adata.uns["differential_expression"]
    assert res["params"]["method"] == "pseudobulk_limma"
    assert set(res["table"]["contrast"]) <= {"B_vs_A", "C_vs_A"}
    assert sys.modules["scanpy"] is None  # not imported meanwhile


def test_cell_level_de_runs_without_scanpy(without_optional):
    adata = make_adata()
    adata.X = np.log1p(adata.X)
    d = SCLabDashboard(adata, counts_layer="counts")
    run_step(
        d,
        "Differential Expression",
        method="wilcoxon",
        groupby="grp",
        groups=(),
        reference="A",
        cell_identity=None,
        sample_key=None,
        replicas_per_group=3,
        override_layer=False,
        layer=None,
        name="",
    )
    res = d.dataset.adata.uns["differential_expression"]
    assert res["params"]["backend"].startswith("sclab port of scanpy")
    assert set(res["table"]["contrast"]) == {"B_vs_A", "C_vs_A"}
    assert d.processor.step_history[-1]["params"]["backend"] == "native"
    assert 'backend="native"' in d.generate_code()
    assert sys.modules["scanpy"] is None  # not imported meanwhile


def test_wasm_runs_jobs_on_the_main_thread(monkeypatch):
    import IPython

    from sclab.tools.cluster import _leiden

    class FakeLoop:
        def call_later(self, *args):
            raise AssertionError("no timers under wasm")

    kernel = type("Kernel", (), {"io_loop": FakeLoop()})()
    shell = type("Shell", (), {"kernel": kernel})()
    monkeypatch.setattr(IPython, "get_ipython", lambda: shell)
    assert _kernel_loop() is kernel.io_loop  # a kernel: background jobs

    threads = []

    def leiden(adata, *args):
        threads.append(threading.current_thread())
        adata.obs["leiden"] = pd.Categorical(["0"] * adata.n_obs)

    monkeypatch.setattr(_leiden, "_leiden_igraph", leiden)
    monkeypatch.setattr(_compat, "IS_WASM", True)
    assert _kernel_loop() is None

    d = SCLabDashboard(make_adata())
    adata = d.dataset.adata  # a stand-in graph: Cluster needs one to run
    adata.uns["neighbors"] = {}
    adata.obsp["connectivities"] = scipy.sparse.identity(adata.n_obs, format="csr")
    d.broker.publish("dset_anndata_neighbors_change")
    step = d.processor.steps["Cluster"]
    step.run_button.click()
    assert not d.broker.jobs.busy
    assert threads == [threading.main_thread()]
    assert step.run_button.button_style == "success"

    assert d.background_checkbox.disabled
    assert d.background_checkbox.value is False


def flavors(d):
    return d.processor.steps["Integration"].variable_controls["flavor"].options


def test_scanorama_listed_when_not_installed(monkeypatch):
    monkeypatch.setitem(sys.modules, "scanorama", None)
    adata = make_adata()
    adata.obsm["X_pca"] = np.zeros((adata.n_obs, 5))
    session = Session(adata, batch_key="grp")
    params = {"use_rep": "X_pca", "flavor": "scanorama"}
    state = session.panel_state("Integration", params)
    flavor = state["params"]["flavor"]
    assert flavor["options"][-1] == ["scanorama", "scanorama"]
    assert flavor["option_needs"] == {
        **{f: [] for f in ("cca", "harmony", "rpca", "cca_anchors")},
        **{f: [] for f in ("mcca", "procrustes")},
        "scanorama": ["scanorama", "scanpy"],
    }
    assert state["unavailable"] == _compat.missing("scanorama")
    assert state["needs"] == ["scanorama", "scanpy"] and state["reason"] is None
    with pytest.raises(ValueError, match="Needs scanorama"):
        session.run("Integration")


def test_scanorama_disabled_under_wasm(monkeypatch):
    monkeypatch.setitem(sys.modules, "scanorama", None)  # no wasm build
    monkeypatch.setattr(_compat, "IS_WASM", True)
    adata = make_adata()
    adata.obsm["X_pca"] = np.zeros((adata.n_obs, 5))
    step = SCLabDashboard(adata, batch_key="grp").processor.steps["Integration"]
    c = step.variable_controls
    assert c["flavor"].options[-1] == "scanorama"
    c["use_rep"].value = "X_pca"
    c["flavor"].value = "harmony"
    assert step._reason is None
    c["flavor"].value = "scanorama"
    reason = "Needs scanorama, scanpy: not available under Pyodide"
    assert step._reason.startswith(reason), step._reason
    assert step.run_button.disabled
    params = dict(use_rep="X_pca", group_by="grp", flavor="scanorama")
    with pytest.raises(ImportError, match=reason):
        step.function(**params, reference_batch=None, max_iters=10)


def test_optional_dependencies_table(capsys, monkeypatch):
    df = sclab.optional_dependencies()
    assert list(df["feature"]) == list(_compat.FEATURES)
    for row in df.itertuples():
        modules = _compat.FEATURES[row.feature].modules
        assert row.available == all(find_spec(m) is not None for m in modules)
    out = capsys.readouterr().out
    assert "pip install 'sclab[de-edger]'" in out and "scanorama" in out

    monkeypatch.setattr(_compat, "IS_WASM", True)
    df = sclab.optional_dependencies(print_table=False)
    install = dict(zip(df["feature"], df["install"]))
    assert install["jscatter"] == "await micropip.install(['jupyter-scatter'])"
    assert install["R"].startswith("not available under Pyodide")
    assert "micropip.install('edgepython', deps=False)" in install["edgepython"]
    assert "micropip.install('scrublet', deps=False)" in install["scrublet"]
    assert install["scanorama"].startswith("not available under Pyodide")
    # no wasm build of numba, annoy, leidenalg, rpy2: micropip cannot install these
    unavailable = {k for k, v in install.items() if v.startswith("not available")}
    assert unavailable == {
        "scanpy",
        "bbknn",
        "scanorama",
        "doubletdetection",
        "scDblFinder",
        "R",
    }
    assert "needs numba; sclab's native ports run instead" in install["scanpy"]
    assert "sclab's native port runs instead" in install["bbknn"]
    for feature in ("skmisc", "scDblFinder-py", "pylimma", "lazy"):  # installable
        assert install[feature].startswith("await micropip.install(["), feature
    assert capsys.readouterr().out == ""


def test_feature_extras_match_pyproject():
    import tomllib
    from pathlib import Path

    from packaging.requirements import Requirement

    pyproject = Path(__file__).parents[2] / "pyproject.toml"
    extras = tomllib.loads(pyproject.read_text())["project"]["optional-dependencies"]
    for feature, f in _compat.FEATURES.items():
        if f.extra is not None:
            names = {Requirement(r).name for r in extras[f.extra]}
            assert set(f.pip) <= names, (feature, f.extra)
    assert _compat.FEATURES["scrublet"].extra == "doublets"
    assert _compat.FEATURES["doubletdetection"].extra == "doubletdetection"
    assert {Requirement(r).name for r in extras["doublets"]} == {"scrublet"}


def test_feature_steps_are_registered_step_names():
    names = {s["name"] for s in Session(simple_loop_adata()).steps()}
    for feature, f in _compat.FEATURES.items():
        assert set(f.steps) <= names, (feature, set(f.steps) - names)


def test_wasm_messages_say_not_available(monkeypatch):
    from sclab.preprocess import neighbors
    from sclab.tools.doublet_detection import doubletdetection

    for m in ("scanpy", "bbknn", "doubletdetection"):
        monkeypatch.setitem(sys.modules, m, None)
    monkeypatch.setattr(_compat, "IS_WASM", True)
    adata = make_adata()
    adata.obsm["X_pca"] = np.zeros((adata.n_obs, 10))
    with pytest.raises(ImportError) as error:
        neighbors(adata, batch_key="grp", backend="scanpy")
    assert str(error.value).startswith("Needs scanpy: not available under Pyodide")
    neighbors(adata, use_rep="X_pca", batch_key="grp")  # auto: the native port
    with pytest.raises(ImportError, match="Needs doubletdetection: not available"):
        doubletdetection(adata, layer="counts")


def test_messages_come_from_the_registry(monkeypatch):
    from sclab.preprocess import neighbors

    monkeypatch.setitem(sys.modules, "bbknn", None)
    reason = _compat.missing("bbknn")
    assert reason == "Needs bbknn: pip install 'sclab[bbknn]'"
    adata = make_adata()
    adata.obsm["X_pca"] = np.zeros((adata.n_obs, 10))
    with pytest.raises(ImportError) as error:
        neighbors(adata, batch_key="grp", backend="scanpy")
    assert str(error.value) == reason


def test_library_functions_name_the_missing_package(monkeypatch):
    from sclab.tools.doublet_detection import doubletdetection, scdblfinder
    from sclab.tools.imputation._alra import _alra_on_ndarray

    for m in ("doubletdetection", "rpy2", "pyscdblfinder"):
        monkeypatch.setitem(sys.modules, m, None)
    adata = make_adata()
    reason = "Needs doubletdetection: pip install 'sclab[doubletdetection]'"
    with pytest.raises(ImportError) as error:
        doubletdetection(adata, layer="counts")
    assert str(error.value) == reason
    with pytest.raises(ImportError) as error:
        _alra_on_ndarray(np.ones((3, 3)))  # also scdblfinder(backend="r") etc.
    assert str(error.value) == "Needs rpy2, anndata2ri: pip install 'sclab[r]'"
    with pytest.raises(ImportError, match=r"pyscdblfinder, igraph: pip install"):
        scdblfinder(adata, layer="counts", backend="python")


def test_periodic_genes_runs_without_scanpy(monkeypatch):
    from sclab.tools.cellflow import periodic_genes

    def run():
        adata = simple_loop_adata(n_obs=600, n_vars=40)
        adata.layers["counts"] = adata.X.copy()
        periodic_genes(adata, "time", n=6, alpha=0.05)
        return adata.var

    expected = run() if find_spec("scanpy") else None
    monkeypatch.setitem(sys.modules, "scanpy", None)
    var = run()
    assert "periodic" in var
    if expected is not None:  # sclab's normalize_total port: the same results
        pd.testing.assert_frame_equal(var, expected)


def test_replay_checks_every_step_before_applying_any(
    without_optional, monkeypatch, tmp_path
):
    monkeypatch.setitem(sys.modules, "pyscdblfinder", None)
    d = SCLabDashboard(make_adata(), counts_layer="counts")
    run_step(d, "QC", min_counts=0, min_genes=0, min_cells=0)
    path = tmp_path / "history.json"
    d.processor.save_step_history(path)
    d2 = SCLabDashboard(make_adata(), counts_layer="counts")
    d2.processor.load_step_history(path)
    d2.processor.apply_step_history()  # recorded native: replays here
    assert d2.processor.step_history[-1]["params"]["backend"] == "native"

    history = json.loads(path.read_text())
    history[0]["params"]["backend"] = "scanpy"  # as run where scanpy is installed
    ok = {"status": "success"}
    history += [
        {"step": "Integration", "params": {"flavor": "scanorama"}, **ok},
        {"step": "Doublet Detection", "params": {"flavor": "scrublet"}, **ok},
        {"step": "Nope", "params": {}, **ok},
    ]
    path.write_text(json.dumps(history))
    d3 = SCLabDashboard(make_adata(), counts_layer="counts")
    adata = d3.dataset.adata
    d3.processor.load_step_history(path)
    with pytest.raises(ValueError) as error:
        d3.processor.apply_step_history()
    lines = str(error.value).splitlines()
    assert lines[0].endswith("nothing was applied:")
    assert lines[1].startswith("step 1 (QC): Needs scanpy: pip install 'sclab[scanpy]'")
    assert "not replayed with sclab's native port" in lines[1]
    assert lines[2] == "step 2 (Integration): " + _compat.missing("scanorama")
    assert lines[3] == "step 3 (Doublet Detection): " + _compat.missing("scrublet")
    assert lines[4] == "step 4 (Nope): not a step of this dashboard"
    assert d3.processor.step_history == [] and d3.dataset.adata is adata
    assert list(adata.obs) == list(make_adata().obs)  # QC not applied
    assert list(d2.dataset.adata.obs) != list(adata.obs)  # as it adds columns
