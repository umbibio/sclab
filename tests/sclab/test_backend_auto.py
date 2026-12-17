"""backend="auto" runs sclab's native ports, also where scanpy is installed;
runs recorded with scanpy (or before the backend was recorded) replay with it."""

import json
import sys

import pandas as pd
import pytest

from sclab import SCLabDashboard
from sclab.examples.processor_steps import DifferentialExpression
from sclab.preprocess import _qc
from sclab.preprocess._scanpy_port import resolve_backend

from .test_utils import run_step, simple_loop_adata

pytest.importorskip("scanpy")

QC = dict(min_counts=0, min_genes=0, min_cells=0)


def make_dashboard():
    adata = simple_loop_adata(n_obs=120, n_vars=60)
    adata.layers["counts"] = adata.X.copy()
    return SCLabDashboard(adata, counts_layer="counts")


@pytest.fixture
def ran_with(monkeypatch):
    """The backends QC ran with: "scanpy" or "native"."""
    ran, get_pp = [], _qc.get_pp

    def spy(backend):
        pp = get_pp(backend)
        ran.append("scanpy" if pp.__name__.startswith("scanpy") else "native")
        return pp

    monkeypatch.setattr(_qc, "get_pp", spy)
    return ran


def test_auto_is_native_with_scanpy_installed():
    assert resolve_backend("auto") == resolve_backend("auto", "bbknn") == "native"
    assert resolve_backend("scanpy") == "scanpy"


def test_step_records_native_and_explicit_scanpy_still_runs(ran_with):
    d = make_dashboard()
    step = run_step(d, "QC", **QC)
    assert d.processor.step_history[-1]["params"]["backend"] == "native"
    assert 'backend="native"' in step.to_code(d.processor.step_history[-1]["params"])
    run_step(d, "QC", **QC, backend="scanpy")
    assert d.processor.step_history[-1]["params"]["backend"] == "scanpy"
    assert 'backend="scanpy"' in step.to_code(d.processor.step_history[-1]["params"])
    assert ran_with == ["native", "scanpy"]


def replay(tmp_path, history: list[dict]) -> SCLabDashboard:
    path = tmp_path / "history.json"
    path.write_text(json.dumps(history))
    d = make_dashboard()
    d.processor.load_step_history(path)
    d.processor.apply_step_history()
    return d


def recorded_qc(tmp_path) -> list[dict]:
    d = make_dashboard()
    run_step(d, "QC", **QC)
    path = tmp_path / "recorded.json"
    d.processor.save_step_history(path)
    return json.loads(path.read_text())


def test_replay_of_a_scanpy_run_runs_scanpy(tmp_path, ran_with):
    history = recorded_qc(tmp_path)
    history[0]["params"]["backend"] = "scanpy"
    d = replay(tmp_path, history)
    assert d.processor.step_history[-1]["params"]["backend"] == "scanpy"
    assert ran_with == ["native", "scanpy"]  # recorded, replayed


@pytest.mark.parametrize("scanpy", [True, False])
def test_entry_without_backend_replays_as_auto_did_then(
    tmp_path, monkeypatch, ran_with, scanpy
):
    history = recorded_qc(tmp_path)
    del history[0]["params"]["backend"]  # recorded before sclab's ports
    if not scanpy:
        monkeypatch.setitem(sys.modules, "scanpy", None)
    d = replay(tmp_path, history)
    backend = "scanpy" if scanpy else "native"
    assert d.processor.step_history[-1]["params"]["backend"] == backend
    assert ran_with == ["native", backend]
    step = d.processor.steps["QC"]
    assert 'backend="scanpy"' in step.to_code(history[0]["params"])  # what ran


def test_old_batch_neighbors_entry_needs_bbknn_for_scanpy(monkeypatch):
    step = make_dashboard().processor.steps["Neighbors"]
    params = {"group_by_batch": True, "batch_key": "b"}
    monkeypatch.setitem(sys.modules, "bbknn", None)
    assert step.replay_params(params)["backend"] == "native"
    assert step.replay_params({**params, "group_by_batch": False})["backend"] == (
        "scanpy"
    )


def test_de_passes_the_recorded_backend():
    params = dict(
        method="wilcoxon",
        groups="all",
        reference="rest",
        cell_identity=None,
        layer="X",
        key_added="de",
    )
    for backend in ("scanpy", "native"):
        kwargs = DifferentialExpression._de_kwargs({**params, "backend": backend})
        assert kwargs["backend"] == backend
    assert DifferentialExpression._de_kwargs(params)["backend"] == "scanpy"  # old
    pseudobulk = {**params, "method": "pseudobulk_limma", "replicas_per_group": 3}
    assert "backend" not in DifferentialExpression._de_kwargs(pseudobulk)


def test_de_auto_uses_scanpy_for_options_not_ported():
    import numpy as np
    from anndata import AnnData

    from sclab.tools import de

    rng = np.random.default_rng(0)
    adata = AnnData(rng.gamma(2.0, size=(60, 20)))  # log-normalized-like
    adata.obs["grp"] = pd.Categorical(np.repeat(["A", "B"], 30))
    mask = np.ones(adata.n_vars, bool)
    with pytest.raises(TypeError, match="unsupported arguments"):
        de(adata, "grp", mask_var=mask, backend="native")
    assert len(de(adata, "grp", mask_var=mask))  # auto: scanpy
