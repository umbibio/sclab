"""The Periodic Genes step: registration, panel reasons, headless runs,
history, generated code and replay."""

import numpy as np
import pandas as pd
import pytest

from sclab.dataset.processor import schema
from sclab.methods import PeriodicGenes
from sclab.session import Session
from sclab.tools.cellflow import periodic_genes

from ..dataset.test_codegen import assert_same_adata, exec_code
from ..tools.cellflow.utils.test_periodic_genes import PERIOD, PEAKS, _make_adata

STEP = "Periodic Genes"


@pytest.fixture
def adata():
    adata = _make_adata(np.random.default_rng(0).uniform(0, PERIOD, 3000))
    adata.uns["t"] = {"t_range": [0.0, PERIOD], "periodic": True}
    return adata


def test_registered_in_analysis_not_in_the_standard_workflow():
    import sclab.methods
    from sclab.workflows import load

    out = schema.step_schema(PeriodicGenes)
    assert out["name"] == "periodic_genes" and out["description"] == STEP
    assert out["category"] == "analysis"
    names = [s["name"] for s in sclab.methods.list_steps()]
    assert "periodic_genes" in names
    assert "periodic_genes" not in [s.step for s in load("standard").steps]


def test_reasons(adata):
    session = Session(adata.copy(), workflow="")

    def reason(**params):
        return session.panel_state(STEP, params)["reason"]

    assert "Choose a 'Time' column" in reason()
    assert reason(time_key="t") is None
    session.adata.uns["t"]["periodic"] = False
    assert reason(time_key="t") == "'t' is not periodic: choose a periodic time"


def test_options_follow_the_method(adata):
    session = Session(adata.copy(), workflow="")
    state = session.panel_state(STEP, {"time_key": "t"})["params"]
    assert state["layer"]["value"] == "counts"
    assert state["alpha"]["visible"] and not state["min_pct_power_below"]["visible"]
    state = session.panel_state(STEP, {"time_key": "t", "method": "periodogram"})
    assert not state["params"]["alpha"]["visible"]
    assert state["params"]["min_pct_power_below"]["visible"]


@pytest.mark.parametrize(
    "params",
    [
        {"n": 12, "alpha": 0.01},
        {"n": 12, "method": "periodogram"},
    ],
)
def test_headless_run_history_code_and_replay(adata, params):
    session = Session(adata.copy(), workflow="")
    entry = session.run(STEP, {"time_key": "t", **params})
    assert entry["status"] == "success"
    expected = adata.copy()
    periodic_genes(expected, "t", **params)
    pd.testing.assert_frame_equal(session.adata.var, expected.var)
    assert session.adata.var.loc[list(PEAKS), "periodic"].all()
    recorded = entry["params"]
    assert recorded["layer"] == "counts" and recorded["time_key"] == "t"
    if params.get("method") == "periodogram":
        assert recorded["alpha"] is None and recorded["n_harmonics"] is None

    (result,) = [r for r in session.results() if r["step"] == STEP]
    assert result["kind"] == "var_columns"
    assert "periodic" in result["location"]["var"]

    code = session.to_code()
    assert "sclab.tools.cellflow.periodic_genes(" in code
    assert ("alpha=" in code) == ("alpha" in params)  # the other method's: left out
    assert_same_adata(session.adata, exec_code(code, adata.copy()))

    target = Session(adata.copy(), workflow="")
    target.replay(session.history())
    pd.testing.assert_frame_equal(target.adata.var, session.adata.var)


def test_failure_is_recorded_with_the_error_type(adata):
    session = Session(adata.copy(), workflow="")
    entry = session.run(STEP, {"time_key": "t", "n": 4, "n_harmonics": 2})
    assert entry["status"] == "failed"
    assert entry["error"].startswith("TooFewBinsError: Not enough bins")
