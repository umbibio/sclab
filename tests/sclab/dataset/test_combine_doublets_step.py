"""Combine Doublet Calls: the step, its Drop doublets button, history replay and code."""

import numpy as np
import pandas as pd
import pytest

from sclab import SCLabDashboard

from ..test_utils import click, run_step
from .test_codegen import assert_readable, assert_same_adata, exec_code, make_adata

STEP = "Combine Doublet Calls"


def with_calls(methods=("scrublet", "scDblFinder")):
    """The dashboard's test data, plus the labels doublet detection would add."""
    adata = make_adata()
    rng = np.random.default_rng(0)
    for method in methods:
        called = rng.random(adata.n_obs) < 0.2
        adata.obs[f"{method}_label"] = pd.Categorical(
            np.where(called, "doublet", "singlet"), ["singlet", "doublet"]
        )
    return adata


def assert_same_obs(adata, executed):
    """The dashboard adds a counts layer on load, which the emitted code does not."""
    pd.testing.assert_frame_equal(adata.obs, executed.obs)
    assert adata.uns["doublet"] == executed.uns["doublet"]


def test_disabled_until_a_method_was_run():
    dash = SCLabDashboard(make_adata())
    step = dash.processor.steps[STEP]
    assert step.run_button.disabled
    assert "Doublet Detection" in step.status.value
    assert step.drop_button.disabled
    with pytest.raises(ValueError, match="Run a Doublet Detection"):
        step.run()
    assert not dash.processor.step_history


def test_methods_follow_the_columns_present():
    dash = SCLabDashboard(make_adata())
    step = dash.processor.steps[STEP]
    methods = step.variable_controls["methods"]
    assert methods.options == ()

    adata = dash.dataset.adata
    for method in ("scrublet", "scDblFinder"):  # as the detection step does
        adata.obs[f"{method}_label"] = pd.Categorical(["singlet"] * adata.n_obs)
        dash.broker.publish(
            "dset_metadata_change", dash.dataset.metadata, f"{method}_label"
        )
    assert methods.options == ("scDblFinder", "scrublet")
    assert methods.value == ("scDblFinder", "scrublet")
    assert not step.run_button.disabled

    methods.value = ("scrublet",)
    adata.obs["doubletdetection_label"] = pd.Categorical(["singlet"] * adata.n_obs)
    dash.broker.publish(
        "dset_metadata_change", dash.dataset.metadata, "doubletdetection_label"
    )
    assert methods.options == ("doubletdetection", "scDblFinder", "scrublet")
    # the new method is selected, the unselected one stays so
    assert methods.value == ("doubletdetection", "scrublet")

    methods.value = ()
    assert step.run_button.disabled and "at least one" in step.status.value


def test_combine_records_history_and_code():
    adata = with_calls()
    dash = SCLabDashboard(adata.copy())
    step = dash.processor.steps[STEP]
    step.variable_controls["rule"].value = "all"
    run_step(dash, STEP)
    obs = dash.dataset.adata.obs
    both = (obs["scrublet_label"] == "doublet") & (
        obs["scDblFinder_label"] == "doublet"
    )
    assert ((obs["doublet_label"] == "doublet") == both).all()
    assert dash.processor.step_history[-1]["params"] == dict(
        methods=["scDblFinder", "scrublet"], rule="all"
    )

    code = dash.generate_code()
    assert_readable(code)
    assert "sclab.tools.doublet_detection.combine_doublets(" in code
    assert 'rule="all"' in code
    assert_same_obs(dash.dataset.adata, exec_code(code, adata.copy()))


def test_drop_doublets_is_a_recorded_filter(tmp_path):
    adata = with_calls()
    dash = SCLabDashboard(adata.copy())
    step = dash.processor.steps[STEP]
    assert step.drop_button.disabled  # not combined yet
    run_step(dash, STEP)
    assert not step.drop_button.disabled
    n_doublets = int((dash.dataset.adata.obs["doublet_label"] == "doublet").sum())
    assert 0 < n_doublets < adata.n_obs

    click(dash, step.drop_button)
    result = dash.dataset.adata
    assert result.n_obs == adata.n_obs - n_doublets
    assert (result.obs["doublet_label"] == "singlet").all()
    assert step.drop_button.disabled  # no doublet left

    entry = dash.processor.step_history[-1]
    assert entry["step"] == "filter_rows" and entry["status"] == "success"
    assert entry["params"] == dict(
        filters={"doublet_label": {"isin": ["doublet"]}}, n=n_doublets, drop=True
    )

    code = dash.generate_code()
    assert_readable(code)
    assert (
        '# filter_rows\nmask = adata.obs["doublet_label"].isin(["doublet"])\n'
        "adata = adata[~mask].copy()"
    ) in code
    assert_same_obs(result, exec_code(code, adata.copy()))

    path = tmp_path / "history.json"
    dash.processor.save_step_history(path)
    replayed = SCLabDashboard(adata.copy())
    replayed.processor.load_step_history(path)
    replayed.processor.apply_step_history()
    assert_same_adata(result, replayed.dataset.adata)
    assert replayed.dataset.adata.n_obs == result.n_obs
