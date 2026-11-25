"""The "Combine calls" area of the Doublet Detection step: the hidden "Combine
Doublet Calls" step, its auto-combine after a detection run, its Drop doublets
button, history replay (old standalone-step histories included) and code."""

import json
import threading

import numpy as np
import pandas as pd
import pytest

import sclab.examples.processor_steps._doublet_detection as detection_mod
from sclab import SCLabDashboard
from sclab.dataset.plotter import Plotter

from ..test_background_jobs import FakeLoop
from ..test_utils import click, run_step
from .test_codegen import assert_readable, assert_same_adata, exec_code, make_adata

STEP = "Combine Doublet Calls"
DETECTION = "Doublet Detection"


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


@pytest.fixture
def fake_scrublet(monkeypatch):
    """Doublet Detection's scrublet: the labels of ``with_calls``, any layer."""
    labels = with_calls(("scrublet",)).obs["scrublet_label"]

    def scrublet(adata, key_added, **_):
        adata.obs[f"{key_added}_label"] = labels.to_numpy()

    monkeypatch.setattr(detection_mod, "scrublet", scrublet)
    return labels


def assert_same_obs(adata, executed):
    """The dashboard adds a counts layer on load, which the emitted code does not."""
    pd.testing.assert_frame_equal(adata.obs, executed.obs)
    assert adata.uns["doublet"] == executed.uns["doublet"]


def steps_of(dash):
    return [e["step"] for e in dash.processor.step_history]


def test_disabled_with_a_reason_until_a_method_was_run():
    dash = SCLabDashboard(make_adata())
    step = dash.processor.steps[STEP]
    assert STEP not in dash.processor.step_groups["Processing"].titles  # hidden
    assert step.controls in dash.processor.steps[DETECTION].controls.children
    assert step.run_button.disabled and step.drop_button.disabled
    assert all(c.disabled for c in step.variable_controls.values())
    assert "Run a detection method first" in step.status.value
    with pytest.raises(ValueError, match="Run a detection method first"):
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
    assert not step.run_button.disabled and not methods.disabled
    assert step.status.value == ""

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

    # the columns dropped (or another dataset loaded): disabled again
    adata.obs.drop(columns=[f"{m}_label" for m in methods.options], inplace=True)
    dash.broker.publish("dset_metadata_change", dash.dataset.metadata)
    assert methods.options == () and methods.disabled
    assert step.run_button.disabled and "detection method first" in step.status.value


def test_combines_after_each_detection_run(fake_scrublet):
    dash = SCLabDashboard(with_calls(("scDblFinder",)))
    combine = dash.processor.steps[STEP]
    combine.variable_controls["rule"].value = "all"
    detection = dash.processor.steps[DETECTION]
    detection.run(flavor="scrublet")

    assert detection.run_button.button_style == "success"
    assert combine.run_button.button_style == "success"
    assert not dash.broker.exceptions_log
    assert steps_of(dash) == [DETECTION, STEP]  # the combine after the detection
    # the new method added to the selection, with the current rule
    assert combine.variable_controls["methods"].value == ("scDblFinder", "scrublet")
    assert dash.processor.step_history[-1]["params"] == dict(
        methods=["scDblFinder", "scrublet"], rule="all"
    )
    obs = dash.dataset.adata.obs
    both = (obs["scrublet_label"] == "doublet") & (
        obs["scDblFinder_label"] == "doublet"
    )
    assert ((obs["doublet_label"] == "doublet") == both).all()
    assert not combine.drop_button.disabled

    detection.run(flavor="scrublet")  # each run: its own combine entry
    assert steps_of(dash) == [DETECTION, STEP, DETECTION, STEP]


def test_no_combine_after_a_failed_run(monkeypatch):
    def scrublet(adata, **_):
        raise RuntimeError("boom")

    monkeypatch.setattr(detection_mod, "scrublet", scrublet)
    dash = SCLabDashboard(with_calls())
    dash.processor.steps[DETECTION].run(flavor="scrublet")
    assert [(e["step"], e["status"]) for e in dash.processor.step_history] == [
        (DETECTION, "failed")
    ]


def test_background_run_combines_on_the_main_thread_in_one_render(
    fake_scrublet, monkeypatch
):
    renders = []
    make_new_figure = Plotter.make_new_figure

    def counting(self, *args, **kwargs):
        renders.append(threading.current_thread())
        return make_new_figure(self, *args, **kwargs)

    monkeypatch.setattr(Plotter, "make_new_figure", counting)
    combined_on = []
    combine_function = detection_mod.CombineDoublets.function

    def spy(self, *args, **kwargs):
        combined_on.append(threading.current_thread())
        return combine_function(self, *args, **kwargs)

    monkeypatch.setattr(detection_mod.CombineDoublets, "function", spy)

    dash = SCLabDashboard(make_adata())
    jobs = dash.broker.jobs
    jobs.loop = FakeLoop()
    jobs.beat_timeout = 0  # no frontend: resume on the timer
    detection = dash.processor.steps[DETECTION]
    combine = dash.processor.steps[STEP]
    detection.variable_controls["flavor"].value = "scrublet"
    renders.clear()
    detection.run_button.click()
    assert jobs.busy
    assert combine.run_button.disabled and combine.drop_button.disabled  # locked
    jobs.loop.pump(jobs)

    assert not dash.broker.exceptions_log
    assert combined_on == [threading.main_thread()]
    assert renders == [threading.main_thread()]  # one redraw for both
    assert steps_of(dash) == [DETECTION, STEP]
    assert detection.run_button.button_style == "success"
    assert combine.run_button.button_style == "success"
    assert not combine.run_button.disabled and not combine.drop_button.disabled
    assert not combine.variable_controls["methods"].disabled
    obs = dash.dataset.adata.obs
    assert (obs["doublet_label"] == fake_scrublet.to_numpy()).all()


def test_combine_button_after_a_rule_change():
    adata = with_calls()
    dash = SCLabDashboard(adata.copy())
    step = dash.processor.steps[STEP]
    click(dash, step.run_button)
    assert dash.processor.step_history[-1]["params"]["rule"] == "any"
    step.variable_controls["rule"].value = "all"
    click(dash, step.run_button)
    obs = dash.dataset.adata.obs
    both = (obs["scrublet_label"] == "doublet") & (
        obs["scDblFinder_label"] == "doublet"
    )
    assert ((obs["doublet_label"] == "doublet") == both).all()
    assert steps_of(dash) == [STEP, STEP]
    assert dash.processor.step_history[-1]["params"] == dict(
        methods=["scDblFinder", "scrublet"], rule="all"
    )

    code = dash.generate_code()
    assert_readable(code)
    assert code.count("sclab.tools.doublet_detection.combine_doublets(") == 2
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


def test_detection_history_replays_without_extra_combines(fake_scrublet, tmp_path):
    adata = with_calls(("scDblFinder",))
    dash = SCLabDashboard(adata.copy())
    dash.processor.steps[STEP].variable_controls["rule"].value = "majority"
    dash.processor.steps[DETECTION].run(flavor="scrublet")
    click(dash, dash.processor.steps[STEP].drop_button)
    assert steps_of(dash) == [DETECTION, STEP, "filter_rows"]
    result = dash.dataset.adata

    path = tmp_path / "history.json"
    dash.processor.save_step_history(path)
    replayed = SCLabDashboard(adata.copy())
    replayed.processor.load_step_history(path)
    replayed.processor.apply_step_history()  # the recorded combine, not another
    assert steps_of(replayed) == steps_of(dash)
    assert_same_adata(result, replayed.dataset.adata)

    code = dash.generate_code()
    assert code.count("combine_doublets(") == 1 and 'rule="majority"' in code


@pytest.mark.parametrize("pre_05", [False, True])
def test_old_standalone_step_history_replays(tmp_path, pre_05):
    """Saved when "Combine Doublet Calls" was a step of its own in the list."""
    adata = with_calls()
    if pre_05:
        history = [
            {
                "step_description": STEP,
                "params": {"methods": ["scrublet", "scDblFinder"], "rule": "majority"},
            }
        ]
    else:
        history = [
            {
                "step": STEP,
                "params": {"methods": ["scrublet", "scDblFinder"], "rule": "majority"},
                "status": "success",
                "error": None,
                "shape_before": list(adata.shape),
                "shape_after": list(adata.shape),
            }
        ]
    path = tmp_path / "old.json"
    path.write_text(json.dumps(history))

    dash = SCLabDashboard(adata.copy())
    dash.processor.load_step_history(path)
    dash.processor.apply_step_history()
    assert steps_of(dash) == [STEP]
    obs = dash.dataset.adata.obs
    both = (obs["scrublet_label"] == "doublet") & (
        obs["scDblFinder_label"] == "doublet"
    )  # majority of two: both
    assert ((obs["doublet_label"] == "doublet") == both).all()
    code = dash.generate_code()
    combine = "# Combine Doublet Calls\nsclab.tools.doublet_detection.combine_doublets("
    assert combine in code
    assert_same_obs(dash.dataset.adata, exec_code(code, adata.copy()))
