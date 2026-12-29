"""Plugin steps: safe registration, constructor errors, the estimate hook."""

import numpy as np
import pytest

from sclab._methods_registry import (
    list_steps,
    methods_registry,
    register_step,
    unregister_step,
)
from sclab.dataset.processor.step import ProcessorStepBase
from sclab.examples.processor_steps import PeriodicGenes
from sclab.methods import unregister_step as exported
from sclab.session import Session

from .dataset.test_codegen import make_adata


@pytest.fixture(autouse=True)
def restore_registry():
    saved = {k: list(v) for k, v in methods_registry.items()}
    yield
    methods_registry.clear()
    methods_registry.update(saved)


def make_step(name, description, cls_name=None, **attrs):
    def function(self):
        pass

    attrs = {
        "name": name,
        "description": description,
        "params": [],
        "function": function,
        **attrs,
    }
    return type(cls_name or "Plug_" + name, (ProcessorStepBase,), attrs)


def test_duplicate_name_or_description_raises():
    register_step("Analysis")(make_step("plug_a", "Plug A"))
    with pytest.raises(ValueError, match="name 'plug_a' is already registered"):
        register_step("Analysis")(make_step("plug_a", "Other", "Clash1"))
    with pytest.raises(ValueError, match="description 'Plug A' is already"):
        register_step("Other category")(make_step("plug_b", "Plug A", "Clash2"))
    with pytest.raises(ValueError, match="description 'QC'"):  # a built-in step
        register_step("Analysis", description="QC")(make_step("plug_c", "C", "Clash3"))
    assert "Other category" not in methods_registry
    assert len(Session(make_adata()).steps()) > 0  # datasets still open


def test_same_class_twice_is_a_noop_and_reload_replaces():
    cls = make_step("plug_a", "Plug A")
    register_step("Analysis", order=5)(cls)
    register_step("Analysis", order=5)(cls)
    assert methods_registry["Analysis"].count(cls) == 1
    reloaded = make_step("plug_a", "Plug A")  # same module and qualname
    register_step("Analysis")(reloaded)
    assert methods_registry["Analysis"].count(reloaded) == 1
    assert cls not in methods_registry["Analysis"]
    register_step("Elsewhere")(reloaded)  # moved to another category
    assert reloaded not in methods_registry["Analysis"]
    assert methods_registry["Elsewhere"] == [reloaded]


def test_replace_takes_over_a_step_and_its_history_replays():
    params = {"time_key": "time", "layer": "counts"}
    original = Session(make_adata())
    original.run("periodic_genes", params)
    order = [s["name"] for s in list_steps()]

    class MyPeriodicGenes(PeriodicGenes):
        pass

    with pytest.raises(ValueError, match="name 'periodic_genes' is already"):
        register_step("Analysis")(MyPeriodicGenes)  # without replace, as before
    register_step("Analysis", replace=True)(MyPeriodicGenes)
    assert [s["name"] for s in list_steps()] == order  # in the same place
    assert PeriodicGenes not in methods_registry["Analysis"]

    session = Session(make_adata())
    assert type(session.processor.steps["Periodic Genes"]) is MyPeriodicGenes
    (entry,) = session.replay(original.history())
    assert entry["step"] == "Periodic Genes" and entry["status"] == "success"
    np.testing.assert_array_equal(
        session.adata.var["periodic"], original.adata.var["periodic"]
    )


def test_replace_needs_both_the_name_and_the_description():
    register_step("Analysis")(make_step("plug_a", "Plug A"))
    for name, description in [("plug_a", "Other"), ("plug_b", "Plug A")]:
        with pytest.raises(ValueError, match="is already registered"):
            register_step("Analysis", replace=True)(
                make_step(name, description, "Clash")
            )


def test_unregister_then_dataset_opens():
    cls = register_step("Plugin")(make_step("plug_a", "Plug A"))
    assert exported is unregister_step
    assert "Plug A" in [s["description"] for s in Session(make_adata()).steps()]
    assert unregister_step("plug_a") is cls
    assert "Plugin" not in methods_registry  # the empty category goes
    assert "Plug A" not in [s["description"] for s in Session(make_adata()).steps()]
    register_step("Plugin")(cls)  # the name is free again
    assert unregister_step(cls) is cls
    register_step("Plugin")(cls)
    assert unregister_step("Plug A") is cls  # by description
    with pytest.raises(KeyError):
        unregister_step("plug_a")


def test_constructor_error_marks_step_unavailable(caplog):
    def init(self, parent):
        raise RuntimeError("boom")

    register_step("Plugin")(make_step("plug_a", "Plug A", __init__=init))
    session = Session(make_adata())  # opens
    entry = {s["description"]: s for s in session.steps()}["Plug A"]
    assert not entry["available"]
    assert "RuntimeError: boom" in entry["unavailable"]
    assert any(r.exc_info for r in caplog.records if "Plug A" in r.getMessage())
    with pytest.raises(RuntimeError, match="not available"):
        session.run("plug_a")
    assert session.steps()  # and the other steps are fine
    assert {s["description"]: s for s in session.steps()}["QC"]["available"]


def test_estimate_hook():
    seen = []

    def estimate(cls, params, n_obs, n_vars):
        seen.append((params, n_obs, n_vars))
        return {"memory_bytes": n_obs * 8, "seconds_hint": 1.5, "basis": "~ 8 B/cell"}

    def broken(cls, params, n_obs, n_vars):
        raise ValueError("bad model")

    register_step("Plugin")(
        make_step("plug_a", "Plug A", estimate=classmethod(estimate))
    )
    register_step("Plugin")(make_step("plug_b", "Plug B"))
    register_step("Plugin")(
        make_step("plug_c", "Plug C", estimate=classmethod(broken))
    )
    adata = make_adata()
    session = Session(adata)
    assert session.estimate("plug_a") == {
        "memory_bytes": adata.n_obs * 8,
        "seconds_hint": 1.5,
        "basis": "~ 8 B/cell",
    }
    assert seen == [({}, adata.n_obs, adata.n_vars)]
    assert session.panel_state("plug_a")["estimate"]["memory_bytes"] == adata.n_obs * 8
    no_model = {"memory_bytes": None, "seconds_hint": None, "basis": "no model"}
    assert session.estimate("plug_b") == no_model
    assert session.estimate("plug_c") == no_model  # a failing hook: no model
    assert session.estimate("QC")["memory_bytes"] > 0  # built-in models unchanged
