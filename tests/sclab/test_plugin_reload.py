"""Reloading a plugin in a live process: unregister, register, refresh_steps."""

import gc
import weakref

import pytest

from sclab import _citations, citations, workflows
from sclab._methods_registry import methods_registry, register_step, unregister_step
from sclab.dataset.processor import _codegen, codegen, viewers
from sclab.dataset.processor.step import ProcessorStepBase
from sclab.examples.processor_steps import PeriodicGenes
from sclab.methods import register_viewer, unregister_viewer
from sclab.session import Session
from sclab.workflows import Slot, Workflow

from .dataset.test_codegen import make_adata
from .test_plugin_registry import make_step

BIBTEX = "@article{k, author = {Doe, Jane}, title = {T}, journal = {J}, year = 2025, doi = {10.1/x}}"


@pytest.fixture(autouse=True)
def restore_registries():
    saved = {k: list(v) for k, v in methods_registry.items()}
    dicts = [
        viewers._registered,
        workflows._registered,
        _codegen._CODEGEN,
        citations._registered,
        _citations.REFERENCES,
    ]
    copies = [dict(d) for d in dicts]
    yield
    methods_registry.clear()
    methods_registry.update(saved)
    for d, copy in zip(dicts, copies):
        d.clear()
        d.update(copy)


def scores(adata, result):
    return None


def listening_step(name, description):
    """A step that subscribes both ways: by hand and by ``<event>_callback``."""

    def __init__(self, parent):
        ProcessorStepBase.__init__(self, parent)
        self.broker.subscribe("dset_state_change", self.on_change)

    def on_change(self):
        pass

    attrs = {"__init__": __init__, "on_change": on_change}
    attrs["dspr_batch_key_change_callback"] = lambda self, old, new: None
    return make_step(name, description, **attrs)


def stale(session):
    """Step instances the broker still holds that the session does not."""
    steps = list(session.processor.steps.values())
    broker = session.broker
    held = [c for c in broker.clients] + [
        getattr(callback, "__self__", None)
        for callbacks in broker._subscribers.values()
        for callback in callbacks
    ]
    return [c for c in held if isinstance(c, ProcessorStepBase) and c not in steps]


def test_plugin_reload_cycle():
    register_step("Plugin")(listening_step("plug_a", "Plug A"))
    register_step("Plugin")(listening_step("plug_b", "Plug B"))
    slots = [Slot("plug_a"), Slot("plug_b")]
    workflows.register(Workflow("Plug flow", steps=slots), "plug_flow")
    register_viewer("plug_a", scores)
    codegen.register_step_codegen("Plug A", lambda params: "plug_a(adata)")
    citations.register("plug2025", BIBTEX)
    assert list(citations.registered()) == ["plug2025"]
    citations.register("plug2025", citations.registered()["plug2025"])  # round trips

    s = Session(make_adata(), workflow="plug_flow")
    heard = []
    s.broker.subscribe("step_plug_a_ended", lambda **_: heard.append(1))  # an app's
    s.run("plug_a")
    s.run("plug_b")
    history = s.history()
    uns = s.adata.uns["sclab"]["history"]
    old = weakref.ref(s.processor.steps["Plug A"])
    assert "plug_a(adata)" in s.to_code()

    workflows.unregister("plug_flow")
    unregister_viewer("plug_a", "scores")
    codegen.unregister_step_codegen("Plug A")
    citations.unregister("plug2025")
    unregister_step("plug_a")
    unregister_step("plug_b")
    assert "plug_flow" not in workflows.builtin()
    assert not viewers._registered and not citations.registered()

    class MyPeriodicGenes(PeriodicGenes):
        pass

    register_step("Analysis", replace=True)(MyPeriodicGenes)
    new_cls = register_step("Plugin")(listening_step("plug_a", "Plug A"))
    s.refresh_steps()
    s.refresh_steps()  # safe to repeat

    steps = s.processor.steps
    assert type(steps["Plug A"]) is new_cls
    assert type(steps[PeriodicGenes.description]) is MyPeriodicGenes
    assert "Plug B" not in steps and "filter_rows" in steps
    assert [st["name"] for st in s.steps()].count("plug_a") == 1
    assert stale(s) == []
    gc.collect()
    assert old() is None
    assert s.history() == history and s.adata.uns["sclab"]["history"] == uns

    s.run("plug_a")
    assert len(heard) == 2  # the app's listener outlives the old step
    assert len(s.history()) == 3
    assert "# Plug B: no code available" in s.to_code()
    with pytest.raises(ValueError, match="Plug B.*not a step of this dashboard"):
        Session(make_adata(), workflow="").replay(history)


def test_unknown_and_sclabs_own_raise():
    for call in (
        lambda: workflows.unregister("nope"),
        lambda: workflows.unregister("standard"),
        lambda: unregister_viewer("nope", "scores"),
        lambda: codegen.unregister_step_codegen("nope"),
        lambda: codegen.unregister_step_codegen("filter_rows"),
        lambda: citations.unregister("nope"),
        lambda: citations.unregister("scanpy"),
    ):
        with pytest.raises(KeyError):
            call()
    assert "standard" in workflows.builtin() and "scanpy" in _citations.REFERENCES


def test_unregister_step_codegen_gives_sclabs_back():
    own = _codegen._CODEGEN["filter_rows"]
    codegen.register_step_codegen("filter_rows", lambda params: "mine()")
    codegen.unregister_step_codegen("filter_rows")
    assert _codegen._CODEGEN["filter_rows"] is own
