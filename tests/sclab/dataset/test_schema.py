"""Steps declaring ``params``: widgets built from the schema, the resolved
panel state, and the old ``variable_controls`` path left as it was."""

import json

import pytest
from ipywidgets import (
    BoundedIntText,
    Checkbox,
    Dropdown,
    FloatSlider,
    IntRangeSlider,
    IntText,
    SelectMultiple,
)

from sclab import SCLabDashboard
from sclab.dataset.processor import schema as s
from sclab.dataset.processor.step import ProcessorStepBase

from ..test_utils import click
from .test_codegen import make_adata


class Toy(ProcessorStepBase):
    name = "toy"
    description = "Toy"
    params = [
        s.Choice("layer", "Layer", s.Layers(), s.CountsLayer(), help="Raw counts"),
        s.Int("n", "N", 5),
        s.Int("k", "K", 3, min=1, max=9),
        s.Float("res", "Resolution", 1.0, min=0.1, max=2.0, step=0.1),
        s.Bool("flag", "Flag", True, visible=s.has_batch_key, omit_hidden=True),
        s.Choice(
            "group",
            "Group",
            s.ObsColumns(),
            s.BatchKey(),
            enabled=lambda step, p: not p["flag"],
        ),
        s.Choice(
            "values", "Values", s.ObsValues("group"), multiple=True, select_new=True
        ),
        s.IntRange(
            "dims", "Dims", (1, 10), min=1, max=s.ObsmWidth("rep", otherwise=30)
        ),
        s.Choice("rep", "Rep", s.ObsmKeys(), s.ObsmKeys(prefer="X_pca")),
    ]
    actions = [
        s.Action(
            "count",
            "Count",
            enabled=lambda step, p: p["n"] > 0,
            tooltip=lambda step, p: f"{p['n']} times",
            style="info",
        )
    ]
    counted = 0

    def validate(self, params):
        return None if params["n"] > 0 else "N must be positive"

    def tool(self, params):
        return "Python · toy"

    def count(self):
        self.counted += self.variable_params["n"]

    def function(self, **params):
        self.ran_with = params


@pytest.fixture
def dash():
    dash = SCLabDashboard(make_adata())  # batch key "batch"
    dash.processor.add_steps(Toy, "Toys")
    return dash


def test_widgets_are_built_from_the_params(dash):
    step = dash.processor.steps["Toy"]
    c = step.variable_controls
    assert list(c) == [p.name for p in Toy.params]
    assert isinstance(c["layer"], Dropdown) and c["layer"].tooltip == "Raw counts"
    assert c["layer"].value == "counts" and c["layer"].description == "Layer"
    assert isinstance(c["n"], IntText) and isinstance(c["k"], BoundedIntText)
    assert (c["k"].min, c["k"].max) == (1, 9)
    assert isinstance(c["res"], FloatSlider) and c["res"].step == 0.1
    assert isinstance(c["flag"], Checkbox) and c["flag"].layout.display is None
    assert c["group"].value == "batch" and c["group"].disabled  # flag is set
    assert isinstance(c["values"], SelectMultiple) and c["values"].value == ()
    assert c["values"].options == {"": None, "b1": "b1", "b2": "b2"}
    assert isinstance(c["dims"], IntRangeSlider) and c["dims"].max == 30
    controls = step.controls.children
    run = controls.index(step.run_button)
    assert controls[run + 1] is step.tool_label
    assert controls[run + 2] is step.action_buttons["count"]


def test_panel_state_is_plain_data(dash):
    step = dash.processor.steps["Toy"]
    state = step.panel_state()
    json.dumps(state)
    assert state["params"]["layer"] == {
        "enabled": True,
        "options": [["counts", "counts"]],
        "value": "counts",
        "visible": True,
    }
    assert state["params"]["dims"]["max"] == 30
    assert state["reason"] is None and state["tool"] == "Python · toy"
    assert state["unavailable"] is None
    assert state["actions"] == {"count": {"enabled": True, "tooltip": "5 times"}}

    state = step.panel_state({**step.variable_params, "n": 0, "flag": False})
    assert state["reason"] == "N must be positive"
    assert state["actions"]["count"]["enabled"] is False
    assert state["params"]["group"]["enabled"] is True
    assert step.variable_controls["n"].value == 5  # the widgets are left as they were


def test_panel_state_tells_unavailable_from_blocked_by_inputs(dash):
    class NeedsPlugin(Toy):
        name, description = "needs_plugin", "Needs plugin"

        def unavailable(self, params):
            return "Needs myplugin: pip install myplugin" if params["n"] > 1 else None

        def validate(self, params):  # as many steps do: unavailable first
            return self.unavailable(params) or super().validate(params)

    dash.processor.add_steps(NeedsPlugin)
    step = dash.processor.steps["Needs plugin"]
    state = step.panel_state()
    assert state["unavailable"] == "Needs myplugin: pip install myplugin"
    assert state["reason"] is None and state["warning"] is None
    state = step.panel_state({**step.variable_params, "n": 0})
    assert state["unavailable"] is None and state["reason"] == "N must be positive"


def test_widgets_follow_the_resolved_state(dash):
    step = dash.processor.steps["Toy"]
    c = step.variable_controls
    c["n"].value = 0
    assert step.run_button.disabled and "N must be positive" in step.status.value
    assert step.action_buttons["count"].disabled
    c["n"].value = 2
    click(dash, step.action_buttons["count"])
    assert step.counted == 2 and step.action_buttons["count"].tooltip == "2 times"

    c["flag"].value = False
    assert not c["group"].disabled
    c["group"].value = "grp"  # ObsValues follows the chosen column
    assert c["values"].options == {"": None, "A": "A", "B": "B", "C": "C"}


def test_source_defaults_follow_the_setting_unless_chosen(dash):
    c = dash.processor.steps["Toy"].variable_controls
    for layer in ("raw", "other"):
        dash.dataset.adata.layers[layer] = dash.dataset.adata.layers["counts"].copy()
    dash.broker.publish("dset_anndata_layers_change")
    assert c["layer"].options == ("counts", "raw", "other")
    dash.counts_layer_dropdown.value = "raw"
    assert c["layer"].value == "raw"  # followed
    c["layer"].value = "counts"  # chosen
    dash.counts_layer_dropdown.value = "other"
    assert c["layer"].value == "counts"


def test_hidden_params_with_omit_hidden_are_not_passed(dash):
    step = dash.processor.steps["Toy"]
    assert step.variable_params["flag"] is True
    dash.processor.set_batch_key(None)
    assert step.variable_controls["flag"].layout.display == "none"
    assert "flag" not in step.variable_params
    step.run()
    assert "flag" not in step.ran_with and step.ran_with["n"] == 5


def test_multiple_choice_selects_new_options(dash):
    step = dash.processor.steps["Toy"]
    c = step.variable_controls
    c["flag"].value = False
    c["group"].value = "grp"
    c["values"].value = ("A",)
    obs = dash.dataset.adata.obs
    obs["grp"] = obs["grp"].cat.add_categories("D")
    obs.loc[obs.index[0], "grp"] = "D"
    dash.broker.publish("dset_metadata_change", dash.dataset.metadata, "grp")
    assert c["values"].value == ("A", "D")


def test_multiple_choice_takes_one_value_as_itself(dash):
    step = dash.processor.steps["Toy"]
    state = s.resolve(step, {"flag": False, "values": "b1"}, explicit=("values",))
    assert state["values"]["value"] == ("b1",)


def test_step_schema_is_plain_data():
    schema = s.step_schema(Toy)
    json.dumps(schema)
    assert schema["label"] == schema["short_label"] == "Toy"
    assert schema["params"][0] == {
        "type": "Choice",
        "name": "layer",
        "label": "Layer",
        "help": "Raw counts",
        "visible": None,
        "enabled": None,
        "omit_hidden": False,
        "options": {"source": "Layers(exclude_log1p=False)"},
        "default": {"source": "CountsLayer"},
        "multiple": False,
        "rows": None,
        "select_new": False,
        "unavailable": None,
    }
    assert schema["actions"][0]["name"] == "count"


def test_registered_steps_metadata():
    from sclab._methods_registry import get_sclab_methods

    steps = [c for group in get_sclab_methods().values() for c in group]
    pipeline = sorted((c.order, c.description) for c in steps if c.pipeline)
    assert [d for _, d in pipeline] == [
        "QC",
        "Preprocess",
        "PCA",
        "Integration",
        "Neighbors",
        "UMAP",
        "Cluster",
    ]
    assert all(len(c.short_label or s.step_title(c)) <= 14 for c in steps)
    short = {c.description: s.step_schema(c)["short_label"] for c in steps}
    assert short["Gene Expression"] == "Expression"
    assert short["Differential Expression"] == "DE"
    from sclab.examples.processor_steps import CombineDoublets

    assert len(s.step_schema(CombineDoublets)["short_label"]) <= 14

    category = {c.description: s.step_schema(c)["category"] for c in steps}
    assert category["QC"] == category["Cluster"] == "pipeline"
    assert category["Doublet Detection"] == category["Attach Metadata"] == "processing"
    assert category["Differential Expression"] == "analysis"
    hidden = [c.description for c in steps if s.step_schema(c)["hidden"]]
    assert hidden == ["Split Genomes"]
    combine = s.step_schema(CombineDoublets)
    assert combine["hidden"] and combine["category"] == "processing"
    assert combine["description"] == "Combine Doublet Calls"


def test_plugin_category_is_its_name():
    class Plugin(Toy):
        category = "MyPlugin"

    assert s.step_schema(Plugin)["category"] == "MyPlugin"


def test_variable_controls_and_params_are_exclusive(dash):
    with pytest.raises(TypeError, match="not both"):
        Toy(dash.processor, {}, {"n": IntText()})


def test_migrated_steps_have_plain_panel_states(dash):
    steps = [st for st in dash.processor.steps.values() if getattr(st, "params", None)]
    assert {st.description for st in steps} >= {
        "QC",
        "Preprocess",
        "PCA",
        "Integration",
        "Neighbors",
        "Transfer Metadata",
        "UMAP",
        "Cluster",
        "Doublet Detection",
        "Combine Doublet Calls",
        "Differential Expression",
        "Gene Expression",
        "Attach Metadata",
        "Guided Pseudotime",
    }
    for step in steps:
        state = step.panel_state()
        json.dumps(state)
        assert list(state["params"]) == list(step.variable_controls)
        for text in (state["reason"], state["tool"]):
            assert text is None or "<" not in text
        json.dumps(s.step_schema(type(step)))
    pca = dash.processor.steps["PCA"].panel_state()
    assert (
        pca["reason"] == "adata.X looks like raw counts. Run the Preprocess step first"
    )
    assert pca["actions"]["plot_variance_ratio"]["enabled"] is False


def test_a_label_may_follow_the_params(dash):
    step = dash.processor.steps["Differential Expression"]
    params = {p["name"]: p for p in s.step_schema(type(step))["params"]}
    assert params["override_layer"]["label"] == {"source": "dynamic"}
    assert "label" not in step.panel_state()["params"]["method"]  # a fixed label
    box = step.variable_controls["override_layer"]
    assert box.description == "Override layer (X)"
    step.variable_controls["method"].value = "pseudobulk_limma"
    assert box.description == "Override layer (counts)"
    label = step.panel_state()["params"]["override_layer"]["label"]
    assert label == "Override layer (counts)"


def test_text_with_options_is_a_combobox_keeping_offered_values(dash):
    step = dash.processor.steps["Gene Expression"]
    box = step.variable_controls["gene_input"]
    assert type(box).__name__ == "Combobox" and box.ensure_option
    genes = list(dash.dataset.adata.var_names)
    assert list(box.options) == genes
    state = step.panel_state({"gene_input": genes[1]})["params"]["gene_input"]
    assert state["value"] == genes[1] and state["options"][1] == [genes[1]] * 2
    # a value not offered (e.g. a gene removed) becomes the default
    assert (
        step.panel_state({"gene_input": "nope"})["params"]["gene_input"]["value"] == ""
    )
    params = {p["name"]: p for p in s.step_schema(type(step))["params"]}
    assert params["gene_input"]["options"] == {"source": "dynamic"}


def test_log_float_is_a_log_slider_and_data_has_no_control(dash):
    step = dash.processor.steps["Guided Pseudotime"]
    slider = step.variable_controls["residue_threshold"]
    assert type(slider).__name__ == "FloatLogSlider"
    assert (slider.min, slider.max, slider.base, slider.value) == (-3, 0, 10, 1.0)
    guide = step.variable_controls["guide"]
    assert guide.value is None and guide not in step.controls_list
    path = {"path": "auto", "basis": "X_pca", "dims": [0, 1]}
    guide.value = path  # set by drawing
    assert step.variable_params["guide"] == path
    params = {p["name"]: p for p in s.step_schema(type(step))["params"]}
    assert params["residue_threshold"]["log"] is True
    assert params["guide"]["type"] == "Data"


def test_transfer_metadata_shows_periodic_controls_for_numeric_columns(dash):
    c = dash.processor.steps["Transfer Metadata"].variable_controls
    hidden = {k for k, w in c.items() if w.layout.display == "none"}
    assert hidden == {"periodic", "vmin", "vmax"}
    c["column"].value = "time"  # numeric
    assert c["periodic"].layout.display is None and c["vmin"].layout.display == "none"
    c["periodic"].value = True
    assert c["vmin"].layout.display is None and c["vmax"].layout.display is None
    c["column"].value = "grp"  # categorical
    assert {k for k, w in c.items() if w.layout.display == "none"} == hidden
    c["group_key"].value = "grp"
    assert list(c["source_group"].options) == ["", "A", "B", "C"]


def test_title_is_shown_but_description_keys_the_step(dash):
    # users index steps[...] and saved histories name steps by description
    step = dash.processor.steps["Differential Expression"]
    assert s.step_schema(type(step))["label"] == "Differential expression"
    analysis = dash.processor.step_groups["Analysis"]
    assert "Differential expression" in analysis.titles
    assert "Differential Expression" not in analysis.titles
