"""Golden snapshot of every step panel, as the user sees it.

Records the processor's step accordions (titles, order) and each shown widget
of each panel (type, label, value, options, bounds, enabled, tooltip; the
status and tool lines) on fixture datasets, before and after dataset events.
A change to what users see fails this test; if it is intended, regenerate the
snapshot with ``SCLAB_UPDATE_GOLDEN=1`` and review the diff of
``golden/panels.json``.

Packages whose presence changes panels are pinned, so the snapshot does not
depend on the environment: the doublet detection backends and the
pseudobulk DE packages are all "installed", scanorama is "missing".
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ipywidgets import Accordion, Box, Widget

import sclab._compat as compat
import sclab.examples.processor_steps._differential_expression as de_mod
import sclab.examples.processor_steps._doublet_detection as detection_mod
from sclab import SCLabDashboard

from ..test_utils import run_step
from .test_codegen import make_adata

GOLDEN = Path(__file__).parent / "golden" / "panels.json"
TRAITS = (
    "description",
    "value",
    "rows",
    "min",
    "max",
    "step",
    "placeholder",
    "tooltip",
    "disabled",
    "continuous_update",
    "button_style",
)


def _plain(value):
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, str):  # absolute paths of the (temporary) working directory
        return value.replace(str(Path.cwd().resolve()), "<cwd>").replace(
            str(Path.cwd()), "<cwd>"
        )
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return str(value)


def _shown(widget: Widget) -> bool:
    layout = widget.layout
    return layout.display != "none" and layout.visibility != "hidden"


def record(widget: Widget) -> dict | None:
    """What the user sees of ``widget``; None if it is hidden."""
    if not _shown(widget):
        return None
    out = {"type": type(widget).__name__}
    if isinstance(widget, Accordion):
        out["titles"] = list(widget.titles)
    if isinstance(widget, Box):
        out["children"] = [r for c in widget.children if (r := record(c))]
        return out
    for trait in TRAITS:
        if widget.has_trait(trait) and getattr(widget, trait) is not None:
            out[trait] = _plain(getattr(widget, trait))
    if hasattr(widget, "_options_full"):  # label, value pairs
        out["options"] = _plain(widget._options_full)
    elif widget.has_trait("options"):  # a Combobox: the gene names
        out["n_options"] = len(widget.options)
    if widget.layout.width:
        out["width"] = widget.layout.width
    return out


def snapshot(dash: SCLabDashboard) -> dict:
    processor = dash.processor
    assert not dash.broker.exceptions_log, dash.broker.exceptions_log
    groups = dict(
        zip(processor.main_accordion.titles, processor.main_accordion.children)
    )
    groups.pop("Selection controls")
    return {
        group: {
            title: record(panel)
            for title, panel in zip(accordion.titles, accordion.children)
        }
        for group, accordion in groups.items()
    }


@pytest.fixture
def pinned(monkeypatch, tmp_path):
    # the file browsers show the working directory's name and listing
    (tmp_path / "workspace").mkdir()
    monkeypatch.chdir(tmp_path / "workspace")
    for name in (
        "_r_available",
        "_pyscdblfinder_available",
        "doubletdetection_is_available",
        "scrublet_is_available",
    ):
        monkeypatch.setattr(detection_mod, name, lambda: True)
    for name in (
        "pylimma_is_available",
        "edgepython_is_available",
        "pydeseq2_is_available",
    ):
        monkeypatch.setattr(de_mod, name, lambda: True)
    original = compat.missing
    monkeypatch.setattr(
        compat,
        "missing",
        lambda feature: (
            "Needs scanorama" if feature == "scanorama" else original(feature)
        ),
    )


def take_snapshots() -> dict:
    snaps = {}

    # raw counts with a batch column: the dashboard's batch key
    dash = SCLabDashboard(make_adata())
    snaps["raw"] = snapshot(dash)

    # after the standard steps and their events
    for name in ("QC", "Preprocess", "PCA", "Neighbors"):
        run_step(dash, name)
    snaps["processed"] = snapshot(dash)

    # a doublet detection method was run (its labels), as the step publishes
    adata = dash.dataset.adata
    adata.obs["scrublet_label"] = pd.Categorical(
        np.where(np.arange(adata.n_obs) % 7 == 0, "doublet", "singlet")
    )
    dash.broker.publish("dset_metadata_change", dash.dataset.metadata, "scrublet_label")
    snaps["doublet_calls"] = snapshot(dash)

    # reloaded processed data, without a batch key; then a new counts layer
    processed = dash.dataset.adata.copy()
    del processed.obs["batch"]
    processed.layers["raw"] = processed.layers["counts"].copy()
    dash = SCLabDashboard(processed)
    snaps["reloaded"] = snapshot(dash)
    dash.counts_layer_dropdown.value = "raw"
    snaps["counts_layer_changed"] = snapshot(dash)

    # the Differential Expression panel as its controls change
    de = dash.processor.steps["Differential Expression"]
    for scenario, values in DE_CHOICES:
        for key, value in values.items():
            if key == "counts_layer":
                dash.counts_layer_dropdown.value = value
            else:
                de.variable_controls[key].value = value
        snaps[scenario] = {"Analysis": {"Differential expression": record(de.controls)}}

    # Gene Expression, Attach Metadata and Guided Pseudotime as they are used
    ge = dash.processor.steps["Gene Expression"]
    ge.variable_controls["gene_input"].value = ge.variable_controls[
        "gene_input"
    ].options[3]
    ge.variable_controls["time_key"].value = "time"
    snaps["ge_gene"] = {"More steps": {"Gene expression": record(ge.controls)}}

    pd.DataFrame({"grp": ["A", "B"], "site": ["x", "y"], "age": [1, 2]}).to_csv(
        "meta.csv", index=False
    )
    am = dash.processor.steps["Attach Metadata"]
    am.variable_controls["path"]._on_file(Path("meta.csv"))
    snaps["am_table"] = {"More steps": {"Attach metadata": record(am.controls)}}
    am.variable_controls["key"].value = "grp"
    snaps["am_matched"] = {"More steps": {"Attach metadata": record(am.controls)}}

    gp = dash.processor.steps["Guided Pseudotime"]
    dash.plotter.controls.dict["data_key"].value = "Y_array2"  # the loop
    gp.start_drawing_button.click()
    snaps["gp_drawing"] = {"More steps": {"Guided pseudotime": record(gp.controls)}}
    dash.plotter.dplt_layout_shapes_change_callback([{"name": "", "path": CIRCLE}])
    gp.start_drawing_button.click()
    snaps["gp_drawn"] = {"More steps": {"Guided pseudotime": record(gp.controls)}}
    gp.variable_controls["residue_threshold"].value = 0.5
    gp.variable_controls["use_rep"].value = "Y_array4"
    run_step(dash, "Guided Pseudotime")
    snaps["gp_run"] = {"More steps": {"Guided pseudotime": record(gp.controls)}}
    return snaps


# a closed path drawn around the loop of Y_array2
CIRCLE = "M1,0L0.7,0.7L0,1L-0.7,0.7L-1,0L-0.7,-0.7L0,-1L0.7,-0.7L1,0"

# scenario, then the values set in order (as a user would)
DE_CHOICES = [
    ("de_groupby", {"groupby": "grp"}),
    (
        "de_pseudobulk",
        {"groups": ("B",), "reference": "A", "method": "pseudobulk_limma"},
    ),
    ("de_sample_key", {"sample_key": "quadrant", "override_layer": True}),
    ("de_override", {"layer": "counts", "method": "t-test"}),
    ("de_override_counts_layer", {"counts_layer": "counts"}),
    ("de_regroup", {"override_layer": False, "groupby": "scrublet_label"}),
    ("de_cell_identity", {"cell_identity": "grp", "name": "x"}),
    ("de_no_groupby", {"groupby": None}),
]


def test_step_panels_match_the_golden_snapshot(pinned):
    snaps = json.loads(json.dumps(take_snapshots()))  # as stored
    if os.environ.get("SCLAB_UPDATE_GOLDEN"):
        GOLDEN.parent.mkdir(exist_ok=True)
        GOLDEN.write_text(json.dumps(snaps, indent=1) + "\n")
    golden = json.loads(GOLDEN.read_text())
    assert snaps.keys() == golden.keys()
    differ = [
        f"{scenario}: {group}: {step}: {diff}"
        for scenario, groups in golden.items()
        for group, steps in groups.items()
        for step, panel in steps.items()
        if (diff := _diff(snaps[scenario].get(group, {}).get(step), panel))
    ]
    assert not differ, "\n".join(differ)
    assert snaps == golden  # e.g. a step added


def _diff(new, old, path="") -> str | None:
    """Where ``new`` first differs from ``old``."""
    if isinstance(new, dict) and isinstance(old, dict) and new.keys() == old.keys():
        diffs = (_diff(new[k], old[k], f"{path}.{k}") for k in old)
        return next((d for d in diffs if d), None)
    if isinstance(new, list) and isinstance(old, list) and len(new) == len(old):
        diffs = (_diff(n, o, f"{path}[{i}]") for i, (n, o) in enumerate(zip(new, old)))
        return next((d for d in diffs if d), None)
    return None if new == old else f"{path}: {old!r} -> {new!r}"
