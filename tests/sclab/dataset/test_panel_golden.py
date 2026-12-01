"""Golden snapshot of every step panel, as the user sees it.

Records the processor's step accordions (titles, order) and each shown widget
of each panel (type, label, value, options, bounds, enabled, tooltip; the
status and tool lines) on fixture datasets, before and after dataset events.
A change to what users see fails this test; if it is intended, regenerate the
snapshot with ``SCLAB_UPDATE_GOLDEN=1`` and review the diff of
``golden/panels.json``.

Packages whose presence changes panels are pinned, so the snapshot does not
depend on the environment: the doublet detection backends are all
"installed", scanorama is "missing".
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ipywidgets import Accordion, Box, Widget

import sclab._compat as compat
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
    groups.pop("Selection Controls")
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
    return snaps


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
