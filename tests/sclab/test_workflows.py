"""Workflows: the TOML model, its checks and editing, and their effect on the
steps' defaults, headless and in the dashboard."""

import json
import types

import pytest

from sclab import workflows
from sclab.dataset.processor import schema
from sclab.dataset.processor.step import ProcessorStepBase
from sclab.session import Session
from sclab.workflows import Workflow, load

from .dataset.test_codegen import make_adata

EDITED = """
sclab_workflow = 1
name = "Edited \\"one\\" é"
description = "two\\nlines"

[plot]
color = "batch"
marker_size = 2.5

[[steps]]
step = "qc"
id = "qc_strict"
label = "QC (strict)"
defaults = { min_genes = 10, min_counts = 100 }

[[steps]]
step = "neighbors"
when = "has_counts"
defaults = { metric = "cosine", dims = [1, 20], group_by_batch = false }
plot = { show_density = true }
"""


def no_batch_adata():
    adata = make_adata()
    del adata.obs["batch"]
    return adata


# ---- the model ----------------------------------------------------------------
def test_builtins_are_valid_and_round_trip():
    found = workflows.builtin()
    assert list(found) == ["standard", "transfer_metadata"]
    for key, wf in found.items():
        assert wf.validate() == [], key
        assert load(wf.to_toml()).to_dict() == wf.to_dict()
        assert load(key) == wf == load(wf.name.upper())
    standard = found["standard"]
    assert [s.step for s in standard.steps] == [
        "qc",
        "preprocess",
        "pca",
        "integration",
        "neighbors",
        "umap",
        "cluster",
        "transfer_metadata",
    ]
    assert standard.slot("preprocess").defaults == {
        "hvg_methods": ["seurat", "seurat_v3_paper"]
    }
    integration = standard.slot("integration")
    assert (integration.when, integration.defaults) == (
        "has_batches",
        {"flavor": "rpca", "use_rep": "X_pca"},
    )
    transfer = found["transfer_metadata"]
    assert transfer.slot("integration").defaults == {"flavor": "cca"}
    assert transfer.slot("neighbors").defaults == {"group_by_batch": True}


def test_to_toml_writes_non_ascii_as_is():
    name = 'Neighbors · 2 \U0001f9ec "q" \\ \t\x7f'
    wf = load(EDITED)
    wf.name = name
    text = wf.to_toml()
    assert "Neighbors · 2 \U0001f9ec" in text  # not \u escapes
    assert "\\u00b7" not in text and "\\U0001f9ec" not in text
    assert "\x7f" not in text and "\\t" in text and '\\"q\\"' in text
    assert load(text).name == name
    assert load(text).to_dict() == wf.to_dict()


def test_round_trip_toml_and_dict():
    wf = load(EDITED)
    assert wf.validate() == []
    data = wf.to_dict()
    assert data["name"] == 'Edited "one" é' and data["description"] == "two\nlines"
    assert data["steps"][1]["defaults"]["dims"] == [1, 20]
    assert load(wf.to_toml()).to_dict() == data
    assert Workflow.from_dict(json.loads(json.dumps(data))).to_dict() == data


def test_load_from_a_path(tmp_path):
    path = tmp_path / "mine.toml"
    path.write_text(EDITED)
    assert load(str(path)) == load(path) == load(EDITED)


@pytest.mark.parametrize(
    "text, message",
    [
        ('name = "x"\nfoo = 1', "Unknown keys in workflow: 'foo'"),
        (
            'name = "x"\n[[steps]]\nstep = "qc"\nbar = 1',
            "Unknown keys in slot 0: 'bar'",
        ),
        ('name = "x"\n[[steps]]\nlabel = "qc"', "a table with a 'step' key"),
        ("sclab_workflow = 2", "Unsupported workflow format 2"),
        ("name = ", "Not a valid TOML file"),
        ("standrd", "No workflow file or built-in named 'standrd'"),
    ],
)
def test_load_refuses_what_is_not_a_workflow(text, message):
    with pytest.raises(ValueError, match=message):
        load(text)


def test_validate_reports_per_field():
    wf = Workflow(name="")
    wf.add_slot("qc", defaults={"min_genes": "ten", "nope": 1})
    wf.add_slot("neighbors", id="x", defaults={"metric": "manhattan"})
    wf.add_slot(
        "not_a_step", id="x", when="has_cells", plot={"colour": "x", "color": [1]}
    )
    problems = {
        (p["slot"], p["field"]): (p["level"], p["message"]) for p in wf.validate()
    }
    assert problems == {
        (None, "name"): ("error", "A workflow needs a name"),
        (0, "defaults.min_genes"): ("error", "Must be an integer"),
        (0, "defaults.nope"): ("warning", "Unknown param 'nope' of 'qc': ignored"),
        (1, "id"): ("error", "Duplicate slot id 'x'"),
        (1, "defaults.metric"): (
            "error",
            "'manhattan' is not one of 'euclidean', 'cosine'",
        ),
        (2, "id"): ("error", "Duplicate slot id 'x'"),
        (2, "when"): (
            "error",
            "Unknown condition 'has_cells' (one of has_batches, has_counts)",
        ),
        (2, "plot.colour"): ("warning", "Unknown plot control 'colour': ignored"),
        (2, "plot.color"): ("error", "Must be text, a number or true/false"),
        (2, "step"): ("warning", "Step 'not_a_step' not installed"),
    }
    assert {(e["slot"], e["field"]) for e in wf.errors()} == {
        k for k, (level, _) in problems.items() if level == "error"
    }


def test_validate_against_given_schemas():
    wf = Workflow(name="x")
    wf.add_slot("mine", defaults={"k": 1.5})
    steps = [{"name": "mine", "params": [{"type": "Int", "name": "k", "min": 0}]}]
    assert [p["message"] for p in wf.validate(steps)] == ["Must be an integer"]
    wf.set_slot(0, defaults={"k": -1})
    assert [p["message"] for p in wf.validate(steps)] == ["Must be at least 0"]


def test_validate_knows_hidden_steps_the_session_leaves_out():
    steps = Session(no_batch_adata()).steps()
    assert "split_genomes" not in [s["name"] for s in steps]
    wf = Workflow(name="x")
    wf.add_slot("split_genomes", defaults={"name_column": 1, "nope": 1})
    wf.add_slot("not_a_step")
    assert [(p["slot"], p["field"], p["level"]) for p in wf.validate(steps)] == [
        (0, "defaults.name_column", "error"),
        (0, "defaults.nope", "warning"),
        (1, "step", "warning"),
    ]


def test_editing_helpers():
    wf = Workflow(name="x")
    wf.add_slot("qc")
    wf.add_slot("neighbors", label="Neighbors (PCA)", defaults={"n_neighbors": 5})
    wf.add_slot("pca", index=1)
    assert wf.ids() == ["qc", "pca", "neighbors"]

    assert [s.id for s in wf.steps] == wf.ids()  # explicit: an editor follows them
    copy = wf.duplicate_slot("neighbors")
    assert wf.ids() == ["qc", "pca", "neighbors", "neighbors_2"]
    assert copy.id == "neighbors_2"
    assert copy.defaults == {"n_neighbors": 5} and copy.label == "Neighbors (PCA)"
    copy.defaults["n_neighbors"] = 7  # its own copy
    assert wf.slot("neighbors").defaults == {"n_neighbors": 5}

    wf.set_slot("neighbors_2", label=None, id="nb_late", when="has_batches")
    assert wf.slot("nb_late").to_dict() == {
        "step": "neighbors",
        "id": "nb_late",
        "when": "has_batches",
        "defaults": {"n_neighbors": 7},
    }
    wf.move_slot("nb_late", 0)
    assert wf.ids() == ["nb_late", "qc", "pca", "neighbors"]
    wf.remove_slot(-1)
    wf.remove_slot("qc")
    assert wf.ids() == ["nb_late", "pca"]
    with pytest.raises(KeyError):
        wf.slot("qc")
    with pytest.raises(ValueError, match="Unknown keys in slot: 'colour'"):
        wf.set_slot(0, colour="red")
    assert wf.validate() == []
    assert load(wf.to_toml()) == wf  # ids kept
    assert 'id = "nb_late"' in wf.to_toml()


def test_ids_are_written_only_when_explicit():
    standard = workflows.builtin("standard")
    assert "id =" not in standard.to_toml()  # generated ids: not written
    standard.add_slot("neighbors", index=4, label="Neighbors (PCA)")
    assert standard.ids()[4:6] == ["neighbors_2", "neighbors"]  # explicit wins
    text = standard.to_toml()
    assert text.count("id =") == 1 and 'id = "neighbors_2"' in text
    assert load(text).ids() == standard.ids()


# ---- defaults: step < workflow < user ---------------------------------------------
class FakeStep:
    params = [
        schema.Choice("rep", "Rep", schema.Source(lambda st, p: tuple(st.keys)), "a"),
        schema.Int("n", "N", 5),
        schema.IntRange("dims", "Dims", (1, 10), min=1, max=30),
    ]

    def __init__(self):
        self.keys = ["a"]
        self.overrides = {}
        self.parent = types.SimpleNamespace(workflow_defaults=lambda st: st.overrides)

    def resolve(self, values):
        return {k: s["value"] for k, s in schema.resolve(self, values).items()}


def test_defaults_precedence_and_following():
    st = FakeStep()
    values = st.resolve({})
    assert values == {"rep": "a", "n": 5, "dims": (1, 10)}

    st.overrides = {"rep": "b", "n": 7, "dims": [2, 20]}
    values = st.resolve(values)  # untouched values take the workflow's
    assert values == {"rep": None, "n": 7, "dims": (2, 20)}  # "b" not offered yet
    st.keys.append("b")
    values = st.resolve(values)
    assert values["rep"] == "b"  # offered now: still the default

    values["n"] = 3  # the user's choice
    values = st.resolve(values)
    st.overrides = {}  # another workflow
    values = st.resolve(values)
    assert values == {"rep": "a", "n": 3, "dims": (1, 10)}


# ---- headless -------------------------------------------------------------------
def flavor(session, **kw):
    return session.panel_state("Integration", **kw)["params"]["flavor"]["value"]


def test_session_standard_sets_rpca_only_with_batches():
    assert flavor(Session(make_adata(), workflow="")) == "cca"  # the step's own
    assert flavor(Session(make_adata(), workflow="standard")) == "rpca"
    assert flavor(Session(make_adata())) == "rpca"  # Standard: the default
    assert Session(make_adata()).workflow == workflows.builtin("standard")
    assert flavor(Session(no_batch_adata())) == "cca"


def test_standard_integration_runs_rpca_on_the_pca_once_it_exists():
    session = Session(make_adata())  # batched; Standard
    state = session.panel_state("Integration")
    assert state["params"]["use_rep"]["value"] is None  # no X_pca yet
    assert state["reason"] is not None
    for name in ("QC", "Preprocess", "PCA"):
        session.run(name)  # Standard's Preprocess selects HVGs, for the anchors
    hvg = session.history()[1]["params"]["hvg_methods"]
    assert list(hvg) == ["seurat", "seurat_v3_paper"]
    state = session.panel_state("Integration")
    values = {k: s["value"] for k, s in state["params"].items()}
    assert (values["flavor"], values["use_rep"]) == ("rpca", "X_pca")
    assert values["mask_var"] == "highly_variable"
    assert state["reason"] is None and state["unavailable"] is None
    entry = session.run("Integration")
    assert entry["status"] == "success", entry["error"]
    assert "X_pca_rpca" in session.adata.obsm


def test_switching_workflow_keeps_user_values():
    session = Session(make_adata(), workflow="standard")
    assert session.workflow.name == "Standard"
    session.set_workflow("transfer_metadata")
    assert flavor(session) == "cca"
    session.set_workflow("standard")
    assert flavor(session) == "rpca"
    session.panel_state("Integration", {"flavor": "harmony"})
    session.set_workflow("transfer_metadata")
    assert flavor(session) == "harmony"
    session.set_workflow(None)
    assert session.workflow is None and flavor(session) == "harmony"
    assert "workflow" not in session.adata.uns.get("sclab", {})


def test_params_set_equal_to_a_default_are_the_users():
    from sclab import SCLabDashboard

    session = Session(make_adata())  # batched; Standard: rpca
    for name in ("QC", "Preprocess", "PCA"):
        session.run(name)
    entry = session.run("Integration", {"flavor": "cca"})  # the step's own default
    assert entry["status"] == "success", entry["error"]
    assert entry["params"]["flavor"] == "cca"
    assert "X_pca_cca" in session.adata.obsm and "X_pca_rpca" not in session.adata.obsm
    session.set_workflow("")
    session.set_workflow("standard")
    assert flavor(session) == "cca"

    other = Session(make_adata())  # equal to the workflow's default shown
    assert flavor(other) == "rpca"
    other.panel_state("Integration", {"flavor": "rpca"})
    other.set_workflow("")
    assert flavor(other) == "rpca"

    # a replay under Standard runs the recorded params, headless and in the dashboard
    keys = ("step", "params", "status")
    recorded = [{k: e[k] for k in keys} for e in session.history()]
    replayed = Session(make_adata())
    replayed.replay(session.history())
    assert [{k: e[k] for k in keys} for e in replayed.history()] == recorded
    assert "X_pca_cca" in replayed.adata.obsm
    dash = SCLabDashboard(make_adata())
    dash.processor._loaded_step_history = session.history()
    dash.processor.apply_step_history()
    assert [{k: e[k] for k in keys} for e in dash.processor.step_history] == recorded
    assert "X_pca_cca" in dash.dataset.adata.obsm


def test_workflow_with_errors_is_refused():
    session = Session(make_adata(), workflow="standard")
    bad = load(EDITED)
    bad.set_slot(0, defaults={"min_genes": "ten"})
    with pytest.raises(ValueError, match="defaults.min_genes: Must be an integer"):
        session.set_workflow(bad)
    assert session.workflow.name == "Standard"
    with pytest.raises(ValueError):
        Session(make_adata(), workflow=bad)


def test_dataset_never_stores_a_workflow(tmp_path):
    import warnings

    import anndata

    standard = workflows.builtin("standard")
    for workflow in (EDITED, ""):  # "" is for the session only
        session = Session(make_adata(), workflow=workflow)
        session.run("QC")
        assert "workflow" not in session.adata.uns["sclab"]
        session.adata.write_h5ad(tmp_path / "saved.h5ad")
        reopened = Session(anndata.read_h5ad(tmp_path / "saved.h5ad"))
        assert reopened.workflow == standard

    # a file saved by an older sclab, with its workflow: ignored, then dropped
    for toml in (load(EDITED).to_toml(), "", "name = 1\nbogus = 2"):
        adata = make_adata()
        adata.uns["sclab"] = {"workflow": {"name": "old", "toml": toml}}
        adata.write_h5ad(tmp_path / "old.h5ad")
        old = anndata.read_h5ad(tmp_path / "old.h5ad")  # may warn about pandas
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            session = Session(old)
        assert not caught  # not even a warning
        assert session.workflow == standard
        session.run("QC")  # the next history write
        assert "workflow" not in session.adata.uns["sclab"]
        assert session.history()[0]["slot_label"] == "QC"  # Standard's slot


def test_any_step_runs_from_any_workflow_with_any_params():
    session = Session(make_adata(), workflow=REPEATED)  # lists only QC
    session.run("QC")
    for scale in (True, False):  # not listed, again, other params
        entry = session.run("Preprocess", {"scale": scale})
        assert entry["status"] == "success", entry["error"]
        assert entry["params"]["scale"] is scale
        assert "slot" not in entry and "slot_label" not in entry  # no slot


def test_session_steps_follow_the_workflow():
    steps = Session(no_batch_adata(), workflow="standard").steps()
    names = [s["name"] for s in steps]
    assert names[:8] == [s.step for s in workflows.builtin("standard").steps]
    assert all(s["slots"] == [] for s in steps[8:])
    integration = steps[3]
    assert integration["slots"] == [
        {
            "id": "integration",
            "index": 3,
            "label": "Integration",
            "when": "has_batches",
            "active": False,
            "defaults": {"flavor": "rpca", "use_rep": "X_pca"},
        }
    ]
    plain = Session(no_batch_adata(), workflow="").steps()
    assert [s["slots"] for s in plain] == [[]] * len(plain)

    def by_name(entries):  # the entries otherwise unchanged: a field added
        return {
            s["name"]: {k: v for k, v in s.items() if k != "slots"} for s in entries
        }

    assert by_name(steps) == by_name(plain)


REPEATED = """
name = "QC twice"
[[steps]]
step = "qc"
defaults = { min_counts = 0, min_genes = 1 }
[[steps]]
step = "qc"
id = "qc_strict"
label = "QC (strict)"
defaults = { min_counts = 0, min_genes = 3 }
"""


def test_repeated_slots_keep_their_values_and_the_history_records_them():
    session = Session(make_adata(), workflow=REPEATED)
    assert [s["id"] for s in session.steps()[0]["slots"]] == ["qc", "qc_strict"]
    first = session.run("QC")
    strict = session.run("QC", {"min_cells": 1}, slot="qc_strict")
    again = session.run("QC", slot="qc")
    assert [first["params"]["min_genes"], strict["params"]["min_genes"]] == [1, 3]
    assert "slot" not in first and "slot" not in again  # the first slot
    assert strict["slot"] == "qc_strict"
    labels = [e["slot_label"] for e in (first, strict, again)]
    assert labels == ["QC", "QC (strict)", "QC"]  # the slot's label, else the step's
    assert again["params"]["min_cells"] == 0  # the strict slot's value stayed there
    state = session.panel_state("QC", slot="qc_strict")["params"]
    assert state["min_cells"]["value"] == 1
    with pytest.raises(ValueError, match="not a slot of 'PCA'"):
        session.run("PCA", slot="qc_strict")
    with pytest.raises(KeyError):
        session.run("QC", slot="nope")

    # replay, without the workflow or with other labels: same entries, slot ids
    # and labels included (as recorded: provenance)
    renamed = REPEATED.replace('label = "QC (strict)"', 'label = "Renamed"')
    keys = ("step", "params", "status", "slot", "slot_label")
    for workflow in ("", renamed):
        replayed = Session(make_adata(), workflow=workflow)
        replayed.replay(session.history())
        assert [{k: e.get(k) for k in keys} for e in replayed.history()] == [
            {k: e.get(k) for k in keys} for e in session.history()
        ]
        assert replayed.to_code() == session.to_code()
    # an old history (no slot ids nor labels) replays as before
    old = [
        {k: v for k, v in e.items() if k not in ("slot", "slot_label")}
        for e in session.history()
    ]
    new = Session(make_adata()).replay(old)
    assert [(e.get("slot"), e.get("slot_label")) for e in new] == [(None, None)] * 3


# ---- Keep / Drop slots (filter_rows) ----------------------------------------------
class FlagStep(ProcessorStepBase):
    """A plugin's step adding a bool obs column."""

    name = "flag_cells"
    description = "Flag Cells"
    params = []

    def function(self):
        obs = self.parent.dataset.adata.obs
        obs["in_bam_qc"] = obs["total_counts"] > obs["total_counts"].median()

    def to_code(self, params):
        return (
            'adata.obs["in_bam_qc"] = adata.obs["total_counts"] > '
            'adata.obs["total_counts"].median()'
        )


@pytest.fixture
def flag_step(monkeypatch):
    from sclab._methods_registry import methods_registry

    steps = [*methods_registry["Processing"], FlagStep]
    monkeypatch.setitem(methods_registry, "Processing", steps)


KEEP_DROP = """
name = "Droplet QC"
[[steps]]
step = "qc"
[[steps]]
step = "flag_cells"
[[steps]]
step = "filter_rows"
label = "Keep barcodes in the BAM QC table"
defaults = { filters = { in_bam_qc = { isin = [true] } } }
[[steps]]
step = "filter_rows"
id = "drop_batch"
defaults = { filters = { batch = { isin = ["b2"] } }, drop = true }
"""


def test_keep_drop_slots_validate():
    wf = load(KEEP_DROP)
    found = {p["field"]: p for p in wf.validate()}
    assert found.keys() == {"step"}  # only flag_cells, not registered here
    assert found["step"]["slot"] == 1 and found["step"]["level"] == "warning"
    schemas = workflows._registered_schemas()
    schema = next(s for s in schemas if s["name"] == "filter_rows")
    assert schema["label"] == "Keep / Drop" and schema["run_label"] == "Keep"
    assert [(p["name"], p["type"]) for p in schema["params"]] == [
        ("filters", "Data"),
        ("shape", "Data"),
        ("not", "Data"),
        ("drop", "Bool"),
    ]
    bad = Workflow(name="bad")
    for defaults in (
        {"filters": {"a": {"bad": 1}}},
        {"filters": {"a": {"isin": "x"}}},
        {"filters": {"a": {"between": [1]}}},
        {"filters": {"a": {"ge": "1"}}},
        {"filters": ["a"]},
        {"shape": 3},
        {"drop": "yes"},
    ):
        bad.add_slot("filter_rows", defaults=defaults)
    assert [p["slot"] for p in bad.errors()] == list(range(7))
    ok = {"a": {"not_in": ["x"]}, "b": {"ge": 1}, "c": {"le": 2.5}}
    good = Workflow(name="ok")
    good.add_slot("filter_rows", defaults={"filters": ok, "drop": False})
    assert good.validate() == []


def test_session_keep_drop_slot(flag_step):
    from .dataset.test_codegen import assert_same_adata, exec_code

    session = Session(make_adata(), workflow=KEEP_DROP)
    n_obs = session.adata.n_obs
    steps = session.steps()
    assert [s["name"] for s in steps[:3]] == ["qc", "flag_cells", "filter_rows"]
    keep_drop = steps[2]
    assert keep_drop["label"] == "Keep / Drop" and keep_drop["available"]
    assert [(s["id"], s["index"], s["label"]) for s in keep_drop["slots"]] == [
        ("filter_rows", 2, "Keep barcodes in the BAM QC table"),
        ("drop_batch", 3, "Keep / Drop"),
    ]
    assert "apply_label" not in {s["name"] for s in steps}

    # the column is not there yet: a reason, and a run changes nothing
    state = session.panel_state("filter_rows", slot="filter_rows")
    reason = "Column 'in_bam_qc' not found: run the earlier steps first"
    assert state["reason"] == reason and state["selected"] == 0
    assert state["count"] == f"0 of {n_obs} cells"
    assert state["label"] == "Keep barcodes in the BAM QC table"
    assert session.panel_state("filter_rows")["id"] == "filter_rows"  # the first
    with pytest.raises(ValueError, match="not found: run the earlier steps"):
        session.run("filter_rows", slot="filter_rows")
    assert session.history() == [] and session.adata.n_obs == n_obs

    session.run("QC")
    session.run("Flag Cells")
    n = int(session.adata.obs["in_bam_qc"].sum())
    state = session.panel_state("filter_rows", slot="filter_rows")
    assert state["reason"] is None and state["run_label"] == "Keep"
    assert (state["selected"], state["kept"], state["n_obs"]) == (n, n, n_obs)
    assert state["count"] == f"{n:,} of {n_obs:,} cells"
    assert state["params"]["filters"]["value"] == {"in_bam_qc": {"isin": [True]}}
    assert state["params"]["drop"]["value"] is False
    drop = session.panel_state("filter_rows", slot="drop_batch")
    assert drop["run_label"] == "Drop" and drop["label"] == "Keep / Drop"
    # params over the slot's defaults, kept until unset
    other = session.panel_state("filter_rows", {"drop": True}, slot="filter_rows")
    assert other["run_label"] == "Drop" and other["kept"] == n_obs - n
    session.unset("filter_rows", ["drop"], slot="filter_rows")
    assert session.panel_state("filter_rows", slot="filter_rows")["kept"] == n
    with pytest.raises(ValueError, match="not a slot of 'filter_rows'"):
        session.panel_state("filter_rows", slot="qc")

    entry = session.run("filter_rows", slot="filter_rows")
    assert entry["status"] == "success" and session.adata.n_obs == n
    assert entry["params"] == {"filters": {"in_bam_qc": {"isin": [True]}}, "n": n}
    assert entry["slot"] == "filter_rows"  # always: Keep / Drop also runs unslotted
    assert entry["slot_label"] == "Keep barcodes in the BAM QC table"
    b2 = int((session.adata.obs["batch"] == "b2").sum())
    entry = session.run("filter_rows", slot="drop_batch")
    assert entry["params"]["drop"] is True and entry["params"]["n"] == b2
    assert (entry["slot"], entry["slot_label"]) == ("drop_batch", "Keep / Drop")
    assert session.adata.n_obs == n - b2
    # Keep / Drop without a slot: no slot recorded
    plain = session.run("filter_rows", {"filters": {"batch": {"isin": ["b1"]}}})
    assert "slot" not in plain and "slot_label" not in plain

    # replay and the generated code, as any Keep / Drop
    keys = ("step", "params", "status", "slot", "slot_label")
    replayed = Session(make_adata(), workflow="")
    replayed.replay(session.history())
    assert [{k: e.get(k) for k in keys} for e in replayed.history()] == [
        {k: e.get(k) for k in keys} for e in session.history()
    ]
    assert replayed.to_code() == session.to_code()
    assert_same_adata(exec_code(session.to_code(), make_adata()), session.adata)


# ---- dashboard ----------------------------------------------------------------
def panels(dash) -> dict:
    from .dataset.test_panel_golden import snapshot

    return {t: p for group in snapshot(dash).values() for t, p in group.items()}


def flavor_value(panel) -> str:
    return next(
        c["value"] for c in panel["children"] if c.get("description") == "Flavor"
    )


def test_dashboard_standard_reproduces_the_panels():
    from sclab import SCLabDashboard

    plain = panels(SCLabDashboard(no_batch_adata(), workflow=""))
    dash = SCLabDashboard(no_batch_adata())  # Standard: the default
    standard = panels(dash)
    # Standard's Preprocess selects HVGs (none without a workflow)
    assert {t for t in plain if plain[t] != standard[t]} == {"Preprocess"}
    processor = dash.processor
    assert processor.main_accordion.titles == (
        "Selection controls",
        "Standard",
        "More steps",
    )
    listed = processor.main_accordion.children[1]
    assert listed.titles == ("QC", "Preprocess", "PCA", "Neighbors", "UMAP", "Cluster")
    assert "Integration" in processor.main_accordion.children[2].titles
    assert processor.workflow_dropdown.value == "standard"

    # with batches: also Integration's flavor (and its status and tool lines)
    plain = panels(SCLabDashboard(make_adata(), workflow=""))
    batches = panels(SCLabDashboard(make_adata()))
    assert {t for t in plain if plain[t] != batches[t]} == {"Preprocess", "Integration"}
    assert flavor_value(plain["Integration"]) == "cca"
    assert flavor_value(batches["Integration"]) == "rpca"


def upload(name: str, content: bytes) -> dict:
    """A file as ipywidgets' FileUpload gives it."""
    from datetime import datetime, timezone

    return {
        "name": name,
        "type": "application/toml",
        "size": len(content),
        "last_modified": datetime.now(timezone.utc),
        "content": memoryview(content),
    }


def test_dashboard_picker_and_import():
    from sclab import SCLabDashboard

    dash = SCLabDashboard(make_adata(), workflow="")
    processor = dash.processor
    integration = processor.steps["Integration"].variable_controls["flavor"]
    groups = processor.main_accordion.titles
    assert processor.workflow_dropdown.value == ""

    processor.workflow_dropdown.value = "standard"
    assert integration.value == "rpca"
    assert processor.main_accordion.titles[1] == "Standard"
    processor.workflow_dropdown.value = ""
    assert integration.value == "cca" and processor.main_accordion.titles == groups

    text = REPEATED.replace('step = "qc"', 'step = "nope"', 1).encode()
    processor.workflow_upload.value = (upload("w.toml", text),)
    assert processor.workflow.name == "QC twice"
    assert processor.workflow_dropdown.value == "imported"
    listed = processor.main_accordion.children[1]
    assert listed.titles == ("nope (not installed)", "QC (strict)")

    text = b'name = "bad"\n[[steps]]\nstep = "qc"\ndefaults = { min_genes = "x" }'
    processor.workflow_upload.value = (upload("bad.toml", text),)
    assert "Must be an integer" in processor.workflow_status.value
    assert processor.workflow.name == "QC twice"  # unchanged

    processor.workflow_dropdown.value = "transfer_metadata"
    assert processor.workflow.name == "Transfer metadata"
    assert "workflow" not in dash.dataset.adata.uns.get("sclab", {})  # not stored
    assert not dash.broker.exceptions_log


def test_dashboard_reselected_step_default_survives_workflow_switches():
    from sclab import SCLabDashboard

    dash = SCLabDashboard(make_adata())  # Standard
    processor = dash.processor
    controls = processor.steps["Integration"].variable_controls
    assert (controls["flavor"].value, controls["use_rep"].value) == ("rpca", None)
    controls["flavor"].value = "cca"  # the user picks the step's own default
    processor.workflow_dropdown.value = ""
    processor.workflow_dropdown.value = "standard"
    assert controls["flavor"].value == "cca"
    for name in ("QC", "Preprocess", "PCA"):
        processor.steps[name].run()
    assert controls["use_rep"].value == "X_pca"  # untouched: still follows
    assert not dash.broker.exceptions_log


def test_dashboard_applies_the_plot_tables():
    from sclab import SCLabDashboard

    text = """
    name = "plots"
    plot = { color = "batch", marker_size = 2.5 }
    [[steps]]
    step = "qc"
    plot = { aspect_equal = true }
    """
    dash = SCLabDashboard(make_adata(), workflow=text)
    controls = dash.plotter.controls.dict
    assert controls["color"].value == "batch" and controls["marker_size"].value == 2.5
    assert not controls["aspect_equal"].value
    dash.processor.steps["QC"].run()
    assert controls["aspect_equal"].value
    assert not dash.broker.exceptions_log


def test_dashboard_keep_drop_slot(flag_step):
    from sclab import SCLabDashboard

    dash = SCLabDashboard(make_adata(), workflow=KEEP_DROP)
    processor = dash.processor
    listed = processor.main_accordion.children[1]
    keep = "Keep barcodes in the BAM QC table"
    assert listed.titles == ("QC", "Flag Cells", keep, "Keep / Drop")
    panel = listed.children[2]
    count, columns, button, status = panel.children
    assert columns.children == ()  # no column yet: nothing to pick from
    assert "not found: run the earlier steps first" in count.value
    assert button.description == "Keep" and button.disabled
    assert listed.children[3].children[2].description == "Drop"

    processor.steps["QC"].run()
    processor.steps["Flag Cells"].run()
    n = int(dash.dataset.adata.obs["in_bam_qc"].sum())
    n_obs = dash.dataset.adata.n_obs
    assert count.value == f"{n:,} of {n_obs:,} cells" and not button.disabled
    button.click()
    entry = processor.step_history[-1]
    assert (entry["step"], entry["status"], entry["slot"]) == (
        "filter_rows",
        "success",
        "filter_rows",
    )
    assert dash.dataset.adata.n_obs == n and status.value == ""
    assert count.value == f"{n:,} of {n:,} cells"  # recounted on the new data
    (picker,) = columns.children
    assert picker.options == (("True", True), ("False", False))
    assert picker.value == (True,)
    assert not dash.broker.exceptions_log


PICK = """
name = "Pick"
[[steps]]
step = "filter_rows"
id = "drop_groups"
label = "Drop groups"
defaults = { filters = { grp = { isin = [] } }, drop = true }
[[steps]]
step = "filter_rows"
id = "time_range"
label = "Time range"
defaults = { filters = { time = { between = [-100, 100] } } }
"""


def test_session_keep_drop_slot_values_are_editable():
    session = Session(make_adata(), workflow=PICK)
    obs = session.adata.obs
    n_obs, n_a = session.adata.n_obs, int((obs["grp"] == "A").sum())
    state = session.panel_state("filter_rows", slot="drop_groups")
    assert state["columns"] == [
        {
            "column": "grp",
            "op": "isin",
            "value": [],
            "default": [],
            "options": ["A", "B", "C"],
        }
    ]
    assert state["count"] == f"0 of {n_obs} cells" and state["reason"] is None
    json.dumps(state)  # plain data

    # edited values are kept (as other steps' params) until unset
    pick = {"filters": {"grp": {"isin": ["A"]}}}
    state = session.panel_state("filter_rows", pick, slot="drop_groups")
    assert (state["selected"], state["kept"]) == (n_a, n_obs - n_a)
    assert state["count"] == f"{n_a} of {n_obs} cells"
    again = session.panel_state("filter_rows", slot="drop_groups")
    (control,) = again["columns"]
    assert control["value"] == ["A"] and control["default"] == []
    session.unset("filter_rows", ["filters"], slot="drop_groups")
    assert session.panel_state("filter_rows", slot="drop_groups")["selected"] == 0
    session.panel_state("filter_rows", pick, slot="drop_groups")
    other = session.panel_state("filter_rows", slot="time_range")  # its own values
    assert other["columns"][0]["value"] == [-100, 100] and other["selected"] == n_obs

    entry = session.run("filter_rows", slot="drop_groups")
    assert entry["params"] == {"filters": pick["filters"], "n": n_a, "drop": True}
    assert entry["slot"] == "drop_groups" and entry["slot_label"] == "Drop groups"
    assert session.history()[-1]["params"] == entry["params"]
    assert session.adata.n_obs == n_obs - n_a
    assert "A" not in set(session.adata.obs["grp"])

    # a range: the column's min and max, the cells within the edited bounds
    time = session.adata.obs["time"]
    state = session.panel_state("filter_rows", slot="time_range")
    (control,) = state["columns"]
    assert (control["op"], control["min"], control["max"]) == (
        "between",
        float(time.min()),
        float(time.max()),
    )
    bounds = [float(time.quantile(0.25)), float(time.quantile(0.75))]
    inside = int(time.between(*bounds).sum())
    edit = {"filters": {"time": {"between": bounds}}}
    state = session.panel_state("filter_rows", edit, slot="time_range")
    assert state["selected"] == inside and state["columns"][0]["value"] == bounds
    entry = session.run("filter_rows", slot="time_range")
    assert entry["params"] == {"filters": edit["filters"], "n": inside}
    assert session.adata.n_obs == inside

    # another workflow's slots start from their defaults
    session.set_workflow(PICK)
    state = session.panel_state("filter_rows", slot="time_range")
    assert state["columns"][0]["value"] == [-100, 100]


def test_dashboard_keep_drop_slot_values_are_editable():
    from sclab import SCLabDashboard

    dash = SCLabDashboard(make_adata(), workflow=PICK)
    processor = dash.processor
    n_obs = dash.dataset.adata.n_obs
    listed = processor.main_accordion.children[1]
    assert listed.titles == ("Drop groups", "Time range")
    count, columns, button, status = listed.children[0].children
    (picker,) = columns.children
    assert picker.options == (("A", "A"), ("B", "B"), ("C", "C"))
    assert picker.value == () and count.value == f"0 of {n_obs} cells"
    assert button.description == "Drop" and not button.disabled  # drops nothing

    picker.value = ("A", "C")
    n = int(dash.dataset.adata.obs["grp"].isin(["A", "C"]).sum())
    assert count.value == f"{n} of {n_obs} cells"
    assert picker in columns.children  # not rebuilt by its own edit
    button.click()
    entry = processor.step_history[-1]
    assert entry["params"] == {
        "filters": {"grp": {"isin": ["A", "C"]}},
        "n": n,
        "drop": True,
    }
    assert dash.dataset.adata.n_obs == n_obs - n and status.value == ""

    count, columns, button, _ = listed.children[1].children
    (slider,) = columns.children
    time = dash.dataset.adata.obs["time"]
    assert (slider.min, slider.max) == (time.min(), time.max())  # on the new data
    slider.value = (time.min(), time.median())
    kept = int(time.between(time.min(), slider.value[1]).sum())
    assert count.value == f"{kept} of {n_obs - n} cells"
    button.click()
    assert dash.dataset.adata.n_obs == kept
    assert processor.step_history[-1]["params"]["filters"] == {
        "time": {"between": list(slider.value)}
    }
    assert not dash.broker.exceptions_log


def test_workflows_need_no_ui_library():
    from .test_imports import run_without_ui

    run_without_ui(
        """
from sclab import workflows
assert workflows.load("standard").validate() == []
loaded = [m for m in UI if m in sys.modules]
assert not loaded, loaded
"""
    )


# ---- plugin workflows (workflows.register) ------------------------------------
PLUGIN_WF = """
name = "Droplet QC"
description = "A plugin's workflow"

[[steps]]
step = "qc"
defaults = { min_genes = 10 }

[[steps]]
step = "bam_qc"  # a step the plugin registers later
"""


@pytest.fixture
def fake_plugin(tmp_path, monkeypatch):
    """A package ``fake_plugin`` with ``workflows/droplet_qc.toml``; the
    registrations are undone afterwards."""
    monkeypatch.setattr(workflows, "_registered", {})
    package = tmp_path / "fake_plugin"
    (package / "workflows").mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "workflows" / "__init__.py").write_text("")
    (package / "workflows" / "droplet_qc.toml").write_text(PLUGIN_WF)
    monkeypatch.syspath_prepend(str(tmp_path))
    return package / "workflows" / "droplet_qc.toml"


def test_register_from_a_package_resource_on_import(fake_plugin):
    import importlib

    # as a plugin's module does it on import: the label is its package
    code = (
        "from importlib.resources import files\n"
        "from sclab import workflows\n"
        'workflows.register(files("fake_plugin.workflows") / "droplet_qc.toml")\n'
    )
    (fake_plugin.parent.parent / "register_them.py").write_text(code)
    importlib.import_module("fake_plugin.register_them")

    found = workflows.builtin()
    assert list(found)[:2] == ["standard", "transfer_metadata"]  # built-ins first
    assert list(found)[-1] == "droplet_qc"
    assert found["droplet_qc"].plugin == "fake_plugin"
    assert found["standard"].plugin is None
    for name in ("droplet_qc", "Droplet QC", "DROPLET_QC"):
        assert load(name).name == "Droplet QC" and load(name).plugin == "fake_plugin"
    # the missing step is a warning when the workflow is checked, not an error
    problems = load("droplet_qc").validate()
    assert [(p["field"], p["level"]) for p in problems] == [("step", "warning")]


def test_register_a_path_and_a_workflow(fake_plugin):
    wf = workflows.register(fake_plugin, plugin="mine")  # a Path
    assert wf.plugin == "mine" and wf == load(fake_plugin)
    workflows.register(str(fake_plugin), plugin="mine")  # the same file again
    own = Workflow("Other one", steps=[workflows.Slot("qc")])
    assert workflows.register(own, plugin="mine").plugin == "mine"
    assert list(workflows.builtin())[-2:] == ["droplet_qc", "Other one"]
    assert load("other one") == own
    # the default label from __main__ (e.g. a notebook) is None
    x = Workflow("X", steps=[workflows.Slot("qc")])
    exec("workflows.register(x, 'x')", {**globals(), "__name__": "__main__", "x": x})
    assert workflows.builtin()["x"].plugin is None


def test_register_refuses_clashes_and_errors(fake_plugin, tmp_path):
    workflows.register(fake_plugin, plugin="mine")
    # idempotent: the same file, or the same content, again
    workflows.register(fake_plugin, plugin="mine")
    workflows.register(load(fake_plugin), name="droplet_qc", plugin="mine")
    assert list(workflows.builtin()).count("droplet_qc") == 1

    other = tmp_path / "droplet_qc.toml"  # another file, same key
    other.write_text(PLUGIN_WF.replace("Droplet QC", "Other"))
    with pytest.raises(ValueError, match="'droplet_qc'.*by plugin 'mine'"):
        workflows.register(other, plugin="theirs")
    with pytest.raises(ValueError, match="'standard'.*by sclab"):
        workflows.register(fake_plugin, name="standard")
    with pytest.raises(ValueError, match="'transfer_metadata'.*by sclab"):
        workflows.register(Workflow("Transfer Metadata"), name="tm")
    with pytest.raises(ValueError, match="has errors"):
        workflows.register(Workflow("Bad", steps=[workflows.Slot("qc", when="x")]))
    with pytest.raises(ValueError, match="Not a valid TOML"):
        other.write_text("name = ")
        workflows.register(other, name="bad")
    assert list(workflows.builtin()) == ["standard", "transfer_metadata", "droplet_qc"]


def test_session_and_dashboard_list_plugin_workflows(fake_plugin):
    workflows.register(fake_plugin, plugin="fake_plugin")
    listed = Session(make_adata()).workflows()
    assert [(w["key"], w["plugin"]) for w in listed] == [
        ("standard", None),
        ("transfer_metadata", None),
        ("droplet_qc", "fake_plugin"),
    ]
    assert listed[-1]["name"] == "Droplet QC"
    assert listed[-1]["steps"][0] == {"step": "qc", "defaults": {"min_genes": 10}}
    json.dumps(listed)

    session = Session(make_adata(), workflow="droplet_qc")
    assert session.workflow.name == "Droplet QC"
    assert [s["name"] for s in session.steps()][:1] == ["qc"]

    from sclab import SCLabDashboard

    dash = SCLabDashboard(make_adata(), workflow="")
    picker = dash.processor.workflow_dropdown
    assert ("Droplet QC (fake_plugin)", "droplet_qc") in picker.options
    picker.value = "droplet_qc"
    assert dash.processor.workflow.name == "Droplet QC"
    assert not dash.broker.exceptions_log


def test_register_is_exported_for_plugins():
    from sclab.methods import register_workflow

    assert register_workflow is workflows.register


def test_keep_drop_slot_on_an_embedding_dim():
    import numpy as np

    flow = """
name = "Box"
[[steps]]
step = "filter_rows"
id = "box"
defaults = { filters = { "obsm:X_umap:0" = { between = [-1.0, 1.0] } } }
"""
    adata = make_adata()
    state = Session(adata.copy(), workflow=flow).panel_state("filter_rows")
    assert state["reason"] == (
        "Embedding 'X_umap' not found: run the earlier steps first"
    )
    assert state["columns"][0]["min"] is None

    adata.obsm["X_umap"] = np.random.default_rng(0).normal(size=(adata.n_obs, 2))
    session = Session(adata, workflow=flow)
    x = adata.obsm["X_umap"][:, 0]
    (control,) = session.panel_state("filter_rows")["columns"]
    assert control == {
        "column": "obsm:X_umap:0",
        "op": "between",
        "value": [-1.0, 1.0],
        "default": [-1.0, 1.0],
        "min": float(x.min()),
        "max": float(x.max()),
    }
    inside = int(((x >= -1) & (x <= 1)).sum())
    entry = session.run("filter_rows", slot="box")
    assert entry["params"]["n"] == inside and session.adata.n_obs == inside
    assert workflows._check_selection(
        "filters", {"obsm:X_umap:0": {"isin": [1]}}
    ) == "Filter on 'obsm:X_umap:0': an embedding takes between, ge or le"
