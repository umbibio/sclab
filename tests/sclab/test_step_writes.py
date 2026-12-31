"""What a step writes stays within what its ``outputs(params, adata)`` declares.

Each core step runs (headless, in order, on the small test fixture); the
AnnData before and after are compared: obs / var columns, obsm / varm / obsp /
varp / layers / uns keys (added, removed or changed) and X. Every location
written must be in a record of the step's ``outputs`` (results, and the
records without a ``kind``: other writes such as X), for the recorded params
of each history entry the run added (Doublet Detection's also combines).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy import sparse

from sclab.session import Session

from .dataset.test_codegen import make_adata
from .test_utils import simple_loop_adata

# bookkeeping sclab writes on every run, not the step's data: the history,
# its gene sets, the results registry and the citations, in adata.uns["sclab"]
IGNORED = {("uns", "sclab/history"), ("uns", "sclab/results")}
IGNORED |= {("uns", "sclab/citations"), ("uns", "sclab/gene_sets")}
# sclab's record of what X holds (sclab.utils.x_name), how it was scaled and
# the genes kept (Preprocess's Keep only HVGs): covered by declaring X
WITH_X = {("uns", f"sclab/{k}") for k in ("X", "X_scaled", "subset_hvg")}

GMT = "A\tset A\tvar_0001\tvar_0002\tvar_0003\nB\tset B\tvar_0010\tvar_0011\n"
TABLE = pd.DataFrame({"grp": ["A", "B", "C"], "site": ["x", "y", "z"]})
GTF = "".join(  # genes var_0001 .. var_0005 (make_adata's var_names)
    f'1\tx\tgene\t{i}\t{i + 9}\t.\t+\t.\tgene_id "var_{i:04d}"; gene_name "S{i}";\n'
    for i in range(1, 6)
)

GENES = pd.DataFrame(  # a gene table: the ids (with versions) in the second column
    {
        "name": [f"S{i}" for i in range(1, 6)],
        "ensembl": [f"var_{i:04d}.2" for i in range(1, 6)],
        "kind": ["coding"] * 5,
    }
)

DATASET_INFO = {  # obs and var columns, top-level uns keys and sclab's record
    "tissue_ontology_term_id": {"from": "grp", "map": {"A": "UBERON:0002048"}},
    "is_primary_data": True,
    "feature_reference": "NCBITaxon:9606",
    "title": "Loop",
    "description": "A test",
}

GENE_SET = {
    "id": "GO:0000001",
    "name": "a set",
    "kind": "qc",
    "component": None,
    "genes": ["var_0001", "var_0002"],
    "source": {"kind": "custom"},
}

COLLECTION = {
    "id": "c",
    "name": "a collection",
    "source": {"kind": "custom"},
    "sets": [
        {**GENE_SET, "kind": "enrichment", "genes": [f"var_{i:04d}" for i in range(9)]}
    ],
}

SLOTS = ("X", "obs", "var", "obsm", "varm", "obsp", "varp", "layers", "uns")
RUNS = [  # (step, params), run in this order on one session
    ("QC", {}),
    ("Gene Set Scores", {"sets": [GENE_SET]}),
    ("Periodic Genes", {"time_key": "time", "n": 6}),
    ("Preprocess", {}),
    ("PCA", {}),
    ("Integration", {"use_rep": "X_pca", "flavor": "cca"}),
    ("Integration", {"use_rep": "X_pca", "flavor": "rpca"}),
    ("Integration", {"use_rep": None, "flavor": "mcca"}),
    ("Neighbors", {"use_rep": "X_pca_cca"}),
    ("UMAP", {}),
    ("Cluster", {}),
    ("Differential Expression", {"groupby": "grp"}),
    ("Differential Expression", {"groupby": "grp", "method": "pseudobulk_limma"}),
    (
        "Enrichment",
        {"collections": [COLLECTION], "padj": 1.0, "logfc": 0.0, "min_size": 1},
    ),
    (
        "Enrichment",
        {"collections": [COLLECTION], "method": "gsea", "nperm": 100, "min_size": 5},
    ),
    ("Doublet Detection", {"flavor": "scrublet"}),  # also combines
    (
        "Transfer Metadata",
        {"group_key": "batch", "source_group": "b1", "column": "grp"},
    ),
    ("Gene Expression", {"gene_input": "var_0003"}),
    ("Guided Pseudotime", {"use_rep": "Y_array2"}),
    ("Cell type (scType)", {"markers_path": "markers.gmt"}),
    (
        "Cell type (scType)",
        {"markers_path": "markers.gmt", "key_added": "types", "save_scores": True},
    ),
    ("Attach Metadata", {"path": "meta.csv", "key": "grp"}),
    ("Attach Gene Info", {"path": "genes.gtf", "on_conflict": "keep_both"}),
    ("Attach Gene Info", {"path": "genes.tsv", "on_conflict": "keep_both"}),
    ("Split Genomes", {"prefixes": {"var_": {"genome": None, "code": "Test"}}}),
    ("Edit Dataset Info", {"info": DATASET_INFO}),
    ("Subsample Cells", {"n": 250}),
    ("Preprocess", {"scale": True, "hvg_methods": ("seurat",), "subset_hvg": True}),
]
IDS = [f"{i:02d}-{name}" for i, (name, _) in enumerate(RUNS)]


def _keys(value) -> list:
    return [value] if isinstance(value, str) else list(value)


def _dense(x):
    if sparse.issparse(x):
        return x.toarray()
    return x.to_numpy() if isinstance(x, pd.DataFrame) else np.asarray(x)


def _equal(a, b) -> bool:
    """Same value, recursively (dicts, frames, arrays, scalars; NaN == NaN)."""
    if isinstance(a, dict) or isinstance(b, dict):
        return (
            isinstance(a, dict)
            and isinstance(b, dict)
            and a.keys() == b.keys()
            and all(_equal(a[k], b[k]) for k in a)
        )
    if isinstance(a, pd.DataFrame) or isinstance(b, pd.DataFrame):
        return isinstance(a, type(b)) and a.equals(b)
    if isinstance(a, (str, bytes)) or isinstance(b, (str, bytes)):
        return type(a) is type(b) and a == b
    try:
        a, b = _dense(a), _dense(b)
        if a.shape != b.shape:
            return False
        if a.dtype.kind in "fc" or b.dtype.kind in "fc":
            return bool(np.array_equal(a, b, equal_nan=True))
        return bool(np.array_equal(a, b))
    except (TypeError, ValueError):
        return bool(a == b)


def written(before, after) -> set[tuple[str, str]]:
    """The ``(slot, key)`` locations ``after`` added, removed or changed
    (``("X", "X")`` for X), on the cells and genes it kept."""
    assert set(after.obs_names) <= set(before.obs_names)
    assert set(after.var_names) <= set(before.var_names)
    subset = before.shape != after.shape
    if subset:  # which also drops unused categories: compared as values
        before = before[after.obs_names, after.var_names].copy()
    out = set()
    for slot in ("obs", "var"):
        old, new = getattr(before, slot), getattr(after, slot)
        for c in old.columns.union(new.columns):
            if c not in old or c not in new:
                out.add((slot, c))
            elif not old[c].equals(new[c]) and not (
                subset and old[c].astype(object).equals(new[c].astype(object))
            ):
                out.add((slot, c))
    for slot in ("obsm", "varm", "obsp", "varp", "layers"):
        old, new = getattr(before, slot), getattr(after, slot)
        for k in set(old.keys()) | set(new.keys()):
            if k is None:  # anndata>=0.13: X as layers[None]
                continue
            if k not in old or k not in new or not _equal(old[k], new[k]):
                out.add((slot, k))
    uns_old, uns_new = dict(before.uns), dict(after.uns)
    for name in ("sclab",):  # bookkeeping: compared key by key
        old, new = uns_old.pop(name, {}), uns_new.pop(name, {})
        for k in set(old) | set(new):
            if k not in old or k not in new or not _equal(old[k], new[k]):
                out.add(("uns", f"{name}/{k}"))
    for k in set(uns_old) | set(uns_new):
        if k not in uns_old or k not in uns_new or not _equal(uns_old[k], uns_new[k]):
            out.add(("uns", k))
    if not _equal(before.X, after.X):
        out.add(("X", "X"))
    return out


def declared(session, entries) -> set[tuple[str, str]]:
    """The locations the ``outputs`` of the history ``entries`` declare."""
    out = set()
    for entry in entries:
        step = session.processor.steps[entry["step"]]
        for record in step.outputs(entry["params"], session.adata):
            for slot, value in record["location"].items():
                if slot != "table":
                    out |= {(slot, k) for k in _keys(value)}
    if ("X", "X") in out:
        out |= WITH_X
    return out


@dataclass
class Run:
    params: dict  # the panel's values before the run, all explicit
    before: AnnData  # the data the run started from
    inputs: list[dict]  # panel_state()["inputs"] before the run
    written: set[tuple[str, str]]
    declared: set[tuple[str, str]]


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    """Where the scType markers, the metadata table and the gene annotation
    are (run with cwd here)."""
    tmp = tmp_path_factory.mktemp("writes")
    (tmp / "markers.gmt").write_text(GMT)
    TABLE.to_csv(tmp / "meta.csv", index=False)
    (tmp / "genes.gtf").write_text(GTF)
    GENES.to_csv(tmp / "genes.tsv", sep="\t", index=False)
    return tmp


@pytest.fixture(scope="module")
def runs(data_dir):
    """``{id: Run}``, or ``{id: reason}`` for a run skipped."""
    session = Session(make_adata(), batch_key="batch", workflow="")
    out = {}
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(data_dir)
        for run_id, (name, params) in zip(IDS, RUNS):
            state = session.panel_state(name, params)
            if state["unavailable"]:  # an optional package missing here
                out[run_id] = state["unavailable"]
                continue
            assert state["reason"] is None, (run_id, state["reason"])
            before, n = session.adata.copy(), len(session.history())
            assert session.run(name, params)["status"] == "success", run_id
            entries = session.history()[n:]
            wrote = written(before, session.adata) - IGNORED
            declares = declared(session, entries)
            values = {k: p["value"] for k, p in state["params"].items()}
            out[run_id] = Run(values, before, state["inputs"], wrote, declares)
    return out


def get_run(runs, run_id) -> Run:
    if isinstance(run := runs[run_id], str):
        pytest.skip(run)
    return run


@pytest.mark.parametrize("run_id", IDS)
def test_writes_stay_within_declared_outputs(runs, run_id):
    run = get_run(runs, run_id)
    undeclared = run.written - run.declared
    assert not undeclared, sorted(undeclared)


def drop(adata: AnnData, slot: str, key: str) -> None:
    if slot in ("obs", "var"):
        getattr(adata, slot).drop(columns=key, inplace=True)
    else:
        del getattr(adata, slot)[key]


@pytest.mark.parametrize("run_id", IDS)
def test_a_missing_input_stops_the_run(runs, run_id, data_dir, monkeypatch):
    """Without one of its declared inputs (X aside, always there), the step
    gives a reason, or its run fails."""
    run = get_run(runs, run_id)
    name = RUNS[IDS.index(run_id)][0]
    monkeypatch.chdir(data_dir)
    locations = {
        (slot, k)
        for record in run.inputs
        for slot, value in record["location"].items()
        for k in _keys(value)
    }
    assert all(slot in SLOTS for slot, _ in locations), locations
    for slot, key in locations - {("X", "X")}:
        assert key in getattr(run.before, slot), (slot, key)  # it ran with it
        adata = run.before.copy()
        drop(adata, slot, key)
        try:
            session = Session(adata, batch_key="batch", workflow="")
            if key in getattr(session.adata, slot):  # made again: the counts from X
                drop(session.adata, slot, key)
            state = session.panel_state(name, run.params)
        except Exception:  # e.g. no batch key column
            continue
        if state["reason"] or state["unavailable"]:
            continue
        try:
            entry = session.run(name, run.params)
        except Exception:
            continue
        assert entry["status"] != "success", (slot, key)


def test_outputs_and_inputs_of_unchosen_params_do_not_raise():
    """No drawn path (Guided Pseudotime), no markers file (scType), nothing
    chosen: every panel still lists what it would write and read."""
    session = Session(simple_loop_adata(n_obs=200, n_vars=50), workflow="")
    for step in session.steps():
        if step["available"]:
            state = session.panel_state(step["name"])
            assert isinstance(state["outputs"], list), step["name"]
            assert isinstance(state["inputs"], list), step["name"]
    state = session.panel_state("Guided Pseudotime")
    assert state["outputs"][0]["location"]["obs"] == ["pseudotime"]
    drawn = {"obs": ["drawn_path"], "uns": "drawn_path"}  # Draw: the path drawn
    assert state["inputs"] == [{"location": drawn}]
    assert session.panel_state("Cell type (scType)")["outputs"]
    assert session.panel_state("UMAP")["inputs"] == [
        {"location": {"obsp": ["connectivities"], "uns": "neighbors"}}
    ]


def test_a_raising_hook_is_logged_and_counts_as_none(monkeypatch, caplog):
    def boom(params, adata):
        raise KeyError("drawn_path")

    from sclab.examples.processor_steps import UMAP

    monkeypatch.setattr(UMAP, "outputs", staticmethod(boom))
    monkeypatch.setattr(UMAP, "inputs", staticmethod(boom))
    session = Session(make_adata(), workflow="")
    state = session.panel_state("UMAP")
    assert state["outputs"] == state["inputs"] == []
    assert "outputs() of 'umap' failed" in caplog.text
    assert "inputs() of 'umap' failed" in caplog.text
