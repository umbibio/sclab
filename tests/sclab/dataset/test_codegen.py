"""Generated code round trips: steps run in the dashboard vs ``exec`` of the
script that ``generate_code`` writes for them, on a copy of the same input."""

import ast
import tempfile

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from sclab import SCLabDashboard, _readers
from sclab.dataset.processor import _codegen
from sclab.dataset.processor._codegen import LOAD_PLACEHOLDER, history_to_code
from sclab.dataset.processor._selection_code import (
    MAX_INLINE_VERTICES,
    SELECTIONS_FILE,
)
from sclab.io import read_adata
from sclab.session import Session
from sclab.tools.doublet_detection import scrublet_is_available
from sclab.tools.doublet_detection._scdblfinder import _pyscdblfinder_available

from ..test_utils import run_step, simple_loop_adata
from .test_selection_provenance import box, keep, label, lasso

HVG = ("seurat", "seurat_v3_paper")  # Preprocess: no HVGs by default
# a closed path around the loop of Y_array2 (Guided Pseudotime's guide)
CIRCLE = "M1,0L0.7,0.7L0,1L-0.7,0.7L-1,0L-0.7,-0.7L0,-1L0.7,-0.7L1,0"
BASE = [("QC", {}), ("Preprocess", {"hvg_methods": HVG}), ("PCA", {})]


def make_adata() -> AnnData:
    adata = simple_loop_adata(n_obs=300, n_vars=300)
    adata.obs["batch"] = pd.Categorical(
        np.where(np.arange(adata.n_obs) % 2 == 0, "b1", "b2")
    )
    adata.obs["grp"] = pd.cut(adata.obs["time"], bins=3, labels=["A", "B", "C"])
    # stand-in for a path drawn in the dashboard (Guided Pseudotime)
    adata.obs["drawn_path"] = adata.obs["time"].to_numpy() / (2 * np.pi)
    adata.uns["drawn_path"] = {"path_is_closed": True}
    return adata


def run_steps(dash: SCLabDashboard, steps: list[tuple[str, dict]]):
    for name, params in steps:
        controls = dash.processor.steps[name].variable_controls
        for key, value in params.items():  # as a user would, via the widgets
            controls[key].value = value
        run_step(dash, name)


def exec_code(code: str, adata: AnnData, saved: AnnData | None = None) -> AnnData:
    """Run ``code`` on ``adata``; ``saved`` is the adata the dashboard saved, from
    which the code reads the lasso polygons and masks that are not inlined."""
    namespace = {"input_adata": adata}
    code = code.replace(LOAD_PLACEHOLDER, "adata = input_adata")
    with tempfile.TemporaryDirectory() as tmp:
        if saved is not None:
            saved.write_h5ad(f"{tmp}/saved.h5ad")
            code = code.replace(f'"{SELECTIONS_FILE}"', f'"{tmp}/saved.h5ad"')
        exec(code, namespace)
    return namespace["adata"]


def dense(X):
    return X.toarray() if hasattr(X, "toarray") else np.asarray(X)


def assert_same_adata(a: AnnData, b: AnnData):
    assert a.obs_names.equals(b.obs_names)
    assert a.var_names.equals(b.var_names)
    pd.testing.assert_frame_equal(a.obs, b.obs, check_exact=False, rtol=1e-6)
    pd.testing.assert_frame_equal(a.var, b.var, check_exact=False, rtol=1e-6)
    np.testing.assert_allclose(dense(a.X), dense(b.X), rtol=1e-6, atol=1e-8)
    for attr in ("layers", "obsm", "obsp"):
        ma, mb = getattr(a, attr), getattr(b, attr)
        assert set(ma.keys()) == set(mb.keys()), attr
        for key in ma.keys():
            np.testing.assert_allclose(
                dense(ma[key]), dense(mb[key]), rtol=1e-6, atol=1e-8, err_msg=key
            )
    # the script records citations too, the dashboard also its history
    assert set(a.uns) - {"sclab"} == set(b.uns) - {"sclab"}


def assert_readable(code: str):
    tree = ast.parse(code)
    for line in code.splitlines():
        assert len(line) <= 120, line
    for node in ast.walk(tree):
        if isinstance(node, ast.List | ast.Tuple | ast.Set | ast.Dict):
            n = len(node.keys if isinstance(node, ast.Dict) else node.elts)
            coords = isinstance(node, ast.List) and all(
                isinstance(e, ast.List) and len(e.elts) == 2 for e in node.elts
            )  # an inlined lasso polygon, one vertex per line
            assert n <= 10 or coords, ast.unparse(node)


def roundtrip(steps: list[tuple[str, dict]]):
    adata = make_adata()
    dash = SCLabDashboard(adata.copy())
    run_steps(dash, steps)
    code = dash.generate_code()
    assert_readable(code)
    result = exec_code(code, adata.copy())
    assert_same_adata(dash.dataset.adata, result)
    return code, dash.dataset.adata, result


# --------------------------------------------------------------------------
# round trips
# --------------------------------------------------------------------------
def test_full_pipeline_roundtrip():
    steps = [*BASE, ("Neighbors", {}), ("UMAP", {}), ("Cluster", {})]
    code, adata, _ = roundtrip(steps)
    assert {"X_pca", "X_2Dumap"} <= set(adata.obsm)
    assert "leiden" in adata.obs
    for step in ["QC", "Preprocess", "PCA", "Neighbors", "UMAP", "Cluster"]:
        assert f"# {step}\n" in code
    assert "random_state=0" in code


@pytest.mark.parametrize("n_vertices", [4, MAX_INLINE_VERTICES + 10])
def test_pipeline_with_selections_roundtrip(n_vertices):
    """Keep by category, Keep by box, Label by lasso, replayed on the input."""
    adata = make_adata()
    dash = SCLabDashboard(adata.copy())
    controls = dash.processor.selection_controls_dict
    run_steps(dash, [*BASE, ("Neighbors", {}), ("UMAP", {}), ("Cluster", {})])
    plotter = dash.plotter
    plotter.controls.data_key.value = "X_2Dumap"
    assert plotter.controls.n_dimensions.value == "2D"

    clusters = list(dash.dataset.adata.obs["leiden"].cat.categories)
    controls["leiden"].value = tuple(clusters[: max(1, len(clusters) - 1)])
    keep(dash)
    dash.processor.dspr_clear_selection_click_callback()

    xy = dash.dataset.adata.obsm["X_2Dumap"][:, :2]
    (x0, y0), (x1, y1) = np.quantile(xy, 0.05, axis=0), np.quantile(xy, 0.95, axis=0)
    box(dash, x=(x0, x1), y=(y0, y1))
    keep(dash)
    dash.processor.dspr_clear_selection_click_callback()

    xy = dash.dataset.adata.obsm["X_2Dumap"][:, :2]
    t = np.linspace(0, 2 * np.pi, n_vertices, endpoint=False)
    center, radius = np.median(xy, axis=0), np.ptp(xy, axis=0) / 3
    lasso(dash, (center + radius * np.c_[np.cos(t), np.sin(t)]).tolist())
    params = label(dash, "region", "core")
    assert 0 < params["n"] < dash.dataset.adata.n_obs

    code = dash.generate_code()
    assert_readable(code)
    assert code.count("select_box(") == 1 and code.count("select_polygon(") == 1
    assert {"import sclab.tools", "import pandas as pd"} <= set(code.splitlines())
    assert ("read_adata(" in code.replace(LOAD_PLACEHOLDER, "")) == (n_vertices > 20)
    result = exec_code(code, adata.copy(), saved=dash.dataset.adata)
    assert result.obs_names.equals(dash.dataset.adata.obs_names)
    assert list(result.obs.columns) == list(dash.dataset.adata.obs.columns)
    assert result.obs["region"].notna().sum() == params["n"]
    assert_same_adata(dash.dataset.adata, result)


@pytest.mark.parametrize(
    "steps",
    [
        pytest.param(
            [
                ("QC", {"min_cells": 3, "max_rank": 250}),
                (
                    "Preprocess",
                    {
                        "group_by": "batch",
                        "hvg_methods": HVG,
                        "normalization_method": "Weighted library size",
                        "regress_n_genes": True,
                        "n_top_genes": "40",
                    },
                ),
            ],
            id="qc-preprocess-options",
        ),
        pytest.param(
            [
                ("QC", {}),
                (
                    "Preprocess",
                    {"hvg_methods": HVG, "normalization_method": "No normalization"},
                ),
                (
                    "PCA",
                    {
                        "n_comps": 12,
                        "mask_var": "highly_variable",
                        "reference_batch": "b1",
                        "zero_center": True,
                    },
                ),
            ],
            id="pca-reference-batch",
        ),
        pytest.param(
            [
                *BASE,
                (
                    "Neighbors",
                    {
                        "use_rep": "X_pca",
                        "dims": (2, 8),
                        "metric": "cosine",
                        "group_by_batch": False,
                    },
                ),
                ("UMAP", {"n_components": 3, "zero_center": True}),
                ("Cluster", {"resolution": 0.5}),
            ],
            id="neighbors-trimmed-umap-3d",
        ),
        pytest.param(
            [
                *BASE,
                ("Neighbors", {}),
                (
                    "UMAP",
                    {
                        "keep_alt_presets": True,
                        "preset": ("tight", "default", "custom"),
                        "min_dist": 0.3,
                    },
                ),
                ("UMAP", {"keep_alt_presets": False, "preset": ("loose",)}),
            ],
            id="umap-alt-presets",
        ),
        pytest.param(
            [*BASE, ("Integration", {"use_rep": "X_pca", "flavor": "cca"})],
            id="integration-cca",
        ),
        pytest.param(
            [
                *BASE,
                (
                    "Integration",
                    {"use_rep": "X_pca", "flavor": "harmony", "max_iters": 5},
                ),
            ],
            id="integration-harmony",
        ),
        pytest.param(
            [*BASE, ("Integration", {"use_rep": "X_pca", "flavor": "rpca"})],
            id="integration-rpca",
        ),
        pytest.param(
            [
                *BASE,
                (
                    "Integration",
                    {
                        "use_rep": "X_pca",
                        "flavor": "cca_anchors",
                        "reference_batch": "b2",
                    },
                ),
            ],
            id="integration-cca-anchors-reference",
        ),
        pytest.param(
            [*BASE, ("Integration", {"use_rep": None, "flavor": "mcca"})],
            id="integration-mcca",
        ),
        pytest.param(
            [
                *BASE,
                (
                    "Integration",
                    {
                        "use_rep": "X_pca",
                        "flavor": "procrustes",
                        "reference_batch": "b1",
                    },
                ),
            ],
            id="integration-procrustes-reference",
        ),
        pytest.param(
            [
                *BASE,
                ("Neighbors", {}),
                (
                    "Transfer Metadata",
                    {"group_key": "grp", "source_group": "A", "column": "time"},
                ),
            ],
            id="transfer-metadata",
        ),
        pytest.param(
            [
                *BASE,
                ("Differential Expression", {"groupby": "grp", "name": "x"}),
                (
                    "Differential Expression",
                    {"groupby": "grp", "groups": ("A",), "name": "x"},
                ),
            ],
            id="differential-expression",
        ),
        pytest.param(
            [
                *BASE,
                ("Guided Pseudotime", {"use_rep": "Y_array2", "roughness": 1.0}),
            ],
            id="guided-pseudotime",
        ),
        pytest.param(
            [
                *BASE,
                (
                    "Guided Pseudotime",
                    {
                        "cells_key": "grp",
                        "cells_values": ("A", "B"),
                        "order_rep": "Y_array2",
                        "order_dims": [1, 0],
                        "guide": {"path": CIRCLE, "basis": "Y_array2", "dims": [1, 0]},
                        "use_rep": "Y_array4",
                        "start": "Manual",
                        "start_offset": 0.25,
                    },
                ),
            ],
            id="guided-pseudotime-stages",
        ),
    ],
)
def test_step_roundtrip(steps):
    roundtrip(steps)


@pytest.mark.skipif(not scrublet_is_available(), reason="scrublet not installed")
def test_doublet_detection_roundtrip():
    adata = make_adata()
    dash = SCLabDashboard(adata.copy())
    dash.processor.steps["Doublet Detection"].run(flavor="scrublet")
    steps = [(e["step"], e["status"]) for e in dash.processor.step_history]
    # the calls are combined after the run: an entry and a call of its own
    assert steps == [
        ("Doublet Detection", "success"),
        ("Combine Doublet Calls", "success"),
    ]
    code = dash.generate_code()
    assert_readable(code)
    assert_same_adata(dash.dataset.adata, exec_code(code, adata.copy()))
    assert "sclab.tools.doublet_detection.scrublet(" in code
    assert "layer=counts_layer" in code
    combine = "# Combine Doublet Calls\nsclab.tools.doublet_detection.combine_doublets("
    assert combine in code


needs_pyscdblfinder = pytest.mark.skipif(
    not _pyscdblfinder_available(), reason="pyscdblfinder not installed"
)
SCDBL = {"flavor": "scDblFinder", "backend": "python"}


def run_scdblfinder(adata: AnnData):
    dash = SCLabDashboard(adata.copy())
    dash.processor.steps["Doublet Detection"].run(**SCDBL)
    history = dash.processor.step_history
    entry = next(e for e in history if e["step"] == "Doublet Detection")
    assert entry["status"] == "success"
    return dash, entry


def replayed(dash: SCLabDashboard, adata: AnnData, tmp_path, drop=()) -> SCLabDashboard:
    """A fresh dashboard on ``adata`` replaying ``dash``'s history, minus ``drop``."""
    import json

    path = tmp_path / "history.json"
    dash.processor.save_step_history(path)
    history = json.loads(path.read_text())
    for entry in history:
        for name in drop:
            entry["params"].pop(name, None)
    path.write_text(json.dumps(history))
    d2 = SCLabDashboard(adata.copy())
    d2.processor.load_step_history(path)
    d2.processor.apply_step_history()
    return d2


@needs_pyscdblfinder
def test_scdblfinder_without_leiden_uses_the_builtin_clustering(tmp_path):
    adata = make_adata()
    dash, entry = run_scdblfinder(adata)  # before Cluster: no leiden column
    assert entry["params"]["clusters"] is True
    assert dash.dataset.adata.obs["scDblFinder_cluster"].nunique() >= 2
    code = dash.generate_code()
    assert "clusters_col=True," in code
    assert_same_adata(dash.dataset.adata, exec_code(code, adata.copy()))

    # a leiden column that appears later does not change the replay
    with_leiden = adata.copy()
    with_leiden.obs["leiden"] = with_leiden.obs["grp"].astype(str)
    d2 = replayed(dash, with_leiden, tmp_path)
    assert d2.processor.step_history[0]["params"]["clusters"] is True
    for col in ("scDblFinder_score", "scDblFinder_cluster"):
        want, got = dash.dataset.adata.obs[col], d2.dataset.adata.obs[col]
        pd.testing.assert_series_equal(want, got)


@needs_pyscdblfinder
def test_scdblfinder_with_leiden_uses_it(tmp_path):
    adata = make_adata()
    adata.obs["leiden"] = adata.obs["grp"].astype(str)
    dash, entry = run_scdblfinder(adata)
    assert entry["params"]["clusters"] == "leiden"
    obs = dash.dataset.adata.obs
    assert obs["scDblFinder_cluster"].astype(str).tolist() == obs["leiden"].tolist()
    code = dash.generate_code()
    assert 'clusters_col="leiden",' in code
    assert_same_adata(dash.dataset.adata, exec_code(code, adata.copy()))
    d2 = replayed(dash, adata, tmp_path)
    got = d2.dataset.adata.obs["scDblFinder_score"]
    pd.testing.assert_series_equal(obs["scDblFinder_score"], got)


@needs_pyscdblfinder
def test_scdblfinder_history_without_clusters_replays_with_leiden(tmp_path):
    adata = make_adata()
    adata.obs["leiden"] = adata.obs["grp"].astype(str)
    dash, entry = run_scdblfinder(adata)
    old = {k: v for k, v in entry["params"].items() if k != "clusters"}
    step = dash.processor.steps["Doublet Detection"]
    assert 'clusters_col="leiden",' in step.to_code(old)  # as before the record
    d2 = replayed(dash, adata, tmp_path, drop=("clusters",))
    assert d2.processor.step_history[0]["params"]["clusters"] == "leiden"
    want = dash.dataset.adata.obs["scDblFinder_score"]
    pd.testing.assert_series_equal(want, d2.dataset.adata.obs["scDblFinder_score"])


@needs_pyscdblfinder
def test_scdblfinder_validate_does_not_need_leiden():
    dash = SCLabDashboard(make_adata())
    step = dash.processor.steps["Doublet Detection"]
    assert "leiden" not in dash.dataset.adata.obs
    assert step.validate(SCDBL) is None


def test_differential_expression_records_the_key_it_added():
    steps = [*BASE, ("Differential Expression", {"groupby": "grp", "name": "x"})]
    code, adata, result = roundtrip(steps + steps[-1:])
    assert 'key_added="differential_expression_x"' in code
    assert 'key_added="differential_expression_x_2"' in code
    for key in ("differential_expression_x", "differential_expression_x_2"):
        pd.testing.assert_frame_equal(adata.uns[key]["table"], result.uns[key]["table"])
    assert "sclab.tools.de(" in code and "import sclab.tools" in code


def test_preprocess_keep_only_hvgs():
    steps = [
        ("QC", {}),
        ("Preprocess", {"hvg_methods": HVG, "subset_hvg": True}),
        ("PCA", {}),
    ]
    code, adata, result = roundtrip(steps)
    assert "subset_hvg=True" in code
    assert adata.n_vars < make_adata().n_vars and adata.var["highly_variable"].all()
    assert result.var_names.equals(adata.var_names)


def test_guided_pseudotime_flags_the_drawn_path():
    steps = [*BASE, ("Guided Pseudotime", {"use_rep": "Y_array2"})]
    code, *_ = roundtrip(steps)
    assert 'adata.obs["drawn_path"]' in code
    assert "periodic=True" in code


def test_guided_pseudotime_selections_roundtrip():
    """The cells and the fit subset as recorded selections: filters and a box
    are rebuilt in the code, which reproduces the run on its own; with a column
    too, the subset is the intersection."""
    selection = {
        "filters": {"time": {"ge": 1.0}},
        "shape": {
            "id": "sel1",
            "type": "box",
            "basis": "Y_array2",
            "dims": [0, 1],
            "x": [-2.0, 2.0],
            "y": [-2.0, 2.0],
        },
    }
    fit = {"filters": {"time": {"between": [0.5, 6.0]}}}
    steps = [
        *BASE,
        (
            "Guided Pseudotime",
            {
                "cells_key": "grp",
                "cells_values": ("A", "B"),
                "cells_selection": selection,
                "order_method": "Auto",
                "order_auto": "Principal curve",
                "order_rep": "Y_array4",
                "order_fit_key": "grp",
                "order_fit_values": ("A", "B"),
                "order_fit_selection": fit,
                "use_rep": "Y_array4",
            },
        ),
    ]
    code, adata, _ = roundtrip(steps)
    assert 'cells = np.array(mask, dtype=bool)\ncells &= adata.obs["grp"].isin(' in code
    assert "sclab.tools.select_box(adata," in code
    assert 'adata.obs["time"].between(0.5, 6.0)' in code
    assert "fit_cells = np.array(mask, dtype=bool)" in code
    assert "dashboard.h5ad" not in code
    time, grp = adata.obs["time"], adata.obs["grp"]
    assert adata.obs["drawn_path"].notna().sum() <= (time >= 1.0).sum()
    assert adata.obs["pseudotime"][~((time >= 1.0) & grp.isin(["A", "B"]))].isna().all()


def test_load_line_from_path(tmp_path):
    path = tmp_path / "data.h5ad"
    make_adata().write_h5ad(path)
    dash = SCLabDashboard(str(path))
    run_steps(dash, BASE)
    code = dash.generate_code()
    assert "adata = sclab.io.read_adata(" in code
    assert f'"{path}"' in code
    assert "import sclab.io" in code
    namespace = {}
    exec(code, namespace)
    assert_same_adata(dash.dataset.adata, namespace["adata"])


@pytest.mark.parametrize(
    "source, source_format, expected",
    [
        ("atlas-v2", None, ""),
        ("atlas-v2", "zarr", ', format="zarr"'),
        ("x.zarr", "zarr", ""),
        ("x.h5ad", "h5ad", ""),
        ("x.h5ad", "zarr", ', format="zarr"'),
        ("x.H5AD", "h5ad", ', format="h5ad"'),
        ("folder-without-suffix", "mtx", ""),
        ("https://host/datasets/atlas-v2", "zarr", ', format="zarr"'),
        ("https://host/datasets/atlas.zarr/?v=2", "zarr", ""),
        ("x.fmt", "fmt", ""),
        ("x.fmt.gz", "fmt", ', format="fmt"'),
        ("x.fmt.gz", "fmt.gz", ""),
    ],
)
def test_load_line_source_format(monkeypatch, source, source_format, expected):
    reader = object()
    monkeypatch.setitem(_readers._readers["adata"], ".fmt", reader)
    monkeypatch.setitem(_readers._readers["adata"], ".fmt.gz", object())
    code = history_to_code([], source=source, source_format=source_format)
    assert f'adata = sclab.io.read_adata("{source}"{expected})' in code.splitlines()


def test_script_without_source_format_is_unchanged():
    history = [{"step": "QC", "params": {}, "status": "success"}]
    assert history_to_code(history, source="atlas-v2") == (
        "# Generated by sclab from the dashboard's step history.\n"
        "\n"
        "import sclab.io\n"
        "\n"
        'adata = sclab.io.read_adata("atlas-v2")\n'
        "\n"
        "# QC: no code available for this step\n"
    )


def test_source_format_is_validated():
    with pytest.raises(ValueError, match="format must be None or one of"):
        history_to_code([], source="x", source_format=".zarr")
    with pytest.raises(ValueError, match="format must be None or one of"):
        Session(make_adata(), source_format="loom")


def test_session_load_line_reads_zarr_without_suffix(tmp_path):
    pytest.importorskip("zarr")
    path = tmp_path / "atlas-v2"
    make_adata().write_zarr(path)
    session = Session(
        read_adata(path, format="zarr"), source=str(path), source_format="zarr"
    )
    session.run("QC")
    code = session.to_code()
    assert 'format="zarr"' in code  # a long path: the load line is wrapped
    namespace = {}
    exec(code, namespace)
    assert_same_adata(session.adata, namespace["adata"])


@pytest.mark.parametrize("no_x", [False, True])
def test_roundtrip_without_raw_counts_in_x(no_x):
    """Log data in X, or no X and a "logcounts" layer: the script fills X and
    makes no counts layer, as the dashboard did on load."""
    adata = make_adata()
    logcounts = np.log1p(adata.X)
    if no_x:
        adata = AnnData(
            obs=adata.obs, var=adata.var, obsm=adata.obsm, uns=adata.uns,
            layers={"logcounts": logcounts},
        )  # fmt: skip
    else:
        adata.X = logcounts
    with pytest.warns(UserWarning, match="no counts layer|has no X"):
        dash = SCLabDashboard(adata.copy())
    run_steps(dash, [("PCA", {}), ("Neighbors", {})])
    code = dash.generate_code()
    assert "sclab.dataset.ensure_x_and_counts(adata, counts_layer)" in code
    with pytest.warns(UserWarning, match="no counts layer|has no X"):
        result = exec_code(code, adata.copy())
    assert "counts" not in result.layers
    assert_same_adata(dash.dataset.adata, result)


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------
def test_skips_failed_and_plot_only_steps():
    dash = SCLabDashboard(make_adata())
    run_steps(dash, BASE)
    dash.processor.steps["Integration"].run(use_rep="X_pca", flavor="bogus")
    assert dash.processor.step_history[-1]["status"] == "failed"
    dash.processor.steps["Gene Expression"].run(gene_input="var_0001", layer="counts")
    code = dash.generate_code()
    assert code.count("# PCA\n") == 1
    assert "Integration" not in code
    assert "Gene Expression" not in code


def test_header_imports_versions_and_variables():
    dash = SCLabDashboard(make_adata())
    run_steps(dash, BASE)
    code = dash.generate_code()
    lines = code.splitlines()
    assert lines[1].startswith("# sclab ")
    assert "import sclab.preprocess" in lines
    assert "import scanpy as sc" not in lines  # no sc.* call
    assert LOAD_PLACEHOLDER in lines
    assert 'counts_layer = "counts"' in lines
    assert "sclab.dataset.ensure_x_and_counts(adata, counts_layer)" in lines
    assert "import sclab.dataset" in lines
    assert 'batch_key = "batch"' in lines
    assert "counts_layer=counts_layer," in code
    assert dash.generate_code(header=False).lstrip().startswith("# QC\n")


def test_selection_steps_use_the_emitters_and_header_imports():
    dash = SCLabDashboard(make_adata())
    dash.dataset.selected_rows = dash.dataset.adata.obs_names[:100]
    dash.processor.selection_controls_dict["batch"].value = ("b1",)
    label(dash, "sel", "yes")
    keep(dash)
    code = dash.generate_code()
    assert_readable(code)
    assert '# apply_label\nmask = adata.obs["batch"].isin(["b1"])' in code
    assert "# filter_rows\n" in code and "adata = adata[mask].copy()" in code
    assert "placeholder" not in code and "not available yet" not in code
    lines = code.splitlines()
    assert "import pandas as pd" in lines
    assert "import numpy as np" not in lines  # only an empty label uses np.nan
    entry = {"step": "apply_label", "status": "success", "params": {"mask": "sel1"}}
    entry["params"].update(column="c", label="")
    assert "import numpy as np" in history_to_code([entry]).splitlines()


def test_legacy_selection_entries_have_no_code():
    dash = SCLabDashboard(make_adata())
    keep_index = dash.dataset.adata.obs_names[:100]
    dash.processor.steps["apply_label"].run(index=keep_index, column="sel", label="y")
    dash.processor.steps["filter_rows"].run(index=keep_index)
    code = dash.generate_code()
    assert "# apply_label: cells recorded as a list of obs names (pre-0.5)" in code
    assert "# filter_rows: cells recorded as a list of obs names (pre-0.5)" in code


def test_registered_codegen_overrides_and_unknown_steps(monkeypatch):
    dash = SCLabDashboard(make_adata())
    dash.processor.add_step_func("custom", lambda: None)
    dash.processor.steps["custom"].run()
    dash.processor.steps["filter_rows"].run(index=dash.dataset.adata.obs_names[:10])
    assert "# custom: no code available for this step" in dash.generate_code()

    def filter_rows_code(params):
        return f"adata = adata[{len(params['index'])}:]"

    monkeypatch.setitem(_codegen._CODEGEN, "filter_rows", filter_rows_code)
    monkeypatch.setitem(_codegen._CODEGEN, "custom", lambda params: None)
    code = dash.generate_code()
    assert "# filter_rows\nadata = adata[10:]" in code
    assert "custom" not in code


def test_history_to_code_without_steps_or_header():
    history = [{"step": "QC", "params": {}, "status": "success"}]
    assert history_to_code(history, header=False) == (
        "# QC: no code available for this step\n"
    )


def test_history_tab_code_widgets_refresh():
    dash = SCLabDashboard(make_adata())
    processor = dash.processor
    assert processor.code_toggle in processor.history_panel.children[1].children
    assert processor.code_view.layout.display == "none"
    processor.code_toggle.value = True
    assert processor.code_view.layout.display == ""

    with dash.broker.batch():  # coalesced: one render after the batch
        run_steps(dash, BASE[:2])
        assert "sclab.preprocess.qc" not in processor.code_actions.text
    assert processor.code_actions.text == dash.generate_code()
    assert "sclab.preprocess.preprocess(" in processor.code_view.value


# --------------------------------------------------------------------------
# plugin support: public helpers, step packages in versions, hoisted imports
# --------------------------------------------------------------------------
def test_public_codegen_helpers_and_missing():
    import sclab
    from sclab import _compat
    from sclab.dataset.processor import codegen

    for name in ("call", "literal", "Name", "ADATA"):
        public = getattr(codegen, name)
        assert public is getattr(_codegen, name)
        assert name in codegen.__all__
    assert codegen.call("f", codegen.ADATA, n=codegen.Name("k")) == "f(adata, n=k)"
    assert sclab.Missing is _compat.Missing


def _plugin_step():
    from sclab.dataset.processor.step import ProcessorStepBase

    class PluginStep(ProcessorStepBase):
        name = "plugin_step"
        description = "Plugin step"
        packages = ("numpy", "not_an_installed_package_xyz")

        def __init__(self, parent):
            super().__init__(parent, fixed_params={}, variable_controls={})

        def function(self):
            pass

        def to_code(self, params):
            return "import math\nfrom os import path\nx = math.pi"

    return PluginStep


def test_step_packages_are_in_history_and_header():
    dash = SCLabDashboard(make_adata())
    dash.processor.add_steps(_plugin_step())
    dash.processor.steps["Plugin step"].run()
    entry = dash.processor.step_history[-1]
    # (an unrelated installed distribution may ship a top-level "tests" package)
    assert entry["step_versions"]["numpy"] == np.__version__
    assert "not_an_installed_package_xyz" not in entry["step_versions"]
    assert entry["versions"]["sclab"]  # unchanged
    code = dash.generate_code()
    assert f"numpy {np.__version__}" in code.splitlines()[1]


def test_step_without_packages_has_no_step_versions_and_old_history_loads():
    dash = SCLabDashboard(make_adata())
    run_steps(dash, [("QC", {})])
    assert "step_versions" not in dash.processor.step_history[-1]
    code = history_to_code(dash.processor.step_history, steps=dash.processor.steps)
    assert code.splitlines()[1].startswith("# sclab ")


def test_header_leaves_out_packages_that_are_not_installed():
    from sclab.dataset.processor import _history

    entry = {"versions": {"sclab": "1", "scanpy": None}}
    assert _history.header_versions([entry]) == {"sclab": "1"}
    assert entry["versions"] == {"sclab": "1", "scanpy": None}  # the record


def test_defining_distribution_version_is_recorded(monkeypatch):
    from sclab.dataset.processor import _history

    _history._defining_distributions.cache_clear()
    monkeypatch.setattr(
        _history, "packages_distributions", lambda: {"tests": ["numpy", "sclab"]}
    )
    try:
        step = _plugin_step()
        assert step.__module__.partition(".")[0] == "tests"
        step.packages = ()
        assert _history.step_versions(object.__new__(step)) == {"numpy": np.__version__}
    finally:
        _history._defining_distributions.cache_clear()


class _StubStep:
    def __init__(self, code):
        self.code = code

    def to_code(self, params):
        return self.code


def test_block_imports_are_hoisted_once():
    entry = {"step": "a", "status": "success", "params": {}}
    code = history_to_code(
        [entry, {**entry, "step": "b"}],
        steps={
            "a": _StubStep("import math\nx = math.pi"),
            "b": _StubStep(
                "import math\nfrom os import path\ny = path.sep\nimport json\nz = json"
            ),
        },
    )
    lines = code.splitlines()
    assert lines.count("import math") == 1 and lines.count("from os import path") == 1
    assert max(lines.index("import math"), lines.index("from os import path")) < (
        lines.index(LOAD_PLACEHOLDER)
    )
    assert "# a\nx = math.pi" in code and "# b\ny = path.sep\nimport json" in code
    exec(code.replace(LOAD_PLACEHOLDER, "adata = None"), {})
