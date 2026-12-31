"""Drive the example processor steps through a real SCLabDashboard.

``ProcessorStepBase.run`` swallows exceptions (it only colors the run button
and logs the traceback), so every test here asserts on ``run_button.button_style``
and on the resulting ``adata`` state instead of relying on "did not raise".
"""

import importlib

import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from anndata import AnnData

from sclab import SCLabDashboard
from sclab.preprocess import pca as library_pca
from sclab.preprocess import preprocess as library_preprocess
from sclab.preprocess import qc as library_qc
from sclab.utils import layer_keys, x_name
from sclab.examples.processor_steps._differential_expression import _sheet_name
from sclab.tools.differential_expression import (
    edgepython_is_available,
    pydeseq2_is_available,
)

from ..test_background_jobs import FakeLoop
from ..test_utils import run_step as strict_run_step
from ..test_utils import simple_loop_adata

# Preprocess selects no HVGs by default; PCA masks and Integration need them
HVG = ("seurat", "seurat_v3_paper")

# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def make_adata(n_obs=400, n_vars=400) -> AnnData:
    adata = simple_loop_adata(n_obs=n_obs, n_vars=n_vars)
    adata.obs["batch"] = pd.Categorical(
        np.where(np.arange(adata.n_obs) % 2 == 0, "b1", "b2")
    )
    adata.obs["grp"] = pd.cut(adata.obs["time"], bins=3, labels=["A", "B", "C"]).astype(
        "category"
    )
    return adata


def run_step(dash: SCLabDashboard, step_name: str, **params):
    name = step_name
    step = dash.processor.steps[name]
    n_hist = len(dash.processor.step_history)
    step.run(**params)
    ok = step.run_button.button_style == "success"
    if ok:
        new = [e["step"] for e in dash.processor.step_history[n_hist:]]
        # Doublet Detection combines the calls after a run: an entry of its own
        assert new in ([name], [name, "Combine Doublet Calls"])
    return step, ok


def capture(dash: SCLabDashboard, event: str) -> list:
    """Record every ``publish(event, ...)``.

    A spy on ``publish`` is used rather than a subscriber: a failing earlier
    subscriber aborts the dispatch loop, which would hide the event.
    """
    calls = []
    original = dash.broker.publish

    def spy(ev, *args, **kwargs):
        if ev == event:
            calls.append((args, kwargs))
        return original(ev, *args, **kwargs)

    dash.broker.publish = spy
    return calls


@pytest.fixture(scope="module")
def dash() -> SCLabDashboard:
    d = SCLabDashboard(make_adata(), workflow="")  # the steps' own defaults
    for name in ["QC", "Preprocess", "PCA"]:
        # Preprocess selects no HVGs by default; PCA masks and Integration need them
        # (and does not scale; the DE tests test on a scaled X)
        params = {"hvg_methods": HVG, "scale": True} if name == "Preprocess" else {}
        _, ok = run_step(d, name, **params)
        assert ok, name
    return d


# --------------------------------------------------------------------------
# Layer dropdowns
# --------------------------------------------------------------------------
def test_layer_dropdown_options_never_include_none(dash):
    # anndata>=0.13 exposes X as adata.layers[None]; it must not leak into options
    assert None not in layer_keys(dash.dataset.adata)
    dash.processor.dset_anndata_layers_change_callback()
    seen = 0
    for step in dash.processor.steps.values():
        for control in step.variable_controls.values():
            if getattr(control, "description", "").strip(" :.").lower() != "layer":
                continue
            seen += 1
            options = control.options
            values = list(options.values() if isinstance(options, dict) else options)
            assert None not in values
            assert set(values) <= {"X", *layer_keys(dash.dataset.adata)}
    assert seen


def test_x_is_labeled_with_what_it_holds():
    d = SCLabDashboard(make_adata(300, 300))
    gene_layer = d.processor.steps["Gene Expression"].variable_controls["layer"]
    de = d.processor.steps["Differential Expression"].variable_controls
    assert gene_layer.options == {"X": "X", "counts": "counts"}  # raw data: unknown

    strict_run_step(d, "QC")
    strict_run_step(d, "Preprocess", scale=True)
    assert x_name(d.dataset.adata) == "counts_normt_log1p_scale"
    for control in (gene_layer, de["layer"]):
        assert control.options == {
            "X (counts_normt_log1p_scale)": "X",
            "counts": "counts",
            "counts_normt_log1p": "counts_normt_log1p",
        }
    # X is scaled: the log-normalized unscaled data are the default
    assert de["override_layer"].description == "Override layer (counts_normt_log1p)"
    assert gene_layer.value == "counts_normt_log1p"
    gene_layer.value = "X"
    assert gene_layer.label == "X (counts_normt_log1p_scale)"

    strict_run_step(d, "Preprocess", scale=False)  # X replaced: the label follows
    assert gene_layer.value == "X" and gene_layer.label == "X (counts_normt_log1p)"
    assert de["override_layer"].description == "Override layer (X (counts_normt_log1p))"
    qc = d.processor.steps["QC"].variable_controls["layer"]
    assert "X" not in list(qc.options)  # counts pickers do not offer X


# --------------------------------------------------------------------------
# QC / Preprocess: thin wrappers over the library functions
# --------------------------------------------------------------------------
def _dense(X):
    return X.toarray() if hasattr(X, "toarray") else np.asarray(X)


class TestQCPreprocessMatchLibrary:
    @pytest.mark.parametrize(
        "step_params, library_params",
        [
            ({}, {}),
            (
                {"group_by": "batch", "normalization_method": "Weighted library size"},
                {"group_by": "batch", "normalization_method": "weighted"},
            ),
            ({"n_top_genes": " 60 "}, {"n_top_genes": 60}),
            ({"subset_hvg": True}, {"subset_hvg": True}),
            (
                {
                    "normalization_method": "No normalization",
                    "log1p": False,
                    "scale": False,
                    "regress_n_genes": True,
                },
                {
                    "normalization_method": "none",
                    "log1p": False,
                    "scale": False,
                    "regress_n_genes": True,
                },
            ),
        ],
    )
    def test_step_output_equals_library_call(self, step_params, library_params):
        d = SCLabDashboard(make_adata(300, 300))
        expected = d.dataset.adata.copy()
        qc_params = dict(min_counts=50, min_genes=5, min_cells=0, max_rank=250)

        strict_run_step(d, "QC", **qc_params)
        library_qc(expected, counts_layer="counts", **qc_params)
        # the step's default is no HVGs, the library's is two methods
        strict_run_step(d, "Preprocess", hvg_methods=HVG, **step_params)
        library_preprocess(expected, counts_layer="counts", **library_params)

        got = d.dataset.adata
        assert got.obs_names.equals(expected.obs_names)
        assert got.var_names.equals(expected.var_names)
        np.testing.assert_array_equal(_dense(got.X), _dense(expected.X))
        assert got.X.dtype == expected.X.dtype
        assert layer_keys(got) == layer_keys(expected)
        for key in layer_keys(got):
            np.testing.assert_array_equal(
                _dense(got.layers[key]), _dense(expected.layers[key])
            )
        pd.testing.assert_series_equal(
            got.var["highly_variable"], expected.var["highly_variable"]
        )

    def test_history_records_resolved_layer(self):
        d = SCLabDashboard(make_adata(300, 300))
        strict_run_step(d, "QC", layer=None)
        strict_run_step(d, "Preprocess", layer=None)
        qc_entry, pp_entry = d.processor.step_history
        assert qc_entry["params"]["layer"] == pp_entry["params"]["layer"] == "counts"
        assert pp_entry["shape_before"] == qc_entry["shape_after"]

    def test_n_top_genes_must_be_a_positive_integer(self):
        d = SCLabDashboard(make_adata(300, 300))
        step = d.processor.steps["Preprocess"]
        for bad in ("abc", "0", "-5"):
            step.variable_controls["n_top_genes"].value = bad
            assert "N top genes" in step.status.value
            assert step.run_button.disabled
        step.variable_controls["n_top_genes"].value = ""
        assert not step.run_button.disabled

    def test_no_hvg_methods_skips_hvgs(self):
        d = SCLabDashboard(make_adata(300, 300))
        step = d.processor.steps["Preprocess"]
        step.variable_controls["hvg_methods"].value = ()
        assert "HVG" not in step.status.value
        assert not step.run_button.disabled
        assert "highly_variable_genes" not in step.tool(step._control_params())

        strict_run_step(d, "Preprocess", hvg_methods=(), scale=True)
        adata = d.dataset.adata
        assert not [c for c in adata.var.columns if c.startswith("highly_variable")]
        assert "counts_normt_log1p" in layer_keys(adata)

        params = d.processor.step_history[-1]["params"]
        code = step.to_code(params)
        assert "compute_hvg=False" in code
        assert "hvg_methods" not in code and "hvg_combine" not in code
        assert "compute_hvg" not in step.to_code({**params, "hvg_methods": ("seurat",)})

    def test_keep_only_hvgs_needs_hvg_methods(self):
        d = SCLabDashboard(make_adata(300, 300))
        step = d.processor.steps["Preprocess"]
        step.variable_controls["hvg_methods"].value = ()
        step.variable_controls["subset_hvg"].value = True
        reason = "'Keep only HVGs' needs at least one HVG method"
        assert step.unavailable(step._control_params()) is None  # not a package
        assert step.validate(step._control_params()) == reason
        assert reason in step.status.value and step.run_button.disabled
        step.variable_controls["hvg_methods"].value = HVG
        assert not step.run_button.disabled

        strict_run_step(d, "Preprocess", hvg_methods=HVG, subset_hvg=True)
        adata = d.dataset.adata
        assert adata.var["highly_variable"].all()
        assert adata.uns["sclab"]["subset_hvg"]["n_kept"] == adata.n_vars
        params = d.processor.step_history[-1]["params"]
        assert params["subset_hvg"] is True
        assert "subset_hvg=True" in step.to_code(params)
        assert "subset_hvg" not in step.to_code({**params, "subset_hvg": False})

    def test_unknown_normalization_method_fails(self):
        d = SCLabDashboard(make_adata(300, 300))
        _, ok = run_step(d, "Preprocess", normalization_method="library")
        assert not ok
        assert d.processor.step_history[-1]["status"] == "failed"

    def test_qc_filtering_refreshes_row_and_gene_dependents(self):
        d = SCLabDashboard(make_adata(300, 300))
        totals = np.asarray(d.dataset.adata.layers["counts"].sum(axis=1)).ravel()
        rows = capture(d, "dset_total_rows_change")
        strict_run_step(d, "QC", min_counts=int(np.median(totals)))
        assert 0 < d.dataset.adata.n_obs < 300 and len(rows) == 1


# --------------------------------------------------------------------------
# PCA
# --------------------------------------------------------------------------
class TestPCA:
    def test_history_records_implicit_inputs(self, dash):
        (entry,) = [e for e in dash.processor.step_history if e["step"] == "PCA"]
        assert entry["params"]["batch_key"] == "batch"
        assert entry["params"]["counts_layer"] == "counts"

    def test_default_run_projects_and_enables_plot_button(self, dash):
        adata = dash.dataset.adata
        step = dash.processor.steps["PCA"]
        _, ok = run_step(dash, "PCA")
        assert ok
        X_pca, PCs = adata.obsm["X_pca"], adata.varm["PCs"]
        assert X_pca.shape == (adata.n_obs, 30)
        assert PCs.shape == (adata.n_vars, 30)
        # step stores the raw (uncentered) projection X @ PCs
        np.testing.assert_allclose(X_pca, adata.X.dot(PCs), atol=1e-6)
        assert adata.uns["pca"]["variance_ratio"].shape == (30,)
        assert (np.diff(adata.uns["pca"]["variance"]) <= 1e-9).all()
        assert step.plot_variance_ratio_button.disabled is False
        # PCs are orthonormal
        np.testing.assert_allclose(PCs.T @ PCs, np.eye(30), atol=1e-4)

    def test_zero_center_removes_column_means(self, dash):
        adata = dash.dataset.adata
        _, ok = run_step(dash, "PCA", n_comps=8, zero_center=True)
        assert ok
        X_pca = adata.obsm["X_pca"]
        assert X_pca.shape[1] == 8
        np.testing.assert_allclose(X_pca.mean(axis=0), 0, atol=1e-5)
        raw = adata.X.dot(adata.varm["PCs"])
        np.testing.assert_allclose(X_pca, raw - raw.mean(axis=0), atol=1e-4)

    def test_mask_var_zeroes_loadings_of_masked_genes(self, dash):
        adata = dash.dataset.adata
        hv = adata.var["highly_variable"].to_numpy()
        assert 0 < hv.sum() < adata.n_vars
        _, ok = run_step(dash, "PCA", n_comps=5, mask_var="highly_variable")
        assert ok
        PCs = adata.varm["PCs"]
        assert np.all(PCs[~hv] == 0)
        assert np.any(PCs[hv] != 0)

    def test_reference_batch_fits_on_reference_only(self, dash):
        adata = dash.dataset.adata
        _, ok = run_step(dash, "PCA", n_comps=6)
        assert ok
        full_pcs = adata.varm["PCs"].copy()

        _, ok = run_step(dash, "PCA", n_comps=6, reference_batch="b1")
        assert ok
        assert adata.uns["pca"]["reference_batch"] == "b1"
        PCs = adata.varm["PCs"]
        assert PCs.shape == full_pcs.shape
        # fitted on a subset -> different loadings; embedding is still X @ PCs
        assert not np.allclose(np.abs(PCs), np.abs(full_pcs))
        np.testing.assert_allclose(adata.obsm["X_pca"], adata.X.dot(PCs), atol=1e-6)

        # matches a direct reference-only PCA
        ref = adata[adata.obs["batch"] == "b1"].copy()
        sc.pp.pca(ref, n_comps=6, mask_var=None, svd_solver="arpack")
        sim = np.abs(np.sum(ref.varm["PCs"] * PCs, axis=0))
        np.testing.assert_allclose(sim, 1.0, atol=1e-3)

    def test_reference_batch_with_hvg_mask_unions_two_flavors(self, dash):
        adata = dash.dataset.adata
        _, ok = run_step(
            dash, "PCA", n_comps=5, mask_var="highly_variable", reference_batch="b2"
        )
        assert ok
        assert adata.uns["pca"]["reference_batch"] == "b2"
        assert adata.varm["PCs"].shape == (adata.n_vars, 5)
        # loadings are zero outside the (recomputed) HVG union
        assert (np.abs(adata.varm["PCs"]).sum(axis=1) == 0).any()

    def test_reference_batch_hvg_without_log1p_layer(self):
        d = SCLabDashboard(make_adata())
        for name in ["QC", "Preprocess"]:
            params = {"hvg_methods": HVG} if name == "Preprocess" else {}
            strict_run_step(d, name, **params)
        adata = d.dataset.adata
        assert "counts_log1p" not in adata.layers  # Preprocess does not store it
        old_style = adata.copy()  # older sclab stored it: same result
        old_style.layers["counts_log1p"] = np.log1p(old_style.layers["counts"])

        kwargs = dict(n_comps=5, mask_var="highly_variable", reference_batch="b1")
        strict_run_step(d, "PCA", **kwargs)
        assert adata.uns["pca"]["reference_batch"] == "b1"
        assert "counts_log1p" not in adata.layers
        library_pca(old_style, batch_key="batch", **kwargs)
        np.testing.assert_array_equal(adata.obsm["X_pca"], old_style.obsm["X_pca"])

    @pytest.mark.parametrize("reference_batch", [None, "b1"])
    @pytest.mark.parametrize("mask_var", [None, "highly_variable"])
    def test_matches_library_pca(self, mask_var, reference_batch):
        d = SCLabDashboard(make_adata())
        for name in ["QC", "Preprocess"]:
            params = {"hvg_methods": HVG} if name == "Preprocess" else {}
            strict_run_step(d, name, **params)
        adata = d.dataset.adata
        expected = adata.copy()
        library_pca(
            expected,
            n_comps=5,
            mask_var=mask_var,
            batch_key="batch",
            reference_batch=reference_batch,
            zero_center=True,
        )

        strict_run_step(
            d,
            "PCA",
            n_comps=5,
            mask_var=mask_var,
            reference_batch=reference_batch,
            zero_center=True,
        )

        np.testing.assert_allclose(adata.obsm["X_pca"], expected.obsm["X_pca"])
        np.testing.assert_allclose(adata.varm["PCs"], expected.varm["PCs"])
        assert adata.uns["pca"].get("reference_batch") == reference_batch

    def test_plot_variance_ratio_publishes_figure(self, dash):
        step = dash.processor.steps["PCA"]
        step.variable_controls["n_comps"].value = 10
        step.variable_controls["mask_var"].value = None
        step.variable_controls["reference_batch"].value = None
        _, ok = run_step(dash, "PCA")
        assert ok
        calls = capture(dash, "dplt_plot_figure_request")
        step.plot_variance_ratio_callback()
        assert len(calls) == 1
        fig = calls[0][1]["figure"]
        y = np.asarray(fig.data[0].y)
        np.testing.assert_allclose(y, dash.dataset.adata.uns["pca"]["variance_ratio"])
        assert list(fig.data[0].x) == list(range(1, 11))

    def test_plot_variance_ratio_after_programmatic_run(self, dash):
        step = dash.processor.steps["PCA"]
        step.variable_controls["n_comps"].value = 30
        _, ok = run_step(dash, "PCA", n_comps=7)
        assert ok
        calls = capture(dash, "dplt_plot_figure_request")
        step.plot_variance_ratio_callback()
        fig = calls[0][1]["figure"]
        assert list(fig.data[0].x) == list(range(1, 8))
        assert len(fig.data[0].y) == 7

    def test_refuses_raw_counts_in_X(self):
        d = SCLabDashboard(make_adata())
        step = d.processor.steps["PCA"]
        assert step.run_button.disabled
        assert "Run the Preprocess step first" in step.status.value
        with pytest.raises(ValueError, match="Run the Preprocess step first"):
            step.run()
        assert d.processor.step_history == []
        assert "X_pca" not in d.dataset.adata.obsm
        assert step.plot_variance_ratio_button.disabled is True

    def test_var_dataframe_change_refreshes_mask_options(self, dash):
        step = dash.processor.steps["PCA"]
        adata = dash.dataset.adata
        adata.var["my_flag"] = adata.var["highly_variable"]
        dash.broker.publish("dset_var_dataframe_change", adata.var)
        control = step.variable_controls["mask_var"]
        assert "my_flag" in control.options and "highly_variable" in control.options
        control.value = "my_flag"
        del adata.var["my_flag"]
        dash.broker.publish("dset_var_dataframe_change", adata.var)
        assert "my_flag" not in control.options
        assert control.value is None

    def test_initial_controls(self, dash):
        controls = dash.processor.steps["PCA"].variable_controls
        assert controls["n_comps"].value == 30
        assert set(controls) == {
            "n_comps",
            "mask_var",
            "reference_batch",
            "zero_center",
        }
        assert set(controls["reference_batch"].options) >= {"b1", "b2"}


# --------------------------------------------------------------------------
# Integration
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def shifted_embedding(dash):
    """A 5-d embedding with a strong, known batch offset on every axis."""
    adata = dash.dataset.adata
    rng = np.random.default_rng(0)
    is_b2 = (adata.obs["batch"] == "b2").to_numpy()
    emb = rng.normal(size=(adata.n_obs, 5)) + is_b2[:, None] * 3.0
    adata.obsm["X_emb"] = emb
    return emb, is_b2


def _batch_gap(Z, is_b2):
    return np.linalg.norm(Z[is_b2].mean(axis=0) - Z[~is_b2].mean(axis=0))


class TestIntegration:
    def test_harmony_reduces_batch_offset(self, dash, shifted_embedding):
        emb, is_b2 = shifted_embedding
        calls = capture(dash, "dset_data_dict_change")
        _, ok = run_step(
            dash,
            "Integration",
            use_rep="X_emb",
            group_by="batch",
            flavor="harmony",
            reference_batch=None,
            max_iters=10,
        )
        assert ok
        Z = dash.dataset.adata.obsm["X_emb_harmony"]
        assert Z.shape == emb.shape and np.isfinite(Z).all()
        assert _batch_gap(Z, is_b2) < 0.5 * _batch_gap(emb, is_b2)
        # input untouched
        np.testing.assert_array_equal(dash.dataset.adata.obsm["X_emb"], emb)
        assert calls and calls[-1][0][1] == "X_emb_harmony"

    def test_harmony_with_reference_batch(self, dash, shifted_embedding):
        emb, is_b2 = shifted_embedding
        _, ok = run_step(
            dash,
            "Integration",
            use_rep="X_emb",
            group_by="batch",
            flavor="harmony",
            reference_batch="b1",
            max_iters=10,
        )
        assert ok
        Z = dash.dataset.adata.obsm["X_emb_harmony"]
        assert _batch_gap(Z, is_b2) < _batch_gap(emb, is_b2)

    def test_cca_adds_embedding_with_one_row_per_cell(self, dash, shifted_embedding):
        emb, is_b2 = shifted_embedding
        _, ok = run_step(
            dash,
            "Integration",
            use_rep="X_emb",
            group_by="batch",
            flavor="cca",
            reference_batch=None,
            max_iters=5,
        )
        assert ok
        Z = dash.dataset.adata.obsm["X_emb_cca"]
        assert Z.shape[0] == emb.shape[0] and np.isfinite(Z).all()
        assert _batch_gap(Z, is_b2) < _batch_gap(emb, is_b2)

    def test_use_rep_defaults_to_x_even_with_an_embedding(self, dash):
        control = dash.processor.steps["Integration"].variable_controls["use_rep"]
        assert "X_pca" in dash.dataset.adata.obsm
        assert control.value is None
        assert dict(control.options)["X"] is None
        assert "X_pca" in dict(control.options)

    def test_use_rep_shows_x_selected_with_value_none(self, dash):
        step = dash.processor.steps["Integration"]
        control = step.variable_controls["use_rep"]
        assert (control.index, control.label) == (0, "X")
        assert step.variable_params["use_rep"] is None
        assert step.panel_state()["params"]["use_rep"]["value"] is None
        control.value = "X_pca"
        control.value = None  # a blank dropdown, until the step syncs it
        step._sync_params()
        assert (control.index, control.label) == (0, "X")
        assert step.variable_params["use_rep"] is None

    @pytest.mark.parametrize("mask_var", ["highly_variable", None])
    def test_cca_on_x(self, dash, mask_var):
        from sclab.preprocess import cca_integrate

        step, ok = run_step(
            dash,
            "Integration",
            use_rep=None,
            group_by="batch",
            flavor="cca",
            reference_batch=None,
            max_iters=5,
            mask_var=mask_var,
        )
        assert ok
        adata = dash.dataset.adata
        Z = adata.obsm["X_cca"]
        assert Z.shape[0] == adata.n_obs and np.isfinite(Z).all()
        params = dash.processor.step_history[-1]["params"]
        assert params["mask_var"] == mask_var
        assert f"mask_var={mask_var!r}".replace("'", '"') in step.to_code(params)
        # the library call the step records gives the same result
        expected = adata.copy()
        cca_integrate(expected, "batch", mask_var=mask_var, adjusted_basis="check")
        np.testing.assert_array_equal(expected.obsm["check"], Z)

    def test_cca_on_x_code_of_a_history_before_mask_var(self, dash):
        step = dash.processor.steps["Integration"]
        old = dict(
            use_rep=None,
            group_by="batch",
            flavor="cca",
            reference_batch=None,
            max_iters=5,
            random_state=0,
        )
        assert "mask_var=None" in step.to_code(old)  # it ran on all genes
        assert 'mask_var="highly_variable"' in step.to_code({**old, "flavor": "mcca"})

    def test_genes_default_follows_the_data(self, dash):
        step = dash.processor.steps["Integration"]
        state = step.panel_state()["params"]["mask_var"]
        assert state["value"] == "highly_variable"  # dash has HVGs
        assert state["options"][:2] == [  # then the other boolean var columns
            ["Highly variable genes", "highly_variable"],
            ["All genes", None],
        ]
        no_hvg = SCLabDashboard(make_adata(120, 40), workflow="")
        rpca = no_hvg.processor.steps["Integration"].panel_state({"flavor": "rpca"})
        no_hvg_state = rpca["params"]["mask_var"]
        assert (no_hvg_state["value"], no_hvg_state["visible"]) == (None, True)
        harmony = step.panel_state({"flavor": "harmony", "use_rep": "X_pca"})
        assert harmony["params"]["mask_var"]["visible"] is False  # no genes read

    def test_all_genes_warns_it_can_be_slow(self, dash):
        step = dash.processor.steps["Integration"]
        params = dict(
            use_rep="X_pca",
            group_by="batch",
            flavor="rpca",
            reference_batch=None,
            max_iters=5,
            random_state=0,
        )
        assert step.warning({**params, "mask_var": "highly_variable"}) is None
        assert step.warning({**params, "mask_var": None}) == (
            "All 400 genes: can be slow and memory-heavy with many genes"
        )
        harmony = {**params, "flavor": "harmony", "mask_var": None}
        assert step.warning(harmony) is None  # reads no genes

    @pytest.mark.parametrize("flavor", ["rpca", "cca_anchors"])
    @pytest.mark.parametrize("reference_batch", [None, "b1"])
    def test_seurat_anchors(self, dash, flavor, reference_batch):
        from sclab.preprocess import seurat_integrate

        calls = capture(dash, "dset_data_dict_change")
        metadata_calls = capture(dash, "dset_metadata_change")
        step, ok = run_step(
            dash,
            "Integration",
            use_rep="X_pca",
            group_by="batch",
            flavor=flavor,
            reference_batch=reference_batch,
            max_iters=5,
        )
        assert ok
        assert "seurat_integrate" in step.tool({"flavor": flavor})
        adata = dash.dataset.adata
        Z = adata.obsm[f"X_pca_{flavor}"]
        assert Z.shape == adata.obsm["X_pca"].shape and np.isfinite(Z).all()
        assert calls and calls[-1][0][1] == f"X_pca_{flavor}"
        # the library call the step records gives the same result
        expected = adata.copy()
        method = "rpca" if flavor == "rpca" else "cca"
        seurat_integrate(
            expected,
            "batch",
            method=method,
            reference_batch=reference_batch,
            adjusted_basis="check",
        )
        np.testing.assert_array_equal(expected.obsm["check"], Z)
        scores = adata.obs[f"X_pca_{flavor}_anchor_score"]
        assert scores.dtype == np.float32 and scores.sum() > 0
        np.testing.assert_array_equal(expected.obs["check_anchor_score"], scores)
        assert adata.uns[f"X_pca_{flavor}"]["anchor_score_key"] == scores.name
        assert scores.name in [args[1] for args, _ in metadata_calls]
        if reference_batch:
            b1 = (adata.obs["batch"] == "b1").to_numpy()
            np.testing.assert_array_equal(Z[b1], adata.obsm["X_pca"][b1])

    def test_seurat_anchors_need_highly_variable_genes(self):
        d = SCLabDashboard(make_adata(120, 40))
        step = d.processor.steps["Integration"]
        params = dict(
            use_rep=None,
            group_by="batch",
            flavor="rpca",
            reference_batch=None,
            max_iters=5,
            random_state=0,
        )
        d.dataset.adata.obsm["X_pca"] = np.zeros((120, 5))
        params["use_rep"] = "X_pca"
        assert "highly variable genes" in step.validate(
            {**params, "mask_var": "highly_variable"}
        )
        # all genes: not blocked by the lack of HVGs (the default without them)
        assert step.panel_state()["params"]["mask_var"]["value"] is None
        reason = step.validate({**params, "mask_var": None})
        assert "highly variable" not in (reason or "")

    @pytest.mark.parametrize("flavor", ["rpca", "cca_anchors"])
    def test_seurat_anchors_on_all_genes(self, dash, flavor):
        from sclab.preprocess import seurat_integrate

        step, ok = run_step(
            dash,
            "Integration",
            use_rep="X_pca",
            group_by="batch",
            flavor=flavor,
            reference_batch=None,
            max_iters=5,
            mask_var=None,
        )
        assert ok
        adata = dash.dataset.adata
        params = dash.processor.step_history[-1]["params"]
        assert params["mask_var"] is None
        assert "mask_var=None" in step.to_code(params)
        expected = adata.copy()
        method = "rpca" if flavor == "rpca" else "cca"
        seurat_integrate(
            expected, "batch", method=method, mask_var=None, adjusted_basis="check"
        )
        Z = adata.obsm[f"X_pca_{flavor}"]
        np.testing.assert_array_equal(expected.obsm["check"], Z)

    @pytest.mark.parametrize("flavor", ["rpca", "cca_anchors"])
    @pytest.mark.parametrize("reference_batch", [None, "b1"])
    def test_seurat_anchors_refuse_small_batches(
        self, dash, shifted_embedding, flavor, reference_batch
    ):
        step = dash.processor.steps["Integration"]
        params = dict(
            use_rep="X_pca",
            group_by="batch",
            flavor=flavor,
            reference_batch=reference_batch,
            max_iters=5,
            random_state=0,
        )
        assert step.validate(params) is None  # 200 cells per batch
        obs, original = dash.dataset.adata.obs, dash.dataset.adata.obs["batch"].copy()
        n = len(obs)
        try:
            obs["batch"] = pd.Categorical(np.where(np.arange(n) < 380, "b1", "b2"))
            assert step.validate(params) == (
                "Every batch needs at least 31 cells (more than dims=30 and more "
                "than the 30 neighbors of k_anchor/k_score); too small: b2 (20 cells)"
            )
            obs["batch"] = pd.Categorical(np.where(np.arange(n) < 340, "b1", "b2"))
            assert step.validate(params) is None  # 60 cells: k_weight is lowered
            obs["batch"] = pd.Categorical(np.where(np.arange(n) < 30, "b2", "b1"))
            assert "too small: b2 (30 cells)" in step.validate(params)
            hist = len(dash.processor.step_history)
            with pytest.raises(ValueError, match=r"too small: b2 \(30 cells\)"):
                step.run(**params)
            assert len(dash.processor.step_history) == hist  # nothing recorded
        finally:
            obs["batch"] = original

    @pytest.mark.parametrize("flavor", ["mcca", "procrustes"])
    @pytest.mark.parametrize("use_rep", [None, "X_wide"])
    def test_nbatch_cca(self, dash, flavor, use_rep):
        from sclab.preprocess import mcca_integrate, procrustes_integrate

        adata = dash.dataset.adata
        # more dims than n_components=30 (other tests may shrink X_pca)
        adata.obsm["X_wide"] = np.random.default_rng(0).normal(size=(adata.n_obs, 40))
        calls = capture(dash, "dset_data_dict_change")
        reference = "b1" if flavor == "procrustes" else None
        step, ok = run_step(
            dash,
            "Integration",
            use_rep=use_rep,
            group_by="batch",
            flavor=flavor,
            reference_batch=reference,
            max_iters=5,
        )
        assert ok
        assert f"{flavor}_integrate" in step.tool({"flavor": flavor})
        key = f"{use_rep or 'X'}_{flavor}"
        Z = adata.obsm[key]
        assert Z.shape == (adata.n_obs, 30) and np.isfinite(Z).all()
        assert calls and calls[-1][0][1] == key
        recorded = dash.processor.step_history[-1]["params"]
        assert recorded["flavor"] == flavor and recorded["use_rep"] == use_rep
        # the library call the step records gives the same result
        expected = adata.copy()
        kwargs = dict(basis=use_rep or "X", adjusted_basis="check")
        if use_rep is None:  # X: the highly variable genes
            kwargs["mask_var"] = "highly_variable"
        if flavor == "procrustes":
            procrustes_integrate(expected, "batch", reference_batch=reference, **kwargs)
        else:
            mcca_integrate(expected, "batch", **kwargs)
        np.testing.assert_array_equal(expected.obsm["check"], Z)

    def test_nbatch_cca_validation(self, dash, shifted_embedding):
        step = dash.processor.steps["Integration"]
        params = dict(
            use_rep=None,
            group_by="batch",
            flavor="mcca",
            reference_batch=None,
            max_iters=5,
            random_state=0,
        )
        assert step.validate(params) is None  # X, no 'Use representation' needed
        assert step.validate({**params, "reference_batch": "b1"}) == (
            "MCCA takes no reference batch: clear it or use procrustes"
        )
        assert step.validate({**params, "flavor": "procrustes", "use_rep": "X_emb"}) == (
            "n_components=30 is more than the 5 input features: lower "
            "n_components or use more features"
        )
        obs, original = dash.dataset.adata.obs, dash.dataset.adata.obs["batch"].copy()
        try:
            obs["batch"] = pd.Categorical(np.where(np.arange(len(obs)) < 380, "b1", "b2"))
            assert step.validate(params) == (
                "Every batch needs more than n_components=30 cells; too small: "
                "b2 (20 cells)"
            )
            hist = len(dash.processor.step_history)
            with pytest.raises(ValueError, match=r"too small: b2 \(20 cells\)"):
                step.run(**params)
            assert len(dash.processor.step_history) == hist  # nothing recorded
        finally:
            obs["batch"] = original
        d = SCLabDashboard(make_adata(120, 40))  # no Preprocess: no HVGs
        params = {**params, "flavor": "procrustes"}
        assert "highly variable genes" in d.processor.steps["Integration"].validate(
            {**params, "mask_var": "highly_variable"}
        )
        # all 40 genes: more than n_components=30
        assert d.processor.steps["Integration"].validate(
            {**params, "mask_var": None}
        ) is None

    def test_cca_with_reference_batch_is_refused(self, dash, shifted_embedding):
        before = set(dash.dataset.adata.obsm)
        hist = len(dash.processor.step_history)
        with pytest.raises(ValueError, match="CCA does not take a reference batch"):
            dash.processor.steps["Integration"].run(
                use_rep="X_emb",
                group_by="batch",
                flavor="cca",
                reference_batch="b1",
                max_iters=5,
            )
        assert set(dash.dataset.adata.obsm) == before
        assert len(dash.processor.step_history) == hist  # nothing recorded

    def test_unknown_flavor_fails_without_side_effects(self, dash, shifted_embedding):
        before = set(dash.dataset.adata.obsm)
        hist = len(dash.processor.step_history)
        step, ok = run_step(
            dash,
            "Integration",
            use_rep="X_emb",
            group_by="batch",
            flavor="bogus",
            reference_batch=None,
            max_iters=5,
        )
        assert not ok
        assert step.run_button.button_style == "danger"
        assert set(dash.dataset.adata.obsm) == before
        assert len(dash.processor.step_history) == hist + 1  # recorded as failed
        assert dash.processor.step_history[-1]["status"] == "failed"
        assert dash.processor.step_history[-1]["error"] == (
            "ValueError: Unknown flavor: bogus"
        )
        assert "Unknown flavor: bogus" in dash.broker.exceptions_log[-1]

    def test_missing_group_column_is_refused(self, dash, shifted_embedding):
        with pytest.raises(ValueError, match="No column 'no_such_column'"):
            dash.processor.steps["Integration"].run(
                use_rep="X_emb",
                group_by="no_such_column",
                flavor="harmony",
                reference_batch=None,
                max_iters=5,
            )

    def test_mask_var_takes_any_boolean_var_column(self):
        from sclab.preprocess import mcca_integrate
        from sclab.session import Session

        adata = make_adata(200, 60)
        adata.var["periodic"] = np.arange(adata.n_vars) < 40
        adata.var["highly_variable"] = np.arange(adata.n_vars) >= 20
        session = Session(adata.copy(), workflow="")
        params = {"flavor": "mcca", "group_by": "batch"}
        state = session.panel_state("Integration", params)["params"]["mask_var"]
        assert state["options"] == [
            ["Highly variable genes", "highly_variable"],
            ["All genes", None],
            ["periodic", "periodic"],
        ]
        assert state["value"] == "highly_variable"  # the default is unchanged

        entry = session.run("Integration", {**params, "mask_var": "periodic"})
        assert entry["status"] == "success"
        assert entry["params"]["mask_var"] == "periodic"
        expected = adata.copy()
        mcca_integrate(
            expected, "batch", basis="X", adjusted_basis="X_mcca", mask_var="periodic"
        )
        np.testing.assert_allclose(
            session.adata.obsm["X_mcca"], expected.obsm["X_mcca"]
        )
        assert 'mask_var="periodic"' in session.to_code()

    def test_reference_options_follow_group_by(self, dash):
        controls = dash.processor.steps["Integration"].variable_controls
        controls["group_by"].value = "grp"
        assert set(controls["reference_batch"].options) == {"", "A", "B", "C"} or set(
            controls["reference_batch"].options
        ) == {None, "A", "B", "C"}
        controls["group_by"].value = "batch"
        assert "b1" in controls["reference_batch"].options

    def test_reference_options_populated_for_default_group_by(self):
        d = SCLabDashboard(make_adata(60, 20))
        controls = d.processor.steps["Integration"].variable_controls
        assert controls["group_by"].value == "batch"
        assert "b1" in controls["reference_batch"].options

    def test_metadata_change_keeps_group_by(self):
        d = SCLabDashboard(make_adata(60, 20))
        controls = d.processor.steps["Integration"].variable_controls
        assert controls["group_by"].value == "batch"
        n = len(d.broker.exceptions_log)
        # a new categorical column changes the options offered to group* dropdowns
        d.dataset.adata.obs["new_cat"] = pd.Categorical(["u", "v"] * 30)
        d.broker.publish("dset_metadata_change", d.dataset.metadata)
        assert [e for e in d.broker.exceptions_log[n:] if "KeyError" in e] == []
        assert controls["group_by"].value == "batch"


# --------------------------------------------------------------------------
# Doublet detection
# --------------------------------------------------------------------------
class TestDoubletDetection:
    def test_scrublet_adds_score_and_label(self, dash):
        calls = capture(dash, "dset_metadata_change")
        _, ok = run_step(dash, "Doublet Detection", layer="counts", flavor="scrublet")
        assert ok
        obs = dash.dataset.adata.obs
        score, label = obs["scrublet_score"], obs["scrublet_label"]
        assert score.between(0, 1).all() and score.notna().all()
        assert list(label.cat.categories) == ["singlet", "doublet"]
        assert label.notna().all()
        doublets = label == "doublet"
        if doublets.any() and (~doublets).any():
            assert score[doublets].min() >= score[~doublets].max()
        assert any(len(args) > 1 and args[1] == "scrublet_label" for args, _ in calls)

    def test_scrublet_is_deterministic(self, dash):
        obs = dash.dataset.adata.obs
        first = obs["scrublet_score"].copy()
        _, ok = run_step(dash, "Doublet Detection", layer="counts", flavor="scrublet")
        assert ok
        np.testing.assert_allclose(obs["scrublet_score"], first)

    def test_unknown_flavor_fails(self, dash):
        step, ok = run_step(dash, "Doublet Detection", layer="counts", flavor="nope")
        assert not ok
        assert "Unknown flavor: nope" in dash.broker.exceptions_log[-1]

    def test_flavor_lists_every_flavor(self, dash):
        opts = dash.processor.steps["Doublet Detection"].variable_controls["flavor"]
        assert opts.options == ("scrublet", "scDblFinder", "doubletdetection")

    def test_none_installed_lists_all_and_blocks_with_the_reason(self, monkeypatch):
        import sclab._compat as compat
        import sclab.examples.processor_steps._doublet_detection as mod

        monkeypatch.setattr(mod.settings, "use_r", True)  # the R backend listed
        for name in [
            "doubletdetection_is_available",
            "scrublet_is_available",
            "_r_available",
            "_pyscdblfinder_available",
        ]:
            monkeypatch.setattr(mod, name, lambda: False)
        modules = {"scrublet", "doubletdetection", "rpy2", "anndata2ri"}
        modules.add("pyscdblfinder")
        find_spec = compat.find_spec
        monkeypatch.setattr(
            compat, "find_spec", lambda m: None if m in modules else find_spec(m)
        )
        d = SCLabDashboard(make_adata(300, 300))
        step = d.processor.steps["Doublet Detection"]
        c = step.variable_controls
        assert c["flavor"].options == ("scrublet", "scDblFinder", "doubletdetection")
        assert c["flavor"].value == "scrublet"  # the first listed
        assert step.run_button.disabled
        assert step._reason == compat.missing("scrublet")

        c["flavor"].value = "scDblFinder"  # its Backend shown: the first listed
        assert c["backend"].layout.display is None and c["backend"].value == "python"
        assert step._reason == compat.missing("scDblFinder-py")
        c["backend"].value = "r"
        assert step._reason == compat.missing("scDblFinder")
        c["backend"].value = "python"
        assert step.run_button.disabled and "scdblfinder-py" in step.status.value
        with pytest.raises(ValueError, match="scdblfinder-py"):
            step.run()
        assert d.processor.step_history == [] and not d.broker.exceptions_log

    @staticmethod
    def _scdblfinder_dash(monkeypatch, r: bool, python: bool) -> SCLabDashboard:
        import sclab.examples.processor_steps._doublet_detection as mod

        monkeypatch.setattr(mod.settings, "use_r", True)
        monkeypatch.setattr(mod, "_r_available", lambda: r)
        monkeypatch.setattr(mod, "_pyscdblfinder_available", lambda: python)
        return SCLabDashboard(make_adata(300, 300))

    @pytest.mark.parametrize("r, python", [(True, False), (False, True)])
    def test_backend_lists_both_with_one_installed(self, monkeypatch, r, python):
        d = self._scdblfinder_dash(monkeypatch, r, python)
        step = d.processor.steps["Doublet Detection"]
        c = step.variable_controls
        c["flavor"].value = "scDblFinder"
        assert c["backend"].layout.display is None
        assert [v for _, v in c["backend"].options] == ["python", "r"]
        backend = "r" if r else "python"
        assert c["backend"].value == backend  # the installed one
        caption = step.tool_label.value
        assert ("R · scDblFinder::scDblFinder" in caption) == r
        assert ("Python · pyscdblfinder" in caption) == python

    def test_backend_dropdown_with_both_backends(self, monkeypatch):
        import threading

        import sclab.examples.processor_steps._doublet_detection as mod

        d = self._scdblfinder_dash(monkeypatch, True, True)
        step = d.processor.steps["Doublet Detection"]
        c = step.variable_controls
        c["flavor"].value = "scrublet"
        assert c["backend"].layout.display == "none"  # scDblFinder only
        assert "scrublet.Scrublet" in step.tool_label.value
        c["flavor"].value = "scDblFinder"
        assert c["backend"].layout.display is None
        assert c["backend"].value == "python"  # both installed: Python first
        assert "Python · pyscdblfinder" in step.tool_label.value
        c["backend"].value = "r"
        assert "R · scDblFinder::scDblFinder" in step.tool_label.value
        c["backend"].value = "python"

        calls = []

        def fake_scdblfinder(adata, key_added, backend, **_):
            calls.append((backend, threading.current_thread()))
            adata.obs[f"{key_added}_label"] = pd.Categorical(["singlet"] * adata.n_obs)

        monkeypatch.setattr(mod, "scdblfinder", fake_scdblfinder)
        d.broker.jobs.loop = FakeLoop()
        d.broker.jobs.beat_timeout = 0  # no frontend: resume on the timer
        step.run_button.click()
        assert d.broker.jobs.busy  # Python: a background job
        d.broker.jobs.loop.pump(d.broker.jobs)
        assert step.run_button.button_style == "success", step.status.value
        assert calls[-1][0] == "python"
        assert calls[-1][1] is not threading.main_thread()
        entry = d.processor.step_history[-2]  # [-1]: the combine after it
        assert entry["params"]["backend"] == "python"
        assert 'backend="python"' in step.to_code(entry["params"])

        c["backend"].value = "r"
        step.run_button.click()
        assert not d.broker.jobs.busy  # R: synchronous, on the main thread
        assert calls[-1] == ("r", threading.main_thread())
        entry = d.processor.step_history[-2]
        assert entry["status"] == "success" and entry["params"]["backend"] == "r"
        assert "backend=" not in step.to_code(entry["params"])  # the default

        # an entry recorded with the former default (R) replays with it
        resolved = step.resolved_params({"flavor": "scDblFinder", "backend": "r"})
        assert resolved["backend"] == "r"

        c["flavor"].value = "scrublet"  # no backend recorded for other flavors
        assert "backend" not in step.resolved_params(step._control_params())

    def test_default_controls_use_counts_layer(self):
        d = SCLabDashboard(make_adata(300, 300))
        step = d.processor.steps["Doublet Detection"]
        assert step.variable_controls["override_layer"].value is False
        layer = step.variable_controls["layer"]
        assert layer.disabled is True
        assert layer.value == d.dataset.counts_layer
        assert step.variable_params["layer"] == "counts"

        step.variable_controls["flavor"].value = "scrublet"
        step.run()
        assert step.run_button.button_style == "success"
        assert "scrublet_score" in d.dataset.adata.obs

    def test_default_ignores_other_layers(self):
        d = SCLabDashboard(make_adata(300, 300))
        adata = d.dataset.adata
        adata.layers["other"] = adata.layers["counts"] * 0
        used = []
        step = d.processor.steps["Doublet Detection"]
        step.variable_controls["flavor"].value = "scrublet"

        import sclab.examples.processor_steps._doublet_detection as mod

        mod_scrublet = mod.scrublet
        mod.scrublet = lambda **kw: used.append(kw["layer"])
        try:
            step.run()
        finally:
            mod.scrublet = mod_scrublet
        assert used == ["counts"]
        # history records both variable controls
        params = d.processor.step_history[-1]["params"]
        assert params["override_layer"] is False
        assert params["layer"] == "counts"  # resolved implicit input

    def test_override_enables_dropdown_and_uses_chosen_layer(self):
        d = SCLabDashboard(make_adata(300, 300))
        adata = d.dataset.adata
        adata.layers["other"] = adata.layers["counts"].copy()
        d.broker.publish("dset_anndata_layers_change", adata.layers)
        step = d.processor.steps["Doublet Detection"]
        controls = step.variable_controls
        controls["flavor"].value = "scrublet"

        controls["override_layer"].value = True
        assert controls["layer"].disabled is False
        controls["layer"].value = "other"

        used = []
        import sclab.examples.processor_steps._doublet_detection as mod

        mod_scrublet = mod.scrublet
        mod.scrublet = lambda **kw: used.append(kw["layer"])
        try:
            step.run()
        finally:
            mod.scrublet = mod_scrublet
        assert used == ["other"]
        params = d.processor.step_history[-1]["params"]
        assert params["override_layer"] is True and params["layer"] == "other"

        controls["override_layer"].value = False
        assert controls["layer"].disabled is True
        assert controls["layer"].value == "counts"

    @pytest.mark.parametrize(
        "flavor, function, seed",
        [
            ("scDblFinder", "scdblfinder", 31415),
            ("scrublet", "scrublet", 0),
            ("doubletdetection", "doubletdetection", 0),
        ],
    )
    def test_uses_library_default_seed(self, flavor, function, seed, monkeypatch):
        import sclab.examples.processor_steps._doublet_detection as mod

        d = SCLabDashboard(make_adata(300, 300))
        step = d.processor.steps["Doublet Detection"]
        used = []
        monkeypatch.setattr(mod, function, lambda **kw: used.append(kw["random_state"]))
        step.run(flavor=flavor)  # flavor need not be installed: the call is faked
        assert d.processor.step_history[-1]["status"] == "success"
        assert used == [seed]
        entry = d.processor.step_history[-1]
        assert entry["params"]["random_state"] == seed  # explicit in the history
        assert f"random_state={seed}" in step.to_code(entry["params"])

    def test_n_iters_control(self, monkeypatch):
        import sclab.examples.processor_steps._doublet_detection as mod

        d = SCLabDashboard(make_adata(300, 300))
        step = d.processor.steps["Doublet Detection"]
        c = step.variable_controls
        assert c["n_iters"].value == 10  # the library default
        c["flavor"].value = "scrublet"
        assert c["n_iters"].layout.display == "none"
        assert "n_iters" not in step.resolved_params(step._control_params())

        used = []
        monkeypatch.setattr(mod, "doubletdetection", lambda **kw: used.append(kw))
        c["n_iters"].value = 3
        step.run(flavor="doubletdetection")  # the call is faked
        assert used[-1]["n_iters"] == 3
        entry = d.processor.step_history[-1]
        assert entry["status"] == "success" and entry["params"]["n_iters"] == 3
        assert "n_iters=3," in step.to_code(entry["params"])

    def test_layers_change_refresh_keeps_counts_selected(self):
        d = SCLabDashboard(make_adata(300, 300))
        adata = d.dataset.adata
        adata.layers["extra"] = adata.layers["counts"].copy()
        d.broker.publish("dset_anndata_layers_change", adata.layers)
        layer = d.processor.steps["Doublet Detection"].variable_controls["layer"]
        assert "extra" in layer.options
        assert layer.value == "counts"
        assert layer.disabled is True

    def test_normalized_layer_override_fails(self, dash):
        _, ok = run_step(
            dash,
            "Doublet Detection",
            flavor="scrublet",
            override_layer=True,
            layer="counts_normt_log1p",
        )
        assert not ok
        assert "does not look like raw counts" in dash.broker.exceptions_log[-1]


# --------------------------------------------------------------------------
# Gene expression
# --------------------------------------------------------------------------
@pytest.fixture
def gene_dash():
    adata = make_adata(80, 30)
    adata.var["gene_name"] = [f"G{i}" for i in range(adata.n_vars)]
    adata.var["description"] = [
        "nanos homolog" if i == 0 else ("" if i == 1 else f"desc {i}")
        for i in range(adata.n_vars)
    ]
    return SCLabDashboard(adata)


class TestGeneExpression:
    def test_colorscales_are_plotlys(self):
        pc = pytest.importorskip("plotly.colors")
        from sclab.examples.processor_steps._gene_expression import COLORSCALES

        names = [s for s in dir(pc.sequential) if "swatch" not in s and s[0] != "_"]
        assert list(COLORSCALES) == names

    def test_gene_options_annotated_with_info_columns(self, gene_dash):
        opts = (
            gene_dash.processor.steps["Gene Expression"]
            .variable_controls["gene_input"]
            .options
        )
        assert len(opts) == 30
        assert "var_0003 - G2 - desc 2" in opts

    def test_description_text_containing_nan_is_preserved(self, gene_dash):
        opts = (
            gene_dash.processor.steps["Gene Expression"]
            .variable_controls["gene_input"]
            .options
        )
        assert any("nanos homolog" in o for o in opts)

    def test_missing_info_values_render_empty(self):
        from sclab.examples.processor_steps._gene_expression import GeneExpression

        adata = make_adata(10, 3)
        adata.var["gene_name"] = ["G0", np.nan, "nanos"]
        adata.var["symbol"] = pd.Categorical(["S0", None, "S2"])
        v = adata.var_names
        assert GeneExpression._gene_options(adata) == (
            f"{v[0]} - G0 - S0",
            f"{v[1]} -  - ",
            f"{v[2]} - nanos - S2",
        )

    def test_total_vars_change_refreshes_gene_options(self, gene_dash):
        dash = gene_dash
        control = dash.processor.steps["Gene Expression"].variable_controls[
            "gene_input"
        ]
        control.value = "var_0005 - G4 - desc 4"
        n = len(dash.broker.exceptions_log)

        # drop genes, keeping the selected one
        dash.dataset.adata._inplace_subset_var(
            ~dash.dataset.adata.var_names.isin(["var_0001", "var_0002"])
        )
        dash.broker.publish("dset_total_vars_change", dash.dataset.adata.var)
        assert dash.broker.exceptions_log[n:] == []
        assert isinstance(control.options, tuple) and len(control.options) == 28
        assert not any(
            o.startswith(("var_0001 ", "var_0002 ")) for o in control.options
        )
        assert "var_0003 - G2 - desc 2" in control.options
        assert control.value == "var_0005 - G4 - desc 4"

        # drop the selected gene: the value falls back to ""
        dash.dataset.adata._inplace_subset_var(
            ~dash.dataset.adata.var_names.isin(["var_0005"])
        )
        dash.broker.publish("dset_total_vars_change", dash.dataset.adata.var)
        assert dash.broker.exceptions_log[n:] == []
        assert len(control.options) == 27
        assert control.value == ""

    @pytest.mark.parametrize(
        "preprocess, default",
        [({"scale": True}, "counts_normt_log1p"), ({}, "X")],
    )
    def test_default_layer_is_the_unscaled_data(self, preprocess, default):
        d = SCLabDashboard(make_adata(120, 60))
        layer = d.processor.steps["Gene Expression"].variable_controls["layer"]
        assert layer.value == "X"  # raw data: nothing log-normalized yet
        strict_run_step(d, "QC")
        strict_run_step(d, "Preprocess", **preprocess)
        assert layer.value == default
        assert "X" in layer.options.values()  # scaled X stays selectable
        # a new dashboard on the preprocessed data starts with it too
        layer = (
            SCLabDashboard(d.dataset.adata.copy())
            .processor.steps["Gene Expression"]
            .variable_controls["layer"]
        )
        assert layer.value == default

    def test_chosen_layer_kept_when_preprocess_reruns(self):
        d = SCLabDashboard(make_adata(120, 60))
        strict_run_step(d, "QC")
        strict_run_step(d, "Preprocess")
        layer = d.processor.steps["Gene Expression"].variable_controls["layer"]
        assert layer.value == "X"
        strict_run_step(d, "Preprocess", scale=True)  # X scaled: the default follows
        assert layer.value == "counts_normt_log1p"
        layer.value = "X"  # chosen
        strict_run_step(d, "Preprocess", group_by="batch", scale=True)
        assert layer.value == "X"

    def test_nothing_published_until_gene_chosen(self, gene_dash):
        calls = capture(gene_dash, "dplt_plot_figure_request")
        step = gene_dash.processor.steps["Gene Expression"]
        step.send_plot({})
        assert calls == []
        step.variable_controls["gene_input"].value = step.variable_controls[
            "gene_input"
        ].options[3]
        assert calls[-1][1]["colorby"] == "var_0004"  # the layer defaults to X

    def test_colors_scatter_by_expression(self, gene_dash, monkeypatch):
        calls = capture(gene_dash, "dplt_plot_figure_request")
        step = gene_dash.processor.steps["Gene Expression"]
        messages = []
        monkeypatch.setattr(
            step, "update_output", lambda m, *a, **k: messages.append(m)
        )
        c = step.variable_controls
        c["layer"].value = "counts"
        c["gene_input"].value = c["gene_input"].options[2]
        c["colorscale"].value = "Viridis"

        args, kwargs = calls[-1]
        assert kwargs["colorby"] == "var_0003"
        assert kwargs["color_continuous_scale"] == "Viridis"
        adata = gene_dash.dataset.adata
        expected = np.asarray(adata[:, "var_0003"].layers["counts"].todense()).ravel()
        meta = kwargs["metadata"]
        np.testing.assert_allclose(meta["var_0003"].to_numpy(), expected)
        assert meta.index.equals(adata.obs.index)
        assert messages[-1] == "Showing gene: var_0003"

    def test_selected_cells_do_not_restrict_the_metadata_sent(self, gene_dash):
        # the plotter highlights/filters the selection itself and needs every row
        calls = capture(gene_dash, "dplt_plot_figure_request")
        step = gene_dash.processor.steps["Gene Expression"]
        c = step.variable_controls
        c["layer"].value = "counts"
        gene_dash.dataset.selected_rows = gene_dash.dataset.metadata.index[:7]
        c["gene_input"].value = c["gene_input"].options[0]
        meta = calls[-1][1]["metadata"]
        assert meta.index.equals(gene_dash.dataset.adata.obs.index)
        assert meta["is_selected"].sum() == 7

    def test_time_axis_makes_scatter_vs_metadata(self, gene_dash):
        calls = capture(gene_dash, "dplt_plot_figure_request")
        step = gene_dash.processor.steps["Gene Expression"]
        c = step.variable_controls
        c["layer"].value = "counts"
        c["gene_input"].value = c["gene_input"].options[4]
        c["time_key"].value = "time"
        fig = calls[-1][1]["figure"]
        adata = gene_dash.dataset.adata
        np.testing.assert_allclose(
            np.asarray(fig.data[0].x), adata.obs["time"].to_numpy()
        )
        expected = np.asarray(adata[:, "var_0005"].layers["counts"].todense()).ravel()
        np.testing.assert_allclose(np.asarray(fig.data[0].y), expected)
        assert fig.layout.title.text == "Gene: var_0005, Layer: counts"

    def test_run_button_replots(self, gene_dash):
        calls = capture(gene_dash, "dplt_plot_figure_request")
        step = gene_dash.processor.steps["Gene Expression"]
        c = step.variable_controls
        c["layer"].value = "counts"
        c["gene_input"].value = c["gene_input"].options[2]
        n = len(calls)
        step.run()
        assert step.run_button.button_style == "success"
        assert len(calls) == n + 1

    @pytest.mark.parametrize("time_key", [None, "time"])
    def test_plot_with_active_selection(self, gene_dash, time_key):
        dash = gene_dash
        ctrl = dash.processor.steps["Gene Expression"].variable_controls
        dash.plotter.controls.data_key.value = "Y_array2"
        dash.dataset.selected_rows = dash.dataset.row_names[::2]
        n = len(dash.broker.exceptions_log)

        ctrl["layer"].value = "counts"
        ctrl["time_key"].value = time_key
        ctrl["gene_input"].value = "var_0005 - G4 - desc 4"

        assert dash.broker.exceptions_log[n:] == []
        g = dash.plotter.g
        p = dash.plotter
        ids = p._rows[np.concatenate(p._trace_rows)]
        assert set(ids) == set(dash.dataset.row_names)  # all cells, not a subset
        assert all(np.asarray(t.customdata).size for t in g.data)  # hover: cell ids
        sizes = np.concatenate([np.asarray(t.marker.size) for t in g.data])
        assert set(sizes) == {0.5, 3.0}  # selection highlighted by the plotter


# --------------------------------------------------------------------------
# Differential expression
# --------------------------------------------------------------------------
DE = "Differential Expression"
needs_edgepython = pytest.mark.skipif(
    not edgepython_is_available(), reason="edgepython not installed"
)
needs_pydeseq2 = pytest.mark.skipif(
    not pydeseq2_is_available(), reason="pydeseq2 not installed"
)


def de_params(**params):
    """Every DE control: run(**params) does not depend on earlier tests' values."""
    defaults = dict(
        method="wilcoxon",
        groupby="grp",
        groups=(),
        reference="rest",
        cell_identity=None,
        sample_key=None,
        replicas_per_group=3,
        override_layer=False,
        layer=None,
        name="",
    )
    return {**defaults, **params}


class TestNativeBackendCaptions:
    @pytest.mark.parametrize("backend", ["scanpy", "native"])
    def test_qc_preprocess_pca_say_which_backend_runs(self, monkeypatch, backend):
        from sclab.examples.processor_steps import _pca, _preprocess, _qc

        for mod in (_qc, _preprocess, _pca):
            monkeypatch.setattr(mod, "resolve_backend", lambda _: backend)
        d = SCLabDashboard(make_adata(120, 60))
        for name in ("QC", "Preprocess", "PCA"):
            step = d.processor.steps[name]
            caption = step.tool({})
            assert ("sclab (port of scanpy.pp" in caption) == (backend == "native")

    @pytest.mark.parametrize("backend", ["scanpy", "native"])
    def test_umap_says_which_backend_runs(self, monkeypatch, backend):
        from sclab.examples.processor_steps import _umap

        monkeypatch.setattr(_umap, "resolve_backend", lambda _: backend)
        step = SCLabDashboard(make_adata(120, 60)).processor.steps["UMAP"]
        caption = step.tool({})
        assert ("scanpy.tl.umap" in caption) == (backend == "scanpy")
        assert ("sclab (port of umap-learn" in caption) == (backend == "native")
        assert step.resolved_params({})["backend"] == backend

    @pytest.mark.parametrize("backend", ["scanpy", "native"])
    def test_neighbors_cluster_say_which_backend_runs(self, monkeypatch, backend):
        from sclab.examples.processor_steps import _cluster, _neighbors

        for mod in (_neighbors, _cluster):
            monkeypatch.setattr(mod, "resolve_backend", lambda _: backend)
        d = SCLabDashboard(make_adata(120, 60))
        steps = d.processor.steps
        native = backend == "native"
        neighbors = steps["Neighbors"].tool({})
        assert neighbors == (
            "Python · sclab (port of scanpy.pp.neighbors / "
            "umap-learn fuzzy_simplicial_set)"
            if native
            else "Python · scanpy.pp.neighbors"
        )
        assert steps["Cluster"].tool({}) == (
            "Python · sclab (port of scanpy.tl.leiden, igraph)"
            if native
            else "Python · scanpy.tl.leiden (igraph)"
        )

    @pytest.mark.parametrize("backend", ["scanpy", "native"])
    def test_bbknn_says_which_backend_runs(self, monkeypatch, backend):
        from sclab.examples.processor_steps import _neighbors

        seen = []

        def resolve(_, *features):
            seen.append(features)
            return backend

        monkeypatch.setattr(_neighbors, "resolve_backend", resolve)
        d = SCLabDashboard(make_adata(120, 60), batch_key="batch")
        step = d.processor.steps["Neighbors"]
        params = {"group_by_batch": True}
        assert step.tool(params) == (
            "Python · sclab (port of bbknn / umap-learn fuzzy_simplicial_set)"
            if backend == "native"
            else "Python · bbknn (scanpy.external.pp.bbknn)"
        )
        assert step.resolved_params(params)["backend"] == backend
        assert seen[-1] == ("bbknn",)

    @pytest.mark.parametrize("backend", ["scanpy", "native"])
    def test_de_says_which_backend_runs(self, monkeypatch, backend):
        from sclab.examples.processor_steps import _differential_expression as mod

        monkeypatch.setattr(mod, "resolve_backend", lambda _: backend)
        d = SCLabDashboard(make_adata(120, 60))
        caption = d.processor.steps[DE].tool({"method": "t-test"})
        native = "sclab (port of scanpy.tl.rank_genes_groups, t-test)" in caption
        assert native == (backend == "native")


SCANPY_FUNCTIONS = [
    ("scanpy.pp", "calculate_qc_metrics"),
    ("scanpy.pp", "filter_cells"),
    ("scanpy.pp", "filter_genes"),
    ("scanpy.pp", "highly_variable_genes"),
    ("scanpy.pp", "log1p"),
    ("scanpy.pp", "scale"),
    ("scanpy.pp", "pca"),
    ("scanpy.pp", "neighbors"),
    ("scanpy.tl", "leiden"),
    ("scanpy.tl", "umap"),
    ("scanpy.tl", "rank_genes_groups"),
]
REPLAYED = {
    "QC": {},
    "Preprocess": {"hvg_methods": ("seurat",)},
    "PCA": {},
    "Neighbors": {"use_rep": "X_pca"},
    "Cluster": {},
    "UMAP": {},
    DE: de_params(method="t-test"),
}


class TestReplayUsesRecordedBackend:
    """A history recorded with the native backend replays natively, scanpy installed."""

    def test_native_history_replays_without_scanpy(self, tmp_path, monkeypatch):
        d1 = SCLabDashboard(make_adata(150, 80))
        for name, params in REPLAYED.items():
            _, ok = run_step(d1, name, backend="native", **params)
            assert ok, name
        recorded = d1.processor.step_history
        assert [e["params"]["backend"] for e in recorded] == ["native"] * len(REPLAYED)
        d1.processor.save_step_history(tmp_path / "h.json")

        def scanpy_ran(*args, **kwargs):
            raise AssertionError("scanpy ran in a native replay")

        for module, name in SCANPY_FUNCTIONS:
            monkeypatch.setattr(importlib.import_module(module), name, scanpy_ran)

        d2 = SCLabDashboard(make_adata(150, 80))
        d2.processor.load_step_history(tmp_path / "h.json")
        d2.processor.apply_step_history()

        replayed = d2.processor.step_history
        assert [e["status"] for e in replayed] == ["success"] * len(REPLAYED)
        assert [e["params"]["backend"] for e in replayed] == ["native"] * len(REPLAYED)
        assert (
            d2.processor.step_history_hash == d1.processor.step_history_hash
        )  # same entries: no "differs" warning either

    def test_interactive_run_still_resolves_auto(self):
        from sclab.preprocess._scanpy_port import resolve_backend

        d = SCLabDashboard(make_adata(150, 80))
        for name in ("QC", "Preprocess", "PCA"):
            step, ok = run_step(d, name, **REPLAYED[name])
            assert ok, name
            assert d.processor.step_history[-1]["params"]["backend"] == resolve_backend(
                "auto"
            )
            assert "backend" not in step._control_params()


UMAP_SET = dict(min_dist=0.2, spread=1.5, init="pca", n_epochs=100, random_state=3)


def umap_ready() -> SCLabDashboard:
    d = SCLabDashboard(make_adata(150, 80))
    for name, params in REPLAYED.items():
        if name == "UMAP":
            break
        _, ok = run_step(d, name, backend="native", **params)
        assert ok, name
    return d


class TestUMAPStep:
    def test_default_layout_is_the_ports_default(self):
        # the params added in 0.5.0.dev78 default to what the step ran before
        from sclab.tools.embedding import _umap_port as port

        d = umap_ready()
        expected = d.dataset.adata.copy()
        port.umap(expected)
        _, ok = run_step(d, "UMAP", backend="native")
        assert ok
        np.testing.assert_array_equal(
            d.dataset.adata.obsm["X_2Dumap"], expected.obsm["X_umap"]
        )
        assert d.processor.step_history[-1]["params"] == {
            "n_components": 2,
            "min_dist": 0.5,
            "spread": 1.0,
            "init": "spectral",
            "n_epochs": None,
            "random_state": 0,
            "zero_center": False,
            "backend": "native",
            "preset": "default",
            "keep_alt_presets": False,
        }

    def test_params_are_recorded_replayed_and_in_the_code(self, tmp_path):
        import json

        d1 = umap_ready()
        _, ok = run_step(d1, "UMAP", backend="native", **UMAP_SET)
        assert ok
        recorded = d1.processor.step_history[-1]["params"]
        assert {k: recorded[k] for k in UMAP_SET} == UMAP_SET
        code = d1.processor.generate_code()
        for k, v in UMAP_SET.items():
            assert f"{k}={json.dumps(v)}" in code
        d1.processor.save_step_history(tmp_path / "h.json")

        d2 = SCLabDashboard(make_adata(150, 80))
        d2.processor.load_step_history(tmp_path / "h.json")
        d2.processor.apply_step_history()
        assert d2.processor.step_history[-1]["params"] == recorded
        np.testing.assert_array_equal(
            d2.dataset.adata.obsm["X_2Dumap"], d1.dataset.adata.obsm["X_2Dumap"]
        )

    def test_old_entries_replay_with_the_old_values(self, tmp_path):
        import json

        d1 = umap_ready()
        _, ok = run_step(d1, "UMAP", backend="native")
        assert ok
        d1.processor.save_step_history(tmp_path / "h.json")
        history = json.loads((tmp_path / "h.json").read_text())
        for k in ("min_dist", "spread", "init", "n_epochs"):  # as before dev78
            del history[-1]["params"][k]
        (tmp_path / "h.json").write_text(json.dumps(history))

        d2 = SCLabDashboard(make_adata(150, 80))
        panel = d2.processor.steps["UMAP"].variable_controls
        panel["min_dist"].value, panel["init"].value = 0.1, "random"
        d2.processor.load_step_history(tmp_path / "h.json")
        d2.processor.apply_step_history()  # not the panel's values
        np.testing.assert_array_equal(
            d2.dataset.adata.obsm["X_2Dumap"], d1.dataset.adata.obsm["X_2Dumap"]
        )
        assert 'init="spectral"' in d2.processor.steps["UMAP"].to_code(
            history[-1]["params"]
        )

    def test_zero_center_is_hidden_but_accepted(self):
        d = umap_ready()
        step = d.processor.steps["UMAP"]
        state = step.panel_state()["params"]["zero_center"]
        assert state == {**state, "visible": False, "value": False}
        _, ok = run_step(d, "UMAP", backend="native", zero_center=True)
        assert ok
        assert d.processor.step_history[-1]["params"]["zero_center"] is True
        np.testing.assert_allclose(
            d.dataset.adata.obsm["X_2Dumap"].mean(0), 0, atol=1e-4
        )

    @pytest.mark.parametrize("init", ["spectral", "pca"])
    def test_umap_layout_is_the_steps_layout(self, init):
        from sclab.tools.embedding import umap_layout

        d = umap_ready()
        adata = d.dataset.adata
        params = dict(min_dist=0.3, spread=1.2, init=init, n_epochs=50, random_state=7)
        _, ok = run_step(d, "UMAP", backend="native", **params)
        assert ok
        data = adata.obsm["X_pca"][:, :10]  # the Neighbors step's dims
        layout = umap_layout(adata.obsp["connectivities"], data=data, **params)
        np.testing.assert_array_equal(layout, adata.obsm["X_2Dumap"])
        assert "connectivities" in adata.obsp  # nothing written or removed


ALT = ["tightest", "tight", "default", "custom"]


class TestUMAPPresets:
    def test_preset_table(self):
        from sclab.examples.processor_steps._umap import PRESET_OPTIONS, PRESETS

        assert PRESETS == {
            "tightest": (0.05, 1.0),
            "tight": (0.2, 1.0),
            "default": (0.5, 1.0),
            "loose": (0.8, 1.0),
            "loosest": (1.0, 1.0),
        }
        assert [v for _, v in PRESET_OPTIONS] == [*PRESETS, "custom"]

    def test_named_preset_fills_and_disables_the_fields(self):
        d = umap_ready()
        step = d.processor.steps["UMAP"]
        state = step.panel_state()["params"]
        assert state["preset"]["value"] == ("default",)
        assert state["min_dist"] == {**state["min_dist"], "value": 0.5, "enabled": False}
        controls = step.variable_controls
        controls["preset"].value = ("tight",)
        assert controls["min_dist"].value == 0.2 and controls["min_dist"].disabled
        controls["preset"].value = ("custom",)
        assert controls["min_dist"].value == 0.2  # kept, now editable
        assert not controls["min_dist"].disabled
        _, ok = run_step(d, "UMAP", backend="native", preset="loose")
        assert ok
        recorded = d.processor.step_history[-1]["params"]
        assert (recorded["preset"], recorded["min_dist"], recorded["spread"]) == (
            "loose",
            0.8,
            1.0,
        )
        assert "presets" not in recorded

    def test_off_is_the_default_run(self):
        d1, d2 = umap_ready(), umap_ready()
        assert run_step(d1, "UMAP", backend="native")[1]
        assert run_step(d2, "UMAP", backend="native", preset="default")[1]
        a1, a2 = d1.dataset.adata, d2.dataset.adata
        np.testing.assert_array_equal(a1.obsm["X_2Dumap"], a2.obsm["X_2Dumap"])
        assert not [k for k in a2.obsm if k.startswith("X_2Dumap_")]

    @pytest.mark.parametrize(
        "extra, name", [({"min_dist": 0.3}, "custom"), ({"min_dist": 0.5}, "default")]
    )
    def test_history_names_only_the_values_used(self, extra, name):
        d = umap_ready()
        assert run_step(d, "UMAP", backend="native", **extra)[1]
        assert d.processor.step_history[-1]["params"]["preset"] == name

    def test_mismatched_entries_are_custom(self):
        d = umap_ready()
        tight = {"name": "tight", "min_dist": 0.3, "spread": 1.0}
        params = dict(backend="native", keep_alt_presets=True)
        assert run_step(d, "UMAP", preset=[tight], **params)[1]
        recorded = d.processor.step_history[-1]["params"]
        assert recorded["preset"] == ["custom"]
        assert recorded["presets"] == [
            {**tight, "name": "custom", "key": "X_2Dumap_custom"}
        ]
        with pytest.raises(ValueError, match="would share one key"):
            d.processor.steps["UMAP"].run(preset=[tight, "custom"], **params)

    def test_one_preset_unless_kept(self):
        d = umap_ready()
        step = d.processor.steps["UMAP"]
        step.variable_controls["preset"].value = ("tight", "loose")
        assert "Keep alt-preset UMAPs" in step.panel_state()["reason"]
        step.variable_controls["keep_alt_presets"].value = True
        assert step.panel_state()["reason"] is None
        step.variable_controls["preset"].value = ()
        assert step.panel_state()["reason"] == "Choose a preset"

    def test_alt_presets_keys_history_and_rerun(self):
        from sclab.dataset.processor import _results
        from sclab.tools.embedding import umap

        d = umap_ready()
        adata = d.dataset.adata
        params = dict(preset=ALT, keep_alt_presets=True, min_dist=0.3, spread=1.2)
        _, ok = run_step(d, "UMAP", backend="native", **params)
        assert ok
        assert len(d.processor.step_history) == 6  # one entry for the run
        recorded = d.processor.step_history[-1]["params"]
        assert recorded["preset"] == ALT
        assert recorded["presets"] == [
            {"name": "tightest", "min_dist": 0.05, "spread": 1.0, "key": "X_2Dumap_tightest"},
            {"name": "tight", "min_dist": 0.2, "spread": 1.0, "key": "X_2Dumap_tight"},
            {"name": "default", "min_dist": 0.5, "spread": 1.0, "key": "X_2Dumap"},
            {"name": "custom", "min_dist": 0.3, "spread": 1.2, "key": "X_2Dumap_custom"},
        ]  # fmt: skip
        for r in recorded["presets"]:  # each as the library computes it alone
            alone = adata.copy()
            umap(alone, min_dist=r["min_dist"], spread=r["spread"], backend="native")
            np.testing.assert_array_equal(adata.obsm[r["key"]], alone.obsm["X_2Dumap"])
        titles = {
            r["location"]["obsm"]: r["title"]
            for r in _results.read(adata, d.processor.steps)
            if r["kind"] == "embedding"
        }
        assert titles["X_2Dumap_tight"] == "UMAP (2D) · tight"
        assert titles["X_2Dumap"] == "UMAP (2D)"

        before = {k: v.copy() for k, v in adata.obsm.items()}
        _, ok = run_step(
            d, "UMAP", backend="native", preset=["tight"], keep_alt_presets=True,
            random_state=5,
        )  # fmt: skip
        assert ok
        changed = [k for k in before if not np.array_equal(before[k], adata.obsm[k])]
        assert changed == ["X_2Dumap_tight"]

    def test_code_reproduces_alt_presets(self):
        d = umap_ready()
        params = dict(preset=ALT, keep_alt_presets=True, min_dist=0.3)
        assert run_step(d, "UMAP", backend="native", **params)[1]
        code = d.processor.steps["UMAP"].to_code(d.processor.step_history[-1]["params"])
        assert code.count("sclab.tools.embedding.umap(") == 4
        assert 'key_added="X_2Dumap_custom"' in code
        import sclab

        adata = d.dataset.adata.copy()
        for key in [k for k in adata.obsm if "umap" in k]:
            del adata.obsm[key]
        exec(code, {"sclab": sclab, "adata": adata})
        for key in ("X_2Dumap", "X_2Dumap_tightest", "X_2Dumap_tight", "X_2Dumap_custom"):
            np.testing.assert_array_equal(adata.obsm[key], d.dataset.adata.obsm[key])

    def test_h5ad_round_trip_replays_the_recorded_values(self, tmp_path, monkeypatch):
        import anndata

        from sclab.examples.processor_steps import _umap
        from sclab.session import Session, read_step_history

        d1 = umap_ready()
        params = dict(preset=ALT, keep_alt_presets=True, min_dist=0.3)
        assert run_step(d1, "UMAP", backend="native", **params)[1]
        assert run_step(d1, "UMAP", backend="native", preset="tight")[1]
        d1.dataset.adata.write_h5ad(tmp_path / "u.h5ad")
        history = read_step_history(anndata.read_h5ad(tmp_path / "u.h5ad"))
        # the table changed since: the recorded values still replay
        monkeypatch.setitem(_umap.PRESETS, "tight", (0.25, 1.0))
        target = Session(make_adata(150, 80), workflow="")
        new = target.replay(history)
        assert [e["params"] for e in new[-2:]] == [e["params"] for e in history[-2:]]
        for key in ("X_2Dumap", "X_2Dumap_tight", "X_2Dumap_custom"):
            np.testing.assert_array_equal(
                target.adata.obsm[key], d1.dataset.adata.obsm[key]
            )

    def test_old_entry_replays_off_with_its_values(self, tmp_path):
        import json

        d1 = umap_ready()
        assert run_step(d1, "UMAP", backend="native", preset="custom", min_dist=0.3)[1]
        d1.processor.save_step_history(tmp_path / "h.json")
        history = json.loads((tmp_path / "h.json").read_text())
        for k in ("preset", "keep_alt_presets"):  # as before presets
            del history[-1]["params"][k]
        (tmp_path / "h.json").write_text(json.dumps(history))

        d2 = SCLabDashboard(make_adata(150, 80))
        panel = d2.processor.steps["UMAP"].variable_controls
        panel["keep_alt_presets"].value = True  # not the panel's values
        panel["preset"].value = ("tight", "loose")
        d2.processor.load_step_history(tmp_path / "h.json")
        d2.processor.apply_step_history()
        a1, a2 = d1.dataset.adata, d2.dataset.adata
        np.testing.assert_array_equal(a2.obsm["X_2Dumap"], a1.obsm["X_2Dumap"])
        assert not [k for k in a2.obsm if k.startswith("X_2Dumap_")]
        replayed = d2.processor.step_history[-1]["params"]
        assert (replayed["preset"], replayed["min_dist"]) == ("custom", 0.3)


class TestPreprocessScaleDefault:
    def test_scale_defaults_to_false(self):
        from sclab.utils import x_scaled

        d = SCLabDashboard(make_adata(150, 80))
        strict_run_step(d, "QC")
        strict_run_step(d, "Preprocess")
        assert d.processor.step_history[-1]["params"]["scale"] is False
        assert x_scaled(d.dataset.adata) is False

    @pytest.mark.parametrize("recorded", [True, False])
    def test_old_scaled_entries_replay_scaled(self, tmp_path, recorded):
        """Entries of the old default record scale=True; one without the key
        (not written by sclab, but loadable) replays with True too."""
        import json

        from sclab.utils import x_scaled

        d1 = SCLabDashboard(make_adata(150, 80))
        strict_run_step(d1, "QC")
        strict_run_step(d1, "Preprocess", scale=True)
        d1.processor.save_step_history(tmp_path / "h.json")
        history = json.loads((tmp_path / "h.json").read_text())
        if not recorded:
            del history[-1]["params"]["scale"]
            (tmp_path / "h.json").write_text(json.dumps(history))

        d2 = SCLabDashboard(make_adata(150, 80))
        d2.processor.load_step_history(tmp_path / "h.json")
        d2.processor.apply_step_history()
        assert x_scaled(d2.dataset.adata) is True
        assert d2.processor.step_history[-1]["params"]["scale"] is True
        np.testing.assert_array_equal(
            d2.dataset.adata.X.toarray(), d1.dataset.adata.X.toarray()
        )
        step = d2.processor.steps["Preprocess"]
        assert "scale=True" in step.to_code(history[-1]["params"])


class TestDifferentialExpressionStep:
    def test_tool_caption_follows_method(self):
        d = SCLabDashboard(make_adata(120, 60))
        step = d.processor.steps[DE]
        method = step.variable_controls["method"]
        label = step.tool_label
        children = list(step.controls.children)
        assert children.index(label) == children.index(step.run_button) + 1
        assert label.layout.display is None
        caption = "Python · sclab (port of scanpy.tl.rank_genes_groups, wilcoxon)"
        assert caption in label.value
        assert "color:#888" in label.value  # muted
        method.value = "pseudobulk_limma"
        assert "Python · pylimma (limma-voom)" in label.value
        method.value = "pseudobulk_edger"
        assert "Python · edgepython" in label.value
        method.value = "pseudobulk_deseq2"
        assert "Python · pydeseq2" in label.value

    def test_all_groups_vs_rest(self, dash):
        adata = dash.dataset.adata
        step, ok = run_step(dash, DE, **de_params())
        assert ok
        res = adata.uns["differential_expression"]
        assert set(res) == {"params", "table"}
        table, params = res["table"], res["params"]
        assert list(table["contrast"].unique()) == [
            "A_vs_rest",
            "B_vs_rest",
            "C_vs_rest",
        ]
        # X is scaled: the log-normalized unscaled data are tested
        assert params["method"] == "wilcoxon"
        assert params["layer"] == "counts_normt_log1p"
        assert params["reference_group"] == "rest"
        # every group's top gene is up in that group relative to the rest
        X = adata.X.toarray()
        for g in ["A", "B", "C"]:
            top = table[table["contrast"] == f"{g}_vs_rest"].iloc[0]
            j = adata.var_names.get_loc(top["gene"])
            inside = (adata.obs["grp"] == g).to_numpy()
            assert top["score"] > 0
            assert X[inside, j].mean() > X[~inside, j].mean()
        recorded = dash.processor.step_history[-1]["params"]
        assert recorded["layer"] == "counts_normt_log1p"
        assert recorded["key_added"] == "differential_expression"
        # results panel follows the new analysis
        results = step.results
        assert results.result_selector.value == "differential_expression"
        assert results.contrast_selector.options == (
            "all",
            "A_vs_rest",
            "B_vs_rest",
            "C_vs_rest",
        )
        assert results.identity_selector.layout.display == "none"

    def test_unique_keys_for_repeated_and_named_runs(self, dash):
        uns = dash.dataset.adata.uns
        # module-scoped dash: earlier tests may already have written the base key
        if "differential_expression" not in uns:
            _, ok = run_step(dash, DE, **de_params())
            assert ok and "differential_expression" in uns
        _, ok = run_step(dash, DE, **de_params())
        assert ok and "differential_expression_2" in uns
        _, ok = run_step(dash, DE, **de_params(name="x"))
        assert ok and "differential_expression_x" in uns
        _, ok = run_step(dash, DE, **de_params(name="x"))
        assert ok and "differential_expression_x_2" in uns
        step = dash.processor.steps[DE]
        assert step.results.result_selector.value == "differential_expression_x_2"
        assert set(step.results.result_selector.options) >= {
            "differential_expression",
            "differential_expression_2",
            "differential_expression_x",
            "differential_expression_x_2",
        }

    def test_specific_groups_against_reference_group(self, dash):
        params = de_params(
            groups=("B", "C"),
            reference="A",
            override_layer=True,
            layer="counts_normt_log1p",
            name="ref",
        )
        _, ok = run_step(dash, DE, **params)
        assert ok
        res = dash.dataset.adata.uns["differential_expression_ref"]
        assert list(res["table"]["contrast"].unique()) == ["B_vs_A", "C_vs_A"]
        assert res["params"]["reference_group"] == "A"
        assert res["params"]["layer"] == "counts_normt_log1p"

    def test_method_switch_sets_the_layer(self, dash):
        step = dash.processor.steps[DE]
        c = step.variable_controls
        c["override_layer"].value = False
        c["method"].value = "pseudobulk_edger"
        assert step.resolved_params(step._control_params())["layer"] == "counts"
        assert c["layer"].value == "counts"
        assert "(counts)" in c["override_layer"].description
        c["method"].value = "t-test"
        resolved = step.resolved_params(step._control_params())
        assert resolved["layer"] == "counts_normt_log1p"
        assert c["layer"].value == "counts_normt_log1p"
        assert "(counts_normt_log1p)" in c["override_layer"].description
        c["method"].value = "wilcoxon"

    def test_override_checkbox_reveals_the_layer(self, dash):
        step = dash.processor.steps[DE]
        c = step.variable_controls
        assert c["layer"].layout.display == "none"
        c["override_layer"].value = True
        assert c["layer"].layout.display is None
        c["layer"].value = "counts_normt_log1p"
        assert (
            step.resolved_params(step._control_params())["layer"]
            == "counts_normt_log1p"
        )
        c["method"].value = "pseudobulk_edger"  # the override is kept
        assert c["layer"].value == "counts_normt_log1p"
        c["override_layer"].value = False
        assert c["layer"].layout.display == "none"
        assert c["layer"].value == "counts"
        c["method"].value = "wilcoxon"

    def test_pseudobulk_params_only_for_pseudobulk(self, dash):
        c = dash.processor.steps[DE].variable_controls
        hidden = {
            k
            for k in ("sample_key", "replicas_per_group")
            if c[k].layout.display == "none"
        }
        assert hidden == {"sample_key", "replicas_per_group"}  # wilcoxon
        c["method"].value = "pseudobulk_limma"
        assert c["sample_key"].layout.display is None
        assert c["replicas_per_group"].layout.display is None
        c["sample_key"].value = "batch"  # real samples: no pseudo-replicates
        assert c["replicas_per_group"].layout.display == "none"
        c["sample_key"].value = None
        assert c["replicas_per_group"].layout.display is None
        c["method"].value = "wilcoxon"

    def test_codegen_emits_sclab_tools_de(self, dash):
        params = de_params(
            groups=("B", "C"),
            reference="A",
            override_layer=True,
            layer="counts_normt_log1p",
            name="codegen",  # its own run: the test must not need earlier ones
        )
        _, ok = run_step(dash, DE, **params)
        assert ok
        code = dash.generate_code()
        assert "sclab.tools.de(" in code and "import sclab.tools" in code
        assert "rank_genes_groups" not in code
        assert 'key_added="differential_expression_codegen"' in code
        assert 'condition_group=["B", "C"]' in code
        assert 'reference_group="A"' in code
        assert 'layer="counts_normt_log1p"' in code

    def test_metadata_change_refreshes_identity_and_sample_keys(self, dash):
        c = dash.processor.steps[DE].variable_controls
        c["cell_identity"].value = "batch"
        dash.dataset.adata.obs["donor"] = pd.Categorical(["d1", "d2"] * 200)
        dash.broker.publish("dset_metadata_change", dash.dataset.metadata)
        assert "donor" in c["cell_identity"].options
        assert "donor" in c["sample_key"].options
        assert c["cell_identity"].value == "batch"
        c["cell_identity"].value = None

    def test_missing_groupby_is_refused(self, dash):
        with pytest.raises(ValueError, match="Choose a 'Group by' column"):
            dash.processor.steps[DE].run(**de_params(groupby=None, name="bad"))
        assert "differential_expression_bad" not in dash.dataset.adata.uns

    def test_empty_groups_means_all(self, dash):
        _, ok = run_step(dash, DE, **de_params(groupby="batch", name="batchde"))
        assert ok
        res = dash.dataset.adata.uns["differential_expression_batchde"]
        assert list(res["table"]["contrast"].unique()) == ["b1_vs_rest", "b2_vs_rest"]

    def test_group_controls_follow_groupby(self, dash):
        c = dash.processor.steps[DE].variable_controls
        c["groupby"].value = "grp"
        assert c["groups"].options == ("A", "B", "C")
        assert c["reference"].options == ("rest", "A", "B", "C")
        assert c["reference"].value == "rest"
        c["reference"].value = "B"
        c["groupby"].value = "batch"  # B not valid for batch -> falls back to rest
        assert c["reference"].options == ("rest", "b1", "b2")
        assert c["reference"].value == "rest"
        c["groupby"].value = None  # nothing to choose, as before choosing a column
        assert c["groups"].options == ()
        assert c["reference"].options == () and c["reference"].value is None

    def test_var_dataframe_change_event_is_handled(self):
        d = SCLabDashboard(make_adata(60, 20))
        n = len(d.broker.exceptions_log)
        d.broker.publish("dset_var_dataframe_change", d.dataset.adata.var)
        assert d.broker.exceptions_log[n:] == []


def _preprocessed(**preprocess) -> SCLabDashboard:
    d = SCLabDashboard(make_adata(240, 120))
    strict_run_step(d, "QC")
    strict_run_step(d, "Preprocess", **{"scale": True, **preprocess})
    return d


def _de_state(d: SCLabDashboard, **params) -> tuple[str, str, str]:
    """(resolved layer, override caption, status) of the DE step for ``params``."""
    step = d.processor.steps[DE]
    c = step.variable_controls
    for key, value in de_params(**params).items():
        c[key].value = value
    step._refresh()  # coalesced otherwise
    layer = step.resolved_params(step._control_params())["layer"]
    return layer, c["override_layer"].description, step.status.value


class TestDifferentialExpressionLayer:
    """Cell-level tests run on the log-normalized unscaled data."""

    def test_unscaled_x(self):
        d = _preprocessed(scale=False)
        layer, caption, status = _de_state(d)
        assert layer == "X"
        assert caption == "Override layer (X (counts_normt_log1p))"
        assert status == ""

    def test_scaled_x_uses_the_unscaled_layer(self):
        d = _preprocessed()
        layer, caption, status = _de_state(d)
        assert layer == "counts_normt_log1p"
        assert caption == "Override layer (counts_normt_log1p)"
        assert status == ""
        strict_run_step(d, DE, **de_params())
        res = d.dataset.adata.uns["differential_expression"]
        assert res["params"]["layer"] == "counts_normt_log1p"
        assert d.processor.step_history[-1]["params"]["layer"] == "counts_normt_log1p"
        assert 'layer="counts_normt_log1p"' in d.generate_code()
        # pseudobulk unchanged
        assert _de_state(d, method="pseudobulk_edger")[0] == "counts"

    def test_scaled_x_override_warns(self):
        d = _preprocessed()
        layer, _, status = _de_state(d, override_layer=True, layer="X")
        assert layer == "X"
        assert "Warning: adata.X is scaled: fold changes are not meaningful" in status
        assert "Use layer 'counts_normt_log1p' (unscaled)." in status
        _, _, status = _de_state(d, method="logreg", override_layer=True, layer="X")
        assert "logreg results depend on the scaling" in status

    def test_scaled_x_without_unscaled_layer_falls_back_to_x(self):
        d = _preprocessed()
        del d.dataset.adata.layers["counts_normt_log1p"]  # as older sclab left it
        d.broker.publish("dset_anndata_layers_change", layer_keys(d.dataset.adata))
        layer, caption, status = _de_state(d)
        assert layer == "X"
        assert caption == "Override layer (X (counts_normt_log1p_scale))"
        assert "Warning: adata.X is scaled: fold changes are not meaningful" in status
        assert "Rerun Preprocess to keep the unscaled data." in status
        step = d.processor.steps[DE]
        assert not step.run_button.disabled  # a warning, not a refusal
        with pytest.warns(UserWarning, match="adata.X is scaled"):
            strict_run_step(d, DE, **de_params())
        assert d.processor.step_history[-1]["params"]["layer"] == "X"
        assert 'layer="X"' in d.generate_code()

    def test_per_group_scaling_warns_about_p_values(self):
        d = _preprocessed(group_by="batch")
        assert _de_state(d) == (
            "counts_normt_log1p",
            "Override layer (counts_normt_log1p)",
            "",
        )
        for method in ("wilcoxon", "t-test"):
            _, _, status = _de_state(d, method=method, override_layer=True, layer="X")
            assert "adata.X was scaled per group of" in status
            assert "scores and p-values are affected" in status
        d.dataset.adata.layers.pop("counts_normt_log1p")
        d.broker.publish("dset_anndata_layers_change", layer_keys(d.dataset.adata))
        layer, _, status = _de_state(d)  # the fallback warns too
        assert layer == "X" and "scores and p-values are affected" in status


@needs_edgepython
def test_de_step_follows_the_seed_setting():
    d = SCLabDashboard(make_adata(240, 120))
    for name in ["QC", "Preprocess"]:
        strict_run_step(d, name)
    d.seed_input.value = "5"
    tables = []
    for name in ("first", "second"):
        strict_run_step(d, DE, **de_params(method="pseudobulk_edger", name=name))
        assert d.processor.step_history[-1]["params"]["random_state"] == 5
        uns = d.dataset.adata.uns[f"differential_expression_{name}"]
        assert uns["params"]["random_state"] == 5
        tables.append(uns["table"])
    pd.testing.assert_frame_equal(*tables)
    assert "random_state=5" in d.generate_code()


@needs_pydeseq2
def test_pseudobulk_deseq2_step_history_and_code():
    d = SCLabDashboard(make_adata(240, 120))
    for name in ["QC", "Preprocess"]:
        strict_run_step(d, name)
    strict_run_step(d, DE, **de_params(method="pseudobulk_deseq2", name="deseq2"))
    uns = d.dataset.adata.uns["differential_expression_deseq2"]
    assert uns["params"]["method"] == "pseudobulk_deseq2"
    assert uns["params"]["layer"] == "counts"
    assert {"gene", "logFC", "pval", "padj", "baseMean", "lfcSE"} <= set(uns["table"])
    entry = d.processor.step_history[-1]
    assert entry["status"] == "success"
    assert entry["params"]["method"] == "pseudobulk_deseq2"
    assert 'method="pseudobulk_deseq2"' in d.generate_code()


@needs_edgepython
def test_pseudobulk_background_run_stores_params_and_table():
    d = SCLabDashboard(make_adata(240, 120))
    for name in ["QC", "Preprocess"]:
        strict_run_step(d, name)
    d.broker.jobs.loop = FakeLoop()
    d.broker.jobs.beat_timeout = 0  # no frontend: resume on the timer
    step = d.processor.steps[DE]
    c = step.variable_controls
    c["method"].value = "pseudobulk_edger"
    c["groupby"].value = "grp"
    c["reference"].value = "A"
    assert not step.run_button.disabled, step.status.value
    step.run_button.click()
    assert d.broker.jobs.busy  # a background job
    d.broker.jobs.loop.pump(d.broker.jobs)
    assert step.run_button.button_style == "success", step.status.value
    res = d.dataset.adata.uns["differential_expression"]
    assert set(res) == {"params", "table"}
    assert res["params"]["method"] == "pseudobulk_edger"
    assert res["params"]["layer"] == "counts"
    assert set(res["table"]["contrast"]) <= {"B_vs_A", "C_vs_A"}
    assert {"gene", "logFC", "pval", "padj", "F"} <= set(res["table"])
    entry = d.processor.step_history[-1]
    assert entry["status"] == "success" and entry["params"]["layer"] == "counts"
    code = d.generate_code()
    assert "sclab.tools.de(" in code
    assert 'method="pseudobulk_edger"' in code
    assert "layer=counts_layer" in code
    assert "sample_key=None" in code and "replicas_per_group=3" in code
    assert step.results.result_selector.value == "differential_expression"


class TestDifferentialExpressionResults:
    @pytest.fixture(scope="class")
    def results(self, dash):
        # tests switch to the unnamed result: make sure it exists (module-scoped dash)
        if "differential_expression" not in dash.dataset.adata.uns:
            _, ok = run_step(dash, DE, **de_params())
            assert ok
        params = de_params(cell_identity="batch", name="viewer")
        step, ok = run_step(dash, DE, **params)
        assert ok
        return step.results

    def test_identity_picker_only_with_a_cell_identity(self, dash, results):
        results.result_selector.value = "differential_expression_viewer"
        assert results.identity_selector.layout.display is None
        assert results.identity_selector.options == ("all", "b1", "b2")
        results.result_selector.value = "differential_expression"
        assert results.identity_selector.layout.display == "none"
        assert results.identity_selector.options == ("all",)

    def test_pickers_filter_the_table(self, dash, results):
        results.result_selector.value = "differential_expression_viewer"
        full = dash.dataset.adata.uns["differential_expression_viewer"]["table"]
        df = results.filtered_table()
        assert df.columns[0] == "gene" and len(df) == len(full)
        results.contrast_selector.value = "B_vs_rest"
        df = results.filtered_table()
        assert "contrast" not in df and set(df["cell_identity"]) == {"b1", "b2"}
        assert len(df) == (full["contrast"] == "B_vs_rest").sum()
        results.identity_selector.value = "b2"
        df = results.filtered_table()
        assert "cell_identity" not in df
        expected = full[
            (full["contrast"] == "B_vs_rest") & (full["cell_identity"] == "b2")
        ]
        assert df["gene"].tolist() == expected["gene"].tolist()
        results.contrast_selector.value = "all"
        assert set(results.filtered_table()["contrast"]) == set(full["contrast"])
        results.identity_selector.value = "all"

    def test_table_bundles_and_logreg_note(self, dash, results):
        results.result_selector.value = "differential_expression_viewer"
        bundles = results._table()
        text = "".join(str(v) for b in bundles for v in b.values())
        assert "<details><summary>Parameters</summary>" in text
        assert "method: wilcoxon" in text
        assert "no p-values" not in text
        _, ok = run_step(dash, DE, **de_params(method="logreg", name="lr"))
        assert ok
        assert results.result_selector.value == "differential_expression_lr"
        table = dash.dataset.adata.uns["differential_expression_lr"]["table"]
        assert table["pval"].isna().all()
        text = "".join(str(v) for b in results._table() for v in b.values())
        assert "logreg gives no p-values" in text

    def test_excel_export(self, dash, results, monkeypatch):
        import io

        saved = []
        monkeypatch.setattr(
            results.download,
            "save",
            lambda data, name, type: saved.append((data, name)),
        )
        results.result_selector.value = "differential_expression_viewer"
        results.export_button.click()
        ((data, name),) = saved
        assert name == "differential_expression_viewer.xlsx"
        sheets = pd.read_excel(io.BytesIO(data), sheet_name=None)
        assert list(sheets) == ["A_vs_rest", "B_vs_rest", "C_vs_rest", "params"]
        a = sheets["A_vs_rest"]
        assert a.columns[0] == "gene" and "cell_identity" in a
        table = dash.dataset.adata.uns["differential_expression_viewer"]["table"]
        assert len(a) == (table["contrast"] == "A_vs_rest").sum()
        params = sheets["params"].set_index("param")["value"]
        assert params["method"] == "wilcoxon" and params["group_key"] == "grp"

    def test_sheet_names_are_valid_and_unique(self):
        taken = {"params"}
        names = [_sheet_name(n, taken) for n in ["a/b:c", "x" * 40, "x" * 40, "PARAMS"]]
        assert names[0] == "a_b_c"
        assert all(len(n) <= 31 for n in names)
        assert len({n.lower() for n in names}) == 4 and names[3] != "PARAMS"

    def test_nothing_built_while_the_results_tab_is_hidden(
        self, dash, results, monkeypatch
    ):
        import itables

        shown = []
        monkeypatch.setattr(
            itables, "to_html_datatable", lambda df, *a, **k: shown.append(df) or ""
        )
        dash.main_content.selected_index = 0
        results.result_selector.value = "differential_expression_viewer"
        results.contrast_selector.value = "A_vs_rest"
        assert shown == []  # Results tab hidden: nothing built
        panel = dash.processor.results_panel
        panel.available_results.value = panel.available_results.options[
            results.namespace
        ]
        dash.main_content.selected_index = 1  # open the Results tab
        assert len(shown) == 1 and results.table_output.outputs
        assert shown[-1].columns[0] == "gene" and "contrast" not in shown[-1]
        results.contrast_selector.value = "B_vs_rest"
        assert len(shown) == 2
        results.result_selector.value = "differential_expression"  # one render
        assert len(shown) == 3
        dash.main_content.selected_index = 0  # hidden: unloaded, not rebuilt
        assert results.table_output.outputs == ()
        results.contrast_selector.value = "C_vs_rest"
        assert len(shown) == 3
        dash.main_content.selected_index = 1
        assert len(shown) == 4  # the change made while hidden is shown
        assert set(shown[-1]["gene"]) == set(
            dash.dataset.adata.uns["differential_expression"]["table"].query(
                "contrast == 'C_vs_rest'"
            )["gene"]
        )
        dash.main_content.selected_index = 0


def test_de_method_dropdown_shows_labels_for_unchanged_values():
    from sclab.examples.processor_steps._differential_expression import (
        METHOD_LABELS,
        METHODS,
    )

    d = SCLabDashboard(make_adata(120, 40))
    control = d.processor.steps[DE].variable_controls["method"]
    assert [v for _, v in control.options] == list(METHODS)
    shown = dict((v, label) for label, v in control.options)
    assert shown["wilcoxon"] == "Wilcoxon" and shown["t-test"] == "t-test"
    assert shown["logreg"] == "Logistic regression"
    assert shown["pseudobulk_limma"] == "Pseudobulk limma"
    assert shown["pseudobulk_edger"] == "Pseudobulk edgeR"
    assert METHOD_LABELS["pseudobulk_deseq2"] == "Pseudobulk DESeq2"
    assert control.value == "wilcoxon"  # the value, as the history records it
