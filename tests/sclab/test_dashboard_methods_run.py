import pytest
from anndata import AnnData

from sclab import SCLabDashboard, active_citations
from sclab.dataset.processor._citations_panel import CitationsPanel
from sclab.methods import GuidedPseudotime

from .test_utils import (
    assert_widgets_serializable,
    live_widget_ids,
    run_step,
    simple_loop_adata,
)


@pytest.fixture(scope="class")
def adata() -> AnnData:
    return simple_loop_adata(n_obs=1000)


@pytest.fixture(scope="class")
def preexisting_widgets() -> set[str]:
    return live_widget_ids()


@pytest.fixture(scope="class")
def dashboard(adata: AnnData, preexisting_widgets: set[str]) -> SCLabDashboard:
    return SCLabDashboard(adata)


class TestWorkflow:
    def test_dashboard_builds(self, dashboard: SCLabDashboard):
        assert not dashboard.broker.exceptions_log

    def test_qc(self, dashboard: SCLabDashboard):
        run_step(dashboard, "QC")

    def test_preprocess(self, dashboard: SCLabDashboard):
        run_step(dashboard, "Preprocess", hvg_methods=("seurat", "seurat_v3_paper"))

    def test_pca(self, dashboard: SCLabDashboard):
        run_step(dashboard, "PCA")

    def test_auto_pseudotime(self, dashboard: SCLabDashboard):
        step: GuidedPseudotime = dashboard.processor.steps["Guided Pseudotime"]
        step._automatic_periodic_path_drawing()
        step.variable_controls["roughness"].value = 1
        run_step(dashboard, "Guided Pseudotime")

    def test_auto_pseudotime_on_a_cells_selection(self, dashboard: SCLabDashboard):
        """The drawn path preview and the run use the cells ``cells_selection``
        picks (set by code: the dashboard has no widget for it)."""
        step: GuidedPseudotime = dashboard.processor.steps["Guided Pseudotime"]
        controls = step.variable_controls
        obs = dashboard.dataset.adata.obs
        picked = (obs["poisson"] >= 2).to_numpy()  # most cells: Automatic drawing
        selection = {"filters": {"poisson": {"ge": 2}}}
        assert 0.5 * len(picked) < picked.sum() < len(picked)
        controls["cells_selection"].value = selection
        controls["key_added"].value = "pt_selection"
        try:
            step._automatic_periodic_path_drawing()
            preview = dashboard.dataset._metadata["drawn_path"]
            assert preview[~picked].isna().all() and preview[picked].notna().any()
            run_step(dashboard, "Guided Pseudotime")
        finally:
            controls["cells_selection"].value = None
            controls["key_added"].value = "pseudotime"
        t = dashboard.dataset.adata.obs["pt_selection"]
        assert t[~picked].isna().all() and t[picked].notna().any()
        recorded = dashboard.processor.step_history[-1]["params"]["cells_selection"]
        assert recorded == selection

    def test_neighbors(self, dashboard: SCLabDashboard):
        run_step(dashboard, "Neighbors")

    def test_cluster(self, dashboard: SCLabDashboard):
        run_step(dashboard, "Cluster")

    def test_umap(self, dashboard: SCLabDashboard):
        run_step(dashboard, "UMAP")

    def test_citations(self, dashboard: SCLabDashboard):
        adata = dashboard.dataset.adata
        keys = [e["key"] for e in active_citations(adata, format="dict")]
        # QC/Preprocess/PCA/Neighbors/UMAP via the library, Cluster in the step
        for key in ("sclab", "anndata", "scanpy", "stuart2019", "umap", "leiden"):
            assert key in keys
        (panel,) = [
            c
            for c in dashboard.processor.history_panel.children
            if isinstance(c, CitationsPanel)
        ]
        assert "From Louvain to Leiden" in panel.view.value
        assert panel.actions.text == active_citations(adata)
        assert panel.actions.filename == "sclab_citations.bib"
        assert panel.actions.mime == "application/x-bibtex"
        bib = panel.actions.download_text
        assert bib == active_citations(adata, format="bibtex")
        assert "@article{leiden," in bib
        panel.toggle.value = True
        assert panel.view.layout.display == ""

    def test_widgets_serializable(self, preexisting_widgets: set[str]):
        assert_widgets_serializable(exclude_ids=preexisting_widgets)
