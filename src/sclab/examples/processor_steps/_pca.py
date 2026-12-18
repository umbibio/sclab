import pandas as pd
from sclab._compat import Missing, missing, requirement
from sclab.dataset.processor import ProcessorCore, schema
from sclab.dataset.processor._codegen import ADATA, call
from sclab.dataset.processor.step import ProcessorStepBase
from sclab.dataset.processor.step._step import NEEDS_COUNTS, declare
from sclab.preprocess import pca
from sclab.preprocess._scanpy_port import (
    recorded_backend,
    replay_backend,
    resolve_backend,
)
from sclab.utils import layer_keys, looks_like_raw_counts


class PCA(ProcessorStepBase):
    """Principal component analysis step.

    Fits PCA on all cells or on a reference batch, then projects all cells
    onto the resulting principal components. Stores the embedding in
    ``adata.obsm["X_pca"]``. Optionally zero-centers the embedding. A
    "Plot variance ratio" button, enabled once ``adata.uns["pca"]`` holds the
    variance ratios (after the step runs), plots the explained variance per
    component. The Reference batch dropdown is shown when the dashboard has a
    batch key.

    Expects preprocessed (normalized) data in ``adata.X``; raises
    ``ValueError`` if ``adata.X`` looks like raw counts.

    Runs sclab's native port of :func:`scanpy.pp.pca` (``backend="auto"``;
    the same scikit-learn ARPACK fit; a replay of a run recorded with scanpy
    uses scanpy); the history records which ran.
    """

    parent: ProcessorCore
    name: str = "pca"
    description: str = "PCA"
    background = True
    _checked_X = None  # the adata.X last checked by validate, and the result
    _X_is_raw = False
    params = [
        schema.Int("n_comps", "N components", 30),
        schema.Choice("mask_var", "Genes mask", schema.VarColumns("bool")),
        schema.Choice(
            "reference_batch",
            "Reference batch",
            schema.BatchValues(),
            visible=schema.has_batch_key,
            omit_hidden=True,  # without a batch key, no reference batch
        ),
        schema.Bool("zero_center", "Zero center", False),
    ]
    actions = [
        schema.Action(
            "plot_variance_ratio",
            "Plot variance ratio",
            enabled=lambda step, params: (
                "variance_ratio" in step.parent.dataset.adata.uns.get("pca", {})
            ),
            style="info",
        )
    ]

    @property
    def plot_variance_ratio_button(self):
        return self.action_buttons["plot_variance_ratio"]

    def unavailable(self, params: dict) -> str | None:
        hvg = params.get("reference_batch") and params.get("mask_var") == (
            "highly_variable"
        )
        if hvg and missing("skmisc"):  # HVGs recomputed with seurat_v3_paper
            reason = f"Reference batch HVGs need {requirement('skmisc')}"
            return Missing.of("skmisc", reason)
        return super().unavailable(params)

    def validate(self, params: dict) -> str | None:
        if reason := self.unavailable(params):
            return reason
        dataset = self.parent.dataset
        hvg = params.get("reference_batch") and params.get("mask_var") == (
            "highly_variable"
        )
        if hvg and dataset.counts_layer not in layer_keys(dataset.adata):
            return f"{NEEDS_COUNTS}: reference batch HVGs are recomputed from it"
        X = dataset.adata.X
        if self._checked_X is not X:  # checked once per matrix: it reads all values
            self._checked_X, self._X_is_raw = X, looks_like_raw_counts(X)
        if self._X_is_raw:
            return "adata.X looks like raw counts. Run the Preprocess step first"
        return None

    def tool(self, params: dict) -> str:
        if resolve_backend("auto") == "scanpy":
            return "Python · scanpy.pp.pca"
        return "Python · sclab (port of scanpy.pp.pca, scikit-learn ARPACK)"

    def resolved_params(self, params: dict) -> dict:
        return {
            **super().resolved_params(params),
            "batch_key": self.parent.batch_key,
            "counts_layer": self.parent.dataset.counts_layer,
            "backend": resolve_backend(params.get("backend", "auto")),
        }

    def replay_params(self, params: dict) -> dict:
        return replay_backend(params)

    def to_code(self, params: dict) -> str:
        return call(
            "sclab.preprocess.pca",
            ADATA,
            n_comps=params["n_comps"],
            mask_var=params["mask_var"],
            batch_key=params["batch_key"],
            reference_batch=params["reference_batch"],
            zero_center=params["zero_center"],
            counts_layer=params["counts_layer"],
            random_state=params["random_state"],
            **recorded_backend(params),
        )

    @staticmethod
    def inputs(params: dict, adata) -> list[dict]:
        reference, mask_var = params.get("reference_batch"), params.get("mask_var")
        hvg = reference and mask_var == "highly_variable"  # recomputed: the counts
        return declare(
            X="X",
            var=[mask_var],
            obs=[params.get("batch_key") if reference else None],
            layers=[params.get("counts_layer") if hvg else None],
        )

    @staticmethod
    def outputs(params: dict, adata) -> list[dict]:
        location = {"obsm": "X_pca", "varm": "PCs", "uns": "pca"}
        title = f"PCA ({params.get('n_comps')} components)"
        return [{"kind": "embedding", "location": location, "title": title}]

    def function(
        self,
        n_comps: int = 30,
        mask_var: str | None = None,
        reference_batch: str | None = None,
        zero_center: bool = False,
        random_state: int = 0,
        backend: str = "auto",
    ):
        yield from self.compute(
            pca,
            n_comps=n_comps,
            mask_var=mask_var,
            batch_key=self.parent.batch_key,
            reference_batch=reference_batch,
            zero_center=zero_center,
            counts_layer=self.parent.dataset.counts_layer,
            random_state=random_state,
            backend=backend,
        )

        self.broker.publish(
            "dset_data_dict_change", self.parent.dataset.data_dict, "X_pca"
        )

    def plot_variance_ratio(self, *args, **kwargs):
        adata = self.parent.dataset.adata
        n = len(adata.uns["pca"]["variance_ratio"])

        df = pd.DataFrame(
            {k: adata.uns["pca"][k] for k in ["variance", "variance_ratio"]},
            index=pd.Index(range(n), name="component") + 1,
        )

        import plotly.express as px

        fig = px.scatter(df, y="variance_ratio")
        self.broker.publish("dplt_plot_figure_request", figure=fig)

    plot_variance_ratio_callback = plot_variance_ratio
