from sclab.dataset.processor import ProcessorCore, schema
from sclab.dataset.processor._codegen import ADATA, call
from sclab.dataset.processor.step import ProcessorStepBase
from sclab.dataset.processor.step._step import NEEDS_COUNTS, declare, layer_slot
from sclab.preprocess import qc
from sclab.preprocess._scanpy_port import (
    recorded_backend,
    replay_backend,
    resolve_backend,
)
from sclab.utils import layer_keys

# the QC metrics qc() adds (Preprocess recomputes them, but barcode_rank)
OBS = ["n_genes_by_counts", "total_counts", "n_genes", "barcode_rank"]
VAR = ["n_cells_by_counts", "mean_counts", "pct_dropout_by_counts"]
VAR += ["total_counts", "n_cells"]


class QC(ProcessorStepBase):
    """Quality control step for single-cell RNA-seq data.

    Runs :func:`sclab.preprocess.qc`: computes per-cell and per-gene QC
    metrics using the selected counts
    layer, applies minimum count/gene/cell filters, and optionally restricts
    analysis to the top-ranked cells. After running, the plotter is updated
    to show ``barcode_rank`` vs ``total_counts``.

    Runs sclab's native port of the scanpy functions (``backend="auto"``;
    a replay of a run recorded with scanpy uses scanpy); the history records
    which ran.
    """

    parent: ProcessorCore
    name: str = "qc"
    description: str = "QC"
    params = [
        schema.Choice(
            "layer",
            "Layer",
            schema.Layers(exclude_log1p=True),
            schema.CountsLayer(),
        ),
        schema.Int("min_counts", "Min counts", 50),
        schema.Int("min_genes", "Min genes", 5),
        schema.Int("min_cells", "Min cells", 0),
        schema.Int("max_rank", "Max rank", 0),
    ]

    def validate(self, params: dict) -> str | None:
        dataset = self.parent.dataset
        layer = params.get("layer") or dataset.counts_layer
        if layer not in layer_keys(dataset.adata):
            if layer == dataset.counts_layer:
                return NEEDS_COUNTS
            return "Choose a 'Layer' with raw counts"
        return None

    def tool(self, params: dict) -> str:
        pp = (
            "scanpy.pp"
            if resolve_backend("auto") == "scanpy"
            else "sclab (port of scanpy.pp)"
        )
        return f"Python · {pp}: calculate_qc_metrics, filter_cells, filter_genes"

    def resolved_params(self, params: dict) -> dict:
        resolved = super().resolved_params(params)
        if resolved.get("layer") is None:
            resolved["layer"] = self.parent.dataset.counts_layer
        return {**resolved, "backend": resolve_backend(params.get("backend", "auto"))}

    def replay_params(self, params: dict) -> dict:
        return replay_backend(params)

    def to_code(self, params: dict) -> str:
        return call(
            "sclab.preprocess.qc",
            ADATA,
            counts_layer=params["layer"],
            min_counts=params["min_counts"],
            min_genes=params["min_genes"],
            min_cells=params["min_cells"],
            max_rank=params["max_rank"],
            **recorded_backend(params),
        )

    @staticmethod
    def inputs(params: dict, adata) -> list[dict]:
        return declare(**layer_slot(params.get("layer")))

    @staticmethod
    def outputs(params: dict, adata) -> list[dict]:
        cells = {"kind": "obs_columns", "location": {"obs": OBS}}
        genes = {"kind": "var_columns", "location": {"var": VAR}}
        return [
            {**cells, "title": "Cell QC metrics"},
            {**genes, "title": "Gene QC metrics"},
        ]

    def function(
        self,
        layer: str | None = None,
        min_counts: int = 50,
        min_genes: int = 5,
        min_cells: int = 5,
        max_rank: int = 0,
        backend: str = "auto",
    ):
        dataset = self.parent.dataset
        n_obs, n_vars = dataset.adata.shape

        qc(
            dataset.adata,
            counts_layer=layer or dataset.counts_layer,
            min_counts=min_counts,
            min_genes=min_genes,
            min_cells=min_cells,
            max_rank=max_rank,
            backend=backend,
        )

        if dataset.adata.n_obs != n_obs:
            self.broker.publish("dset_total_rows_change", dataset.metadata)
        if dataset.adata.n_vars != n_vars:
            self.broker.publish("dset_total_vars_change", dataset.adata.var)
        self.broker.publish("dset_metadata_change", self.parent.dataset.metadata)
        self.broker.publish(
            "ctrl_value_change_request",
            data_key="metadata",
            selected_axes_1="barcode_rank",
            selected_axes_2="total_counts",
            log_axes_2=True,
        )
        self.broker.publish("dset_var_dataframe_change", self.parent.dataset.adata.var)
