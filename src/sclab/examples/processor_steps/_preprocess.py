import warnings

from sclab._compat import missing
from sclab.dataset.processor import ProcessorCore, schema
from sclab.dataset.processor._codegen import ADATA, call
from sclab.dataset.processor.step import ProcessorStepBase
from sclab.dataset.processor.step._step import NEEDS_COUNTS, declare, layer_slot
from sclab.event._jobs import capture
from sclab.preprocess import preprocess
from sclab.preprocess._hvg import HVG_COMBINE, HVG_METHODS, available_hvg_methods
from sclab.preprocess._scanpy_port import (
    recorded_backend,
    replay_backend,
    resolve_backend,
)
from sclab.utils import layer_keys

from . import _qc

# var columns each HVG method adds (without group_by: per group, only its flags)
HVG_STATS = {
    "seurat": ["means", "dispersions", "dispersions_norm"],
    "cell_ranger": ["means", "dispersions", "dispersions_norm"],
    "seurat_v3": ["highly_variable_rank", "means", "variances", "variances_norm"],
}
HVG_STATS["seurat_v3_paper"] = HVG_STATS["seurat_v3"]

# dropdown label -> ``sclab.preprocess.preprocess(normalization_method=...)``
NORMALIZATION_METHODS = {
    "No normalization": "none",
    "Library size": "library",
    "Weighted library size": "weighted",
}


def _n_top_genes(value) -> int | None:
    """The "N top genes" text: empty is None (the methods' defaults)."""
    value = str(value or "").strip()
    return int(value) if value else None


class Preprocess(ProcessorStepBase):
    """Normalization and scaling step for single-cell RNA-seq data.

    Runs :func:`sclab.preprocess.preprocess`: cell/gene filtering, HVG
    selection by one or several methods combined by union or intersection
    (optionally per group; none selected skips HVGs), normalization (library size,
    entropy-weighted, or none), log1p transformation, optional covariate
    regression, and optional (per-group) scaling, off by default. The
    processed matrix is stored in a new named layer and the plotter is
    updated to show ``n_genes_by_counts`` vs ``total_counts``. "Keep only HVGs" (``subset_hvg``) drops the other
    genes from the data, to save memory.

    Runs sclab's native port of the scanpy functions (``backend="auto"``;
    a replay of a run recorded with scanpy uses scanpy); the history records
    which ran. The
    seurat_v3 HVG methods need ``scikit-misc``: without it they are replaced
    as in :func:`sclab.preprocess.highly_variable_genes` (the status line
    says so), and the history records the methods that ran.
    """

    parent: ProcessorCore
    name: str = "preprocess"
    description: str = "Preprocess"
    params = [
        schema.Choice(
            "layer",
            "Layer",
            schema.Layers(exclude_log1p=True),
            schema.CountsLayer(),
        ),
        schema.Choice("group_by", "Group by", schema.ObsColumns()),
        schema.Bool("regress_total_counts", "Regress out total counts"),
        schema.Bool("regress_n_genes", "Regress out n genes"),
        schema.Choice(
            "hvg_methods",
            "HVG methods",
            tuple(HVG_METHODS),
            (),
            multiple=True,
            help="Select none to skip highly variable genes",
            # seurat_v3* without scikit-misc: replaced, with a warning (not blocked)
            unavailable=lambda step, params, method: (
                missing("skmisc") if method.startswith("seurat_v3") else None
            ),
        ),
        schema.Choice("hvg_combine", "HVG combine", HVG_COMBINE, HVG_COMBINE[0]),
        # text: empty is the methods' default
        schema.Text("n_top_genes", "N top genes", "", placeholder="method default"),
        schema.Bool(
            "subset_hvg",
            "Keep only HVGs",
            help="Saves memory: the other genes are dropped from this session "
            "(differential expression and gene plots use only the kept genes)",
        ),
        schema.Choice(
            "normalization_method",
            "Normalization",
            tuple(NORMALIZATION_METHODS),
            "Library size",
        ),
        schema.Bool("log1p", "Log1p", True),
        schema.Bool("scale", "Scale", False),
    ]

    @staticmethod
    def _hvg_methods(params: dict) -> tuple[str, ...]:
        """The HVG methods that run here (seurat_v3 needs scikit-misc)."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # warning() says it
            return available_hvg_methods(params.get("hvg_methods") or ())

    def replay_problem(self, params: dict) -> str | None:
        methods = tuple(params.get("hvg_methods") or ())
        if (ran := self._hvg_methods(params)) != methods:
            dropped = ", ".join(m for m in methods if m not in ran)
            return f"HVG flavors {dropped} need scikit-misc, which is not installed here"
        return None

    def warning(self, params: dict) -> str | None:
        methods = tuple(params.get("hvg_methods") or ())
        if (ran := self._hvg_methods(params)) != methods:
            return f"scikit-misc is not installed: HVG methods {', '.join(ran)}"
        return None

    def validate(self, params: dict) -> str | None:
        if reason := self.unavailable(params):
            return reason
        if params.get("subset_hvg") and not params.get("hvg_methods"):
            return "'Keep only HVGs' needs at least one HVG method"
        try:
            n_top = _n_top_genes(params.get("n_top_genes"))
        except ValueError:
            n_top = 0
        if n_top is not None and n_top < 1:
            return "'N top genes' must be a positive integer or empty"
        dataset = self.parent.dataset
        layer = params.get("layer") or dataset.counts_layer
        if layer not in layer_keys(dataset.adata):
            if layer == dataset.counts_layer:
                return NEEDS_COUNTS
            return "Choose a 'Layer' with raw counts"
        group_by = params.get("group_by")
        if group_by is not None and group_by not in dataset.adata.obs:
            return f"No column {group_by!r} in the data"
        return None

    def tool(self, params: dict) -> str:
        method = NORMALIZATION_METHODS.get(params.get("normalization_method"))
        regress = params.get("regress_total_counts") or params.get("regress_n_genes")
        steps = {
            "highly_variable_genes": bool(params.get("hvg_methods")),
            "normalize_total": method == "library",
            "log1p": params.get("log1p"),
            "regress_out": regress,
            "scale": params.get("scale"),
        }
        pp = (
            "scanpy.pp"
            if resolve_backend("auto") == "scanpy"
            else "sclab (port of scanpy.pp)"
        )
        text = f"Python · {pp}: " + ", ".join(k for k, v in steps.items() if v)
        if method == "weighted":
            text += " · sclab.preprocess.normalize_weighted"
        return text

    def resolved_params(self, params: dict) -> dict:
        resolved = super().resolved_params(params)
        if resolved.get("layer") is None:
            resolved["layer"] = self.parent.dataset.counts_layer
        resolved["n_top_genes"] = _n_top_genes(resolved.get("n_top_genes"))
        if resolved.get("hvg_methods"):  # what runs here, for an exact replay
            resolved["hvg_methods"] = self._hvg_methods(resolved)
        return {**resolved, "backend": resolve_backend(params.get("backend", "auto"))}

    def replay_params(self, params: dict) -> dict:
        # entries without "scale" predate its False default (0.5.0.dev78)
        return {"scale": True, **replay_backend(params)}

    def to_code(self, params: dict) -> str:
        method = NORMALIZATION_METHODS[params["normalization_method"]]
        return call(
            "sclab.preprocess.preprocess",
            ADATA,
            counts_layer=params["layer"],
            group_by=params["group_by"],
            **(
                {k: params[k] for k in ("hvg_methods", "hvg_combine") if k in params}
                if params.get("hvg_methods")
                else {"compute_hvg": False}
            ),
            **({"n_top_genes": n} if (n := params.get("n_top_genes")) else {}),
            **({"subset_hvg": True} if params.get("subset_hvg") else {}),
            regress_total_counts=params["regress_total_counts"],
            regress_n_genes=params["regress_n_genes"],
            normalization_method=method,
            log1p=params["log1p"],
            scale=params.get("scale", True),
            **recorded_backend(params),
        )

    @staticmethod
    def inputs(params: dict, adata) -> list[dict]:
        return declare(**layer_slot(params.get("layer")), obs=[params.get("group_by")])

    @staticmethod
    def outputs(params: dict, adata) -> list[dict]:
        """Not results: X, the QC metrics recomputed, the HVG flags, the layer
        kept before scaling (named as ``sclab.preprocess.preprocess`` names
        X's steps), and the scanpy functions' ``uns`` params."""
        layer, group_by = params.get("layer") or "counts", params.get("group_by")
        method = NORMALIZATION_METHODS.get(params.get("normalization_method"))
        log1p, scale = params.get("log1p", True), params.get("scale")
        regress = params.get("regress_total_counts"), params.get("regress_n_genes")
        unscaled = layer + {"library": "_normt", "weighted": "_normw"}.get(method, "")
        unscaled += "_log1p" * bool(log1p) + "_regr" * any(regress)
        obs, var, uns = _qc.OBS[:3], list(_qc.VAR), ["log1p"] * bool(log1p)
        if regress[0] and log1p:
            obs.append("log1p_total_counts")
        if hvg := list(params.get("hvg_methods") or ()):
            var += ["highly_variable", *(f"highly_variable_{m}" for m in hvg)]
            if group_by is None:
                var += [c for m in hvg for c in HVG_STATS.get(m, ())]
                uns.append("hvg")
            elif group_by in adata.obs:
                values = adata.obs[group_by].dropna().unique()
                var += [f"highly_variable_{v}" for v in values]
        if scale and group_by is None:
            var += ["mean", "std"]
        layers = [unscaled] if scale else []
        return declare(X="X", obs=obs, var=var, layers=layers, uns=uns)

    def function(
        self,
        layer: str | None = None,
        group_by: str | None = None,
        hvg_methods: tuple[str, ...] = (),
        hvg_combine: str = "union",
        n_top_genes: str | int | None = None,
        subset_hvg: bool = False,
        regress_total_counts: bool = False,
        regress_n_genes: bool = False,
        normalization_method: str = "No normalization",
        log1p: bool = True,
        scale: bool = False,
        backend: str = "auto",
    ):
        dataset = self.parent.dataset
        adata = dataset.adata
        start_n_cells, start_n_genes = adata.shape

        self.output.clear_output(wait=True)
        with capture(self.output):  # the library's progress bar
            preprocess(
                adata,
                counts_layer=layer or dataset.counts_layer,
                group_by=group_by,
                compute_hvg=bool(hvg_methods),
                hvg_methods=tuple(hvg_methods),
                hvg_combine=hvg_combine,
                n_top_genes=_n_top_genes(n_top_genes),
                subset_hvg=subset_hvg,
                regress_total_counts=regress_total_counts,
                regress_n_genes=regress_n_genes,
                normalization_method=NORMALIZATION_METHODS[normalization_method],
                log1p=log1p,
                scale=scale,
                backend=backend,
            )

        self.broker.publish("dset_metadata_change", dataset.metadata)
        self.broker.publish("dset_data_dict_change", dataset.data_dict, "metadata")
        self.broker.publish("dset_anndata_layers_change", layer_keys(dataset.adata))
        self.broker.publish(
            "ctrl_value_change_request",
            data_key="metadata",
            selected_axes_1="n_genes_by_counts",
            selected_axes_2="total_counts",
        )
        self.broker.publish("dset_var_dataframe_change", dataset.adata.var)

        end_n_cells, end_n_genes = adata.shape
        if start_n_cells != end_n_cells:
            self.broker.publish("dset_total_rows_change", dataset.metadata)
        if start_n_genes != end_n_genes:
            self.broker.publish("dset_total_vars_change", adata.var)
