from sclab.dataset.processor import ProcessorCore, schema
from sclab.dataset.processor._codegen import ADATA, call
from sclab.dataset.processor.step import ProcessorStepBase
from sclab.dataset.processor.step._step import NEEDS_COUNTS, declare, layer_slot
from sclab.utils import layer_keys

# the options of one method only (periodic_genes refuses the other's)
OPTIONS = ("n_harmonics", "alpha", "min_pct_power_below")
COSINOR_VAR = [
    "cosinor_intercept",
    "cosinor_amplitude",
    "cosinor_phase",
    "cosinor_peak_time",
    "cosinor_curve_peak_time",
    "cosinor_curve_peak_value",
    "cosinor_r_squared",
    "cosinor_pvalue",
    "cosinor_padj",
]


def _cosinor(step, params) -> bool:
    return params.get("method") == "cosinor"


def _periodogram(step, params) -> bool:
    return params.get("method") == "periodogram"


class PeriodicGenes(ProcessorStepBase):
    """Genes periodic along a periodic (pseudo)time.

    Runs :func:`sclab.tools.cellflow.periodic_genes` on the obs column
    ``time_key``: cells binned into ``n`` time bins (range and period from
    ``adata.uns[time_key]["t_range"]`` if set, else the data's), pseudobulked
    from the raw counts in ``layer``. ``method="cosinor"`` (harmonic
    regression, ``n_harmonics``, adjusted p-value cutoff ``alpha``) or
    ``"periodogram"`` (``min_pct_power_below``). Writes ``var["periodic"]``
    and the method's ``var`` / ``varm`` columns and records the parameters
    and bins in ``uns["periodic_genes"]``. A time whose
    ``adata.uns[time_key]["periodic"]`` is False is refused.
    """

    parent: ProcessorCore
    name: str = "periodic_genes"
    description: str = "Periodic Genes"

    params = [
        schema.Choice("time_key", "Time", schema.ObsColumns(include=("number",))),
        schema.Choice("method", "Method", ("cosinor", "periodogram"), "cosinor"),
        schema.Int("n", "Bins", 10, min=4, help="Number of time bins"),
        schema.Choice(
            "layer",
            "Layer",
            schema.Layers(exclude_log1p=True),
            schema.CountsLayer(),
        ),
        schema.Int(
            "n_harmonics", "Harmonics", 1, min=1, visible=_cosinor, omit_hidden=True
        ),
        schema.Float(
            "alpha",
            "Adjusted p cutoff",
            0.05,
            min=0.0,
            max=1.0,
            visible=_cosinor,
            omit_hidden=True,
        ),
        schema.Float(
            "min_pct_power_below",
            "Min. fraction of power",
            0.75,
            min=0.0,
            max=1.0,
            help="Fraction of the power below 1 / period",
            visible=_periodogram,
            omit_hidden=True,
        ),
    ]

    def validate(self, params: dict) -> str | None:
        dataset = self.parent.dataset
        layer = params.get("layer") or dataset.counts_layer
        if layer not in layer_keys(dataset.adata):
            if layer == dataset.counts_layer:
                return NEEDS_COUNTS
            return "Choose a 'Layer' with raw counts"
        time_key = params.get("time_key")
        if time_key is None:
            return "Choose a 'Time' column (a periodic pseudotime)"
        if time_key not in dataset.adata.obs:
            return f"No column {time_key!r} in the data"
        stored = dataset.adata.uns.get(time_key, {})
        if "periodic" in stored and not stored["periodic"]:
            return f"{time_key!r} is not periodic: choose a periodic time"
        return None

    def tool(self, params: dict) -> str:
        return "Python · sclab.tools.cellflow.periodic_genes"

    def resolved_params(self, params: dict) -> dict:
        resolved = super().resolved_params(params)
        if resolved.get("layer") is None:
            resolved["layer"] = self.parent.dataset.counts_layer
        return resolved

    def to_code(self, params: dict) -> str:
        kwargs = {k: params[k] for k in ("method", "n", "layer")}
        kwargs |= {k: params[k] for k in OPTIONS if params.get(k) is not None}
        return call(
            "sclab.tools.cellflow.periodic_genes", ADATA, params["time_key"], **kwargs
        )

    @staticmethod
    def inputs(params: dict, adata) -> list[dict]:
        return declare(obs=[params.get("time_key")], **layer_slot(params.get("layer")))

    @staticmethod
    def outputs(params: dict, adata) -> list[dict]:
        if params.get("method") == "periodogram":
            var, varm = ["periodic", "pct_power_below"], ["profile", "periodogram"]
        else:
            var = ["periodic", *COSINOR_VAR]
            varm = ["profile", "cosinor_fit", "harmonic_amplitudes"]
        genes = {"kind": "var_columns", "location": {"var": var}}
        return [
            {**genes, "title": "Periodic genes"},
            {"location": {"varm": varm, "uns": "periodic_genes"}},
        ]

    def function(
        self,
        time_key: str,
        method: str = "cosinor",
        n: int = 10,
        layer: str | None = None,
        n_harmonics: int | None = None,
        alpha: float | None = None,
        min_pct_power_below: float | None = None,
    ):
        from sclab.tools.cellflow import periodic_genes

        dataset = self.parent.dataset
        adata = dataset.adata
        options = dict(
            n_harmonics=n_harmonics,
            alpha=alpha,
            min_pct_power_below=min_pct_power_below,
        )
        periodic_genes(
            adata,
            time_key,
            method=method,
            n=n,
            layer=layer or dataset.counts_layer,
            **{k: v for k, v in options.items() if v is not None},
        )
        dropped = adata.uns["periodic_genes"]["bins"]["dropped"]
        message = f"{int(adata.var['periodic'].sum())} periodic genes"
        if dropped:
            message += f"; {len(dropped)} bin(s) with too few cells left out"
        self.update_output(message)
        self.broker.publish("dset_var_dataframe_change", adata.var)
