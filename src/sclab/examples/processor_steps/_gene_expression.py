import pandas as pd

from sclab._io import LOAD_FIRST, _gene_major, _lazy_store
from sclab.dataset.processor import ProcessorCore, schema
from sclab.dataset.processor.step import ProcessorStepBase
from sclab.dataset.processor.step._step import declare, layer_slot
from sclab.utils import gene_values, layer_options, unscaled_layer

# plotly's sequential color scales: the names in plotly.colors.sequential (the
# same in plotly 5.10 to 7.1), listed here as the web app has no plotly; a test
# compares them with plotly's when it is installed
COLORSCALES = (
    "Aggrnyl", "Aggrnyl_r", "Agsunset", "Agsunset_r", "Blackbody", "Blackbody_r",
    "Bluered", "Bluered_r", "Blues", "Blues_r", "Blugrn", "Blugrn_r", "Bluyl",
    "Bluyl_r", "Brwnyl", "Brwnyl_r", "BuGn", "BuGn_r", "BuPu", "BuPu_r", "Burg",
    "Burg_r", "Burgyl", "Burgyl_r", "Cividis", "Cividis_r", "Darkmint",
    "Darkmint_r", "Electric", "Electric_r", "Emrld", "Emrld_r", "GnBu", "GnBu_r",
    "Greens", "Greens_r", "Greys", "Greys_r", "Hot", "Hot_r", "Inferno",
    "Inferno_r", "Jet", "Jet_r", "Magenta", "Magenta_r", "Magma", "Magma_r", "Mint",
    "Mint_r", "OrRd", "OrRd_r", "Oranges", "Oranges_r", "Oryel", "Oryel_r", "Peach",
    "Peach_r", "Pinkyl", "Pinkyl_r", "Plasma", "Plasma_r", "Plotly3", "Plotly3_r",
    "PuBu", "PuBuGn", "PuBuGn_r", "PuBu_r", "PuRd", "PuRd_r", "Purp", "Purp_r",
    "Purples", "Purples_r", "Purpor", "Purpor_r", "Rainbow", "Rainbow_r", "RdBu",
    "RdBu_r", "RdPu", "RdPu_r", "Redor", "Redor_r", "Reds", "Reds_r", "Sunset",
    "Sunset_r", "Sunsetdark", "Sunsetdark_r", "Teal", "Teal_r", "Tealgrn",
    "Tealgrn_r", "Turbo", "Turbo_r", "Viridis", "Viridis_r", "YlGn", "YlGnBu",
    "YlGnBu_r", "YlGn_r", "YlOrBr", "YlOrBr_r", "YlOrRd", "YlOrRd_r", "algae",
    "algae_r", "amp", "amp_r", "deep", "deep_r", "dense", "dense_r", "gray",
    "gray_r", "haline", "haline_r", "ice", "ice_r", "matter", "matter_r", "solar",
    "solar_r", "speed", "speed_r", "tempo", "tempo_r", "thermal", "thermal_r",
    "turbid", "turbid_r",
)  # fmt: skip


def _gene_options(step, params) -> tuple[str, ...]:
    """The genes, annotated (see ``GeneExpression._gene_options``); recomputed
    when the genes or the var columns change."""
    var = step.parent.dataset.adata.var
    key = (var.index, tuple(var.columns))
    cached = step.__dict__.get("_genes")
    if cached is None or cached[0][0] is not key[0] or cached[0][1] != key[1]:
        cached = step._genes = (key, step._gene_options(step.parent.dataset.adata))
    return cached[1]


class GeneExpression(ProcessorStepBase):
    """Interactive gene expression visualization step.

    Lets users search for a gene by name and immediately visualize its
    expression on the current plot. Expression can be shown on the 2D/3D
    scatter (colored by gene expression) or as a scatter plot against any
    numeric metadata column (e.g. pseudotime). The plot updates reactively
    whenever the gene, layer, axis, or color scale selection changes.

    The layer defaults to the log-normalized unscaled data once Preprocess
    ran, X before (see :func:`sclab.utils.unscaled_layer`); scaled ``adata.X``
    stays selectable.

    A view: a run changes no data and writes no code; the history records
    it. Without the dashboard there is nothing to plot: the values it plots
    are :func:`sclab.utils.gene_values` ``(adata, gene, layer)``.

    Runs before X is loaded (``sclab.io.read_adata(..., lazy=True)``) for X
    and the layers with a gene-major copy in the store (see
    :func:`sclab.io.write_web_zarr`); other layers wait for the load.
    """

    parent: ProcessorCore
    plot_only = True  # see Processor.data_hash
    name: str = "gene_expression"
    description: str = "Gene Expression"
    lazy_ok = True  # before X is loaded: the store's gene-major copies, see validate
    title = "Gene expression"

    run_button_description = "Plot expression"
    params = [
        schema.Text(
            "gene_input",
            "Gene",
            "",
            placeholder="Type gene name",
            options=_gene_options,
        ),
        schema.Choice(
            "layer",
            "Layer",
            lambda step, params: layer_options(step.parent.dataset.adata),
            lambda step, params: unscaled_layer(step.parent.dataset.adata),
        ),
        schema.Choice(
            "time_key",
            "Horizontal axis",
            lambda step, params: {
                "": None,
                **{c: c for c in step.parent.dataset._metadata.columns},
            },
            None,
        ),
        schema.Choice("colorscale", "Color scale", COLORSCALES, "Oryel"),
    ]

    @staticmethod
    def _gene_options(adata) -> tuple[str, ...]:
        gene_input_options = adata.var_names
        genes_df = adata.var
        info_cols = ["name", "symbol", "description"]
        for col in [
            c for c in genes_df.columns if any([s.lower() in c for s in info_cols])
        ]:
            new_info = genes_df[col].astype(str).where(genes_df[col].notna(), "")
            gene_input_options = gene_input_options + " - " + new_info

        return tuple(gene_input_options.to_list())

    def __init__(self, parent: ProcessorCore) -> None:
        super().__init__(parent=parent)
        if self._widgets:  # the plot follows the controls
            send_plot = self.guarded(self.send_plot)
            for control in self.variable_controls.values():
                control.observe(send_plot, names="value")

    def validate(self, params: dict) -> str | None:
        if not params.get("gene_input"):
            return "Choose a gene"
        if not params.get("layer"):
            return "Choose a layer"
        if (store := _lazy_store(self.parent.dataset.adata)) is not None:
            try:  # X not loaded: gene_values reads the layer's gene-major copy
                _gene_major(store, params["layer"])
            except KeyError:
                return f"{LOAD_FIRST}: the store has no gene-major copy of this layer"
        return None

    def to_code(self, params: dict) -> None:
        return None  # plot only: the data is unchanged

    @staticmethod
    def inputs(params: dict, adata) -> list[dict]:
        return declare(**layer_slot(params.get("layer")), obs=[params.get("time_key")])

    def function(self, *pargs, **kwargs):
        if self._widgets:  # headless: nothing to plot, see gene_values
            self.send_plot({})

    def send_plot(self, change: dict):
        import plotly.express as px

        adata = self.parent.dataset.adata
        metadata = self.parent.dataset.metadata

        gene_input: str = self.variable_controls["gene_input"].value
        layer: str = self.variable_controls["layer"].value
        time_key: str = self.variable_controls["time_key"].value
        colorscale: str = self.variable_controls["colorscale"].value

        if gene_input is None or gene_input == "":
            self.update_output("")
            return

        if layer is None or layer == "":
            self.update_output("")
            return

        gene_id = gene_input.split(" ")[0]
        E = gene_values(adata, gene_id, layer)

        self.update_output(f"Showing gene: {gene_id}")

        df = pd.DataFrame({gene_id: E}, index=adata.obs.index)
        # keep all cells: the plotter highlights (2D) or filters (1D/3D) the selection
        metadata = metadata.join(df)

        if time_key is None:
            gene = {"gene": gene_id, "layer": layer, "colorscale": colorscale}
            self.parent.plotter.state["gene"] = gene  # what pinned views restore
            self.broker.publish(
                "dplt_plot_figure_request",
                metadata=metadata,
                colorby=gene_id,
                color_continuous_scale=colorscale,
            )
            return

        fig = px.scatter(
            metadata,
            x=time_key,
            y=gene_id,
            color=gene_id,
            color_continuous_scale=colorscale,
            hover_name=metadata.index,
            title=f"Gene: {gene_id}, Layer: {self.variable_controls['layer'].label}",
        )
        self.broker.publish("dplt_plot_figure_request", figure=fig)
