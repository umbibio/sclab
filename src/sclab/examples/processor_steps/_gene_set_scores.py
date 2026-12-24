from sclab import gene_sets
from sclab.dataset.processor import ProcessorCore, schema
from sclab.dataset.processor._codegen import ADATA, call
from sclab.dataset.processor.step import ProcessorStepBase
from sclab.dataset.processor.step._step import NEEDS_COUNTS, declare, layer_slot
from sclab.preprocess import gene_set_scores
from sclab.preprocess._gene_set_scores import MAP_KEY, UNS_KEY, score_columns
from sclab.utils import layer_keys


class GeneSetScores(ProcessorStepBase):
    """Per-cell percentage of counts in gene sets: a QC metric like
    ``pct_counts_mt``.

    Runs :func:`sclab.preprocess.gene_set_scores`. ``sets`` (a
    :class:`~sclab.dataset.processor.schema.Data` param: a list of
    :mod:`sclab.gene_sets` sets, set by the app or ``Session.run``) gives
    one obs column ``pct_counts_<safe id>`` each; ``reference`` (an id of
    ``registry``'s references) and ``registry`` add one per component genome
    and extra (e.g. % host vs % parasite). The columns are ordinary obs
    columns, so the QC filters can use them. The history records the params
    and ``columns``, the column -> id map (also in
    ``adata.uns["sclab"]["gene_set_scores"]``); the generated code calls
    ``sclab.preprocess.gene_set_scores``.
    """

    parent: ProcessorCore
    name: str = "gene_set_scores"
    description: str = "Gene Set Scores"
    title = "Gene set scores"

    params = [
        schema.Data(
            "sets",
            "Gene sets",
            help="Gene sets to score: [{'id', 'name', 'kind', 'genes', ...}]",
        ),
        schema.Choice(
            "layer",
            "Layer",
            schema.Layers(exclude_log1p=True),
            schema.CountsLayer(),
        ),
        schema.Data("reference", "Reference", help="A reference id, for % per genome"),
        schema.Data("registry", "Genome registry", help="The registry the id is in"),
    ]

    def validate(self, params: dict) -> str | None:
        dataset = self.parent.dataset
        layer = params.get("layer") or dataset.counts_layer
        if layer not in layer_keys(dataset.adata):
            if layer == dataset.counts_layer:
                return NEEDS_COUNTS
            return "Choose a 'Layer' with raw counts"
        if not params.get("sets") and params.get("reference") is None:
            return "Choose the gene sets to score"
        try:
            for s in params.get("sets") or ():
                gene_sets.validate(s)
        except ValueError as e:
            return str(e)
        return None

    def tool(self, params: dict) -> str:
        return "Python · sclab.preprocess.gene_set_scores"

    def resolved_params(self, params: dict) -> dict:
        resolved = super().resolved_params(params)
        if resolved.get("layer") is None:
            resolved["layer"] = self.parent.dataset.counts_layer
        resolved["sets"] = list(resolved.get("sets") or ())
        # the run adds "columns", the column -> id map it wrote
        self._recorded = resolved
        return resolved

    def to_code(self, params: dict) -> str:
        kwargs = {"layer": params["layer"]}
        if params.get("reference") is not None:
            kwargs.update(reference=params["reference"], registry=params["registry"])
        return call("sclab.preprocess.gene_set_scores", ADATA, params["sets"], **kwargs)

    @staticmethod
    def inputs(params: dict, adata) -> list[dict]:
        return declare(**layer_slot(params.get("layer")))

    @staticmethod
    def outputs(params: dict, adata) -> list[dict]:
        columns = params.get("columns")
        if columns is None:  # before a run: the sets' columns
            columns = score_columns(s.get("id", "") for s in params.get("sets") or ())
        out = [{"location": {"uns": f"{UNS_KEY}/{MAP_KEY}"}}]
        if columns:
            cells = {"kind": "obs_columns", "location": {"obs": list(columns)}}
            out.insert(0, {**cells, "title": "Gene set scores"})
        return out

    def function(
        self,
        sets: list | None = None,
        layer: str | None = None,
        reference=None,
        registry=None,
    ):
        dataset = self.parent.dataset
        columns = gene_set_scores(
            dataset.adata,
            sets or [],
            layer=layer or dataset.counts_layer,
            reference=reference,
            registry=registry,
        )
        getattr(self, "_recorded", {})["columns"] = columns
        self.update_output(f"Added {len(columns)} column(s): {', '.join(columns)}")
        self.broker.publish("dset_metadata_change", dataset.metadata)
