from typing import Literal

from pandas.api.types import is_numeric_dtype

from sclab.dataset.processor import ProcessorCore, schema
from sclab.dataset.processor._codegen import ADATA, call
from sclab.dataset.processor.step import ProcessorStepBase
from sclab.dataset.processor.step._step import declare
from sclab.event._jobs import capture
from sclab.examples.processor_steps._neighbors import missing_neighbors


def _numeric(step, params: dict) -> bool:
    """The chosen column is numeric: Periodic is shown."""
    obs = step.parent.dataset._metadata
    column = params.get("column")
    return column in obs.columns and is_numeric_dtype(obs[column])


class TransferMetadata(ProcessorStepBase):
    """Metadata transfer step using the k-nearest-neighbor graph.

    Propagates a metadata column from a labeled source group to all other
    cells using neighbor-weighted interpolation. Supports numeric,
    categorical, and boolean columns. For periodic numeric values (e.g.
    pseudotime on a circular trajectory), a periodic aggregation mode is
    available that accounts for border conditions.

    Results are stored in ``adata.obs`` as a new ``transferred_{column}``
    column (and an associated error/proportion column).

    Requires a precomputed neighbor graph (run the Neighbors step first).
    """

    parent: ProcessorCore
    name: str = "transfer_metadata"
    description: str = "Transfer Metadata"
    lazy_ok = True  # reads obs and the neighbor graph only
    title = "Transfer metadata"

    run_button_description = "Transfer metadata"
    params = [
        schema.Choice(
            "group_key", "Group by", schema.ObsColumns(include=("category",))
        ),
        schema.Choice("source_group", "Source group", schema.ObsValues("group_key")),
        schema.Choice(
            "column",
            "Column",
            schema.ObsColumns(include=("category", "bool", "number")),
        ),
        schema.Bool("periodic", "Periodic", False, visible=_numeric),
        schema.Float(
            "vmin",
            "Vmin",
            0.0,
            visible=lambda step, p: _numeric(step, p) and p["periodic"],
        ),
        schema.Float(
            "vmax",
            "Vmax",
            1.0,
            visible=lambda step, p: _numeric(step, p) and p["periodic"],
        ),
        schema.Int("min_neighs", "Min neighbors", 5, min=3, max=100),
        schema.Choice(
            "weight_by",
            "Weight by",
            ("connectivity", "distance", "constant"),
            "connectivity",
        ),
    ]

    def validate(self, params: dict) -> str | None:
        for key, label in [
            ("group_key", "Group by"),
            ("source_group", "Source group"),
            ("column", "Column"),
        ]:
            if params.get(key) in (None, ""):
                return f"Choose a '{label}'"
        return missing_neighbors(self.parent.dataset.adata)

    def tool(self, params: dict) -> str:
        return "Python · sclab.preprocess.transfer_metadata"

    def to_code(self, params: dict) -> str:
        return call(
            "sclab.preprocess.transfer_metadata",
            ADATA,
            group_key=params["group_key"],
            source_group=params["source_group"],
            column=params["column"],
            periodic=params["periodic"],
            vmin=params["vmin"],
            vmax=params["vmax"],
            min_neighs=params["min_neighs"],
            weight_by=params["weight_by"],
        )

    @staticmethod
    def inputs(params: dict, adata) -> list[dict]:
        obs = [params.get("group_key"), params.get("column")]
        return declare(obs=obs, obsp=["connectivities", "distances"])

    @staticmethod
    def outputs(params: dict, adata) -> list[dict]:
        if not params.get("column"):
            return []
        new = f"transferred_{params.get('column')}"
        location = {"obs": [new, f"{new}_error", f"{new}_proportion"]}
        source = params.get("source_group")
        title = f"Transferred {params.get('column')} (from {source})"
        return [{"kind": "obs_columns", "location": location, "title": title}]

    def function(
        self,
        group_key: str,
        source_group: str,
        column: str,
        periodic: bool = False,
        vmin: float = 0,
        vmax: float = 1,
        min_neighs: int = 5,
        weight_by: Literal["connectivity", "distance", "constant"] = "connectivity",
        **kwargs,
    ):
        from ...preprocess._transfer_metadata import transfer_metadata

        self.output.clear_output(wait=True)
        with capture(self.output):
            transfer_metadata(
                self.parent.dataset.adata,
                group_key=group_key,
                source_group=source_group,
                column=column,
                periodic=periodic,
                vmin=vmin,
                vmax=vmax,
                min_neighs=min_neighs,
                weight_by=weight_by,
            )

        new_column = f"transferred_{column}"

        self.broker.publish(
            "dset_metadata_change", self.parent.dataset.metadata, new_column
        )
