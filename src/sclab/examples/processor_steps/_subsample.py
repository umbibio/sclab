from sclab.dataset.processor import ProcessorCore, schema
from sclab.dataset.processor._codegen import ADATA, call
from sclab.dataset.processor.step import ProcessorStepBase
from sclab.dataset.processor.step._step import declare
from sclab.preprocess import subsample_obs


class SubsampleCells(ProcessorStepBase):
    """Keep a random subset of the cells.

    Runs :func:`sclab.preprocess.subsample_obs`: keeps "Number of cells"
    cells chosen at random, or, with "Stratify by", in proportion to the size
    of each group of that obs column. The same seed gives the same cells.
    Nothing is removed if the data has no more cells than that. Not part of
    the Standard workflow; run it before the pipeline to speed up a first look.
    """

    parent: ProcessorCore
    name: str = "subsample_cells"
    description: str = "Subsample Cells"
    title = "Subsample cells"
    params = [
        schema.Int("n", "Number of cells", 20000, min=1),
        schema.Choice("groupby", "Stratify by", schema.ObsColumns(), None),
        schema.Int("random_state", "Random seed", 0),
    ]

    def to_code(self, params: dict) -> str:
        return call(
            "sclab.preprocess.subsample_obs",
            ADATA,
            n=params["n"],
            groupby=params["groupby"],
            random_state=params["random_state"],
        )

    @staticmethod
    def inputs(params: dict, adata) -> list[dict]:
        return declare(obs=[params.get("groupby")])

    def function(self, n: int, groupby: str | None = None, random_state: int = 0):
        dataset = self.parent.dataset
        n_obs = dataset.adata.n_obs

        subsample_obs(dataset.adata, n, groupby=groupby, random_state=random_state)

        if dataset.adata.n_obs != n_obs:
            self.broker.publish("dset_total_rows_change", dataset.metadata)
            self.broker.publish("dset_metadata_change", dataset.metadata)
