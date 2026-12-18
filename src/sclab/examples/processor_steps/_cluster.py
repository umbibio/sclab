import functools

from sclab.dataset.processor import ProcessorCore, schema
from sclab.dataset.processor._codegen import ADATA, call
from sclab.dataset.processor.step import ProcessorStepBase
from sclab.dataset.processor.step._step import declare
from sclab.preprocess._scanpy_port import (
    recorded_backend,
    replay_backend,
    resolve_backend,
)
from sclab.tools.cluster import leiden
from sclab.tools.cluster._leiden import leiden_in_subprocess

from ._neighbors import missing_neighbors


class Cluster(ProcessorStepBase):
    """Leiden graph-based clustering step.

    Runs :func:`sclab.tools.cluster.leiden`: partitions cells into clusters
    using the Leiden algorithm (igraph) on the precomputed neighbor graph.
    The resulting cluster labels are stored in ``adata.obs["leiden"]`` and
    published to the plotter as a metadata change.

    Runs sclab's native port of :func:`scanpy.tl.leiden` (``backend="auto"``;
    the same igraph call and seeding, so the same labels; a replay of a run
    recorded with scanpy uses scanpy); the history records which ran. The
    clustering runs in the job's thread, or for large graphs in a subprocess
    (see :func:`sclab.tools.cluster._leiden.leiden_in_subprocess`): leiden
    holds the GIL, which would stall the dashboard.
    """

    parent: ProcessorCore
    name: str = "cluster"
    description: str = "Cluster"
    background = True
    lazy_ok = True  # reads the neighbor graph only
    params = [
        schema.Float("resolution", "Resolution", 1.0, min=0.1, max=10.0, step=0.1),
    ]

    def validate(self, params: dict) -> str | None:
        return missing_neighbors(self.parent.dataset.adata)

    def tool(self, params: dict) -> str:
        if resolve_backend("auto") == "scanpy":
            return "Python · scanpy.tl.leiden (igraph)"
        return "Python · sclab (port of scanpy.tl.leiden, igraph)"

    def resolved_params(self, params: dict) -> dict:
        return {**super().resolved_params(params), "backend": resolve_backend(params.get("backend", "auto"))}

    def replay_params(self, params: dict) -> dict:
        return replay_backend(params)

    def to_code(self, params: dict) -> str:
        return call(
            "sclab.tools.cluster.leiden",
            ADATA,
            resolution=params["resolution"],
            random_state=params["random_state"],
            **recorded_backend(params),
        )

    @staticmethod
    def inputs(params: dict, adata) -> list[dict]:
        return declare(obsp=["connectivities"], uns="neighbors")

    @staticmethod
    def outputs(params: dict, adata) -> list[dict]:
        title = f"Leiden clusters (resolution {params.get('resolution')})"
        location = {"obs": ["leiden"]}
        clusters = {"kind": "obs_columns", "location": location, "title": title}
        return [clusters, {"location": {"uns": "leiden"}}]  # its params

    def function(
        self, resolution: float = 1.0, random_state: int = 0, backend: str = "auto"
    ):
        dataset = self.parent.dataset
        yield from self.compute(
            functools.partial(leiden_in_subprocess, leiden),
            resolution=resolution,
            random_state=random_state,
            backend=backend,
        )

        self.broker.publish("dset_metadata_change", dataset.metadata, "leiden")
