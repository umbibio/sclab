from sclab._io import LOAD_FIRST, _lazy_store
from sclab.dataset.processor import ProcessorCore, schema
from sclab.dataset.processor._codegen import ADATA, call
from sclab.dataset.processor.step import ProcessorStepBase
from sclab.preprocess._scanpy_port import (
    recorded_backend,
    replay_backend,
    resolve_backend,
)
from sclab.tools.embedding import umap

from ._neighbors import missing_neighbors


class UMAP(ProcessorStepBase):
    """UMAP dimensionality reduction step.

    Runs :func:`sclab.tools.embedding.umap`: computes a 2D or 3D UMAP
    embedding using the precomputed neighbor graph and stores it in ``adata.obsm`` under the key ``X_{n_components}Dumap``
    (e.g. ``"X_2Dumap"``). Optionally zero-centers the embedding. The
    plotter is updated to display the new embedding.

    Runs sclab's native port of :func:`scanpy.tl.umap` (``backend="auto"``;
    a numpy port of umap-learn's layout; a replay of a run recorded with
    scanpy uses scanpy); the history records which ran.
    """

    parent: ProcessorCore
    name: str = "umap"
    description: str = "UMAP"
    background = True
    lazy_ok = True  # reads the neighbor graph only
    params = [
        schema.Int("n_components", "N components", 2),
        schema.Bool("zero_center", "Zero center", False),
    ]

    def validate(self, params: dict) -> str | None:
        adata = self.parent.dataset.adata
        if reason := missing_neighbors(adata):
            return reason
        # the layout also reads the graph's representation: X unless in obsm
        use_rep = adata.uns["neighbors"].get("params", {}).get("use_rep")
        if _lazy_store(adata) is not None and use_rep not in adata.obsm:
            return LOAD_FIRST
        return None

    def tool(self, params: dict) -> str:
        if resolve_backend("auto") == "scanpy":
            return "Python · scanpy.tl.umap"
        return "Python · sclab (port of umap-learn simplicial_set_embedding)"

    def resolved_params(self, params: dict) -> dict:
        return {**super().resolved_params(params), "backend": resolve_backend(params.get("backend", "auto"))}

    def replay_params(self, params: dict) -> dict:
        return replay_backend(params)

    def to_code(self, params: dict) -> str:
        return call(
            "sclab.tools.embedding.umap",
            ADATA,
            n_components=params["n_components"],
            zero_center=params["zero_center"],
            random_state=params["random_state"],
            **recorded_backend(params),
        )

    @staticmethod
    def outputs(params: dict, adata) -> list[dict]:
        n = params.get("n_components", 2)
        location = {"obsm": f"X_{n}Dumap"}
        return [{"kind": "embedding", "location": location, "title": f"UMAP ({n}D)"}]

    def function(
        self,
        n_components: int = 2,
        zero_center: bool = True,
        random_state: int = 0,
        backend: str = "auto",
    ):
        dataset = self.parent.dataset
        key = yield from self.compute(
            umap,
            n_components=n_components,
            zero_center=zero_center,
            random_state=random_state,
            backend=backend,
        )

        self.broker.publish("dset_data_dict_change", dataset.data_dict, key)
