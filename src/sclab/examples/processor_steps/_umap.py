from sclab._io import LOAD_FIRST, _lazy_store
from sclab.dataset.processor import ProcessorCore, schema
from sclab.dataset.processor._codegen import ADATA, call
from sclab.dataset.processor.step import ProcessorStepBase
from sclab.dataset.processor.step._step import declare
from sclab.preprocess._scanpy_port import (
    recorded_backend,
    replay_backend,
    resolve_backend,
)
from sclab.tools.embedding import umap

from ._neighbors import missing_neighbors

# what runs recorded before these params were (0.5.0.dev77 and earlier) ran with
UNRECORDED = {"min_dist": 0.5, "spread": 1.0, "init": "spectral", "n_epochs": None}
INITS = [("Spectral", "spectral"), ("Random", "random"), ("PCA", "pca")]
# all (label, value) pairs: a Dropdown takes no mix of pairs and plain values
EPOCHS = [("Auto", None), *((str(n), n) for n in (100, 200, 500, 1000))]


class UMAP(ProcessorStepBase):
    """UMAP dimensionality reduction step.

    Runs :func:`sclab.tools.embedding.umap`: computes a 2D or 3D UMAP
    embedding using the precomputed neighbor graph and stores it in ``adata.obsm`` under the key ``X_{n_components}Dumap``
    (e.g. ``"X_2Dumap"``). The plotter is updated to display the new
    embedding. ``zero_center`` is accepted (and recorded) but not shown.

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
        schema.Float(
            "min_dist",
            "Min. distance",
            0.5,
            min=0.0,
            help="How tightly points pack: smaller, tighter clusters",
        ),
        schema.Float(
            "spread",
            "Spread",
            1.0,
            min=0.0,
            help="Scale of the embedded points, with Min. distance",
        ),
        schema.Choice("init", "Initialization", INITS, "spectral"),
        schema.Choice(
            "n_epochs",
            "Epochs",
            EPOCHS,
            None,
            help="Auto: 500 up to 10,000 cells, else 200",
        ),
        schema.Int("random_state", "Random seed", 0),
        # hidden, still accepted and recorded: old histories replay the same
        schema.Bool("zero_center", "Zero center", False, visible=lambda *_: False),
    ]

    def validate(self, params: dict) -> str | None:
        adata = self.parent.dataset.adata
        if reason := missing_neighbors(adata):
            return reason
        # the layout also reads the graph's representation: X unless in obsm
        use_rep = adata.uns["neighbors"].get("params", {}).get("use_rep")
        if _lazy_store(adata) is not None and use_rep not in adata.obsm:
            return LOAD_FIRST
        if params.get("spread", 1.0) <= 0:
            return "Spread must be positive"
        return None

    def tool(self, params: dict) -> str:
        if resolve_backend("auto") == "scanpy":
            return "Python · scanpy.tl.umap"
        return "Python · sclab (port of umap-learn simplicial_set_embedding)"

    def resolved_params(self, params: dict) -> dict:
        return {**super().resolved_params(params), "backend": resolve_backend(params.get("backend", "auto"))}

    def replay_params(self, params: dict) -> dict:
        return {**UNRECORDED, **replay_backend(params)}

    def to_code(self, params: dict) -> str:
        params = {**UNRECORDED, **params}
        return call(
            "sclab.tools.embedding.umap",
            ADATA,
            n_components=params["n_components"],
            min_dist=params["min_dist"],
            spread=params["spread"],
            init=params["init"],
            n_epochs=params["n_epochs"],
            zero_center=params["zero_center"],
            random_state=params["random_state"],
            **recorded_backend(params),
        )

    @staticmethod
    def inputs(params: dict, adata) -> list[dict]:
        return declare(obsp=["connectivities"], uns="neighbors")

    @staticmethod
    def outputs(params: dict, adata) -> list[dict]:
        n = params.get("n_components") or 2
        location = {"obsm": f"X_{n}Dumap"}
        embedding = {"kind": "embedding", "location": location, "title": f"UMAP ({n}D)"}
        return [embedding, {"location": {"uns": "umap"}}]  # the layout's params

    def function(
        self,
        n_components: int = 2,
        min_dist: float = 0.5,
        spread: float = 1.0,
        init: str = "spectral",
        n_epochs: int | None = None,
        zero_center: bool = True,
        random_state: int = 0,
        backend: str = "auto",
    ):
        dataset = self.parent.dataset
        key = yield from self.compute(
            umap,
            n_components=n_components,
            min_dist=min_dist,
            spread=spread,
            init=init,
            n_epochs=n_epochs,
            zero_center=zero_center,
            random_state=random_state,
            backend=backend,
        )

        self.broker.publish("dset_data_dict_change", dataset.data_dict, key)
