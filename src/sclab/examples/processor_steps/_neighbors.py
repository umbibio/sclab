from sclab.dataset.processor import ProcessorCore, schema
from sclab.dataset.processor._codegen import ADATA, call
from sclab.dataset.processor.step import ProcessorStepBase
from sclab.dataset.processor.step._step import declare
from sclab.preprocess import neighbors
from sclab.preprocess._scanpy_port import (
    recorded_backend,
    replay_backend,
    resolve_backend,
)


def missing_neighbors(adata) -> str | None:
    """A step's :meth:`validate` reason if ``adata`` has no neighbor graph."""
    if "neighbors" not in adata.uns or "connectivities" not in adata.obsp:
        return "Run the Neighbors step first"
    return None


class Neighbors(ProcessorStepBase):
    """k-nearest-neighbor graph construction step.

    Runs :func:`sclab.preprocess.neighbors`: builds the cell neighborhood
    graph using a selected embedding (``use_rep``) and a specified range of
    dimensions. Supports standard k-NN (via :func:`scanpy.pp.neighbors`) and
    batch-aware BBKNN graph construction when ``group_by_batch`` is enabled
    and the dashboard has a ``batch_key``.

    The standard k-NN graph runs sclab's native port of
    :func:`scanpy.pp.neighbors` (``backend="auto"``; exact k-NN, umap-learn's
    connectivities), BBKNN sclab's native port of bbknn (exact k-NN per
    batch); a replay of a run recorded with scanpy (and bbknn) uses them. The
    history records which ran.
    """

    parent: ProcessorCore
    name: str = "neighbors"
    description: str = "Neighbors"
    background = True
    lazy_ok = True  # reads obsm only
    params = [
        schema.Choice(
            "use_rep",
            "Use representation",
            schema.ObsmKeys(),
            schema.ObsmKeys(prefer="X_pca"),
        ),
        schema.Int("n_neighbors", "N neighbors", 20),
        schema.IntRange(
            "dims",
            "Use dims",
            (1, 10),
            min=1,
            max=schema.ObsmWidth("use_rep", otherwise=30),
        ),
        schema.Choice("metric", "Metric", ("euclidean", "cosine"), "euclidean"),
        schema.Bool(
            "group_by_batch",
            "Group by batch",
            True,
            visible=schema.has_batch_key,
            omit_hidden=True,  # without a batch key, no BBKNN
        ),
    ]

    def _backend(self, params: dict) -> str:
        backend = params.get("backend", "auto")  # recorded: a replay
        if params.get("group_by_batch") and self.parent.batch_key:
            return resolve_backend(backend, "bbknn")
        return resolve_backend(backend)

    def replay_params(self, params: dict) -> dict:
        batch_key = params.get("batch_key", self.parent.batch_key)  # pre-0.5: none
        batch = params.get("group_by_batch") and batch_key
        return replay_backend(params, *["bbknn"] * bool(batch))

    def unavailable(self, params: dict) -> str | None:
        batch = params.get("group_by_batch") and params.get("batch_key")
        return self.scanpy_missing(params, *["bbknn"] * bool(batch))

    def validate(self, params: dict) -> str | None:
        adata = self.parent.dataset.adata
        if params.get("use_rep") not in adata.obsm:
            return "Choose a 'Use representation' (run PCA first)"
        return None

    def tool(self, params: dict) -> str:
        native = self._backend(params) == "native"
        if params.get("group_by_batch") and self.parent.batch_key:
            if native:
                return (
                    "Python · sclab (port of bbknn / "
                    "umap-learn fuzzy_simplicial_set)"
                )
            return "Python · bbknn (scanpy.external.pp.bbknn)"
        if not native:
            return "Python · scanpy.pp.neighbors"
        return (
            "Python · sclab (port of scanpy.pp.neighbors / "
            "umap-learn fuzzy_simplicial_set)"
        )

    def resolved_params(self, params: dict) -> dict:
        return {
            **super().resolved_params(params),
            "batch_key": self.parent.batch_key,
            "backend": self._backend(params),
        }

    def to_code(self, params: dict) -> str:
        return call(
            "sclab.preprocess.neighbors",
            ADATA,
            use_rep=params["use_rep"],
            dims=tuple(params["dims"]),
            n_neighbors=params["n_neighbors"],
            metric=params["metric"],
            batch_key=params["batch_key"] if params["group_by_batch"] else None,
            random_state=params["random_state"],
            **recorded_backend(params),
        )

    @staticmethod
    def inputs(params: dict, adata) -> list[dict]:
        batch = params.get("batch_key") if params.get("group_by_batch") else None
        return declare(obsm=params.get("use_rep"), obs=[batch])

    @staticmethod
    def outputs(params: dict, adata) -> list[dict]:
        location = {"obsp": ["connectivities", "distances"], "uns": "neighbors"}
        bbknn = params.get("group_by_batch") and params.get("batch_key")
        graph = "BBKNN graph" if bbknn else "Neighbor graph"
        k = params.get("n_neighbors")
        title = f"{graph} ({params.get('use_rep')}, {k} neighbors)"
        return [{"kind": "graph", "location": location, "title": title}]

    def function(
        self,
        n_neighbors: int = 20,
        use_rep: str = "X_pca",
        dims: tuple[int, int] = (1, 10),
        metric: str = "euclidean",
        group_by_batch: bool = False,
        random_state: int = 0,
        backend: str = "auto",
    ):
        yield from self.compute(
            neighbors,
            use_rep=use_rep,
            dims=dims,
            n_neighbors=n_neighbors,
            metric=metric,
            batch_key=self.parent.batch_key if group_by_batch else None,
            random_state=random_state,
            backend=backend,
        )

        self.broker.publish("dset_anndata_neighbors_change")
