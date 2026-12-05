import functools
import inspect
from contextlib import nullcontext

from sclab._compat import default_option, installable, missing
from sclab.dataset.processor import ProcessorCore, schema
from sclab.dataset.processor._codegen import ADATA, call
from sclab.dataset.processor.step import ProcessorStepBase
from sclab.tools.cluster._leiden import scanpy_leiden_in_subprocess
from sclab.tools.doublet_detection import (
    doubletdetection,
    scdblfinder,
    scrublet,
)
from sclab.tools.doublet_detection._doubletdetection import (
    doubletdetection_is_available,
)
from sclab.tools.doublet_detection._scdblfinder import (
    _pyscdblfinder_available,
    _r_available,
)
from sclab.tools.doublet_detection._scrublet import scrublet_is_available
from sclab.utils import layer_keys

from ._combine_doublets import CombineDoublets

# flavor -> (sclab.tools.doublet_detection function name, its extra kwargs)
FLAVORS = {
    "scDblFinder": ("scdblfinder", {}),  # its clusters: see DoubletDetection.clusters
    "doubletdetection": (
        "doubletdetection",
        dict(
            pseudocount=1,
            clustering_algorithm="leiden",
            # igraph flavor: orders of magnitude faster than the leidenalg default
            clustering_kwargs=dict(resolution=5.0, flavor="igraph", n_iterations=2),
        ),
    ),
    "scrublet": ("scrublet", {}),
}

# the Flavor dropdown, installed or not (default: _compat.default_option)
METHODS = ("doubletdetection", "scDblFinder", "scrublet")
# scDblFinder's backends, Python first: the default (as the library's "auto")
BACKENDS = (("Python", "python"), ("R", "r"))
# the packages (_compat.FEATURES) of each, for the default where none is installed
BACKEND_FEATURES = {"python": "scDblFinder-py", "r": "scDblFinder"}
METHOD_FEATURES = {
    "doubletdetection": ("doubletdetection",),
    "scDblFinder": tuple(BACKEND_FEATURES.values()),
    "scrublet": ("scrublet",),
}

# shown below the Run button, see ProcessorStepBase.tool
TOOLS = {
    "doubletdetection": "Python · doubletdetection.BoostClassifier",
    "scrublet": "Python · scrublet.Scrublet",
    ("scDblFinder", "r"): "R · scDblFinder::scDblFinder",
    ("scDblFinder", "python"): "Python · pyscdblfinder (scDblFinder port)",
}


def default_seed(flavor: str) -> int | None:
    """The flavor's library default ``random_state`` (None for unknown flavors)."""
    if flavor not in FLAVORS:
        return None
    import sclab.tools.doublet_detection as tools

    function = getattr(tools, FLAVORS[flavor][0])
    return inspect.signature(function).parameters["random_state"].default


class DoubletDetection(ProcessorStepBase):
    """Doublet detection step.

    Identifies putative doublet cells using one of the available flavors
    (scrublet, doubletdetection, scDblFinder). Scores and binary labels
    (``"singlet"`` / ``"doublet"``) are added to ``adata.obs`` under keys
    ``{flavor}_score`` and ``{flavor}_label``.

    All flavors require raw counts. By default the dataset's counts layer
    is used; tick "Override layer" to pick a different layer.

    scDblFinder runs in R (``backend="r"``) or in Python (pyscdblfinder,
    ``backend="python"``), chosen in its Backend dropdown; it defaults to the
    first installed, Python first (as the library's ``backend="auto"``; the
    generated code names the backend).

    The dropdowns list every flavor and backend, installed or not, defaulting
    to the first installed: one not installed gives the reason (and the
    packages to install) instead of running.

    doubletdetection: an Iterations control (``n_iters``, default 10, as in
    the library); its leiden clusterings run in a subprocess (see
    :func:`sclab.tools.cluster._leiden.scanpy_leiden_in_subprocess`), as
    leiden holds the GIL, which would stall the dashboard.

    scDblFinder uses the ``obs["leiden"]`` clusters when present (after the
    Cluster step) and otherwise its built-in fast clustering
    (``clusters_col=True``). The history records the choice as ``clusters``
    (``"leiden"`` or ``True``), so a replay and the generated code repeat it
    even if a leiden column appears later; entries without it mean ``"leiden"``.

    Below the Run button, a "Combine calls" area (the hidden step
    :class:`CombineDoublets`, "Combine Doublet Calls"): combine the calls of
    the methods that were run into ``doublet_label``, and drop the doublets.
    It combines after each successful run (not while a history replays,
    which has the combine entries), with the current rule and methods, the
    new method added.
    """

    parent: ProcessorCore
    name: str = "doublet_detection"
    description: str = "Doublet Detection"
    title = "Doublet detection"
    background = True  # but not scDblFinder in R: rpy2 runs on the main thread
    params = [
        schema.Choice(
            "flavor",
            "Flavor",
            METHODS,
            lambda step, params: default_option(
                METHODS,
                step.methods_available.__contains__,
                lambda m: any(installable(f) for f in METHOD_FEATURES[m]),
            ),
            unavailable=lambda step, params, flavor: step.unavailable(
                {**params, "flavor": flavor}
            ),
        ),
        schema.Choice(
            "backend",
            "Backend",
            BACKENDS,
            lambda step, params: default_option(
                BACKEND_FEATURES,
                step.scdblfinder_backends.__contains__,
                lambda b: installable(BACKEND_FEATURES[b]),
            ),
            visible=lambda step, params: params["flavor"] == "scDblFinder",
            unavailable=lambda step, params, backend: step.unavailable(
                {**params, "flavor": "scDblFinder", "backend": backend}
            ),
        ),
        schema.Int(
            "n_iters",
            "Iterations",
            10,
            min=1,
            max=1000,
            visible=lambda step, params: params["flavor"] == "doubletdetection",
        ),
        schema.Bool("override_layer", "Override layer", False),
        # the counts layer unless overridden
        schema.Choice(
            "layer",
            "Layer",
            schema.Layers(),
            schema.CountsLayer(),
            enabled=lambda step, params: params["override_layer"],
        ),
    ]

    def refresh_availability(self) -> None:
        """Re-check the packages, e.g. after installing some."""
        self._check_methods()

    def _check_methods(self) -> None:
        # checked once per dashboard: checking for R starts R, which is slow
        backends = {"python": _pyscdblfinder_available(), "r": _r_available()}
        self.scdblfinder_backends = [value for value, ok in backends.items() if ok]
        available = {
            "doubletdetection": doubletdetection_is_available(),
            "scDblFinder": bool(self.scdblfinder_backends),
            "scrublet": scrublet_is_available(),
        }
        self.methods_available = [m for m in METHODS if available[m]]

    def __init__(self, parent: ProcessorCore) -> None:
        self._check_methods()

        # its own step, for its history entries, but shown in this panel
        self.combine = CombineDoublets(parent)
        parent.add_step_object(self.combine)
        self.combine.refresh()
        super().__init__(parent)

    def make_controls(self):
        # the "Combine calls" area below Run, as PCA's Plot variance ratio button
        at = self.controls_list.index(self.status) + 1
        self.controls_list.insert(at, self.combine.controls)
        super().make_controls()

    def step_doublet_detection_ended_callback(self, status=None, **_):
        """After a successful run, combine: published before the run's render."""
        if status == "success" and self.parent._replaying is None:
            self.combine.run_after_detection()

    def _default_backend(self) -> str | None:
        """The default Backend: Python if installed, else R."""
        return next(iter(self.scdblfinder_backends), None)

    def clusters(self, clusters: str | bool | None = None) -> str | bool:
        """scDblFinder's ``clusters_col``: as given, else leiden if there, else True."""
        if clusters is not None:
            return clusters
        return "leiden" if "leiden" in self.parent.dataset.adata.obs else True

    def unavailable(self, params: dict) -> str | None:
        flavor, backend = params.get("flavor"), params.get("backend")
        if flavor == "scDblFinder":
            backends = self.scdblfinder_backends
            if backend in backends or (backend is None and backends):
                return None
            if backend == "python":
                return missing("scDblFinder-py")
            return missing("scDblFinder") or "Needs R with scDblFinder and scater"
        if flavor in ("scrublet", "doubletdetection"):
            return missing(flavor)
        return super().unavailable(params)

    def tool(self, params: dict) -> str:
        flavor = params.get("flavor")
        if flavor == "scDblFinder":
            backend = params.get("backend") or self._default_backend()
            return TOOLS.get((flavor, backend), "")
        return TOOLS.get(flavor, "")

    def validate(self, params: dict) -> str | None:
        if reason := self.unavailable(params):
            return reason
        layers = layer_keys(self.parent.dataset.adata)
        if params.get("override_layer"):
            if params.get("layer") not in layers:
                return "Choose a layer with raw counts"
        elif (counts_layer := self.parent.dataset.counts_layer) not in layers:
            return (
                f"No counts layer {counts_layer!r}: tick 'Override layer' to choose one"
            )
        return None

    def resolved_params(self, params: dict) -> dict:
        resolved = super().resolved_params(params)
        if not resolved.get("override_layer"):
            resolved["layer"] = self.parent.dataset.counts_layer
        if resolved.get("random_state") is None:  # recorded so the code shows it
            resolved["random_state"] = default_seed(resolved.get("flavor"))
        if resolved.get("flavor") == "scDblFinder":
            resolved["backend"] = resolved.get("backend") or self._default_backend()
            resolved["clusters"] = self.clusters(resolved.get("clusters"))
        else:  # only scDblFinder has backends and clusters
            resolved.pop("backend", None)
            resolved.pop("clusters", None)
        if resolved.get("flavor") != "doubletdetection":
            resolved.pop("n_iters", None)
        return resolved

    def to_code(self, params: dict) -> str:
        function, extra = FLAVORS[params["flavor"]]
        backend = params.get("backend")
        if backend == "python":  # explicit: backend="auto" would pick R where installed
            extra = {**extra, "backend": backend}
        if params["flavor"] == "scDblFinder":  # absent in older histories: leiden
            extra = {**extra, "clusters_col": params.get("clusters", "leiden")}
        if "n_iters" in params:  # absent in histories from before the control
            extra = {**extra, "n_iters": params["n_iters"]}
        return call(
            f"sclab.tools.doublet_detection.{function}",
            ADATA,
            layer=params["layer"],
            key_added=params["flavor"],
            **extra,
            random_state=params["random_state"],
        )

    @staticmethod
    def outputs(params: dict, adata) -> list[dict]:
        flavor = params.get("flavor")
        obs = [f"{flavor}_{k}" for k in ("label", "score", "cluster")]
        location = {"obs": obs}
        title = f"Doublet calls ({flavor})"
        return [{"kind": "obs_columns", "location": location, "title": title}]

    def function(
        self,
        flavor: str,
        override_layer: bool = False,
        layer: str | None = None,
        random_state: int | None = None,
        backend: str | None = None,
        n_iters: int = 10,
        clusters: str | bool | None = None,
    ):
        adata = self.parent.dataset.adata
        if not override_layer:
            layer = self.parent.dataset.counts_layer

        if flavor not in FLAVORS:
            raise ValueError(f"Unknown flavor: {flavor}")
        function, extra = FLAVORS[flavor]
        if function == "scdblfinder":  # explicit: "auto" would check for R again
            backend = backend or self._default_backend() or "python"
            clusters_col = self.clusters(clusters)
            extra = {**extra, "backend": backend, "clusters_col": clusters_col}
        if function == "doubletdetection":
            extra = {**extra, "n_iters": n_iters}
        if random_state is None:
            random_state = default_seed(flavor)
        functions = dict(
            scdblfinder=scdblfinder,
            doubletdetection=doubletdetection,
            scrublet=scrublet,
        )

        detect = functools.partial(
            functions[function],
            layer=layer,
            key_added=flavor,
            **extra,
            random_state=random_state,
        )

        def work(adata):
            leiden = function == "doubletdetection"
            with self.broker.jobs.output():
                with scanpy_leiden_in_subprocess() if leiden else nullcontext():
                    detect(adata=adata)

        self.broker.std_output.clear_output(wait=False)
        if function == "scdblfinder" and backend == "r":
            work(adata)
        else:
            yield from self.compute(work)

        self.broker.publish(
            "dset_metadata_change",
            self.parent.dataset.metadata,
            f"{flavor}_label",
        )
