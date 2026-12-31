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
UNRECORDED = {
    "min_dist": 0.5,
    "spread": 1.0,
    "init": "spectral",
    "n_epochs": None,
    "keep_alt_presets": False,
}
# preset: (min_dist, spread); "custom" takes the Min. distance and Spread fields
PRESETS = {
    "tightest": (0.05, 1.0),
    "tight": (0.2, 1.0),
    "default": (0.5, 1.0),
    "loose": (0.8, 1.0),
    "loosest": (1.0, 1.0),
}
PRESET_OPTIONS = [(name.capitalize(), name) for name in (*PRESETS, "custom")]
INITS = [("Spectral", "spectral"), ("Random", "random"), ("PCA", "pca")]
# all (label, value) pairs: a Dropdown takes no mix of pairs and plain values
EPOCHS = [("Auto", None), *((str(n), n) for n in (100, 200, 500, 1000))]


def _selected(preset) -> list:
    """The presets chosen: names, or a replay's recorded ``{name, min_dist,
    spread}``; one given as itself (a str or dict) is a list of one."""
    return [preset] if isinstance(preset, str | dict) else list(preset or ())


def _runs(params: dict, replaying: bool = False) -> list[dict]:
    """One ``{name, min_dist, spread, key}`` per UMAP a run with ``params``
    computes, in the order chosen. A preset whose values are not the table's is
    named "custom", except ``replaying``: the recorded names stay."""
    n = params.get("n_components") or 2
    keep = params.get("keep_alt_presets", False)
    runs = []
    for p in _selected(params.get("preset", "default")):
        if isinstance(p, dict):  # a replay: the recorded values win over the table
            name, min_dist, spread = p["name"], p["min_dist"], p["spread"]
        elif keep and p in PRESETS:
            name, (min_dist, spread) = p, PRESETS[p]
        else:  # the fields, which the panel (and run) fill from the preset
            name = p
            min_dist, spread = params.get("min_dist", 0.5), params.get("spread", 1.0)
        if not replaying and name in PRESETS and (min_dist, spread) != PRESETS[name]:
            name = "custom"
        alt = keep and name != "default"
        key = f"X_{n}Dumap_{name}" if alt else f"X_{n}Dumap"
        runs.append({"name": name, "min_dist": min_dist, "spread": spread, "key": key})
    return runs


def _custom(step, params) -> bool:
    return "custom" in _selected(params.get("preset"))


def _preset_value(i: int, field: str) -> schema.Source:
    """The Min. distance (``i`` 0) or Spread (1) of the first named preset chosen."""

    def value(step, params):
        named = [p for p in _selected(params.get("preset")) if p in PRESETS]
        if not named:  # custom only: keep what the field shows
            return params.get(field, PRESETS["default"][i])
        return PRESETS[named[0]][i]

    return schema.Source(value, f"preset {field}")


def _default_last(runs: list[dict]) -> list[dict]:
    """``runs``, the default's last: ``uns["umap"]`` then holds its layout params."""
    return sorted(runs, key=lambda r: r["name"] == "default")


def _umaps(adata, runs: list[dict], **kwargs) -> None:
    """:func:`umap` once per run, each stored at its key."""
    for r in runs:
        umap(
            adata,
            min_dist=r["min_dist"],
            spread=r["spread"],
            key_added=r["key"],
            **kwargs,
        )


class UMAP(ProcessorStepBase):
    """UMAP dimensionality reduction step.

    Runs :func:`sclab.tools.embedding.umap`: computes a 2D or 3D UMAP
    embedding using the precomputed neighbor graph and stores it in ``adata.obsm`` under the key ``X_{n_components}Dumap``
    (e.g. ``"X_2Dumap"``). The plotter is updated to display the new
    embedding. ``zero_center`` is accepted (and recorded) but not shown.

    ``preset`` (see ``PRESETS``) sets Min. distance and Spread; "custom" takes
    the fields. With ``keep_alt_presets``, one run computes each preset
    chosen: "default" at ``X_{n}Dumap``, the others at
    ``X_{n}Dumap_<preset>`` (e.g. ``"X_2Dumap_tight"``), recorded as
    ``presets``: ``[{name, min_dist, spread, key}]``. A replay runs the
    recorded values, whatever the presets mean then. A run that is not a
    replay records a preset given other values as "custom" (at most one such
    entry: they share a key).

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
        # a multiple choice: one preset unless keep_alt_presets (validate)
        schema.Choice(
            "preset",
            "Preset",
            PRESET_OPTIONS,
            ("default",),
            multiple=True,
            help="Sets Min. distance and Spread; Custom: the fields. Several "
            "(Ctrl/Shift-click) with Keep alt-preset UMAPs",
        ),
        schema.Bool(
            "keep_alt_presets",
            "Keep alt-preset UMAPs",
            False,
            help="Compute each preset chosen: Default as usual, the others "
            "as X_<n>Dumap_<preset>",
        ),
        schema.Float(
            "min_dist",
            "Min. distance",
            _preset_value(0, "min_dist"),
            min=0.0,
            help="How tightly points pack: smaller, tighter clusters",
            enabled=_custom,
        ),
        schema.Float(
            "spread",
            "Spread",
            _preset_value(1, "spread"),
            min=0.0,
            help="Scale of the embedded points, with Min. distance",
            enabled=_custom,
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
        chosen = _selected(params.get("preset", "default"))
        if not chosen:
            return "Choose a preset"
        if len(chosen) > 1 and not params.get("keep_alt_presets"):
            return "Choose one preset, or turn on Keep alt-preset UMAPs"
        names = [p for p in chosen if not isinstance(p, dict)]
        if unknown := [p for p in names if p not in (*PRESETS, "custom")]:
            return f"Unknown preset {unknown[0]!r}"
        runs = self._runs(params)
        if any(r["spread"] <= 0 for r in runs):
            return "Spread must be positive"
        if sum(r["name"] == "custom" for r in runs) > 1:
            return (
                "Several entries are Custom (chosen, or their values are not their "
                "preset's) and would share one key: keep only one"
            )
        return None

    def _runs(self, params: dict) -> list[dict]:
        return _runs(params, replaying=bool(self.parent._replaying))

    def tool(self, params: dict) -> str:
        if resolve_backend("auto") == "scanpy":
            return "Python · scanpy.tl.umap"
        return "Python · sclab (port of umap-learn simplicial_set_embedding)"

    def run(self, **extra_params):
        # a caller's named preset sets the fields not given, as in the panel
        chosen = _selected(extra_params.get("preset"))
        if len(chosen) == 1 and isinstance(chosen[0], str) and chosen[0] in PRESETS:
            fields = dict(zip(("min_dist", "spread"), PRESETS[chosen[0]]))
            extra_params = {**fields, **extra_params}
        super().run(**extra_params)

    def resolved_params(self, params: dict) -> dict:
        resolved = {**super().resolved_params(params), "backend": resolve_backend(params.get("backend", "auto"))}
        runs = self._runs(resolved)
        names = [r["name"] for r in runs]
        if resolved.get("keep_alt_presets"):
            resolved.update(preset=names, presets=runs)
        else:
            resolved["preset"] = names[0] if len(names) == 1 else names
        return resolved

    def replay_params(self, params: dict) -> dict:
        params = {**UNRECORDED, **replay_backend(params)}
        if "preset" not in params:  # recorded before presets: name what ran
            ran = (params["min_dist"], params["spread"])
            names = [name for name, values in PRESETS.items() if values == ran]
            params["preset"] = names[0] if names else "custom"
        elif params["keep_alt_presets"] and "presets" in params:
            params["preset"] = params["presets"]  # recorded values, not the table
        return params

    def to_code(self, params: dict) -> str:
        params = {**UNRECORDED, **params}
        kwargs = dict(
            init=params["init"],
            n_epochs=params["n_epochs"],
            zero_center=params["zero_center"],
            random_state=params["random_state"],
            **recorded_backend(params),
        )
        if not params["keep_alt_presets"]:
            return call(
                "sclab.tools.embedding.umap",
                ADATA,
                n_components=params["n_components"],
                min_dist=params["min_dist"],
                spread=params["spread"],
                **kwargs,
            )
        runs = params.get("presets") or _runs(params)
        return "\n".join(
            call(
                "sclab.tools.embedding.umap",
                ADATA,
                n_components=params["n_components"],
                min_dist=r["min_dist"],
                spread=r["spread"],
                **kwargs,
                **({} if r["name"] == "default" else {"key_added": r["key"]}),
            )
            for r in _default_last(runs)
        )

    @staticmethod
    def inputs(params: dict, adata) -> list[dict]:
        return declare(obsp=["connectivities"], uns="neighbors")

    @staticmethod
    def outputs(params: dict, adata) -> list[dict]:
        n = params.get("n_components") or 2
        runs = params.get("presets") or [{"name": "default", "key": f"X_{n}Dumap"}]
        embeddings = [
            {
                "kind": "embedding",
                "location": {"obsm": r["key"]},
                "title": f"UMAP ({n}D)" + ("" if r["key"] == f"X_{n}Dumap" else f" · {r['name']}"),
            }
            for r in runs
        ]
        return [*embeddings, {"location": {"uns": "umap"}}]  # the layout's params

    def function(
        self,
        n_components: int = 2,
        preset: str | list = "default",
        keep_alt_presets: bool = False,
        min_dist: float = 0.5,
        spread: float = 1.0,
        init: str = "spectral",
        n_epochs: int | None = None,
        zero_center: bool = True,
        random_state: int = 0,
        backend: str = "auto",
    ):
        dataset = self.parent.dataset
        runs = self._runs(
            dict(
                n_components=n_components,
                preset=preset,
                keep_alt_presets=keep_alt_presets,
                min_dist=min_dist,
                spread=spread,
            )
        )
        runs = _default_last(runs)
        yield from self.compute(
            _umaps,
            runs,
            n_components=n_components,
            init=init,
            n_epochs=n_epochs,
            zero_center=zero_center,
            random_state=random_state,
            backend=backend,
        )

        # the plot shows X_{n}Dumap if computed, else the last alt preset
        self.broker.publish("dset_data_dict_change", dataset.data_dict, runs[-1]["key"])
