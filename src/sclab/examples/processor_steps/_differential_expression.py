from typing import Any

import pandas as pd

from sclab import tools
from sclab._compat import Missing, requirement
from sclab.dataset.processor import ProcessorCore, schema
from sclab.dataset.processor._codegen import ADATA, call
from sclab.dataset.processor.step import ProcessorStepBase
from sclab.dataset.processor.step._step import (
    NEEDS_COUNTS,
    NotRawReason,
    declare,
    layer_slot,
)
from sclab.preprocess._scanpy_port import (
    recorded_backend,
    replay_backend,
    resolve_backend,
)
from sclab.tools.differential_expression import (
    edgepython_is_available,
    pydeseq2_is_available,
    pylimma_is_available,
)
from sclab.tools.differential_expression._excel import (  # noqa: F401
    _sheet_name,
    excel_bytes,
)
from sclab.tools.differential_expression._differential_expression import (
    PSEUDOBULK_METHODS,
    SCANPY_METHODS,
    scaling_warning,
)
from sclab.utils import (
    layer_keys,
    layer_options,
    looks_like_raw_counts,
    unscaled_layer,
    x_label,
)

METHODS = (*SCANPY_METHODS, *PSEUDOBULK_METHODS)
# the dropdown shows these; the values (history, generated code) are the methods'
METHOD_LABELS = {
    "wilcoxon": "Wilcoxon",
    "t-test": "t-test",
    "logreg": "Logistic regression",
    "pseudobulk_limma": "Pseudobulk limma",
    "pseudobulk_edger": "Pseudobulk edgeR",
    "pseudobulk_deseq2": "Pseudobulk DESeq2",
}
# a method without a label (e.g. one a newer version adds) shows its value
METHOD_OPTIONS = tuple((METHOD_LABELS.get(m, m), m) for m in METHODS)
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def _unavailable(method: str) -> Missing | None:
    """Why ``method`` cannot run here (a missing optional package), or None."""
    for name, feature, available in (
        ("pseudobulk_limma", "pylimma", pylimma_is_available),
        ("pseudobulk_edger", "edgepython", edgepython_is_available),
        ("pseudobulk_deseq2", "pydeseq2", pydeseq2_is_available),
    ):
        if method == name and not available():
            return Missing.of(feature, f"{name} needs {requirement(feature)}")
    return None


def is_de_result(value) -> bool:
    """True for an ``adata.uns`` entry written by :func:`sclab.tools.de` (not
    by :mod:`sclab.tools.enrichment`, which stores its tables alike)."""
    return (
        isinstance(value, dict)
        and "params" in value
        and "table" in value
        and value["params"].get("method") not in ("ora", "gsea")
    )


def _groups(step, params) -> tuple:
    """The sorted values of the 'Group by' column; none before one is chosen."""
    obs = step.parent.dataset._metadata
    column = params.get("groupby")
    if column is None or column not in obs.columns:
        return ()
    # as obs[column].sort_values().unique(), sorting the unique values only
    unique = obs[column].unique()
    return tuple(pd.Series(unique, dtype=unique.dtype).sort_values())


def _references(step, params) -> tuple:
    return ("rest", *_groups(step, params)) if params.get("groupby") else ()


def _reference(step, params) -> str | None:
    """The default reference: "rest" once a 'Group by' is chosen; a reference
    chosen before is kept while the column still has it."""
    if not params.get("groupby"):
        return None
    reference = params.get("reference")
    return reference if reference in _groups(step, params) else "rest"


def _pseudobulk(step, params) -> bool:
    return params.get("method") in PSEUDOBULK_METHODS


def _overridden(step, params) -> bool:
    return bool(params.get("override_layer"))


def _override_label(step, params) -> str:
    auto = step._auto_layer(params.get("method"))
    label = x_label(step.parent.dataset.adata) if auto == "X" else auto
    return f"Override layer ({label})"


class DifferentialExpression(ProcessorStepBase):
    """Differential gene expression step, running :func:`sclab.tools.de`.

    Compares each condition group with a reference group (or the rest of
    the cells), optionally within each cell identity. Methods: the cell-level
    tests of :func:`scanpy.tl.rank_genes_groups` (``wilcoxon``, ``t-test``,
    ``logreg``) on the log-normalized unscaled data (``adata.X``, or the
    layer Preprocess kept before scaling it, see
    :func:`sclab.utils.unscaled_layer`),
    and the pseudobulk tests (``pseudobulk_limma``, ``pseudobulk_edger``,
    ``pseudobulk_deseq2``, with the ``de``, ``de-edger`` and ``de-deseq2`` extras) on the dataset's counts layer; tick "Override
    layer" to pick another layer. A cell-level test on scaled data runs
    with a warning below the Run button. The layer used is recorded
    in the history and the generated code. Results are stored in
    ``adata.uns`` and, in the dashboard, shown in a
    :class:`DifferentialExpressionResults` panel.

    The cell-level tests run sclab's native port of
    :func:`scanpy.tl.rank_genes_groups` (``backend="auto"``; the same
    results; a replay of a run recorded with scanpy uses scanpy); the history
    records which ran.
    """

    parent: ProcessorCore
    name: str = "differential_expression"
    description: str = "Differential Expression"
    title = "Differential expression"
    background = True
    params = [
        schema.Choice(
            "method",
            "Method",
            METHOD_OPTIONS,
            "wilcoxon",
            unavailable=lambda step, params, method: step.unavailable(
                {**params, "method": method}
            ),
        ),
        schema.Choice("groupby", "Group by", schema.ObsColumns(), None),
        schema.Choice("groups", "Conditions", _groups, (), multiple=True, rows=5),
        schema.Choice("reference", "Reference", _references, _reference),
        schema.Choice("cell_identity", "Cell identity", schema.ObsColumns(), None),
        schema.Choice(
            "sample_key",
            "Sample key",
            schema.ObsColumns(),
            None,
            visible=_pseudobulk,
        ),
        schema.Int(
            "replicas_per_group",
            "Replicas",
            3,
            min=1,
            max=100,
            visible=lambda step, p: _pseudobulk(step, p) and p["sample_key"] is None,
        ),
        schema.Bool("override_layer", _override_label, False),
        schema.Choice(
            "layer",
            "Layer",
            lambda step, params: layer_options(step.parent.dataset.adata),
            # the method's layer; overridden, the chosen one (kept as it changes)
            lambda step, params: step._layer(params),
            visible=_overridden,
            enabled=_overridden,
        ),
        schema.Text("name", "Name", ""),
    ]

    def __init__(self, parent: ProcessorCore) -> None:
        self._raw_checked: dict[str, tuple[Any, bool]] = {}
        results = None
        if getattr(parent, "widgets", True):  # the dashboard: its results panel
            from ._differential_expression_results import (
                DifferentialExpressionResults,
            )

            results = DifferentialExpressionResults(parent.dataset)
        super().__init__(parent, results=results)
        if layer := (getattr(self, "variable_controls", None) or {}).get("layer"):
            # a short label: the width goes to the options ("X (counts_..._scale)")
            layer.style.description_width = "50px"

    def _auto_layer(self, method: str | None) -> str:
        """The layer ``method`` uses unless overridden: the counts for the
        pseudobulk methods, else the log-normalized unscaled data."""
        if method in PSEUDOBULK_METHODS:
            return self.parent.dataset.counts_layer
        return unscaled_layer(self.parent.dataset.adata)

    def _layer(self, params: dict) -> str | None:
        if params.get("override_layer"):
            return params.get("layer")
        return self._auto_layer(params.get("method"))

    def _looks_raw(self, layer: str) -> bool:
        adata = self.parent.dataset.adata
        X = adata.X if layer == "X" else adata.layers[layer]
        checked = self._raw_checked.get(layer)
        if checked is None or checked[0] is not X:  # once per matrix: reads all values
            checked = self._raw_checked[layer] = (X, looks_like_raw_counts(X))
        return checked[1]

    def unavailable(self, params: dict) -> str | None:
        return _unavailable(params.get("method")) or super().unavailable(params)

    def warning(self, params: dict) -> str | None:
        adata = self.parent.dataset.adata
        return scaling_warning(adata, params.get("method"), self._layer(params))

    def validate(self, params: dict) -> str | None:
        adata = self.parent.dataset.adata
        groupby = params.get("groupby")
        if groupby is None:
            return "Choose a 'Group by' column with at least 2 groups"
        if groupby not in adata.obs:
            return f"No column {groupby!r} in the data"
        if adata.obs[groupby].nunique() < 2:
            return f"{groupby!r} has a single group: comparing needs at least 2"
        groups = params.get("groups")  # empty or "all": all
        if groups and groups != "all" and set(groups) <= {params.get("reference")}:
            return "Choose a group other than the reference"
        method = params.get("method")
        if (reason := self.unavailable(params)) is not None:
            return reason
        keys = ["cell_identity"] + ["sample_key"] * (method in PSEUDOBULK_METHODS)
        for key in keys:
            if (column := params.get(key)) is not None and column not in adata.obs:
                return f"No column {column!r} in the data"

        layer = self._layer(params)
        if layer is None and params.get("override_layer"):
            return "Choose a layer"
        if layer != "X" and layer not in layer_keys(adata):  # None: no counts layer
            if params.get("override_layer"):
                return f"No layer {layer!r} in the data"
            return f"{NEEDS_COUNTS}: tick 'Override layer' to choose one"
        what = "adata.X" if layer == "X" else f"Layer {layer!r}"
        if method in SCANPY_METHODS and self._looks_raw(layer):
            return (
                f"{what} looks like raw counts, but {method} needs log-normalized "
                "data: run the Preprocess step, or choose a pseudobulk method"
            )
        if method in PSEUDOBULK_METHODS and not self._looks_raw(layer):
            return NotRawReason(
                f"{what} does not look like raw counts, which {method} needs"
            )
        return None

    def tool(self, params: dict) -> str:
        method = params.get("method")
        if method in SCANPY_METHODS:
            if resolve_backend("auto") == "scanpy":
                return f"Python · scanpy.tl.rank_genes_groups ({method})"
            return f"Python · sclab (port of scanpy.tl.rank_genes_groups, {method})"
        return {
            "pseudobulk_limma": "Python · pylimma (limma-voom)",
            "pseudobulk_edger": "Python · edgepython (edgeR quasi-likelihood F-test)",
            "pseudobulk_deseq2": "Python · pydeseq2 (DESeq2 Wald test)",
        }.get(method, "")

    def _key_added(self, name: str | None) -> str:
        """``differential_expression[_{name}]``, numbered if already in uns."""
        key_added = "differential_expression"
        if name:
            key_added = f"{key_added}_{name}"

        uns: dict[str, Any] = self.parent.dataset.adata.uns
        if key_added in uns:
            related_names = list(filter(lambda x: x.startswith(key_added), uns.keys()))
            key_added = f"{key_added}_{len(related_names) + 1}"
        return key_added

    def resolved_params(self, params: dict) -> dict:
        resolved = super().resolved_params(params)
        resolved["layer"] = self._layer(resolved)
        resolved["key_added"] = self._key_added(resolved.get("name"))
        if resolved.get("method") in SCANPY_METHODS:
            resolved["backend"] = resolve_backend(resolved.get("backend", "auto"))
        return resolved

    def replay_params(self, params: dict) -> dict:
        if params.get("method") in SCANPY_METHODS:
            return replay_backend(params)
        return params

    @staticmethod
    def _de_kwargs(params: dict) -> dict:
        """The keyword arguments of :func:`sclab.tools.de` for recorded ``params``."""
        groups, reference = params.get("groups"), params.get("reference")
        kwargs = dict(
            method=params["method"],
            condition_group=list(groups) if groups and groups != "all" else None,
            reference_group=None if reference in (None, "", "rest") else reference,
            cell_identity_key=params.get("cell_identity"),
            layer=params["layer"],
        )
        if params["method"] in PSEUDOBULK_METHODS:
            kwargs["sample_key"] = params.get("sample_key")
            if kwargs["sample_key"] is None:
                kwargs["replicas_per_group"] = params["replicas_per_group"]
            if "edger_preprocessing" in params:
                kwargs["edger_preprocessing"] = params["edger_preprocessing"]
        kwargs["random_state"] = params.get("random_state", 0)  # absent: older history
        if params["method"] in SCANPY_METHODS:
            kwargs.update(recorded_backend(params))
        kwargs["key_added"] = params["key_added"]
        return kwargs

    def to_code(self, params: dict) -> str:
        return call(
            "sclab.tools.de", ADATA, params["groupby"], **self._de_kwargs(params)
        )

    @staticmethod
    def inputs(params: dict, adata) -> list[dict]:
        pseudobulk = params.get("method") in PSEUDOBULK_METHODS
        columns = ["groupby", "cell_identity", *["sample_key"] * pseudobulk]
        obs = [params.get(c) for c in columns]
        return declare(**layer_slot(params.get("layer")), obs=obs)

    @staticmethod
    def outputs(params: dict, adata) -> list[dict]:
        key = params.get("key_added")
        if not key:
            return []
        entry = adata.uns.get(key)  # before the run: none yet
        table = entry.get("table") if isinstance(entry, dict) else None
        title = "Differential expression"
        if "contrast" in getattr(table, "columns", ()):
            title += ": " + ", ".join(map(str, table["contrast"].unique()))
        location = {"uns": key, "table": "table"}
        return [{"kind": "table", "location": location, "title": title}]

    def function(self, random_state: int = 0, **params):
        resolved = self.resolved_params({**params, "random_state": random_state})
        kwargs = self._de_kwargs(resolved)
        yield from self.compute(tools.de, resolved["groupby"], **kwargs)
        if self._widgets:
            self.results.sync_results_list(focus_result=kwargs["key_added"])
