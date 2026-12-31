import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from sclab._compat import missing
from sclab._io import suffix_of
from sclab.dataset.processor import ProcessorCore, schema
from sclab.dataset.processor._codegen import ADATA, Name, call
from sclab.dataset.processor.step import ProcessorStepBase
from sclab.dataset.processor.step._step import (
    GENE_KEY,
    _MATCH_COUNTS,
    _gene_key_param,
    _gene_match,
    _several_note,
    declare,
    layer_slot,
)
from sclab.gene_sets import _ids
from sclab.utils import (
    layer_keys,
    layer_options,
    layer_scaled,
    looks_like_raw_counts,
    unscaled_layer,
)

FORMATS = (
    ("auto", "auto"),
    ("long table", "long"),
    ("positive/negative sheet", "sheet"),
    ("scType DB (xlsx)", "sctype_db"),
    ("GMT", "gmt"),
)
# the column params, by read_markers' long-table and sheet formats
COLUMN_PARAMS = ("gene_col", "celltype_col", "weight_col")
NEEDS_LOG = "Needs log-normalized data (run Preprocess)"


def neighbors_keys(adata) -> list[str]:
    """The ``uns`` keys of the neighbor graphs stored in ``adata`` (as
    ``sc.pp.neighbors(key_added=...)`` stores them)."""
    keys = []
    for key, value in adata.uns.items():
        if not isinstance(value, Mapping) or "n_neighbors" not in value.get(
            "params", {}
        ):
            continue
        obsp = (
            value.get("distances_key", "distances"),
            value.get("connectivities_key", "connectivities"),
        )
        if all(k in adata.obsp for k in obsp):
            keys.append(key)
    return keys


def _file_info(step, params) -> dict | None:
    """The markers file as :func:`describe_markers` sees it (format only), or
    None if there is none or it cannot be read (validate says why)."""
    from sclab.tools.labeling.sctype import describe_markers

    path = params.get("markers_path")
    try:
        return describe_markers(path, params.get("markers_format") or "auto")
    except (OSError, ImportError, ValueError, TypeError):
        return None


def _format(step, params) -> str | None:
    info = _file_info(step, params)
    return None if info is None else info["format"]


def _is_db(step, params) -> bool:
    return _format(step, params) == "sctype_db"


def _has_columns(step, params) -> bool:
    return _format(step, params) in ("long", "sheet")


def _tissues(step, params) -> dict:
    info = _file_info(step, params)
    return {"": None, **{t: t for t in (info or {}).get("tissues") or ()}}


def _default_tissue(step, params) -> str | None:
    tissues = [t for t in _tissues(step, params).values() if t is not None]
    return tissues[0] if len(tissues) == 1 else None


def _file_columns(step, params, off: bool = False) -> dict:
    """The table's columns, after "" (None: detected) and, if ``off``, "None"
    (False: no such column)."""
    first = {"": None, "None": False} if off else {"": None}
    if not _has_columns(step, params):
        return {"": None}
    from sclab.tools.labeling.sctype import _is_gmt, _parse_file

    path, fmt = params["markers_path"], params.get("markers_format") or "auto"
    try:  # parsed already (cached), by _has_columns
        stat = os.stat(path)
        raw = _parse_file(path, stat.st_mtime_ns, stat.st_size, _is_gmt(path, fmt))
    except (OSError, ImportError, ValueError):
        return {"": None}
    return {**first, **{str(c): c for c in raw.columns}}


def _column_label(what: str, sheet_what: str):
    def label(step, params) -> str:
        return sheet_what if _format(step, params) == "sheet" else what

    return label


def _marker_genes(step, params) -> tuple[list, bool]:
    """The markers file's genes (none until it is read and its columns or
    tissue decided) and whether case is ignored, for "Match on"."""
    from sclab.tools.labeling.sctype import _built

    kwargs = ScType._read_kwargs(params)
    args = [kwargs.get(k) for k in ("tissue", *COLUMN_PARAMS)]
    try:
        _, markers = _built(params.get("markers_path"), kwargs["format"], *args)
    except (OSError, ImportError, ValueError, TypeError):
        return [], False
    genes = [] if markers is None else markers["names"].tolist()
    return genes, not params.get("match_case")


def _neighbors(step, params) -> dict:
    return {"": None, **{k: k for k in neighbors_keys(step.parent.dataset.adata)}}


def _default_neighbors(step, params) -> str | None:
    keys = neighbors_keys(step.parent.dataset.adata)
    return "neighbors" if "neighbors" in keys else None


class ScType(ProcessorStepBase):
    """Cell-type annotation with ScType marker genes.

    Reads a marker file with :func:`sclab.tools.labeling.sctype.read_markers`
    (``markers_path``, a local file path, a :class:`schema.File`;
    ``markers_format``: ``"auto"``,
    ``"long"`` (a table, one marker per row, e.g. a ``rank_genes_groups``
    export), ``"sheet"`` (cell type, comma-separated positive and negative
    genes), ``"sctype_db"`` (the ScTypeDB spreadsheet; choose its
    ``tissue``) or ``"gmt"``), then runs
    :func:`sclab.tools.labeling.sctype.classify_cells`: per cluster of the
    obs column ``cluster_key``, or per cell (``cluster_key`` None), pooling
    each cell's neighbors in the graph ``neighbors_key`` (None: no pooling).
    For the long table and the sheet, ``gene_col``, ``celltype_col`` and
    ``weight_col`` name the columns (None: detected by name; sheet: the
    positive and negative genes columns are ``gene_col`` and ``weight_col``).
    ``weight_col=False`` (shown as "None") means no weight column: all
    markers of a long table are positive, a sheet has no negative markers.

    The expression is the log-normalized unscaled data (``adata.X``, or the
    layer Preprocess kept before scaling it, see
    :func:`sclab.utils.unscaled_layer`); raw counts are refused, scaled
    data run with a warning. Marker genes match the var_names, or the
    ``var`` column ``gene_key`` ("Match on"; by default the one most of
    them match, see :func:`sclab.gene_sets.match_key`): exactly, with
    versions stripped, or, unless ``match_case``, ignoring case, when
    exactly one gene does (see ``classify_cells``); a marker gene the
    column does not have is dropped.
    Labels go to ``obs[key_added]`` (NA below ``threshold``) and
    ``obs[key_added + "_noNA"]``; with ``save_scores``, also
    ``obs[key_added + "_score"]`` and ``obsm[key_added + "_scores"]``.

    The history records the markers file's name, sha256 and size
    (``markers_file``, ``markers_sha256``, ``markers_size``, as for any
    :class:`schema.File`), the format, tissue and columns used,
    ``gene_key`` as chosen (None: the var_names, also for an entry recorded
    without it; the code passes it as ``key=``), and ``n_listed`` and
    ``n_matched`` (the file's distinct marker genes, and those found; with
    none found the step cannot run, and says which columns would match). A
    replay refuses to run if the file at ``markers_path`` is missing or its
    sha256 differs. The generated code
    reads the file with ``read_markers`` and calls ``classify_cells``.
    """

    parent: ProcessorCore
    name: str = "sctype"
    description: str = "Cell type (scType)"
    _informational_params = _MATCH_COUNTS
    background = True
    params = [
        schema.File(
            "markers_path",
            "Markers file",
            ("table", ".gmt"),
            kind="markers",
            what="Markers file",
        ),
        schema.Choice("markers_format", "Format", FORMATS, "auto"),
        schema.Choice(
            "tissue",
            "Tissue",
            _tissues,
            _default_tissue,
            visible=_is_db,
            omit_hidden=True,
        ),
        schema.Choice(
            "gene_col",
            _column_label("Gene column", "Positive genes column"),
            _file_columns,
            None,
            visible=_has_columns,
            omit_hidden=True,
        ),
        schema.Choice(
            "celltype_col",
            "Cell type column",
            _file_columns,
            None,
            visible=_has_columns,
            omit_hidden=True,
        ),
        schema.Choice(
            "weight_col",
            _column_label("Weight column", "Negative genes column"),
            lambda step, params: _file_columns(step, params, off=True),
            None,
            visible=_has_columns,
            omit_hidden=True,
        ),
        schema.Choice(
            "cluster_key",
            "Clusters",
            schema.ObsColumns(),
            None,
            help="Empty: classify each cell",
        ),
        schema.Choice(
            "neighbors_key",
            "Pool neighbors",
            _neighbors,
            _default_neighbors,
            help="Per cell: pool each cell's neighbors in this graph",
            visible=lambda step, params: params["cluster_key"] is None,
            omit_hidden=True,
        ),
        schema.Choice(
            "layer",
            "Layer",
            lambda step, params: layer_options(step.parent.dataset.adata),
            lambda step, params: unscaled_layer(step.parent.dataset.adata),
        ),
        schema.Float("threshold", "Threshold", 0.25, min=0.0),
        schema.Bool("penalize_non_specific", "Penalize non-specific", True),
        schema.Bool(
            "match_case",
            "Match gene case exactly",
            False,
            help="Off: a marker gene without an exact match matches a gene "
            "differing only in case (e.g. CD4 and Cd4), if only one does",
        ),
        _gene_key_param(_marker_genes),
        schema.Bool("save_scores", "Save scores", False),
        schema.Text("key_added", "Key added", "sctype"),
    ]

    def __init__(self, parent: ProcessorCore) -> None:
        self._raw_checked: dict[str, tuple[Any, bool]] = {}
        super().__init__(parent)

    def _looks_raw(self, layer: str) -> bool:
        adata = self.parent.dataset.adata
        X = adata.X if layer == "X" else adata.layers[layer]
        checked = self._raw_checked.get(layer)
        if checked is None or checked[0] is not X:  # once per matrix: reads all values
            checked = self._raw_checked[layer] = (X, looks_like_raw_counts(X))
        return checked[1]

    @staticmethod
    def _read_kwargs(params: dict) -> dict:
        """read_markers' keyword arguments from ``params``."""
        kwargs = {"format": params.get("markers_format") or "auto"}
        for key in ("tissue", *COLUMN_PARAMS):
            if params.get(key) is not None:
                kwargs[key] = params[key]
        return kwargs

    def unavailable(self, params: dict) -> str | None:
        path = params.get("markers_path") or ""
        if suffix_of(path).lower() == ".xlsx" and (reason := missing("openpyxl")):
            return reason
        return super().unavailable(params)

    def warning(self, params: dict) -> str | None:
        adata = self.parent.dataset.adata
        layer = params.get("layer")
        if layer is None or not layer_scaled(adata, layer):
            return None
        what = "adata.X" if layer == "X" else f"layer {layer!r}"
        text = f"{what} is scaled: scType z-scores each gene itself."
        alt = unscaled_layer(adata)
        if not layer_scaled(adata, alt):
            use = "adata.X" if alt == "X" else f"layer {alt!r}"
            return f"{text} Use {use} (unscaled)."
        return f"{text} Rerun Preprocess to keep the unscaled data."

    def validate(self, params: dict) -> str | None:
        from sclab.tools.labeling.sctype import describe_markers

        path = params.get("markers_path")
        if not path:
            return "Choose a markers file"
        if reason := self.unavailable(params):
            return reason
        name = Path(path).name
        if not os.path.isfile(path):
            return f"Markers file '{name}' not found"
        adata = self.parent.dataset.adata
        try:
            info = describe_markers(
                path,
                var_names=adata.var_names,
                match_case=bool(params.get("match_case")),
                ids=_ids(adata, params.get(GENE_KEY)),
                **self._read_kwargs(params),
            )
        except (OSError, ImportError, ValueError) as e:
            return f"Cannot read markers file '{name}': {e}"
        if info["ambiguous_columns"]:
            return f"Cannot tell the columns of '{name}': choose them"
        if info["format"] == "sctype_db" and info["n_markers"] is None:
            return "Choose a 'Tissue'"
        if not info["n_markers"]:
            return f"No markers in '{name}'"
        layer = params.get("layer")
        if layer is None:
            return "Choose a layer"
        if layer != "X" and layer not in layer_keys(adata):
            return f"No layer {layer!r} in the data"
        if self._looks_raw(layer):
            return NEEDS_LOG
        if not info["n_found"]:
            genes, fold = _marker_genes(self, params)
            what = f"the marker genes of '{name}'"
            return _gene_match(adata, genes, params.get(GENE_KEY), fold, 0, what)[1]
        cluster_key = params.get("cluster_key")
        if cluster_key is not None and cluster_key not in adata.obs:
            return f"No column {cluster_key!r} in the data"
        if not params.get("key_added"):
            return "Choose a 'Key added'"
        return None

    def tool(self, params: dict) -> str:
        return "Python · sclab.tools.labeling.sctype (ScType)"

    def resolved_params(self, params: dict) -> dict:
        from sclab.tools.labeling.sctype import describe_markers

        resolved = super().resolved_params(params)
        self._recorded = resolved  # the run adds n_listed, n_matched
        path = resolved.get("markers_path")
        if not path or not os.path.isfile(path):  # not chosen yet: validate says
            return resolved
        try:
            info = describe_markers(path, **self._read_kwargs(resolved))
        except (OSError, ImportError, ValueError):  # unreadable: validate says
            return resolved
        resolved["markers_format"] = info["format"]
        if info["format"] == "sctype_db":  # the file's only tissue, if not given
            tissues = info["tissues"]
            if resolved.get("tissue") is None and len(tissues) == 1:
                resolved["tissue"] = tissues[0]
        else:
            resolved.pop("tissue", None)
        for key, column in zip(COLUMN_PARAMS, ("gene", "celltype", "weight")):
            if info["columns"] is None:
                resolved.pop(key, None)
            else:  # recorded as used, also when detected
                resolved[key] = info["columns"][column]
        if resolved.get("cluster_key") is not None:
            resolved["neighbors_key"] = None
        return resolved  # with the markers file's record (schema.File)

    def to_code(self, params: dict) -> str:
        from sclab.tools.labeling.sctype import MARKER_CLASS_KEY

        layer = params["layer"]
        read = call(
            "sclab.tools.labeling.sctype.read_markers",
            params["markers_path"],
            **self._read_kwargs(params),
        )
        classify = call(
            "sclab.tools.labeling.sctype.classify_cells",
            ADATA,
            Name("markers"),
            MARKER_CLASS_KEY,
            cluster_key=params["cluster_key"],
            layer=None if layer == "X" else layer,
            key_added=params["key_added"],
            threshold=params["threshold"],
            penalize_non_specific=params["penalize_non_specific"],
            neighbors_key=params["neighbors_key"],
            save_scores=params["save_scores"],
            match_case=params["match_case"],
            **({"key": key} if (key := params.get(GENE_KEY)) is not None else {}),
        )
        return f"markers = {read}\n{classify}"

    @staticmethod
    def inputs(params: dict, adata) -> list[dict]:
        layer, cluster_key = params.get("layer"), params.get("cluster_key")
        neighbors_key = None if cluster_key is not None else params.get("neighbors_key")
        var = [params.get(GENE_KEY)]
        return declare(
            **layer_slot(layer), obs=[cluster_key], uns=neighbors_key, var=var
        )

    @staticmethod
    def outputs(params: dict, adata) -> list[dict]:
        key = params.get("key_added") or "sctype"
        obs = [key, f"{key}_noNA", f"{key}_score"]
        title = "scType cell types"
        if markers := params.get("markers_file"):
            title += f" ({markers})"
        types = {"kind": "obs_columns", "location": {"obs": obs}, "title": title}
        scores = declare(obsm=f"{key}_scores" if params.get("save_scores") else None)
        return [types, *scores]  # the scores per type: not a result

    def function(
        self,
        markers_path: str,
        markers_format: str = "auto",
        tissue: str | None = None,
        gene_col: str | None = None,
        celltype_col: str | None = None,
        weight_col: str | bool | None = None,
        cluster_key: str | None = None,
        neighbors_key: str | None = None,
        layer: str = "X",
        threshold: float = 0.25,
        penalize_non_specific: bool = True,
        save_scores: bool = False,
        key_added: str = "sctype",
        match_case: bool = False,
        gene_key: str | None = None,
    ):
        from sclab.tools.labeling.sctype import (
            MARKER_CLASS_KEY,
            _match_names,
            classify_cells,
            read_markers,
        )

        markers = read_markers(
            markers_path,
            markers_format,
            tissue,
            gene_col=gene_col,
            celltype_col=celltype_col,
            weight_col=weight_col,
        )
        var_names = self.parent.dataset.adata.var_names
        listed = pd.Series(markers["names"].unique())
        ids = _ids(self.parent.dataset.adata, gene_key)
        found = _match_names(listed, var_names, match_case, ids).isin(var_names)
        n_matched = int(found.sum())
        getattr(self, "_recorded", {}).update(n_listed=len(listed), n_matched=n_matched)

        def work(adata):
            with self.broker.jobs.output():
                classify_cells(
                    adata,
                    markers,
                    MARKER_CLASS_KEY,
                    cluster_key=cluster_key,
                    layer=None if layer == "X" else layer,
                    key_added=key_added,
                    threshold=threshold,
                    penalize_non_specific=penalize_non_specific,
                    neighbors_key=None if cluster_key is not None else neighbors_key,
                    save_scores=save_scores,
                    match_case=match_case,
                    key=gene_key,
                )

        # the markers not found: those hitting several genes were left out
        note = _several_note(
            self.parent.dataset.adata, listed[~found], gene_key, not match_case
        )
        yield from self.compute(work)
        if note:
            self.update_output(note, clear=False)
        dataset = self.parent.dataset
        self.broker.publish("dset_metadata_change", dataset.metadata, key_added)
