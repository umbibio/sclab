import os
import re
from pathlib import Path

from pandas.api.types import is_float_dtype

from sclab._gene_annotation import (
    LOCATION,
    ON_CONFLICT,
    attach_gene_info,
    read_gene_annotation,
)
from sclab.dataset.processor import ProcessorCore, schema
from sclab.dataset.processor._codegen import ADATA, Name, call
from sclab.dataset.processor.step import ProcessorStepBase
from sclab.dataset.processor.step._step import declare

ACCEPT = tuple(f".{s}{gz}" for s in ("gtf", "gff", "gff3") for gz in ("", ".gz"))
DEFAULT_COLUMNS = ("symbol", "biotype", "description")


def _fields(value) -> list[str]:
    """The ``fields`` param as a list: the panel's text ("gene_version, tag")
    or a recorded list."""
    if isinstance(value, str):
        return [f for f in re.split(r"[,\s]+", value) if f]
    return list(value or ())


def _columns(step, params) -> tuple:
    return (*DEFAULT_COLUMNS, *LOCATION, *_fields(params.get("fields")))


def _default_columns(step, params) -> tuple:
    return (*DEFAULT_COLUMNS, *_fields(params.get("fields")))


def _id_columns(step, params) -> dict:
    auto = {"auto (gene_id or symbol)": None, "gene_id": "gene_id", "symbol": "symbol"}
    return auto | {f: f for f in _fields(params.get("fields"))}


def _var_keys(step, params) -> dict:
    var = step.parent.dataset.adata.var
    return {"var_names (index)": None} | {
        c: c for c in var.columns if not is_float_dtype(var[c])
    }


class AttachGeneInfo(ProcessorStepBase):
    """Attach gene info (symbols, biotypes, ...) from a genome annotation.

    A thin wrapper over :func:`~sclab.io.read_gene_annotation` and
    :func:`~sclab.tools.annotate.attach_gene_info`. The file is a GTF or GFF3
    (``.gtf``, ``.gff``, ``.gff3``, optionally ``.gz``): its path (``path``)
    is recorded for the generated code, with its name, sha256 and size
    (``path_file``, ``path_sha256``, ``path_size``: a replay refuses a
    missing or changed file).

    The file's ``feature`` rows are read, their id from the attribute
    ``id_attr`` (empty: the dialect's, see ``read_gene_annotation``), with
    the extra attributes ``fields`` (comma-separated). They are matched on
    ``id_column`` (auto: gene_id or symbol) to the gene names or the ``var``
    column ``key``; ``columns`` are added to ``var``, an existing one per
    ``on_conflict``. A run also records ``matched``, ``total``, ``added``
    (the ``var`` columns written) and ``strip_version``, and shows "N of M
    genes matched" below the controls. Renaming the genes by symbol
    (``use_symbols``) is left to the library: no dashboard step renames
    ``var_names``.
    """

    parent: ProcessorCore
    name: str = "attach_gene_info"
    description: str = "Attach Gene Info"
    title = "Attach gene info"
    lazy_ok = True  # adds var columns only

    run_button_description = "Attach gene info"
    params = [
        schema.File("path", "Annotation", ACCEPT, kind="annotation", what="Annotation"),
        schema.Text("feature", "Feature", "gene", help="The feature type (3rd column)"),
        schema.Text(
            "id_attr", "ID attribute", "", placeholder="auto (gene_id, ID, GeneID)"
        ),
        schema.Text("fields", "Extra attributes", "", placeholder="e.g. gene_version"),
        schema.Choice(
            "columns",
            "Columns",
            _columns,
            _default_columns,
            multiple=True,
            select_new=True,
        ),
        schema.Choice("key", "Match on", _var_keys, None),
        schema.Choice("id_column", "ID column", _id_columns, None),
        schema.Choice("on_conflict", "If a column exists", ON_CONFLICT, "error"),
    ]

    def validate(self, params: dict) -> str | None:
        path = params.get("path")
        if not path:
            return "Pick an annotation file (.gtf, .gff, .gff3, optionally .gz)"
        if not os.path.isfile(path):
            return f"Cannot use {path}: not found"
        if not params.get("columns"):
            return "Choose the 'Columns' to add"
        return None

    def tool(self, params: dict) -> str:
        return "Python · sclab.tools.annotate.attach_gene_info"

    def resolved_params(self, params: dict) -> dict:
        resolved = super().resolved_params(params)
        resolved["id_attr"] = resolved.get("id_attr") or None
        resolved["fields"] = _fields(resolved.get("fields"))
        resolved["columns"] = list(resolved.get("columns") or ())
        # the run adds its summary to this record (outputs needs "added")
        self._recorded = resolved
        return resolved

    def to_code(self, params: dict) -> str:
        reader = {"feature": params["feature"]}
        if params.get("id_attr"):
            reader["id_attr"] = params["id_attr"]
        if fields := _fields(params.get("fields")):
            reader["fields"] = fields
        if not set(params["columns"]) & set(LOCATION):
            reader["location"] = False
        read = call("sclab.io.read_gene_annotation", params["path"], **reader)
        attach = call(
            "sclab.tools.annotate.attach_gene_info",
            ADATA,
            Name("genes"),
            key=params["key"],
            id_column=params["id_column"],
            columns=list(params["columns"]),
            on_conflict=params["on_conflict"],
        )
        return f"genes = {read}\n{attach}"

    @staticmethod
    def inputs(params: dict, adata) -> list[dict]:
        return declare(var=[params.get("key")])

    @staticmethod
    def outputs(params: dict, adata) -> list[dict]:
        # "added": the var columns the run wrote (keep_both renames them)
        columns = list(params.get("added", params.get("columns")) or [])
        if not columns:
            return []
        title = f"Gene info from {Path(params.get('path') or '').name}"
        return [{"kind": "var_columns", "location": {"var": columns}, "title": title}]

    def function(
        self,
        path: str,
        feature: str = "gene",
        id_attr: str | None = None,
        fields: str | list[str] | None = None,
        columns: list[str] = DEFAULT_COLUMNS,
        key: str | None = None,
        id_column: str | None = None,
        on_conflict: str = "error",
    ):
        columns = list(columns)
        table = read_gene_annotation(
            path,
            feature=feature,
            id_attr=id_attr or None,
            fields=_fields(fields),
            location=bool(set(columns) & set(LOCATION)),
        )
        adata = self.parent.dataset.adata
        summary = attach_gene_info(
            adata,
            table,
            key=key,
            id_column=id_column,
            columns=columns,
            on_conflict=on_conflict,
        )
        if not summary["matched"]:
            raise ValueError(
                f"No genes match the ids of {Path(path).name}: check 'Match on', "
                "'ID column' and 'ID attribute'"
            )
        keys = ("matched", "total", "added", "strip_version")
        getattr(self, "_recorded", {}).update({k: summary[k] for k in keys})
        added = ", ".join(summary["added"]) or "none (all skipped)"
        self.update_output(
            f"{summary['matched']:,} of {summary['total']:,} genes matched; "
            f"added: {added}"
        )
        self.broker.publish("dset_var_dataframe_change", adata.var)
