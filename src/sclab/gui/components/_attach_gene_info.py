import os
import re
from pathlib import Path

from pandas.api.types import is_bool_dtype, is_float_dtype

from sclab._gene_annotation import (
    GENE_GENOME,
    GENE_INFO_KEY,
    LOCATION,
    ON_CONFLICT,
    _tags_given,
    attach_gene_info,
    read_gene_annotation,
)
from sclab._io import UNS_KEY, suffix_of
from sclab.genomes import _aliases_sha, read_gene_aliases
from sclab.dataset.processor import ProcessorCore, schema
from sclab.dataset.processor._codegen import ADATA, Name, call
from sclab.dataset.processor.step import ProcessorStepBase
from sclab.dataset.processor.step._step import declare
from sclab.gui.components._attach_metadata import _columns as _table_header
from sclab.preprocess._add_metadata import read_table

GFF = tuple(f".{s}{gz}" for s in ("gtf", "gff", "gff3") for gz in ("", ".gz"))
ACCEPT = (*GFF, "table")  # a gene table: any table type read_table reads
DEFAULT_COLUMNS = ("symbol", "biotype", "description")


def _is_table(params) -> bool:
    """Is the picked 'path' a gene table (not a GTF / GFF3)? False without one."""
    path = params.get("path")
    return bool(path) and suffix_of(str(path)).lower() not in GFF


def _is_gff(step, params) -> bool:
    return not _is_table(params)


def _fields(value) -> list[str]:
    """The ``fields`` param as a list: the panel's text ("gene_version, tag")
    or a recorded list."""
    if isinstance(value, str):
        return [f for f in re.split(r"[,\s]+", value) if f]
    return list(value or ())


def _columns(step, params) -> tuple:
    if _is_table(params):  # the table's header only
        return tuple(_table_header(step, params))
    return (*DEFAULT_COLUMNS, *LOCATION, *_fields(params.get("fields")))


def _default_columns(step, params) -> tuple:
    if _is_table(params):  # all but the id column, if chosen
        return tuple(c for c in _columns(step, params) if c != params.get("id_column"))
    return (*DEFAULT_COLUMNS, *_fields(params.get("fields")))


def _id_columns(step, params) -> dict:
    if _is_table(params):
        auto = {"auto (best match)": None}
        return auto | {str(c): c for c in _table_header(step, params)}
    auto = {"auto (gene_id or symbol)": None, "gene_id": "gene_id", "symbol": "symbol"}
    return auto | {f: f for f in _fields(params.get("fields"))}


def _var_keys(step, params) -> dict:
    var = step.parent.dataset.adata.var
    return {"var_names (index)": None} | {
        c: c for c in var.columns if not is_float_dtype(var[c])
    }


def _default_key(step, params):
    """``"gene_id"`` when var has ``gene_id`` and ``gene_genome`` from
    sclab-reads or Split genomes (ids without genome prefixes), as
    attach_gene_info's default; recorded as chosen, so a replay does not
    depend on it."""
    adata = step.parent.dataset.adata
    given = {"gene_id", GENE_GENOME} <= set(adata.var.columns) and _tags_given(adata)
    return "gene_id" if given else None


def _gene_masks(step, params) -> dict:
    var = step.parent.dataset.adata.var
    return {"all genes": None} | {c: c for c in var.columns if is_bool_dtype(var[c])}


def _has_aliases(step, params) -> bool:
    return bool(params.get("aliases"))


class AttachGeneInfo(ProcessorStepBase):
    """Attach gene info (symbols, biotypes, ...) from a genome annotation or
    a gene table.

    A thin wrapper over :func:`~sclab.io.read_gene_annotation` (or
    :func:`~sclab.io.read_table`) and
    :func:`~sclab.tools.annotate.attach_gene_info`. The file is a GTF or GFF3
    (``.gtf``, ``.gff``, ``.gff3``, optionally ``.gz``), or a gene table: one
    id column and any others, in any table type ``read_table`` reads (.csv,
    .tsv, .txt, their .gz forms, .xlsx, plugins'). Its path (``path``)
    is recorded for the generated code, with its name, sha256 and size
    (``path_file``, ``path_sha256``, ``path_size``: a replay refuses a
    missing or changed file).

    A GTF / GFF3's ``feature`` rows are read, their id from the attribute
    ``id_attr`` (empty: the dialect's, see ``read_gene_annotation``), with
    the extra attributes ``fields`` (comma-separated); ``feature``,
    ``id_attr`` and ``fields`` are hidden for a table. The genes are matched
    on ``id_column`` (auto: for a GTF / GFF3, gene_id or symbol; for a table,
    the column with the best match) to the gene names or the ``var``
    column ``key``; ``columns`` (a table's: its columns) are added to
    ``var`` (a hosted-shaped table's ``name`` as ``symbol``, as
    ``attach_gene_info`` does), an existing one per ``on_conflict``. A run also
    records ``matched``, ``total``, ``added`` (the ``var`` columns written) and
    ``strip_version``, and shows "N of M genes matched" below the controls.
    Renaming the genes by symbol
    (``use_symbols``) is left to the library: no dashboard step renames
    ``var_names``.

    ``aliases`` (a path, URL or hosted stem, read with
    :func:`~sclab.genomes.read_gene_aliases`) resolves the gene ids of an
    older release first (``attach_gene_info``'s ``aliases``), with the
    release the data was aligned to, if known (``alignment_release``); the
    run records ``provenance`` (as ``attach_gene_info``'s summary, also in
    ``adata.uns["sclab"]["gene_info"]``), whose ``aliases`` record
    ``{"source", "release", "n", "sha"}`` a replay checks: it refuses if the
    source cannot be read or its sha differs. ``genes`` (a boolean ``var``
    column) limits the step to those genes. ``genome`` (``attach_gene_info``'s)
    handles and tags only that genome's genes: one step per genome of a
    mixed-species dataset, each with its own file and aliases.
    """

    parent: ProcessorCore
    name: str = "attach_gene_info"
    description: str = "Attach Gene Info"
    title = "Attach gene info"
    lazy_ok = True  # adds var columns only

    run_button_description = "Attach gene info"
    params = [
        schema.File("path", "Annotation", ACCEPT, kind="annotation", what="Annotation"),
        schema.Text(
            "feature",
            "Feature",
            "gene",
            help="The feature type (3rd column)",
            visible=_is_gff,
        ),
        schema.Text(
            "id_attr",
            "ID attribute",
            "",
            placeholder="auto (gene_id, ID, GeneID)",
            visible=_is_gff,
        ),
        schema.Text(
            "fields",
            "Extra attributes",
            "",
            placeholder="e.g. gene_version",
            visible=_is_gff,
        ),
        schema.Choice(
            "columns",
            "Columns",
            _columns,
            _default_columns,
            multiple=True,
            select_new=True,
        ),
        schema.Choice("key", "Match on", _var_keys, _default_key),
        schema.Choice("id_column", "ID column", _id_columns, None),
        schema.Choice("on_conflict", "If a column exists", ON_CONFLICT, "error"),
        schema.Text(
            "aliases",
            "Gene aliases",
            "",
            placeholder="none (path, URL or e.g. PlasmoDB-72_Pfalciparum3D7)",
            help="An alias table of the annotation's release, for data aligned "
            "to an older one: gene ids are resolved first, var_names unchanged",
        ),
        schema.Text(
            "alignment_release",
            "Aligned to release",
            "",
            placeholder="unknown (e.g. 68)",
            visible=_has_aliases,
        ),
        schema.Text(
            "genome",
            "Genome",
            "",
            placeholder="all genes (e.g. TgondiiME49)",
            help="For several genomes: only the genes in this table or alias "
            "table are handled, and tagged with this name in var['gene_genome']",
        ),
        schema.Choice("genes", "Genes", _gene_masks, None),
    ]

    def validate(self, params: dict) -> str | None:
        path = params.get("path")
        if not path:
            return (
                "Pick an annotation file (.gtf, .gff, .gff3, optionally .gz) or a "
                "gene table (.csv, .tsv, .txt, .xlsx)"
            )
        if not os.path.isfile(path):
            return f"Cannot use {path}: not found"
        if _is_table(params):
            try:
                read_table(path, nrows=0)
            except (OSError, ImportError, ValueError) as e:
                return f"Cannot use {path}: {e}"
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
        resolved["aliases"] = resolved.get("aliases") or None
        resolved["alignment_release"] = resolved.get("alignment_release") or None
        resolved["genome"] = resolved.get("genome") or None
        # the run adds its summary to this record (outputs needs "added")
        self._recorded = resolved
        return resolved

    def file_problem(self, params: dict) -> str | None:
        """The annotation file missing or changed; or the recorded alias
        table cannot be read from its source, or its sha differs."""
        if problem := super().file_problem(params):
            return problem
        record = (params.get("provenance") or {}).get("aliases")
        if not record:
            return None
        what = f"The gene alias table {record['source']!r} ({record['n']} rows)"
        try:
            sha = _aliases_sha(read_gene_aliases(record["source"]))
        except Exception as e:
            return f"{what} cannot be read: {type(e).__name__}: {e}"
        if sha != record["sha"]:
            return f"{what} changed: sha {sha}, recorded {record['sha']}"
        return None

    def to_code(self, params: dict) -> str:
        if _is_table(params):
            on = params.get("id_column")  # read as text, as the run did
            kwargs = {"on": on} if on else {}
            read = call("sclab.io.read_table", params["path"], **kwargs)
        else:
            read = self._gff_code(params)
        attach = call(
            "sclab.tools.annotate.attach_gene_info",
            ADATA,
            Name("genes"),
            key=params["key"],
            id_column=params["id_column"],
            columns=list(params["columns"]),
            on_conflict=params["on_conflict"],
            **{k: params[k]
               for k in ("aliases", "alignment_release", "genes", "genome")
               if params.get(k)},
        )  # fmt: skip
        return f"genes = {read}\n{attach}"

    @staticmethod
    def _gff_code(params: dict) -> str:
        reader = {"feature": params["feature"]}
        if params.get("id_attr"):
            reader["id_attr"] = params["id_attr"]
        if fields := _fields(params.get("fields")):
            reader["fields"] = fields
        if not set(params["columns"]) & set(LOCATION):
            reader["location"] = False
        return call("sclab.io.read_gene_annotation", params["path"], **reader)

    @staticmethod
    def inputs(params: dict, adata) -> list[dict]:
        # read for conflicts, the genes of a genome, extra sequences (skipped)
        tags = GENE_GENOME if GENE_GENOME in adata.var.columns else None
        return declare(var=[params.get("key"), params.get("genes"), tags])

    @staticmethod
    def outputs(params: dict, adata) -> list[dict]:
        # "added": the var columns the run wrote (keep_both renames them)
        columns = list(params.get("added", params.get("columns")) or [])
        if not columns:
            return []
        title = f"Gene info from {Path(params.get('path') or '').name}"
        out = [{"kind": "var_columns", "location": {"var": columns}, "title": title}]
        if params.get("aliases") or params.get("genome"):  # the provenance record
            out.append({"location": {"uns": f"{UNS_KEY}/{GENE_INFO_KEY}"}})
        return out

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
        aliases: str | None = None,
        alignment_release: str | None = None,
        genes: str | None = None,
        genome: str | None = None,
    ):
        columns = list(columns)
        is_table = _is_table({"path": path})
        if is_table:
            table = read_table(path, on=id_column)
        else:
            table = read_gene_annotation(
                path,
                feature=feature,
                id_attr=id_attr or None,
                fields=_fields(fields),
                location=bool(set(columns) & set(LOCATION)),
            )
        table.attrs["source"] = path  # for the provenance record
        adata = self.parent.dataset.adata
        summary = attach_gene_info(
            adata,
            table,
            key=key,
            id_column=id_column,
            columns=columns,
            on_conflict=on_conflict,
            aliases=aliases or None,
            genes=genes,
            alignment_release=alignment_release or None,
            genome=genome or None,
        )
        skipped = summary.get("n_conflict")
        if not summary["matched"]:
            hint = "'Match on' and 'ID column'"
            if not is_table:
                hint = "'Match on', 'ID column' and 'ID attribute'"
            name = Path(path).name
            if skipped:
                hint += f" ({skipped:,} of its genes are tagged with another genome)"
            raise ValueError(f"No genes match the ids of {name}: check {hint}")
        keys = ("matched", "total", "added", "strip_version", "provenance")
        keys += ("n_extra",)
        getattr(self, "_recorded", {}).update(
            {k: summary[k] for k in keys if k in summary}
        )
        added = ", ".join(summary["added"]) or "none (all skipped)"
        on = f" on {summary['on']!r}" if is_table else ""
        ids = ""
        if counts := summary.get("status_counts"):
            ids = "; ids " + ", ".join(f"{n:,} {s}" for s, n in counts.items())
        if "n_tagged" in summary:
            ids += f"; {summary['n_tagged']:,} tagged {genome}"
            if skipped:
                ids += f", {skipped:,} skipped (another genome's)"
        if "n_selected" in summary:
            ids += f"; {summary['n_selected']:,} genes of {genome}"
        if summary.get("n_extra"):
            ids += f"; {summary['n_extra']:,} extra skipped"
        self.update_output(
            f"{summary['matched']:,} of {summary['total']:,} genes matched{on}"
            f"{ids}; added: {added}"
        )
        self.broker.publish("dset_var_dataframe_change", adata.var)
