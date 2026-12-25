import functools
import os
from collections.abc import Mapping

from sclab import gene_sets
from sclab.dataset.processor import ProcessorCore, schema
from sclab.dataset.processor._codegen import ADATA, Name, call, literal
from sclab.dataset.processor.step import ProcessorStepBase
from sclab.dataset.processor.step._step import NEEDS_COUNTS, declare, layer_slot
from sclab.genomes import (
    _as_registry,
    _reference,
    _table_frame,
    gene_table_sha,
    gtf_genes,
)
from sclab.preprocess import gene_set_scores
from sclab.preprocess._gene_set_scores import MAP_KEY, UNS_KEY, score_columns
from sclab.utils import layer_keys


class GeneSetScores(ProcessorStepBase):
    """Per-cell percentage of counts in gene sets: a QC metric like
    ``pct_counts_mt``.

    Runs :func:`sclab.preprocess.gene_set_scores`. ``sets`` (a
    :class:`~sclab.dataset.processor.schema.Data` param: a list of
    :mod:`sclab.gene_sets` sets, set by the app or ``Session.run``) gives
    one obs column ``pct_counts_<safe id>`` each; ``reference`` (an id of
    ``registry``'s references) and ``registry`` add one per component genome
    and extra (e.g. % host vs % parasite), matching a component's genes by
its table in ``gene_tables`` (``{genome id: table}``, see
:func:`sclab.genomes.assign_components`) when given. The columns are ordinary obs
    columns, so the QC filters can use them. The history records the params
    and ``columns``, the column -> id map (also in
    ``adata.uns["sclab"]["gene_set_scores"]``); the generated code calls
    ``sclab.preprocess.gene_set_scores``.

    A gene table is recorded by reference, ``{"source", "n", "sha"}``:
    ``source`` its file (a path or URL: ``gene_table_sources[genome id]``,
    else the ``table`` of the component's annotation in the registry, else
    None), ``n`` its rows and ``sha`` :func:`sclab.genomes.gene_table_sha`.
    The run uses the table given. A replay, and the generated code, read
    ``source`` with :func:`sclab.genomes.gtf_genes` and check ``sha``; a
    replay refuses (nothing applied) if the source is None, cannot be read
    or its sha differs. Such a reference is also accepted as a table.
    """

    parent: ProcessorCore
    name: str = "gene_set_scores"
    description: str = "Gene Set Scores"
    title = "Gene set scores"

    params = [
        schema.Data(
            "sets",
            "Gene sets",
            help="Gene sets to score: [{'id', 'name', 'kind', 'genes', ...}]",
        ),
        schema.Choice(
            "layer",
            "Layer",
            schema.Layers(exclude_log1p=True),
            schema.CountsLayer(),
        ),
        schema.Data("reference", "Reference", help="A reference id, for % per genome"),
        schema.Data("registry", "Genome registry", help="The registry the id is in"),
        schema.Data(
            "gene_tables",
            "Gene tables",
            help="{component genome id: gene ids, or {column: values}}",
        ),
        schema.Data(
            "gene_table_sources",
            "Gene table sources",
            help="{component genome id: the table's GTF / GFF3 path or URL}",
        ),
    ]

    def validate(self, params: dict) -> str | None:
        dataset = self.parent.dataset
        layer = params.get("layer") or dataset.counts_layer
        if layer not in layer_keys(dataset.adata):
            if layer == dataset.counts_layer:
                return NEEDS_COUNTS
            return "Choose a 'Layer' with raw counts"
        if not params.get("sets") and params.get("reference") is None:
            return "Choose the gene sets to score"
        try:
            for s in params.get("sets") or ():
                gene_sets.validate(s)
        except ValueError as e:
            return str(e)
        return None

    def tool(self, params: dict) -> str:
        return "Python · sclab.preprocess.gene_set_scores"

    def resolved_params(self, params: dict) -> dict:
        resolved = super().resolved_params(params)
        if resolved.get("layer") is None:
            resolved["layer"] = self.parent.dataset.counts_layer
        resolved["sets"] = list(resolved.get("sets") or ())
        sources = resolved.pop("gene_table_sources", None) or {}
        tables = resolved.get("gene_tables")
        if tables and self.parent._replaying is None:  # by reference, not inlined
            known = _annotation_tables(
                resolved.get("reference"), resolved.get("registry")
            )
            resolved["gene_tables"] = {
                g: _table_ref(t, sources.get(g) or known.get(g))
                for g, t in tables.items()
            }
        # the run adds "columns", the column -> id map it wrote
        self._recorded = resolved
        return resolved

    def file_problem(self, params: dict) -> str | None:
        """Why a recorded gene table cannot be replayed: no source, the
        source cannot be read, or its sha differs (see the class doc)."""
        for g, t in (params.get("gene_tables") or {}).items():
            if _is_ref(t):
                try:
                    _load_table(g, t)
                except ValueError as e:
                    return str(e)
        return super().file_problem(params)

    def to_code(self, params: dict) -> str:
        kwargs, setup = {"layer": params["layer"]}, ""
        if params.get("reference") is not None:
            kwargs.update(reference=params["reference"], registry=params["registry"])
            if params.get("gene_tables") is not None:
                setup = _tables_code(params["gene_tables"])
                kwargs["gene_tables"] = Name("gene_tables")
        code = call("sclab.preprocess.gene_set_scores", ADATA, params["sets"], **kwargs)
        return setup + code

    @staticmethod
    def inputs(params: dict, adata) -> list[dict]:
        return declare(**layer_slot(params.get("layer")))

    @staticmethod
    def outputs(params: dict, adata) -> list[dict]:
        columns = params.get("columns")
        if columns is None:  # before a run: the sets' columns
            columns = score_columns(s.get("id", "") for s in params.get("sets") or ())
        out = [{"location": {"uns": f"{UNS_KEY}/{MAP_KEY}"}}]
        if columns:
            cells = {"kind": "obs_columns", "location": {"obs": list(columns)}}
            out.insert(0, {**cells, "title": "Gene set scores"})
        return out

    def function(
        self,
        sets: list | None = None,
        layer: str | None = None,
        reference=None,
        registry=None,
        gene_tables=None,
        gene_table_sources=None,
    ):
        dataset = self.parent.dataset
        if gene_tables:  # recorded references: read and checked
            gene_tables = {
                g: _load_table(g, t) if _is_ref(t) else t
                for g, t in gene_tables.items()
            }
        columns = gene_set_scores(
            dataset.adata,
            sets or [],
            layer=layer or dataset.counts_layer,
            reference=reference,
            registry=registry,
            gene_tables=gene_tables,
        )
        getattr(self, "_recorded", {})["columns"] = columns
        self.update_output(f"Added {len(columns)} column(s): {', '.join(columns)}")
        self.broker.publish("dset_metadata_change", dataset.metadata)


_REF_KEYS = {"source", "n", "sha"}


def _is_ref(table) -> bool:
    """A recorded gene table: ``{"source", "n", "sha"}``."""
    return isinstance(table, Mapping) and set(table) == _REF_KEYS


def _table_ref(table, source):
    """``{"source", "n", "sha"}`` of a gene table; None, text (refused by the
    run) and a reference as they are."""
    if table is None or isinstance(table, (str, bytes)) or _is_ref(table):
        return table
    frame = _table_frame(table)
    n = len(list(table)) if frame is None else len(frame)
    return {"source": source and str(source), "n": n, "sha": gene_table_sha(table)}


def _annotation_tables(reference, registry) -> dict:
    """``{component genome id: its annotation's table}`` (a path or URL) of a
    reference's components that have one; {} if unknown (the run says why)."""
    if reference is None:
        return {}
    try:
        reg = _as_registry(registry)
        components = _reference(reg, reference)["components"]
    except (ValueError, KeyError, TypeError):
        return {}
    tables = {a["id"]: a.get("table") for a in reg.annotations}
    return {
        c["genome"]: tables[c["annotation"]]
        for c in components
        if tables.get(c.get("annotation"))
    }


@functools.lru_cache(maxsize=4)
def _read_file(path: str, mtime_ns: int, size: int):
    """A replay reads a table twice (checked, then run): once per file version."""
    return gtf_genes(path)


def _load_table(component: str, ref: dict):
    """The table of a recorded reference, read from its source and checked
    against its sha; ``ValueError`` with the reason it cannot be."""
    source, n, sha = ref["source"], ref["n"], ref["sha"]
    what = f"gene table of {component!r} ({n} rows, {sha})"
    if not source:
        raise ValueError(
            f"The {what} was recorded without its source: run the step again "
            "with the table in 'gene_tables' (and its file in "
            "'gene_table_sources' to record it)"
        )
    try:
        try:
            st = os.stat(source)
        except (OSError, ValueError):  # a URL, or missing: gtf_genes says
            table = gtf_genes(source)
        else:
            table = _read_file(os.path.abspath(source), st.st_mtime_ns, st.st_size)
    except Exception as e:
        raise ValueError(
            f"The {what} cannot be read from {source!r}: {type(e).__name__}: {e}"
        ) from e
    if (got := gene_table_sha(table)) != sha:
        raise ValueError(
            f"The {what} at {source!r} changed: it has {len(table)} rows, "
            f"sha {got}"
        )
    return table


def _tables_code(tables: dict) -> str:
    """Code setting ``gene_tables``: recorded references read with
    ``gtf_genes`` and checked; one without a source raises."""
    values, shas, lines = {}, {}, []
    for g, t in tables.items():
        if not _is_ref(t):  # None, or a table inlined by an older sclab
            values[g] = t
        elif not t["source"]:
            reason = (
                f"gene table of {g!r} ({t['n']} rows, {t['sha']}) was recorded "
                f"without its source: supply it as gene_tables[{g!r}]"
            )
            lines.append(f"raise ValueError({literal(reason)})")
            values[g] = None
        else:
            values[g] = Name(call("sclab.genomes.gtf_genes", t["source"]))
            shas[g] = t["sha"]
    lines.append(f"gene_tables = {literal(values)}")
    if shas:
        lines += [
            f"for component, sha in {literal(shas)}.items():",
            "    if sclab.genomes.gene_table_sha(gene_tables[component]) != sha:",
            '        raise ValueError(f"gene table of {component!r} changed")',
        ]
    return "\n".join(lines) + "\n"
