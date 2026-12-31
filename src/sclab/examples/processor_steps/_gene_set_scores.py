import warnings
from collections.abc import Mapping

from sclab.dataset.processor import ProcessorCore, schema
from sclab.dataset.processor._codegen import ADATA, Name, call, literal
from sclab.dataset.processor.step import ProcessorStepBase
from sclab.dataset.processor.step._step import (
    GENE_KEY,
    NEEDS_COUNTS,
    _MATCH_COUNTS,
    _gene_key_param,
    _gene_match,
    declare,
    layer_slot,
)
from sclab.genomes import (
    _as_registry,
    _gtf_genes,
    _read_source,
    _reference,
    _table_frame,
    _table_sha,
    gene_table_sha,
    read_gene_source,
    source_holds,
)
from sclab.preprocess import gene_set_scores
from sclab.preprocess._gene_set_scores import MAP_KEY, UNS_KEY, score_columns
from sclab.utils import layer_keys


class GeneSetScores(ProcessorStepBase):
    """Per-cell percentage of counts in gene sets: a QC metric like
    ``pct_counts_mt``.

    Runs :func:`sclab.preprocess.gene_set_scores`. ``sets`` (a
    :class:`~sclab.dataset.processor.schema.GeneSets` param: a list of
    :mod:`sclab.gene_sets` sets or of gene ids, set by the app or
    ``Session.run``) gives one obs column ``pct_counts_<safe id>`` each;
    ``reference`` (an id of ``registry``'s references) and ``registry`` add one
    per component genome
    and extra (e.g. % host vs % parasite), matching a component's genes by
its table in ``gene_tables`` (``{genome id: table}``, see
:func:`sclab.genomes.assign_components`) when given. The columns are ordinary obs
    columns, so the QC filters can use them. ``gene_key`` ("Match on"): the
    ``var`` column the sets' genes match on, None the var_names; by default
    the one most of them match (see :func:`sclab.gene_sets.match_key`). The
    history records the params, ``gene_key`` as chosen (an entry recorded
    without it replays on the var_names), ``n_listed`` and ``n_matched``
    (the sets' distinct genes, and those found; the run's message names the
    columns that would match when none does) and ``columns``, the column ->
    id map (also in ``adata.uns["sclab"]["gene_set_scores"]``); the
    generated code calls ``sclab.preprocess.gene_set_scores`` (with ``key=``
    when ``gene_key`` is set).

    With a reference, a genome's empty columns are not written (see
    :func:`sclab.preprocess.gene_set_scores`); the history records them as
    ``skipped``, ``[{"genome", "set"}]``. A replay on other data warns, and
    goes on, if ``columns`` or ``skipped`` differ.

    A gene table is recorded by reference, ``{"source", "n", "sha"}``:
    ``source`` its file (a path or URL: ``gene_table_sources[genome id]``,
    else the ``table`` of the component's annotation in the registry, else
    None), ``n`` its rows and ``sha`` :func:`sclab.genomes.gene_table_sha`.
    The run uses the table given, after reading the source with
    :func:`sclab.genomes.read_gene_source` and checking that it holds that
    table (the same sha, :func:`sclab.genomes.source_holds`): a
    ``gene_table_sources`` file that does not, or cannot be read, raises
    ``ValueError`` before anything runs (``gene_table_source_mismatch=
    "record_null"``: is recorded as None, with a warning); an annotation's
    ``table`` that does not is recorded as None, with a warning. A replay,
    and the generated code, read ``source`` with
    :func:`sclab.genomes.read_gene_source` and check ``sha``; a replay
    refuses (nothing applied) if the source is None, cannot be read or its
    sha differs (also as an older sclab read it, see :func:`_load_table`).
    Such a reference is also accepted as a table.
    """

    parent: ProcessorCore
    name: str = "gene_set_scores"
    description: str = "Gene Set Scores"
    # "columns" too: which genome columns are empty depends on the data
    _informational_params = (*_MATCH_COUNTS, "skipped", "columns")
    title = "Gene set scores"

    params = [
        schema.GeneSets(
            "sets",
            "Gene sets",
            help="Gene sets to score: [{'id', 'name', 'kind', 'genes', ...}]",
        ),
        _gene_key_param(lambda step, params: (_set_genes(params.get("sets")), False)),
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
            help="{component genome id: the table's GTF / GFF3 / TSV path or URL}",
        ),
        schema.Choice(
            "gene_table_source_mismatch",
            "If a source differs",
            [("Raise", "raise"), ("Record without source", "record_null")],
            "raise",
            help="A gene table source that does not hold the table given: "
            "raise, or record the table without a source",
            visible=lambda step, params: bool(params.get("gene_table_sources")),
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
        return None

    def tool(self, params: dict) -> str:
        return "Python · sclab.preprocess.gene_set_scores"

    def resolved_params(self, params: dict) -> dict:
        resolved = super().resolved_params(params)
        if resolved.get("layer") is None:
            resolved["layer"] = self.parent.dataset.counts_layer
        resolved["sets"] = list(resolved.get("sets") or ())
        sources = resolved.pop("gene_table_sources", None) or {}
        record_null = resolved.pop("gene_table_source_mismatch", None) == "record_null"
        tables = resolved.get("gene_tables")
        if tables and self.parent._replaying is None:  # by reference, not inlined
            known = _annotation_tables(
                resolved.get("reference"), resolved.get("registry")
            )
            refs = {g: _table_ref(t, sources.get(g) or known.get(g))
                    for g, t in tables.items()}  # fmt: skip
            for g, ref in refs.items():
                # an annotation's table applies unasked: one that does not hold
                # the table given is not recorded (gene_table_sources: _check
                # raises, unless record_null)
                explicit = bool(sources.get(g))
                if self._running and (record_null or not explicit) and (
                    _is_ref(ref) and ref["source"] and tables[g] is not ref
                ):
                    if problem := _source_problem(g, ref["source"], tables[g]):
                        why = (
                            "gene_table_source_mismatch='record_null'"
                            if explicit
                            else "It is the registry annotation's 'table', not "
                            "given in 'gene_table_sources'"
                        )
                        warnings.warn(
                            f"{problem}. {why}: the table is recorded without "
                            "a source (a replay needs it again)",
                            stacklevel=2,
                        )
                        refs[g] = {**ref, "source": None}
            resolved["gene_tables"] = refs
        # the run adds "columns", the column -> id map it wrote
        self._recorded = resolved
        return resolved

    def _check(self, params: dict):
        super()._check(params)
        # a gene_table_sources file must hold the table given (raised, not run;
        # record_null: resolved_params records it without its source)
        if params.get("gene_table_source_mismatch") == "record_null":
            return
        tables = params.get("gene_tables") or {}
        for g, source in (params.get("gene_table_sources") or {}).items():
            ref = _table_ref(tables.get(g), source)
            if source and _is_ref(ref) and ref is not tables.get(g):
                if problem := _source_problem(g, ref["source"], tables[g]):
                    raise ValueError(problem)

    def file_problem(self, params: dict) -> str | None:
        """Why a recorded gene table cannot be replayed: no source, the
        source cannot be read, or its sha differs (see the class doc)."""
        for g, t in (params.get("gene_tables") or {}).items():
            if _is_ref(t):
                try:
                    _load_table(g, t, self.parent._replay_version)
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
        if params.get(GENE_KEY) is not None:
            kwargs["key"] = params[GENE_KEY]
        code = call("sclab.preprocess.gene_set_scores", ADATA, params["sets"], **kwargs)
        return setup + code

    @staticmethod
    def inputs(params: dict, adata) -> list[dict]:
        return declare(**layer_slot(params.get("layer")), var=[params.get(GENE_KEY)])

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
        gene_table_source_mismatch="raise",
        gene_key: str | None = None,
    ):
        dataset = self.parent.dataset
        if gene_tables:  # recorded references: read and checked
            version = self.parent._replay_version
            gene_tables = {
                g: _load_table(g, t, version) if _is_ref(t) else t
                for g, t in gene_tables.items()
            }
        skipped = []
        columns = gene_set_scores(
            dataset.adata,
            sets or [],
            layer=layer or dataset.counts_layer,
            reference=reference,
            registry=registry,
            gene_tables=gene_tables,
            key=gene_key,
            _skipped=skipped,
        )
        counts, note = _gene_match(dataset.adata, _set_genes(sets), gene_key)
        recorded = getattr(self, "_recorded", {})
        recorded.update(columns=columns, skipped=skipped, **counts)
        message = f"Added {len(columns)} column(s): {', '.join(columns)}"
        if note:
            message = f"{message}. {note}"
        if skipped:
            pairs = ", ".join(
                f"{s['genome']} × {'%' if s['set'] is None else s['set']}"
                for s in skipped
            )
            plural = "s" if len(skipped) > 1 else ""
            message += f". Skipped {len(skipped)} empty genome column{plural}: {pairs}"
        self.update_output(message)
        self.broker.publish("dset_metadata_change", dataset.metadata)


_REF_KEYS = {"source", "n", "sha"}


def _set_genes(sets) -> list:
    """The genes of a ``sets`` value, pooled (none for a value not valid)."""
    return [
        g for s in sets or () if isinstance(s, Mapping) for g in s.get("genes") or ()
    ]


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


def _source_problem(component: str, source, table) -> str | None:
    """Why ``source`` does not hold the gene ``table`` given (cannot be
    read, or another sha); None if it does."""
    r = source_holds(source, table)
    if r["error"]:
        return (
            f"The gene table source of {component!r} ({source!r}) cannot be "
            f"read: {r['error']}"
        )
    if not r["ok"]:
        return (
            f"The gene table source of {component!r} ({source!r}) does not hold "
            f"the table given: it has {r['source_n']} rows, sha "
            f"{r['source_sha']}; the table given has {r['table_n']} rows, sha "
            f"{r['table_sha']}"
        )
    return None


def _dev97_sha(source: str, sha: str) -> bool:
    """``sha`` is the one sclab 0.5.0.dev97 and earlier recorded for the
    GTF / GFF3 at ``source``: of its ids as that version read them (a
    ``gene_id=gene:X1`` kept its prefix), not normalized. Such a record
    replays, with today's table (X1)."""
    try:
        return _table_sha(_gtf_genes(source, dev97=True), normalize_ids=False) == sha
    except Exception:
        return False


def _dev98_sha(source: str, sha: str) -> bool:
    """``sha`` is the one sclab 0.5.0.dev98 recorded for the TSV / CSV at
    ``source``: of its columns found by that version's aliases, as named
    only (a ``Gene name`` or ``GENE_ID`` column was not read). Such a record
    replays, with today's table."""
    try:
        table = read_gene_source(source, _dev98=True)
        return table is not None and gene_table_sha(table) == sha
    except Exception:
        return False


def _load_table(component: str, ref: dict, version: str | None = None):
    """The table of a recorded reference, read from its source and checked
    against its sha (also as sclab 0.5.0.dev97 and dev98 read the file:
    then today's table); ``ValueError`` with the reason it cannot be.
    ``version``: the sclab that recorded it, if known (for the message)."""
    source, n, sha = ref["source"], ref["n"], ref["sha"]
    what = f"gene table of {component!r} ({n} rows, {sha})"
    if not source:
        raise ValueError(
            f"The {what} was recorded without its source: run the step again "
            "with the table in 'gene_tables' (and its file in "
            "'gene_table_sources' to record it)"
        )
    try:
        table = _read_source(source)
    except Exception as e:
        raise ValueError(
            f"The {what} cannot be read from {source!r}: {type(e).__name__}: {e}"
        ) from e
    got = gene_table_sha(table)
    if got != sha and not _dev97_sha(source, sha) and not _dev98_sha(source, sha):
        recorded = f" (recorded with sclab {version})" if version else ""
        raise ValueError(
            f"The {what} at {source!r} does not match the recorded table: it "
            f"has {len(table)} rows, sha {got}. The file changed, or this "
            f"sclab version reads it differently{recorded}"
        )
    return table


def _tables_code(tables: dict) -> str:
    """Code setting ``gene_tables``: recorded references read with
    ``read_gene_source`` and checked; one without a source raises."""
    values, recorded, lines = {}, {}, []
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
            values[g] = Name(call("sclab.genomes.read_gene_source", t["source"]))
            recorded[g] = (t["source"], t["sha"])
    lines.append(f"gene_tables = {literal(values)}")
    if recorded:  # today's sha only (a replay also accepts older readings)
        lines += [
            f"for component, (source, sha) in {literal(recorded)}.items():",
            "    got = sclab.genomes.gene_table_sha(gene_tables[component])",
            "    if got != sha:",
            "        raise ValueError(",
            '            f"The gene table of {component!r} at {source!r} does not "',
            '            f"match the recorded table: it has "',
            '            f"{len(gene_tables[component])} rows, sha {got}. The file "',
            '            "changed, or this sclab version reads it differently"',
            "        )",
        ]
    return "\n".join(lines) + "\n"
