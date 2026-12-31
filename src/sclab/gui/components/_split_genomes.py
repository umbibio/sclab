from pandas.api.types import is_object_dtype, is_string_dtype

from sclab._gene_annotation import (
    GENE_GENOME,
    NAME_COLUMNS,
    SPLIT_KEY,
    SPLIT_ON_CONFLICT,
    _split_target,
    split_genomes,
)
from sclab._io import UNS_KEY
from sclab.dataset.processor import ProcessorCore, schema
from sclab.dataset.processor._codegen import ADATA, call
from sclab.dataset.processor.step import ProcessorStepBase
from sclab.dataset.processor.step._step import declare
from sclab.genomes import _as_registry, _genome_codes, detect_prefixes

NO_SPLIT = "No genome prefixes found: the gene names need no split"


def _genome_columns(step, params) -> dict:
    var = step.parent.dataset.adata.var
    text = (is_object_dtype, is_string_dtype, lambda s: s.dtype == "category")
    return {"none (match the prefixes)": None} | {
        c: c for c in var.columns if any(f(var[c]) for f in text)
    }


def _id_columns(step, params) -> dict:
    columns = _genome_columns(step, params)
    del columns["none (match the prefixes)"]
    return {"auto (gene_ids if prefixed as the names)": "auto",
            "none (the gene names)": None} | columns  # fmt: skip


def _default_genome_column(step, params):
    return "genome" if "genome" in step.parent.dataset.adata.var.columns else None


def prefill(rows: list[dict], registry=None) -> dict:
    """The ``prefixes`` param for :func:`~sclab.genomes.detect_prefixes`'
    rows: a prefix with a registry genome -> ``{"genome": <id>, "code": <its
    code>}`` (``Homo_sapiens.GRCh38``, ``Pfalciparum3D7``; an organism-level
    genome has none: the prefix without its separator), any other prefix ->
    ``{"genome": None, "code": <the prefix without its separator>}``, the
    genes without a prefix (``""``) -> None."""
    genomes = {g["id"]: g for g in _as_registry(registry).genomes}
    out = {}
    for row in rows:
        p = row["prefix"]
        if not row["needs_split"]:
            out[p] = None
            continue
        codes = _genome_codes(genomes[row["genome"]]) if row["genome"] else []
        code = codes[0] if codes else p.rstrip("_-")
        out[p] = {"genome": row["genome"], "code": code}
    return out


def _detected(step, params) -> dict:
    """``prefixes``' default: :func:`prefill` of the detected prefixes,
    cached per gene names, genome column, reference and registry."""
    adata = step.parent.dataset.adata
    column = params.get("genome_column")
    values = adata.var[column] if column in adata.var.columns else None
    reference, registry = params.get("reference"), params.get("registry")
    key = (id(adata.var_names), id(values), repr(reference), repr(registry))
    cached = step.__dict__.get("_detected")
    if cached is None or cached[0] != key:
        var = None if values is None else values.to_frame("genome")
        try:
            rows = detect_prefixes(adata.var_names, registry, var, reference)
            mapping = prefill(rows, registry)
        except (ValueError, KeyError, TypeError):  # e.g. an unknown reference
            mapping = {}
        step.__dict__["_detected"] = cached = (key, mapping)
    return dict(cached[1])


class SplitGenomes(ProcessorStepBase):
    """Split the genome prefixes of a combined reference (``GRCh38_ENSG…``,
    ``Pf_PF3D7_…``) off the gene names into ``var["gene_id"]`` and
    ``var["gene_genome"]``, the columns sclab-reads writes.

    A thin wrapper over :func:`~sclab.tools.annotate.split_genomes`.
    ``prefixes`` (a :class:`~sclab.dataset.processor.schema.Data` param, set by
    the app or ``Session.run``) maps each prefix to ``{"genome", "code"}``,
    ``"extra"`` or None (not a prefix), or a genome's code or id as a plain
    string (looked up in ``registry``, recorded as ``{"genome", "code"}``);
    by default the prefixes
    :func:`~sclab.genomes.detect_prefixes` finds (with ``genome_column``,
    ``reference`` and ``registry``), each mapped by :func:`prefill`. A run
    records the mapping, ``genome_entries`` (``{genome id: its registry entry}``
    of the genomes mapped, as the registry had them, so a replay does not need
    that registry), and the summary's ``rows``, ``counts``, ``n_unmapped``,
    ``n_extra``, ``duplicates``, ``n_id_fallback``, ``name_source`` and
    ``added`` (``gene_name`` among them when ``name_column``, the default,
    wrote it; not over a name column ``var`` has, unless that one is
    prefixed). ``id_column`` is recorded as the column used (None: the
    names), so ``"auto"`` replays as it resolved. The code calls
    ``split_genomes`` with the mapping and ``id_column`` (and
    ``name_column=False`` if so; an entry recorded without ``name_column``
    or ``id_column`` replays without them, as it ran). A hidden step: not in
    the step list and not in any built-in workflow; run it with
    ``Session.run`` or by replaying a History.
    """

    parent: ProcessorCore
    name: str = "split_genomes"
    description: str = "Split Genomes"
    title = "Split genomes"
    hidden = True
    lazy_ok = True  # adds var columns only

    run_button_description = "Split genomes"
    params = [
        schema.Choice(
            "genome_column",
            "Genome column",
            _genome_columns,
            _default_genome_column,
            help="A var column naming each gene's genome (Cell Ranger's 'genome')",
        ),
        schema.Choice(
            "id_column",
            "Gene id column",
            _id_columns,
            "auto",
            help="A var column of unique gene ids prefixed as the names "
            "(Cell Ranger's 'gene_ids'), for var['gene_id']",
        ),
        schema.Data("reference", "Reference", help="A reference id, for detection"),
        schema.Data("registry", "Genome registry", help="The registry the id is in"),
        schema.Data(
            "prefixes",
            "Prefixes",
            default=_detected,
            help='{prefix: {"genome": id, "code": code} | code | "extra" | None}',
        ),
        schema.Bool(
            "name_column",
            "Gene name column",
            True,
            help="Also write var['gene_name'], the names without their prefix, "
            "unless var has a name column",
        ),
        schema.Choice(
            "on_conflict",
            "If gene_id / gene_genome exist",
            SPLIT_ON_CONFLICT,
            "error",
        ),
    ]

    def validate(self, params: dict) -> str | None:
        prefixes = params.get("prefixes")
        if not isinstance(prefixes, dict):
            return "Set 'prefixes': {prefix: target}"
        try:
            targets = [_split_target(p, v) for p, v in prefixes.items()]
        except ValueError as e:
            return str(e)
        if all(t is None for t in targets):
            return NO_SPLIT if set(prefixes) <= {""} else "Map a prefix to a genome"
        var = self.parent.dataset.adata.var
        existing = [c for c in ("gene_id", GENE_GENOME) if c in var.columns]
        if existing and params.get("on_conflict", "error") == "error":
            return (
                f"adata.var already has {' and '.join(existing)}: choose "
                "'replace' to overwrite, or 'skip' to write nothing"
            )
        return None

    def tool(self, params: dict) -> str:
        return "Python · sclab.tools.annotate.split_genomes"

    def replay_params(self, params: dict) -> dict:
        # recorded before name_column / id_column existed: it wrote no
        # gene_name, and gene_id from var_names
        return {"name_column": False, "id_column": None, **params}

    def resolved_params(self, params: dict) -> dict:
        resolved = super().resolved_params(params)
        if isinstance(prefixes := resolved.get("prefixes"), dict):
            resolved["prefixes"] = {  # plain strings -> {"genome", "code"}
                p: _split_target(p, v, resolved.get("registry"))
                if isinstance(v, str) and v
                else v
                for p, v in prefixes.items()
            }
        if resolved.get("genome_entries") is None:  # a replay passes the recorded
            registry = _as_registry(resolved.get("registry"))
            genomes = {g["id"]: g for g in registry.genomes}
            ids = {
                t["genome"]
                for t in (resolved.get("prefixes") or {}).values()
                if isinstance(t, dict) and t.get("genome")
            }
            resolved["genome_entries"] = {i: genomes.get(i) for i in sorted(ids)}
        self._recorded = resolved  # the run adds its summary
        return resolved

    def to_code(self, params: dict) -> str:
        kwargs = {"genome_column": params.get("genome_column")}
        kwargs = {k: v for k, v in kwargs.items() if v is not None}
        kwargs["id_column"] = params.get("id_column")  # missing: recorded before it
        if not params.get("name_column", False):  # missing: recorded before it
            kwargs["name_column"] = False
        return call(
            "sclab.tools.annotate.split_genomes",
            ADATA,
            params["prefixes"],
            **kwargs,
            on_conflict=params["on_conflict"],
        )

    @staticmethod
    def inputs(params: dict, adata) -> list[dict]:
        # existing gene_genome: its extra genes keep their tag (and gene_id);
        # replace also reads which of them an earlier split made
        tags, record = [], None
        if GENE_GENOME in adata.var.columns:
            tags = [GENE_GENOME, "gene_id"]
            if params.get("on_conflict") == "replace":
                record = f"{UNS_KEY}/{SPLIT_KEY}"
                if "gene_extra_flag" in adata.var.columns:
                    tags.append("gene_extra_flag")
        if params.get("name_column", True) and "gene_name" in adata.var.columns:
            record = f"{UNS_KEY}/{SPLIT_KEY}"  # an earlier split's gene_name?
        # an explicit id column (as recorded) is required; "auto" and the name
        # columns are read only if there
        id_column = params.get("id_column")
        id_column = None if id_column == "auto" else id_column
        return declare(var=[params.get("genome_column"), id_column, *tags], uns=record)

    @staticmethod
    def outputs(params: dict, adata) -> list[dict]:
        added = params.get("added")
        if added == []:  # skipped
            return []
        if added is None:  # before a run
            added = ["gene_id", GENE_GENOME]
            names = [c for c in NAME_COLUMNS if c in adata.var.columns]
            if params.get("name_column", True) and not names:
                added.append("gene_name")
        location = {"var": list(added)}
        return [
            {"kind": "var_columns", "location": location, "title": "Genomes"},
            {"location": {"uns": f"{UNS_KEY}/{SPLIT_KEY}"}},
        ]

    def function(
        self,
        prefixes: dict | None = None,
        genome_column: str | None = None,
        reference=None,
        registry=None,
        on_conflict: str = "error",
        genome_entries: dict | None = None,
        name_column: bool = True,
        id_column: str | None = "auto",
    ):
        adata = self.parent.dataset.adata
        recorded = getattr(self, "_recorded", {})
        # as recorded: strings already resolved against the step's registry
        prefixes = recorded.get("prefixes", prefixes)
        summary = split_genomes(
            adata,
            prefixes,
            genome_column=genome_column,
            id_column=id_column,
            name_column=name_column,
            on_conflict=on_conflict,
        )
        keys = ("rows", "counts", "n_unmapped", "n_extra", "duplicates", "added")
        keys += ("id_column", "n_id_fallback", "name_source")  # the column used
        recorded.update({k: summary[k] for k in keys})
        counts = ", ".join(f"{n:,} {c}" for c, n in summary["counts"].items())
        message = f"{counts or 'no genome'}; {summary['n_unmapped']:,} unmapped"
        if summary["id_column"]:
            message += f"; gene_id from {summary['id_column']}"
            if n := summary["n_id_fallback"]:
                message += f" ({n:,} from the names)"
        if summary["name_source"]:
            message += f"; gene_name from {summary['name_source']}"
        if (n := summary["duplicates"]["n"]) > 0:
            message += f"; {n:,} genes share a gene_id"
        if summary["name_column"] and summary["name_column"] != "gene_name":
            message += f"; {summary['name_column']}"
        if not summary["added"]:
            message = f"Skipped: gene_id / gene_genome exist. {message}"
        self.update_output(message)
        self.broker.publish("dset_var_dataframe_change", adata.var)
