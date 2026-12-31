import os
from pathlib import Path

from sclab import gene_sets
from sclab.dataset.processor import ProcessorCore, schema
from sclab.dataset.processor._codegen import ADATA, call
from sclab.dataset.processor.step import ProcessorStepBase
from sclab.dataset.processor.step._step import (
    GENE_KEY,
    _MATCH_COUNTS,
    _gene_key_param,
    _gene_match,
    declare,
)

from ._differential_expression import is_de_result

METHODS = (("ORA (over-representation)", "ora"), ("GSEA (preranked)", "gsea"))
DIRECTIONS = (("Up and down", "both"), ("Up", "up"), ("Down", "down"))
ALTERNATIVES = (("One-sided (enrichment)", "greater"), ("Two-sided", "two-sided"))
RANK_BY = (
    ("sign(logFC) × −log10(p)", "signed_p"),
    ("logFC", "logFC"),
    ("DE score", "score"),
)
ORA_ONLY = ("direction", "padj", "logfc", "alternative")
GSEA_ONLY = ("rank_by", "nperm", "seed")


def _de_results(step, params) -> tuple:
    uns = step.parent.dataset.adata.uns
    return tuple(k for k, v in uns.items() if is_de_result(v))


def _latest_de(step, params) -> str | None:
    keys = _de_results(step, params)
    return keys[-1] if keys else None


def _contrasts(step, params) -> tuple:
    entry = step.parent.dataset.adata.uns.get(params.get("de_key"))
    if not is_de_result(entry) or "contrast" not in entry["table"]:
        return ()
    return tuple(str(c) for c in entry["table"]["contrast"].unique())


def _ora(step, params) -> bool:
    return params.get("method") != "gsea"


def _gsea(step, params) -> bool:
    return params.get("method") == "gsea"


def _lists(step, params) -> bool:
    return params.get("gene_lists") is not None


def _from_de(step, params) -> bool:
    return not _lists(step, params)


def _de_ora(step, params) -> bool:
    return _ora(step, params) and _from_de(step, params)


def _gene_names(genes) -> bool:
    return (
        isinstance(genes, (list, tuple))
        and len(genes) > 0
        and all(isinstance(g, str) for g in genes)
    )


def _listed(step, params) -> tuple[list, bool]:
    """The genes the run lists, pooled: the collections' sets', and with
    gene lists, theirs and a background list's (for "Match on")."""
    genes = [
        g
        for c in params.get("collections") or ()
        if isinstance(c, dict)
        for s in c.get("sets") or ()
        if isinstance(s, dict)
        for g in s.get("genes") or ()
    ]
    if isinstance(lists := params.get("gene_lists"), dict):
        genes += [g for v in lists.values() if _gene_names(v) for g in v]
        if _gene_names(background := params.get("background")):
            genes += background
    return genes, False


class Enrichment(ProcessorStepBase):
    """Gene-set enrichment of a DE result: over-representation (ORA) or
    preranked GSEA, running :func:`sclab.tools.enrichment.ora` or
    :func:`sclab.tools.enrichment.gsea`.

    ``collections`` (a :class:`~sclab.dataset.processor.schema.Data` param:
    a list of :mod:`sclab.gene_sets` collections, set by the app or
    ``Session.run``) are tested against the chosen contrasts of the DE
    result ``de_key``. ORA: the genes with ``padj <= padj`` and ``|logFC| >=
    logfc``, up and/or down, against the genes the contrast tested that are
    annotated; one-sided (default) or two-sided Fisher test. GSEA: the
    tested genes ranked by ``rank_by``, ``nperm`` permutations seeded by
    ``seed``. ``min_size`` / ``max_size`` (0: no maximum) default to 3 / none
    for ORA and 15 / 500 for GSEA. An OBO file (``ontology_path``) gives the
    ``leaf`` flag of GO sets.

    With ``gene_lists`` (a ``Data`` param, ``{name: [genes]}``) ORA tests
    those lists instead, within ``background`` (``"annotated"``, the default,
    ``"all"`` or a list of genes); ``de_key``, ``contrasts``, ``direction``,
    ``padj`` and ``logfc`` are ignored. GSEA takes no gene lists.

    ``gene_key`` ("Match on"): the ``var`` column the sets, lists and
    background match on, None the var_names (a DE result's genes are
    var_names either way); by default the one most of their genes match
    (see :func:`sclab.gene_sets.match_key`).

    The table goes to ``adata.uns["enrichment[_<name>]"]`` (``{"params",
    "table"}``, as DE results) and the results registry; the history records
    the params, with ``gene_key`` as chosen (an entry recorded without it
    replays on the var_names), ``n_listed`` and ``n_matched`` (the distinct
    genes listed, and those found; the run's message names the columns that
    would match when none does), and the generated code calls the library
    function (``key=`` when ``gene_key`` is set).
    """

    parent: ProcessorCore
    name: str = "enrichment"
    description: str = "Enrichment"
    _informational_params = _MATCH_COUNTS
    title = "Gene-set enrichment"
    background = True
    params = [
        schema.Choice("method", "Method", METHODS, "ora"),
        schema.Data(
            "collections",
            "Gene-set collections",
            help="Collections to test: [{'id', 'name', 'source', 'sets'}]",
        ),
        schema.Data(
            "gene_lists",
            "Gene lists",
            help="ORA of these lists instead of a DE result: {name: [genes]}",
        ),
        schema.Data(
            "background",
            "Background",
            "annotated",
            help="Gene lists only: 'annotated', 'all' or a list of genes",
            visible=_lists,
            omit_hidden=True,
        ),
        _gene_key_param(_listed),
        schema.Choice(
            "de_key",
            "DE result",
            _de_results,
            _latest_de,
            visible=_from_de,
            omit_hidden=True,
        ),
        schema.Choice(
            "contrasts",
            "Contrasts",
            _contrasts,
            (),
            multiple=True,
            rows=5,
            help="None selected: all",
            visible=_from_de,
            omit_hidden=True,
        ),
        schema.Choice(
            "direction", "Genes", DIRECTIONS, "both", visible=_de_ora, omit_hidden=True
        ),
        schema.Float(
            "padj", "Max padj", 0.05, min=0.0, visible=_de_ora, omit_hidden=True
        ),
        schema.Float(
            "logfc", "Min |logFC|", 1.0, min=0.0, visible=_de_ora, omit_hidden=True
        ),
        schema.Choice(
            "alternative",
            "Test",
            ALTERNATIVES,
            "greater",
            visible=_ora,
            omit_hidden=True,
        ),
        schema.Choice(
            "rank_by", "Rank by", RANK_BY, "signed_p", visible=_gsea, omit_hidden=True
        ),
        schema.Int(
            "nperm", "Permutations", 10000, min=100, visible=_gsea, omit_hidden=True
        ),
        schema.Int("seed", "Seed", 0, visible=_gsea, omit_hidden=True),
        schema.Int(
            "min_size",
            "Min set size",
            schema.Source(lambda step, p: 15 if _gsea(step, p) else 3, "min_size"),
            min=1,
        ),
        schema.Int(
            "max_size",
            "Max set size",
            schema.Source(lambda step, p: 500 if _gsea(step, p) else 0, "max_size"),
            min=0,
            help="0: no maximum",
        ),
        schema.Float("alpha", "q_global <", 0.05, min=0.0),
        schema.File(
            "ontology_path",
            "Ontology",
            (".obo", ".obo.gz"),
            kind="ontology",
            what="Ontology",
            help="Optional: a GO OBO file, for the leaf flag",
        ),
        schema.Text("name", "Name", ""),
    ]

    def validate(self, params: dict) -> str | None:
        uns = self.parent.dataset.adata.uns
        collections = params.get("collections")
        if not collections:
            return "Choose the gene-set collections to test"
        try:
            for c in collections:
                gene_sets.validate(c)
        except ValueError as e:
            return str(e)
        if not any(isinstance(c, dict) and "sets" in c for c in collections):
            return "Pass collections ({'id', 'name', 'source', 'sets'}), not sets"
        path = params.get("ontology_path")
        if path and not os.path.isfile(path):
            return f"Ontology '{Path(path).name}' not found"
        gene_lists = params.get("gene_lists")
        if gene_lists is not None:
            if _gsea(self, params):
                return "Gene lists are tested by ORA only: GSEA ranks a DE result"
            if not (
                isinstance(gene_lists, dict)
                and gene_lists
                and all(map(_gene_names, gene_lists.values()))
            ):
                return "Gene lists must be {name: [genes]}, none of them empty"
            background = params.get("background")
            if not (
                background in (None, "annotated", "all") or _gene_names(background)
            ):
                return "Background must be 'annotated', 'all' or a list of genes"
            return None
        key = params.get("de_key")
        if key is None:
            return "Run Differential Expression first"
        if not is_de_result(uns.get(key)):
            return f"No DE result {key!r} in the data"
        table = uns[key]["table"]
        if _ora(self, params) and len(table) and table["padj"].isna().all():
            return f"{key!r} has no adjusted p-values: use GSEA ranked by logFC"
        method = uns[key]["params"].get("method")
        if params.get("rank_by") == "score" and method == "pseudobulk_edger":
            return "edgeR's score (F) has no sign: rank by p-value or logFC"
        return None

    def tool(self, params: dict) -> str:
        return f"Python · sclab.tools.enrichment.{params.get('method') or 'ora'}"

    def _key_added(self, name: str | None) -> str:
        """``enrichment[_{name}]``, numbered if already in uns."""
        key = f"enrichment_{name}" if name else "enrichment"
        uns = self.parent.dataset.adata.uns
        if key in uns:
            key = f"{key}_{sum(k.startswith(key) for k in uns) + 1}"
        return key

    def resolved_params(self, params: dict) -> dict:
        resolved = super().resolved_params(params)
        resolved["collections"] = list(resolved.get("collections") or ())
        resolved["key_added"] = self._key_added(resolved.get("name"))
        self._recorded = resolved  # the run adds n_listed, n_matched
        return resolved

    @staticmethod
    def _call(params: dict) -> tuple[str, dict]:
        """The library function and its keyword arguments, for recorded ``params``."""
        method = params.get("method") or "ora"
        if params.get("gene_lists") is not None:
            kwargs = {
                "gene_lists": params["gene_lists"],
                "background": params.get("background") or "annotated",
                "alternative": params["alternative"],
            }
        else:
            contrasts = list(params.get("contrasts") or ()) or None
            kwargs = {"de_key": params["de_key"], "contrasts": contrasts}
            names = ORA_ONLY if method == "ora" else GSEA_ONLY
            kwargs.update({k: params[k] for k in names if k in params})
        kwargs["min_size"] = params["min_size"]
        kwargs["max_size"] = params["max_size"] or None
        if params.get("ontology_path"):
            kwargs["ontology"] = params["ontology_path"]
        kwargs["alpha"] = params["alpha"]
        kwargs["key_added"] = params["key_added"]
        if params.get(GENE_KEY) is not None:
            kwargs["key"] = params[GENE_KEY]
        return f"sclab.tools.enrichment.{method}", kwargs

    def to_code(self, params: dict) -> str:
        func, kwargs = self._call(params)
        return call(func, ADATA, params["collections"], **kwargs)

    @staticmethod
    def inputs(params: dict, adata) -> list[dict]:
        return declare(uns=params.get("de_key"), var=[params.get(GENE_KEY)])

    @staticmethod
    def outputs(params: dict, adata) -> list[dict]:
        key = params.get("key_added")
        if not key:
            return []
        method = "GSEA" if params.get("method") == "gsea" else "ORA"
        title = f"Enrichment ({method})"
        if names := params.get("gene_lists") or params.get("contrasts"):
            title += ": " + ", ".join(map(str, names))
        location = {"uns": key, "table": "table"}
        return [{"kind": "table", "location": location, "title": title}]

    @staticmethod
    def results_view(adata, result):
        from sclab.dataset.processor.viewers import Table

        table = adata.uns[result["location"]["uns"]]["table"]
        name = f"{result['location']['uns']}.csv"
        return Table(table, title=result["title"], download_name=name)

    def function(
        self,
        method: str = "ora",
        collections: list | None = None,
        gene_lists: dict | None = None,
        background: str | list | None = None,
        de_key: str | None = None,
        contrasts=(),
        direction: str = "both",
        padj: float = 0.05,
        logfc: float = 1.0,
        alternative: str = "greater",
        rank_by: str = "signed_p",
        nperm: int = 10000,
        seed: int = 0,
        min_size: int = 3,
        max_size: int = 0,
        alpha: float = 0.05,
        ontology_path: str | None = None,
        name: str = "",
        gene_key: str | None = None,
    ):
        from sclab.tools import enrichment

        params = {
            "method": method,
            "gene_lists": gene_lists,
            "background": background,
            "de_key": de_key,
            "contrasts": contrasts,
            "direction": direction,
            "padj": padj,
            "logfc": logfc,
            "alternative": alternative,
            "rank_by": rank_by,
            "nperm": nperm,
            "seed": seed,
            "min_size": min_size,
            "max_size": max_size,
            "alpha": alpha,
            "ontology_path": ontology_path,
            "key_added": self._key_added(name),
            GENE_KEY: gene_key,
        }
        func, kwargs = self._call(params)
        fn = getattr(enrichment, func.rsplit(".", 1)[1])
        recorded = getattr(self, "_recorded", {})
        listed = {"collections": collections, "gene_lists": gene_lists,
                  "background": background}  # fmt: skip
        adata = self.parent.dataset.adata
        counts, note = _gene_match(adata, _listed(self, listed)[0], gene_key)
        table = yield from self.compute(fn, list(collections or ()), **kwargs)
        recorded.update(counts)
        n = int(table["significant"].sum())
        message = f"{len(table)} tests, {n} significant"
        self.update_output(f"{message}. {note}" if note else message)
