"""Gene-set enrichment of gene lists: over-representation (ORA) and preranked
GSEA, against :mod:`sclab.gene_sets` collections.

Both return one long table (:data:`COLUMNS`, one row per gene list and set)
and store it, with the run's parameters, as ``adata.uns[key_added] =
{"params": ..., "table": ...}``, the way :func:`sclab.tools.de` stores its
table.

Genes are matched to ``adata.var_names`` (or the ``var`` column ``key``) as
:func:`sclab.gene_sets.match` does (version suffixes stripped on both sides);
tables list var_names either way.

ORA follows the GO enrichment method of the *T. gondii* GRN paper (the lab's
``tgrn.enrichment``, run with GOATOOLS): Fisher's exact test per list and set
within the list's background, BH within each list and collection (``q``) and
over all the call's tests of the same direction (``q_global``), and a leaf
flag. GOATOOLS: Klopfenstein et al. (2018), Scientific Reports 8, 10872,
https://doi.org/10.1038/s41598-018-28948-z (BSD-2-Clause; no code copied).

GSEA is the preranked weighted Kolmogorov-Smirnov running sum of Subramanian
et al. (2005), PNAS 102, 15545-15550, https://doi.org/10.1073/pnas.0506580102,
with weight p = 1, and the gene-set permutations, normalisation and p-values of
fgsea's simple mode: Korotkevich et al. (2016, revised 2021), bioRxiv,
https://doi.org/10.1101/060012 (fgsea, MIT license: the formulas of
``fgseaSimple`` and ``calcGseaStat`` are reproduced in numpy, no code copied).

numpy, scipy and pandas only (Pyodide-safe).
"""

import numpy as np
import pandas as pd

from .. import gene_sets as _gene_sets
from .._citations import record_citations

__all__ = ["COLUMNS", "gsea", "ora"]

# The columns of the table. ``genes`` and ``leading_edge`` are lists of var_names
# in the returned DataFrame, but ``";"``-joined strings ("" when missing) in the
# copy stored in ``adata.uns[key_added]["table"]``: h5ad cannot store list
# columns. Split them back with ``table["genes"].map(lambda v: v.split(";") if v
# else [])``.
COLUMNS = [
    "method",
    "list",
    "direction",
    "effect",
    "collection",
    "set_id",
    "set_name",
    "k",
    "n",
    "K",
    "N",
    "size",
    "odds_ratio",
    "ES",
    "NES",
    "p",
    "q",
    "q_global",
    "significant",
    "leaf",
    "genes",
    "leading_edge",
    "rank_metric",
]
_CATEGORIES = ["method", "list", "direction", "effect", "collection", "rank_metric"]
_COUNTS = ["k", "n", "K", "N", "size"]
_FLOATS = ["odds_ratio", "ES", "NES", "p", "q", "q_global"]
_GENE_LISTS = ["genes", "leading_edge"]
SEPARATOR = ";"  # list columns as stored in adata.uns (h5ad stores no lists)
RANK_METRICS = ("signed_p", "logFC", "score")
_MAX_ELEMENTS = 4_000_000  # random keys per permutation batch (32 MB)


# -- shared -------------------------------------------------------------------


def _bh(p) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (``scipy.stats.false_discovery_control``)."""
    from scipy.stats import false_discovery_control

    p = np.asarray(p, dtype=float)
    return false_discovery_control(p) if p.size else p


def _collections(collections) -> list[dict]:
    if isinstance(collections, dict):
        collections = [collections]
    collections = list(collections)
    if not collections:
        raise ValueError("Pass at least one gene-set collection")
    for c in collections:
        _gene_sets.validate(c)
    ids = [c["id"] for c in collections]
    if len(set(ids)) < len(ids):
        raise ValueError(f"Collection ids are repeated: {ids}")
    return collections


def _incidence(collections: list[dict], var_names, ids=None):
    """The sets (``[(collection, set)]``) and a sparse sets x var_names 0/1
    matrix of their genes, matched as :func:`sclab.gene_sets.match` does
    (to ``ids``, one per var_name, if given)."""
    from scipy import sparse

    from .._gene_annotation import _strip_version

    sets = [(c, s) for c in collections for s in c["sets"]]
    rows = np.repeat(np.arange(len(sets)), [len(s["genes"]) for _, s in sets])
    genes = pd.Index([g for _, s in sets for g in s["genes"]], dtype=object)
    keys = var_names if ids is None else ids
    names = pd.Index([str(v) for v in keys], dtype=object)
    left = pd.DataFrame({"row": rows, "key": np.asarray(_strip_version(genes))})
    right = pd.DataFrame(
        {"col": np.arange(len(names)), "key": np.asarray(_strip_version(names))}
    )
    pairs = left.merge(right, on="key")[["row", "col"]].drop_duplicates()
    S = sparse.csr_matrix(
        (np.ones(len(pairs), dtype=np.int64), (pairs["row"], pairs["col"])),
        shape=(len(sets), len(names)),
    )
    S.sort_indices()
    return sets, S


def _ontology(ontology):
    if ontology is None or isinstance(ontology, _gene_sets.Ontology):
        return ontology
    return _gene_sets.read_obo(ontology)


def _de_entry(adata, de_key: str) -> tuple[pd.DataFrame, dict]:
    entry = adata.uns.get(de_key)
    if not (isinstance(entry, dict) and "table" in entry and "params" in entry):
        raise ValueError(f"adata.uns[{de_key!r}] is not a result of sclab.tools.de")
    return entry["table"], entry["params"]


def _contrasts(table: pd.DataFrame, contrasts):
    """``(list name, rows)`` per contrast (and cell identity) of a DE table."""
    if contrasts is not None:
        contrasts = [contrasts] if isinstance(contrasts, str) else list(contrasts)
        if unknown := sorted(set(contrasts) - set(table["contrast"])):
            raise ValueError(f"Contrast(s) {unknown} not in the DE table")
        table = table[table["contrast"].isin(contrasts)]
    if "cell_identity" not in table:
        for name, rows in table.groupby("contrast", sort=False, observed=True):
            yield str(name), rows
        return
    groups = table.groupby(["cell_identity", "contrast"], sort=False, observed=True)
    for (cid, name), rows in groups:
        yield f"{cid}: {name}", rows


def _names(contrasts) -> list[str] | None:
    if contrasts is None:
        return None
    return [contrasts] if isinstance(contrasts, str) else [str(c) for c in contrasts]


def _positions(adata, genes) -> np.ndarray:
    pos = adata.var_names.get_indexer(pd.Index(genes).astype(str))
    return pos[pos >= 0]


def _mask(n: int, pos) -> np.ndarray:
    out = np.zeros(n, dtype=bool)
    out[pos] = True
    return out


def _key(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    """One string per row naming its group of ``columns`` (missing values too)."""
    return (
        df[columns]
        .astype(object)
        .where(df[columns].notna(), "")
        .agg("\x1f".join, axis=1)
    )


def _finish(
    rows: list[dict],
    alpha: float,
    ontology,
    terms: list,
) -> pd.DataFrame:
    """The table: ``q`` per list x collection, ``q_global`` per effect,
    ``significant`` and ``leaf``; dtypes that h5ad stores."""
    df = pd.DataFrame(rows, columns=COLUMNS)
    if df.empty:
        df["q"], df["q_global"] = [], []
    else:
        p = df["p"].astype(float)
        df["q"] = p.groupby(_key(df, ["list", "direction", "collection"])).transform(
            _bh
        )
        df["q_global"] = p.groupby(_key(df, ["effect"])).transform(_bh)
    df["significant"] = (df["q_global"] < alpha).astype(bool)
    df["leaf"] = _leaf(df, pd.Series(terms, dtype=object), ontology)
    for c in _CATEGORIES:
        df[c] = pd.Categorical(df[c].astype(object))
    for c in _COUNTS:
        df[c] = pd.array(df[c].astype(object), dtype="Int64")
    for c in _FLOATS:
        df[c] = df[c].astype(float)
    for c in _GENE_LISTS:  # missing: None, not NaN
        df[c] = pd.Series(
            [v if isinstance(v, list) else None for v in df[c]], dtype=object
        )
    df["set_id"] = df["set_id"].astype(str)
    df["set_name"] = df["set_name"].astype(str)
    return df


def _leaf(df: pd.DataFrame, terms: pd.Series, ontology) -> pd.array:
    """Significant, and no significant descendant term in the same list (and
    effect). NA without an ontology, and for sets without a GO term."""
    leaf = pd.array([pd.NA] * len(df), dtype="boolean")
    if ontology is None or df.empty:
        return leaf
    has_term = terms.notna().to_numpy()
    leaf[has_term] = False
    family = df["significant"].to_numpy() & has_term
    sub = df[family]
    for _, idx in sub.groupby(
        _key(sub, ["list", "direction", "effect"])
    ).groups.items():
        found = set(terms[idx])
        covered = set().union(*(ontology.ancestors(t) for t in found))
        for i in idx:
            leaf[i] = terms[i] not in covered
    return leaf


def _term(gene_set: dict) -> str | None:
    source = gene_set["source"]
    return source.get("term") if source.get("kind") == "gaf" else None


def _store(adata, key_added, df: pd.DataFrame, params: dict) -> None:
    """``adata.uns[key_added]``: the params and the table, its list columns
    joined with ``;`` (h5ad stores no list-valued columns)."""
    if key_added is None:
        return
    stored = df.copy()
    for c in _GENE_LISTS:
        stored[c] = [SEPARATOR.join(v) if v is not None else "" for v in df[c]]
    adata.uns[key_added] = {"params": params, "table": stored}


def _collections_record(collections: list[dict]) -> dict:
    out = {}
    for c in collections:
        record = {"name": c["name"], "n_sets": len(c["sets"])}
        if release := c["source"].get("go_release"):
            record["go_release"] = release
        if gaf := c["source"].get("gaf"):
            record["gaf"] = gaf
        out[c["id"]] = record
    return out


def _cite(adata, collections: list[dict], *keys: str) -> None:
    go = any(c["source"]["kind"] == "gaf" for c in collections)
    go_keys = ("gene_ontology", "gene_ontology_2023") if go else ()
    record_citations(adata, *keys, "benjamini1995", *go_keys)


def _versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for package in ("sclab", "numpy", "scipy", "pandas"):
        try:
            out[package] = version(package)
        except PackageNotFoundError:
            pass
    return out


# -- ORA ----------------------------------------------------------------------


def _de_lists(adata, de_key, contrasts, direction, padj, logfc, annotated):
    table, _ = _de_entry(adata, de_key)
    if table["padj"].isna().all() and len(table):
        raise ValueError(
            f"adata.uns[{de_key!r}] has no adjusted p-values (logreg gives none): "
            "pass gene_lists, or use gsea with rank_by='logFC' or 'score'"
        )
    directions = ("up", "down") if direction == "both" else (direction,)
    lists = []
    for name, rows in _contrasts(table, contrasts):
        pos = adata.var_names.get_indexer(rows["gene"].astype(str))
        ok = pos >= 0
        rows, pos = rows[ok], pos[ok]
        bg = _mask(adata.n_vars, pos) & annotated
        lfc = rows["logFC"].to_numpy(dtype=float)
        called = (rows["padj"].to_numpy(dtype=float) <= padj) & (np.abs(lfc) >= logfc)
        for d in directions:
            hits = called & ((lfc > 0) if d == "up" else (lfc < 0))
            lists.append((name, d, _mask(adata.n_vars, pos[hits]), bg))
    return lists


def _explicit_lists(adata, gene_lists: dict, background, annotated, ids=None):
    if isinstance(background, str):
        if background == "annotated":
            bg = annotated
        elif background == "all":
            bg = np.ones(adata.n_vars, dtype=bool)
        else:
            raise ValueError(
                "background must be 'annotated', 'all' or a list of genes, "
                f"got {background!r}"
            )
    else:
        matched = _gene_sets.match(background, adata.var_names, ids)["matched"]
        bg = _mask(adata.n_vars, _positions(adata, matched))
    lists = []
    for name, genes in gene_lists.items():
        matched = _gene_sets.match(genes, adata.var_names, ids)["matched"]
        lists.append(
            (str(name), None, _mask(adata.n_vars, _positions(adata, matched)), bg)
        )
    return lists


def _fisher(k, K, n: int, N: int, alternative: str):
    """Fisher's exact test of the tables ``[[k, n - k], [K - k, N - K - n + k]]``
    (arrays ``k``, ``K``): ``(odds_ratio, p)`` as ``scipy.stats.fisher_exact``
    gives them.

    ``"greater"``: ``hypergeom.sf(k - 1, N, K, n)``. ``"two-sided"``: a
    vectorised port of ``scipy.stats.fisher_exact``'s 2x2 two-sided
    algorithm (scipy 1.11-1.18, ``scipy/stats/_stats_py.py`` and
    ``_binomtest.py``'s binary search; BSD-3-Clause, Copyright (c) 2001-2002
    Enthought, Inc. 2003, SciPy Developers): the probability of the tables
    no more likely than the observed one (relative tolerance 1e-14), the
    same floats as calling it per table.
    """
    from scipy.stats import hypergeom

    k, K = np.asarray(k, dtype=np.int64), np.asarray(K, dtype=np.int64)
    b, c, d = n - k, K - k, N - K - n + k
    empty = (K == 0) | (K == N) | (n == 0) | (n == N)  # a zero margin
    with np.errstate(divide="ignore", invalid="ignore"):
        odds = np.where((c > 0) & (b > 0), k * d / (b * c), np.inf)
    odds[empty] = np.nan
    if alternative == "greater":
        return odds, np.where(empty, 1.0, hypergeom.sf(k - 1, N, K, n))

    def pmf(x):  # scipy's argument order: (x, n1 + n2, n1, n)
        return hypergeom.pmf(x, N, n, K)

    def search(a, value, lo, hi):  # the largest i in [lo, hi] with a(i) <= value
        lo, hi = lo.copy(), hi.copy()
        while np.any(lo < hi):
            mid = lo + (hi - lo) // 2
            at = a(mid)
            lt, gt, eq = at < value, at > value, at == value
            lo[lt], hi[gt] = mid[lt] + 1, mid[gt] - 1
            lo[eq], hi[eq] = mid[eq], mid[eq]
        return np.where(a(lo) <= value, lo, lo - 1)

    mode = ((K + 1) * (n + 1) / (N + 2)).astype(np.int64)
    pexact, pmode = pmf(k), pmf(mode)
    gamma = 1 + 1e-14
    with np.errstate(divide="ignore", invalid="ignore"):
        at_mode = np.abs(pexact - pmode) / np.maximum(pexact, pmode) <= 1e-14
    p = np.ones(len(k))
    low = ~empty & ~at_mode & (k < mode)
    if low.any():
        i = np.flatnonzero(low)
        kk, KK, ex = k[i], K[i], pexact[i] * gamma
        p[i] = hypergeom.cdf(kk, N, n, KK)
        far = ~(hypergeom.pmf(KK, N, n, KK) > ex)
        j = i[far]
        guess = search(lambda x: -hypergeom.pmf(x, N, n, K[j]), -ex[far], mode[j], K[j])
        p[j] += hypergeom.sf(guess, N, n, K[j])
    high = ~empty & ~at_mode & (k >= mode)
    if high.any():
        i = np.flatnonzero(high)
        kk, KK, ex = k[i], K[i], pexact[i] * gamma
        p[i] = hypergeom.sf(kk - 1, N, n, KK)
        far = ~(hypergeom.pmf(0, N, n, KK) > ex)
        j = i[far]
        guess = search(
            lambda x: hypergeom.pmf(x, N, n, K[j]),
            ex[far],
            np.zeros(len(j), np.int64),
            mode[j],
        )
        p[j] += hypergeom.cdf(guess, N, n, K[j])
    return odds, np.minimum(p, 1.0)


def ora(
    adata,
    collections,
    *,
    de_key: str | None = None,
    contrasts: str | list[str] | None = None,
    direction: str = "both",
    padj: float = 0.05,
    logfc: float = 1.0,
    gene_lists: dict | None = None,
    background=None,
    alternative: str = "greater",
    min_size: int = 3,
    max_size: int | None = None,
    ontology=None,
    alpha: float = 0.05,
    key_added: str | None = "enrichment",
    key: str | None = None,
) -> pd.DataFrame:
    """Over-representation analysis: Fisher's exact test of each gene list
    against each gene set, within the list's background.

    Parameters
    ----------
    adata
        The dataset: its ``var_names`` are the genes, and its ``uns`` holds
        the DE result and receives the table.
    collections
        A :mod:`sclab.gene_sets` collection or a list of them (ids unique).
    de_key
        The ``adata.uns`` key of a :func:`sclab.tools.de` result to take the
        gene lists from (default ``"differential_expression"`` when no
        ``gene_lists`` are given).
    contrasts
        DE result: the contrast(s) to test; None (default): all. With a cell
        identity, each identity's contrast is a list ``"<identity>:
        <contrast>"``.
    direction
        DE result: ``"up"`` (``logFC > 0``), ``"down"`` (``logFC < 0``) or
        ``"both"`` (default: an up and a down list per contrast).
    padj, logfc
        DE result: a gene is in a list when ``padj <= padj`` (default 0.05)
        and ``|logFC| >= logfc`` (default 1).
    gene_lists
        Instead of a DE result: ``{name: [genes]}``.
    background
        The genes a list is tested within. A DE result: None only, the genes
        the contrast tested (the rows of its table) that are annotated (in a
        set of ``collections``). Explicit lists: ``"annotated"`` (None, the
        default: the dataset's genes in a set of ``collections``), ``"all"``
        (all the dataset's genes) or a list of genes. A list's genes outside
        its background are not counted.
    alternative
        ``"greater"`` (default): one-sided, enrichment
        (``hypergeom.sf(k - 1, N, K, n)``). ``"two-sided"``: as
        ``scipy.stats.fisher_exact`` (the lab's GOATOOLS run); ``effect`` is
        then ``"enriched"`` when ``k / n > K / N``, else ``"depleted"``.
    min_size, max_size
        Test a set when its size within the background, ``K``, is at least
        ``min_size`` (default 3) and, unless None (default), at most
        ``max_size``. Sets with ``k = 0`` are tested.
    ontology
        A :class:`sclab.gene_sets.Ontology` or an OBO file (path or bytes,
        read with :func:`sclab.gene_sets.read_obo`), for ``leaf``. None
        (default): ``leaf`` is NA.
    alpha
        ``significant`` is ``q_global < alpha`` (default 0.05).
    key_added
        The ``adata.uns`` key to store the result under (default
        ``"enrichment"``); None: not stored.
    key
        A ``var`` column to match the sets' genes (and explicit lists and a
        background list) on instead of the ``var_names``, e.g.
        ``"gene_id"`` after :func:`sclab.tools.annotate.split_genomes` (see
        :func:`sclab.gene_sets.match_key`); recorded in ``params`` when set.
        None (default): the ``var_names``. A DE result's genes are
        ``var_names`` either way, and so are ``genes``.

    Returns
    -------
    pd.DataFrame
        One row per list and tested set, with :data:`COLUMNS`:
        ``method`` ``"ora"``; ``list`` (contrast or list name);
        ``direction`` (``"up"`` / ``"down"``, NA for explicit lists);
        ``effect`` (two-sided: ``"enriched"`` / ``"depleted"``, else NA);
        ``collection``, ``set_id``, ``set_name``; ``k`` (list genes in the
        set), ``n`` (list genes in the background), ``K`` (set genes in the
        background), ``N`` (background size); ``odds_ratio`` (as
        ``fisher_exact``: ``k (N - K - n + k) / ((n - k)(K - k))``); ``p``;
        ``q`` (BH within the list, direction and collection); ``q_global``
        (BH over all the call's rows of the same ``effect``: lists,
        directions and collections pooled); ``significant``; ``leaf``
        (significant and no significant descendant term, along ``is_a`` and
        ``part_of``, in the same list, direction and effect; NA without an
        ontology or for a set without a GO term); ``genes`` (the overlap, a
        list of var_names). ``size``, ``ES``, ``NES``, ``leading_edge`` and
        ``rank_metric`` are GSEA's, NA here. Lists without a gene in their
        background are skipped.

    Notes
    -----
    Stored as ``adata.uns[key_added] = {"params", "table"}``; in the stored
    table ``genes`` is ``";"``-joined (h5ad stores no lists). ``params``
    record the method, the arguments, ``background`` (the rule used:
    ``"de_tested_annotated"``, ``"annotated"``, ``"all"`` or ``"list"``),
    the collections (``{id: {name, n_sets, go_release?, gaf?}}``), the
    ontology's ``data_version`` and package versions.

    The defaults that are the lab's (the *T. gondii* GRN paper's GO
    method): the background, the set filter (``min_size=3`` within the
    background, no maximum), ``q``, ``q_global`` and ``leaf``. The lab ran
    the two-sided test; the one-sided default is the user's choice.

    References
    ----------
    Klopfenstein, D. V., et al. (2018). GOATOOLS: A Python library for Gene
    Ontology analyses. *Scientific Reports*, 8, 10872.
    https://doi.org/10.1038/s41598-018-28948-z

    Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery
    rate. *J. R. Stat. Soc. B*, 57, 289–300.
    """
    if alternative not in ("greater", "two-sided"):
        raise ValueError(
            f"alternative must be 'greater' or 'two-sided', got {alternative!r}"
        )
    if direction not in ("up", "down", "both"):
        raise ValueError(f"direction must be 'up', 'down' or 'both', got {direction!r}")
    collections = _collections(collections)
    ontology = _ontology(ontology)
    ids = _gene_sets._ids(adata, key)
    sets, S = _incidence(collections, adata.var_names, ids)
    annotated = np.asarray(S.sum(axis=0)).ravel() > 0

    if gene_lists is not None:
        if de_key is not None:
            raise ValueError("Pass de_key or gene_lists, not both")
        background = "annotated" if background is None else background
        lists = _explicit_lists(adata, gene_lists, background, annotated, ids)
        rule = background if isinstance(background, str) else "list"
    else:
        if background is not None:
            raise ValueError(
                "A DE result's background is the genes its contrast tested that "
                "are annotated: pass background only with gene_lists"
            )
        de_key = "differential_expression" if de_key is None else de_key
        lists = _de_lists(adata, de_key, contrasts, direction, padj, logfc, annotated)
        rule = "de_tested_annotated"

    names = np.asarray(adata.var_names, dtype=object)
    rows, terms, skipped = [], [], []
    for name, d, genes, bg in lists:
        hits = genes & bg
        N, n = int(bg.sum()), int(hits.sum())
        if n == 0:
            skipped.append(name if d is None else f"{name} ({d})")
            continue
        K = S @ bg.astype(np.int64)
        k = S @ hits.astype(np.int64)
        keep = np.flatnonzero(
            (K >= min_size) & ((K <= max_size) if max_size is not None else True)
        )
        k, K = k[keep], K[keep]
        odds, p = _fisher(k, K, n, N, alternative)
        if alternative == "greater":
            effect = [None] * len(keep)
        else:  # as GOATOOLS: "e" when k / n > K / N, else "p"
            effect = np.where(k * N > K * n, "enriched", "depleted").tolist()
        for j, i in enumerate(keep):
            collection, gene_set = sets[i]
            cols = S.indices[S.indptr[i] : S.indptr[i + 1]]
            rows.append(
                {
                    "method": "ora",
                    "list": name,
                    "direction": d,
                    "effect": effect[j],
                    "collection": collection["id"],
                    "set_id": gene_set["id"],
                    "set_name": gene_set["name"],
                    "k": int(k[j]),
                    "n": n,
                    "K": int(K[j]),
                    "N": N,
                    "odds_ratio": odds[j],
                    "p": p[j],
                    "genes": names[cols[hits[cols]]].tolist(),
                }
            )
            terms.append(_term(gene_set))
    if skipped:
        import warnings

        warnings.warn(f"Lists without a gene in their background skipped: {skipped}")

    df = _finish(rows, alpha, ontology, terms)
    params = {
        "method": "ora",
        "de_key": de_key,
        "contrasts": _names(contrasts),
        "direction": direction if gene_lists is None else None,
        "padj": padj if gene_lists is None else None,
        "logfc": logfc if gene_lists is None else None,
        "gene_lists": None if gene_lists is None else [str(g) for g in gene_lists],
        "background": rule,
        "alternative": alternative,
        "min_size": min_size,
        "max_size": max_size,
        "alpha": alpha,
        "collections": _collections_record(collections),
        "ontology": None if ontology is None else ontology.data_version,
        "versions": _versions(),
    }
    if key is not None:  # unset: the params as before
        params["key"] = key
    _store(adata, key_added, df, params)
    _cite(adata, collections, "goatools")
    return df


# -- GSEA ---------------------------------------------------------------------


def _rank_metric(rows: pd.DataFrame, rank_by: str, de_method) -> np.ndarray:
    lfc = rows["logFC"].to_numpy(dtype=float)
    if rank_by == "signed_p":
        p = np.clip(rows["pval"].to_numpy(dtype=float), np.finfo(float).tiny, 1.0)
        return np.sign(lfc) * -np.log10(p)
    if rank_by == "logFC":
        return lfc
    if rank_by == "score":
        if de_method == "pseudobulk_edger":
            raise ValueError(
                "edgeR's score (F) has no sign: rank by 'signed_p' or 'logFC'"
            )
        return rows["score"].to_numpy(dtype=float)
    raise ValueError(f"rank_by must be one of {RANK_METRICS}, got {rank_by!r}")


def _es(pos: np.ndarray, weights: np.ndarray, n: int):
    """GSEA running-sum enrichment scores (Subramanian et al. 2005, weight
    p = 1; ``calcGseaStat`` of fgsea), one per row of ``pos``.

    ``pos``: (m, k) sorted 0-based ranks of each set's genes in a ranked list
    of ``n``; ``weights``: ``|metric|`` in rank order. Returns ``(ES, peak)``,
    ``peak`` the index (in the row) of the hit at the running sum's maximum
    (ES > 0) or of the first hit after its minimum (ES < 0).
    """
    k = pos.shape[1]
    w = weights[pos]
    nr = w.sum(axis=1, keepdims=True)
    flat = nr[:, 0] == 0
    if flat.any():  # shortcut: a set of zero-metric genes, scored unweighted
        w[flat], nr[flat] = 1.0, k
    tops = np.cumsum(w, axis=1) / nr - (pos - np.arange(k)) / (n - k)
    bottoms = tops - w / nr
    top, bottom = tops.max(axis=1), bottoms.min(axis=1)
    es = np.where(top > -bottom, top, np.where(top < -bottom, bottom, 0.0))
    peak = np.where(es > 0, tops.argmax(axis=1), bottoms.argmin(axis=1))
    return es, peak


def _null_es(pos: np.ndarray, weights: np.ndarray, n: int) -> np.ndarray:
    """:func:`_es` without the peak, for the random sets."""
    k = pos.shape[1]
    w = weights[pos]
    nr = w.sum(axis=1, keepdims=True)
    flat = nr[:, 0] == 0
    if flat.any():
        w[flat], nr[flat] = 1.0, k
    w /= nr
    tops = np.cumsum(w, axis=1)
    tops -= (pos - np.arange(k)) / (n - k)
    top = tops.max(axis=1)
    tops -= w
    bottom = tops.min(axis=1)
    return np.where(top > -bottom, top, np.where(top < -bottom, bottom, 0.0))


def _null(weights, by_size: dict, nperm: int, rng) -> dict:
    """Per set size: counts and sums of ``nperm`` random-set ES (fgsea simple
    mode: each permutation draws one random ordered gene sample; a set of
    size k is its first k genes), against ``by_size[k]``, the observed ES."""
    n = len(weights)
    sizes = sorted(by_size)
    maxk = sizes[-1]
    stats = {
        k: {
            "ge": np.zeros(len(es)),
            "le": np.zeros(len(es)),
            "ge0": 0,
            "le0": 0,
            "sum_pos": 0.0,
            "sum_neg": 0.0,
        }
        for k, es in by_size.items()
    }
    batch = max(1, min(nperm, _MAX_ELEMENTS // n))
    done = 0
    while done < nperm:
        b = min(batch, nperm - done)
        keys = rng.random((b, n))
        sel = np.argpartition(keys, maxk - 1, axis=1)[:, :maxk]
        # the sample sorted by rank, and when each gene was drawn: a set of
        # size k is the genes drawn first, already in rank order
        drawn = np.argsort(np.take_along_axis(keys, sel, axis=1), axis=1)
        del keys
        sample = np.take_along_axis(sel, drawn, axis=1)  # in the order drawn
        order = np.argsort(sel, axis=1)
        ranks = np.take_along_axis(sel, order, axis=1)
        when = np.argsort(drawn, axis=1)[np.arange(b)[:, None], order]
        del sel, drawn, order
        for k in sizes:
            if 8 * k < maxk:  # small sets: sorting is cheaper than masking
                pos = np.sort(sample[:, :k], axis=1)
            else:
                pos = ranks[when < k].reshape(b, k)
            es = _null_es(pos, weights, n)
            st, observed = stats[k], by_size[k]
            ranked = np.sort(es)
            st["ge"] += b - np.searchsorted(ranked, observed, side="left")
            st["le"] += np.searchsorted(ranked, observed, side="right")
            st["ge0"] += int((es >= 0).sum())
            st["le0"] += int((es <= 0).sum())
            st["sum_pos"] += float(es[es >= 0].sum())
            st["sum_neg"] += float(es[es <= 0].sum())
        done += b
    return stats


def _rng(seed: int, name: str):
    """A list's own random stream: the same for a list whatever else is run."""
    return np.random.default_rng([int(seed), *name.encode()])


def gsea(
    adata,
    collections,
    *,
    de_key: str = "differential_expression",
    contrasts: str | list[str] | None = None,
    rank_by: str = "signed_p",
    min_size: int = 15,
    max_size: int | None = 500,
    nperm: int = 10000,
    seed: int = 0,
    ontology=None,
    alpha: float = 0.05,
    key_added: str | None = "enrichment",
    key: str | None = None,
) -> pd.DataFrame:
    """Preranked gene set enrichment analysis (GSEA) of DE results.

    For each contrast, the genes its DE tested are ranked by a metric and
    each set gets the weighted Kolmogorov-Smirnov enrichment score ``ES`` of
    Subramanian et al. (2005), weight p = 1: the running sum's largest
    deviation from zero (a tie between the maximum and minus the minimum
    gives 0, as fgsea). Its significance comes from ``nperm`` random gene
    sets of the same size, as in fgsea's simple mode (Korotkevich et al.):
    ``NES`` is ``ES`` over the mean random ES of the same sign (random ES
    of 0 counted on both sides), and ``p = min((1 + #{ES_rand <= ES}) / (1 +
    #{ES_rand <= 0}), (1 + #{ES_rand >= ES}) / (1 + #{ES_rand >= 0}))``,
    the empirical p of its sign.

    Parameters
    ----------
    adata
        The dataset holding the DE result; receives the table.
    collections
        A :mod:`sclab.gene_sets` collection or a list of them (ids unique).
    de_key
        The ``adata.uns`` key of a :func:`sclab.tools.de` result.
    contrasts
        The contrast(s) to rank; None (default): all.
    rank_by
        ``"signed_p"`` (default): ``sign(logFC) * -log10(pval)``, the p-value
        clipped at the smallest positive normal float; ``"logFC"``; or
        ``"score"``, the DE method's test statistic (not edgeR's F, which
        has no sign). Genes are ranked by it, descending, ties broken by
        ``logFC`` (larger ``|logFC|`` further out), then by table order;
        genes with a missing metric are left out.
    min_size, max_size
        Test a set when its size in the ranked list is at least ``min_size``
        (default 15) and, unless None, at most ``max_size`` (default 500),
        fgsea's defaults.
    nperm
        Random sets per set size (default 10000).
    seed
        Seed of the permutations (default 0). Each list draws from its own
        stream, seeded by ``seed`` and its name, so a contrast's result
        does not depend on the other contrasts run.
    ontology, alpha, key_added, key
        As in :func:`ora` (``leading_edge`` lists var_names).

    Returns
    -------
    pd.DataFrame
        One row per contrast and tested set, with :data:`COLUMNS`:
        ``method`` ``"gsea"``, ``list`` (the contrast), ``direction`` NA,
        ``effect`` (``"positive"`` / ``"negative"``: the sign of ES),
        ``collection``, ``set_id``, ``set_name``, ``N`` (ranked genes),
        ``size`` (set genes in the ranked list), ``ES``, ``NES``, ``p``,
        ``q`` (BH within the contrast and collection), ``q_global`` (BH over
        all the call's rows of the same sign), ``significant``
        (``q_global < alpha``), ``leaf`` (as in :func:`ora`),
        ``leading_edge`` (the set's genes at or before the running sum's
        peak, from the end of the ranking ES points at: for a negative ES
        the genes from the bottom up to the trough) and ``rank_metric``.
        ``k``, ``n``, ``K``, ``odds_ratio`` and ``genes`` are NA.

    Notes
    -----
    Stored as ``adata.uns[key_added] = {"params", "table"}``
    (``leading_edge`` ``";"``-joined), the params with ``nperm`` and
    ``seed``. Permutations are drawn in batches to bound memory.

    References
    ----------
    Subramanian, A., et al. (2005). Gene set enrichment analysis: A
    knowledge-based approach for interpreting genome-wide expression
    profiles. *PNAS*, 102(43), 15545–15550.
    https://doi.org/10.1073/pnas.0506580102

    Korotkevich, G., et al. (2016). Fast gene set enrichment analysis.
    *bioRxiv*. https://doi.org/10.1101/060012
    """
    if rank_by not in RANK_METRICS:
        raise ValueError(f"rank_by must be one of {RANK_METRICS}, got {rank_by!r}")
    if nperm < 1:
        raise ValueError(f"nperm must be at least 1, got {nperm}")
    collections = _collections(collections)
    ontology = _ontology(ontology)
    sets, S = _incidence(collections, adata.var_names, _gene_sets._ids(adata, key))
    table, de_params = _de_entry(adata, de_key)

    names = np.asarray(adata.var_names, dtype=object)
    rows, terms = [], []
    for name, sub in _contrasts(table, contrasts):
        pos = adata.var_names.get_indexer(sub["gene"].astype(str))
        metric = _rank_metric(sub, rank_by, de_params.get("method"))
        lfc = np.nan_to_num(sub["logFC"].to_numpy(dtype=float))
        ok = (pos >= 0) & np.isfinite(metric)
        pos, metric, lfc = pos[ok], metric[ok], lfc[ok]
        order = np.lexsort((np.arange(len(pos)), -lfc, -metric))
        pos, metric = pos[order], metric[order]
        n = len(pos)
        rank = np.full(adata.n_vars, -1)
        rank[pos] = np.arange(n)
        weights = np.abs(metric)

        tested = []  # (set index, sorted ranks)
        for i in range(len(sets)):
            r = rank[S.indices[S.indptr[i] : S.indptr[i + 1]]]
            r = np.sort(r[r >= 0])
            if min_size <= len(r) < n and (max_size is None or len(r) <= max_size):
                tested.append((i, r))
        if not tested:
            continue
        by_size: dict[int, list] = {}
        for t, (_, r) in enumerate(tested):
            by_size.setdefault(len(r), []).append(t)
        es = np.empty(len(tested))
        peak = np.empty(len(tested), dtype=int)
        for size, members in by_size.items():
            es[members], peak[members] = _es(
                np.stack([tested[t][1] for t in members]), weights, n
            )
        null = _null(
            weights,
            {size: es[members] for size, members in by_size.items()},
            nperm,
            _rng(seed, name),
        )
        p = np.empty(len(tested))
        nes = np.empty(len(tested))
        for size, members in by_size.items():
            st = null[size]
            p[members] = np.minimum(
                (1 + st["le"]) / (1 + st["le0"]), (1 + st["ge"]) / (1 + st["ge0"])
            )
            with np.errstate(divide="ignore", invalid="ignore"):
                mean_pos = st["sum_pos"] / st["ge0"] if st["ge0"] else np.nan
                mean_neg = abs(st["sum_neg"] / st["le0"]) if st["le0"] else np.nan
                e = es[members]
                nes[members] = np.where(e > 0, e / mean_pos, e / mean_neg)

        for t, (i, r) in enumerate(tested):
            collection, gene_set = sets[i]
            e = es[t]
            edge = r[: peak[t] + 1] if e > 0 else r[peak[t] :][::-1] if e < 0 else r[:0]
            rows.append(
                {
                    "method": "gsea",
                    "list": name,
                    "effect": "positive" if e > 0 else "negative" if e < 0 else None,
                    "collection": collection["id"],
                    "set_id": gene_set["id"],
                    "set_name": gene_set["name"],
                    "N": n,
                    "size": len(r),
                    "ES": e,
                    "NES": nes[t],
                    "p": p[t],
                    "leading_edge": names[pos[edge]].tolist(),
                    "rank_metric": rank_by,
                }
            )
            terms.append(_term(gene_set))

    df = _finish(rows, alpha, ontology, terms)
    params = {
        "method": "gsea",
        "de_key": de_key,
        "contrasts": _names(contrasts),
        "rank_by": rank_by,
        "background": "de_tested",
        "min_size": min_size,
        "max_size": max_size,
        "nperm": nperm,
        "seed": seed,
        "alpha": alpha,
        "collections": _collections_record(collections),
        "ontology": None if ontology is None else ontology.data_version,
        "versions": _versions(),
    }
    if key is not None:  # unset: the params as before
        params["key"] = key
    _store(adata, key_added, df, params)
    _cite(adata, collections, "gsea", "fgsea")
    return df
