"""Rough peak memory and time of a step, from the data's shape only.

:func:`estimate` evaluates a linear model per step (and flavor or method) on
shape quantities: cells, genes, stored values (nnz) of the matrix the step
reads, highly variable genes, representation width, neighbors, batches. The
coefficients (:mod:`sclab._estimate_coef`) are fitted by
``benchmarks/step_resources.py`` on synthetic raw counts, measured natively
(single-threaded, peak RSS above the RSS before the step); :data:`PLATFORMS`
scales them for Pyodide. Nothing is computed on the data: an estimate is cheap.
"""

from types import SimpleNamespace

import numpy as np
from anndata import AnnData

from . import _compat
from ._estimate_coef import COEF as _FITTED
from .utils import layer_keys

__all__ = ["estimate", "PLATFORMS"]

# The quantities each model uses, for memory and for time (see _model).
# shortcut: fitted on sclab's native ports (backend "auto"); with
# backend="scanpy", Neighbors (pynndescent, numba) can take ~0.1-0.3 GB more and
# numba's first compile adds seconds. Add "<key>:scanpy" models if it matters.
# shortcut: fixed group counts in the benchmark, so the per-group terms of DE
# and pseudobulk are calibrated at one group count; re-measure if that matters.
FORMS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "qc": (("1", "nnz", "obs"), ("1", "nnz", "obs")),
    # nnz_kept: the values normalized, log-transformed and scaled (subset_hvg: the HVGs')
    "preprocess": (
        ("1", "nnz", "nnz_kept", "obs", "vars"),
        ("1", "nnz", "nnz_kept", "obs_vars"),
    ),
    "pca": (("1", "nnz", "obs_w"), ("1", "nnz_w")),
    "neighbors": (("1", "obs", "obs_k"), ("1", "obs_k", "obs2_d")),
    "neighbors_bbknn": (("1", "obs", "obs_k"), ("1", "obs_k", "obs2_d")),
    "umap": (("1", "obs", "edges"), ("1", "obs", "edges")),
    "cluster": (("1", "obs", "edges"), ("1", "edges")),
    **{
        f"integration_{flavor}": (("1", "nnz", "obs_w"), ("1", "nnz", "obs_w", "pairs"))
        for flavor in ("cca", "rpca", "cca_anchors", "mcca", "procrustes")
    },
    # harmony: k-means and iterations over cells × components (not the batch pairs)
    "integration_harmony": (("1", "nnz"), ("obs_w",)),
    "doublet_detection_scrublet": (("1", "nnz", "obs"), ("1", "nnz", "obs2")),
    **{
        f"differential_expression_{m}": (
            ("1", "nnz", "obs_g", "vars_g"),
            ("1", "nnz_g"),  # each contrast reads the values
        )
        for m in ("wilcoxon", "t-test", "logreg")
    },
    **{
        f"differential_expression_{m}": (("1", "nnz", "vars_s"), ("1", "nnz", "vars_s"))
        for m in ("pseudobulk_limma", "pseudobulk_edger")
    },
    # DESeq2 fits every gene's model for every sample, once per contrast
    "differential_expression_pseudobulk_deseq2": (
        ("1", "nnz", "vars_s"),
        ("1", "nnz", "vars_sc"),
    ),
    # lists_sets: the result's rows; two_sided: those of a two-sided test;
    # perm_size: nperm × the sum of the distinct set sizes × contrasts;
    # perm_genes: nperm × genes × contrasts (the random draws)
    "enrichment_ora": (("1", "lists_sets"), ("1", "lists_sets", "two_sided")),
    "enrichment_gsea": (("1", "lists_sets"), ("1", "perm_size", "perm_genes")),
}

# Enrichment's coefficients are set here: benchmarks/step_resources.py has no
# gene sets, so its fit neither measures nor rewrites them. Calibration: native,
# one thread, CPU seconds (best of 3 on a loaded 22-core machine), synthetic
# 8,000 genes and 900 sets with log-normal sizes (median 30, sigma 1.1).
# - GSEA, fitted on 9 cases (100-3,000 sets, 2k-20k genes, nperm 500-8,000, 1
#   and 3 contrasts; predicted/measured 0.66-1.27). At nperm=2000, one contrast:
#   1.33 s measured (distinct sizes sum to 19,812), 1.48 s predicted
# - ORA: 54 µs per list × set (20 lists × 900 or 3,000 sets; 111 with 2 lists),
#   two-sided 270 µs
# - memory: GSEA 68-102 MB whatever nperm (permutations are batched), ORA 2-152
#   MB, about 1.3 kB per row
COEF = {
    **_FITTED,
    "enrichment_ora": (
        {"1": 2e6, "lists_sets": 1300.0},
        {"1": 0.05, "lists_sets": 5.4e-5, "two_sided": 2.2e-4},
    ),
    "enrichment_gsea": (
        {"1": 9e7, "lists_sets": 1300.0},
        {"1": 0.05, "perm_size": 3.1e-8, "perm_genes": 1.2e-8},
    ),
}

# (memory, time) factors on the native fit, per platform: "*" for the models
# not listed. wasm: Pyodide (node) runs of one real dataset (37,947 cells,
# 8.8k genes, 15M values) against native runs of the same data:
# - time 3: DE wilcoxon (262 s vs 106 s/31 contrasts natively, per contrast),
#   Neighbors (11.8 s vs 4.1 s; 31.6 s at 64.4k cells: also quadratic)
# - scrublet: +977 MB vs 1,871 MB, 192-218 s vs 50 s (exact k-NN, no annoy)
# - qc: load+QC of 5 files peaked 0.8-2.0 GB vs 0.7-1.5 GB natively; MCA D0
#   (37,947 cells, 9,857 genes, 15.1M values): >= 332 MB extra vs 262 MB native
#   (a less clean run, so a lower bound): ~1.25
# - preprocess: MCA D0 after QC (same shape): <= 383 MB extra vs 251 MB native
#   (~1.6; an upper bound: wasm buffer after minus allocated before). With
#   subset_hvg: <= 133 MB vs 128 MB native (the union kept 2,427 genes): ~1.0,
#   the native fit's per-value and per-gene terms alone already exceed 133 MB
#   at 1.6, so subset_hvg has its own factor
# - the web app, Pyodide 314.0.7, MCA D0 after Preprocess, PCA, Neighbors and
#   Cluster at 37,947 and 10,000 cells (8,804 / 8,270 genes; fresh runtime per
#   step; memory: wasm buffer after minus live heap before, an upper bound and
#   coarse at 10k; one thread, no numba):
#   - cluster: 188 MB / 3.1 s at 38k against 240 MB / 8.4 s natively (the
#     synthetic D0 shape; 1.07M edges): 0.8, time 1.0 (leiden runs inline)
#   - harmony: 320 MB / 104 s (38k), 169 MB / 44 s (10k). Natively 262 MB and
#     103 s (38k), 70 MB and 13 s (10k) on the synthetic counts: harmonypy runs
#     3-12 iterations there (3 where the batches mix at once) and the fit uses
#     the runs that went to the 10-iteration limit (10k, 38k); real data
#     costs 1.4-2.8x that fit: 2.1 in time, memory 1.25
#   - wilcoxon (30 leiden clusters at 38k): 330 MB / 179 s: 0.8 and 2.4
#     (the earlier 3 came from 31 contrasts of an older build); neighbors, umap
#     (and the default factors for t-test, logreg) were within 1.3
#   - pseudobulk_deseq2 (2 groups x 6 samples, 2 contrasts): 603 MB / 50 s
#     (38k), 164 MB / 37 s (10k) against 544 MB / 55 s and 154 MB / 40 s
#     natively on the same design: 1.1 in memory, 1.0 in time. It also keeps
#     +147 MB (10k) and +424 MB (38k) after the run (not in the peak)
# - rpca (synthetic 2 batches x 2,000 HVGs, anchors + correction, after the
#   Gram/Lanczos/projections moved to scipy BLAS): 9.4 s (5k), 16.1 s (10k)
#   against 3.1-3.2 s and 4.2 s natively: time 4 (2.9-3.8); memory unmeasured
# - cca_anchors (the same data, after the CCA products moved to scipy BLAS):
#   5.4 s (5k), 16.8 s (10k) against 1.7 s and 3.1-4.5 s natively: time 4
#   (3.2-5.4), as rpca. cca on X: cca() alone 2.7-5.2 s (5k), 13-16 s (10k)
#   against 0.3-0.9 s natively, but the native fit of the whole step is 3.6 s
#   and 6.5 s there (measured 1.8 s, 2.7 s): the default 3 already covers it
# - "*" memory 1.5: unmeasured, between those
PLATFORMS: dict[str, dict[str, tuple[float, float]]] = {
    "native": {"*": (1.0, 1.0)},
    "wasm": {
        "*": (1.5, 3.0),
        "qc": (1.25, 3.0),
        "preprocess": (1.6, 3.0),
        "preprocess_subset_hvg": (1.0, 3.0),
        "doublet_detection_scrublet": (0.55, 4.0),
        "cluster": (0.8, 1.0),
        "integration_harmony": (1.25, 2.1),
        "integration_rpca": (1.5, 4.0),
        "integration_cca_anchors": (1.5, 4.0),
        "differential_expression_wilcoxon": (0.8, 2.4),
        "differential_expression_pseudobulk_deseq2": (1.1, 1.0),
    },
}


def _nnz(M) -> int:
    nnz = getattr(M, "nnz", None)
    return int(nnz) if nnz is not None else int(np.prod(M.shape))  # dense: all


def _matrix(adata: AnnData, layer: str | None):
    """The layer (``"X"`` or None: ``X``); else the stored counts layer. X
    not loaded (``read_adata(lazy=True)``): its store element, whose shape
    and nnz (``_nnz``) come from the store's metadata."""
    from ._io import _SPARSE, _lazy_store

    key = "X" if layer in (None, "X") else f"layers/{layer}"
    store = _lazy_store(adata)
    if store is not None and key in store:
        elem = store[key]
        if elem.attrs.get("encoding-type") in _SPARSE:  # its stored values
            shape = tuple(int(n) for n in elem.attrs["shape"])
            return SimpleNamespace(shape=shape, nnz=elem["data"].shape[0])
        return elem  # a dense array
    if layer in (None, "X"):
        return adata.X
    return adata.layers[layer]


def _counts_layer(adata: AnnData, params: dict) -> str:
    stored = adata.uns.get("sclab", {}).get("settings", {}).get("counts_layer")
    layer = params.get("layer") or stored or "counts"
    return layer if layer in layer_keys(adata) else "X"


def _n_groups(adata: AnnData, column: str | None) -> int:
    if column is None or column not in adata.obs:
        return 1
    return max(int(adata.obs[column].nunique()), 1)


def _graph_edges(adata: AnnData) -> int:
    key = adata.uns.get("neighbors", {}).get("connectivities_key", "connectivities")
    return _nnz(adata.obsp[key]) if key in adata.obsp else 0


def _n_contrasts(adata: AnnData, params: dict) -> int:
    """The lists Enrichment takes from a DE result's contrasts (per identity)."""
    wanted = params.get("contrasts")
    wanted = [wanted] if isinstance(wanted, str) else list(wanted or ())
    entry = adata.uns.get(params.get("de_key") or "differential_expression")
    if not (isinstance(entry, dict) and "contrast" in entry.get("table", ())):
        return len(wanted) or 1
    table = entry["table"]
    if wanted:
        table = table[table["contrast"].isin(wanted)]
    by = [c for c in ("cell_identity", "contrast") if c in table]
    return len(table[by].drop_duplicates())


def _enrichment(params: dict, adata: AnnData):
    """``(model key, quantities, what was read)`` for Enrichment: from the
    collections' set sizes (as given, not matched to var_names) and the number
    of gene lists."""
    sizes = [
        len(s["genes"])
        for c in params.get("collections") or ()
        for s in c.get("sets", ())
    ]
    gsea = params.get("method") == "gsea"
    if (gene_lists := params.get("gene_lists")) is not None:
        n_lists = len(gene_lists)
        what = f"{n_lists} gene lists"
    else:
        n_lists = _n_contrasts(adata, params)
        what = f"{n_lists} contrasts"
        if not gsea and params.get("direction", "both") == "both":
            n_lists *= 2  # an up and a down list each
    q = {"1": 1.0, "lists_sets": n_lists * len(sizes)}
    read = f"{what} × {len(sizes)} sets"
    if not gsea:
        two_sided = params.get("alternative") == "two-sided"
        q["two_sided"] = q["lists_sets"] if two_sided else 0
        return "enrichment_ora", q, f"ORA, {read}"
    nperm = int(params.get("nperm") or 10000)
    low = params.get("min_size") or 15
    high = params.get("max_size", 500) or np.inf  # 0 / None: no maximum
    distinct = sum({n for n in sizes if low <= n <= high})
    q["perm_size"] = nperm * distinct * n_lists
    q["perm_genes"] = nperm * adata.n_vars * n_lists
    return "enrichment_gsea", q, f"GSEA, {read}, {nperm} permutations"


def _model(step: str, params: dict, adata: AnnData):
    """``(model key, quantities, what was read)`` for ``step`` (its ``name``)
    with the recorded ``params``; key None when there is no model."""
    if step == "enrichment":
        return _enrichment(params, adata)
    n_obs, n_vars = adata.shape
    q = {"1": 1.0, "obs": n_obs, "vars": n_vars, "obs_vars": n_obs * n_vars}
    key, read = step, None

    def matrix(layer):
        M = _matrix(adata, layer)
        q["nnz"] = _nnz(M)
        return f"{layer or 'X'} {_short(M.shape[0])}×{_short(M.shape[1])}, {_short(q['nnz'])} nnz"

    if step in ("qc", "preprocess"):
        read = matrix(_counts_layer(adata, params))
        q["nnz_kept"] = q["nnz"]
        if step == "preprocess" and params.get("subset_hvg"):
            n_hvg, assumed = _n_hvg(params, n_vars)
            q["nnz_kept"] = q["nnz"] * n_hvg / max(n_vars, 1)  # the HVGs' share
            read += f", keeping ≤{_short(n_hvg)} HVGs ({assumed})"
    elif step == "pca":
        read = matrix("X")
        mask = params.get("mask_var")
        width = int(adata.var[mask].sum()) if mask in adata.var else n_vars
        q["nnz"] = q["nnz"] * width / max(n_vars, 1)  # the masked genes' share
        n_comps = int(params.get("n_comps") or 30)
        q.update(obs_w=n_obs * n_comps, nnz_w=q["nnz"] * n_comps)
    elif step == "neighbors":
        dims = params.get("dims") or (1, 10)
        d = int(dims[1]) - int(dims[0]) + 1
        k = int(params.get("n_neighbors") or 20)
        if params.get("group_by_batch") and params.get("batch_key"):
            key = "neighbors_bbknn"
        q.update(obs_k=n_obs * k, obs2_d=float(n_obs) ** 2 * d)
        read = f"{params.get('use_rep')} {_short(n_obs)}×{d}, k={k}"
    elif step in ("umap", "cluster"):
        q["edges"] = _graph_edges(adata)
        read = f"graph {_short(n_obs)} cells, {_short(q['edges'])} edges"
    elif step == "integration":
        flavor = params.get("flavor")
        use_rep = params.get("use_rep")
        if use_rep is not None and flavor not in ("rpca", "cca_anchors"):
            width = adata.obsm[use_rep].shape[1] if use_rep in adata.obsm else 0
            what, q["nnz"] = use_rep, n_obs * width
        else:  # the anchors and X-based CCA flavors read the mask_var genes of X
            mask = params.get("mask_var", "highly_variable")  # older histories: HVGs
            hvg = mask is not None and mask in adata.var
            width = int(adata.var[mask].sum()) if hvg else n_vars
            what = "X HVGs" if hvg else "X genes"
            # the genes' share
            q["nnz"] = _nnz(_matrix(adata, "X")) * width / max(n_vars, 1)
        column = params.get("group_by")
        sizes = (
            adata.obs[column].value_counts().to_numpy(float)
            if column in adata.obs
            else np.array([n_obs], float)
        )
        q.update(obs_w=n_obs * width, pairs=(sizes.sum() ** 2 - (sizes**2).sum()))
        key = f"integration_{flavor}"
        read = f"{what} {_short(n_obs)}×{width}, {len(sizes)} batches"
    elif step == "doublet_detection":
        key = f"doublet_detection_{params.get('flavor')}"
        read = matrix(_counts_layer(adata, params))
        q["obs2"] = float(n_obs) ** 2
    elif step == "differential_expression":
        method = params.get("method")
        key = f"differential_expression_{method}"
        layer = params.get("layer")
        read = matrix(layer if layer is not None else "X")
        groups = params.get("groups")
        n_contrasts = (
            len(groups)
            if groups and groups != "all"
            else _n_groups(adata, params.get("groupby"))
            - (params.get("reference") not in (None, "rest"))
        ) * _n_groups(adata, params.get("cell_identity"))
        n_samples = (
            _n_groups(adata, params.get("sample_key"))
            if params.get("sample_key")
            else int(params.get("replicas_per_group") or 3)
        )
        n_pb = _n_groups(adata, params.get("groupby")) * n_samples
        q.update(
            obs_g=n_obs * n_contrasts,
            vars_g=n_vars * n_contrasts,
            nnz_g=q["nnz"] * n_contrasts,
            vars_s=n_vars * n_pb * _n_groups(adata, params.get("cell_identity")),
            vars_sc=n_vars * n_pb * n_contrasts,  # a model fit per contrast
        )
    else:
        return None, q, None
    return (key if key in FORMS else None), q, read


def _n_hvg(params: dict, n_vars: int) -> tuple[int, str]:
    """The most genes Preprocess with ``subset_hvg`` keeps, from the params
    (the HVGs are not selected yet), and how that was counted: n_top_genes
    for the first method (2000 if not set: the dispersion methods' cutoffs
    depend on the data), plus 0.2 × that for each further method of a union:
    the methods' picks overlap (seurat + seurat_v3_paper, 2000 each, kept
    2,427 of 9,857 genes on MCA D0)."""
    n_top = int(params.get("n_top_genes") or 2000)
    methods = params.get("hvg_methods") or ("seurat", "seurat_v3_paper")
    methods = (methods,) if isinstance(methods, str) else tuple(methods)
    k = len(methods) if params.get("hvg_combine", "union") == "union" else 1
    text = f"n_top_genes {n_top}" if params.get("n_top_genes") else "2000 assumed"
    scale = 1 + 0.2 * (k - 1)
    text += f" × {scale:.1f} for {k} methods" if k > 1 else ""
    return min(n_vars, round(n_top * scale)), text



def estimate_n_hvg(params: dict, n_vars: int) -> tuple[int, str]:
    """How many genes a Preprocess run with ``subset_hvg`` keeps at most, from
    its ``params`` (``n_top_genes``, ``hvg_methods``, ``hvg_combine``) and the
    dataset's ``n_vars``, before the highly variable genes are selected.

    Returns ``(n, basis)``: the count (at most ``n_vars``) and how it was
    counted, e.g. ``"2000 assumed × 1.2 for 2 methods"``: ``n_top_genes`` for
    the first method (2000 if not set), plus 0.2 × that for each further
    method of a union, as the methods' picks overlap.
    """
    return _n_hvg(params, n_vars)

def _short(n: float) -> str:
    """12345 -> "12k", 1.2e8 -> "120M"."""
    for unit, size in (("G", 1e9), ("M", 1e6), ("k", 1e3)):
        if n >= size:
            return f"{n / size:.3g}{unit}"
    return f"{n:.0f}"


def _gb(n: float) -> str:
    return f"{n / 1e9:.2g} GB" if n >= 1e8 else f"{n / 1e6:.0f} MB"


def estimate(
    step: str, params: dict | None, adata: AnnData, *, platform: str | None = None
) -> dict:
    """Rough peak extra memory and time of running ``step`` on ``adata``.

    Enrichment's come from its params (the gene sets, ``nperm``) and the DE
    result's number of contrasts.

    Parameters
    ----------
    step : str
        The step's ``name`` (e.g. ``"pca"``) or description (e.g. ``"PCA"``).
    params : dict or None
        The step's params as recorded in the history (e.g. by
        :meth:`sclab.session.Session.estimate`, which resolves them): the
        layer, flavor or method, ``n_neighbors``, ``dims``, ``group_by`` ...
        Missing ones take the step's usual defaults.
    adata : AnnData
        The data the step would run on. Only shapes are read (Enrichment: also
        the DE table's contrasts).
    platform : {"native", "wasm"} or None
        Scale the native fit for this platform. None: this one (wasm under
        Pyodide).

    Returns
    -------
    dict
        ``memory_bytes``: the expected peak memory above the current usage
        while the step runs (int), ``seconds_hint``: a rough single-threaded
        run time (float), ``basis``: the model in words, e.g. ``"~ 0.9 GB: X
        38k×20k, 120M nnz"``. ``memory_bytes`` and ``seconds_hint`` are None
        for steps (or flavors) without a model.

    Notes
    -----
    Fitted on synthetic counts (5k–50k cells, 10k–20k genes, 1k–2k values
    per cell): expect a factor of 2 either way, more far outside that range.
    The wasm factors (:data:`PLATFORMS`) come from a few Pyodide runs of
    one real dataset; most steps use the default factor.
    """
    params = dict(params or {})
    name = step.lower().replace(" ", "_")  # "Doublet Detection" -> its name
    key, q, read = _model(name, params, adata)
    if key not in COEF:
        return {"memory_bytes": None, "seconds_hint": None, "basis": "no model"}
    if platform is None:
        platform = "wasm" if _compat.IS_WASM else "native"
    factors = PLATFORMS[platform]
    fkey = key
    if key == "preprocess" and params.get("subset_hvg"):
        fkey = "preprocess_subset_hvg"  # the same model, its own platform factors
    mem_factor, time_factor = factors.get(fkey, factors["*"])
    mem_coef, time_coef = COEF[key]
    memory = max(sum(c * q[f] for f, c in mem_coef.items()), 0.0) * mem_factor
    seconds = max(sum(c * q[f] for f, c in time_coef.items()), 0.0) * time_factor
    return {
        "memory_bytes": int(memory),
        "seconds_hint": round(seconds, 1),
        "basis": f"~ {_gb(memory)}: {read}",
    }
