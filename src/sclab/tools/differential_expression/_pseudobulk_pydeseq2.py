from importlib.util import find_spec

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy.sparse import issparse

from ..._citations import cites
from ..._compat import IS_WASM, require
from ...utils import NotRawCountsError
from ..utils import aggregate_and_filter
from . import _edger_preprocessing
from ._pseudobulk_helpers import pseudobulk_contrasts, validate_counts_layer


def pydeseq2_is_available() -> bool:
    return find_spec("pydeseq2") is not None


@cites("deseq2", "pydeseq2", "edger_ql")
def pseudobulk_pydeseq2(
    adata: AnnData,
    group_key: str,
    condition_group: str | list[str] | None = None,
    reference_group: str | None = None,
    cell_identity_key: str | None = None,
    layer: str = "counts",
    replicas_per_group: int = 3,
    min_cells_per_group: int = 30,
    bootstrap_sampling: bool = False,
    use_cells: dict[str, list[str]] | None = None,
    aggregate: bool = True,
    verbosity: int = 0,
    check_counts: bool = True,
    sample_key: str | None = None,
    random_state: int | None = 0,
    n_cpus: int = 1,
    skipped: list | None = None,
) -> dict[str, pd.DataFrame]:
    """Pseudobulk differential expression with DESeq2 (PyDESeq2, Wald test).

    Aggregates single cells into pseudobulk samples (as :func:`pseudobulk_pylimma`
    and :func:`pseudobulk_edgepython`), then fits the DESeq2 negative binomial
    model with ``pydeseq2`` (median-of-ratios size factors, dispersion trend and
    shrinkage, Cook's outlier handling) and runs a Wald test for each requested
    contrast.

    Requires the Python package ``pydeseq2`` (``pip install sclab[de-deseq2]``),
    version 0.5.4 or later.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix.
    group_key : str
        Column in ``adata.obs`` defining the experimental groups.
    condition_group : str or list of str or None, optional
        Group(s) to test against ``reference_group``. If None, every group is
        tested. Default is None.
    reference_group : str or None, optional
        Reference group for contrasts. If None, each condition group is
        contrasted with all remaining cells. Default is None.
    cell_identity_key : str or None, optional
        Column in ``adata.obs`` for stratifying contrasts by cell type or
        identity. Separate DE results are returned per identity.
        Default is None.
    layer : str, optional
        Layer containing the raw counts to aggregate. ``"X"`` uses
        ``adata.X``. Passing ``None`` raises a ``ValueError``. Ignored when
        ``aggregate=False``. Default is ``"counts"``.
    replicas_per_group : int, optional
        Number of pseudobulk replicas to create per group. Default is 3.
    min_cells_per_group : int, optional
        Minimum number of cells required for a group to be included.
        Default is 30.
    bootstrap_sampling : bool, optional
        If True, use bootstrap sampling when creating pseudobulk replicas.
        Default is False.
    use_cells : dict or None, optional
        Restrict analysis to specific cell subsets. Keys are ``adata.obs``
        columns and values are lists of categories to include. Default is
        None.
    aggregate : bool, optional
        If True, aggregate cells into pseudobulk samples before fitting.
        Default is True.
    verbosity : int, optional
        Verbosity level (0 = silent). Default is 0.
    check_counts : bool, optional
        If True, raise a ``ValueError`` when the selected layer does not look
        like raw counts (non-negative integers). Unlike the other pseudobulk
        methods, DESeq2 needs integer counts, so non-integer values raise a
        ``ValueError`` either way. Default is True.
    sample_key : str or None, optional
        Column in ``adata.obs`` with the biological samples. If given, cells
        are aggregated per sample within each group (and identity) and these
        samples are the replicates; ``replicas_per_group`` and
        ``bootstrap_sampling`` are ignored. Each side of every contrast needs
        at least 2 samples, otherwise it is skipped (see ``skipped``). A sample
        with cells in several groups gives one pseudobulk sample per group and
        enters the design as a blocking (paired) term; samples nested in
        groups do not. Default is None (random pseudo-replicas).
    random_state : int or None, optional
        Seed for the random pseudo-replica assignment. None uses the global
        random state. The DESeq2 fit itself is deterministic. Default is 0.
    n_cpus : int, optional
        Processes pydeseq2 uses for the per-gene fits (joblib). The results do
        not depend on it. Default is 1 (in process).
    skipped : list or None, optional
        If a list, ``{"contrast": key, "reason": text}`` is appended to it for
        each contrast left out of the result, and they are not printed.
        Default is None (printed).

    Returns
    -------
    dict of str to pd.DataFrame
        One DataFrame per contrast (keyed by contrast label), indexed by gene
        and ordered by p-value (genes without a p-value last), with columns:

        - ``baseMean`` — mean of the size-factor-normalized counts.
        - ``log2FoldChange`` — log2 fold change, condition over reference.
        - ``lfcSE`` — its standard error.
        - ``stat`` — Wald statistic.
        - ``pvalue`` — raw p-value; NaN for all-zero genes and Cook's outliers.
        - ``padj`` — Benjamini-Hochberg adjusted p-value after DESeq2's
          independent filtering; NaN where ``pvalue`` is, and for genes
          removed by the filter.
        - ``pct_expr_cnd`` / ``pct_expr_ref`` — fraction of expressing
          cells in condition/reference group.
        - ``logCPM_cnd`` / ``logCPM_ref`` — mean log2-CPM (voom's
          ``log2((count + 0.5) / (library size + 1) * 1e6)``) of the
          condition/reference pseudobulk samples, as the other pseudobulk
          methods.

    Notes
    -----
    The design is ``~ 0 + group + replica``, as for the other pseudobulk
    methods (the ``replica`` term is dropped when it is not estimable), passed
    to pydeseq2 as a design matrix. Genes are first filtered with edgeR's
    ``filterByExpr`` (sclab's port), so the same genes are tested as by
    :func:`pseudobulk_pylimma` and :func:`pseudobulk_edgepython`; DESeq2's own
    independent filtering is applied on top (``padj`` is NaN for the genes it
    removes, as in R). Normalization is DESeq2's median-of-ratios (iterative
    when every gene has a zero), not TMM. Fold changes are not shrunk.

    References
    ----------
    Love, Huber & Anders (2014). Moderated estimation of fold change and
    dispersion for RNA-seq data with DESeq2. *Genome Biology*, 15, 550.
    https://doi.org/10.1186/s13059-014-0550-8

    Muzellec et al. (2023). PyDESeq2: a python package for bulk RNA-seq
    differential expression analysis. *Bioinformatics*, 39(9), btad547.
    https://doi.org/10.1093/bioinformatics/btad547

    Chen, Lun & Smyth (2016). From reads to genes to pathways:
    differential expression analysis of RNA-Seq experiments using Rsubread
    and the edgeR quasi-likelihood pipeline. *F1000Research*, 5, 1438
    (filterByExpr).
    https://doi.org/10.12688/f1000research.8987.2
    """
    require("pydeseq2")

    if aggregate:
        validate_counts_layer(adata, layer, check_counts)
        aggr_adata = aggregate_and_filter(
            adata,
            group_key,
            cell_identity_key,
            layer,
            replicas_per_group,
            min_cells_per_group,
            bootstrap_sampling,
            use_cells,
            sample_key=sample_key,
            random_state=random_state,
        )
    else:
        aggr_adata = adata.copy()

    X = aggr_adata.X.toarray() if issparse(aggr_adata.X) else aggr_adata.X
    if not np.array_equal(X, np.round(X)):
        raise NotRawCountsError(
            "pseudobulk_pydeseq2 needs integer counts; the aggregated values are not"
        )

    return pseudobulk_contrasts(
        aggr_adata,
        group_key,
        condition_group,
        reference_group,
        cell_identity_key,
        fit=lambda aggr, design: _fit_deseq2(aggr, design, n_cpus, verbosity),
        test=lambda *args: _wald_test(*args, n_cpus),
        sample_key=sample_key if aggregate else None,
        verbosity=verbosity,
        skipped=skipped,
    )


def _inference(n_cpus: int):
    """pydeseq2's inference object; joblib's threading backend under Pyodide.

    pydeseq2 defaults to the "loky" process backend, which Pyodide does not have:
    joblib falls back to threading, and pydeseq2's
    ``parallel_backend(..., inner_max_num_threads=1)`` then asserts. Naming the
    threading backend avoids it in pydeseq2 0.7.0, which passes that argument only
    for "loky" (0.5.4 passes it always: no backend but loky works there, so Pyodide
    needs pydeseq2 >= 0.7.0, which micropip installs). Natively "loky" is kept.
    ``backend`` and ``inference`` exist in 0.5.4 and 0.7.0; results are identical.
    """
    from pydeseq2.default_inference import DefaultInference

    # Pyodide has no loky; pydeseq2 0.7.0 then needs an explicit threading backend
    return DefaultInference(n_cpus=n_cpus, backend="threading" if IS_WASM else "loky")


def _fit_deseq2(aggr_adata: AnnData, design: pd.DataFrame, n_cpus: int, verbosity: int):
    from pydeseq2.dds import DeseqDataSet

    X = aggr_adata.X.toarray() if issparse(aggr_adata.X) else aggr_adata.X
    counts = np.asarray(X, dtype=float).T  # genes x samples
    genes = aggr_adata.var_names.to_numpy()

    keep = np.asarray(_edger_preprocessing.filter_by_expr(counts, design=design.values))
    counts, genes = counts[keep], genes[keep]
    if verbosity > 1:
        print("Dimensions after filtering:", counts.shape)

    dds = DeseqDataSet(
        counts=pd.DataFrame(counts.T, index=aggr_adata.obs_names, columns=genes),
        metadata=pd.DataFrame(index=aggr_adata.obs_names),
        design=design,
        inference=_inference(n_cpus),
        quiet=verbosity < 2,
    )
    dds.deseq2()
    return dds, genes


def _wald_test(dds, design: pd.DataFrame, cnd: str, ref: str, genes, n_cpus: int):
    from pydeseq2.ds import DeseqStats

    contrast = np.zeros(design.shape[1])
    contrast[design.columns.get_loc(cnd)] = 1.0
    contrast[design.columns.get_loc(ref)] = -1.0

    stats = DeseqStats(dds, contrast=contrast, inference=_inference(n_cpus), quiet=True)
    stats.summary()
    return stats.results_df.sort_values("pvalue", kind="stable")
