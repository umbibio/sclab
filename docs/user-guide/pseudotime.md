# Pseudotime Analysis

!!! note "Work in progress"
    This page is being written.

## Embedding dimensions

`sclab.tools.cellflow.pseudotime` and the **Guided pseudotime** step fit at most
the first `n_dims` columns of `use_rep`. By default that is all the columns of a
PC subset stored by `sclab.tools.pca.select_pcs`, and 10 otherwise.

## Genes that peak along pseudotime

`sclab.tools.cellflow.gene_peaks` fits a smooth trend to each gene over a
pseudotime and finds the genes whose trend has a single peak. `t_range` and
`periodic` are read from `adata.uns[time_key]` when the pseudotime step set
them.

```python
from sclab.tools.cellflow import gene_peaks

gene_peaks(adata, "pseudotime", gene_mask="highly_variable")

peaks = adata.var.loc[adata.var["pseudotime_peaks_single"]]
order = adata.uns["pseudotime_peaks"]["order_by_peak"]  # for a heatmap
trends = adata.varm["pseudotime_peaks_trends"]  # genes × time points
grid = adata.uns["pseudotime_peaks"]["grid"]
```

Per gene, `var` gets the peak's time, height and score (log2 of the peak over
the trend's median), its width at half prominence, the onset and offset (where
the trend falls to half the peak height on each side; wrapped for periodic
time, NaN if it does not fall that low within the range otherwise), the trend's
signal-to-noise ratio and whether the gene has a single peak. The outputs are
prefixed `{time_key}_peaks` (`key_added` to change it).

Every gene fitted is held as a dense matrix of cells × genes (2,000 genes on
5,000 cells: about 2 s natively at the default settings). On large data, select
genes with `gene_mask` or `genes`.

## Periodic genes

`sclab.tools.cellflow.periodic_genes` finds the genes that oscillate along a
periodic (pseudo)time, such as a cell cycle pseudotime. Cells are binned by
time into `n` bins, pseudobulked from the raw counts in `layer`, normalized
and log-transformed. Bins with fewer than 30 cells are left out. The range
comes from `adata.uns[time_key]["t_range"]` when the pseudotime step set it.

```python
from sclab.tools.cellflow import periodic_genes

periodic_genes(adata, "pseudotime", n=12)  # cosinor, 1 harmonic, alpha 0.05

periodic = adata.var.loc[adata.var["periodic"]]
peak = adata.var["cosinor_curve_peak_time"]  # where the fitted curve peaks
bins = adata.uns["periodic_genes"]["bins"]  # edges, labels, n_cells, dropped
```

`method="cosinor"` (the default) fits a harmonic regression per gene
(`n_harmonics`) and calls a gene periodic when its adjusted p-value is at most
`alpha`. It adds `cosinor_*` columns to `var`:

- `cosinor_amplitude`, `cosinor_phase` and `cosinor_peak_time`: the first
  harmonic's.
- `cosinor_curve_peak_time` and `cosinor_curve_peak_value`: where the full
  fitted curve (all harmonics) is highest, and its value there. With one
  harmonic they match `cosinor_peak_time`, to within `period / 1000`.

`method="periodogram"` flags the genes whose power is concentrated below
`1 / period`. It needs every bin, so it fails if any bin is left out.

`uns["periodic_genes"]["bins"]` records the bin `edges`, the bin `labels` (the
columns of `varm["profile"]`), the cells per bin (`n_cells`) and the indices of
the bins left out (`dropped`).

The errors are `ValueError` subclasses, each with a stable `code`:

| Error | `code` | When |
|-------|--------|------|
| `NotRawCountsError` | `not_raw_counts` | `layer` does not hold non-negative integers |
| `NotPeriodicError` | `not_periodic` | `adata.uns[time_key]["periodic"]` is False |
| `TooFewCellsPerBinError` | `too_few_cells_per_bin` | no bin has 30 cells, or (periodogram) a bin was left out |
| `TooFewBinsError` | `too_few_bins` | cosinor: fewer than `2 * n_harmonics + 2` bins kept |

In the dashboard, the **Periodic Genes** step is listed under "More steps".
To integrate batches on the periodic genes only, choose `periodic` under
**Genes** in the Integration step.
