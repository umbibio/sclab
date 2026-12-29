# Pseudotime Analysis

!!! note "Work in progress"
    This page is being written.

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

Every gene fitted is held as a dense matrix of cells × genes, and fitting takes
about 60 ms per gene natively at the default settings (2,000 genes on 5,000
cells: about 2 minutes). On large data, select genes with `gene_mask` or
`genes`.
