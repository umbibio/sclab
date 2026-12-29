# Standard Workflow

!!! note "Work in progress"
    This page is being written.

## PCA

The PCA step runs `sclab.preprocess.pca`. It stores the cell scores in `obsm["X_pca"]` and the gene loadings in `varm["PCs"]`. When PCA is fit on the highly variable genes, every other gene has a loading of zero.

`sclab.tools.pca` has helpers to read the result and to choose PCs. PCs are numbered from 1, as in the Neighbors step's dims.

```python
import sclab
from sclab.tools import pca as pca_tools

pca_tools.pc_top_genes(adata, n=20)              # pc, sign, rank, gene, loading
pca_tools.pc_obs_association(adata)              # pc, key, kind, stat, value
pca_tools.pc_enrichment(adata, collections, n=100)
key = pca_tools.select_pcs(adata, [1, 2, 4, 5])  # "X_pca_pcs_1-2_4-5"
sclab.preprocess.neighbors(adata, use_rep=key)   # uses all 4 columns
pca_tools.drop_pc_subset(adata, key)             # when no longer needed
```

- `pc_top_genes` lists each PC's genes with the largest positive (`"+"`) and largest negative (`"-"`) loadings. Genes with a zero loading are never listed. The sign of a PC is arbitrary, so `"+"` and `"-"` only tell the two ends of the PC apart.
- `pc_obs_association` relates each PC to the obs columns. For a numeric column it gives the Pearson and Spearman correlation. For a categorical column it gives R², the fraction of the PC's variance explained by the categories. By default it reads every numeric column and every other column with 2 to 50 values. It gives no p-values.
- `pc_enrichment` runs `sclab.tools.enrichment.ora` on the top genes of each end of each PC, in lists named `PC1+`, `PC1-` and so on. The two ends are tested separately, because each end is a different program. By default the background follows `ora`'s rule for a DE result, with the genes PCA saw as the tested genes: the genes with a non-zero loading that are in a gene set. Genes without an annotation are not counted. The table is stored in `uns["pc_enrichment"]`.
- `select_pcs` stores the chosen PCs as a new representation and returns its key. Pass the key as `use_rep`. When no `dims` is passed, `neighbors` uses all the columns of the selection.
    - The key names the PCs, with consecutive ones collapsed into ranges: PCs 1 to 5 and 7 give `X_pca_pcs_1-5_7`. Several selections can exist at once, and the same selection again reuses its key.
    - The PCs are stored in ascending order, whatever order you give them. Pseudotime uses at most `n_dims` columns (default 10), so with a longer selection it takes the lowest numbered PCs.
    - Selections are recorded in `uns["pc_subsets"]`. `drop_pc_subset(adata, key)` removes one.
