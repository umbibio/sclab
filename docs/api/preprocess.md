# Preprocessing

Low-level preprocessing functions available via `sclab.preprocess`.

## Quality Control

::: sclab.preprocess.qc

---

::: sclab.preprocess.gene_set_scores

---

## Normalization & Transformation

::: sclab.preprocess.preprocess

---

::: sclab.preprocess.normalize_weighted

---

::: sclab.preprocess.highly_variable_genes

---

## Dimensionality Reduction

::: sclab.preprocess.pca

---

::: sclab.preprocess.neighbors

---

## Batch Integration

::: sclab.preprocess.cca_integrate

---

::: sclab.preprocess.harmony_integrate

---

::: sclab.preprocess.mcca_integrate

---

::: sclab.preprocess.procrustes_integrate

---

## Filtering

::: sclab.preprocess.filter_obs

---

::: sclab.preprocess.subset_obs

---

::: sclab.preprocess.subset_var

---

## Metadata

::: sclab.preprocess.add_metadata

---

::: sclab.preprocess.match_metadata

---

::: sclab.preprocess.transfer_metadata

---

::: sclab.preprocess.propagate_metadata

---

## Merging

A merge keeps one gene set (`join="inner"`: the shared genes, `"outer"`: all genes)
but always every obs column. A column that only some datasets have is NA in the
other cells (integers become `Int64`, booleans `boolean`), and `merge_preview`
lists it in `columns_partial`.

::: sclab.preprocess.merge_preview

---

::: sclab.preprocess.merge_datasets

---

::: sclab.preprocess.split_by_input

---

## Utilities

::: sclab.preprocess.pool_neighbors

::: sclab.utils.gene_id_kind
