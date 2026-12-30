# Workflows

A workflow is a template for an analysis: which steps are listed first, in what order, and the values their controls start with. It is not a record of what ran; that is the step history (see [Reproducing an Analysis](reproducing-an-analysis.md)). Workflows are TOML files: data only, nothing in them is executed, and they name no dataset-specific columns, genes or cells, so they can be shared.

## Choosing a workflow

**Standard** is the default workflow. In the dashboard, pick another in the **Workflow** dropdown above the steps, or import a `.toml` file with **Import…**. The steps the workflow lists appear in its order, under its name; the other steps stay available under **More steps**.

To turn workflows off, pick **(none)** in the dropdown, or pass `workflow=""`: the steps are then listed by group (Processing, Analysis), each with its own defaults.

From code:

```python
from sclab import SCLabDashboard

dashboard = SCLabDashboard(adata)                              # Standard
dashboard = SCLabDashboard(adata, workflow="transfer_metadata")  # a built-in
dashboard = SCLabDashboard(adata, workflow="my_workflow.toml")   # a file or URL
dashboard = SCLabDashboard(adata, workflow="")                 # none
dashboard.processor.set_workflow("transfer_metadata")          # switch
```

Headless, `Session(adata, workflow=...)`, `session.workflow` and `session.set_workflow(...)` do the same, with the same default; `session.steps()` lists the workflow's steps first, each with its `slots`.

A workflow is a guide, not a gate: any step runs, whether the workflow lists it or not, as often as you like, with any values. The dataset records only its history, never the workflow: a saved `.h5ad` opens with Standard (or the workflow you pass), and `workflow=""` turns workflows off for that session only. Files saved by older versions stored the workflow in `adata.uns["sclab"]["workflow"]`; it is ignored, and removed the next time a step runs.

## Built-in workflows

- **Standard** (`"standard"`): QC, Preprocess, PCA, Integration, Neighbors, UMAP, Cluster, Transfer Metadata. Integration and Transfer Metadata are listed only when the data has batches; Integration then starts with Seurat's reciprocal PCA on the PCA (`flavor = "rpca"`, `use_rep = "X_pca"`), anchored on the highly variable genes that its Preprocess selects (`hvg_methods = ["seurat", "seurat_v3_paper"]`; seurat alone without scikit-misc).
- **Transfer metadata** (`"transfer_metadata"`): QC, Preprocess, PCA, Integration (pairwise CCA on X: its highly variable genes if Preprocess selected them, else all genes), Neighbors grouped by batch (BBKNN), Transfer Metadata.

Their files, in `sclab/workflows/`, double as examples.

## Defaults

A control starts with the step's own default (which may follow the data, e.g. the batch key or the counts layer), replaced by the workflow's `defaults` if it sets one; your choice replaces both. Switching workflow changes only the controls you have not changed. The history and the generated script record the values the steps ran with, so a script never depends on the workflow file.

## File reference

```toml
sclab_workflow = 1                     # format version (optional)
name = "Transfer metadata"             # required
description = "Map labels from a reference sample onto the other samples"

[plot]                                 # optional: plot state set with the workflow
color = "batch"

[[steps]]                              # one table per slot, in order
step = "qc"                            # the step's name

[[steps]]
step = "integration"
when = "has_batches"                   # optional condition
defaults = { flavor = "cca" }          # optional: starting values

[[steps]]
step = "neighbors"
id = "neighbors_bbknn"                 # optional
label = "Neighbors (BBKNN)"            # optional: shown instead of the step's name
defaults = { group_by_batch = true }
plot = { color = "leiden" }            # optional: plot state set after it runs
```

| Key | Where | Value |
|---|---|---|
| `sclab_workflow` | top | `1` |
| `name` | top | text, required |
| `description` | top | text |
| `plot` | top, slot | plot controls: `data_key`, `color`, `sizeby`, `n_dimensions`, `marker_size`, `marker_opacity`, `show_density`, `aspect_equal`, ... |
| `step` | slot | a step's name: `attach_metadata`, `qc`, `preprocess`, `pca`, `integration`, `neighbors`, `transfer_metadata`, `umap`, `cluster`, `doublet_detection`, `differential_expression`, ... or a plugin's step |
| `id` | slot | text; default the step's name, then `<step>_2`, `<step>_3`, ... |
| `label` | slot | text |
| `when` | slot | `"has_batches"` (a batch key with at least 2 values) or `"has_counts"` (the counts layer exists) |
| `defaults` | slot | the step's parameters by name (as in the history), literal values |

Checks on import:

- an unknown key is an error naming it;
- a value of the wrong type, or not among a control's fixed options, is an error (options that depend on the data are not checked);
- a step that is not installed is kept and shown greyed out ("not installed");
- an unknown parameter or plot control is a warning and is ignored.

The checks are also available as `sclab.workflows.load(path).validate()`, which returns one entry per problem with `slot`, `field`, `message` and `level`.

## Repeated steps

A step can appear in more than one slot, e.g. Neighbors before and after Integration; give the slots different `label`s. Headless, run a slot with `session.run("Neighbors", slot="neighbors_2")`; each slot keeps its own values, and the history records the slot id (except for the step's first slot). Each history entry of a run that started from a slot also records that slot's label (`slot_label`; the step's label if the slot has none). Both are a record of where the starting values came from: a replay uses the recorded parameters, whatever workflow is active. The dashboard shows each step once, at its first slot whose condition holds.

A slot of the built-in `filter_rows` step is a Keep / Drop panel: its `defaults` are the selection, e.g. `defaults = { filters = { rank_bin = { isin = [] } }, drop = true }` (`filters`: obs column = `{ isin = [...] }`, `{ not_in = [...] }`, `{ between = [lo, hi] }`, `{ ge = lo }`, `{ le = hi }`, `{ isna = true }` or `{ notna = true }`; `isna` picks the cells with a missing value, not those of a category named "NA"; `{ isin = [...], na = true }` picks the listed values and also the missing ones, and `na` goes with no other op). `not = { ... }` is a selection of the same kind (`filters`, `shape`, `not`) whose cells are left out: `defaults = { filters = { phase = { isin = ["G1"] } }, not = { filters = { leiden = { isin = ["3"] } } } }` picks the G1 cells outside cluster 3; the panel shows it as `not (leiden = 3)`, without controls. The panel shows a control per column, starting at the defaults: a multi-select of its categories for `isin` / `not_in`, a slider over its range for `between`, `ge`, `le`, a line such as "leiden is NA" for `isna` / `notna`, and labels an `isin` with `na = true` as "leiden in 1, 3 or NA"; the count of selected cells follows your choice, and Keep (or Drop) records the values chosen.

## Editing workflows from code

`sclab.workflows.Workflow` is plain data:

```python
from sclab import workflows

wf = workflows.load("standard")
wf.add_slot("doublet_detection", index=1)
wf.set_slot("integration", defaults={"flavor": "harmony"})
wf.move_slot("transfer_metadata", 4)
wf.duplicate_slot("neighbors")
wf.remove_slot("umap")
wf.name = "My workflow"
assert wf.errors() == []
open("my_workflow.toml", "w").write(wf.to_toml())
```

`to_dict()` / `Workflow.from_dict()` convert to and from JSON-able data. `add_slot` and `duplicate_slot` give the new slot a unique `id` (written to the file), so an editor can follow slots as they move; slots without an `id` get `"<step>"`, `"<step>_2"`, ... (not written).
