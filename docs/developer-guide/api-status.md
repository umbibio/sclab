# Public API Status

A living tracker of sclab's public API. It is not a freeze: the API is still
growing. It lists what is public now, the private internals that clients still
use (with a proposed public name for each), and what is being added. See
[Versioning and Support Policy](versioning.md) for what "public" promises.

Last surveyed: 0.5.0.dev77. Based on each module's `__all__` and the
[API Reference](../api/io.md) pages.

## (a) Public

### Top level (`sclab`)

- `sclab.settings` (`use_r`)
- `sclab.estimate`, `sclab.SLOW_ABOVE_N_CELLS`
- `sclab.read_results`, `sclab.read_step_history`
- `sclab.active_citations`, `sclab.citation`, `sclab.known_citations`
- `sclab.Missing`, `sclab.optional_dependencies`
- `sclab.SCLabDashboard`, `sclab.Workspace`
- Submodules: `session`, `io`, `methods`, `workflows`, `resources`,
  `plot_presets`, `citations`

### `sclab.session`

- `Session(adata, *, counts_layer, batch_key, copy, source, max_barcodes, workflow)`
- Properties: `adata`, `broker`, `workflow`, `bytes_to_load`
- Setup and listing: `set_workflow`, `workflows`, `plot_presets`, `steps`,
  `refresh`
- Panels and runs: `panel_state`, `unset`, `estimate`, `run`, `run_action`
- Selections: `store_selection`, `selection_count`
- Data: `load_x`
- History and output: `replay`, `history`, `results`, `result_views`, `to_code`
- `read_results`, `read_step_history`

### `sclab.io`

- `read_adata`, `load_x`, `open_zarr`, `gene_values`, `write_web_zarr`,
  `mtx_missing`
- `register_reader`, `unregister_reader`

### `sclab.methods`

- Registration: `register_step`, `unregister_step`, `register_viewer`,
  `register_workflow`
- Step classes: `QC`, `Preprocess`, `PCA`, `Integration`, `Neighbors`, `UMAP`,
  `Cluster`, `DoubletDetection`, `SubsampleCells`, `GeneExpression`,
  `DifferentialExpression`, `ScType`, `GuidedPseudotime`, `TransferMetadata`,
  `AttachMetadata`, `AttachGeneInfo`

### `sclab.workflows`

- `Workflow`, `Slot`, `load`, `builtin`, `register`, `CONDITIONS`, `PLOT_KEYS`

### `sclab.resources`

- `register`, `unregister`, `get`, `available`, `cache_dir`

### `sclab.plot_presets`

- `register`, `unregister`, `available`

### `sclab.citations`

- `register`, `unregister`

### `sclab.settings`

- `use_r` (also set by the environment variable `SCLAB_USE_R`)

### `sclab.dataset.processor.schema` (step param types)

- Params: `Int`, `IntRange`, `Float`, `Bool`, `Text`, `Choice`, `File`, `Data`,
  `Layers`, `CountsLayer`, `ObsColumns`, `ObsValues`, `ObsmKeys`, `ObsmWidth`,
  `VarColumns`, `BatchKey`, `BatchValues`
- Base and helpers: `Param`, `Action`, `Source`, `option_pairs`, `resolve`,
  `step_schema`, `step_category`, `step_title`

### `sclab.dataset.processor.viewers`

- Views: `Table`, `Figure`, `Markdown`, `Group`
- `register_viewer` (also `sclab.methods.register_viewer`)

### `sclab.dataset.processor.codegen`

- `call`, `literal`, `Name`, `ADATA`

### `sclab.dataset.processor.step`

- `ProcessorStepBase`, `BasicProcessorStep` (base classes for custom steps)

### `sclab.preprocess`

- `add_metadata`, `transfer_metadata`, `propagate_metadata`
- `qc`, `preprocess`, `highly_variable_genes`, `normalize_weighted`,
  `downsample_counts`, `pca`, `neighbors`, `pool_neighbors`
- `filter_obs`, `subset_obs`, `subset_var`, `subsample_obs`
- `merge_datasets`, `merge_preview`
- Integration: `cca_integrate`, `cca_integrate_pair`, `mcca_integrate`,
  `harmony_integrate`, `procrustes_integrate`, `seurat_integrate`

### `sclab.tools`

- `de` (alias of `differential_expression.differential_expression`),
  `differential_expression`
- `expression_by_group`, `expression_trend`, `group_summary`, `score_genes`
- `select_box`, `select_polygon`
- `cellflow` (pseudotime and periodic genes): `pseudotime`, `drawn_path`,
  `fit_path`, `fit_loop`, `periodic_genes`, `principal_curve_order`, and the
  other names in its `__all__`
- `labeling` (`labeling.sctype`: `read_markers`, `describe_markers`,
  `classify_cells`)

### `sclab.utils`

- Layers: `layer_keys`, `layer_options`, `layer_scaled`, `unscaled_layer`,
  `x_name`, `x_label`, `x_scaled`, `set_x_name`, `looks_like_raw_counts`,
  `check_raw_counts`
- Columns: `text_columns`, `text_or_category_columns`
- Data: `gene_values`, `write_excel`
- Dashboard helpers: `CodeActions`, `LazyOutput`, `set_options_keep_value`,
  `show_outputs`

## (b) Private internals used by clients, with a proposed public equivalent

These are underscore names that clients (sclab-web) still import. Every row is
**proposed, not decided**: the name, the shape and whether to do it at all are
open. Until one is public, using the private name is at the client's risk.

| # | Private (where) | What the client uses it for | Proposed public name |
|---|-----------------|-----------------------------|----------------------|
| 1 | `FEATURES` (`sclab._compat`, `_compat.py:26`) | pip names and the steps per optional feature: the Packages settings and the server setup extras | `sclab.features()`: a list of `{name, used_by, extra, pip, steps, installed}` |
| 2a | `get_sclab_methods(load=False)` (`sclab._methods_registry`, `_methods_registry.py:187`) | list registered steps without loading them | `sclab.methods.list_steps(load=False)` |
| 2b | `EDITS` (`sclab.dataset.processor._column_edit`, `_column_edit.py:105`) | list reserved (column edit) steps, which are not in the registry | included in `sclab.methods.list_steps`, flagged as reserved |
| 3a | `_lazy_store` (`sclab._io`, `_io.py:425`) | view-only zarr: the store behind a lazily read AnnData | `sclab.io.zarr_store(adata)` (None if not lazy) |
| 3b | `peek_shape` (`sclab._io`, `_io.py:697`) | the shape before loading | `sclab.io.peek_shape(path)` |
| 3c | `_readers.*` (`sclab._readers`: `reader_for`, `adata_suffixes`, `table_suffixes`, the `_readers` dict) | the plugin reader registry: suffixes and labels | `sclab.io.readers(kind="adata")`: a list of `{suffix, label, plugin}`, builtin and plugin |
| 4a | `_n_hvg` (`sclab._estimate`, `_estimate.py:259`) | the HVG count a Preprocess run will keep | `sclab.estimate_n_hvg(params, n_vars)` |
| 4b | `selection_mask` (`sclab.dataset.processor._selection_code`, `_selection_code.py:142`) | the boolean mask of a recorded selection | `Session.selection_mask(...)` |
| 4c | `_mask_lines` (`_selection_code.py:234`) | readable lines describing a mask | `Session.mask_lines(params)` |
| 4d | `history_hash` (`sclab.dataset.processor._history`, `_history.py:178`) | the hash of the History | `Session.history_hash()` (and `sclab.history_hash(history)` for a bare list) |
| 5a | `match_metadata` (`sclab.preprocess._add_metadata`, `_add_metadata.py:75`) | the Attach Metadata preview and matching | `sclab.preprocess.match_metadata` |
| 5b | `read_table` (`_add_metadata.py:26`) | reading the table for the preview | `sclab.io.read_table` (now public; the old path still works) |
| 6 | `resources._registry` and `resources._path` (`resources.py:52`, `resources.py:121`) | plugin resource files offered to File params, and their cached path | `sclab.resources.path(name)` (cached path without downloading, None if absent) and `sclab.resources.is_cached(name)`; `available()` already lists the registry |
| 7 | Module-name strings in the app's import warming | import the heavy modules ahead of use | the `modules` of `sclab.features()`, plus `sclab.warm_imports(features=None)` |

Notes:

- Row 1: `Feature` also carries `modules` and `extra`; `features()` would expose
  all of its fields.
- Row 3c: `register_reader` and `unregister_reader` are already public; only the
  listing is missing.
- Row 6: `resources.cache_dir()` is already public.

## (c) In progress

API being added now. Update this list as items land or change.

- UMAP params and a layout function
- `Step.inputs(params, adata)`, where a run reads (as `Step.outputs`), and
  both in `Session.panel_state()` as `"outputs"` and `"inputs"`
- Gene annotation reading
- `filter_rows` embedding ranges
- Multi-genome 10x
- Dataset info: `sclab.dataset_info` (`FIELDS`, `Field`, `fields`, `read`,
  `write`, `check`, `cellxgene_check`, `SCHEMA_VERSION`, `SCHEMA_URL`), the
  step `DatasetInfo` ("Edit Dataset Info", `dataset_info`) and
  `Session.dataset_info()`
- Column edit `to_categorical` (numeric obs / var column to categorical;
  `sclab.utils.numeric_to_categorical`, `sclab.utils.looks_categorical`)
- Genome registry: `sclab.genomes` (`load`, `presets`, `Registry`,
  `count_matches`, `sniff_annotation`), `registry=` in `guess_genomes`,
  `dataset_info.check` and `Session.dataset_info`
