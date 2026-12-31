# Public API Status

A living tracker of sclab's public API. It is not a freeze: the API is still
growing. It lists what is public now, the private internals that clients used
before their public equivalent landed, and what is being added. See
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
- `sclab.features()`: one `{name, used_by, extra, pip, steps, modules,
  installed}` per optional feature; `sclab.warm_imports(features=None)`:
  imports their `modules` (`"core"`: what building a `Session` imports),
  returns `[{module, ok, error?}]`, never raises
- `sclab.estimate_n_hvg(params, n_vars)`, `sclab.history_hash(history)`
- `sclab.SCLabDashboard`, `sclab.Workspace`
- Submodules: `session`, `io`, `methods`, `workflows`, `resources`,
  `plot_presets`, `citations`

### `sclab.session`

- `Session(adata, *, counts_layer, batch_key, copy, source, max_barcodes, workflow)`
- Properties: `adata`, `broker`, `workflow`, `bytes_to_load`
- Setup and listing: `set_workflow`, `workflows`, `plot_presets`, `steps`,
  `refresh`, `refresh_steps`
- Panels and runs: `panel_state`, `unset`, `estimate`, `run`, `run_action`
- Selections: `store_selection`, `selection_count`, `selection_mask`,
  `mask_lines`
- Selection `filters`: `{column: {op: value}}`, one op per column, ANDed; ops
  `isin`, `not_in`, `between`, `ge`, `le`, and `isna`, `notna` (value `true`);
  `isin` alone also takes `na` (bool), `true` to add the missing values
- Selection `"not"`: `{"not": {"filters"?, "shape"?, "mask"?, "not"?}}`, ANDed
  with the other keys and negated; an empty one is a `ValueError`. Accepted by
  `selection_mask`, `selection_count`, `mask_lines`, `filter_rows`,
  `apply_label`, `cells_selection`, `order_fit_selection` and workflow defaults
- Data: `load_x`
- History and output: `replay`, `history`, `history_hash`, `results`,
  `result_views`, `to_code`
- `read_results`, `read_step_history`

### `sclab.io`

- `read_adata`, `load_x`, `open_zarr`, `gene_values`, `write_web_zarr`,
  `mtx_missing`, `peek_shape`, `zarr_store`, `read_table`
- `register_reader`, `unregister_reader`, `readers` (`[{suffix, label,
  plugin}]`, sclab's own and the plugins')

### `sclab.methods`

- Registration: `register_step` (`replace=True`: a subclass takes over a
  registered step), `unregister_step`, `register_viewer`,
  `unregister_viewer`, `register_workflow`
- `list_steps(load=False)`: the registered steps and the reserved ones, as
  `{name, description, label, short_label, category, order, pipeline, hidden,
  plugin, reserved, loaded}`
- `registered_steps(load=False)`: the registered step classes by category;
  `LazyStep`: an entry not imported yet
- Step classes: `QC`, `Preprocess`, `PCA`, `Integration`, `Neighbors`, `UMAP`,
  `Cluster`, `DoubletDetection`, `SubsampleCells`, `GeneExpression`,
  `DifferentialExpression`, `ScType`, `GuidedPseudotime`, `TransferMetadata`,
  `AttachMetadata`, `AttachGeneInfo`

### `sclab.workflows`

- `Workflow`, `Slot`, `load`, `builtin`, `register`, `unregister`, `CONDITIONS`, `PLOT_KEYS`

### `sclab.resources`

- `register`, `unregister`, `get`, `available`, `cache_dir`, `path`,
  `is_cached`, `name_of`

### `sclab.plot_presets`

- `register`, `unregister`, `available`

### `sclab.citations`

- `register`, `unregister`, `registered`

### `sclab.settings`

- `use_r` (also set by the environment variable `SCLAB_USE_R`)

### `sclab.dataset.processor.schema` (step param types)

- Params: `Int`, `IntRange`, `Float`, `Bool`, `Text`, `Choice`, `File`, `Data`,
  `GeneSets`, `Layers`, `CountsLayer`, `ObsColumns`, `ObsValues`, `ObsmKeys`, `ObsmWidth`,
  `VarColumns`, `BatchKey`, `BatchValues`
- Base and helpers: `Param`, `Action`, `Source`, `option_pairs`, `resolve`,
  `step_schema`, `step_category`, `step_title`

### `sclab.dataset.processor.viewers`

- Views: `Table`, `Figure`, `Markdown`, `Group`
- `register_viewer`, `unregister_viewer` (also in `sclab.methods`)

### `sclab.dataset.processor.codegen`

- `call`, `literal`, `Name`, `ADATA`, `register_step_codegen`,
  `unregister_step_codegen`

### `sclab.dataset.processor.step`

- `ProcessorStepBase`, `BasicProcessorStep` (base classes for custom steps)

### `sclab.preprocess`

- `add_metadata`, `match_metadata`, `transfer_metadata`, `propagate_metadata`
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
  `fit_path`, `fit_loop`, `periodic_genes`, `gene_peaks`, `principal_curve_order`,
  `NotPeriodicError`, `TooFewCellsPerBinError`, `TooFewBinsError`,
  `NotRawCountsError` (also in `sclab.utils`), and the other
  names in its `__all__`
- `labeling` (`labeling.sctype`: `read_markers`, `describe_markers`,
  `classify_cells`)

### `sclab.utils`

- Layers: `layer_keys`, `layer_options`, `layer_scaled`, `unscaled_layer`,
  `x_name`, `x_label`, `x_scaled`, `set_x_name`, `looks_like_raw_counts`,
  `check_raw_counts`, `NotRawCountsError` (a `ValueError` subclass, `code`
  `"not_raw_counts"`)
- Columns: `text_columns`, `text_or_category_columns`
- Data: `gene_values`, `write_excel`
- Dashboard helpers: `CodeActions`, `LazyOutput`, `set_options_keep_value`,
  `show_outputs`

## (b) Private internals used by clients

The private names clients (sclab-web) imported now have public equivalents,
listed in (a). The private names still work, without a warning, while the
clients move to the public ones.

| Private (where) | Public |
|-----------------|--------|
| `FEATURES` (`sclab._compat`) | `sclab.features()` |
| `get_sclab_methods(load=False)` (`sclab._methods_registry`) and `EDITS` (`sclab.dataset.processor._column_edit`) | `sclab.methods.list_steps(load=False)` (reserved steps flagged `reserved`) |
| `_lazy_store` (`sclab._io`) | `sclab.io.zarr_store(adata)` |
| `peek_shape` (`sclab._io`) | `sclab.io.peek_shape(path)` |
| `_readers.*` (`sclab._readers`) | `sclab.io.readers(kind="adata")` |
| `_n_hvg` (`sclab._estimate`) | `sclab.estimate_n_hvg(params, n_vars)` |
| `selection_mask` (`sclab.dataset.processor._selection_code`) | `Session.selection_mask(filters, shape, mask)` |
| `_mask_lines` (`_selection_code`) | `Session.mask_lines(params)` |
| `history_hash` (`sclab.dataset.processor._history`) | `Session.history_hash()`, `sclab.history_hash(history)` |
| `match_metadata` (`sclab.preprocess._add_metadata`) | `sclab.preprocess.match_metadata` |
| `read_table` (`_add_metadata`) | `sclab.io.read_table` |
| `resources._registry`, `resources._path` | `sclab.resources.path(name)`, `sclab.resources.is_cached(name)`, `available()` |
| module names for import warming | the `modules` of `sclab.features()`, `sclab.warm_imports(features=None)` |
| `get_sclab_methods(load=False)` and `LazyStep` (`sclab._methods_registry`), for the classes | `sclab.methods.registered_steps(load=False)`, `sclab.methods.LazyStep` |
| sclab's core module names for import warming | `sclab.warm_imports("core")` |
| `resources.name_of` (not in `__all__`) | `sclab.resources.name_of(path)` |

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
- Recorded `drop_embeddings` (`Session.run("drop_embeddings", {"keys": [...]})`,
  `ProcessorCore.drop_embeddings(keys)`) and
  `ProcessorCore.embedding_dependants(key)` (`session.processor.embedding_dependants`)
- Genome registry: `sclab.genomes` (`load`, `presets`, `Registry`,
  `count_matches`, `sniff_annotation`), `registry=` in `guess_genomes`,
  `dataset_info.check` and `Session.dataset_info`
- Genome registry format v2: the `strains` section (`Registry.strains`),
  genome `strain` / `accession` / `refseq_accession` and the derived
  `strain_name`, `strain_taxon_id` and annotation `accession`;
  `sniff_annotation`'s `"strain"`; dataset info `strain` and the genome
  `accession`; `accession` in `Session.dataset_info()["suggested"]["genome"]`
- Reference library: the registry `references` section (`Registry.references`),
  `sclab.genomes.gtf_gene_ids`, `gtf_genes`, `read_gene_table`,
  `read_gene_source`, `gene_table_sha`, `source_holds`, `assign_components`,
  `assign_summary` (and their `gene_tables`); dataset
  info `organisms` and `reference`; `organisms` and `reference` in
  `Session.dataset_info()["suggested"]`
- Gene alias tables: `sclab.genomes.read_gene_aliases` (`format`
  `"auto"` / `"long"` / `"veupathdb"`; columns `alias`, `gene_id`, `kind`,
  `source`, `source_release`, `genome`), `resolve_gene_ids` (`gene_id`,
  `status`, `targets`), `HOSTED_URL` and hosted stems in `read_gene_source`;
  `attach_gene_info(..., aliases=, genes=, alignment_release=)`, its var
  columns `gene_id_current` / `gene_id_status` / `gene_id_targets`, its
  `genome=`, the summary's `status_counts` / `provenance` and
  `uns["sclab"]["gene_info"]`; Attach Gene Info's `aliases`,
  `alignment_release`, `genes` and `genome` params; with `genome`, per-gene
  tagging (var `gene_genome`, `n_tagged` / `n_conflict`)
- Combined references: `sclab.genomes.detect_prefixes` (rows `prefix`,
  `genome`, `n`, `examples`, `how`, `needs_split`, `column`; `PREFIX_RESOLVED`,
  `PREFIX_COMMON`), `sclab.genomes.find_genome`,
  `sclab.tools.annotate.split_genomes` (targets `{"genome", "code"}`, a
  genome code or id string, `"extra"`, None; var `gene_id` / `gene_genome`;
  `name_column=True` and var `gene_name`, the summary's `name_column`;
  `id_column="auto"`, the summary's `id_column`, `n_id_fallback`,
  `name_source`; `uns["sclab"]["split_genomes"]` with `name_column`,
  `id_column`, `name_source` and `added`) and the step `SplitGenomes`
  ("Split Genomes", `split_genomes`; params `name_column`, `id_column`); `gene_genome == "extra"` (sclab-reads' extra
  sequences, skipped by `attach_gene_info`, `n_extra`); `attach_gene_info`'s
  `key` default (`gene_id` with given tags) and tag selection
  (`n_selected`, `selected_by`)
- Gene sets: `sclab.gene_sets` (`validate`, `to_json`, `parse_gene_list`,
  `match`, `read_obo`, `Ontology`, `read_gaf`, `go_collections`),
  `sclab.preprocess.gene_set_scores` and the step `GeneSetScores` ("Gene Set
  Scores", `gene_set_scores`)
- Matching gene lists on `var["gene_id"]` or another `var` column:
  `sclab.gene_sets.match_key(adata, genes=None)` (with `genes`: the column
  most of them match),
  `match(..., ids=None)`, `schema.GeneSets.matched(..., ids=None)`, `key=`
  of `gene_set_scores`, `sclab.tools.enrichment.ora` / `gsea` (recorded as
  `params["key"]` when set), `classify_cells` (and `describe_markers(...,
  ids=None)`); the param `gene_key` ("Match on") of Gene Set Scores,
  Enrichment and scType, and their History's `n_listed` / `n_matched`
- Periodic genes: the step `PeriodicGenes` ("Periodic Genes",
  `periodic_genes`); the errors of `sclab.tools.cellflow.periodic_genes`,
  `NotPeriodicError`, `TooFewCellsPerBinError` and `TooFewBinsError`
  (`ValueError` subclasses; `code` `"not_periodic"`, `"too_few_cells_per_bin"`,
  `"too_few_bins"`); its record `uns["periodic_genes"]["bins"]` (`edges`,
  `labels`, `n_cells`, `dropped`, `min_cells`) and the var columns
  `cosinor_curve_peak_time`, `cosinor_curve_peak_value`; Integration's
  `mask_var` takes any boolean var column
- `sclab.utils.NotRawCountsError` (also `sclab.tools.cellflow`): raised where
  input that is not raw counts is refused
- `register_step(..., replace=True)`
- Enrichment: `sclab.tools.enrichment` (`ora`, `gsea`, `COLUMNS`, the
  result table's columns) and the step `Enrichment` ("Enrichment",
  `enrichment`)
- PCA helpers: `sclab.tools.pca` (`pc_top_genes`, `pc_obs_association`,
  `pc_enrichment`, `select_pcs`, `drop_pc_subset`, the default key name
  `{key}_pcs_<ranges>` and the record `uns["pc_subsets"][key] = {pcs, source}`
  that `select_pcs` writes); `sclab.preprocess.neighbors(dims=None)`: all the
  columns of a `select_pcs` representation, else `(1, 10)` as before
- Dataset lineage: `sclab.lineage` (`content_signature`, `file_signature`,
  `read`, `refresh`, `save_as`, `to_prov`, `validate`, `SCHEMA`), the record
  `sclab.lineage/1` in `uns["sclab"]["lineage"]`; `read_adata(...,
  file_sha256=, file_name=, sign=)`; `merge_datasets(..., lineage_ids=)`;
  `sclab.io.peek_sclab(path)`;
  `sclab.preprocess.split_by_input(adata, label=None)`
