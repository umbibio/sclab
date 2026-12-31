# Custom Processor Steps

A processor step is a panel of the dashboard with a Run button. To add your
own, subclass `ProcessorStepBase`, declare its parameters in `params`, and
write `function`, which gets the parameter values as keyword arguments.

```python
from sclab import SCLabDashboard
from sclab.dataset.processor import schema
from sclab.dataset.processor.step import ProcessorStepBase


class ScaleCounts(ProcessorStepBase):
    name = "scale_counts"  # unique identifier
    description = "Scale Counts"  # the panel's title
    params = [
        schema.Choice("layer", "Layer", schema.Layers(), schema.CountsLayer()),
        schema.Float("factor", "Factor", 1.0, min=0.1, max=10.0, step=0.1),
        schema.Bool("log", "Log1p", True, help="Log-transform after scaling"),
    ]

    def validate(self, params):
        if params["layer"] is None:
            return "Choose a 'Layer'"  # disables Run and shows the reason
        return None

    def function(self, layer, factor, log):
        adata = self.parent.dataset.adata
        ...  # your analysis
        self.broker.publish("dset_anndata_layers_change")  # refresh the dashboard


dash = SCLabDashboard(adata)
dash.processor.add_steps(ScaleCounts, "My steps")
```

The dashboard builds the widgets from `params`, keeps their options up to date
as the data change, and records each run in the step history.

## Parameters

Each parameter takes a name (the keyword passed to `function`), a label, a
default, and optionally `help` (a short tooltip).

| Parameter | Shown as |
|---|---|
| `Int(name, label, default, min=None, max=None)` | a number field (bounded if `min` or `max` is given) |
| `Float(name, label, default, min=None, max=None, step=None, log=False)` | a number field, or a slider with both `min` and `max` (`log=True`: on a log scale) |
| `Bool(name, label, default)` | a checkbox |
| `Text(name, label, default, placeholder="", options=None)` | a text field; with `options` (e.g. gene names), typed with completion, keeping only an offered value |
| `Choice(name, label, options, default, multiple=False)` | a dropdown, or a list to select several values |
| `IntRange(name, label, default, min, max)` | a range slider |
| `Data(name, label, default=None)` | no control: a JSON value the step sets from an interaction (e.g. a path drawn on the plot); another UI passes it |
| `GeneSets(name, label, kind=None, multiple=True)` | no control: a list of gene sets, which another UI fills, e.g. from the reference's gene sets (see [Gene set inputs](#gene-set-inputs)) |
| `File(name, label, accept, default=None, kind=None, record_as=None, what="File")` | a file picker (the notebook folder, a URL download, an upload) for the suffixes in `accept`, e.g. `(".csv", ".csv.gz")`; the value is the path, relative to the working directory, or None. `kind` is a free hint for other UIs (e.g. `"table"`, `"markers"`, `"h5ad"`) |

`options` is a list of values, a list of `(label, value)` pairs, or a
`{label: value}` dict.

### Gene set inputs

`GeneSets` takes a list of [gene sets](../user-guide/gene-sets.md):
`{"id", "name", "kind", "component", "genes", "source"}`. `None` or `[]` means
not set. `kind` (`"qc"` or `"enrichment"`, None: any) is what a UI offers, and
a set of the other kind is refused. `multiple=False` allows one set at most;
the value is still a list.

Headless, you may give gene ids instead: a list of ids is one set, a list of
such lists one set each. They get the ids `set_1`, `set_2`, ... and the
parameter's kind (`"qc"` if None). `function` and the generated code always get
set dicts.

A set that is not valid blocks the run with its reason, so `validate` only has
to check that there is one. `schema.GeneSets.matched(sets, adata.var_names)`
gives `{set id: number of genes found}`.

```python
class SetTotals(ProcessorStepBase):
    name = "set_totals"
    description = "Set Totals"
    params = [schema.GeneSets("sets", "Gene sets", kind="qc")]

    def validate(self, params):
        return None if params["sets"] else "Choose the gene sets"

    def function(self, sets):
        adata = self.parent.dataset.adata
        for s in sets:
            genes = gene_sets.match(s["genes"], adata.var_names)["matched"]
            total = adata[:, genes].X.sum(axis=1)
            adata.obs[f"total_{s['id']}"] = np.ravel(total)
        self.broker.publish("dset_metadata_change", self.parent.dataset.metadata)


session = sclab.session.Session(adata)
session.processor.add_steps(SetTotals, "My steps")
session.run("Set Totals", {"sets": [["RPL3", "RPS6"]]})
```

(`gene_sets` is `from sclab import gene_sets`.)

#### What is saved

`session.history()`, `read_step_history(adata)`, `outputs` and `inputs` all
give the sets in full, so `other_session.replay(session.history())` works on
other data. In `adata.uns`, the stored history holds a reference per set:

```json
{"ref": "set_1@1a2b3c4d", "id": "set_1", "name": "Set 1", "kind": "qc",
 "n": 2, "sha": "1a2b3c4d..."}
```

and the full sets are in `adata.uns["sclab"]["gene_sets"]`, JSON text
`{ref: set}`, never summarized, each stored once. `sha` is the sha256 of the
set as JSON with sorted keys, no spaces, UTF-8 (the genes in their order), and
`ref` has its first 8 characters, so a set edited and run again gets another
ref. `full_gene_sets=False` gives the references instead
(`sclab.history_hash` is of the full form).

A reference whose set is missing from the data, or does not match its `sha`,
stays a reference, and a replay of it is refused before anything is applied.
So is a replay of references on data that does not store their sets.

### File inputs

A run of a step with a `File` parameter records, next to the path, the file's
name, sha256 and size: `<prefix>_file`, `<prefix>_sha256` and `<prefix>_size`.
The prefix is the parameter's name without a trailing `_path`
(`markers_path` gives `markers_file`, `path` gives `path_file`), or
`record_as`. Replaying the history refuses up front, nothing applied, if the
file is missing or its sha256 differs: "File 'meta.csv' is missing or changed
(sha256 differs)" (`what` replaces "File"). This needs no code in the step,
also if it overrides `resolved_params` (calling `super()`) or
`replay_problem`. Headless, pass the path; write the file first.

```python
schema.File("path", "Table", (".csv", ".tsv", ".csv.gz"), kind="table"),
```

## Options and defaults from the data

Options, defaults and bounds can come from the dataset. They are re-evaluated
whenever the data or the step's parameters change:

| Source | Value |
|---|---|
| `Layers(exclude_log1p=False)` | the layer names |
| `ObsColumns(include=None)` | obs columns (text and categorical, or of the dtypes in `include`), after an empty choice |
| `ObsValues("param")` | the values of the obs column chosen in another parameter |
| `ObsmKeys()`, `ObsmKeys(prefer="X_pca")` | the obsm keys; as a default, the preferred key if present |
| `ObsmWidth("param", otherwise=30)` | the number of columns of the chosen obsm entry |
| `VarColumns("bool")` | var columns of a dtype, after an empty choice |
| `BatchValues()`, `BatchKey()` | the batch values and the batch key of the dashboard |
| `CountsLayer()` | the counts layer of the dashboard |

A parameter whose default comes from the data follows it until the user picks
another value. Your own function of `(step, params)` works as well.

## Showing and enabling controls

`visible` and `enabled` take a function of `(step, params)`, where `params`
holds the current values:

```python
schema.Bool("override", "Override layer", False),
schema.Choice(
    "layer", "Layer", schema.Layers(), schema.CountsLayer(),
    enabled=lambda step, p: p["override"],
),
```

A hidden parameter is still passed to `function`. With `omit_hidden=True` it is
left out, so `function` uses its own default.

A label can also be a function of `(step, params)`, e.g. to name the layer
used unless overridden.

## Extra buttons

`actions` adds buttons below Run. Each calls the step's method of the same
name:

```python
actions = [
    schema.Action(
        "plot_summary",
        "Plot summary",
        enabled=lambda step, p: "summary" in step.parent.dataset.adata.uns,
    )
]

def plot_summary(self):
    ...
```

## Declaring results

After a successful run, sclab records what a step produced in
`adata.uns["sclab"]["results"]`, so other interfaces can list the results
without knowing each step (`sclab.read_results(adata)`,
`Session.results()`). A step declares them with a static `outputs` method:
one dict per result, with a `kind` (`"table"`, `"obs_columns"`,
`"var_columns"`, `"embedding"` or `"graph"`), the `location` of the data and
a `title`. For a step that adds an obs column:

```python
@staticmethod
def outputs(params, adata):
    return [
        {
            "kind": "obs_columns",
            "location": {"obs": ["scaled_total"]},
            "title": f"Scaled totals (factor {params['factor']})",
        }
    ]
```

`params` are the run's recorded params. `location` maps `obs`/`var` (column
lists), `obsm`/`varm`/`uns` (a key), `obsp`/`varp`/`layers` (key lists) to
where the data is, and `"table"` to a table inside `uns[location["uns"]]`.
Keys not in the data are left out, so list optional outputs too. sclab adds
`id`, `step`, `history` (the history entry's index) and `created`. A record
replaces earlier ones that share a key with it (a re-run overwriting the same
data), and records whose data is gone are not returned. It is a static
method because data saved before results were recorded get their records
rebuilt from the history, without an instance. Steps without `outputs`
record no results.

List the other data the step writes too, as records without `kind` (they are
not results, and not recorded): `{"location": {"uns": "my_params"}}`, or
`{"location": {"X": "X"}}` for a step that replaces `adata.X` (as
Preprocess). `Session.panel_state()["outputs"]` gives them all before a run,
e.g. for a queue of steps where a later step chooses what an earlier one will
write. There `params` are what the run would record, maybe incomplete (a
param not chosen yet is missing or None): `outputs` must not raise, return
what it can, or `[]`. An exception is logged and counts as `[]`.

## Declaring inputs

A static `inputs` method lists where the step reads, with the same locations,
one `{"location": ...}` per input (`{"X": "X"}`: it reads `adata.X`):

```python
@staticmethod
def inputs(params, adata):
    layer = params.get("layer")
    return [{"location": {"layers": [layer]}}] if layer else []
```

`Session.panel_state()["inputs"]` gives them with `params` as for `outputs`,
and the same rules: it must not raise; an exception is logged and counts as
`[]`. `[]` (the default) means not declared, not "reads nothing".

## Registering a step

Steps registered with `register_step` are added to every dashboard
built afterwards:

```python
from sclab.methods import register_step

register_step("Processing", order=25)(ScaleCounts)
```

`order` sorts the steps. sclab's core pipeline uses multiples of 10 (QC 10,
Preprocess 20, PCA 30, Integration 35, Neighbors 40, UMAP 50, Cluster 60), so a
step can go between two of them. `pipeline=True` marks a step of the core
pipeline, and `short_label` gives a label of up to 14 characters for compact
lists of steps.

A step's `name` and `description` must be unique: registering a different class
with a name or description that is already taken (by sclab or another plugin)
raises `ValueError` at once, so one clash cannot stop datasets from opening.
Registering the same class again, also after a module reload, replaces its
entry. `unregister_step(step)` (a name, a description or the class)
removes a step: dashboards and sessions built afterwards no longer have it.

To change one of sclab's steps (or another plugin's), subclass it and register
the subclass with `replace=True`:

```python
from sclab.methods import PeriodicGenes, register_step


class MyPeriodicGenes(PeriodicGenes):
    def tool(self, params):
        return "Python · my_package.periodic_genes"


register_step("Analysis", replace=True)(MyPeriodicGenes)
```

The subclass takes the place of the registered step that has both its `name`
and `description`, for dashboards and sessions built afterwards. Keep both as
inherited: History entries record the description, so histories recorded with
the original replay with the subclass. If only one of the two matches another
step, `register_step` raises `ValueError` as without `replace`.
`unregister_step` removes the subclass; it does not bring the original back.

A step whose constructor raises (any exception, not only `ImportError`) is
listed as unavailable, with "Type: message" as the reason and its traceback
logged as a warning; the other steps and the dataset are unaffected.

## Registering a workflow

A plugin can ship workflows (TOML files, see the user guide's Workflows page)
and register them on import, so that `sclab.workflows.builtin()`,
`load(name)`, the dashboard's Workflow picker and `Session.workflows()` list
them after sclab's own:

```python
from importlib.resources import files

from sclab.methods import register_workflow  # = sclab.workflows.register

register_workflow(files("my_plugin.workflows") / "droplet_qc.toml")
```

`register_workflow(source, name=None, *, plugin=None)` takes a `Workflow`, a
path or a package resource. `name` is its key (default: the file's name
without `.toml`, or the workflow's `name`); `load` finds it by its key or its
name, in any case. `plugin` is the label shown after its name, e.g. "Droplet QC
(my_plugin)" (default: the calling module's top-level package);
`Session.workflows()` gives it as `"plugin"` (None for sclab's own).

It is checked as `load` checks a file, and its own fields as
`Workflow.validate` does, at once: errors raise `ValueError`. A key or name
already taken (by sclab or another plugin) raises `ValueError` too;
registering the same file, or the same workflow, again replaces its entry.
Its steps are checked only when the workflow is set (a step not installed is
a warning), since a plugin may register its steps after its workflows.

### Estimates for your step

`sclab.estimate` has models for sclab's own steps only. For your own, define
the optional classmethod `estimate(params, n_obs, n_vars)` on the step; it is
used by `Session.estimate` and `panel_state()["estimate"]`:

```python
@classmethod
def estimate(cls, params, n_obs, n_vars):
    return {
        "memory_bytes": 40 * n_obs,  # peak memory above the current usage (int)
        "seconds_hint": 1e-5 * n_obs,  # single-threaded run time (float)
        "basis": "~ 40 B per cell",  # the model in words (str)
    }
```

Return None (the default) for no model. It must be cheap; an exception is
logged and counts as no model.

## Steps that build their own widgets

A step can also build its ipywidgets itself and pass them to
`super().__init__(parent, fixed_params, variable_controls)`. This still works,
but such a step only runs in the Jupyter dashboard. Prefer `params`.

## Headless use

Steps that declare `params` also run without Jupyter or widgets, through a
`Session`. It records the same history and writes the same code as the
dashboard:

```python
from sclab.session import Session

session = Session(adata)  # counts_layer=, batch_key= as in SCLabDashboard
session.steps()  # each step's schema, with "available", "unavailable", "needs"
session.panel_state("QC", {"min_genes": 10})  # options, "reason", "needs", ...
session.run("QC", {"min_genes": 10})  # the new history entry, plus "plot"
session.run_action("Combine Doublet Calls", "drop_doublets")
session.history()
print(session.to_code())
```

Steps are named by their `description`. They run synchronously, background
steps included. `run()` and `run_action()` return the new history entry
(none for an action that records nothing) plus `"plot"`: the plot controls the
step asked the plotter for with `ctrl_value_change_request` (e.g.
`{"data_key": "metadata", "selected_axes_1": "rank_bin"}`, a workflow's `plot`
keys only, merged in order, then the slot's `plot`), or None. A plot-only step
needs nothing more for a web app to show its plot. A step that builds its own widgets is listed as unavailable.
`needs` lists the pip/micropip distributions to install when a missing
optional package is the reason: in `steps()` for a step that could not be
built, in `panel_state()` for the chosen method, flavor or backend (e.g.
`["pydeseq2"]` for Differential Expression with
`method="pseudobulk_deseq2"`); `[]` otherwise.
`sclab.read_step_history(adata)` reads the history that sclab saved in an
AnnData.

Inputs that the dashboard takes through an interaction are plain params
headless:

- Attach Metadata: `path`, a table file relative to the working directory.
  Write the file first (in the browser, into Pyodide's file system, e.g.
  `uploads/meta.csv`), then
  `session.run("Attach Metadata", {"path": "uploads/meta.csv", "key": "sample"})`.
  `on` (the table's key column) defaults to its first column, `columns` to
  the others.
- Attach Gene Info: `path`, a GTF or GFF3 file (`.gtf`, `.gff`, `.gff3`,
  optionally `.gz`); write it first, as for Attach Metadata. A run records
  its sha256 (a replay refuses a changed file) and `matched`, `total`,
  `added` (the `var` columns written) and `strip_version`.
- Edit Dataset Info: `info`, the fields to set (see `sclab.dataset_info`), e.g.
  `session.run("dataset_info", {"info": {"title": "Lung", "tissue_ontology_term_id":
  {"from": "sample", "map": {"s1": "UBERON:0002048"}}}})`.
  `session.dataset_info()` gives the fields, the checklists and the field schema.
- Column edits of `obs` / `var`: `drop_columns`, `add_column`, `set_categories`
  and `to_categorical` (a numeric column, such as integer cluster ids loaded by
  Attach Metadata, to an unordered categorical, e.g.
  `session.run("to_categorical", {"axis": "obs", "column": "cluster"})`).
  `sclab.utils.looks_categorical(series)` tells a UI when to offer it.
- Delete embeddings: `drop_embeddings`, `keys` a list of `obsm` keys, e.g.
  `session.run("drop_embeddings", {"keys": ["X_pca"]})`; one History entry,
  replayed, generating `del adata.obsm["X_pca"]`. An unknown key raises
  `ValueError` before anything is deleted or recorded. To warn first,
  `session.processor.embedding_dependants("X_pca")` lists the labels of the
  steps built on it (e.g. `["Neighbors", "UMAP", "Cluster"]`), from the
  History entries' declared `Step.inputs` / `Step.outputs`, then from `uns`
  params (`use_rep`, `neighbors_key`) for data made outside the History. It
  misses steps that declare no inputs and scanpy results of the default
  `uns["neighbors"]` graph (their params do not name it).
- Cell type (scType): `markers_path`, a marker file's path (a `File`
  parameter); write the file first, as for Attach Metadata.
  `sclab.tools.labeling.sctype.describe_markers(path, var_names=...)` gives
  its format, columns (`ambiguous_columns`: ask for them), tissues and the
  number of marker genes found. The history records the file's sha256; a
  replay refuses if the file is missing or changed.
- Guided Pseudotime: `guide`, the path drawn on the plot,
  `{"path": <SVG path data in the plot's coordinates, or "auto">,
  "basis": <obsm key, or None for obs columns>, "dims": [x, y]}`, e.g.
  `session.run("Guided Pseudotime", {"use_rep": "X_pca", "guide":
  {"path": "auto", "basis": "X_umap", "dims": [0, 1]}})`.
  `sclab.tools.cellflow.drawn_path` gives the positions a drawing previews.
- Gene Expression draws nothing headless: it records the view;
  `sclab.utils.gene_values(adata, gene, layer)` gives the values to plot.

### Data not loaded yet

A `Session` also takes an AnnData read with
`sclab.io.read_adata(path_or_url, lazy=True)`, whose X and layers stay in the
Zarr store (or the local `.h5ad` file, open until `load_x()`):

```python
session = Session(sclab.io.read_adata(url, lazy=True))
session.panel_state("PCA")["reason"]  # "Load the data into memory first"
session.run("UMAP")  # reads the neighbor graph only: runs
session.bytes_to_load  # decoded bytes of X and the layers, e.g. 1.2e9
session.load_x(progress=lambda done, total: ...)  # then as an eager session
```

Steps that read X or the layers, or change the cells, wait for
`load_x()`. Neighbors, UMAP, Cluster, Transfer Metadata, Guided
Pseudotime, Attach Metadata and Combine Doublet Calls run; Gene Expression
and `sclab.utils.gene_values` read X, or a layer, from the store's
gene-major copy (written by `sclab.io.write_web_zarr`; an `.h5ad` has
none, so there they wait for `load_x()` too). Estimates use the store's
metadata. A custom step that reads neither X nor the layers and
keeps the cells and genes sets `lazy_ok = True` to run too.

### Resource estimates

`session.estimate(step, params=None)` (also `panel_state()["estimate"]`, None
while the step cannot run) and `sclab.estimate(step, params, adata)` give a
rough peak memory and time of a run, from the data's shape only:

```python
session.estimate("Doublet Detection", {"flavor": "scrublet"})
# {"memory_bytes": 2188800000, "seconds_hint": 25.2,
#  "basis": "~ 2.2 GB: counts 20k×20k, 40M nnz"}
```

`memory_bytes` is the expected peak above the current usage, `seconds_hint`
a single-threaded time; both are None for steps without a model. Expect a
factor of 2 either way. Under Pyodide they are scaled for wasm. The models
are fitted by `benchmarks/step_resources.py` (see its docstring to re-run it).
`sclab.SLOW_ABOVE_N_CELLS` (20,000) is the cell count above which the exact
k-NN of Neighbors and scrublet gets slow in the browser.
