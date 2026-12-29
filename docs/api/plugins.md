# Plugin helpers

Public helpers for packages that register steps with `register_step`.

## What a plugin can register

A plugin registers on import. Every `register` takes `plugin=` (default: the
calling module's top-level package). Registering the same thing again is a
no-op. A different entry under a name that is already taken raises
`ValueError`. Registration imports no anndata, scanpy or matplotlib, so it
also works in Pyodide.

- **Steps:** `sclab.methods.register_step(category, ...)(cls)`, and
  `unregister_step`. `replace=True` lets a subclass take over a registered
  step. See the developer guide's Custom Processor Steps.
- **Workflows:** `sclab.workflows.register(source, name=None)`, a `Workflow`,
  a `.toml` path or a package resource, and `unregister(name)`.
- **File params:** `schema.File(name, label, accept, kind=...)` in a step's
  `params`. A run records the file's name, sha256 and size.
- **Resources:** files offered for download by URL and sha256, such as
  references or marker lists:
  `sclab.resources.register(name, url, sha256, *, filename=None, kind=None,
  license=None, citation=None, description="", size=None)`.
  `sclab.resources.get(name, progress=None)` downloads the file once into the
  cache and checks its sha256 (a mismatch raises `ValueError`); it returns the
  path. `available(kind=None)` lists the resources and `unregister(name)`
  removes one. `path(name)` gives where the file is, or goes, in the cache
  without downloading it, `name_of(path)` the resource whose cached file
  `path` is (or None), and `is_cached(name)` whether it is there. The cache is `$SCLAB_CACHE_DIR`, else
  `$XDG_CACHE_HOME/sclab`, else `~/.cache/sclab`. A `File` param with the
  same `kind` offers the resources of that kind: the dashboard's picker lists
  them, and `step_schema` and `panel_state` give them as the param's
  `resources` (`[{name, description, size, license, citation}]`). A run on a
  resource's file records `<prefix>_resource` next to `<prefix>_sha256`. If
  `citation` is a citation key, the run cites it.
- **File readers:** `sclab.io.register_reader(suffixes, fn, *, kind="adata",
  label=None)`, and `unregister_reader(suffixes, kind="adata")`. With
  `kind="adata"`, `fn(path) -> AnnData` reads the files `read_adata` does not
  read itself: local files, URLs (downloaded first) and the dashboard's data
  loader. With `kind="table"`, `fn(path, **kwargs) -> DataFrame` reads an
  obs/var table wherever sclab reads one (`read_table`: Attach Metadata and
  scType markers). The kwargs are `read_table`'s, such as `nrows=0` for the
  header only, and a reader may ignore them. A suffix that sclab reads itself
  raises `ValueError`. A `File` param whose `accept` holds the token
  `"table"` offers every table type, sclab's and the plugins'.
  `step_schema` gives `accept` expanded.
- **Plot presets:** named plot views:
  `sclab.plot_presets.register(name, label, *, plot, when=None)`, and
  `unregister(name)` and `available()`. `plot` uses the format of a workflow
  slot's `plot` table (`sclab.workflows.PLOT_KEYS`). `when` is None (always),
  a workflow condition (`"has_batches"`, `"has_counts"`), `"obs:<column>"` or
  `"obsm:<key>"`. `Session.plot_presets()` lists the presets whose `when`
  holds (`[{name, label, plot, when, plugin}]`), and the dashboard's Views
  dropdown, above the plot controls, applies one.
- **Citations:** `sclab.citations.register(key, entry)`, `unregister(key)`,
  and `registered()` (`{key: entry}` of the plugins' references). `entry` is a BibTeX entry or a dict in the format of
  sclab's own references: `use`, `kind` ("article", "preprint" or
  "software"), `authors` as `(family, given)` pairs, `title`, `journal`,
  `year`, and optionally `volume`, `issue`, `pages`, `doi` and `url` (a `doi`
  or a `url` is required). Register the key before decorating a function with
  `@cites(key)` (`sclab._citations.cites`), which checks its keys. A run then
  cites it in the citations panel, in `sclab.active_citations` (text, BibTeX,
  RIS, dict) and in `citation(key)`. A different entry under a taken key, also
  one of sclab's, raises `ValueError`.
- **Results viewers:** `sclab.methods.register_viewer(step, fn, ...)`, and
  `unregister_viewer(step, name)`. See [Results viewers](#results-viewers).
- **Code generators:** for a step without `to_code`,
  `sclab.dataset.processor.codegen.register_step_codegen(step, fn)`
  (`fn(params) -> str | None`; `step` is the step's description, as History
  entries record it),
  and `unregister_step_codegen(step)`.

### Reloading plugins

To reload a plugin in a running process, unregister what it registered,
import it again, then call `refresh_steps()` on each open `Session`:

```python
sclab.workflows.unregister("my_flow")  # its key
unregister_viewer("my_step", "scores")  # the step as given, the viewer's name
unregister_step_codegen("My Step")  # its description
sclab.citations.unregister("myplugin2025")
sclab.methods.unregister_step("my_step")
importlib.reload(my_plugin)  # registers again
session.refresh_steps()
```

Unregistering something that is not registered raises `KeyError`, also
sclab's own workflows, code generators and citations.

`Session.refresh_steps()` builds every registered step anew (panel values go
back to their defaults) and drops the removed ones. The data, History, active
workflow and Keep / Drop edits are kept. History entries of a removed step
stay, but `replay` refuses them and `to_code` has no code for them.
Dashboards are not rebuilt: create a new one.

## Code generation

Import them from `sclab.dataset.processor.codegen`. A step's `to_code` may start
with plain `import x` / `from x import y` lines; they move to the top of the
generated script.

::: sclab.dataset.processor.codegen.call

---

::: sclab.dataset.processor.codegen.literal

---

::: sclab.dataset.processor.codegen.Name

---

::: sclab.dataset.processor.codegen.ADATA

---

::: sclab.dataset.processor.codegen.register_step_codegen

---

::: sclab.dataset.processor.codegen.unregister_step_codegen

---

## Unavailable steps

::: sclab.Missing

---

## Optional features

::: sclab.features

---

::: sclab.warm_imports

---

## Helpers for other UIs

Plain data a UI built on `sclab.session.Session` (such as sclab-web) shows
without running a step.

::: sclab.estimate_n_hvg

---

::: sclab.history_hash

---

::: sclab.session.Session.history_hash

---

::: sclab.session.Session.selection_mask

---

::: sclab.session.Session.mask_lines

---

## Package versions

A step lists the packages whose versions its History entries and the generated
script's header record in its `packages` class attribute (a tuple of
distribution names). For a step defined in a package other than sclab, that
package's version is recorded too. The History entry has them under the
optional `"step_versions"` key.

## Results viewers

A step's results can be shown as tables, plotly figures and short text, in the
dashboard's Results panel and in other UIs (sclab-web), without plugin
JavaScript. A viewer is a function `fn(adata, result) -> View | None`, called
for each of the step's result records (see
[Declaring results](../developer-guide/custom-steps.md#declaring-results): a
step without `outputs` gets no views). `result` is the record (`id`, `step`,
`kind`, `location`, `title`, `history`, `created`) plus `params`, the run's
recorded params. Return None to show nothing for that result.

```python
from sclab.dataset.processor.viewers import Figure, Group, Markdown, Table
from sclab.methods import register_viewer


def scores(adata, result):
    df = adata.obs[result["location"]["obs"]]
    fig = {"data": [{"type": "histogram", "x": df["my_score"].to_numpy()}]}
    return Group([Table(df, download_name="scores.csv"), Figure(fig)])


register_viewer("my_step", scores, label="Scores")
```

`register_viewer(step, fn, *, name=None, label=None, plugin=None)`: `step` is
a step's name, description or class (also one of sclab's own); `name` the
viewer's key (default `fn.__name__`; the same step and name again replaces
it); `label` what UIs list it by (default the result's title); `plugin`
defaults to the calling module's top-level package. A step can also define a
static `results_view(adata, result)` method, listed before the registered
viewers. A viewer that raises, or returns something other than a view, is
logged and skipped.

The views (from `sclab.dataset.processor.viewers`, pure Python):

- `Table(data, columns=None, title=None, download_name=None)`: a DataFrame
  (its index becomes the first columns unless it is a RangeIndex) or a list
  of records.
- `Figure(figure, title=None)`: a plotly figure dict (`data`, `layout`) or a
  plotly `Figure`.
- `Markdown(text)`.
- `Group(views, title=None)`: views shown in order.

`Session.result_views(step=None, *, max_rows=1000)` lists them as JSON-able
dicts, `{"step", "result", "entry_index", "viewer", "label", "plugin",
"view"}`, with `view` one of:

```text
{"type": "table", "title", "columns": [str], "rows": [[...]], "total_rows", "download_name"}
{"type": "figure", "title", "figure": {"data": [...], "layout": {...}}}
{"type": "markdown", "text"}
{"type": "group", "title", "views": [view, ...]}
```

A table sends its first `max_rows` rows (None: all); `total_rows` counts them
all. NaN and infinities are null.

::: sclab.dataset.processor.viewers.register_viewer

---

::: sclab.dataset.processor.viewers.unregister_viewer
