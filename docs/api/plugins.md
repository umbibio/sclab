# Plugin helpers

Public helpers for packages that register steps with `register_step`.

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

## Unavailable steps

::: sclab.Missing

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
