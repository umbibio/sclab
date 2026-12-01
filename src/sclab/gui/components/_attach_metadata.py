from html import escape
from pathlib import Path

from ipywidgets import HTML, Checkbox, Dropdown, SelectMultiple, Text
from pandas.api.types import is_float_dtype

from sclab.dataset.processor import Processor
from sclab.dataset.processor._codegen import ADATA, call
from sclab.dataset.processor.step import ProcessorStepBase
from sclab.event._jobs import capture
from sclab.preprocess._add_metadata import (
    TABLE_SUFFIXES,
    _examples,
    match_metadata,
    read_table,
)


class AttachMetadata(ProcessorStepBase):
    """Attach a metadata table to the cells or genes.

    A thin wrapper over :func:`~sclab.preprocess.add_metadata`. The table is
    a .csv, .tsv/.txt (optionally .gz) or .xlsx file picked in the notebook
    folder, downloaded (into ``downloads/``) or uploaded (into ``uploads/``);
    the step records its path, relative to the notebook folder, for the
    generated code.

    Its rows are matched on a key column ("Table key") to the cell (gene)
    names or to a column of ``obs`` (``var``), e.g. ``sample`` for a table
    with one row per sample ("Dataset key"). The match is previewed below the
    controls: how many cells (genes) have a row, and some keys without one.
    """

    parent: Processor
    name: str = "attach_metadata"
    description: str = "Attach Metadata"
    title = "Attach metadata"

    run_button_description = "Attach metadata"

    def __init__(self, parent: Processor) -> None:
        from sclab._sclab import DataLoader  # not at import: _sclab imports the steps

        self.picker = DataLoader(
            None, on_file=self._on_file, dest_dir=Path.cwd(), suffixes=TABLE_SUFFIXES
        )
        self.preview = HTML()
        self._preview = ""
        self._cache = (None, None)  # ((path, on, mtime), table)

        variable_controls = dict(
            path=Text(description="Table", placeholder="pick a file", disabled=True),
            target=Dropdown(
                options={"cells (obs)": "obs", "genes (var)": "var"},
                value="obs",
                description="Target",
            ),
            on=Dropdown(options={"": None}, value=None, description="Table key"),
            key=Dropdown(description="Dataset key"),
            columns=SelectMultiple(description="Columns"),
            overwrite=Checkbox(value=False, description="Overwrite"),
        )
        super().__init__(
            parent=parent, fixed_params={}, variable_controls=variable_controls
        )
        c = self.variable_controls
        c["path"].observe(self.guarded(self._update_on_options), "value")
        c["on"].observe(self.guarded(self._update_columns_options), "value")
        c["target"].observe(self.guarded(self._update_key_options), "value")
        self._update_key_options()

    def make_controls(self):
        self.controls_list = [
            self.picker,
            *self.variable_controls.values(),
            self.preview,
            self.run_button,
            self.status,
            self.output,
        ]
        super().make_controls()

    def _on_file(self, path: Path, url: str | None = None, uploaded=False):
        """A table picked, downloaded or uploaded: its path, relative if it can be."""
        path, root = Path(path).resolve(), Path.cwd().resolve()
        rel = path.relative_to(root) if path.is_relative_to(root) else path
        self.variable_controls["path"].value = rel.as_posix()

    def _table(self, path: str, on: str | None = None):
        cache_key = (path, on, Path(path).stat().st_mtime)
        if self._cache[0] != cache_key:
            self._cache = (cache_key, read_table(path, on=on))
        return self._cache[1]

    def _update_on_options(self, *_):
        path = self.variable_controls["path"].value
        columns = list(self._table(path).columns) if path else []
        on = self.variable_controls["on"]
        on.options = {"": None, **{str(col): col for col in columns}}
        on.value = columns[0] if columns else None  # the keys: usually the first

    def _update_columns_options(self, *_):
        path, on = (self.variable_controls[k].value for k in ("path", "on"))
        columns = self.variable_controls["columns"]
        others = [col for col in self._table(path).columns if col != on] if path else []
        columns.options = others
        columns.value = tuple(others)

    def _update_key_options(self, *_):
        target = self.variable_controls["target"].value
        frame = getattr(self.parent.dataset.adata, target)
        key = self.variable_controls["key"]
        current = key.value
        key.options = {
            f"{target}_names (index)": None,
            **{c: c for c in frame.columns if not is_float_dtype(frame[c])},
        }
        key.value = current if current in key.options.values() else None

    def dset_metadata_change_callback(self, *args, **kwargs):
        self._update_key_options()

    def dset_var_dataframe_change_callback(self, *args, **kwargs):
        self._update_key_options()

    def validate(self, params: dict) -> str | None:
        self._preview = ""
        path, on, target = params.get("path"), params.get("on"), params.get("target")
        if not path:
            return "Pick a table file (.csv, .tsv, .txt, their .gz forms or .xlsx)"
        if on is None:
            return "Choose the 'Table key' column"
        try:
            table, key = self._table(path, on), params.get("key")
            adata = self.parent.dataset.adata
            _, keys, matched = match_metadata(adata, table, on, key, target)
        except (OSError, ImportError, KeyError, ValueError) as e:
            message = e.args[0] if isinstance(e, KeyError) else e
            return f"Cannot use {path}: {message}"
        noun = "cells" if target == "obs" else "genes"
        if not matched.any():
            return (
                f"No {noun} match the table: e.g. dataset keys "
                f"{_examples(keys.dropna().unique())}. Choose another 'Dataset key'"
            )
        if not params.get("columns"):
            return "Choose the 'Columns' to add"
        n, n_matched = len(matched), int(matched.sum())
        self._preview = f"Matches {n_matched} of {n} {noun}"
        if n_matched < n:
            absent = _examples(keys[~matched].dropna().unique())
            self._preview += (
                f"; {n - n_matched} have no row in the table (their values will "
                f"be missing): {absent}"
            )
        return None

    def _refresh(self, *args, **kwargs):
        super()._refresh(*args, **kwargs)
        style = "font-size:0.9em"
        self.preview.value = (
            f"<span style='{style}'>{escape(self._preview)}</span>"
            if self._preview
            else ""
        )

    def tool(self, params: dict) -> str:
        return "Python · sclab.preprocess.add_metadata"

    def to_code(self, params: dict) -> str:
        return call(
            "sclab.preprocess.add_metadata",
            ADATA,
            params["path"],
            on=params["on"],
            key=params["key"],
            target=params["target"],
            columns=list(params["columns"]),
            overwrite=params["overwrite"],
        )

    def function(
        self,
        path: str,
        on: str,
        key: str | None,
        target: str,
        columns: list[str],
        overwrite: bool = False,
    ):
        from sclab.preprocess import add_metadata

        dataset = self.parent.dataset
        self.output.clear_output(wait=True)
        with capture(self.output):  # shows the warning of a partial match
            add_metadata(
                dataset.adata,
                path,
                on=on,
                key=key,
                target=target,
                columns=list(columns),
                overwrite=overwrite,
            )
        if target == "obs":
            self.broker.publish("dset_metadata_change", dataset.metadata)
        else:
            self.broker.publish("dset_var_dataframe_change", dataset.adata.var)
