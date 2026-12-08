from html import escape
from pathlib import Path

from pandas.api.types import infer_dtype, is_float_dtype

from sclab._compat import Missing, install_command, missing
from sclab._io import suffix_of
from sclab.dataset.processor import ProcessorCore, schema
from sclab.dataset.processor._codegen import ADATA, call
from sclab.dataset.processor.step import ProcessorStepBase
from sclab.event._jobs import capture
from sclab.preprocess._add_metadata import (
    TABLE_SUFFIXES,
    _examples,
    match_metadata,
    read_table,
)


def _columns(step, params) -> list:
    """The columns of the table at 'path' (its header only); none without
    one, or if it cannot be read (validate says why)."""
    path = params.get("path")
    try:
        return list(read_table(path, nrows=0).columns) if path else []
    except (OSError, ImportError, ValueError):
        return []


def _others(step, params) -> tuple:
    """The columns other than the 'Table key': those to add."""
    return tuple(c for c in _columns(step, params) if c != params.get("on"))


def _dataset_keys(step, params) -> dict:
    """The index, then the obs (var) columns that are not floats."""
    target = params.get("target") or "obs"
    frame = getattr(step.parent.dataset.adata, target)
    return {
        f"{target}_names (index)": None,
        **{c: c for c in frame.columns if not is_float_dtype(frame[c])},
    }


class AttachMetadata(ProcessorStepBase):
    """Attach a metadata table to the cells or genes.

    A thin wrapper over :func:`~sclab.preprocess.add_metadata`. The table is
    a .csv, .tsv/.txt (optionally .gz) or .xlsx file: its path (``path``),
    relative to the working directory, is recorded for the generated code.
    In the dashboard it is picked in the notebook folder, downloaded (into
    ``downloads/``) or uploaded (into ``uploads/``); without it, write the
    file first (e.g. into Pyodide's file system) and pass its path.

    Its rows are matched on a key column ("Table key", ``on``; by default
    the first) to the cell (gene) names or to a column of ``obs`` (``var``),
    e.g. ``sample`` for a table with one row per sample ("Dataset key",
    ``key``). ``columns``: those to add (by default all the others). The
    dashboard previews the match below the controls: how many cells (genes)
    have a row, and some keys without one.
    """

    parent: ProcessorCore
    name: str = "attach_metadata"
    description: str = "Attach Metadata"
    lazy_ok = True  # adds obs/var columns only
    title = "Attach metadata"

    run_button_description = "Attach metadata"
    params = [
        schema.Text("path", "Table", "", placeholder="pick a file"),
        schema.Choice(
            "target",
            "Target",
            {"cells (obs)": "obs", "genes (var)": "var"},
            "obs",
        ),
        schema.Choice(
            "on",
            "Table key",
            lambda step, p: {"": None, **{str(c): c for c in _columns(step, p)}},
            # the keys: usually the first column
            lambda step, p: next(iter(_columns(step, p)), None),
        ),
        schema.Choice("key", "Dataset key", _dataset_keys, None),
        schema.Choice("columns", "Columns", _others, _others, multiple=True, rows=5),
        schema.Bool("overwrite", "Overwrite", False),
    ]

    def __init__(self, parent: ProcessorCore) -> None:
        self._preview = ""
        self._cache = (None, None, {})  # (path, size, mtime), table, text keys
        if getattr(parent, "widgets", True):  # the dashboard's file picker
            from ipywidgets import HTML

            from sclab._sclab import DataLoader  # not at import: imports the steps

            self.picker = DataLoader(
                None,
                on_file=self._on_file,
                dest_dir=Path.cwd(),
                suffixes=TABLE_SUFFIXES,
            )
            self.preview = HTML()
        super().__init__(parent=parent)
        if self._widgets:
            self.variable_controls["path"].disabled = True  # set by the picker

    def make_controls(self):
        at = self.controls_list.index(self.run_button)
        self.controls_list[at:at] = [self.preview]
        self.controls_list.insert(0, self.picker)
        super().make_controls()

    def _on_file(self, path: Path, url: str | None = None, uploaded=False):
        """A table picked, downloaded or uploaded: its path, relative if it can be."""
        path, root = Path(path).resolve(), Path.cwd().resolve()
        rel = path.relative_to(root) if path.is_relative_to(root) else path
        self.variable_controls["path"].value = rel.as_posix()

    def _table(self, path: str, on: str | None = None):
        """The table at ``path``, parsed once per file version; with ``on``,
        that column as text, as ``read_table(path, on=on)`` reads it."""
        stat = Path(path).stat()
        version = (path, stat.st_size, stat.st_mtime_ns)
        if self._cache[0] != version:
            self._cache = (None, None, {})  # the old table is freed first
            self._cache = (version, read_table(path), {})
        _, table, text = self._cache
        if on is None or on not in table.columns:
            return table
        if on not in text:  # None: the column is text already
            is_text = infer_dtype(table[on], skipna=True) == "string"
            # numbers lost their text ("001" is 1): read that column again
            only = {"usecols": [on]} if isinstance(on, str) else {}  # ints: positions
            text[on] = None if is_text else read_table(path, on, **only)[on]
        if text[on] is None:
            return table
        table = table.copy(deep=False)
        table[on] = text[on]
        return table

    def clear_cache(self) -> None:
        """Free the table read for the panel (it is read again when needed),
        e.g. after a run, when an app no longer shows this step's panel."""
        self._cache = (None, None, {})

    def validate(self, params: dict) -> str | None:
        self._preview = ""
        path, on, target = params.get("path"), params.get("on"), params.get("target")
        if not path:
            return "Pick a table file (.csv, .tsv, .txt, their .gz forms or .xlsx)"
        if suffix_of(path).lower() == ".xlsx" and (need := missing("openpyxl")):
            return Missing(
                f"Reading .xlsx needs openpyxl ({install_command('openpyxl')})",
                need.needs,
            )
        try:
            self._table(path)
        except (OSError, ImportError, ValueError) as e:
            return f"Cannot use {path}: {e}"
        if on is None:
            return "Choose the 'Table key' column"
        try:
            table, key = self._table(path, on), params.get("key")
            adata = self.parent.dataset.adata
            table = table[[on]] if on in table.columns else table  # KeyError below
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
            have = "has" if n - n_matched == 1 else "have"
            self._preview += (
                f"; {n - n_matched} {have} no row in the table (values missing): "
                f"{absent}"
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

    @staticmethod
    def outputs(params: dict, adata) -> list[dict]:
        target = params.get("target", "obs")
        kind = "obs_columns" if target == "obs" else "var_columns"
        location = {target: list(params.get("columns") or [])}
        title = f"Metadata from {Path(params.get('path') or '').name}"
        return [{"kind": kind, "location": location, "title": title}]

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
                self._table(path, on),  # parsed once; the code records the path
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
