"""Results viewers: how a step's results are shown, in the dashboard and other UIs.

A viewer is a function ``fn(adata, result) -> View | None`` for the results of
one step. ``result`` is one of the step's result records (see
:func:`sclab.read_results`: ``id``, ``step``, ``kind``, ``location``,
``title``, ``history``, ``created``) plus ``params``, the run's params as
recorded in the history. The viewer finds the data through ``location`` (or
``params``) and returns a :class:`Table`, :class:`Figure`, :class:`Markdown` or
:class:`Group` of them, or None to show nothing for that result. Steps without
an ``outputs`` method record no results, so they get no views.

A viewer is registered with :func:`register_viewer` (also for another
package's step), or is a static ``results_view(adata, result)`` method of the
step. The dashboard's Results panel shows the views of each step under its
name; :meth:`sclab.session.Session.result_views` gives them as JSON for other
UIs. A viewer that raises, or returns something else than a view, is logged
and skipped.

Pure Python: pandas only when a table is built, itables when the dashboard
shows one.
"""

import json
import logging
import sys
from dataclasses import dataclass
from typing import Any, Callable, NamedTuple

from . import _history, _results

logger = logging.getLogger(__name__)

MAX_ROWS = 1000  # rows of a table sent by default; see Session.result_views


def _strict_json(value):
    """``value`` with JSON types only; NaN and infinities become None."""
    text = json.dumps(value, default=_history._json_default)
    return json.loads(text, parse_constant=lambda _: None)


@dataclass
class Table:
    """A table: a DataFrame or a list of records (dicts).

    ``columns``: the columns shown, in order (default: all). A DataFrame's
    index is shown as its first column(s) unless it is a RangeIndex.
    ``download_name``: the file name a UI offers the table as.
    """

    data: Any
    columns: list[str] | None = None
    title: str | None = None
    download_name: str | None = None

    def frame(self):
        import pandas as pd

        df = self.data
        if not isinstance(df, pd.DataFrame):
            df = pd.DataFrame(list(df))
        elif not isinstance(df.index, pd.RangeIndex):
            df = df.reset_index()
        return df if self.columns is None else df[list(self.columns)]

    def to_json(self, max_rows: int | None = MAX_ROWS) -> dict:
        df = self.frame()
        shown = df if max_rows is None else df.iloc[:max_rows]
        split = json.loads(
            shown.to_json(orient="split", index=False, date_format="iso")
        )
        return {
            "type": "table",
            "title": self.title,
            "columns": [str(c) for c in df.columns],
            "rows": split["data"],
            "total_rows": len(df),
            "download_name": self.download_name,
        }


@dataclass
class Figure:
    """A plotly figure: a dict with ``data`` and ``layout`` (or a plotly
    ``Figure``, converted with its ``to_dict``)."""

    figure: Any
    title: str | None = None

    def to_json(self, max_rows: int | None = MAX_ROWS) -> dict:
        fig = self.figure
        fig = fig.to_dict() if hasattr(fig, "to_dict") else fig
        return {"type": "figure", "title": self.title, "figure": _strict_json(fig)}


@dataclass
class Markdown:
    """Markdown text, e.g. a short report section."""

    text: str

    def to_json(self, max_rows: int | None = MAX_ROWS) -> dict:
        return {"type": "markdown", "text": self.text}


@dataclass
class Group:
    """Views shown one after the other, under an optional title."""

    views: list
    title: str | None = None

    def __post_init__(self):
        self.views = list(self.views)
        if bad := [v for v in self.views if not isinstance(v, VIEWS)]:
            raise TypeError(f"Group views must be {VIEWS_NAMES}, got {bad!r}")

    def to_json(self, max_rows: int | None = MAX_ROWS) -> dict:
        views = [v.to_json(max_rows) for v in self.views]
        return {"type": "group", "title": self.title, "views": views}


VIEWS = (Table, Figure, Markdown, Group)
VIEWS_NAMES = "Table, Figure, Markdown or Group"


class Viewer(NamedTuple):
    step: str  # the step's name or description
    name: str
    fn: Callable
    label: str | None
    plugin: str | None


# (step, name): viewer, in registration order
_registered: dict[tuple[str, str], Viewer] = {}


def register_viewer(
    step: "str | type",
    fn: Callable,
    *,
    name: str | None = None,
    label: str | None = None,
    plugin: str | None = None,
) -> Callable:
    """Show the results of ``step`` with ``fn(adata, result) -> View | None``.

    Parameters
    ----------
    step : str or step class
        The step's name or description (also of a step not registered yet,
        or of sclab's own), or its class.
    fn : callable
        The viewer; see :mod:`sclab.dataset.processor.viewers`.
    name : str, optional
        Its key among the step's viewers. Default: ``fn.__name__``.
        Registering the same step and name again replaces the viewer.
    label : str, optional
        The name UIs list the view by. Default: the result's title.
    plugin : str, optional
        Default: the calling module's top-level package (None from
        ``__main__``).

    Returns ``fn``.
    """
    if plugin is None:
        caller = sys._getframe(1).f_globals.get("__name__", "__main__")
        plugin = None if caller == "__main__" else caller.partition(".")[0]
    if not callable(fn):
        raise TypeError(f"viewer must be callable, got {fn!r}")
    key = step if isinstance(step, str) else step.name
    name = name or fn.__name__
    _registered[key, name] = Viewer(key, name, fn, label, plugin)
    return fn


def unregister_viewer(step: "str | type", name: str) -> None:
    """Remove the viewer :func:`register_viewer` added as ``name`` for ``step``.

    ``step``: as registered (the name or the description, whichever was given),
    or the class; ``name``: the viewer's key, by default its function's name.
    ``KeyError`` if there is none.
    """
    del _registered[step if isinstance(step, str) else step.name, name]


def _viewers(st, description: str) -> list[Viewer]:
    names = {description, getattr(st, "name", None)}
    out = [v for v in _registered.values() if v.step in names]
    if (own := getattr(st, "results_view", None)) is not None:
        cls = st if isinstance(st, type) else type(st)
        package = cls.__module__.partition(".")[0]
        out.insert(0, Viewer(description, "results_view", own, None, package))
    return out


def candidates(adata, steps: dict | None = None, step: str | None = None):
    """The (result, viewer) pairs of ``adata``'s results, ``result`` with its
    ``params``; ``step`` (name or description): only that step's."""
    steps = _results._registered_steps() if steps is None else steps
    by_step = {
        d: found
        for d, st in steps.items()
        if step in (None, d, getattr(st, "name", None)) and (found := _viewers(st, d))
    }
    if not by_step:  # not read: it rebuilds the records of older data
        return []
    history = _history.loads_uns(adata)
    out = []
    for r in _results.read(adata, steps):
        for v in by_step.get(r["step"], ()):
            entry = history[r["history"]] if r["history"] < len(history) else {}
            out.append(({**r, "params": entry.get("params", {})}, v))
    return out


def call(adata, pairs) -> list[tuple[dict, Any]]:
    """``(meta, view)`` of each pair whose viewer gives a view; meta has
    ``step``, ``result`` (its id), ``entry_index`` (its history entry),
    ``viewer``, ``label`` and ``plugin``."""
    out = []
    for result, v in pairs:
        try:
            view = v.fn(adata, result)
        except Exception:
            logger.exception("Viewer %r of %r failed; skipped", v.name, result["step"])
            continue
        if view is None:
            continue
        if not isinstance(view, VIEWS):
            logger.warning(
                "Viewer %r of %r returned %r, not a %s; skipped",
                *(v.name, result["step"], view, VIEWS_NAMES),
            )
            continue
        meta = {
            "step": result["step"],
            "result": result["id"],
            "entry_index": result["history"],
            "viewer": v.name,
            "label": v.label or result["title"],
            "plugin": v.plugin,
        }
        out.append((meta, view))
    return out


def views_json(
    adata,
    steps: dict | None = None,
    step: str | None = None,
    max_rows: int | None = MAX_ROWS,
) -> list[dict]:
    """The views as JSON-able dicts: the meta of :func:`call` plus ``view``."""
    out = []
    for meta, view in call(adata, candidates(adata, steps, step)):
        try:
            out.append({**meta, "view": view.to_json(max_rows)})
        except Exception:
            logger.exception(
                "View %r of %r failed; skipped", meta["viewer"], meta["step"]
            )
    return out


def bundles(view) -> list[dict]:
    """``view`` as notebook output bundles (mime type -> data each)."""
    title = getattr(view, "title", None)
    out = [{"text/markdown": f"### {title}"}] if title else []
    if isinstance(view, Markdown):
        out.append({"text/markdown": view.text})
    elif isinstance(view, Group):
        for v in view.views:
            out.extend(bundles(v))
    elif isinstance(view, Figure):
        fig = view.to_json()["figure"]
        out.append({"application/vnd.plotly.v1+json": fig, "text/plain": "Figure"})
    else:
        import itables
        import pandas as pd

        csv = {"extend": "csvHtml5", "title": view.download_name or title or "table"}
        with pd.option_context("display.float_format", "{:.4g}".format):
            html = itables.to_html_datatable(
                view.frame(),
                buttons=["pageLength", "copyHtml5", csv],
                style="width:100%",
                classes="display cell-border",
                stateSave=False,
            )
        out.append({"text/html": html})
    return out
