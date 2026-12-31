"""Step parameters as data: the schema a step's panel is rendered from.

A step declares its parameters in ``params`` (and its extra buttons in
``actions``) instead of building widgets; the dashboard renders ipywidgets from
them, and another UI can render the same schema. Nothing here imports
ipywidgets.

Options, defaults and bounds may be a :class:`Source`: a function of the
dataset state, ``source(step, params) -> value``, re-evaluated whenever the
step's panel refreshes (after any dataset event or parameter change). So may
``visible``, ``enabled`` and ``label``, with the same signature. ``params`` are the
step's current values, those of the params declared earlier already resolved.

Rules of the resolved state (:func:`resolve`), the same in every UI:

- A param the user never set follows its default: while it still holds the
  value the last resolve gave it from the default, e.g. a layer defaulting to
  the counts layer follows the setting. A value the user set (or a caller
  passed as ``explicit``) is kept, also when it equals a default; a param
  whose default is a :class:`Source` follows it anyway while it is disabled.
- The active workflow's defaults (``parent.workflow_defaults(step)``, see
  :mod:`sclab.workflows`) replace the params' own; a param follows them as it
  follows a source, so switching workflow changes only untouched values.
- A choice whose value is no longer offered takes its default if offered, else
  None; an ``explicit`` value not offered becomes None and gives the param a
  ``reason`` ("<label> 'value' not found"), which blocks the run (so does one
  a text with options was given; it takes its default). A multiple choice
  keeps the values still offered, and with ``select_new`` adds the new ones.
- A hidden param is still passed to the step, unless ``omit_hidden``: then the
  step's function gets its own default, as if the control did not exist.
"""

import functools
import hashlib
import os
from dataclasses import KW_ONLY, dataclass, field
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from . import _history

__all__ = [
    "Action",
    "Bool",
    "BatchKey",
    "BatchValues",
    "Choice",
    "CountsLayer",
    "Data",
    "File",
    "Float",
    "GeneSets",
    "Int",
    "IntRange",
    "Layers",
    "ObsColumns",
    "ObsValues",
    "ObsmKeys",
    "ObsmWidth",
    "Param",
    "Source",
    "Text",
    "VarColumns",
    "option_pairs",
    "resolve",
    "step_category",
    "step_schema",
    "step_title",
]

_MISSING = object()


class Source:
    """A value computed from the dataset state: ``fn(step, params)``."""

    def __init__(self, fn: Callable[[Any, dict], Any], name: str | None = None):
        self.fn, self.name = fn, name or fn.__name__

    def __call__(self, step, params: dict):
        return self.fn(step, params)

    def __repr__(self):
        return self.name


def _value(x, step, params: dict):
    return x(step, params) if callable(x) else x


def _with_none(columns) -> dict:
    return {"": None, **{c: c for c in columns}}


# ---- sources ---------------------------------------------------------------
def Layers(exclude_log1p: bool = False) -> Source:
    """The layer names (not X); without the log-transformed ones if asked."""
    from sclab.utils import layer_keys

    def layers(step, params):
        keys = layer_keys(step.parent.dataset.adata)
        return tuple(k for k in keys if not (exclude_log1p and k.endswith("log1p")))

    return Source(layers, f"Layers(exclude_log1p={exclude_log1p})")


def ObsColumns(include: tuple[str, ...] | None = None) -> Source:
    """obs columns, after a "" (None) option: text and categorical ones, or
    those of the dtypes ``include`` (as ``DataFrame.select_dtypes``)."""
    from sclab.utils import text_or_category_columns

    def columns(step, params):
        metadata = step.parent.dataset._metadata
        if include is None:
            return _with_none(text_or_category_columns(metadata))
        return _with_none(metadata.select_dtypes(include=list(include)).columns)

    return Source(columns, f"ObsColumns(include={include})")


def ObsValues(column_param: str) -> Source:
    """The sorted values of the obs column chosen in ``column_param``, after ""."""

    def values(step, params):
        obs = step.parent.dataset._metadata
        column = params.get(column_param)
        if column is None or column not in obs.columns:
            return {"": None}
        # as obs[column].sort_values().unique(), sorting the unique values only:
        # this runs on every refresh of the panel
        unique = obs[column].unique()
        return _with_none(pd.Series(unique, dtype=unique.dtype).sort_values())

    return Source(values, f"ObsValues({column_param!r})")


def ObsmKeys(prefer: str | None = None) -> Source:
    """The obsm keys. ``ObsmKeys(prefer=key)`` as a default: ``key`` if present."""

    def keys(step, params):
        obsm = step.parent.dataset.adata.obsm
        if prefer is not None:
            return prefer if prefer in obsm else None
        return tuple(obsm.keys())

    return Source(keys, f"ObsmKeys(prefer={prefer!r})")


def ObsmWidth(param: str, otherwise: int | None = None) -> Source:
    """The number of columns of the obsm entry chosen in ``param``."""

    def width(step, params):
        obsm = step.parent.dataset.adata.obsm
        key = params.get(param)
        return obsm[key].shape[1] if key in obsm else otherwise

    return Source(width, f"ObsmWidth({param!r})")


def VarColumns(dtype: str = "bool") -> Source:
    """var columns of ``dtype``, after a "" (None) option."""

    def columns(step, params):
        var = step.parent.dataset.adata.var
        return _with_none(var.select_dtypes(include=[dtype]).columns)

    return Source(columns, f"VarColumns({dtype!r})")


def BatchValues() -> Source:
    """The values of the dashboard's batch key, after a "" (None) option."""
    return Source(
        lambda step, params: _with_none(step.parent.batch_values or ()), "BatchValues"
    )


def CountsLayer() -> Source:
    """The dashboard's counts layer (a default)."""
    return Source(lambda step, params: step.parent.dataset.counts_layer, "CountsLayer")


def BatchKey() -> Source:
    """The dashboard's batch key (a default)."""
    return Source(lambda step, params: step.parent.batch_key, "BatchKey")


def has_batch_key(step, params) -> bool:
    """For ``visible``: the dashboard has a batch key."""
    return bool(step.parent.batch_key)


# ---- params ----------------------------------------------------------------
@dataclass
class Param:
    """A step parameter: ``name`` (the keyword of the step's function) and
    ``label`` (the text shown next to the control; may be a function of
    ``(step, params)``)."""

    name: str
    label: str | Callable[[Any, dict], str]
    _: KW_ONLY
    help: str = ""  # short plain text, shown as a tooltip
    visible: Callable[[Any, dict], bool] | None = None
    enabled: Callable[[Any, dict], bool] | None = None
    omit_hidden: bool = False


@dataclass
class Int(Param):
    """An integer; with ``min`` or ``max``, bounded."""

    default: int = 0
    min: int | None = None
    max: int | None = None


@dataclass
class Float(Param):
    """A number; with both ``min`` and ``max``, a slider (``log``: on a log
    scale, base 10; ``step`` then in powers of 10)."""

    default: float = 0.0
    min: float | None = None
    max: float | None = None
    step: float | None = None
    log: bool = False


@dataclass
class Bool(Param):
    default: bool = False


@dataclass
class Text(Param):
    """A string; with ``options`` (a sequence of strings, or a :class:`Source`
    of one), one of them typed with completion: a value not offered becomes
    the default."""

    default: str = ""
    placeholder: str = ""
    options: Any = None


@dataclass
class File(Param):
    """A local file: its path (a string, relative to the working directory or
    absolute), or None. ``accept``: the suffixes offered, lowercase, as
    ``sclab._io.suffix_of`` gives them (e.g. ``(".csv", ".csv.gz")``); the
    token ``"table"`` stands for every table type ``read_table`` reads,
    sclab's and the plugins' (``sclab.io.register_reader(..., kind="table")``),
    see :attr:`suffixes`. ``kind``: a free hint for a UI (e.g. "table",
    "markers", "h5ad").

    The dashboard shows a file picker (the notebook folder, a URL download, an
    upload). A run records the file's name, sha256 and size as
    ``<prefix>_file``, ``<prefix>_sha256`` and ``<prefix>_size``; ``prefix``:
    ``record_as``, else the name without a trailing "_path". A replay refuses
    if the file is missing or changed: "<what> '<name>' is missing or changed
    (sha256 differs)".

    The files a plugin registered with ``kind`` (:mod:`sclab.resources`) are
    offered too: listed by the picker, and as ``resources`` in
    :func:`step_schema` and the panel state. A run on one records its name as
    ``<prefix>_resource`` and cites its citation key."""

    accept: tuple[str, ...]
    default: str | None = None
    kind: str | None = None
    record_as: str | None = None
    what: str = "File"

    @property
    def prefix(self) -> str:
        return self.record_as or self.name.removesuffix("_path") or self.name

    @property
    def suffixes(self) -> tuple[str, ...]:
        """``accept``, its ``"table"`` token expanded (at each call: plugins
        may register readers later)."""
        from ..._readers import table_suffixes

        return tuple(
            s for a in self.accept for s in (table_suffixes() if a == "table" else (a,))
        )


@functools.lru_cache(maxsize=32)
def _sha256(path: str, mtime_ns: int, size: int) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def file_record(p: File, path: str) -> dict:
    """What the history records of the file at ``path`` (see :class:`File`);
    the sha256 is computed once per (path, mtime, size)."""
    stat = os.stat(path)
    return {
        f"{p.prefix}_file": Path(path).name,
        f"{p.prefix}_sha256": _sha256(os.fspath(path), stat.st_mtime_ns, stat.st_size),
        f"{p.prefix}_size": stat.st_size,
    }


def file_problem(p: File, params: dict) -> str | None:
    """Why the file a run recorded in ``params`` cannot be replayed: missing or
    changed. None if it can, or if no sha256 was recorded."""
    sha256 = params.get(f"{p.prefix}_sha256")
    if sha256 is None:
        return None
    path = params.get(p.name) or ""
    try:
        same = file_record(p, path)[f"{p.prefix}_sha256"] == sha256
    except OSError:
        same = False
    if same:
        return None
    name = params.get(f"{p.prefix}_file") or Path(path).name
    return f"{p.what} '{name}' is missing or changed (sha256 differs)"


@dataclass
class Choice(Param):
    """One of ``options`` (a sequence of values, of ``(label, value)`` pairs, or a
    ``{label: value}`` dict; or a :class:`Source` of one), or several if
    ``multiple``. ``rows``: the list's height (default: the number of options).

    ``unavailable(step, params, value)``: for options that need optional
    packages (listed also when not installed), why choosing ``value`` cannot
    run here, as the step's ``unavailable`` (a :class:`sclab._compat.Missing`
    names what to install), or None; the panel state's ``option_needs``."""

    options: Any = ()
    default: Any = None
    multiple: bool = False
    rows: int | None = None
    select_new: bool = False  # multiple: options that appear are selected
    unavailable: Callable[[Any, dict, Any], str | None] | None = None


@dataclass
class Data(Param):
    """A JSON value the user sets through an interaction rather than a control
    (e.g. a path drawn on the plot): the dashboard shows no control for it,
    another UI passes it. None: not set."""

    default: Any = None


@dataclass
class GeneSets(Param):
    """A list of :mod:`sclab.gene_sets` sets (``{"id", "name", "kind",
    "component", "genes", "source"}``), which another UI fills, e.g. from the
    dataset reference's gene sets: the dashboard shows no control for it.
    None or []: not set.

    ``kind``: the sets the UI offers (``"qc"`` or ``"enrichment"``), None: any;
    with a ``kind``, a set of the other one is an error. ``multiple=False``:
    one set at most (the value is still a list).

    Callers may give gene ids instead of set dicts: a list (or index, array)
    of ids is one set, a list of such lists one set each (sets and id lists may
    be mixed). Such a set gets ``id`` ``"set_<i>"``, ``name`` ``"Set <i>"``
    (``i``: its position, from 1), ``kind`` the param's (``"qc"`` if None),
    ``component`` None and a custom source. The step's function, the history
    and the generated code get the set dicts; ``adata.uns`` stores the history
    with references to them (see :mod:`~sclab.dataset.processor._history`).
    A reference whose set is in the data is accepted as that set.

    A value that is not valid (:func:`sclab.gene_sets.validate`, which every
    set must pass, so each needs a ``kind``; a collection is not a set) blocks
    the run with its reason, without code in the step's ``validate``.
    """

    kind: str | None = None
    multiple: bool = True
    default: Any = field(default=None, init=False)

    @staticmethod
    def matched(sets, var_names, ids=None) -> dict[str, int]:
        """``{set id: how many of var_names its genes name}``, as
        :func:`sclab.gene_sets.match` matches them (to ``ids``, one per
        var_name, if given: ``adata.var[key]`` for a step's ``gene_key``
        when that is not None, as the steps match; see
        :func:`sclab.gene_sets.match_key`). ``sets``: a value of this
        param."""
        from ... import gene_sets

        return {
            s["id"]: len(gene_sets.match(s["genes"], var_names, ids)["matched"])
            for s in _gene_set_list(sets, None) or ()
        }


def _is_ids(value) -> bool:
    return isinstance(value, list | tuple) and all(isinstance(g, str) for g in value)


def _gene_set_list(value, kind: str | None, parent=None):
    """A :class:`GeneSets` value with its gene id lists made into set dicts,
    and its history references into the sets stored in ``parent``'s data;
    anything else as given, for :func:`_gene_sets_problem` to report."""
    if hasattr(value, "tolist"):  # pd.Index, pd.Series, np.ndarray
        value = value.tolist()
    if not isinstance(value, list | tuple):
        return value
    if value and _is_ids(value):
        value = [value]
    out = []
    for i, s in enumerate(value, 1):
        if hasattr(s, "tolist"):
            s = s.tolist()
        if _is_ids(s):
            s = {
                "id": f"set_{i}",
                "name": f"Set {i}",
                "kind": kind or "qc",
                "component": None,
                "genes": list(s),
                "source": {"kind": "custom"},
            }
        out.append(s)
    if parent is not None and any(map(_history.is_gene_set_ref, out)):
        store = _history.read_gene_sets(parent.dataset.adata)
        out = _history.expand_gene_set_list(out, store)
    return out


def _gene_sets_problem(p: GeneSets, value) -> str | None:
    """Why ``value`` (see :func:`_gene_set_list`) is not a value of ``p``."""
    from ... import gene_sets

    label = p.label if isinstance(p.label, str) else p.name
    if value is None:
        return None
    if not isinstance(value, list | tuple):
        return f"{label} must be a list of gene sets"
    if not p.multiple and len(value) > 1:
        return f"{label} takes one gene set, got {len(value)}"
    for s in value:
        if _history.is_gene_set_ref(s):
            return (
                f"{label}: gene set {s['ref']!r} is not stored in this data as "
                "recorded: give the set itself"
            )
        if isinstance(s, dict) and "sets" in s:
            return f"{label}: {s.get('id')!r} is a collection: pass its sets"
        try:
            gene_sets.validate(s)
        except ValueError as e:
            return str(e)
        if p.kind is not None and s["kind"] != p.kind:
            return f"{label}: {s['id']!r} is a {s['kind']!r} set, not {p.kind!r}"
    return None


@dataclass
class IntRange(Param):
    """A ``(low, high)`` pair of integers between ``min`` and ``max``."""

    default: tuple[int, int] = (0, 1)
    min: Any = 0
    max: Any = 1


@dataclass
class Action:
    """A button next to Run: calls the step's method ``name``."""

    name: str
    label: str
    _: KW_ONLY
    help: str = ""
    enabled: Callable[[Any, dict], bool] | None = None
    tooltip: Callable[[Any, dict], str] | str | None = None
    style: str = ""  # "danger" (removes data), "info" (shows something), ""


def option_pairs(options) -> list[tuple[str, Any]]:
    """``(label, value)`` pairs of a choice's options, in any of their forms."""
    if isinstance(options, dict):
        return list(options.items())
    return [o if isinstance(o, tuple) else (str(o), o) for o in options]


def resolve(step, values: dict, explicit=()) -> dict[str, dict]:
    """The state of each of ``step.params`` given the current ``values``.

    Per param: ``value``, ``visible``, ``enabled``, ``label`` if it is a
    function, ``reason`` if an ``explicit`` value is not offered, and
    ``options`` (as given by the source) for a :class:`Choice`
    or a :class:`Text` with options, ``min`` and ``max`` for an
    :class:`IntRange`. ``explicit``: the names of the ``values`` the caller
    set, never replaced by a default (a widget's value is the user's once it
    differs from the one a default gave it).
    Remembers the values given from defaults and the options on ``step``
    (``_schema_memory``), for the rules in the module docstring.
    """
    memory = step.__dict__.setdefault("_schema_memory", {})
    workflow_defaults = getattr(step.parent, "workflow_defaults", None)
    overrides = workflow_defaults(step) if workflow_defaults else {}
    values = dict(values)
    state = {}
    followed = {}
    for p in step.params:
        value = values.get(p.name, _MISSING)
        unknown = _MISSING  # an explicit value not offered
        override = overrides.get(p.name, _MISSING)
        if override is _MISSING:
            default = _value(p.default, step, values)
        else:  # the active workflow's default (sclab.workflows); TOML has no tuples
            default = tuple(override) if isinstance(override, list) else override
        s = {"enabled": True if p.enabled is None else bool(p.enabled(step, values))}
        # untouched: it shows what a default gave it (also None, when that was not
        # offered); not a value merely equal to a default, which may be the user's
        shown = memory.get(("followed", p.name), _MISSING)
        untouched = p.name not in explicit and value == shown
        if value is _MISSING or untouched or (callable(p.default) and not s["enabled"]):
            value = default
            followed[p.name] = True

        if isinstance(p, Choice):
            s["options"] = options = _value(p.options, step, values)
            offered = [v for _, v in option_pairs(options)]
            if p.multiple:
                # a caller may give one value as itself: "a" for ("a",)
                keep = {value} if isinstance(value, str) else set(value or ())
                seen = memory.get(("options", p.name))
                if p.select_new and seen is not None:
                    keep |= {v for v in offered if v not in seen}
                value = tuple(v for v in offered if v in keep)
                memory["options", p.name] = offered
            elif value not in offered:  # e.g. the options changed with another param
                # a caller's explicit value is not swapped for another: None
                if p.name in explicit and value is not None:
                    unknown = value
                value = None if p.name in explicit or default not in offered else default
                followed[p.name] = True
        elif isinstance(p, Text) and p.options is not None:
            s["options"] = options = _value(p.options, step, values)
            if value != default and value not in options:  # e.g. a gene removed
                if p.name in explicit and value is not None:
                    unknown = value
                value = default
                followed[p.name] = True
        elif isinstance(p, GeneSets):
            value = _gene_set_list(value, p.kind, step.parent)
        elif isinstance(p, IntRange):
            s["min"], s["max"] = lo, hi = (
                _value(p.min, step, values),
                _value(p.max, step, values),
            )
            value = tuple(min(max(v, lo), hi) for v in value)

        values[p.name] = s["value"] = value
        if p.name in followed:
            memory["followed", p.name] = value
        else:
            memory.pop(("followed", p.name), None)
        s["visible"] = True if p.visible is None else bool(p.visible(step, values))
        if callable(p.label):
            s["label"] = p.label(step, values)
        if unknown is not _MISSING:
            # an option not offered here (e.g. an R backend while R is off): its reason
            unavailable = getattr(p, "unavailable", None)
            why = unavailable and unavailable(step, values, unknown)
            s["reason"] = why or f"{s.get('label', p.label)} {unknown!r} not found"
        state[p.name] = s
    return state


def _describe(x):
    if isinstance(x, Source):
        return {"source": x.name}
    if callable(x):  # a step's own function
        return {"source": "dynamic"}
    if isinstance(x, tuple):
        return list(x)
    return x


def step_title(step) -> str:
    """The name a UI shows for a step (class or object): its ``title``, else its
    ``description``, which stays the key of ``Processor.steps`` and of the history."""
    return getattr(step, "title", None) or step.description


def step_category(step) -> str:
    """Where a UI lists a step (class or object): "pipeline" (a core pipeline
    step), "processing", "analysis", "annotation", or the category a plugin
    registered it under (see ``register_step``)."""
    if step.pipeline:
        return "pipeline"
    category = getattr(step, "category", None) or "Processing"
    builtin = {"Processing", "Analysis", "Annotation"}
    return category.lower() if category in builtin else category


def step_schema(step_cls) -> dict:
    """A step class's schema as plain data (JSON-able), for another UI.

    ``description`` is the step's key (of ``Processor.steps`` and of the
    history), ``label`` the name shown; ``category``: see
    :func:`step_category`; ``hidden``: not listed as a step
    of its own. Sources appear as ``{"source": name}``, other callables (a step's
    own, ``visible``, ``enabled``) as ``{"source": "dynamic"}``: their values
    come with the panel state (``ProcessorStepBase.panel_state``). A
    :class:`File` param's ``accept`` is its :attr:`File.suffixes`; it has
    ``resources``: the registered files of its ``kind``
    (:func:`sclab.resources.choices`), ``[{name, description, size, license,
    citation}]``; one is fetched with ``sclab.resources.get(name)``, and its
    path is the param's value.
    """
    from dataclasses import fields

    from ... import resources

    def describe(item) -> dict:
        out = {"type": type(item).__name__}
        for f in fields(item):
            if f.name != "_":
                out[f.name] = _describe(getattr(item, f.name))
        if isinstance(item, File):
            out["accept"] = list(item.suffixes)
            out["resources"] = resources.choices(item.kind)
        return out

    return {
        "name": step_cls.name,
        "description": step_cls.description,
        "label": step_title(step_cls),
        "short_label": step_cls.short_label or step_title(step_cls),
        "category": step_category(step_cls),
        "hidden": bool(getattr(step_cls, "hidden", False)),
        "pipeline": step_cls.pipeline,
        "order": step_cls.order,
        "background": step_cls.background,
        "run_label": step_cls.run_button_description,
        "params": [describe(p) for p in step_cls.params or ()],
        "actions": [describe(a) for a in step_cls.actions],
    }


class FilterRows:
    """The schema of the built-in ``filter_rows`` step (Keep / Drop of a
    selection, see ``_selection_code``), so that a workflow may list it as a
    slot whose ``defaults`` are the selection. Not a step class: Keep / Drop
    runs from the selection controls, or from such a slot (see
    ``ProcessorCore.filter_slot_state``)."""

    name = description = "filter_rows"
    title = "Keep / Drop"
    short_label = None
    category = "Processing"
    hidden = pipeline = background = False
    order = 1000
    run_button_description = "Keep"  # "Drop" with drop
    params = (
        Data(
            "filters",
            "Filters",
            help="obs column = {isin = [...]} or {between = [lo, hi]} (also "
            "not_in, ge, le, isna = true, notna = true, and na = true beside isin "
            "to add missing values), ANDed; "
            "\"obsm:X_umap:0\" = {between = [lo, hi]} "
            "(or ge, le) for an embedding's dim",
        ),
        Data("shape", "Shape", help="A box or lasso, as Keep / Drop records it"),
        Data(
            "not",
            "Not",
            help="A selection (filters, shape, mask, not) whose cells are left out",
        ),
        Bool("drop", "Drop the selected cells instead of keeping them"),
    )
    actions = ()
