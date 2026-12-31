"""Workflows: templates of an analysis, shareable as TOML files.

A workflow says which steps a UI offers, in what order, and their starting
values (defaults); it is not a record of what ran (that is the step history).
The file is data only, nothing in it is executed::

    sclab_workflow = 1                  # format version
    name = "Transfer metadata"
    description = "Map labels from a reference sample onto the other samples"

    [plot]                              # optional: the initial plot state
    color = "batch"

    [[steps]]                           # one slot per entry, in order
    step = "integration"                # the step's name (see Session.steps())
    id = "integration"                  # optional; default "<step>", "<step>_2", ...
    label = "Integration (CCA)"         # optional; shown instead of the step's label
    when = "has_batches"                # optional: "has_batches" or "has_counts"
    defaults = { flavor = "cca" }       # optional: starting values of the step's params
    plot = { color = "leiden" }         # optional: plot state applied after it runs

A Keep / Drop slot: the built-in ``filter_rows`` step (``Session.steps()``
lists it only as a slot), its ``defaults`` the selection, as Keep / Drop
records it: ``filters`` (obs column = ``{ isin = [...] }`` or
``{ between = [lo, hi] }``, also ``not_in``, ``ge``, ``le``,
``{ isna = true }``, ``{ notna = true }``, and ``{ isin = [...], na = true }``
for those values or a missing one; ANDed), an
optional ``shape`` (a box or lasso), an optional ``not`` (a selection of
``filters`` / ``shape`` / ``mask`` / ``not`` whose cells are left out) and
``drop`` (true: Drop the selected cells; default Keep). Its panel shows how many
cells the selection picks on the current data; a column that earlier steps add
is a reason until they ran, not an error of the file::

    [[steps]]
    step = "filter_rows"
    label = "Keep barcodes in the BAM QC table"
    defaults = { filters = { in_bam_qc = { isin = [true] } } }

Defaults apply in this order: the step's own default (which may follow the
dataset, e.g. the batch key), then the workflow's ``defaults``, then the
user's choice. Defaults are literal values only.

>>> from sclab import workflows
>>> wf = workflows.load("standard")             # a built-in, a path, a URL or TOML text
>>> wf.validate()                               # [] if fine
>>> wf.add_slot("doublet_detection", index=1)
>>> print(wf.to_toml())

A plugin package lists its own workflows by registering them on import (see
:func:`register`); :func:`builtin` and :func:`load` then find them::

    from importlib.resources import files
    from sclab import workflows

    workflows.register(files("my_plugin.workflows") / "droplet_qc.toml")
"""

import json
import re
import tomllib
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path

from .._plugins import caller_package

__all__ = [
    "CONDITIONS",
    "PLOT_KEYS",
    "Slot",
    "Workflow",
    "builtin",
    "load",
    "register",
    "unregister",
]

FORMAT = 1
CONDITIONS = ("has_batches", "has_counts")
SLOT_KEYS = ("step", "id", "label", "when", "defaults", "plot")
TOP_KEYS = ("sclab_workflow", "name", "description", "plot", "steps")
# the plot controls a workflow may set (sclab.dataset.plotter's control names)
PLOT_KEYS = (
    "data_key",
    "color",
    "sizeby",
    "emphasize_values",
    "n_dimensions",
    "selected_axes_1",
    "selected_axes_2",
    "selected_axes_3",
    "log_axes_1",
    "log_axes_2",
    "log_axes_3",
    "rotate_steps",
    "marker_size",
    "marker_opacity",
    "plot_width",
    "plot_height",
    "plot_height_auto",
    "histogram_nbins",
    "histogram_normalize",
    "aspect_equal",
    "enable_hover_info",
    "full_resolution",
    "show_density",
    "density_grid_resolution",
    "density_line_smoothing",
    "density_bandwidth_factor",
    "density_contours",
)


@dataclass
class Slot:
    """An entry of a workflow: a step, with its optional id, label, condition,
    param defaults and plot state (see the module docstring)."""

    step: str
    id: str | None = None
    label: str | None = None
    when: str | None = None
    defaults: dict = field(default_factory=dict)
    plot: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """The set fields, as in the TOML file."""
        out = {"step": self.step}
        for key in SLOT_KEYS[1:]:
            if value := getattr(self, key):
                out[key] = dict(value) if isinstance(value, dict) else value
        return out


@dataclass
class Workflow:
    """A workflow as plain, editable data: ``name``, ``description``,
    ``plot`` (the initial plot state) and ``steps``, a list of :class:`Slot`.

    Slots are addressed by index or by id (see :meth:`ids`). ``plugin``: the
    package that registered it (see :func:`register`); None for sclab's own
    and for loaded files. Not part of the file, nor of equality.
    """

    name: str = ""
    description: str = ""
    steps: list[Slot] = field(default_factory=list)
    plot: dict = field(default_factory=dict)
    plugin: str | None = field(default=None, compare=False)

    # ---- plain data ---------------------------------------------------------
    @classmethod
    def from_dict(cls, data: dict) -> "Workflow":
        """A workflow from :meth:`to_dict`'s (or the TOML file's) data.

        Raises ``ValueError`` naming unknown keys, and if the data is not of
        the workflow's shape (a table, ``steps`` a list of tables with a
        ``step``) or of another format version."""
        if not isinstance(data, dict):
            raise ValueError("A workflow is a table (dict)")
        _no_unknown_keys(data, TOP_KEYS, "workflow")
        version = data.get("sclab_workflow", FORMAT)
        if version != FORMAT:
            raise ValueError(f"Unsupported workflow format {version!r} (not {FORMAT})")
        steps = data.get("steps", [])
        if not isinstance(steps, list):
            raise ValueError("'steps' must be a list of tables ([[steps]])")
        slots = []
        for i, slot in enumerate(steps):
            if not isinstance(slot, dict) or "step" not in slot:
                raise ValueError(f"Slot {i}: a table with a 'step' key")
            _no_unknown_keys(slot, SLOT_KEYS, f"slot {i}")
            slots.append(Slot(**{k: _copy(v) for k, v in slot.items()}))
        return cls(
            name=data.get("name", ""),
            description=data.get("description", ""),
            steps=slots,
            plot=_copy(data.get("plot", {})),
        )

    def to_dict(self) -> dict:
        """JSON-able data, as in the TOML file (unset optional fields left out)."""
        out = {"sclab_workflow": FORMAT, "name": self.name}
        if self.description:
            out["description"] = self.description
        if self.plot:
            out["plot"] = dict(self.plot)
        out["steps"] = [s.to_dict() for s in self.steps]
        return out

    def to_toml(self) -> str:
        """The workflow as TOML text (read back by :func:`load`)."""
        data = self.to_dict()
        lines = [
            f"{_key(k)} = {_toml_value(v)}"
            for k, v in data.items()
            if k not in ("plot", "steps")
        ]
        if "plot" in data:
            lines += ["", "[plot]"]
            lines += [f"{_key(k)} = {_toml_value(v)}" for k, v in data["plot"].items()]
        for slot in data["steps"]:
            lines += ["", "[[steps]]"]
            lines += [f"{_key(k)} = {_toml_value(v)}" for k, v in slot.items()]
        return "\n".join(lines) + "\n"

    # ---- slots --------------------------------------------------------------
    def ids(self) -> list[str]:
        """The slots' ids: their ``id``, else ``"<step>"``, then ``"<step>_2"``, ...
        (the first not taken)."""
        taken = {s.id for s in self.steps if s.id}
        ids = []
        for s in self.steps:
            if s.id:
                ids.append(s.id)
                continue
            n, sid = 1, str(s.step)  # str: a wrong type is reported by validate
            while sid in taken:
                n += 1
                sid = f"{s.step}_{n}"
            taken.add(sid)
            ids.append(sid)
        return ids

    def index(self, slot: int | str) -> int:
        """The index of ``slot`` (an index or an id); ``KeyError`` if none."""
        if isinstance(slot, int):
            if not -len(self.steps) <= slot < len(self.steps):
                raise KeyError(f"No slot {slot}")
            return slot % len(self.steps)
        ids = self.ids()
        if slot not in ids:
            raise KeyError(f"No slot {slot!r}; slots: {', '.join(ids)}")
        return ids.index(slot)

    def slot(self, slot: int | str) -> Slot:
        return self.steps[self.index(slot)]

    def _new_id(self, step: str) -> str:
        """An id no slot has: ``"<step>"``, else ``"<step>_2"``, ..."""
        taken, n, sid = set(self.ids()), 1, str(step)
        while sid in taken:
            n += 1
            sid = f"{step}_{n}"
        return sid

    def add_slot(self, step: str, index: int | None = None, **fields) -> Slot:
        """Add a slot of ``step`` at ``index`` (default: the end), with ``fields``
        (``id``, ``label``, ``when``, ``defaults``, ``plot``). Without an ``id``
        it gets a new unique one, so an editor can follow it as slots move."""
        new = Slot(step, id=fields.pop("id", None) or self._new_id(step))
        self.steps.insert(len(self.steps) if index is None else index, new)
        self.set_slot(new, **fields)
        return new

    def remove_slot(self, slot: int | str) -> Slot:
        return self.steps.pop(self.index(slot))

    def move_slot(self, slot: int | str, index: int) -> None:
        """Move ``slot`` to position ``index``."""
        self.steps.insert(index, self.steps.pop(self.index(slot)))

    def duplicate_slot(self, slot: int | str) -> Slot:
        """A copy of ``slot`` right after it, with a new unique ``id``."""
        i = self.index(slot)
        step = self.steps[i].step
        new = Slot(**{**_copy(self.steps[i].to_dict()), "id": self._new_id(step)})
        self.steps.insert(i + 1, new)
        return new

    def set_slot(self, slot: "int | str | Slot", **fields) -> None:
        """Set fields of ``slot`` (``step``, ``id``, ``label``, ``when``,
        ``defaults``, ``plot``; None clears an optional one). Check the
        result with :meth:`validate`."""
        _no_unknown_keys(fields, SLOT_KEYS, "slot")
        if not isinstance(slot, Slot):
            slot = self.slot(slot)
        for key, value in fields.items():
            if key in ("defaults", "plot"):
                value = _copy(value or {})
            setattr(slot, key, value)

    # ---- checks -------------------------------------------------------------
    def validate(self, steps: list[dict] | None = None) -> list[dict]:
        """Problems of the workflow, ``[]`` if none: one dict per problem with
        ``slot`` (its index, None for the workflow's own fields), ``field``,
        ``message`` and ``level`` ("error" or "warning").

        Checked against ``steps``, the steps' schemas (``step_schema`` dicts,
        e.g. ``Session.steps()``; default: the registered steps), plus the
        registered hidden steps, which such a list leaves out. Errors: a
        missing name, a duplicate id, an unknown condition, a field or value
        of the wrong type or not among a choice's options. Warnings: a step
        not installed (the slot is kept, it shows nothing), an unknown param
        or plot key (ignored)."""
        registered = _registered_schemas()
        if steps is None:
            steps = registered
        hidden = [s for s in registered if s["hidden"]]
        schemas = {s["name"]: s for s in [*hidden, *steps]}
        out = []

        def problem(slot, field, message, level="error"):
            out.append(
                {"slot": slot, "field": field, "message": message, "level": level}
            )

        if not isinstance(self.name, str) or not self.name.strip():
            problem(None, "name", "A workflow needs a name")
        if not isinstance(self.description, str):
            problem(None, "description", "Must be text")
        _check_plot(self.plot, lambda f, m, lv="error": problem(None, f, m, lv))

        ids = self.ids()
        for i, (slot, sid) in enumerate(zip(self.steps, ids)):

            def report(field, message, level="error", i=i):
                problem(i, field, message, level)

            for key in ("step", "id", "label", "when"):
                value = getattr(slot, key)
                if not (isinstance(value, str) or (key != "step" and value is None)):
                    report(key, "Must be text")
            if ids.count(sid) > 1:
                report("id", f"Duplicate slot id {sid!r}")
            if slot.when is not None and slot.when not in CONDITIONS:
                conditions = ", ".join(CONDITIONS)
                report("when", f"Unknown condition {slot.when!r} (one of {conditions})")
            _check_plot(slot.plot, report)
            schema = schemas.get(slot.step) if isinstance(slot.step, str) else None
            if schema is None:
                report("step", f"Step {slot.step!r} not installed", "warning")
                continue
            if not isinstance(slot.defaults, dict):
                report("defaults", "Must be a table")
                continue
            params = {p["name"]: p for p in schema["params"] or ()}
            for name, value in slot.defaults.items():
                where = f"defaults.{name}"
                if name not in params:
                    report(
                        where,
                        f"Unknown param {name!r} of {slot.step!r}: ignored",
                        "warning",
                    )
                elif message := _check_value(params[name], value):
                    report(where, message)
                elif slot.step == "filter_rows" and (
                    message := _check_selection(name, value)
                ):
                    report(where, message)
        return out

    def errors(self, steps: list[dict] | None = None) -> list[dict]:
        """The error-level problems of :meth:`validate`."""
        return [p for p in self.validate(steps) if p["level"] == "error"]


# ---- loading ----------------------------------------------------------------
def builtin(name: str | None = None) -> "dict[str, Workflow] | Workflow":
    """sclab's workflows, shipped as TOML files in this package, then those
    plugins registered (see :func:`register`; their ``plugin`` set): by key
    (the file's name, e.g. ``"standard"``, ``"transfer_metadata"``), or the
    one named ``name`` (its key or its name, any case). New copies each call."""
    found = {
        p.name.removesuffix(".toml"): Workflow.from_dict(
            tomllib.loads(p.read_text(encoding="utf-8"))
        )
        for p in sorted(files(__name__).iterdir(), key=lambda p: p.name)
        if p.name.endswith(".toml")
    }
    for key, (toml, plugin, _) in _registered.items():
        found[key] = _parse(toml)
        found[key].plugin = plugin
    if name is None:
        return found
    for key, wf in found.items():
        if name.lower() in (key.lower(), wf.name.lower()):
            return wf
    raise KeyError(f"No built-in workflow {name!r}; built-ins: {', '.join(found)}")


def load(source: "str | Path | Workflow") -> Workflow:
    """A workflow from a ``.toml`` file's path or URL, a built-in's name (see
    :func:`builtin`), or TOML text. Raises ``ValueError`` for TOML that is
    not a workflow (see :meth:`Workflow.from_dict`); check the values with
    :meth:`Workflow.validate`. Nothing in the file is executed."""
    if isinstance(source, Workflow):
        return source
    if isinstance(source, Path):
        return _parse(source.read_text(encoding="utf-8"))
    from .._io import is_valid_url

    if is_valid_url(source):
        from .._io import fetch_file

        return _parse(fetch_file(source, progress=False).getvalue().decode("utf-8"))
    if "\n" not in source and "=" not in source:  # a file or a built-in
        if Path(source).is_file():
            return _parse(Path(source).read_text(encoding="utf-8"))
        if source.lower() in (names := _builtin_names()):
            return builtin(source)
        raise ValueError(
            f"No workflow file or built-in named {source!r}; built-ins: "
            + ", ".join(sorted(set(names)))
        )
    return _parse(source)


def _builtin_names() -> list[str]:
    return [
        n for key, wf in builtin().items() for n in (key.lower(), wf.name.lower())
    ]


# key: (TOML text, plugin, origin: the file's path, None for a Workflow)
_registered: dict[str, tuple[str, str | None, str | None]] = {}


def register(
    source, name: str | None = None, *, plugin: str | None = None
) -> Workflow:
    """List a plugin's workflow with sclab's own: :func:`builtin`, :func:`load`
    and the workflow pickers then have it, after the built-ins.

    Parameters
    ----------
    source : Workflow, str, Path or Traversable
        A workflow, or a ``.toml`` file: a path or a package resource, e.g.
        ``importlib.resources.files("my_plugin.workflows") / "qc.toml"``.
    name : str, optional
        Its key (``load(name)``, the pickers' value). Default: the file's
        name without ``.toml``, or the workflow's ``name``.
    plugin : str, optional
        The label the pickers show after its name. Default: the calling
        module's top-level package (None from ``__main__``).

    Returns the registered workflow. Raises ``ValueError`` if it is not a
    workflow (as :func:`load`), has errors other than its steps' (a step
    not installed, and its ``defaults``, are checked when it is set: steps
    may register after their workflows), or if its key or name is a
    built-in's or another registration's. Registering the same file, or the
    same workflow, again (e.g. a module reload) replaces the entry.
    """
    if plugin is None:
        plugin = caller_package()
    if isinstance(source, Workflow):
        wf, origin, key = source, None, name or source.name
    else:  # a path or a Traversable: both have read_text and name
        source = Path(source) if isinstance(source, str) else source
        wf, origin = _parse(source.read_text(encoding="utf-8")), str(source)
        key = name or source.name.removesuffix(".toml")
    if errors := wf.errors(steps=[]):  # no steps: those are checked on set
        lines = [f"slot {e['slot']}, {e['field']}: {e['message']}" for e in errors]
        raise ValueError(f"Workflow {wf.name!r} has errors:\n" + "\n".join(lines))
    toml = wf.to_toml()
    old = _registered.get(key)
    same = old is not None and (old[0] == toml or (origin and old[2] == origin))
    for k, other in builtin().items():
        if k == key and same:
            continue
        if {key.lower(), wf.name.lower()} & {k.lower(), other.name.lower()}:
            by = f"plugin {other.plugin!r}" if other.plugin else "sclab"
            raise ValueError(
                f"Cannot register workflow {key!r} ({wf.name!r}): {k!r} "
                f"({other.name!r}, by {by}) has that key or name; pass another name"
            )
    _registered[key] = toml, plugin, origin
    return builtin(key)


def unregister(name: str) -> None:
    """Remove the workflow :func:`register` added under the key ``name``.

    ``KeyError`` for a built-in or unknown key. Sessions and dashboards that
    have it active keep it.
    """
    del _registered[name]


def _parse(text: str) -> Workflow:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ValueError(f"Not a valid TOML file: {e}") from None
    return Workflow.from_dict(data)


def _registered_schemas() -> list[dict]:
    from .._methods_registry import get_sclab_methods
    from ..dataset.processor.schema import FilterRows, step_schema

    methods = get_sclab_methods(load=False)
    steps = [step_schema(cls) for group in methods.values() for cls in group]
    return [*steps, step_schema(FilterRows)]


# ---- checks -------------------------------------------------------------------
def _no_unknown_keys(data: dict, known: tuple, where: str):
    if unknown := [k for k in data if k not in known]:
        raise ValueError(f"Unknown keys in {where}: {', '.join(map(repr, unknown))}")


def _scalar(value) -> bool:
    return isinstance(value, str | int | float | bool)


def _check_plot(plot, report):
    if not isinstance(plot, dict):
        report("plot", "Must be a table")
        return
    for key, value in plot.items():
        if key not in PLOT_KEYS:
            report(f"plot.{key}", f"Unknown plot control {key!r}: ignored", "warning")
        elif not _scalar(value):
            report(f"plot.{key}", "Must be text, a number or true/false")


def _offered(options) -> list | None:
    """The values a choice offers; None if they follow the dataset."""
    if isinstance(options, dict) and set(options) == {"source"}:  # a Source
        return None
    if isinstance(options, dict):
        return list(options.values())
    return [o[1] if isinstance(o, tuple | list) and len(o) == 2 else o for o in options]


def _check_value(param: dict, value) -> str | None:
    """Why ``value`` is not a valid default of ``param`` (a ``step_schema``
    param), or None."""
    kind = param["type"]
    number = isinstance(value, int | float) and not isinstance(value, bool)
    if kind == "Int" and not (isinstance(value, int) and not isinstance(value, bool)):
        return "Must be an integer"
    if kind == "Float" and not number:
        return "Must be a number"
    if kind in ("Int", "Float"):
        lo, hi = param.get("min"), param.get("max")
        if isinstance(lo, int | float) and value < lo:
            return f"Must be at least {lo}"
        if isinstance(hi, int | float) and value > hi:
            return f"Must be at most {hi}"
    if kind == "Bool" and not isinstance(value, bool):
        return "Must be true or false"
    if kind in ("Text", "File") and not isinstance(value, str):
        return "Must be text"
    if kind == "IntRange" and not (
        isinstance(value, list)
        and len(value) == 2
        and all(isinstance(v, int) and not isinstance(v, bool) for v in value)
    ):
        return "Must be a list of two integers"
    if kind == "Choice":
        offered = _offered(param["options"])
        values = value if param.get("multiple") else [value]
        if param.get("multiple") and not isinstance(value, list):
            return "Must be a list"
        if not all(_scalar(v) for v in values):
            return "Must be text, a number or true/false"
        if offered is not None and (bad := [v for v in values if v not in offered]):
            options = ", ".join(repr(o) for o in offered if o is not None)
            return f"{bad[0]!r} is not one of {options}"
    return None


# see _selection_code
SELECTION_KEYS = ("filters", "shape", "mask", "not")
FILTER_OPS = ("isin", "not_in", "between", "ge", "le", "isna", "notna")


def _check_selection(name: str, value) -> str | None:
    """Why ``value`` is not a valid default of filter_rows's param ``name``, or
    None. Loosely: the shape of the values only; a column not in the data is
    a reason at run time (earlier steps may add it)."""
    if name == "shape" and not isinstance(value, dict):
        return "Must be a table"
    if name == "not":
        ok = isinstance(value, dict) and set(value) <= set(SELECTION_KEYS)
        if not (ok and any(value.values())):
            return f"Must be a non-empty table of {', '.join(SELECTION_KEYS)}"
        for key, inner in value.items():
            if message := _check_selection(key, inner):
                return f"{key}: {message}"
    if name != "filters":
        return None
    if not isinstance(value, dict):
        return "Must be a table: column = { isin = [...] } or { between = [lo, hi] }"
    ops = ", ".join(FILTER_OPS)
    for column, f in value.items():
        if isinstance(f, dict) and "na" in f:  # a modifier of isin, not an op
            if "isin" not in f or not isinstance(f["na"], bool):
                return f"Filter on {column!r}: na takes true or false, with isin only"
            f = {k: v for k, v in f.items() if k != "na"}
        if not (isinstance(f, dict) and len(f) == 1 and next(iter(f)) in FILTER_OPS):
            return f"Filter on {column!r}: a table with one of {ops}"
        ((op, arg),) = f.items()
        number = isinstance(arg, int | float) and not isinstance(arg, bool)
        if op in ("isin", "not_in") and column.startswith("obsm:"):
            return f"Filter on {column!r}: an embedding takes between, ge or le"
        if op in ("isin", "not_in") and not (
            isinstance(arg, list) and all(_scalar(v) for v in arg)
        ):
            return f"Filter on {column!r}: {op} must be a list of values"
        if op == "between" and not (
            isinstance(arg, list)
            and len(arg) == 2
            and all(isinstance(v, int | float) and not isinstance(v, bool) for v in arg)
        ):
            return f"Filter on {column!r}: between must be [low, high]"
        if op in ("ge", "le") and not number:
            return f"Filter on {column!r}: {op} must be a number"
        if op in ("isna", "notna") and arg is not True:
            return f"Filter on {column!r}: {op} takes only true"
    return None


# ---- TOML writing (the limited shape of a workflow) -------------------------
_BARE_KEY = re.compile(r"[A-Za-z0-9_-]+")


def _copy(value):
    """A deep copy of plain data (dicts, lists, scalars); tuples become lists."""
    if isinstance(value, dict):
        return {k: _copy(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_copy(v) for v in value]
    return value


def _string(text: str) -> str:
    """A TOML basic string: UTF-8 as is, escapes only for control characters,
    ``"`` and ``\\`` (JSON's, which are TOML's; TOML also forbids DEL)."""
    return json.dumps(text, ensure_ascii=False).replace("\x7f", "\\u007f")


def _key(key: str) -> str:
    return key if _BARE_KEY.fullmatch(key) else _string(key)


def _toml_value(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)  # 0.5, 1e-05, inf, nan: all TOML floats
    if isinstance(value, str):
        return _string(value)
    if isinstance(value, list | tuple):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    if isinstance(value, dict):
        items = (f"{_key(k)} = {_toml_value(v)}" for k, v in value.items())
        return "{ " + ", ".join(items) + " }" if value else "{}"
    raise ValueError(
        f"Cannot write {value!r} in a workflow (TOML has no {type(value).__name__})"
    )
