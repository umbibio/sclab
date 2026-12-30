"""ipywidgets for the params of a step's schema (see :mod:`..schema`)."""

from contextlib import nullcontext
from html import escape
from math import log10
from pathlib import Path

from ipywidgets import (
    HTML,
    BoundedIntText,
    Checkbox,
    Combobox,
    Dropdown,
    FloatLogSlider,
    FloatSlider,
    FloatText,
    IntRangeSlider,
    IntText,
    SelectMultiple,
    Text,
    VBox,
    Widget,
)
from traitlets import Any, HasTraits

from .... import resources
from .. import schema

# the label column of the step controls: the longest labels ("Normalization",
# "Use representation") fit, the input keeps the rest of the 346 px steps column
LABEL_WIDTH = "130px"


def set_label_width(control: Widget) -> None:
    """Widen the label column of a step control, unless it set its own.

    A checkbox shows its label to the right of the box: it takes its text's width.
    """
    if isinstance(control, Checkbox):
        control.indent = False
        if not control.style.description_width:
            control.style.description_width = "initial"
        return
    style = getattr(control, "style", None)
    if style is not None and style.has_trait("description_width"):
        if not style.description_width:  # ipywidgets' 80px default
            style.description_width = LABEL_WIDTH


def _show_none_option(widget: Widget, options) -> None:
    """Select a labeled option whose value is None, if there is one.

    A Dropdown whose value is None has no selected index and renders blank. At
    its labeled None option (e.g. "X") the index selects that option
    while the value stays None, so params, history and code are unchanged.
    """
    if isinstance(widget, Dropdown) and widget.value is None:
        for i, (label, value) in enumerate(schema.option_pairs(options)):
            if value is None and label:
                widget.index = i
                return


class DataValue(HasTraits):
    """The value of a :class:`schema.Data` or :class:`schema.GeneSets` param in
    the dashboard: no control shown (not a widget); the step sets it, e.g. from
    a path drawn on the plot."""

    value = Any(None)
    description = ""

    def hold_sync(self):
        return nullcontext()


class FilePicker(VBox):
    """The control of a :class:`schema.File` param: the data loader's Files,
    URL (into ``downloads/``) and Upload (into ``uploads/``) tabs, for the
    param's ``accept`` suffixes, and the path picked (``value``), relative to
    the working directory if it is in it. With :mod:`sclab.resources` of the
    param's ``kind``, a dropdown of those above: picking one downloads it
    (once, into the cache) and its cached path is the value."""

    value = Any(None)

    def __init__(self, p: schema.File, value, description: str, **kw):
        from sclab._sclab import DataLoader  # not at import: imports the steps

        self.loader = DataLoader(
            None, on_file=self._on_file, dest_dir=Path.cwd(), suffixes=p.suffixes
        )
        self.path = Text(
            value=value or "",
            description=description,
            placeholder="pick a file",
            disabled=True,  # set by the picker
            continuous_update=False,
            layout={"width": "100%"},
            **kw,
        )
        set_label_width(self.path)
        children = [self.loader, self.path]
        if offered := resources.choices(p.kind):
            self.resources = Dropdown(
                options=[("—", None)] + [(r["name"], r["name"]) for r in offered],
                description="Registered",
                tooltip="Files plugins offer; downloaded once, into the cache",
                layout={"width": "100%"},
            )
            set_label_width(self.resources)
            self.resource_status = HTML()
            self.resources.observe(self._on_resource, "value")
            children = [self.resources, self.resource_status, *children]
        super().__init__(children, value=value)
        self.observe(lambda c: setattr(self.path, "value", c["new"] or ""), "value")

    def _on_resource(self, change):
        self.resource_status.value = ""
        if change["new"] is None:
            return
        try:
            self.value = str(resources.get(change["new"]))
        except Exception as e:  # noqa: BLE001 - a widget callback: show it
            self.resource_status.value = (
                f"<span style='color:#d32f2f'>{escape(str(e))}</span>"
            )

    def _on_file(self, path, url: str | None = None, uploaded=False):
        path, root = Path(path).resolve(), Path.cwd().resolve()
        rel = path.relative_to(root) if path.is_relative_to(root) else path
        self.value = rel.as_posix()
        if hasattr(self, "resources"):  # a file of one's own, not the registered
            self.resources.value = None

    @property
    def description(self) -> str:
        return self.path.description

    @description.setter
    def description(self, text: str):
        self.path.description = text


def make_widget(p: schema.Param, state: dict) -> Widget:
    """The control of ``p``, in its resolved ``state`` (see :func:`schema.resolve`)."""
    kw = dict(value=state["value"], description=state.get("label", p.label))
    if p.help:
        kw["tooltip"] = p.help
    if not state["enabled"]:
        kw["disabled"] = True
    bounds = {
        k: getattr(p, k) for k in ("min", "max") if getattr(p, k, None) is not None
    }
    match p:
        case schema.Int() if bounds:
            widget = BoundedIntText(**bounds, **kw)
        case schema.Int():
            widget = IntText(**kw)
        case schema.Float(log=True) if len(bounds) == 2:  # bounds as exponents
            step = {} if p.step is None else {"step": p.step}
            exponents = {k: log10(v) for k, v in bounds.items()}
            widget = FloatLogSlider(**exponents, **step, **kw)
        case schema.Float() if len(bounds) == 2:
            step = {} if p.step is None else {"step": p.step}
            widget = FloatSlider(**bounds, **step, **kw)
        case schema.Float():
            widget = FloatText(**kw, continuous_update=False)
        case schema.Bool():
            widget = Checkbox(**kw)
        case schema.Text():
            if p.placeholder:  # else ipywidgets' own (a zero-width space)
                kw["placeholder"] = p.placeholder
            if p.options is None:
                widget = Text(**kw, continuous_update=False)
            else:  # only the options' values reach the kernel
                widget = Combobox(options=state["options"], ensure_option=True, **kw)
        case schema.File():
            kw.pop("disabled", None)  # the picker sets the path
            widget = FilePicker(p, **kw)
        case schema.Choice(multiple=True):
            options = state["options"]
            rows = p.rows or len(options)
            widget = SelectMultiple(options=options, rows=rows, **kw)
        case schema.Choice():
            widget = Dropdown(options=state["options"], **kw)
        case schema.Data() | schema.GeneSets():
            widget = DataValue(value=state["value"])
        case schema.IntRange():
            widget = IntRangeSlider(min=state["min"], max=state["max"], **kw)
        case _:
            raise TypeError(f"No widget for {type(p).__name__}")
    _show_none_option(widget, state.get("options"))
    if p.visible is not None and not state["visible"] and isinstance(widget, Widget):
        widget.layout.display = "none"
    widget._sclab_param = p.name  # Processor's matching by description skips it
    return widget


def apply_state(p: schema.Param, widget: Widget, state: dict, set_disabled) -> None:
    """Bring ``widget`` to ``state``; ``set_disabled``: the job runner's (locks)."""
    with widget.hold_sync():
        if "options" in state and widget.options != state["options"]:
            widget.options = state["options"]  # may reset the value: set below
        for bound in ("min", "max"):
            if bound in state and getattr(widget, bound) != state[bound]:
                setattr(widget, bound, state[bound])
        if widget.value != state["value"]:
            widget.value = state["value"]
        _show_none_option(widget, state.get("options"))
        if "label" in state and widget.description != state["label"]:
            widget.description = state["label"]
    if p.visible is not None and isinstance(widget, Widget):  # not a DataValue
        widget.layout.display = None if state["visible"] else "none"
    if p.enabled is not None:
        set_disabled(widget, not state["enabled"])
