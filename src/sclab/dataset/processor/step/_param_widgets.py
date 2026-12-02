"""ipywidgets for the params of a step's schema (see :mod:`..schema`)."""

from contextlib import nullcontext
from math import log10

from ipywidgets import (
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
    Widget,
)
from traitlets import Any, HasTraits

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
    """The value of a :class:`schema.Data` param in the dashboard: no control
    shown (not a widget); the step sets it, e.g. from a path drawn on the plot."""

    value = Any(None)
    description = ""

    def hold_sync(self):
        return nullcontext()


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
        case schema.Choice(multiple=True):
            options = state["options"]
            rows = p.rows or len(options)
            widget = SelectMultiple(options=options, rows=rows, **kw)
        case schema.Choice():
            widget = Dropdown(options=state["options"], **kw)
        case schema.Data():
            widget = DataValue(value=state["value"])
        case schema.IntRange():
            widget = IntRangeSlider(min=state["min"], max=state["max"], **kw)
        case _:
            raise TypeError(f"No widget for {type(p).__name__}")
    _show_none_option(widget, state.get("options"))
    if p.visible is not None and not state["visible"]:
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
    if p.visible is not None:
        widget.layout.display = None if state["visible"] else "none"
    if p.enabled is not None:
        set_disabled(widget, not state["enabled"])
