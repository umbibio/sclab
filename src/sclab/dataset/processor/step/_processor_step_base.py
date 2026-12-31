from html import escape
from typing import TYPE_CHECKING, Any

from ....event import EventClient
from .. import schema
from ._step import (  # noqa: F401 - re-exported
    _DATASET_EVENTS,
    Step,
    _apply_changes,
    _shallow_copy,
    error_text,
)

if TYPE_CHECKING:
    from ipywidgets import Button, Output, VBox
    from ipywidgets.widgets.valuewidget import ValueWidget
    from ipywidgets.widgets.widget_description import DescriptionWidget

    from .._processor import Processor
    from .._results_panel import _Results


def error_html(error: BaseException | str) -> str:
    """A failure as shown in a step's panel: its first line, the rest in Logs."""
    text = escape(error_text(error), quote=False)
    return f"<span style='color:#d32f2f'>{text} (details in Logs)</span>"


class ProcessorStepBase(Step):
    """Base class for interactive processor steps in the SCLab dashboard.

    Subclass this to create a custom analysis step that integrates with the
    :class:`~sclab.dataset.processor.Processor` panel. Each step exposes a
    widget-based control panel and publishes events when it starts and
    finishes running.

    Subclasses must define the following class attributes:

    - ``name`` (str): Unique step identifier (e.g. ``"my_step"``).
    - ``description`` (str): Name of the step: the key of ``Processor.steps`` and
      of the history entries, so it stays stable.

    Subclasses may set ``title`` (str), the name shown in the UI (accordion,
    job panel) when it should read differently from ``description``.

    Subclasses must override:

    - :meth:`function`: The analysis logic to execute when the step is run.

    Subclasses declare their parameters in ``params`` (preferred), a list of
    :mod:`~sclab.dataset.processor.schema` params from which the panel's
    widgets are built, or pass ``variable_controls``, widgets they build.

    Subclasses may override :meth:`validate` to disable the Run button while
    required inputs are missing.

    Parameters
    ----------
    parent : Processor
        The parent :class:`~sclab.dataset.processor.Processor` that owns
        this step.
    fixed_params : dict
        Parameters that are fixed at construction time and passed directly
        to :meth:`function` at runtime (not exposed as widgets).
    variable_controls : dict, optional
        Only without ``params``. Mapping of parameter names to ipywidgets
        (:class:`~ipywidgets.widgets.widget_description.DescriptionWidget`
        or :class:`~ipywidgets.widgets.valuewidget.ValueWidget`). Each
        widget's ``.value`` is passed to :meth:`function` at runtime under
        its key.
    results : _Results or None, optional
        Optional results panel to display after the step runs. If provided,
        it is registered with the parent's results panel. Default is None.

    Attributes
    ----------
    name : str
        Step identifier. Must be set as a class variable in subclasses.
    description : str
        Step name, the key of ``Processor.steps`` and of the history. Must be
        set as a class variable.
    title : str or None
        The name shown in the UI; None: ``description``.
    params : list of schema.Param or None
        The step's parameters as data (see
        :mod:`sclab.dataset.processor.schema`); the panel's widgets are built
        from them, in order, and ``variable_controls`` maps each name to its
        widget. None (the default): the step builds ``variable_controls``.
    actions : list of schema.Action
        Buttons shown next to Run, each calling the step's method of its name.
    short_label : str or None
        At most 14 characters, for a compact list of steps; None: the
        title.
    pipeline : bool
        A step of the core pipeline (QC to clustering), which a UI may show as
        a strip, sorted by ``order``. Default is False.
    category : str or None
        The category it was registered under (``register_step``),
        e.g. "Processing", "Analysis" or a plugin's name.
    hidden : bool
        Not listed as a step of its own: another step's panel shows it (e.g.
        Combine Doublet Calls, in Doublet Detection's), or it is only run by
        ``Session.run`` or a History replay (Split Genomes). Default is False.
    order : int
        Integer used to sort steps in the processor accordion (and in the
        pipeline). Lower values appear first. Default is 1000; sclab's
        pipeline steps use multiples of 10, so others can slot in between.
    background : bool
        If True, the Run button runs the step as a background job (see
        :mod:`sclab.event._jobs`): the dashboard stays responsive and shows
        a progress panel with Cancel and Interrupt. :meth:`function` should
        then be a generator doing its heavy work through :meth:`compute`.
        :meth:`run` stays synchronous. Default is False.
    lazy_ok : bool
        Runs on an AnnData read with ``sclab.io.read_adata(..., lazy=True)``
        before X is loaded: it reads neither X nor the layers and keeps the
        cells and genes. If False (the default), the panel's ``reason`` is
        "Load the data into memory first" until :func:`sclab.io.load_x`.
    controls : VBox
        The assembled widget panel for this step.
    run_button : Button
        The button that triggers :meth:`run`.
    status : ipywidgets.HTML
        Below the Run button: why the step cannot run (see :meth:`validate`),
        else a caveat about the run (see :meth:`warning`), and the last error, if any (cleared by a successful run or a change
        of the step's controls).
    tool_label : ipywidgets.HTML
        Below the Run button: a muted line naming the tool the step runs
        (see :meth:`tool`); hidden when :meth:`tool` returns "".
    output : Output
        Widget area for displaying step output messages.
    """

    events: list[str] = None
    parent: "Processor"
    name: str = None
    description: str = None
    title: str | None = None
    fixed_params: dict[str, Any]
    variable_controls: "dict[str, DescriptionWidget | ValueWidget]"
    output: "Output"
    run_button: "Button"
    controls_list: "list[DescriptionWidget | ValueWidget | Button]"
    controls: "VBox"
    results: "_Results | None"

    def __init__(
        self,
        parent: "Processor",
        fixed_params: dict[str, Any] | None = None,
        variable_controls: "dict[str, DescriptionWidget | ValueWidget] | None" = None,
        results: "_Results | None" = None,
    ):
        if not getattr(parent, "widgets", True):  # a headless ProcessorCore
            if self.params is None or variable_controls is not None:
                raise TypeError(
                    f"Step {self.description!r} declares no params: it needs the "
                    "dashboard's widgets"
                )
            Step.__init__(self, parent, fixed_params)
            return

        from ipywidgets import HTML as HTMLWidget
        from ipywidgets import Button, Output, Widget

        from ._param_widgets import make_widget, set_label_width

        self._init_state(parent, fixed_params)
        self._widgets = True
        if self.params is not None:
            if variable_controls is not None:
                raise TypeError("Pass variable_controls or declare params, not both")
            state = schema.resolve(self, {})
            self._omitted = self._omitted_params(state)
            variable_controls = {
                p.name: make_widget(p, state[p.name]) for p in self.params
            }
        self.variable_controls = variable_controls
        for control in variable_controls.values():
            set_label_width(control)

        self.output = Output()
        self.status = HTMLWidget()
        self.tool_label = HTMLWidget(layout={"display": "none"})
        self.run_button = Button(
            description=self.run_button_description, button_style="primary"
        )
        self.run_button.on_click(self.button_callback)
        self.action_buttons = {a.name: self._action_button(a) for a in self.actions}

        self.controls_list = [
            *(c for c in self.variable_controls.values() if isinstance(c, Widget)),
            self.run_button,
            *self.action_buttons.values(),
            self.status,
            self.output,
        ]
        self.make_controls()

        if results is not None:
            self.results = results
            parent.results_panel.add_result(self.results)
        EventClient.__init__(self, parent.broker)

        # the first refresh comes from Processor.add_steps, once the step is built
        self.refresh = self.broker.coalesce(self.guarded(self._refresh))
        for control in self.variable_controls.values():
            control.observe(self.refresh, "value")
        for event in _DATASET_EVENTS:
            self.broker.subscribe(event, self.refresh)

    def make_controls(self):
        from ipywidgets import VBox

        # here, so that subclasses building their own controls_list get it too
        at = self.controls_list.index(self.run_button) + 1
        self.controls_list.insert(at, self.tool_label)
        for control in self.controls_list:
            control.layout.width = "98%"
            self.parent.all_controls_list.append(control)

        self.controls = VBox(children=self.controls_list)

    def _action_button(self, action: schema.Action) -> "Button":
        from ipywidgets import Button

        button = Button(description=action.label, button_style=action.style)
        if action.help:
            button.tooltip = action.help
        button.on_click(self.guarded(lambda _: getattr(self, action.name)()))
        return button

    def _current_values(self) -> dict:
        if not self._widgets:
            return super()._current_values()
        return {k: c.value for k, c in self.variable_controls.items()}

    def _sync_params(self):
        """Resolve ``params`` (see :func:`schema.resolve`) and show it in the widgets."""
        if not self._widgets:
            return super()._sync_params()
        from ._param_widgets import apply_state

        controls = self.variable_controls
        state = schema.resolve(self, {k: c.value for k, c in controls.items()})
        self._syncing = True  # the value changes made here refresh nothing
        try:
            for p in self.params:
                apply_state(
                    p, controls[p.name], state[p.name], self.broker.jobs.set_disabled
                )
        finally:
            self._syncing = False
        self._omitted = self._omitted_params(state)

    @property
    def variable_params(self):
        if not self._widgets:
            return super().variable_params
        return {
            key: control.value
            for key, control in self.variable_controls.items()
            if key not in self._omitted
        }

    def _refresh(self, *_, **__):
        if self._running or self._syncing:  # _run refreshes when done
            return
        if self.params is not None:
            self._sync_params()
        params = self._control_params()
        self._reason = self._validate(params)
        self._warning = None if self._reason is not None else self._warnings(params)
        tool = self.tool(params)
        self.tool_label.value = (
            f"<span style='color:#888;font-size:0.8em'>{escape(tool)}</span>"
        )
        self.tool_label.layout.display = None if tool else "none"
        if self._error is not None and self._error[1] != params:
            self._error = None  # the inputs changed
        self.broker.jobs.set_disabled(self.run_button, self._reason is not None)
        for action in self.actions:
            state = self._action_state(action, params)
            button = self.action_buttons[action.name]
            button.tooltip = state["tooltip"] or None
            self.broker.jobs.set_disabled(button, not state["enabled"])
        self._render_status()

    def _render_status(self):
        if not self._widgets:
            return
        parts = []
        if self._reason is not None:
            parts.append(
                f"<span style='color:#b26a00'>{escape(self._reason, quote=False)}</span>"
            )
        if self._warning is not None:
            parts.append(
                "<span style='color:#b26a00'>Warning: "
                f"{escape(self._warning, quote=False)}</span>"
            )
        if self._error is not None:
            parts.append(error_html(self._error[0]))
        self.status.value = "<br>".join(parts)

    def button_callback(self, _: "Button | None" = None):
        try:
            if not self.background:
                self.run()
                return
            self._check(self._control_params())
            lock = self.parent.lockable_controls()
            self.broker.jobs.start(self._run({}), schema.step_title(self), lock=lock)
        except Exception as e:  # not runnable now, e.g. another job runs
            self.broker._log_exception(e)
            self.show_error(e)

    def _show_run(self, state: str):
        if not self._widgets:
            return
        if state == "running":
            self.run_button.disabled = True
            self.run_button.button_style = "warning"
            self.run_button.description = "..."
        elif state == "ended":
            self.run_button.description = self.run_button_description
        else:
            styles = {"success": "success", "cancelled": "", "failed": "danger"}
            self.run_button.button_style = styles[state]

    def update_output(self, message: str | Any | None, clear: bool = True):
        if not self._widgets:
            return
        from IPython.display import Markdown, display

        if clear:
            self.output.clear_output(wait=True)

        if isinstance(message, str):
            message = Markdown(message)

        elif message is None:
            message = Markdown("")

        with self.output:
            display(message)
