import traceback
from typing import TYPE_CHECKING, Any

from ....event import EventClient
from ....event._broker import NullOutput
from .._selection_code import embed_mask
from ._processor_step_base import error_html

if TYPE_CHECKING:
    from ipywidgets.widgets import HTML, Button, Output, VBox
    from ipywidgets.widgets.valuewidget import ValueWidget
    from ipywidgets.widgets.widget_description import DescriptionWidget

    from .._processor import Processor


class BasicProcessorStep(EventClient):
    """Lightweight wrapper that registers a plain function as a processor step.

    Use this when you have a standalone function that operates on ``adata``
    and you want to expose it as a runnable step in the
    :class:`~sclab.dataset.processor.Processor` panel without subclassing
    :class:`ProcessorStepBase`.

    Parameters
    ----------
    parent : Processor
        The parent :class:`~sclab.dataset.processor.Processor`.
    description : str
        Human-readable label for the step.
    function : callable
        The function to call when the step runs. It receives the merged
        ``fixed_params`` and ``variable_params`` as keyword arguments.
    fixed_params : dict, optional
        Parameters passed to ``function`` at runtime that are not exposed
        as widgets. Default is ``{}``.
    variable_controls : dict, optional
        Mapping of parameter names to ipywidgets. Each widget's ``.value``
        is passed to ``function`` under its key at runtime. Default is
        ``{}``.
    use_run_button : bool, optional
        If True, include a "Run" button in the control panel. Default is
        True.

    Attributes
    ----------
    controls : VBox
        The assembled widget panel for this step (None in a headless
        :class:`~sclab.dataset.processor._core.ProcessorCore`).
    """

    events: list[str] = None
    parent: "Processor"
    description: str
    function_name: str
    function: callable
    fixed_params: dict[str, Any]
    variable_controls: "dict[str, DescriptionWidget | ValueWidget]"
    output: "Output"
    run_button: "Button"
    controls: "VBox"
    status: "HTML | None"

    def __init__(
        self,
        parent: "Processor",
        description: str,
        function: callable,
        fixed_params: dict[str, Any] = {},
        variable_controls: "dict[str, DescriptionWidget | ValueWidget]" = {},
        use_run_button: bool = True,
    ):
        self.parent = parent
        self.description = description
        self.function = function
        self.function_name = function.__name__

        self.events = [
            f"step_{self.function_name}_started",
            f"step_{self.function_name}_ended",
        ]

        self.fixed_params = fixed_params
        self.variable_controls = variable_controls
        if not getattr(parent, "widgets", True):  # a headless ProcessorCore
            self.output, self.status, self.controls = NullOutput(), None, None
            self.use_run_button = False
            super().__init__(parent.broker)
            return

        from ipywidgets.widgets import HTML, Button, Output, VBox

        from ._param_widgets import set_label_width

        self.output = Output()
        self.status = HTML()  # the last error, if any

        controls = []
        for control in self.variable_controls.values():
            control.layout.width = "98%"
            set_label_width(control)
            self.parent.all_controls_list.append(control)
            controls.append(control)

        self.use_run_button = use_run_button
        if use_run_button:
            self.run_button = Button(description="Run", button_style="primary")
            self.run_button.on_click(self.callback)
            controls.append(self.run_button)

        controls.append(self.status)
        controls.append(self.output)
        self.controls = VBox(controls)
        super().__init__(parent.broker)

    @property
    def variable_params(self):
        return {key: control.value for key, control in self.variable_controls.items()}

    def callback(self, _: "Button | None" = None):
        self.run()

    def run(self, **extra_params):
        jobs = self.broker.jobs
        if jobs.busy:  # it would change the data under the running job
            raise RuntimeError(f"{jobs.name!r} is running. Wait for it or cancel it.")
        # one flush of coalesced renders after the whole step
        with self.broker.batch():
            shape_before = self.parent.dataset.adata.shape
            params = extra_params
            try:
                # extra params will override fixed and variable params
                params = {**self.fixed_params, **self.variable_params, **extra_params}

                if self.use_run_button:
                    self.run_button.disabled = True
                    self.run_button.button_style = "warning"
                    self.run_button.description = "Running..."
                self.broker.publish(f"step_{self.function_name}_started")

                if "mask" in params:  # self-contained entry, replays on other data
                    adata = self.parent.dataset.adata
                    params["mask"] = embed_mask(adata, params["mask"])
                self.function(**params)
                self.parent.append_to_step_history(
                    self.description, params, shape_before=shape_before
                )

                if self.use_run_button:
                    self.run_button.button_style = "success"
                if self.status is not None:
                    self.status.value = ""

                self.broker.publish(
                    f"step_{self.function_name}_ended", status="success"
                )

            except KeyboardInterrupt:  # may have changed the data: recorded, re-raised
                self.parent.append_to_step_history(
                    self.description,
                    params,
                    status="cancelled",
                    shape_before=shape_before,
                )
                self.broker.publish(
                    f"step_{self.function_name}_ended", status="cancelled"
                )
                raise

            except Exception as e:
                if self.use_run_button:
                    self.run_button.button_style = "danger"
                self.parent.append_to_step_history(
                    self.description,
                    params,
                    status="failed",
                    error=f"{type(e).__name__}: {e}".split("\n")[0][:200],
                    shape_before=shape_before,
                )

                info = dict(status="failed", error=e, traceback=traceback.format_exc())
                self.broker.publish(f"step_{self.function_name}_ended", **info)
                self.broker.log_traceback(traceback.format_exc())
                if self.status is not None:
                    self.status.value = error_html(e)

            finally:
                if self.use_run_button:
                    self.run_button.description = "Run"
                    self.run_button.disabled = False
