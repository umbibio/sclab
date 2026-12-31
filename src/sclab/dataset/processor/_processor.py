import html
import logging
from typing import Any

import numpy as np
import pandas as pd
from ipywidgets.widgets import (
    HTML,
    Accordion,
    Button,
    Checkbox,
    Dropdown,
    FileUpload,
    FloatRangeSlider,
    FloatSlider,
    HBox,
    IntRangeSlider,
    IntSlider,
    Label,
    Output,
    SelectMultiple,
    Tab,
    Text,
    ToggleButton,
    VBox,
)
from ipywidgets.widgets.valuewidget import ValueWidget
from ipywidgets.widgets.widget_description import DescriptionWidget
from pandas import CategoricalDtype
from pandas.api.types import (
    is_bool_dtype,
    is_float_dtype,
    is_integer_dtype,
    is_numeric_dtype,
)
from traitlets import TraitError

from ...event import EventBroker, EventClient
from ...utils import (
    CodeActions,
    layer_keys,
    layer_options,
    set_options_keep_value,
    text_or_category_columns,
)
from .._dataset import SCLabDataset
from ..plotter import Plotter
from . import _column_edit, _history
from ._citations_panel import CitationsPanel
from ._core import ProcessorCore, _accepted_params, _UnavailableStep  # noqa: F401
from ._results_panel import ResultsPanel
from .schema import FilterRows, step_title
from ._selection_code import or_na, selection_mask, store_selection

logger = logging.getLogger(__name__)


def _control_fits(control, series: pd.Series) -> bool:
    """Whether a selection ``control`` is of the kind made for ``series`` now."""
    if isinstance(series.dtype, CategoricalDtype) or is_bool_dtype(series):
        return isinstance(control, SelectMultiple)
    if is_integer_dtype(series):
        return isinstance(control, IntRangeSlider)
    return isinstance(control, FloatRangeSlider)


def _from_schema(control) -> bool:
    """A widget of a step's ``params``: its options come from the schema, not
    from the matching of descriptions in the ``dset_*`` callbacks below."""
    return hasattr(control, "_sclab_param")


# forward declaration
class ProcessorStepBase(EventClient):
    events: list[str] = None
    parent: "Processor"
    name: str
    description: str
    fixed_params: dict[str, Any]
    variable_controls: dict[str, DescriptionWidget | ValueWidget]
    output: Output
    run_button: Button
    controls_list: list[DescriptionWidget | ValueWidget | Button]
    controls: VBox
    run_button_description = "Run"


# forward declaration
class BasicProcessorStep(EventClient):
    events: list[str] = None
    parent: "Processor"
    description: str
    function_name: str
    function: callable
    fixed_params: dict[str, Any]
    variable_controls: dict[str, DescriptionWidget | ValueWidget]
    output: Output
    run_button: Button
    controls: VBox


_ProcessorStep = BasicProcessorStep | ProcessorStepBase


class Processor(ProcessorCore):
    """The dashboard's processor: :class:`ProcessorCore` with its widgets.

    The step accordions, the selection controls (filters, Keep/Drop, Label)
    and the History tab (table, script, citations).
    """

    widgets = True
    dataset: SCLabDataset
    plotter: Plotter
    results_panel: ResultsPanel
    broker: EventBroker
    metadata_table: pd.DataFrame
    selection_controls_list: list[DescriptionWidget | ValueWidget]
    selection_controls_dict: dict[str, DescriptionWidget | ValueWidget]
    selection_controls_container: VBox
    selection_labeling_controls_dict: dict[
        str, DescriptionWidget | ValueWidget | Accordion
    ]
    selection_buttons_dict: dict[str, Button | Accordion]
    all_controls_list: list[DescriptionWidget | ValueWidget]
    steps: dict[str, BasicProcessorStep | ProcessorStepBase]
    main_accordion: Accordion
    # last plot (box/lasso) selection and its shape; None if none or not replayable
    _plot_selection: pd.Index | None = None
    _plot_shape: dict | None = None

    events = [
        "dspr_selection_values_change",
        "dspr_clear_selection_click",
        "dspr_keep_selected_click",
        "dspr_drop_selected_click",
        "dspr_apply_label_click",
        "dspr_batch_key_change",  # (old, new), see set_batch_key
    ]

    def __init__(
        self,
        dataset: SCLabDataset,
        plotter: Plotter,
        *,
        batch_key: str | None = None,
        source: str | None = None,
        max_barcodes: int | None = None,
        workflow=None,
    ):
        self.plotter = plotter
        super().__init__(
            dataset,
            batch_key=batch_key,
            source=source,
            max_barcodes=max_barcodes,
            workflow=workflow,
        )
        self._sync_result_views()  # of the data's earlier runs
        self._show_views()  # the batch key is set now (a preset's "has_batches")

    def _build_widgets(self):
        self.results_panel = ResultsPanel(self.dataset.broker)
        self.selection_controls_list = []
        self.selection_controls_dict = {}
        self.selection_controls_container = VBox(layout=dict(width="100%"))
        self.selection_labeling_controls_dict = {}
        self.selection_buttons_dict = {}
        self.selection_status = HTML()  # the last Keep/Drop/Label error, if any
        self.all_controls_list = []
        self._batch_dropdowns: list[Dropdown] = []  # see make_selectbatch_drowpdown
        self.history_table = HTML()
        self.code_toggle = ToggleButton(description="Show code", icon="code")
        self.code_actions = CodeActions()
        self.code_view = HTML(layout=dict(display="none"))  # <pre>: selectable
        self.code_toggle.observe(self._toggle_code_view, "value")
        self.history_panel = VBox(
            [
                self.history_table,
                HBox([self.code_toggle, self.code_actions]),
                self.code_view,
                CitationsPanel(self.dataset),
            ]
        )
        self._update_code = self.broker.coalesce(self._render_code)
        self._render_step_history()

        def update_category_control_visibility_callback(change):
            if "new" not in change or not change["new"]:
                return
            new_category = change["new"]

            if "old" in change and change["old"] == change["new"]:
                return

            if "old" in change and change["old"]:
                old_category = change["old"]
                control = self.selection_controls_dict[old_category]
                control.layout.visibility = "hidden"
                control.layout.height = "0px"
            else:
                for control in self.selection_controls_list:
                    if isinstance(control, SelectMultiple):
                        control.layout.visibility = "hidden"
                        control.layout.height = "0px"

            control = self.selection_controls_dict[new_category]
            n_options = len(control.options)
            h = np.clip(n_options * 18 + 15, 20, 150)
            control.layout.height = f"{h}px"
            control.layout.visibility = "visible"

        self.visible_category_dropdown = Dropdown(options=[], description="Category")
        self.visible_category_dropdown.layout.width = "95%"
        self.visible_category_dropdown.layout.margin = "0px 0px 10px"
        self.visible_category_dropdown.style.description_width = "0px"
        self.visible_category_dropdown.observe(
            update_category_control_visibility_callback, "value", "change"
        )
        self._make_selection_buttons()
        self._make_selection_labeling_controls()
        self._make_selection_controls()

        self.main_accordion = Accordion(
            [
                self.selection_controls_container,
            ],
            titles=[
                "Selection controls",
            ],
        )
        self._group_accordions: dict[str, Accordion] = {}  # by group name
        self._workflow_accordions: tuple[Accordion, Accordion] | None = None
        self._missing_step_panels: dict[str, HTML] = {}
        self._filter_slot_panels: dict[str, VBox] = {}  # Keep / Drop slots, by id
        self._refresh_filter_slots = self.broker.coalesce(self._show_filter_slots)
        self._build_workflow_picker()
        self._build_views_dropdown()
        self.plotter.data_hash = self.data_hash  # for pinned views

    def _connect_widgets(self):
        names = ("filter_rows", "apply_label", *_column_edit.EDITS, "drop_embeddings")
        for name in names:  # their panels are not shown
            self.steps[name].status = self.selection_status
        self.broker.subscribe("dset_metadata_change", self._make_selection_controls)
        for event in ("dspr_batch_key_change", "dset_counts_layer_change"):
            # a slot's "when" may change: has_batches, has_counts
            self.broker.subscribe(event, self._relayout_for_workflow)
        for event in ("dset_state_change", "dset_metadata_change"):
            # a Keep / Drop slot's count: a step ran, a column appeared
            self.broker.subscribe(event, self._refresh_filter_slots)
        self._sync_result_views = self.broker.coalesce(self._show_result_views)
        self.broker.subscribe("dset_state_change", self._sync_result_views)
        for event in (
            "dset_state_change",
            "dset_metadata_change",
            "dspr_batch_key_change",
            "dset_counts_layer_change",
        ):  # a plot preset's "when" may change
            self.broker.subscribe(event, self._refresh_views)

    def _show_result_views(self, *_, **__):
        self.results_panel.sync_views(self.dataset.adata, self.steps)

    # ---- plot presets (see sclab.plot_presets) --------------------------------
    def _build_views_dropdown(self):
        """The Views dropdown, above the plot controls: applies a plot preset
        a plugin registered. Hidden while none applies (filled by __init__)."""
        self.views_dropdown = Dropdown(
            options=[("—", None)],
            description="Views",
            tooltip="Plot presets: apply one to the plot controls",
            layout=dict(width="95%"),
        )
        self.views_dropdown.style.description_width = "60px"  # as Data, Color
        self.views_dropdown.observe(self._apply_view, "value")
        controls = self.plotter.controls
        controls.children = (self.views_dropdown, *controls.children)
        self._views: dict[str, dict] = {}
        self._refresh_views = self.broker.coalesce(self._show_views)

    def _show_views(self, *args):
        from ...plot_presets import applicable

        presets = applicable(self.dataset.adata, self.condition)
        self._views = {p["name"]: p for p in presets}
        options = [("—", None)] + [(p["label"], p["name"]) for p in presets]
        if list(self.views_dropdown.options) != options:
            self.views_dropdown.options = options  # back to "—"
        self.views_dropdown.layout.display = None if presets else "none"

    def _apply_view(self, change):
        if change["new"] is not None:
            self._apply_plot(self._views[change["new"]]["plot"])

    # ---- workflow (see sclab.workflows) -------------------------------------
    def _build_workflow_picker(self):
        from ...workflows import builtin

        self._builtin_workflows = builtin()
        self._imported_workflow = None  # the last imported one
        self._picking = False  # _sync_workflow_picker sets the value
        self.workflow_dropdown = Dropdown(
            description="Workflow",
            tooltip="Which steps are listed first, in what order, and their defaults",
            layout=dict(width="98%"),
        )
        self.workflow_dropdown.style.description_width = "70px"
        self.workflow_dropdown.observe(self._pick_workflow, "value")
        self.workflow_upload = FileUpload(
            accept=".toml",
            multiple=False,
            description="Import…",
            tooltip="A workflow .toml file",
            layout=dict(width="98%"),
        )
        self.workflow_upload.observe(self._import_workflow, "value")
        self.workflow_status = HTML()
        self.workflow_picker = VBox(
            [self.workflow_dropdown, self.workflow_upload, self.workflow_status]
        )
        self._sync_workflow_picker()

    def _sync_workflow_picker(self):
        """The picker's options and value, as the active workflow."""
        wf = self.workflow
        key = next(
            (k for k, b in self._builtin_workflows.items() if wf and b == wf), None
        )
        if wf is not None and key is None:
            self._imported_workflow = wf
        builtins = self._builtin_workflows.items()
        options = [
            ("(none)", ""),
            *(
                (f"{b.name} ({b.plugin})" if b.plugin else b.name, k)
                for k, b in builtins
            ),
        ]
        if self._imported_workflow is not None:
            options.append((f"{self._imported_workflow.name} (imported)", "imported"))
        self._picking = True
        try:
            self.workflow_dropdown.options = options
            self.workflow_dropdown.value = "" if wf is None else key or "imported"
        finally:
            self._picking = False

    def _set_workflow_from_picker(self, workflow):
        try:
            self.set_workflow(workflow)
        except Exception as e:  # e.g. a value of the wrong type
            if not isinstance(e, ValueError):  # not the file's own problems
                self.broker._log_exception(e)
            message = html.escape(str(e)).replace("\n", "<br>")
            self.workflow_status.value = f"<span style='color:#d32f2f'>{message}</span>"
            self._sync_workflow_picker()  # back to the active one
        else:
            self.workflow_status.value = ""

    def _pick_workflow(self, change):
        if self._picking:
            return
        value = change["new"]
        if value == "imported":
            value = self._imported_workflow
        elif value:
            value = self._builtin_workflows[value]
        self._set_workflow_from_picker(value or None)

    def _import_workflow(self, change):
        if not change["new"]:
            return
        content = change["new"][0]["content"]
        self.workflow_upload.value = ()  # the same file can be imported again
        self._set_workflow_from_picker(bytes(content).decode())

    def _relayout_for_workflow(self, *_, **__):
        if self.workflow is not None:
            self._layout_steps()

    def _layout_steps(self):
        """Without a workflow, the step groups (Processing, Analysis, ...); with
        one, its slots (each step at its first slot whose ``when`` holds;
        repeated slots of a step are not shown) and "More steps"."""
        groups = self._group_accordions
        if self.workflow is None:
            children = (self.selection_controls_container, *groups.values())
            titles = ("Selection controls", *groups)
        else:
            if self._workflow_accordions is None:
                self._workflow_accordions = (Accordion(), Accordion())
            listed, more = self._workflow_accordions
            panels = self._workflow_panels()
            shown = {id(panel) for panel in panels.values()}
            others = {
                title: panel
                for accordion in groups.values()
                for title, panel in zip(accordion.titles, accordion.children)
                if id(panel) not in shown
            }
            for accordion, items in ((listed, panels), (more, others)):
                accordion.children = tuple(items.values())
                accordion.titles = tuple(items)
            children = (self.selection_controls_container, listed, more)
            titles = ("Selection controls", self.workflow.name, "More steps")
        if self.main_accordion.children != children:
            self.main_accordion.children = children
        self.main_accordion.titles = titles
        self._sync_workflow_picker()

    def _workflow_panels(self) -> dict:
        """The panels the active workflow lists, by title, in its order."""
        by_name = {getattr(st, "name", None): st for st in self.steps.values()}
        panels, seen = {}, set()
        for sid, slot in zip(self.workflow.ids(), self.workflow.steps):
            if slot.step == "filter_rows":  # each slot its own panel
                if self.condition(slot.when):
                    title = slot.label or step_title(FilterRows)
                    panels[title] = self._filter_slot_panel(sid)
                continue
            step = by_name.get(slot.step)
            if step is None:  # kept, shown greyed out
                text = f"Step {slot.step!r} not installed"
                if slot.step not in self._missing_step_panels:
                    self._missing_step_panels[slot.step] = HTML(
                        f"<span style='color:#888'>{html.escape(text)}</span>"
                    )
                title = f"{slot.label or slot.step} (not installed)"
                panels[title] = self._missing_step_panels[slot.step]
                continue
            if id(step) in seen or getattr(step, "hidden", False):
                continue
            if not self.condition(slot.when):
                continue
            seen.add(id(step))
            panels[slot.label or step_title(step)] = step.controls
        return panels

    def _filter_slot_panel(self, sid: str) -> VBox:
        """The panel of the Keep / Drop slot ``sid``: its count, a control per
        filtered column, its Keep (or Drop) button and the run's error, if any."""
        if sid not in self._filter_slot_panels:
            button = Button(button_style="primary")
            button.on_click(lambda _: self._run_filter_slot(sid))
            panel = VBox([HTML(), VBox(), button, HTML()])
            panel._sclab_columns = None  # what its column controls were made for
            self._filter_slot_panels[sid] = panel
        self._show_filter_slot(sid)
        return self._filter_slot_panels[sid]

    def _filter_column_control(self, sid: str, c: dict):
        """The widget editing the filter ``c`` (see ``_filter_controls``) of the
        Keep / Drop slot ``sid``; None if the column has no options or range."""
        op, value = c["op"], c["value"]
        if op in ("isna", "notna"):  # nothing to edit
            words = "is NA" if op == "isna" else "is not NA"
            return Label(f"{c['column']} {words}")
        if op in ("isin", "not_in"):
            if c["options"] is None:
                return Label(or_na(c["column"], value)) if c.get("na") else None
            options = [(str(o), o) for o in c["options"]]
            chosen = tuple(v for v in value or () if v in c["options"])
            control = SelectMultiple(
                options=options, value=chosen, rows=min(8, len(options))
            )
        elif c["min"] is None:
            return None
        else:
            ints = isinstance(c["min"], int) and isinstance(c["max"], int)
            lo, hi = c["min"], c["max"]
            if op == "between":
                kind = IntRangeSlider if ints else FloatRangeSlider
                control = kind(
                    min=lo, max=hi, value=[min(max(v, lo), hi) for v in value]
                )
            else:
                kind = IntSlider if ints else FloatSlider
                control = kind(min=lo, max=hi, value=min(max(value, lo), hi))
            if not ints:
                control.step = (hi - lo) / 100 or 0.1
        words = {"isin": "", "not_in": " (not in)", "ge": " ≥", "le": " ≤"}
        control.description = c["column"] + words.get(op, "")
        if c.get("na"):
            control.description = or_na(c["column"], value)
        control.style.description_width = "initial"
        control.layout.width = "98%"

        def edit(change):
            new = (
                list(change["new"])
                if isinstance(change["new"], tuple)
                else change["new"]
            )
            filters = self.filter_slot_state(sid)["params"]["filters"]["value"]
            held = self._filter_values.setdefault(sid, {})
            edited = {op: new}
            if c.get("na"):
                edited["na"] = True
                control.description = or_na(c["column"], new)
            held["filters"] = {**(filters or {}), c["column"]: edited}
            self._show_filter_slot(sid)

        control.observe(edit, names="value")
        return control

    def _show_filter_slot(self, sid: str):
        panel = self._filter_slot_panels[sid]
        count, columns, button, _ = panel.children
        state = self.filter_slot_state(sid)
        # rebuilt when the columns' options or ranges change, not on edits
        negated = state["params"]["not"]["value"]  # shown, not edited
        if negated is not None:
            negated = _history.format_params({"not": negated})
        made_for = [negated] + [
            {k: v for k, v in c.items() if k != "value"} for c in state["columns"]
        ]
        if made_for != panel._sclab_columns:
            panel._sclab_columns = made_for
            controls = [self._filter_column_control(sid, c) for c in state["columns"]]
            controls.append(Label(negated) if negated else None)
            columns.children = [w for w in controls if w is not None]
        text = html.escape(state["count"])
        if state["reason"]:
            reason = html.escape(state["reason"])
            text += f"<br><span style='color:#b26a00'>{reason}</span>"
        count.value = text
        button.description = state["run_label"]
        button.disabled = state["reason"] is not None
        button.tooltip = state["reason"] or ""

    def _show_filter_slots(self, *_, **__):
        if self.workflow is None:
            return
        for sid, _slot in self._slots_of("filter_rows"):
            if sid in self._filter_slot_panels:
                self._show_filter_slot(sid)

    def _run_filter_slot(self, sid: str):
        from .step._processor_step_base import error_html

        status = self._filter_slot_panels[sid].children[3]
        try:
            self.run_filter_slot(sid)
        except Exception as e:  # e.g. a background job runs
            status.value = error_html(e)
        else:
            status.value = self.selection_status.value  # filter_rows's own error

    def _update_batch_dropdowns(self, options: dict):
        for dropdown in self._batch_dropdowns:
            set_options_keep_value(dropdown, options)

    @property
    def step_groups(self) -> dict[str, Accordion]:
        """The step groups' accordions by name (also while a workflow lists the
        steps), after "Selection controls"."""
        return {
            "Selection controls": self.selection_controls_container,
            **self._group_accordions,
        }

    def _create_new_step_group(
        self,
        group_name: str,
        group_steps: dict[str, _ProcessorStep] | None = None,
    ):
        if group_steps is None:
            group_steps = {}

        # accordion childrens are widgets, we need to extract the corresponding controls
        group_steps_dict = {k: v.controls for k, v in group_steps.items()}

        # create a new step group accordion
        step_group_accordion = Accordion(
            titles=list(group_steps_dict.keys()),
            children=list(group_steps_dict.values()),
        )

        self._group_accordions[group_name] = step_group_accordion
        if self.workflow is not None:  # _add_step_group lays them out
            return

        # add the new step group accordion to the main accordion
        children = list(self.main_accordion.children)
        titles = list(self.main_accordion.titles)
        children.append(step_group_accordion)
        titles.append(group_name)
        self.main_accordion.children = tuple(children)
        self.main_accordion.titles = tuple(titles)

    def _update_step_group(self, group_name: str, new_steps: dict[str, _ProcessorStep]):
        # get the current group steps accordion
        group_steps_accordion = self.step_groups[group_name]
        current_steps_dict = dict(
            zip(group_steps_accordion.titles, group_steps_accordion.children)
        )

        # accordion childrens are widgets, we need to extract the corresponding controls
        new_steps_dict = {k: v.controls for k, v in new_steps.items()}

        # update the current group steps accordion. We merge the current and new steps
        steps = {**current_steps_dict, **new_steps_dict}
        group_steps_accordion.children = tuple(steps.values())
        group_steps_accordion.titles = tuple(steps.keys())

    def _add_step_group(self, group_name: str, group_steps: dict[str, _ProcessorStep]):
        """Show ``group_steps`` (by title) in the accordion of ``group_name``."""
        if group_name in self.step_groups:
            # update the existing step group
            self._update_step_group(group_name, group_steps)
        else:
            # create a new step group
            self._create_new_step_group(group_name, group_steps)
        if self.workflow is not None:
            self._layout_steps()

    def lockable_controls(self) -> list:
        """Widgets disabled while a background step runs: those changing the data."""
        return [
            *self.all_controls_list,
            *self.selection_buttons_dict["keep_drop_buttons"].children,
            self.selection_labeling_controls_dict["apply_button"],
        ]

    def append_to_accordion(self, accordion: Accordion, panel: VBox, title: str):
        children = list(accordion.children)
        children.append(panel)
        accordion.children = tuple(children)
        accordion.set_title(len(children) - 1, title)

    def _active_selection_values(self) -> dict:
        # same notion of "active" as dspr_selection_values_change_callback
        return {
            column: control.value
            for column, control in self.selection_controls_dict.items()
            if (
                bool(control.value)
                if isinstance(control, SelectMultiple)
                else control.value[1] > control.value[0]
            )
        }

    def _selection_filters(self) -> dict:
        """Active filter controls, in the schema of :mod:`._selection_code`."""
        filters = {}
        obs = self.dataset.adata.obs
        for column, value in self._active_selection_values().items():
            series = obs[column]
            if is_numeric_dtype(series) and not is_bool_dtype(series):
                filters[column] = {"between": list(value)}  # range slider
            else:
                filters[column] = {"isin": list(value)}  # select multiple
        return filters

    def _make_selection_controls(self, *args, **kwargs):
        before = self._active_selection_values()

        metadata = self.dataset.metadata
        for column in metadata.columns:
            control = self.selection_controls_dict.get(column)
            if control is not None and not _control_fits(control, metadata[column]):
                self.remove_column_selection_control(column)  # e.g. overwritten
            if column in self.selection_controls_dict:
                self.update_column_selection_control(column)
            else:
                self.add_column_selection_control(column)

        for column in list(self.selection_controls_dict):
            if column not in self.dataset.metadata.columns:
                self.remove_column_selection_control(column)

        after = self._active_selection_values()
        if any(
            after.get(c) != v
            for c, v in before.items()
            if c in self.selection_controls_dict
        ):
            # called directly: publishing is disabled while dset_metadata_change runs
            self.dspr_selection_values_change_callback("", None)

    def _make_selection_buttons(self):
        """
        Create buttons for selection actions

        We make sure these buttons are created only once and are not recreated when
        updating the selection controls.
        """

        clear_selection_button = Button(
            description="Clear selection",
            button_style="primary",
            layout=dict(width="98%"),
        )
        clear_selection_button.on_click(
            self.button_click_event_publisher("dspr", "clear_selection")
        )

        keep_selected_button = Button(
            description="Keep selected", button_style="danger"
        )
        keep_selected_button.on_click(
            self.button_click_event_publisher("dspr", "keep_selected")
        )

        drop_selected_button = Button(
            description="Drop selected", button_style="danger"
        )
        drop_selected_button.on_click(
            self.button_click_event_publisher("dspr", "drop_selected")
        )

        keep_drop_buttons = HBox([keep_selected_button, drop_selected_button])
        keep_drop_buttons_accordion = Accordion(
            [keep_drop_buttons], titles=["Keep/Drop"]
        )

        self.selection_buttons_dict["clear_selection"] = clear_selection_button
        self.selection_buttons_dict["keep_drop_buttons"] = keep_drop_buttons
        self.selection_buttons_dict["keep_drop_accordion"] = keep_drop_buttons_accordion

    def _make_selection_labeling_controls(self):
        # widgets visible when a new key is to be created
        new_medatadata_key = Text(
            description="Key",
            layout=dict(width="98%"),
            placeholder="New metadata key",
        )
        new_label = Text(
            description="Label",
            layout=dict(width="98%"),
            disabled=True,
        )
        new_medatadata_key.layout.visibility = "hidden"
        new_label.layout.visibility = "hidden"
        new_medatadata_key.layout.height = "0px"
        new_medatadata_key.layout.margin = "0px"
        new_label.layout.height = "0px"
        new_label.layout.margin = "0px"

        # widgets visible when an existing key is to be updated
        existing_metadata_key = Dropdown(
            description="Key",
            layout=dict(width="98%"),
        )
        existing_label = Dropdown(
            description="Label",
            layout=dict(width="98%"),
            disabled=True,
        )

        create_new_key_checkbox = Checkbox(
            value=False,
            description="Create new key/label",
            layout=dict(width="98%"),
        )

        def _update_widget_visibility(change: dict):
            df = self.dataset.metadata.select_dtypes(include=["bool", "category"])
            create_new_key = change["new"]
            if create_new_key:
                new_medatadata_key.disabled = False
                new_label.disabled = False
                existing_metadata_key.disabled = True
                existing_label.disabled = True

                new_medatadata_key.layout.visibility = "visible"
                new_label.layout.visibility = "visible"
                existing_metadata_key.layout.visibility = "hidden"
                existing_label.layout.visibility = "hidden"

                new_medatadata_key.layout.height = "28px"
                new_medatadata_key.layout.margin = "2px"
                new_label.layout.height = "28px"
                new_label.layout.margin = "2px"
                existing_metadata_key.layout.height = "0px"
                existing_metadata_key.layout.margin = "0px"
                existing_label.layout.height = "0px"
                existing_label.layout.margin = "0px"

                new_medatadata_key.value = ""
                new_label.value = ""
            else:
                new_medatadata_key.disabled = True
                new_label.disabled = True
                existing_metadata_key.disabled = False
                existing_label.disabled = False

                new_medatadata_key.layout.visibility = "hidden"
                new_label.layout.visibility = "hidden"
                existing_metadata_key.layout.visibility = "visible"
                existing_label.layout.visibility = "visible"

                new_medatadata_key.layout.height = "0px"
                new_medatadata_key.layout.margin = "0px"
                new_label.layout.height = "0px"
                new_label.layout.margin = "0px"
                existing_metadata_key.layout.height = "28px"
                existing_metadata_key.layout.margin = "2px"
                existing_label.layout.height = "28px"
                existing_label.layout.margin = "2px"

                existing_metadata_key.options = [""] + df.columns.to_list()
                existing_metadata_key.value = ""
                existing_label.options = [""]
                existing_label.value = ""

        create_new_key_checkbox.observe(_update_widget_visibility, "value", "change")

        def _update_new_label_options_callback(change: dict):
            metadata_key_value = change["new"]
            if metadata_key_value is None or metadata_key_value == "":
                existing_label.disabled = True
                existing_label.options = [""]
                existing_label.value = ""
            else:
                series: pd.Series = self.dataset.metadata[metadata_key_value]
                if isinstance(series.dtype, CategoricalDtype):
                    existing_label.options = [""] + series.cat.categories.to_list()
                elif is_bool_dtype(series):
                    existing_label.options = ["", True, False]
                elif is_integer_dtype(series) or is_float_dtype(series):
                    existing_label.options = []

                existing_label.disabled = False
            existing_label.value = ""

        existing_metadata_key.observe(
            _update_new_label_options_callback, "value", "change"
        )

        apply_button = Button(
            description="Apply", disabled=True, button_style="primary"
        )
        apply_button.on_click(self.button_click_event_publisher("dspr", "apply_label"))

        def _update_button_disabled(_):
            new_key = new_medatadata_key.value
            existing_key = existing_metadata_key.value

            if create_new_key_checkbox.value:
                apply_button.disabled = new_key == ""
            else:
                apply_button.disabled = existing_key == ""

        new_medatadata_key.observe(_update_button_disabled, "value", "change")
        new_label.observe(_update_button_disabled, "value", "change")
        existing_metadata_key.observe(_update_button_disabled, "value", "change")
        existing_label.observe(_update_button_disabled, "value", "change")

        container = VBox(
            [
                create_new_key_checkbox,
                new_medatadata_key,
                new_label,
                existing_metadata_key,
                existing_label,
                apply_button,
            ]
        )

        self.selection_labeling_controls_dict["create_new_key_checkbox"] = (
            create_new_key_checkbox
        )
        self.selection_labeling_controls_dict["existing_metadata_key"] = (
            existing_metadata_key
        )
        self.selection_labeling_controls_dict["existing_label"] = existing_label
        self.selection_labeling_controls_dict["new_medatadata_key"] = new_medatadata_key
        self.selection_labeling_controls_dict["new_label"] = new_label
        self.selection_labeling_controls_dict["apply_button"] = apply_button
        self.selection_labeling_controls_dict["container"] = container
        self.selection_labeling_controls_dict["accordion"] = Accordion(
            [container],
            titles=["Label"],
        )

    def add_column_selection_control(self, column: str):
        if column in self.selection_controls_dict:
            return

        if column == "is_selected":
            return

        series = self.dataset.metadata[column]
        allna = series.isna().all()
        dtype = series.dtype

        if isinstance(dtype, CategoricalDtype):
            control = SelectMultiple(
                options=series.cat.categories,
                description=column,
                tooltip=column,
            )
            control.style.description_width = "0px"
            control.layout.margin = "0px"

        elif is_bool_dtype(dtype):
            control = SelectMultiple(
                options=[True, False],
                description=column,
                tooltip=column,
            )
            control.style.description_width = "0px"
            control.layout.margin = "0px"

        elif is_integer_dtype(dtype):
            if allna:
                min_value, max_value = 0.0, 0.0
            else:
                min_value, max_value = series.min(), series.max()

            control = IntRangeSlider(
                min=min_value,
                max=max_value,
                value=(min_value, min_value),
                description=column,
                tooltip=column,
            )
            control.style.description_width = "0px"

        elif is_float_dtype(dtype):
            eps = np.finfo(dtype).eps
            if allna:
                min_value, max_value = 0.0, 0.0
            else:
                min_value, max_value = series.min() - eps, series.max() + eps

            span = max_value - min_value
            step = span / 100
            control = FloatRangeSlider(
                min=min_value,
                max=max_value,
                step=step,
                description=column,
                tooltip=column,
                value=(min_value, min_value),
            )
            control.style.description_width = "0px"

        else:
            raise TypeError(f"Unsupported dtype: {series.dtype}")
        control.layout.width = "98%"
        control.observe(self._publish_selection_value_change, "value")

        self.selection_controls_list.append(control)
        self.selection_controls_dict[column] = control
        self._make_selection_controls_container()

    def _make_selection_controls_container(self):
        categorical_controls = [self.visible_category_dropdown]
        range_slider_controls = []

        for control in self.selection_controls_list:
            if isinstance(control, SelectMultiple):
                control.layout.visibility = "hidden"
                control.layout.height = "0px"
                control.layout.margin = "0px"
                categorical_controls.append(control)
            elif isinstance(control, IntRangeSlider | FloatRangeSlider):
                label = HTML(f"{control.description}", layout={"height": "20px"})
                control.layout.height = "20px"
                range_slider_controls.append(label)
                range_slider_controls.append(control)
            else:
                raise RuntimeError(f"Unsupported control type {type(control)}")

        options = [c.description for c in categorical_controls[1:]]
        set_options_keep_value(self.visible_category_dropdown, options)

        tabs = Tab(
            [
                VBox(categorical_controls, layout={"height": "200px"}),
                VBox(range_slider_controls, layout={"height": "200px"}),
            ],
            layout=dict(width="98%"),
            titles=["Categorical", "Numeric"],
        )
        selection_criteria = VBox(
            [
                tabs,
            ]
        )
        selection_actions = VBox(
            [
                Accordion(
                    [
                        self.selection_labeling_controls_dict["container"],
                        self.selection_buttons_dict["keep_drop_buttons"],
                    ],
                    titles=["Label", "Keep/Drop"],
                ),
                self.selection_status,
            ]
        )

        self.selection_controls_container.children = tuple(
            [
                Accordion([selection_criteria], titles=["Selection criteria"]),
                Accordion([selection_actions], titles=["Selection actions"]),
                self.selection_buttons_dict["clear_selection"],
            ]
        )

    def update_column_selection_control(self, column: str):
        if column not in self.selection_controls_dict:
            return

        control = self.selection_controls_dict[column]
        series = self.dataset.metadata[column]
        allna = series.isna().all()
        dtype = series.dtype
        if isinstance(dtype, CategoricalDtype):
            old_value = control.value
            control.options = series.cat.categories  # resets value
            control.value = tuple(v for v in old_value if v in series.cat.categories)

        elif is_bool_dtype(dtype):
            pass

        elif is_integer_dtype(dtype):
            old_value = control.value
            if allna:
                min_value, max_value = 0.0, 0.0
            else:
                min_value, max_value = series.min(), series.max()

            try:
                control.min, control.max = min_value, max_value
            except TraitError:
                try:
                    control.max, control.min = max_value, min_value
                except TraitError:
                    pass

            self._restore_slider_value(control, old_value)

        elif is_float_dtype(dtype):
            old_value = control.value
            dtype = series.dtype
            eps = np.finfo(dtype).eps
            min_value, max_value = series.min() - eps, series.max() + eps
            span = max_value - min_value
            step = span / 100
            try:
                control.min = min_value
                control.max = max_value
                control.step = step
            except TraitError:
                try:
                    control.max = max_value
                    control.min = min_value
                    control.step = step
                except TraitError:
                    pass
            self._restore_slider_value(control, old_value)

        else:
            raise TypeError(f"Unsupported dtype: {series.dtype}")

    @staticmethod
    def _restore_slider_value(control, old_value):
        # inactive (no range selected) stays inactive; active range is clipped to the new bounds
        lo, hi = old_value
        if hi > lo:
            lo, hi = (min(max(v, control.min), control.max) for v in (lo, hi))
            control.value = (lo, hi)
        else:
            control.value = (control.min, control.min)

    def remove_column_selection_control(self, column: str):
        if column not in self.selection_controls_dict:
            return

        control = self.selection_controls_dict.pop(column)
        self.selection_controls_list.remove(control)
        if isinstance(control, SelectMultiple):
            was_filtering = bool(control.value)
        else:
            was_filtering = control.value[1] > control.value[0]
        control.close()
        self._make_selection_controls_container()

        if was_filtering:
            # called directly: publishing is disabled while dset_metadata_change runs
            self.dspr_selection_values_change_callback(column, None)

    def _render_code(self):
        code = self.generate_code()
        self.code_actions.text = code
        self.code_view.value = (
            "<pre style='font-family:monospace;font-size:12px;user-select:text;"
            f"white-space:pre;overflow:auto'>{html.escape(code)}</pre>"
        )

    def _toggle_code_view(self, change: dict):
        self.code_view.layout.display = "" if change["new"] else "none"
        self.code_toggle.description = "Hide code" if change["new"] else "Show code"

    def _render_step_history(self):
        header = ["#", "Step", "Params", "Status", "Time", "Shape after"]
        rows = []
        for i, entry in enumerate(self.step_history, 1):
            status = entry.get("status", "success")
            if entry.get("error"):
                status = f"{status}: {entry['error']}"
            shape = entry.get("shape_after")
            cells = [
                i,
                entry["step"],
                _history.format_params(entry["params"]),
                status,
                (entry.get("time") or "")[:19].replace("T", " "),
                " x ".join(map(str, shape)) if shape else "",
            ]
            color = "" if status == "success" else " style='color:#c62828'"
            tds = "".join(f"<td>{html.escape(str(c))}</td>" for c in cells)
            rows.append(f"<tr{color}>{tds}</tr>")

        if not rows:
            self.history_table.value = "<i>No steps applied yet.</i>"
            return

        ths = "".join(f"<th>{h}</th>" for h in header)
        self.history_table.value = (
            "<style>.sclab-history td,.sclab-history th"
            "{padding:2px 8px;text-align:left;vertical-align:top}"
            ".sclab-history td:not(:nth-child(3)){white-space:nowrap}</style>"
            f"<table class='sclab-history'><tr>{ths}</tr>{''.join(rows)}</table>"
        )

    @property
    def selection_values(self):
        return {
            column: control.value
            for column, control in self.selection_controls_dict.items()
        }

    def _publish_selection_value_change(self, change: dict):
        owner: DescriptionWidget = change["owner"]
        column = owner.description
        new_value = change["new"]
        self.broker.publish("dspr_selection_values_change", column, new_value=new_value)

    def make_selectbatch_drowpdown(self, description="Select batch"):
        control = dict()
        if self.batch_key:
            control_key = description.lower().replace(" ", "_")
            control[control_key] = Dropdown(
                options={"": None, **{v: v for v in self.batch_values}},
                value=None,
                description=description,
            )
            self._batch_dropdowns.append(control[control_key])
        return control

    def make_groupbybatch_checkbox(self, description="Group by batch"):
        control = dict()
        if self.batch_key:
            control["group_by_batch"] = Checkbox(
                value=True,
                description=description,
            )
        return control

    def dspr_selection_values_change_callback(self, column_changed: str, new_value):
        self._update_selected_rows()

    def _update_selected_rows(self):
        """Select the cells in the active filters AND the plot selection."""
        filters = self._selection_filters()
        obs_names = self.dataset.adata.obs_names
        # None means nothing active; an empty Index means active but nothing matched
        selected = None
        if filters or self._plot_selection is not None:
            mask = selection_mask(self.dataset.adata, filters)
            if self._plot_selection is not None:
                mask &= obs_names.isin(self._plot_selection)
            selected = obs_names[mask]

        current = self.dataset._selected_rows
        if (
            selected is not None
            and current is not None
            and len(current) == len(selected)
            and current.isin(selected).all()
        ):
            return  # e.g. the dataset already took the plot selection as is
        self.dataset.selected_rows = selected

    def _selection_params(self) -> dict | None:
        """Provenance of the current selection, see :mod:`._selection_code`."""
        if self.dataset._selected_rows is None:
            return None
        adata = self.dataset.adata
        selected = adata.obs_names.isin(self.dataset._selected_rows)
        filters = self._selection_filters()
        shape = self._plot_shape if self._plot_selection is not None else None
        params = {"n": int(selected.sum())}
        if (filters or shape) and np.array_equal(
            selection_mask(adata, filters, shape), selected
        ):
            if shape is not None and "id" not in shape:
                shape = self._plot_shape = {
                    "id": store_selection(adata, shape),
                    **shape,
                }
            provenance = {"filters": filters, "shape": shape}
            return {**{k: v for k, v in provenance.items() if v}, **params}
        # e.g. set by code, or a plot selection whose shape was not captured
        payload = {"type": "mask", "mask": selected}
        return {"mask": store_selection(adata, payload), **params}

    def dspr_clear_selection_click_callback(self):
        self._plot_selection = self._plot_shape = None
        for control in self.selection_controls_dict.values():
            if isinstance(control, SelectMultiple):
                control.value = tuple()

            elif isinstance(control, IntRangeSlider | FloatRangeSlider):
                control.value = control.min, control.min

            else:
                raise RuntimeError(f"Unsupported control type {type(control)}")

    def dspr_apply_label_click_callback(self):
        create_new_key = self.selection_labeling_controls_dict[
            "create_new_key_checkbox"
        ].value
        if create_new_key:
            column = self.selection_labeling_controls_dict["new_medatadata_key"].value
            label = self.selection_labeling_controls_dict["new_label"].value
        else:
            column = self.selection_labeling_controls_dict[
                "existing_metadata_key"
            ].value
            label = self.selection_labeling_controls_dict["existing_label"].value

        if column == "":
            return

        self._run_on_selection("apply_label", column=column, label=label)

    def dspr_keep_selected_click_callback(self):
        self._run_on_selection("filter_rows")

    def dspr_drop_selected_click_callback(self):
        self._run_on_selection("filter_rows", drop=True)

    def _run_on_selection(self, step: str, **params):
        """Run ``step`` on the selection, if any; its errors show below the buttons."""
        from .step._processor_step_base import error_html

        try:
            if (selection := self._selection_params()) is not None:
                self.steps[step].run(**selection, **params)
        except Exception as e:  # e.g. a background job runs
            self.broker._log_exception(e)
            self.selection_status.value = error_html(e)

    def dplt_selected_points_change_callback(self, new_value: pd.Index | None):
        # a new plot selection replaces the previous one; the filters stay
        self._plot_selection = new_value
        self._plot_shape = (
            self.plotter.selection_shape if new_value is not None else None
        )
        self._update_selected_rows()

    def dset_total_rows_change_callback(self, metadata: pd.DataFrame):
        for column in self.selection_controls_dict.keys():
            self.update_column_selection_control(column)

    def dset_metadata_change_callback(self, *args, **kwargs):
        metadata = self.dataset._metadata
        df = metadata.select_dtypes(include=["bool", "category"])
        ctrl: Dropdown = self.selection_labeling_controls_dict["existing_metadata_key"]
        ctrl.options = [""] + df.columns.to_list()

        options = {
            "": None,
            **{c: c for c in text_or_category_columns(self.dataset._metadata)},
        }
        for control in self.all_controls_list:
            if not isinstance(control, Dropdown) or _from_schema(control):
                continue
            description: str = control.description
            if description.lower().strip(" :.").startswith("group"):
                current_value = control.value
                control.options = options
                if current_value not in control.options:
                    control.value = None
                else:
                    control.value = current_value

        metadata = self.dataset._metadata
        options = {"": None, **{c: c for c in metadata.columns}}
        for control in self.all_controls_list:
            if not isinstance(control, Dropdown) or _from_schema(control):
                continue
            description: str = control.description
            if description.lower().strip(" :.").endswith("axis"):
                current_value = control.value
                control.options = options
                if current_value not in control.options:
                    control.value = None
                else:
                    control.value = current_value

    def dset_anndata_layers_change_callback(self, *args, **kwargs):
        layers = {key: key for key in layer_keys(self.dataset.adata)}
        with_x = layer_options(self.dataset.adata)  # X labeled with what it holds
        obsm_options = {key: key for key in self.dataset.adata.obsm.keys()}

        for control in self.all_controls_list:
            if not isinstance(control, Dropdown) or _from_schema(control):
                continue
            description: str = control.description

            if description.lower().strip(" :.") == "layer":
                current_value = control.value
                options = control.options
                has_x = isinstance(options, dict) and "X" in options.values()
                control.options = with_x if has_x else layers
                options = control.options  # an observer may have filtered them
                values = options.values() if isinstance(options, dict) else options
                control.value = current_value if current_value in values else None

            if description.lower().strip(" :.") in ("use rep", "use representation"):
                current_value = control.value
                control.options = {**layers, **obsm_options}
                if current_value not in control.options:
                    control.value = None
                else:
                    control.value = current_value

    def dset_data_dict_change_callback(self, *args, **kwargs):
        options = [
            *layer_keys(self.dataset.adata),
            *self.dataset.adata.obsm.keys(),
        ]
        options = {v: v for v in options}
        for control in self.all_controls_list:
            if not isinstance(control, Dropdown) or _from_schema(control):
                continue
            description: str = control.description
            if description.lower().strip(" :.") in ("use rep", "use representation"):
                current_value = control.value
                control.options = options
                if current_value is None and "X_pca" in control.options:
                    control.value = "X_pca"
                elif current_value not in control.options:
                    control.value = None
                else:
                    control.value = current_value
