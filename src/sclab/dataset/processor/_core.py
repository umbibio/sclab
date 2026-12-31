"""The processor without widgets: a dataset's steps, history, codegen and replay.

:class:`ProcessorCore` is the context steps run in (see
:mod:`.step._step`): ``dataset`` (its ``adata`` and ``counts_layer``),
``batch_key``, ``broker`` (``publish``) and ``steps``. The dashboard's
:class:`~._processor.Processor` adds the widgets; :class:`sclab.session.Session`
uses it as it is.
"""

from __future__ import annotations

import functools
import html
import inspect
import json
import logging
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal

import numpy as np
import pandas as pd

from ... import lineage as _lineage
from ..._io import _format_suffix
from ..._methods_registry import LazyStep, get_sclab_methods
from ...event import EventClient
from ...utils import layer_keys
from .._dataset import DatasetCore
from . import _codegen, _column_edit, _history, _results, schema
from ._selection_code import (
    filter_values,
    selection_mask,
    store_selection,
    stored_selections,
    unpack_mask,
)

if TYPE_CHECKING:
    from ipywidgets import Accordion
    from ipywidgets.widgets.valuewidget import ValueWidget
    from ipywidgets.widgets.widget_description import DescriptionWidget

    from .step import BasicProcessorStep, ProcessorStepBase, Step

    _Step = BasicProcessorStep | Step

logger = logging.getLogger(__name__)

# requests steps publish for the plot and its controls (the dashboard's plotter
# serves them); available without one, so that a step publishing them runs
UI_REQUESTS = [
    "ctrl_value_change_request",
    "ctrl_data_key_value_change_request",
    "dplt_plot_figure_request",
    "dplt_add_trace_request",
    "dplt_add_data_as_line_trace_request",
    "dplt_add_vline_request",
    "dplt_add_hline_request",
    "dplt_start_drawing_request",
    "dplt_end_drawing_request",
]


def _accepted_params(function: callable, params: dict) -> dict:
    """The subset of ``params`` that ``function`` accepts as keywords. A
    ``**negated`` (the selection steps') takes "not" only."""
    parameters = inspect.signature(function).parameters.values()
    names = {p.name for p in parameters}
    for p in parameters:
        if p.kind is p.VAR_KEYWORD:
            if p.name != "negated":
                return params
            names = names - {"negated"} | {"not"}
    return {k: v for k, v in params.items() if k in names}


def _mask_ids(want, got):
    """``got`` with a mask reduced to its id where ``want`` holds the id only (an
    older or hand-written entry), also in nested selections."""
    if not (isinstance(want, dict) and isinstance(got, dict)):
        return got
    if isinstance(want.get("mask"), str) and isinstance(got.get("mask"), dict):
        got = {**got, "mask": got["mask"]["id"]}
    return {k: _mask_ids(want.get(k), v) for k, v in got.items()}


class _UnavailableStep:
    """The panel of a step that could not be built: the package it needs.

    Added by :meth:`ProcessorCore.add_steps` when the step's constructor raises:
    ``ImportError`` (a missing optional dependency), or any other exception
    (``error`` is then a ``RuntimeError`` reading "Type: message", with the
    exception as ``__cause__``, and the traceback is logged); and, without
    widgets, for a step that declares no ``params``. Running it raises
    ``error``.
    """

    def __init__(self, step: type, error: Exception):
        self.name, self.description = step.name, step.description
        self.title = getattr(step, "title", None)
        self.step, self.error = step, error

    @functools.cached_property
    def controls(self):
        from ipywidgets import HTML, VBox

        reason = str(self.error) or f"Needs {self.error.name or 'a missing package'}"
        return VBox([HTML(f"<span style='color:#b26a00'>{html.escape(reason)}</span>")])

    @property
    def needs(self) -> list[str]:
        """The pip distributions missing (empty if the error does not name them)."""
        return list(getattr(self.error, "needs", []))

    def run(self, **_):
        raise self.error

    function = run


def _declared_keys(step, hook: str, params: dict, adata) -> set[tuple[str, str]]:
    """The ``(slot, key)`` pairs of ``step``'s ``inputs`` or ``outputs`` (``hook``)
    for ``params``; empty if it has none or it raises."""
    try:
        records = list(getattr(step, hook)(params, adata) or ())
    except Exception:  # no hook (e.g. filter_rows), or a plugin's failing one
        return set()
    return {
        (slot, k)
        for r in records
        if isinstance(r, dict)
        for slot, value in (r.get("location") or {}).items()
        if slot != "table"
        for k in ([value] if isinstance(value, str) else value)
    }


class ProcessorCore(EventClient):
    """A dataset's processing steps without widgets: history, codegen, replay.

    Builds the registered steps (see :func:`sclab.methods.register_step`)
    and the built-in ``filter_rows`` and ``apply_label`` steps (Keep/Drop and
    Label of a selection), column edits (``drop_columns``, ``add_column``,
    ``set_categories``) and ``drop_embeddings``. Steps run synchronously. A
    step that declares no ``params`` needs widgets: it is an
    :class:`_UnavailableStep` here.

    Parameters
    ----------
    dataset : DatasetCore
        The dataset, with its broker.
    batch_key : str or None
        The obs column of batches; None: "batch" if there is one, "": none.
    source, max_barcodes :
        Where the data was read from, and how (for the generated script).
    workflow : Workflow, str, Path or None
        The active workflow (see :meth:`set_workflow`); None: the built-in
        Standard; "": none. A guide, not stored with the data: the history
        records what ran (an older file's ``adata.uns["sclab"]["workflow"]``
        is ignored, and dropped at the next history write).
    """

    widgets = False  # the dashboard's Processor builds them
    dataset: DatasetCore
    batch_key: str | None
    batch_values: list[str] | None
    steps: "dict[str, _Step]"
    step_history: list[dict[str, str | tuple | dict]]
    _loaded_step_history: list[dict[str, str | tuple | dict]] | None = None
    _replaying: str | None = None  # "step i/N (name)" while apply_step_history runs it
    # the sclab version of the entry apply_step_history checks or runs, if recorded
    _replay_version: str | None = None
    # replaces history_to_code in generate_code, e.g. a Workspace's merge script
    code_generator: Callable[[], str] | None = None
    workflow = None  # the active sclab.workflows.Workflow, see set_workflow
    _slot: str | None = None  # the workflow slot a step runs from (headless, replay)
    _slot_label: str | None = None  # the recorded slot label, while replaying

    events = ["dspr_batch_key_change", *UI_REQUESTS]  # (old, new), see set_batch_key

    def __init__(
        self,
        dataset: DatasetCore,
        *,
        batch_key: str | None = None,
        source: str | None = None,
        max_barcodes: int | None = None,
        source_format: str | None = None,
        workflow=None,
    ):
        if source_format is not None:
            _format_suffix(source_format)  # fail here, not at "Show code"
        self.dataset = dataset
        self.source = source  # path or URL the data was loaded from, for the script
        self.max_barcodes = max_barcodes  # what source was read with, ditto
        self.source_format = source_format  # ditto, if its name does not say
        self.broker = self.dataset.broker
        # a dataset saved by sclab carries its history; summarized, display-only
        self.step_history = _history.loads_uns(self.dataset.adata)
        self._build_widgets()
        self.steps = {}
        self._filter_values: dict[str, dict] = {}  # Keep / Drop slots' edits, by id
        self.add_step_func("filter_rows", self.filter_rows, use_run_button=False)
        self.add_step_func("apply_label", self.apply_label, use_run_button=False)
        for edit in (*_column_edit.EDITS, "drop_embeddings"):
            self.add_step_func(edit, getattr(self, edit), use_run_button=False)

        super().__init__(self.broker)
        self._connect_widgets()

        # None: "batch" if there is such a column; "": no batch key
        if "batch" in self.dataset.adata.obs.columns and batch_key is None:
            batch_key = "batch"
        self.batch_key = self.batch_values = None
        self.set_batch_key(batch_key)

        # before the steps: their panels start with the workflow's defaults
        self.workflow = self._checked_workflow(
            "standard" if workflow is None else workflow
        )
        self._add_registered_steps()
        self._update_code()  # the steps' code generators are known now
        if self.workflow is not None:
            self._layout_steps()
            self._apply_plot(self.workflow.plot)

    def _add_registered_steps(self):
        """Build the registry's steps; ``_registry_steps``: their keys in
        ``steps``, for :meth:`sclab.session.Session.refresh_steps`."""
        own = set(self.steps)
        self.add_steps(get_sclab_methods(load=self.widgets))
        self._registry_steps = set(self.steps) - own

    def _build_widgets(self):
        """The dashboard builds its widgets here, before the steps."""

    def _connect_widgets(self):
        """The dashboard connects its widgets here, once registered with the broker."""

    def _add_step_group(self, group_name: str, group_steps: "dict[str, _Step]"):
        """The dashboard shows ``group_steps`` (by title) in its accordion here."""

    def _update_batch_dropdowns(self, options: dict):
        """The dashboard offers the batch values ``options`` here."""

    def _render_step_history(self):
        """The dashboard renders its history table here."""

    def _update_code(self):
        """The dashboard renders its script here."""

    def _layout_steps(self):
        """The dashboard lists its steps as the active workflow says here."""

    # ---- workflow (see sclab.workflows) -------------------------------------
    def _checked_workflow(self, workflow):
        """``workflow`` loaded (None for None or ""); ``ValueError`` if it has errors."""
        from ...workflows import load

        if workflow is None or workflow == "":
            return None
        workflow = load(workflow)
        built = [
            st.step if isinstance(st, _UnavailableStep) else type(st)
            for st in self.steps.values()
            if getattr(st, "name", None)  # not filter_rows, apply_label
        ]
        steps = [schema.step_schema(s) for s in built]
        # None: the registered ones (no steps built yet); Keep / Drop is built-in
        steps = [*steps, schema.step_schema(schema.FilterRows)] if steps else None
        if errors := workflow.errors(steps):
            lines = [f"slot {e['slot']}, {e['field']}: {e['message']}" for e in errors]
            raise ValueError(
                f"Workflow {workflow.name!r} has errors:\n" + "\n".join(lines)
            )
        return workflow

    def set_workflow(self, workflow):
        """Make ``workflow`` the active one (a :class:`~sclab.workflows.Workflow`,
        a built-in's name, a path, a URL or TOML text; None or "": none).

        Its slot ``defaults`` become the steps' defaults: a param the user has
        not changed takes the new default, the others keep their values. It
        is a guide, not a gate: any step runs with any params, and it is not
        stored with the data (the history records what ran).
        ``ValueError`` if it has errors (see ``Workflow.validate``); then
        nothing changes.
        """
        from .step import Step

        self.workflow = self._checked_workflow(workflow)
        self._filter_values = {}  # by slot id: another workflow's slot may share it
        self._layout_steps()
        for step in self.steps.values():
            if isinstance(step, Step):
                step.refresh()  # the dashboard's panels take the new defaults
        if self.workflow is not None:
            self._apply_plot(self.workflow.plot)

    def condition(self, when: str | None) -> bool:
        """Whether a workflow slot's ``when`` holds: None; "has_batches", a batch
        key with at least 2 values; "has_counts", the counts layer exists."""
        if when == "has_batches":
            return len(self.batch_values or ()) >= 2
        if when == "has_counts":
            return self.dataset.counts_layer in layer_keys(self.dataset.adata)
        return when is None

    def _slots_of(self, name: str) -> list:
        """``(id, slot)`` of the active workflow's slots of the step ``name``."""
        wf = self.workflow
        if wf is None:
            return []
        return [(sid, s) for sid, s in zip(wf.ids(), wf.steps) if s.step == name]

    def _active_slot(self, name: str | None):
        """The workflow slot the step ``name`` runs from: ``_slot`` (headless,
        replay), else its first slot whose ``when`` holds; None if none."""
        slots = self._slots_of(name)
        for sid, slot in slots:
            if sid == self._slot:
                return slot
        if name == "filter_rows":  # Keep / Drop of the selection controls
            return None
        return next((s for _, s in slots if self.condition(s.when)), None)

    def workflow_defaults(self, step) -> dict:
        """The active workflow's defaults for ``step`` (of its active slot)."""
        slot = self._active_slot(step.name)
        return {} if slot is None else slot.defaults

    def _apply_plot(self, plot: dict):
        """Set the plot controls a workflow's ``plot`` table names (the
        dashboard's plotter does; unknown keys are ignored)."""
        from ...workflows import PLOT_KEYS

        for key, value in plot.items():
            if key in PLOT_KEYS:  # one at a time: a bad value does not stop the rest
                self.broker.publish("ctrl_value_change_request", **{key: value})

    def _instantiate(self, step: type | LazyStep):
        """A ``step`` class built for this processor, or an :class:`_UnavailableStep`."""
        if not self.widgets and step.params is None:
            reason = "Notebook only: its panel is built from widgets, not params"
            return _UnavailableStep(step, RuntimeError(reason))
        try:
            return (step.load() if isinstance(step, LazyStep) else step)(self)
        except ImportError as error:  # a missing optional dependency
            return _UnavailableStep(step, error)
        except Exception as error:  # a broken (plugin) step must not stop the dataset
            logger.warning(
                "Step %r could not be built: %s: %s",
                step.description,
                type(error).__name__,
                error,
                exc_info=True,
            )
            reason = RuntimeError(f"{type(error).__name__}: {error}")
            reason.__cause__ = error
            return _UnavailableStep(step, reason)

    def refresh_availability(self):
        """Re-check the packages the steps need, e.g. after installing some:
        rebuilds the :class:`_UnavailableStep` steps, and calls the
        ``refresh_availability()`` of the steps that have one (those that
        checked at construction). Without widgets: the dashboard's panels are
        not rebuilt."""
        for description, step in list(self.steps.items()):
            if isinstance(step, _UnavailableStep):
                step = self.steps[description] = self._instantiate(step.step)
                if hasattr(step, "refresh"):
                    step.refresh()  # as add_steps
            elif hasattr(step, "refresh_availability"):
                step.refresh_availability()

    def add_steps(
        self,
        _steps: _Step
        | type
        | list[_Step | type]
        | dict[str, _Step | type]
        | dict[str, list[_Step | type]],
        step_group_name: str = "Processing",
    ):
        # we make sure _steps is a dictionary of lists of steps
        """
        Add one or more steps to the dataset processor. The steps can be given as a single
        step instance, a type of step to be instantiated, a list of steps, or a dictionary
        of step group names to lists of steps.

        Parameters
        ----------
        _steps: _Step | type | list[_Step | type] | dict[str, _Step | type] | dict[str, list[_Step | type]]
            The steps to add to the dataset processor.
        step_group_name: str, optional
            The name of the step group to add the steps to. If the step group does not exist,
            it will be created. Defaults to "Processing".

        Raises
        ------
        ValueError
            If the step has already been added to the dataset processor.
        """
        from .step import Step

        if not isinstance(_steps, list | dict):
            steps = {step_group_name: [_steps]}

        elif isinstance(_steps, list):
            steps = {step_group_name: _steps}

        elif isinstance(_steps, dict):
            steps = _steps
            for key, value in _steps.items():
                if not isinstance(value, list):
                    steps[key] = [value]

        # if there are uninstantiated steps, we instantiate them
        for step_group_name, steps_list in steps.items():
            for i, step in enumerate(steps_list):
                if isinstance(step, LazyStep):  # a notebook-only step
                    steps_list[i] = self._instantiate(step)
                elif isinstance(step, type):
                    assert issubclass(step, Step), (
                        f"{step} must be a subclass of {Step}"
                    )
                    steps_list[i] = self._instantiate(step)

        steps: dict[str, list[_Step]]
        steps_list: list[_Step]

        # we make sure the steps have not been previously added
        for step_group_name, steps_list in steps.items():
            for step in steps_list:
                assert step.description not in self.steps, (
                    f"Step {step.description} already exists"
                )

        # we add the new steps
        for step_group_name, steps_list in steps.items():
            group_steps_dict = {
                schema.step_title(step): step
                for step in steps_list
                if not getattr(step, "hidden", False)
            }
            if group_steps_dict:
                self._add_step_group(step_group_name, group_steps_dict)

            # we register the new steps
            for step in steps_list:
                self.steps[step.description] = step
                if isinstance(step, Step):
                    step.refresh()  # enable its Run button if its inputs are valid

    def add_step_func(
        self,
        description: str,
        function: callable,
        fixed_params: dict[str, Any] = {},
        variable_controls: "dict[str, DescriptionWidget | ValueWidget]" = {},
        use_run_button: bool = True,
        accordion: "Accordion | None" = None,
    ):
        from .step import BasicProcessorStep

        step = BasicProcessorStep(
            self, description, function, fixed_params, variable_controls, use_run_button
        )
        self.add_step_object(step, accordion)

    def add_step_object(
        self, step: ProcessorStepBase, accordion: "Accordion | None" = None
    ):
        assert step.description not in self.steps, (
            f"Step {step.description} already exists"
        )
        self.steps[step.description] = step

        if accordion is not None:
            self.append_to_accordion(accordion, step.controls, schema.step_title(step))

    def append_to_step_history(
        self,
        step_description: str,
        params: dict,
        status: Literal["success", "failed", "cancelled"] = "success",
        error: str | None = None,
        shape_before: tuple[int, int] | None = None,
    ):
        """Record a step run; see :mod:`sclab.dataset.processor._history`."""
        entry = _history.make_entry(
            step_description,
            params,
            status,
            error,
            shape_before,
            self.dataset.adata.shape,
            _history.step_versions(self.steps.get(step_description)),
        )
        # the workflow slot it ran from, unless the step's first (or only) one;
        # a Keep / Drop slot always (Keep / Drop also runs from the selection)
        step = self.steps.get(step_description)
        keep_drop = step_description == "filter_rows"
        name = "filter_rows" if keep_drop else getattr(step, "name", None)
        slots = [] if keep_drop else self._slots_of(name)
        first = next((sid for sid, _ in slots), None)
        if self._slot is not None and self._slot != first:
            entry["slot"] = self._slot
        # the label of the slot its starting values came from (provenance only)
        slot = self._active_slot(name)
        if self._replaying is not None:  # the recorded one, if any
            label = self._slot_label
        elif slot is not None:
            titled = schema.FilterRows if keep_drop else step
            label = slot.label or schema.step_title(titled)
        else:
            label = None
        if label is not None:
            entry["slot_label"] = label
        self.step_history.append(entry)
        if status == "success":  # before the sync, which tells the UI
            step = self.steps.get(step_description)
            index = len(self.step_history) - 1
            _results.register(self.dataset.adata, step, entry, index, self.steps)
            # the content signature again if the step changed the cells, genes or counts
            _lineage._after_step(
                self.dataset.adata, step, entry, shape_before, self.step_history
            )
        self._sync_step_history()
        if status == "success" and slot is not None:
            self._apply_plot(slot.plot)

    def data_hash(self) -> str:
        """``history_hash`` of the steps that changed the data.

        Steps with ``plot_only = True`` (e.g. Gene Expression) are left out, so
        plotting does not mark the pinned views as made on other data.
        """
        changed = [
            e
            for e in self.step_history
            if not getattr(self.steps.get(e["step"]), "plot_only", False)
            and e["step"] != "load"  # added by a Workspace; the data is the same
        ]
        return _history.history_hash(changed)

    def _sync_step_history(self):
        uns = _history.write_uns(self.dataset.adata, self.step_history)
        uns.pop("workflow", None)  # stored by older versions: never applied, dropped
        self._render_step_history()
        self._update_code()
        self.broker.publish("dset_state_change")

    def generate_code(self, header: bool = True) -> str:
        """Python script reproducing the successful steps of ``step_history``.

        See :func:`sclab.dataset.processor._codegen.history_to_code`.
        """
        if self.code_generator is not None:
            return self.code_generator()
        return _codegen.history_to_code(
            self.step_history,
            steps=self.steps,
            header=header,
            source=self.source,
            counts_layer=self.dataset.counts_layer,
            batch_key=self.batch_key,
            max_barcodes=self.max_barcodes,
            source_format=self.source_format,
        )

    def save_step_history(
        self, path: str | Path, format: Literal["pickle", "json"] | None = None
    ):
        """Save ``step_history`` (every entry, failed ones included) to ``path``.

        ``format`` is ``"json"`` or ``"pickle"``; by default the file extension
        (``.json`` / ``.pickle``) decides. ``ValueError`` for anything else.
        Reload it with :meth:`load_step_history` and :meth:`apply_step_history`.
        For a script that reproduces the analysis, use :meth:`generate_code`.
        """
        path = Path(path)
        if format is None:
            format = path.suffix[1:]

        if format == "pickle":
            import pickle

            with open(path, "wb") as f:
                pickle.dump(self.step_history, f)
        elif format == "json":
            with open(path, "w") as f:
                json.dump(self.step_history, f, indent=4)
        else:
            raise ValueError(f"Unsupported format {format}")

    def load_step_history(self, path: str):
        """Load a history saved by :meth:`save_step_history` for replay.

        The format follows the extension (``.json`` or ``.pickle``; ``ValueError``
        otherwise). Nothing is applied: call :meth:`apply_step_history`. A pickle
        runs code on load: only load files you trust.
        """
        path = Path(path)
        format = path.suffix[1:]

        if format == "pickle":
            import pickle

            with open(path, "rb") as f:
                history: list = pickle.load(f)
        elif format == "json":
            with open(path, "r") as f:
                history: list = json.load(f)
        else:
            raise ValueError(f"Unsupported format {format}")

        self._loaded_step_history = [_history.normalize_entry(e) for e in history]

    def apply_step_history(
        self, on_step: Callable[[int, int, dict], None] | None = None
    ):
        """Replay the successful steps of the loaded history not yet applied.

        ``on_step(i, n, entry)`` (optional) is called before each step that is
        applied, with ``i`` from 0 and ``n`` the number of steps applied.

        Continues where this dashboard left off: the successful steps already
        in ``step_history`` must match the start of the loaded history (step and
        params), else ``AssertionError``; failed and cancelled entries are
        skipped. Before applying any, every step to replay is checked: if one
        cannot run here (not a step of this dashboard, a missing package, see
        ``ProcessorStepBase.unavailable``, summarized params, or a step that
        would substitute params here, see ``ProcessorStepBase.replay_problem``,
        or a file it read is missing or changed, see ``schema.File``),
        ``ValueError`` lists them all and nothing is applied.

        Each step runs with its recorded params, including the ``backend`` it
        ran with (``"native"`` is not replaced by scanpy, nor the reverse;
        entries from before it was recorded ran scanpy, and replay with it
        where installed, see ``ProcessorStepBase.replay_params``).

        The replay stops at the first step that fails: ``RuntimeError`` naming
        its number, name and error (the exception it raised, or the error it
        recorded as ``failed``/``cancelled``), and no later step runs. A step
        also fails if a param it recorded is replayed with another value (e.g.
        an implicit input such as ``batch_key`` resolved differently here); params
        the step no longer accepts, or new defaults it adds, are not a mismatch.
        The steps before it stay applied and are in ``step_history`` (the
        failed one too, as ``failed``): fix the cause and call this again to
        continue from the failed step. A step that ran and recorded a success
        with other params stays applied too (the message says so).
        """
        assert self._loaded_step_history is not None, "No step history loaded"

        current_step_history = _history.succeeded(self.step_history)
        # entries may refer to gene sets this data stores
        new_step_history = _history.expand_history(
            _history.succeeded(self._loaded_step_history),
            _history.read_gene_sets(self.dataset.adata),
        )
        n = len(current_step_history)
        N = len(new_step_history)
        assert N >= n, "Step history mismatch"

        for i, (present_step, incoming_step) in enumerate(
            zip(current_step_history, new_step_history)
        ):
            present_key = self._compared(present_step)
            assert present_key == self._compared(incoming_step), (
                "Step history mismatch"
            )
            logger.info(f"Step {i + 1: 2d}/{N} already applied: {present_key['step']}")

        problems = []
        for i, entry in enumerate(new_step_history[n:], n + 1):
            step = self.steps.get(entry["step"])
            if step is None:
                reason = "not a step of this dashboard"
            elif isinstance(step, _UnavailableStep):
                reason = str(step.error)
            elif _history.is_summarized(entry["params"]):
                reason = "summarized params (from adata.uns) cannot be replayed"
            elif refs := _history.unresolved_gene_sets(entry["params"]):
                reason = (
                    f"gene set {', '.join(map(repr, refs))} is missing from this "
                    "data's adata.uns['sclab']['gene_sets'], or differs from the "
                    "recorded sha (history() and read_step_history give the sets "
                    "in full, by default)"
                )
            elif hasattr(step, "unavailable"):  # not BasicProcessorStep
                params = step.replay_params(entry["params"])
                self._replay_version = (entry.get("versions") or {}).get("sclab")
                try:
                    reason = (
                        step.unavailable(params)
                        or step.replay_problem(params)
                        or step.file_problem(params)
                    )
                finally:
                    self._replay_version = None
            else:
                reason = None
            if reason:
                problems.append(f"step {i} ({entry['step']}): {reason}")
        if problems:
            raise ValueError(
                "Cannot replay the loaded history here, nothing was applied:\n"
                + "\n".join(problems)
            )

        for i, entry in enumerate(new_step_history[n:], n + 1):
            if on_step is not None:
                on_step(i - n - 1, N - n, entry)
            step_description = entry["step"]
            logger.info(f"Applying step {i: 2d}/{N}: {step_description}")
            step = self.steps[step_description]
            n_recorded = len(self.step_history)
            self._replaying = f"step {i}/{N} ({step_description})"
            self._replay_version = (entry.get("versions") or {}).get("sclab")
            self._slot = entry.get("slot")  # recorded again, as slot_label
            self._slot_label = entry.get("slot_label")
            ran = False  # recorded a success: stays applied even if params differ
            params = entry["params"]
            if hasattr(step, "replay_params"):  # not BasicProcessorStep
                params = step.replay_params(params)
            try:
                step.run(**_accepted_params(step.function, params))
            except Exception as e:  # e.g. refused by validate() before running
                cause, reason = e, f"{type(e).__name__}: {e}"
            else:
                cause, reason = None, self._replay_failure(entry, n_recorded)
                ran = len(self.step_history) > n_recorded and (
                    self.step_history[-1]["status"] == "success"
                )
            finally:
                self._replaying = self._slot = self._slot_label = None
                self._replay_version = None
            if reason:
                applied = (
                    f"Steps 1-{i} stay applied (step {i} ran with other params)"
                    if ran
                    else f"Steps 1-{i - 1} stay applied"
                )
                raise RuntimeError(
                    f"Replay stopped at step {i}/{N} ({step_description}): {reason}. "
                    f"{applied} (see step_history); later steps were not run."
                ) from cause

    def _replay_failure(self, entry: dict, n_recorded: int) -> str | None:
        """Why the step just replayed for ``entry`` counts as failed, if it does.

        Steps catch their own errors and record them as ``failed`` entries. The
        recorded params must come back unchanged, ignoring only keys the step
        dropped or added (see :func:`_accepted_params`, ``resolved_params``).
        Its ``_informational_params`` may differ, with a warning.
        """
        if len(self.step_history) == n_recorded:
            return "the step recorded nothing"
        applied = self.step_history[-1]
        if applied["status"] != "success":
            return applied.get("error") or applied["status"]
        want = self._compared(entry)["params"]
        got = _mask_ids(want, self._compared(applied)["params"])
        if differ := sorted(k for k in got.keys() & want.keys() if got[k] != want[k]):
            return f"replayed with other params than recorded ({', '.join(differ)})"
        was, now = entry["params"], applied["params"]
        if changed := [
            f"{k} {now[k]}, recorded {was[k]}"
            for k in self._informational(entry)
            if k in was and k in now and now[k] != was[k]
        ]:
            message = f"{entry['step']}: {'; '.join(changed)}"
            logger.warning(message)
            warnings.warn(f"Replay {message}; replay continued", UserWarning)
        return None

    def _informational(self, entry: dict) -> tuple[str, ...]:
        """The params ``entry``'s step records about the data it ran on (match
        counts): a replay does not compare them."""
        return getattr(self.steps.get(entry["step"]), "_informational_params", ())

    def _compared(self, entry: dict) -> dict:
        """``entry_key`` without the params a replay does not compare."""
        key = _history.entry_key(entry)
        for k in self._informational(entry):
            key["params"].pop(k, None)
        return key

    def print_step_history(self, with_hash: bool = False):
        for i, step in enumerate(self.step_history):
            desc = step["step"]
            params = _history.format_params(step["params"])
            if with_hash:
                history_hash = self._get_step_history_hash(self.step_history[: i + 1])
                history_hash = history_hash[:8] + " ..."
            else:
                history_hash = ""
            print(f"({i + 1: 3d}) {history_hash} {desc}({params})")

    def _get_step_history_hash(self, history: list[dict]):
        return _history.history_hash(history)

    @property
    def step_history_hash(self):
        """Hash of the successful steps (step and params) of ``step_history``."""
        return self._get_step_history_hash(self.step_history)

    def selection_count(
        self,
        filters: dict | None = None,
        shape: dict | None = None,
        mask: str | dict | None = None,
        drop: bool = False,
        **negated,
    ) -> dict:
        """See :meth:`sclab.session.Session.selection_count`."""
        from ..._io import LOAD_FIRST, _lazy_store

        adata = self.dataset.adata
        try:
            found = selection_mask(adata, filters, shape, mask, **negated)
            selected = int(found.sum())
        except (KeyError, ValueError) as e:  # ValueError: MaskLengthError, a bad op
            return {"selected": 0, "kept": adata.n_obs, "reason": str(e.args[0])}
        kept = adata.n_obs - selected if drop else selected
        reason = LOAD_FIRST if _lazy_store(adata) is not None else None
        reason = reason or ("No cells left" if kept == 0 else None)
        return {"selected": selected, "kept": kept, "reason": reason}

    def _filter_slot(self, slot: str | int | None):
        """``(id, slot)`` of the active workflow's Keep / Drop slot ``slot`` (an
        id or index; None: the first); ``ValueError`` if it is not one."""
        slots = dict(self._slots_of("filter_rows"))
        if not slots:
            raise ValueError("No workflow slot of 'filter_rows' (Keep / Drop)")
        wf = self.workflow
        sid = next(iter(slots)) if slot is None else wf.ids()[wf.index(slot)]
        if sid not in slots:
            raise ValueError(f"Slot {sid!r} is not a slot of 'filter_rows'")
        return sid, slots[sid]

    def filter_slot_state(
        self, slot: str | int | None = None, params: dict | None = None
    ) -> dict:
        """The panel of a workflow's Keep / Drop slot (a ``filter_rows`` slot;
        ``slot``: its id or index, None: the first) as plain data, with
        ``params`` (``filters``, ``shape``, ``not``, ``drop``) over the values edited
        (``_filter_values``: the dashboard's controls, ``Session``'s
        ``panel_state`` and ``run``), over the slot's defaults.

        Returns ``Step.panel_state``'s keys (``params``: ``{name: {"value",
        "visible", "enabled"}}``; ``reason``; the others empty) and ``id``,
        ``label`` (the slot's, else "Keep / Drop"), ``run_label`` ("Keep", or
        "Drop" with ``drop``), ``selected`` (the cells the selection picks in
        the current data), ``kept`` (the cells a run leaves), ``n_obs``,
        ``count`` ("1,234 of 5,678 cells": ``selected`` of ``n_obs``) and
        ``columns``: a control per filtered column (see :meth:`_filter_controls`).
        ``reason``: "Column 'x' not found: run the earlier steps first" (for an
        obsm filter key: "Embedding 'X_umap' not found: ..."), else
        as :meth:`selection_count`'s, None if it can run.
        """
        sid, found = self._filter_slot(slot)
        names = [p.name for p in schema.FilterRows.params]
        given = {**found.defaults, **self._filter_values.get(sid, {}), **(params or {})}
        values = {"filters": None, "shape": None, "not": None, "drop": False}
        values.update({k: v for k, v in given.items() if k in names})
        counted = self.selection_count(**values)
        obs = self.dataset.adata.obs
        filters = values["filters"] or ()
        if missing := [
            c for c in filters if not c.startswith("obsm:") and c not in obs
        ]:  # an obsm key's reason is selection_count's
            counted["reason"] = (
                f"Column {missing[0]!r} not found: run the earlier steps first"
            )
        n_obs = self.dataset.adata.n_obs
        return {
            "params": {
                k: {"value": values[k], "visible": True, "enabled": True}
                for k in names
            },
            "unavailable": None,
            "needs": [],
            "reason": counted["reason"],
            "warning": None,
            "error": None,
            "tool": None,
            "running": False,
            "actions": {},
            "id": sid,
            "label": found.label or schema.step_title(schema.FilterRows),
            "run_label": "Drop" if values["drop"] else "Keep",
            "selected": counted["selected"],
            "kept": counted["kept"],
            "n_obs": n_obs,
            "count": f"{counted['selected']:,} of {n_obs:,} cells",
            "columns": self._filter_controls(
                values["filters"], found.defaults.get("filters") or {}
            ),
        }

    def _filter_controls(self, filters: dict | None, defaults: dict) -> list[dict]:
        """A control per column of ``filters`` (in order), to edit its values:
        ``{"column", "op"`` (isin, not_in, between, ge, le, isna or notna),
        ``"value"`` (the
        current one: a list, ``[lo, hi]``, a bound, or True for isna / notna,
        which have nothing to edit and no other keys), ``"default"`` (the
        slot's, None if it has none)``}`` plus, for an isin that also selects
        missing values, ``"na": True`` (else absent), for isin / not_in,
        ``"options"``: the column's categories ([True, False] for a bool
        column; its sorted unique values if at most 100; else None), and for
        between / ge / le, ``"min"`` and ``"max"``: the column's (None if it
        is not numeric or has no values). An obsm filter key
        (``"obsm:X_umap:0"``) is a column too: its min and max are the
        embedding's on that dim. Without the column (yet): options,
        min and max None. A UI sends the edit back as ``filters``:
        ``{column: {op: value}}`` (with ``"na": True`` if the control has it)
        with the other columns as they are."""
        from pandas.api.types import is_bool_dtype, is_numeric_dtype

        adata = self.dataset.adata
        out = []
        for column, f in (filters or {}).items():
            # the one selection_mask applies, if several
            ops = ("between", "isin", "not_in", "ge", "le", "isna", "notna")
            if (op := next((o for o in ops if o in f), None)) is None:
                continue  # a run says why
            control = {
                "column": column,
                "op": op,
                "value": f[op],
                "default": (defaults.get(column) or {}).get(op),
            }
            if op == "isin" and f.get("na") is True:
                control["na"] = True
            if op in ("isna", "notna"):
                out.append(control)
                continue
            try:
                series = filter_values(adata, column)
            except KeyError:
                series = None
            if op in ("isin", "not_in") and column.startswith("obsm:"):
                series = None  # not for an embedding: a run says why
            if op in ("isin", "not_in"):
                if series is None:
                    options = None
                elif isinstance(series.dtype, pd.CategoricalDtype):
                    options = series.cat.categories.tolist()
                elif is_bool_dtype(series):
                    options = [True, False]
                else:
                    unique = series.dropna().unique()
                    few = len(unique) <= 100
                    options = sorted(pd.Series(unique).tolist()) if few else None
                control["options"] = options
            else:
                numeric = series is not None and is_numeric_dtype(series)
                numeric = numeric and not is_bool_dtype(series) and series.notna().any()
                lo, hi = (series.min(), series.max()) if numeric else (None, None)
                control["min"] = None if lo is None else np.asarray(lo).item()
                control["max"] = None if hi is None else np.asarray(hi).item()
            out.append(control)
        return out

    def run_filter_slot(
        self, slot: str | int | None = None, params: dict | None = None
    ) -> None:
        """Keep (or Drop) from a workflow's Keep / Drop slot (see
        :meth:`filter_slot_state`). Its ``filter_rows`` entry records the
        params the selection controls' Keep / Drop does (``filters``,
        ``shape`` and ``not`` if any, ``n``, ``drop`` if true), with the slot's id and
        label. ``ValueError(reason)`` before changing or recording anything."""
        state = self.filter_slot_state(slot, params)
        if state["reason"]:
            raise ValueError(state["reason"])
        values = {k: s["value"] for k, s in state["params"].items()}
        params = {k: values[k] for k in ("filters", "shape", "not") if values[k]}
        params["n"] = state["selected"]
        if values["drop"]:
            params["drop"] = True
        self._slot = state["id"]
        try:
            self.steps["filter_rows"].run(**params)
        finally:
            self._slot = None

    def _recorded_selection(self, filters, shape, mask, n, **negated) -> pd.Index:
        selected = self._recorded_selection_mask(filters, shape, mask, n, **negated)
        return self.dataset.adata.obs_names[selected]

    def _recorded_selection_mask(
        self, filters, shape, mask, n, **negated
    ) -> np.ndarray:
        """The cells a recorded selection picks, as a bool array; a replay
        stores its shape and mask under their ids, for the code export, and
        warns if it matches other than ``n`` cells."""
        adata = self.dataset.adata
        part = {"shape": shape, "mask": mask, **negated}
        while isinstance(part, dict):  # the selection, then those in its "not"
            self._restore_selection(part.get("shape"), part.get("mask"))
            part = part.get("not")
        selected = selection_mask(adata, filters, shape, mask, **negated)
        if n is not None and selected.sum() != n:
            message = f"Selection matched {selected.sum()} cells, recorded {n}"
            logger.warning(message)
            where = f"Replay {self._replaying}: " if self._replaying else ""
            continued = "replay continued" if self._replaying else "continued"
            warnings.warn(
                f"{where}{message}; {continued} with the cells matched here",
                UserWarning,
            )
        return selected

    def _restore_selection(self, shape, mask):
        """Store a recorded shape and mask under their ids (replay: for the code)."""
        adata = self.dataset.adata
        if shape and "id" in shape and shape["id"] not in stored_selections(adata):
            store_selection(adata, shape, shape["id"])
        if isinstance(mask, dict) and mask["n_obs"] == adata.n_obs:
            stored = stored_selections(adata).get(mask["id"])
            bits = unpack_mask(mask)
            if stored is None or not np.array_equal(stored["mask"], bits):
                store_selection(adata, {"type": "mask", "mask": bits}, mask["id"])

    def filter_rows(
        self,
        index: pd.Index | list | None = None,
        filters: dict | None = None,
        shape: dict | None = None,
        mask: str | dict | None = None,
        n: int | None = None,
        drop: bool = False,
        **negated,
    ):
        """Keep (or drop) the selected cells; see :mod:`._selection_code`.

        ``index`` (pre-0.5 entries) lists the obs names to keep.
        """
        if index is None:
            selected = self._recorded_selection(filters, shape, mask, n, **negated)
            obs_names = self.dataset.adata.obs_names
            index = obs_names[~obs_names.isin(selected)] if drop else selected
        if len(index) == 0:  # not an empty dataset
            raise ValueError("No cells left")
        self.dataset.filter_rows(pd.Index(index))

    def apply_label(
        self,
        index: pd.Index | list | None = None,
        column: str = "",
        label: str = "",
        filters: dict | None = None,
        shape: dict | None = None,
        mask: str | dict | None = None,
        n: int | None = None,
        **negated,
    ):
        """Label the selected cells; see :mod:`._selection_code`.

        ``index`` (pre-0.5 entries) lists the obs names to label.
        """
        if index is None:
            index = self._recorded_selection(filters, shape, mask, n, **negated)
        self.dataset.apply_label(pd.Index(index), column, label)

    def drop_columns(self, axis: str, columns: list[str]):
        """Drop ``columns`` of ``adata.obs`` or ``adata.var`` (``axis``)."""
        self._edit_columns("drop_columns", axis, columns=columns)

    def add_column(
        self,
        axis: str,
        column: str,
        dtype: str,
        value=None,
        categories: list[str] | None = None,
        ordered: bool = False,
    ):
        """Add ``column`` to ``adata.obs`` or ``adata.var`` (``axis``), ``value``
        in every row (None: NA) as ``dtype``: "category", "bool" (``boolean``),
        "int" (``Int64``), "float" or "string". ``categories`` and ``ordered``
        are for "category" only; categories default to ``[value]`` (``[]`` for
        None).
        """
        self._edit_columns(
            "add_column",
            axis,
            column=column,
            dtype=dtype,
            value=value,
            categories=categories,
            ordered=ordered,
        )

    def set_categories(
        self,
        axis: str,
        column: str,
        categories: list[str],
        ordered: bool,
        rename: dict[str, str] | None = None,
    ):
        """Rename (``rename``: old to new, no merging), then set the categories
        of the categorical ``column`` to ``categories``, in order: new names are
        added, the ones left out removed (their cells become NA).
        """
        self._edit_columns(
            "set_categories",
            axis,
            column=column,
            categories=categories,
            ordered=ordered,
            rename=rename,
        )

    def to_categorical(self, axis: str, column: str):
        """Make the numeric ``column`` (int, nullable Int or float; not bool),
        such as integer cluster ids, an unordered categorical of its values as
        text, in numeric order ("9" before "10"); whole numbers without
        decimals, NA stays NA. Replaces the column, in its position.
        """
        self._edit_columns("to_categorical", axis, column=column)

    def drop_embeddings(self, keys: list[str]):
        """Delete ``adata.obsm[key]`` for each of ``keys``.

        ``ValueError`` if a key is not in ``obsm``, before deleting any. The
        steps that used them stay in the history; :meth:`embedding_dependants`
        lists them, e.g. for a warning before.
        """
        self._check_embeddings(keys)
        for key in dict.fromkeys(keys):
            del self.dataset.adata.obsm[key]
        self.dataset.update_data_dict()

    def _check_embeddings(self, keys: list[str]):
        """Raise the ``ValueError`` :meth:`drop_embeddings` would raise."""
        if isinstance(keys, str):
            raise ValueError(f"keys must be a list of obsm keys, not {keys!r}")
        if unknown := [k for k in keys if k not in self.dataset.adata.obsm]:
            raise ValueError(f"unknown embeddings: {unknown}")

    def embedding_dependants(self, key: str) -> list[str]:
        """The labels of the steps built on ``adata.obsm[key]``, in run order,
        to warn about before :meth:`drop_embeddings` (it never blocks).

        From the successful history entries: a step whose declared inputs
        (``Step.inputs``) read ``obsm[key]`` or what such a step wrote
        (``Step.outputs``), e.g. ``X_pca`` -> Neighbors -> UMAP, Cluster. A
        later run that rewrites that data from other inputs ends the chain
        there (a re-run of the step that made ``key``: the chain starts
        again). Then, for data made outside the history (e.g. by scanpy),
        ``adata.uns`` entries whose ``params`` have ``use_rep == key`` (a
        neighbor graph) or a ``neighbors_key`` of such an entry, labelled by
        their uns key.

        Not detected: steps that declare no inputs (e.g. plugins' without an
        ``inputs`` hook, plain ``add_step_func`` steps) or are not installed;
        scanpy results of the default graph (``uns["neighbors"]``), whose uns
        params do not name it; anything that only read the embedding without
        a history entry or uns params (e.g. a notebook's own code).
        """
        adata = self.dataset.adata
        runs = []  # (label, reads, writes) of each successful entry
        for entry in _history.succeeded(self.step_history):
            st = self.steps.get(entry["step"])
            st = st.step if isinstance(st, _UnavailableStep) else st
            label = schema.step_title(st) if st is not None else entry["step"]
            reads, writes = (
                _declared_keys(st, hook, entry.get("params") or {}, adata)
                for hook in ("inputs", "outputs")
            )
            runs.append((label, reads, writes))
        recorded = set().union(*(writes for *_, writes in runs))

        def uns_params(name) -> dict:
            value = adata.uns[name]
            params = value.get("params") if isinstance(value, dict) else None
            return params if isinstance(params, dict) else {}

        unrecorded = [n for n in adata.uns if ("uns", n) not in recorded]
        graphs = [n for n in unrecorded if uns_params(n).get("use_rep") == key]
        users = [n for n in unrecorded if uns_params(n).get("neighbors_key") in graphs]
        labels = [*graphs, *users]
        tainted = {("obsm", key), *(("uns", n) for n in labels)}
        for n in graphs:  # scanpy names a graph's obsp keys in its uns entry
            for slot in ("connectivities", "distances"):
                tainted.add(("obsp", adata.uns[n].get(f"{slot}_key") or slot))

        start = ("obsm", key)
        for label, reads, writes in runs:
            if reads & tainted:
                labels.append(label)
                tainted |= writes
            elif start in writes:  # remade from other data: what came before is gone
                labels, tainted = [], {start}
            else:
                tainted -= writes
        return list(dict.fromkeys(labels))

    def _edit_columns(self, edit: str, axis: str, *, check: bool = False, **params):
        """Make the column edit ``edit`` (see :mod:`._column_edit`); with
        ``check``, only raise the ``ValueError`` it would raise."""
        if axis not in _column_edit.AXES:
            raise ValueError(f"axis must be 'obs' or 'var', not {axis!r}")
        df = self.dataset._metadata if axis == "obs" else self.dataset.adata.var
        targets = [*params.get("columns", ()), params.get("column")]
        blocked = axis == "obs" and edit != "add_column" and self.batch_key
        if blocked and self.batch_key in targets:
            raise ValueError(
                f"{self.batch_key!r} is the batch key: clear the batch key first"
            )
        new = _column_edit.EDITS[edit](df.iloc[:1] if check else df, **params)
        if check:
            return
        df.drop(columns=[c for c, v in new.items() if v is None], inplace=True)
        for column, values in new.items():
            if values is not None:
                df[column] = values
        if axis == "obs":
            self.broker.publish("dset_metadata_change", self.dataset.metadata)
        else:
            self.broker.publish("dset_var_dataframe_change", self.dataset.adata.var)

    def set_batch_key(self, batch_key: str | None):
        """Set ``batch_key`` (None or "": none); steps update their defaults.

        Controls made only with a batch key (e.g. Neighbors' "Group by batch")
        appear when the dashboard is built with one.
        """
        old, self.batch_key = self.batch_key, batch_key or None
        self.batch_values = None
        if self.batch_key:
            column = self.dataset.adata.obs[self.batch_key]
            self.batch_values = column.sort_values().astype(str).unique().tolist()
        self._update_batch_dropdowns(
            {"": None, **{v: v for v in self.batch_values or ()}}
        )
        if self.batch_key != old:
            self.broker.publish("dspr_batch_key_change", old, self.batch_key)
