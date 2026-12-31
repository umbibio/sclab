"""Headless sessions: run sclab's steps on an AnnData without the dashboard.

A :class:`Session` holds the same dataset, steps, history and generated code
as :class:`~sclab.SCLabDashboard`, without widgets: ``import sclab.session``
loads no widget or plotting library. Only the steps declaring ``params`` (see
:mod:`sclab.dataset.processor.schema`) run here; the others are listed as
unavailable, with the reason.

>>> from sclab.session import Session
>>> s = Session(adata)
>>> [st["description"] for st in s.steps() if st["available"]]
['QC', 'Preprocess', 'PCA', ...]
>>> s.panel_state("QC", {"min_genes": 10})["reason"]
>>> s.estimate("QC")["memory_bytes"]  # rough peak extra memory of a run
>>> s.run("QC", {"min_genes": 10})
{'step': 'QC', 'params': {...}, 'status': 'success', ...}
>>> print(s.to_code())
"""

import importlib
import logging
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
import pandas as pd
from anndata import AnnData

from .dataset._dataset import DatasetCore
from .dataset.processor import _column_edit, _history, _results, viewers
from .dataset.processor._core import ProcessorCore, _UnavailableStep
from .dataset.processor._selection_code import (
    _mask_lines,
    selection_mask,
    store_selection,
)
from .dataset.processor.schema import FilterRows, step_schema
from .dataset.processor.step import BasicProcessorStep
from .utils import layer_keys

logger = logging.getLogger(__name__)

_STORED = object()  # Session's counts_layer default: the stored one, else "counts"

if TYPE_CHECKING:
    from .workflows import Workflow

__all__ = ["Session", "read_results", "read_step_history"]


def read_step_history(adata: AnnData, *, full_gene_sets: bool = True) -> list[dict]:
    """The step history sclab saved in ``adata.uns``, one dict per step run.

    See :mod:`sclab.dataset.processor._history` for the entries' fields. Long
    lists (e.g. the cells of a selection) are summarized there.

    Gene sets are given in full, from ``adata.uns["sclab"]["gene_sets"]``, so
    the history replays on other data; ``full_gene_sets=False`` gives the
    stored references (:func:`sclab.history_hash` is of the full form).
    """
    return _history.loads_uns(adata, full_gene_sets=full_gene_sets)


def read_results(adata: AnnData) -> list[dict]:
    """The results sclab's steps produced in ``adata``, one dict per result.

    Each record says where a step put its data (nothing is moved)::

        {"id": "obsm:X_2Dumap", "step": "UMAP", "kind": "embedding",
         "location": {"obsm": "X_2Dumap"}, "title": "UMAP (2D)",
         "history": 5, "created": "2026-12-02T10:15:42+01:00"}

    ``kind`` is one of ``"table"``, ``"obs_columns"``, ``"var_columns"``,
    ``"embedding"``, ``"graph"``; ``history`` is the index of the
    :func:`read_step_history` entry that made it. Results whose data was
    removed are left out. For data saved before sclab recorded results, they
    are reconstructed from the step history (not written to ``adata``). See
    :mod:`sclab.dataset.processor._results`.
    """
    return _results.read(adata)


def _declared(st, hook: str, params: dict | None, adata: AnnData) -> list[dict]:
    """``st.outputs`` or ``st.inputs`` (``hook``) on the resolved ``params``:
    [] (unknown) if they could not be resolved or the hook raises (logged)."""
    if params is None:
        return []
    try:
        return list(getattr(st, hook)(params, adata) or ())
    except Exception:  # e.g. a plugin's on params not chosen yet
        logger.warning("%s() of %r failed", hook, st.name, exc_info=True)
        return []


class Session:
    """sclab's processing steps on ``adata``, without widgets.

    Parameters
    ----------
    adata : AnnData
        The data; modified in place unless ``copy``. It may be read with
        ``sclab.io.read_adata(..., lazy=True)``, X not loaded yet (not with
        ``copy``): see :meth:`load_x` and :attr:`bytes_to_load`.
    counts_layer : str or None
        The raw counts layer: if given or stored and present, used as is
        (also a float layer, e.g. from CellBender or SoupX), with a warning
        if it does not look like raw counts (also the ``warning`` of the
        panels whose layer it is: ``dataset.counts_warning``); the default
        one only if it holds raw counts (if missing, made or found as
        :func:`sclab.dataset.ensure_x_and_counts` says; else none until set).
        None: no raw counts, even if X holds integers or a "counts" layer
        exists (steps that need them say so; ``dataset.set_counts_layer``
        sets one later). Default: the one stored by sclab in ``adata.uns``,
        else "counts" (as the dashboard).
    batch_key : str or None
        The obs column of batches. None: the stored one, else "batch" if
        there is such a column; "": none.
    copy : bool
        Work on a copy of ``adata``. Default is False.
    source, max_barcodes, source_format :
        Where the data was read from, and how (for :meth:`to_code`).
        ``source_format``: ``read_adata``'s ``format``, e.g. "zarr" for a
        store without a suffix; the script's load line has ``format=`` only if
        the name does not already say so. ``ValueError`` if not one
        ``read_adata`` accepts.
    workflow : Workflow, str, Path or None
        The active workflow (see :mod:`sclab.workflows` and
        :meth:`set_workflow`): a built-in's name (e.g. "standard"), a path,
        a URL or TOML text. None: the built-in Standard; "": none, for this
        session. A guide, not a gate: any step runs with any params, and the
        workflow is not stored in ``adata`` (the history records what ran).

    Steps are named by their ``description`` (as in the history), or
    ``name``. Steps run synchronously, background ones included. A step
    the workflow lists more than once runs from one of its slots with
    ``slot=<slot id>`` (:meth:`run`, :meth:`panel_state`): each slot keeps
    its own values, and the history records the slot id unless it is the
    step's first slot. Entries also record the label of the slot a run's
    starting values came from (``slot_label``); provenance only.
    """

    def __init__(
        self,
        adata: AnnData,
        *,
        counts_layer: str | None = _STORED,
        batch_key: str | None = None,
        copy: bool = False,
        source: str | None = None,
        max_barcodes: int | None = None,
        source_format: str | None = None,
        workflow: "Workflow | str | Path | None" = None,
    ):
        # as SCLabDashboard: the arguments, else the stored settings, else defaults
        stored = dict(adata.uns.get(_history.UNS_KEY, {}).get("settings", {}))
        # given or stored: used as is (warns if not raw counts); else the guess
        trust = counts_layer is not _STORED
        if not trust:
            counts_layer = stored.get("counts_layer")
            trust = counts_layer in layer_keys(adata)
            if not trust:
                counts_layer = "counts"
        stored_key = stored.get("batch_key")
        if batch_key is None and (stored_key == "" or stored_key in adata.obs):
            batch_key = stored_key
        self.dataset = DatasetCore(
            adata, counts_layer=counts_layer, copy=copy, trust_counts_layer=trust
        )
        self.processor = ProcessorCore(
            self.dataset,
            batch_key=batch_key,
            source=source,
            max_barcodes=max_barcodes,
            source_format=source_format,
            workflow=workflow,
        )
        self._slot_values: dict[str, tuple[dict, dict]] = {}  # see _in_slot

    @property
    def adata(self) -> AnnData:
        return self.dataset.adata

    @property
    def broker(self):
        return self.dataset.broker

    @property
    def workflow(self) -> "Workflow | None":
        """The active workflow (see :meth:`set_workflow`), or None."""
        return self.processor.workflow

    def set_workflow(self, workflow: "Workflow | str | Path | None") -> None:
        """Make ``workflow`` the active one (as the ``workflow`` argument; None
        or "": none). Its slot defaults become the steps' defaults: params
        not set by :meth:`run` or :meth:`panel_state` take them, the others
        keep their values. Not stored in ``adata``.
        ``ValueError`` if it has errors (see ``Workflow.validate``)."""
        self.processor.set_workflow(workflow)

    def workflows(self) -> list[dict]:
        """The workflows a picker lists (``sclab.workflows.builtin()``:
        sclab's, then the plugins' registered ones), each its
        ``Workflow.to_dict()`` plus ``key`` (for :meth:`set_workflow`) and
        ``plugin`` (the registering package; None for sclab's own)."""
        from .workflows import builtin

        return [
            {"key": key, "plugin": wf.plugin, **wf.to_dict()}
            for key, wf in builtin().items()
        ]

    def plot_presets(self) -> list[dict]:
        """The plot presets plugins registered (:mod:`sclab.plot_presets`)
        that apply to the data now (their ``when`` holds): each ``name``,
        ``label``, ``plot`` (plot controls, as a workflow slot's ``plot``),
        ``when`` and ``plugin``. A UI applies ``plot`` as it does a run's."""
        from .plot_presets import applicable

        return applicable(self.adata, self.processor.condition)

    @contextmanager
    def _in_slot(self, st, slot: str | int | None):
        """``st`` as the workflow's ``slot``: its defaults, and its own values
        unless it is the step's first slot (that one uses the step's)."""
        if slot is None:
            yield
            return
        wf = self.workflow
        if wf is None:
            raise ValueError("No workflow: set one to run a step from a slot")
        sid = wf.ids()[wf.index(slot)]
        slots = [i for i, _ in self.processor._slots_of(st.name)]
        if sid not in slots:
            raise ValueError(f"Slot {sid!r} is not a slot of {st.description!r}")
        first = sid == slots[0]
        own = st.values, st.__dict__.get("_schema_memory", {})
        if not first:
            st.values, st._schema_memory = self._slot_values.get(sid, ({}, {}))
        self.processor._slot = sid
        try:
            yield
        finally:
            self.processor._slot = None
            if not first:
                self._slot_values[sid] = st.values, st._schema_memory
                st.values, st._schema_memory = own

    def _step(self, step: str, available: bool = True):
        steps = self.processor.steps
        found = steps.get(step) or next(
            (st for st in steps.values() if getattr(st, "name", None) == step), None
        )
        if found is None:
            raise KeyError(f"No step {step!r}; see Session.steps()")
        if available and isinstance(found, _UnavailableStep):
            raise RuntimeError(f"Step {step!r} is not available: {found.error}")
        return found

    def steps(self) -> list[dict]:
        """The steps a UI lists: each its ``step_schema`` (see
        :func:`~sclab.dataset.processor.schema.step_schema`) plus
        ``available``, ``unavailable`` (why not, or None) and ``needs`` (the
        pip/micropip distributions to install for it, else []; empty too when
        the step cannot run here for another reason). Hidden steps (shown
        inside another step's panel) are left out.

        With a workflow, the steps it lists come first, in its order, and each
        step has ``slots``: its slots in the workflow (``id``, ``index``,
        ``label``, ``when``, ``active``: whether ``when`` holds, and
        ``defaults``); [] for the steps it does not list."""
        ids = self.workflow.ids() if self.workflow else []
        out = []
        for st in self.processor.steps.values():
            missing = isinstance(st, _UnavailableStep)
            if isinstance(st, BasicProcessorStep):  # filter_rows, apply_label, edits
                if st.description != "filter_rows" or not self.processor._slots_of(
                    "filter_rows"
                ):
                    continue  # Keep / Drop: listed only as a workflow's slot
                schema = step_schema(FilterRows)
            else:
                schema = step_schema(st.step if missing else type(st))
            if schema["hidden"]:
                continue
            reason = (str(st.error) or repr(st.error)) if missing else None
            needs = st.needs if missing else []
            slots = [
                {
                    "id": sid,
                    "index": ids.index(sid),
                    "label": slot.label or schema["label"],
                    "when": slot.when,
                    "active": self.processor.condition(slot.when),
                    "defaults": dict(slot.defaults),
                }
                for sid, slot in self.processor._slots_of(schema["name"])
            ]
            out.append(
                {
                    **schema,
                    "available": not missing,
                    "unavailable": reason,
                    "needs": needs,
                    "slots": slots,
                }
            )
        # sorted is stable: the steps the workflow does not list keep their order
        return sorted(out, key=lambda s: s["slots"][0]["index"] if s["slots"] else 1e9)

    @property
    def bytes_to_load(self) -> int | None:
        """The memory X and the layers not loaded yet will take, in bytes: the
        data was read with ``sclab.io.read_adata(..., lazy=True)``. From the
        store's metadata (shapes, dtypes, nnz): their decoded size, with the
        ``indices`` and ``indptr`` of sparse matrices at the int32 (int64 if
        needed) they are cast to on reading, so it can exceed the stored
        size. The ``progress`` total of :meth:`load_x` is the decoded stored
        bytes actually read, which can be smaller. None once they are loaded
        (or if the data was not read lazily)."""
        from ._io import _lazy_store, _memory_bytes, _x_and_layers

        store = _lazy_store(self.adata)
        if store is None:
            return None
        loaded = {f"layers/{k}" for k in self.adata.layers if k is not None}
        return _memory_bytes(store, _x_and_layers(store).keys() - loaded)

    def load_x(
        self,
        progress: Callable[[int, int], None] | None = None,
        layers: list[str] | None = None,
    ) -> None:
        """Load X and the layers of data read with ``read_adata(..., lazy=True)``.

        Until then, the steps that read X or the layers (or change the cells
        or genes) have the reason "Load the data into memory first"; the
        others (e.g. Neighbors, UMAP, Cluster, Gene Expression from the
        store's gene-major copies, which a ``.zarr`` written by
        :func:`sclab.io.write_web_zarr` has and an ``.h5ad`` has not) run.
        Afterwards the session is as one made from an eagerly read AnnData:
        the counts layer is made from X if the data has none and X looks like
        raw counts. An ``.h5ad`` file is closed once loaded.

        Parameters
        ----------
        progress : callable, optional
            ``progress(bytes_read, bytes_total)``, as in
            :func:`sclab.io.load_x` (``bytes_total`` is the stored bytes read, not
            :attr:`bytes_to_load`); raise from it to cancel (the data is then
            unchanged, and ``load_x`` can be called again).
        layers : list of str, optional
            Load only these layers, ``"X"`` among them for X, as in
            :func:`sclab.io.load_x`; without ``"X"`` the data stays lazy.
            Ignored if nothing is left to load.

        Raises
        ------
        ValueError
            Without ``layers``, if X is loaded already or the data was not read
            lazily; with it, if the store has no layer of a listed name.

        Examples
        --------
        >>> adata = sclab.io.read_adata(url, lazy=True)
        >>> s = Session(adata)
        >>> s.panel_state("PCA")["reason"]
        'Load the data into memory first'
        >>> s.bytes_to_load  # memory, e.g. for "Load into memory · 1.2 GB"
        >>> s.load_x(progress=lambda done, total: print(f"{done}/{total}"))
        """
        from ._io import _lazy_store
        from .io import load_x

        if layers is not None and _lazy_store(self.adata) is None:
            return
        load_x(self.adata, progress, layers)
        self.dataset.load_adata(self.adata, copy=False)  # the counts layer

    def refresh(self) -> None:
        """Re-check which steps are available, after installing packages (e.g.
        with micropip): steps that were unavailable are rebuilt, and Doublet
        Detection re-lists its methods. The data and history are kept."""
        importlib.invalidate_caches()  # so find_spec sees the new packages
        self.processor.refresh_availability()

    def refresh_steps(self) -> None:
        """Rebuild the steps from the registry, after it changed (e.g. a plugin
        reload: :func:`~sclab.methods.unregister_step`,
        :func:`~sclab.methods.register_step`).

        Every registered step is built anew, so its panel values are back to
        the defaults; removed steps are gone, and the old instances are
        unsubscribed from the :attr:`broker`. The data, history, batch key,
        active workflow and Keep / Drop edits are kept. History entries of a
        removed step stay: :meth:`replay` refuses them ("not a step of this
        dashboard") and :meth:`to_code` has no code for them.
        """
        from .dataset.processor.step import Step

        processor = self.processor
        for description in processor._registry_steps:
            processor.steps.pop(description, None)
        for client in list(self.broker.clients):
            # also one whose constructor raised after it was registered
            if isinstance(client, Step) and client not in processor.steps.values():
                self.broker.unregister_client(client)
        self._slot_values = {}
        processor._add_registered_steps()

    def panel_state(
        self, step: str, params: dict | None = None, *, slot: str | None = None
    ) -> dict:
        """The step's panel as plain data (see ``Step.panel_state``), with
        ``params`` (by name; the others keep their values) set as its values.
        ``slot``: the workflow slot (id) whose panel it is.

        Also ``"outputs"`` and ``"inputs"``: where a run with these values
        would write and read (``Step.outputs`` and ``Step.inputs`` on the
        params it would record; the step's result records and its other
        writes such as ``{"location": {"X": "X"}}``, and its inputs, each
        ``{"location": {slot: key or [keys]}, ...}``). ``[]``: none declared,
        or unknown (the step declares none, or the hook raised: logged), also
        while the step cannot run.

        ``filter_rows`` (Keep / Drop) has a panel only as a workflow slot (None:
        its first): see ``ProcessorCore.filter_slot_state``. Its ``params``
        (``filters``, ``shape``, ``drop``; the slot's defaults until set) are
        kept as the other steps' are: e.g. ``{"filters": {"rank_bin":
        {"isin": ["low"]}}}`` (the whole ``filters``, as its ``columns``
        controls give the values to edit), then ``run("filter_rows",
        slot=...)`` keeps (or drops) those cells."""
        st = self._step(step)
        if getattr(st, "description", None) == "filter_rows":
            self._keep_filter_values(slot, params)
            state = self.processor.filter_slot_state(slot)
            return {**state, "estimate": None, "outputs": [], "inputs": []}
        with self._in_slot(st, slot):
            if params is not None:
                st.values = {**st.values, **params}
            state = st.panel_state()
            blocked = state["unavailable"] or state["reason"]
            try:
                resolved = self._resolved(st)
            except Exception:  # e.g. a plugin's: the panel still shows
                logger.warning("Resolving %r's params failed", st.name, exc_info=True)
                resolved = None
            estimate = not blocked and resolved is not None
            state["estimate"] = self._estimate(st, resolved) if estimate else None
            for hook in ("outputs", "inputs"):
                state[hook] = _declared(st, hook, resolved, self.adata)
            return state

    def unset(self, step: str, names: list[str], *, slot: str | None = None) -> None:
        """Forget the values of params ``names`` set by :meth:`run` or
        :meth:`panel_state`: they follow their defaults again (the workflow's,
        if any), as if never set. E.g. after a value that is no longer offered
        gave the panel a ``reason`` ("<label> '<value>' not found").

        Parameters
        ----------
        step : str
            The step, as in :meth:`run`.
        names : list of str
            The params to unset; those never set are ignored.
        slot : str, optional
            The workflow slot (id) whose values to unset (see the class doc).

        Raises
        ------
        KeyError
            If the step has no param in ``names``.

        Examples
        --------
        >>> s.panel_state("Differential Expression")["reason"]
        "Reference 'A' not found"
        >>> s.unset("Differential Expression", ["reference"])
        >>> s.panel_state("Differential Expression")["reason"] is None
        True
        """
        st = self._step(step)
        keep_drop = getattr(st, "description", None) == "filter_rows"
        params = FilterRows.params if keep_drop else st.params
        unknown = set(names) - {p.name for p in params or ()}
        if unknown:
            raise KeyError(f"Step {step!r} has no params {sorted(unknown)}")
        if keep_drop:
            sid, _ = self.processor._filter_slot(slot)
            held = self.processor._filter_values.get(sid, {})
            self.processor._filter_values[sid] = {
                k: v for k, v in held.items() if k not in names
            }
            return
        with self._in_slot(st, slot):
            st.values = {k: v for k, v in st.values.items() if k not in names}

    def _keep_filter_values(self, slot: str | None, params: dict | None):
        """Keep ``params`` as the values of the Keep / Drop slot ``slot``."""
        sid, _ = self.processor._filter_slot(slot)
        if params:
            held = self.processor._filter_values
            held[sid] = {**held.get(sid, {}), **params}

    def _resolved(self, st) -> dict:
        """The params a run of ``st`` would record (its panel's values)."""
        return st.resolved_params(st._control_params())

    def _estimate(self, st, params: dict | None = None) -> dict:
        from ._estimate import estimate

        params = self._resolved(st) if params is None else params
        result = estimate(st.name, params, self.adata)
        if result["memory_bytes"] is None and hasattr(st, "estimate"):
            try:  # the step's own model, if it has one (see Step.estimate)
                custom = st.estimate(params, *self.adata.shape)
            except Exception:
                logger.warning("Estimate of %r failed", st.name, exc_info=True)
                custom = None
            if custom is not None:
                return custom
        return result

    def estimate(self, step: str, params: dict | None = None) -> dict:
        """Rough peak extra memory and time of running the step with
        ``params`` (by name; the others keep their values), without running
        it: :func:`sclab.estimate` on the params the run would record. Also
        in :meth:`panel_state` as ``"estimate"`` (None while the step cannot
        run)."""
        st = self._step(step)
        # resolving params updates the step's values and schema memory: restored
        values, memory = st.values, dict(st.__dict__.get("_schema_memory", {}))
        if params is not None:
            st.values = {**values, **params}
        try:
            return self._estimate(st)
        finally:
            st.values, st._schema_memory = values, memory

    def _new_entry(self, n: int, plot: dict) -> dict:
        history = self.processor.step_history
        # the first new entry is the step's own; later ones are follow-ups (e.g. the combine after a detection)
        entry = dict(history[n]) if len(history) > n else {}
        return {**entry, "plot": plot or None}

    @contextmanager
    def _requested_plot(self):
        """Collects the plot controls (``PLOT_KEYS``) requested while it runs,
        merged in order, into the dict it yields. Steps publish them on the
        broker (``ctrl_value_change_request``, the dashboard's plotter serves
        it); a job's worker-thread publishes are replayed on this thread."""
        from .workflows import PLOT_KEYS

        plot = {}

        def record(**controls):
            plot.update((k, v) for k, v in controls.items() if k in PLOT_KEYS)

        def record_data_key(value):
            plot["data_key"] = value

        events = {
            "ctrl_value_change_request": record,
            "ctrl_data_key_value_change_request": record_data_key,
        }
        for event, callback in events.items():
            self.broker.subscribe(event, callback)
        try:
            yield plot
        finally:
            for event, callback in events.items():
                self.broker.unsubscribe(event, callback)

    def run(
        self,
        step: str,
        params: dict | None = None,
        *,
        slot: str | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> dict:
        """Run the step with ``params`` (by name; the others keep their values),
        as its Run button does. Returns the step's own new history entry (the
        first one it appended, not a follow-up such as Doublet Detection's
        Combine Doublet Calls; its ``status`` is "failed" if the step raised),
        plus ``"plot"``: the plot the run asked for, None if none (only that
        key if the step records no entry). ``plot`` has a workflow's
        ``plot`` keys (``sclab.workflows.PLOT_KEYS``): those the step
        requested (``ctrl_value_change_request``, e.g. QC's ``{"data_key":
        "metadata", "selected_axes_1": "barcode_rank", ...}``), merged in
        order, then its slot's ``plot``, applied after a successful run (so
        the slot's wins on a key both set), as the dashboard shows them.
        ``slot``: the workflow slot (id) it runs from (see the class doc).
        ``progress(i, n)``: called by the steps that report it, here Guided
        Pseudotime's Principal curve Open, after each of its ``n``
        initialisations (3, or 1 if fixed; ``i`` from 1; not called when its
        Order is reused); raise from it to cancel. It changes no result nor
        record.

        Raises ``ValueError`` if the step cannot run with these params (the
        panel's ``reason``; for the column edits ``drop_columns``,
        ``add_column``, ``set_categories`` and ``to_categorical``, and for
        ``drop_embeddings``, their error), before changing or recording
        anything.
        ``run("filter_rows", params, slot=<id>)`` runs a workflow's Keep / Drop
        slot (``params``, kept, over the values set before and its defaults, see
        :meth:`panel_state`; ``ProcessorCore.run_filter_slot``)."""
        st = self._step(step)
        n = len(self.processor.step_history)
        with self._requested_plot() as plot:
            self._run(st, params, slot, progress)
        return self._new_entry(n, plot)

    def _run(self, st, params, slot, progress):
        if slot is not None and getattr(st, "description", None) == "filter_rows":
            self._keep_filter_values(slot, params)
            self.processor.run_filter_slot(slot)
        elif isinstance(st, BasicProcessorStep):  # filter_rows, apply_label, edits
            if st.function_name in _column_edit.EDITS:  # raised, not recorded
                self.processor._edit_columns(
                    st.function_name, check=True, **(params or {})
                )
            if st.function_name == "drop_embeddings":  # raised, not recorded
                self.processor._check_embeddings(**(params or {}))
            if st.function_name == "filter_rows" and "index" not in (params or {}):
                keys = ("filters", "shape", "mask", "not", "drop")
                counted = self.selection_count(
                    **{k: v for k, v in (params or {}).items() if k in keys}
                )
                if counted["reason"]:  # raised, not recorded: nothing changed
                    raise ValueError(counted["reason"])
            st.run(**(params or {}))
        else:
            with self._in_slot(st, slot):
                if params:
                    st.values = {**st.values, **params}
                st._progress = progress
                try:
                    st.run()
                finally:
                    st._progress = None

    def store_selection(self, mask) -> str:
        """Store a boolean mask of cells; returns the id to pass as
        ``params["mask"]`` to ``run("filter_rows", ...)`` or ``selection_count``.

        ``mask``: a bool array of ``n_obs`` (in ``adata.obs_names`` order), or
        the obs names of the selected cells. ``ValueError`` for another length
        or an unknown name. The mask lives in ``adata.uns["sclab"]["selections"]``
        (saved with the adata). Prefer recording a ``shape`` for a plot's box or
        lasso, which replays from the data (see ``_selection_code``).
        """
        mask = np.asarray(mask)
        obs_names = self.adata.obs_names
        if mask.dtype == bool:
            if mask.shape != (self.adata.n_obs,):
                raise ValueError(
                    f"mask has shape {mask.shape}, expected ({self.adata.n_obs},)"
                )
        else:
            names = pd.Index(mask)
            if not names.isin(obs_names).all():
                missing = names[~names.isin(obs_names)]
                raise ValueError(
                    f"{len(missing)} obs names not in adata, e.g. {list(missing[:3])}"
                )
            mask = obs_names.isin(names)
        return store_selection(self.adata, {"type": "mask", "mask": mask})

    def selection_count(
        self,
        filters: dict | None = None,
        shape: dict | None = None,
        mask: str | dict | None = None,
        drop: bool = False,
        **negated,
    ) -> dict:
        """Dry run of ``run("filter_rows", ...)``: ``{"selected": n, "kept":
        the cells left after Keep (or Drop if ``drop``), "reason": None or why
        it cannot run}``. Reasons: "No cells left", "Load the data into memory
        first", a missing column, embedding or selection (``selected`` is then 0).
        ``filters`` may name an embedding's dim, ``{"obsm:X_umap:0": {"between":
        [lo, hi]}}`` (see ``_selection_code``). The selection's ``"not"``, if any,
        is passed as a keyword too (``selection_count(**selection)``). Changes
        nothing."""
        return self.processor.selection_count(filters, shape, mask, drop, **negated)

    def selection_mask(
        self,
        filters: dict | None = None,
        shape: dict | None = None,
        mask: str | dict | None = None,
        **negated,
    ) -> np.ndarray:
        """The boolean mask (``n_obs``, in ``adata.obs_names`` order) of the
        cells a selection picks, as ``run("filter_rows", ...)`` applies it:
        ``filters`` AND ``shape`` AND the stored ``mask`` (an id from
        :meth:`store_selection`, or a recorded ``{"id", "n_obs", "bits"}``)
        AND NOT the ``"not"`` selection (``**{"not": {...}}``, of the same
        keys, nestable); all cells if none is given. Arguments as in
        :meth:`selection_count`. ``KeyError`` for a missing column, embedding or
        selection, ``ValueError`` for a filter without an op or an empty
        ``"not"``. Changes nothing."""
        return selection_mask(self.adata, filters, shape, mask, **negated)

    def mask_lines(self, params: dict) -> list[str]:
        """The Python lines that rebuild a selection's mask, as the generated
        code of ``filter_rows`` writes them: setup lines (e.g. a lasso's
        ``polygon``), then ``mask = ...`` and ``mask &= ...``, and, with a range
        filter on an obs column, a last line that takes missing values as not
        selected. ``params``: ``{"filters", "shape", "mask", "not"}`` as in
        :meth:`selection_mask` (at least one given). ``ValueError`` for a filter
        without an op or an empty ``"not"``."""
        return _mask_lines(params)

    def run_action(
        self,
        step: str,
        action: str,
        params: dict | None = None,
        *,
        progress: Callable[[int, int], None] | None = None,
    ) -> dict:
        """Call one of the step's ``actions`` (see the schema), as its button
        does, e.g. ``run_action("Combine Doublet Calls", "drop_doublets")``.
        ``params`` as in :meth:`run`. Returns as :meth:`run`: the new history
        entry, if any, plus ``"plot"`` (``{"plot": None}`` for a preview
        that requests no plot, e.g. Guided Pseudotime's ``preview_order``).
        ``progress(i, n)`` as in :meth:`run`: here Guided Pseudotime's
        ``preview_order`` with Principal curve Open.
        Raises ``ValueError`` if the action is disabled."""
        st = self._step(step)
        if action not in {a.name for a in st.actions}:
            raise KeyError(f"Step {step!r} has no action {action!r}")
        state = self.panel_state(step, params)["actions"][action]
        if not state["enabled"]:
            raise ValueError(f"{action!r} is disabled: {state['tooltip']}")
        n = len(self.processor.step_history)
        st._progress = progress
        try:
            with self._requested_plot() as plot:
                getattr(st, action)()
        finally:
            st._progress = None
        return self._new_entry(n, plot)

    def replay(
        self,
        entries: list[dict],
        on_step: Callable[[int, int, dict], None] | None = None,
    ) -> list[dict]:
        """Replay history ``entries`` (as :meth:`history` or
        :func:`read_step_history` return them) on this session's data, with
        their recorded params, and return the new history entries.

        Continues where the session left off, as
        :meth:`~sclab.dataset.processor.Processor.apply_step_history`: the
        successful steps already run must match the start of ``entries``;
        failed and cancelled entries are skipped. ``on_step(i, n, entry)`` is
        called before each step applied (``i`` from 0, ``n`` the steps to
        apply), e.g. to show "Replaying 2/4".

        Raises ``ValueError`` (nothing applied) if a step cannot run here, and
        ``RuntimeError`` at the first step that fails; the steps before it
        stay applied (the step too, if it ran and recorded a success with other
        params than recorded)."""
        n = len(self.processor.step_history)
        self.processor._loaded_step_history = [
            _history.normalize_entry(e) for e in entries
        ]
        self.processor.apply_step_history(on_step)
        return [dict(e) for e in self.processor.step_history[n:]]

    def history(self, *, full_gene_sets: bool = True) -> list[dict[str, Any]]:
        """The steps run (and those recorded in ``adata``), one dict each.

        ``full_gene_sets=False``: gene sets by reference, as ``adata.uns``
        stores them (see :func:`read_step_history`)."""
        history = self.processor.step_history
        if not full_gene_sets:
            return _history.by_reference(history)[0]
        return [dict(e) for e in history]

    def history_hash(self) -> str:
        """``sclab.history_hash(self.history())``: the sha256 (hex) of the
        successful steps run, from their step and params only."""
        return _history.history_hash(self.processor.step_history)

    def dataset_info(self, registry=None) -> dict:
        """The dataset info (see :mod:`sclab.dataset_info`), JSON-able:
        ``{"info": read(adata), "checklist": check(adata, registry),
        "cellxgene": cellxgene_check(adata), "fields": fields(), "suggested":
        {...}}``.

        ``suggested``: values guessed from the genes
        (:func:`sclab.tools.annotate.guess_genomes`), never written: ``genome``
        (``[{"assembly", "annotation": None, "organism"}]``, with
        ``"accession"`` when the assembly is a registry genome's name or alias
        and the genome has one, and with a ``registry`` also ``"id"`` when the
        guess matched a genome entry that is not organism-level),
        ``organisms`` (``[{"organism"}]``, the guessed genomes' organisms:
        their ids with a ``registry``, else their names; never a strain, as a
        genome's strain is not the cells'), ``reference`` (with a
        ``registry`` that has references: the first whose components are the
        guessed genomes, a named assembly such as GRCh38 standing for its
        organism's organism-level guess) and ``organism_ontology_term_id``,
        each only if found. ``organism_ontology_term_id`` comes from the
        ``organisms`` field when it is set: only if it names exactly one
        species (every item a registry organism) and that one has a taxon id.
        ``registry``: the genomes known (see :mod:`sclab.genomes`; None: the
        built-ins). Edit with ``run("dataset_info", {"info": {...}})``."""
        from . import dataset_info as di
        from ._gene_annotation import guess_genomes
        from .genomes import _as_registry

        reg = _as_registry(registry)
        given = None if registry is None else reg  # None: guesses without ids
        guessed = guess_genomes(self.adata, reg)  # records with "genome_id"
        by_id = {g["id"]: g for g in reg.genomes}
        genomes = []
        for g in guessed:
            if g["genome"]:
                item = {
                    "assembly": g["genome"],
                    "annotation": None,
                    "organism": g["organism"],
                }
                entry = by_id.get(g["genome_id"])
                # a build such as GRCh38.p14 is not the entry's accession
                names = [entry["name"], *entry["aliases"]] if entry else []
                named = g["genome"].casefold() in {n.casefold() for n in names}
                if named and entry["accession"]:
                    item["accession"] = entry["accession"]
                if given is not None and entry and not entry["organism_level"]:
                    item["id"] = g["genome_id"]
                genomes.append(item)
        taxa = {}  # organism name: its first taxon id
        for o in reg.organisms:
            if o["taxon_id"]:
                taxa.setdefault(o["name"], o["taxon_id"])
        organisms = [
            f"NCBITaxon:{taxa[g['organism']]}" for g in guessed if g["organism"] in taxa
        ]
        suggested = {"genome": genomes} if genomes else {}
        info = di.read(self.adata)
        listed = info.get("organisms")
        if di._organisms_ok(listed) and listed:  # the given species, not guesses
            found, _ = di._organism_entries(reg, listed)
            species = {o["id"]: o for o in found}
            if len(found) == len(listed) and len(species) == 1:
                (o,) = species.values()
                organisms = [f"NCBITaxon:{o['taxon_id']}"] if o["taxon_id"] else []
            else:
                organisms = []
        if len(set(organisms)) == 1:  # one organism: a dataset-level value
            suggested["organism_ontology_term_id"] = organisms[0]
        # the organism of each guess (an id), and the genome when not
        # organism-level: what a reference's components must be
        organism_ids = {}
        for o in reg.organisms:
            organism_ids.setdefault(o["name"], o["id"])
        keys = set()
        for g in guessed:
            entry = by_id.get(g["genome_id"])
            organism = entry["organism"] if entry else organism_ids.get(g["organism"])
            if organism is None:
                continue
            name = organism if given is not None else g["organism"]
            if {"organism": name} not in suggested.setdefault("organisms", []):
                suggested["organisms"].append({"organism": name})
            specific = entry and not entry["organism_level"]
            keys.add(entry["id"] if specific else ("organism", organism))
        concrete = {k for k in keys if isinstance(k, str)}

        def components(r):
            return {
                c["genome"] if c["genome"] in concrete
                else ("organism", by_id[c["genome"]]["organism"])
                for c in r["components"]
            }  # fmt: skip

        if given is not None and keys:
            for r in reg.references:
                if len(r["components"]) == len(keys) and components(r) == keys:
                    suggested["reference"] = r["id"]
                    break
        return {
            "info": info,
            "checklist": di.check(self.adata, given),
            "cellxgene": di.cellxgene_check(self.adata),
            "fields": di.fields(),
            "suggested": suggested,
        }

    def results(self) -> list[dict]:
        """The results the steps produced, as :func:`read_results` (with this
        session's steps, custom ones included, for older data)."""
        return _results.read(self.adata, self.processor.steps)

    def result_views(
        self, step: str | None = None, *, max_rows: int | None = viewers.MAX_ROWS
    ) -> list[dict]:
        """The results' views (see :mod:`sclab.dataset.processor.viewers`) as
        JSON-able dicts, in the order of :meth:`results`; ``step`` (name or
        description): only that step's.

        Each has ``step`` (its description), ``result`` (the result's id),
        ``entry_index`` (its history entry), ``viewer`` (the viewer's name),
        ``label``, ``plugin`` and ``view``: ``{"type": "table", "title",
        "columns", "rows" (lists, at most ``max_rows``; None: all),
        "total_rows", "download_name"}``, ``{"type": "figure", "title",
        "figure"}`` (a plotly figure dict), ``{"type": "markdown", "text"}``
        or ``{"type": "group", "title", "views"}``. NaN and infinities are
        None. A viewer that fails is logged and left out."""
        return viewers.views_json(self.adata, self.processor.steps, step, max_rows)

    def to_code(self) -> str:
        """A Python script reproducing the history (as the dashboard's Code)."""
        return self.processor.generate_code()
