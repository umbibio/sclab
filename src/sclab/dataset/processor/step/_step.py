"""A processor step without widgets: its parameters as data and its logic.

:class:`Step` is the base of :class:`~._processor_step_base.ProcessorStepBase`,
which adds the dashboard's widgets. A step reaches the dataset through its
``parent``, the step context: ``parent.dataset.adata``,
``parent.dataset.counts_layer``, ``parent.batch_key`` and ``parent.broker``
(``publish``), which both :class:`~.._core.ProcessorCore` (headless) and the
dashboard's :class:`~.._processor.Processor` provide.
"""

import functools
import inspect
import os
import traceback
from typing import Any

from anndata import AnnData

from ...._compat import Missing, missing
from .... import resources
from ...._io import LOAD_FIRST, _lazy_store
from ....event import EventClient, StepCancelled
from ....event._broker import NullOutput
from ....utils import NotRawCountsError
from .. import schema
from .._selection_code import embed_masks

_ENTRIES = ("obsm", "varm", "obsp", "varp", "layers", "uns")
_MISSING = object()
# dataset events after which a step's inputs may have become (in)valid
_DATASET_EVENTS = (
    "dset_metadata_change",
    "dset_data_dict_change",
    "dset_anndata_layers_change",
    "dset_anndata_neighbors_change",
    "dset_total_rows_change",
    "dset_total_vars_change",
    "dset_var_dataframe_change",
    "dset_state_change",  # after every step run
    "dset_counts_layer_change",
    "dspr_batch_key_change",
)


# why a step that reads raw counts cannot run: the dataset has no counts layer
NEEDS_COUNTS = "Needs a counts layer"


class NotRawReason(str):
    """A :meth:`Step.validate` reason saying the input is not raw counts: ``run``
    raises :class:`~sclab.utils.NotRawCountsError` for it."""


def error_text(error: BaseException | str) -> str:
    """A failure as shown in a step's panel, plain text: its first line."""
    if isinstance(error, BaseException):
        error = f"{type(error).__name__}: {error}"
    return error.strip().split("\n")[0][:200]


def _param_reason(state: dict, omitted: set) -> str | None:
    """The first param's ``reason`` (a value set that is not offered, see
    :func:`schema.resolve`) among those passed to the step."""
    return next(
        (s["reason"] for k, s in state.items() if "reason" in s and k not in omitted),
        None,
    )


def declare(**slots) -> list[dict]:
    """``[{"location": slots}]``: one record of :meth:`Step.inputs` or
    :meth:`Step.outputs` (without ``kind``), leaving out the keys that are None
    or empty (a param not chosen yet) and the slots left without a key; []
    if no slot is left. A slot's value: a key (str) or keys (list).

    >>> declare(obsm="X_pca", obs=["batch", None])
    [{'location': {'obsm': 'X_pca', 'obs': ['batch']}}]
    """
    location = {}
    for slot, value in slots.items():
        if isinstance(value, (list, tuple)):
            value = [k for k in value if k is not None and k != ""]
        if value:
            location[slot] = value
    return [{"location": location}] if location else []


def layer_slot(layer: str | None) -> dict:
    """The location slot of a layer param's value, for :func:`declare`:
    ``{"X": "X"}`` for ``"X"`` (adata.X), ``{"layers": [layer]}`` for a
    layer, ``{}`` for None."""
    if not layer:
        return {}
    return {"X": "X"} if layer == "X" else {"layers": [layer]}


GENE_KEY = "gene_key"  # History param: the var column gene lists matched on


def _var_keys(step, params) -> dict:
    """The options of a gene-list step's "Match on" param (``gene_key``):
    the ``var_names`` (None) and the text and categorical ``var`` columns."""
    from ....utils import text_or_category_columns

    var = step.parent.dataset.adata.var
    return {"var_names (index)": None} | {c: c for c in text_or_category_columns(var)}


def gene_key(step, params: dict, genes=(), fold: bool = False) -> str | None:
    """The default of a step's "Match on" param (``gene_key``, see
    :func:`_gene_key_param`): the ``var`` column most of the ``genes`` its
    run lists (sets, pasted lists, markers, background, pooled) match,
    :func:`sclab.gene_sets.match_key` with ``genes`` (``fold``: ignoring
    case too, as scType without ``match_case``). The run records the column
    chosen. None (the ``var_names``) while replaying: a replay passes the
    recorded ``gene_key``, and an entry recorded without it replays on the
    ``var_names``, as it ran."""
    from ....gene_sets import _best_key

    if step.parent._replaying is not None:
        return None
    return _best_key(step.parent.dataset.adata, genes, fold)


def _gene_key_param(listed) -> schema.Choice:
    """The gene-list steps' "Match on" param (``gene_key``): the
    ``var_names`` (None) or a ``var`` column, by default :func:`gene_key` of
    ``listed(step, params) -> (genes, fold)``."""

    def default(step, params):
        return gene_key(step, params, *listed(step, params))

    return schema.Choice(
        GENE_KEY,
        "Match on",
        _var_keys,
        schema.Source(default, GENE_KEY),
        help="The var names or the var column the listed genes are looked up "
        "in; default: the one most of them match",
    )


def _key_label(key: str | None) -> str:
    return "var_names" if key is None else f"var[{key!r}]"


# the params _gene_match counts: they depend on the data, so replays may differ
_MATCH_COUNTS = ("n_listed", "n_matched")


def _several_note(adata, genes, key, fold=False) -> str | None:
    """None, or a hint counting the ``genes`` that hit more than one gene of
    ``var[key]`` (e.g. a symbol two genomes share after a split)."""
    from ....gene_sets import _listed, _var_values

    values = _var_values(adata, key)
    keys = values.str.casefold() if fold else values
    hit = keys.duplicated(keep=False) & keys.isin(_listed(genes, fold))
    if not hit.any():
        return None
    n = keys[hit].nunique()
    return (
        f"{n:,} listed {'gene matches' if n == 1 else 'genes match'} several genes "
        f"on {_key_label(key)} (e.g. {values[hit][0]}); use unique ids: Split "
        "genomes' id column, Attach Gene Info or gene alias tables"
    )


def _gene_match(adata, genes, key, fold=False, n_matched=None, what=None):
    """``({"n_listed", "n_matched"}, note)`` of a run's pooled ``genes`` on
    ``var[key]`` (None: the ``var_names``; ``n_matched`` if the step counted
    it); ``note``: None, :func:`_several_note`'s hint, or when none matched, a
    text naming ``key`` and the ``var`` columns (or ``var_names``) some of
    them do match: "None of <what> (default: the N genes listed) match <key>;
    ..." (with the hint, if any, at its end)."""
    from ....gene_sets import _listed, _n_matched
    from ....utils import text_or_category_columns

    listed = _listed(genes, fold)
    if n_matched is None:
        n_matched = _n_matched(adata, listed, key, fold)
    counts = {"n_listed": len(listed), "n_matched": int(n_matched)}
    several = _several_note(adata, genes, key, fold)
    if n_matched or not len(listed):
        return counts, several
    others = {}
    for k in [None, *text_or_category_columns(adata.var)]:
        if k != key and (n := _n_matched(adata, listed, k, fold)):
            others[_key_label(k)] = n
    what = what or f"the {len(listed):,} genes listed"
    note = f"None of {what} match {_key_label(key)}"
    if others:
        some = ", ".join(f"{k} ({n:,})" for k, n in others.items())
        note += f"; some match {some}: choose it in 'Match on'"
    if several:
        note += f"; {several}"
    return counts, note


def _shallow_copy(adata: AnnData) -> tuple[AnnData, dict]:
    """An AnnData sharing ``adata``'s arrays, and its entries for :func:`_apply_changes`.

    Setting or deleting entries (or obs/var columns) of the copy leaves
    ``adata`` unchanged; modifying shared arrays in place does not.
    """
    entries = {key: dict(getattr(adata, key)) for key in _ENTRIES}
    obs, var = adata.obs.copy(), adata.var.copy()
    # copies: AnnData may keep the dicts it is given as its own
    copies = {key: dict(value) for key, value in entries.items()}
    work = AnnData(X=adata.X, obs=obs, var=var, raw=adata.raw, **copies)
    return work, entries


def _apply_changes(adata: AnnData, work: AnnData, entries: dict):
    """Set in ``adata`` what ``work`` (from :func:`_shallow_copy`) set or deleted."""
    if work.X is not adata.X:
        adata.X = work.X
    for key, before in entries.items():
        old, new = getattr(adata, key), getattr(work, key)
        for k in before.keys() - new.keys():
            old.pop(k, None)
        for k, v in new.items():
            if before.get(k, _MISSING) is not v:
                old[k] = v
    for key in ("obs", "var"):
        old, new = getattr(adata, key), getattr(work, key)
        old.drop(columns=old.columns.difference(new.columns), inplace=True)
        for c in new.columns:
            if (
                c not in old
                or new[c].dtype != old[c].dtype
                or not new[c].equals(old[c])
            ):
                old[c] = new[c]


class Step(EventClient):
    """A processor step without widgets: its schema and its logic.

    The headless base of
    :class:`~sclab.dataset.processor.step.ProcessorStepBase`, whose
    docstring describes the class attributes and the methods to override.
    Here the panel's values are ``values`` (a dict by param name, empty:
    the defaults) instead of widgets, and a background step runs
    synchronously.

    Parameters
    ----------
    parent : ProcessorCore
        The step context (see the module docstring).
    fixed_params : dict, optional
        Parameters passed to :meth:`function` at runtime, not shown.
    """

    events: list[str] = None
    name: str = None
    description: str = None
    title: str | None = None
    fixed_params: dict[str, Any]
    order: int = 1000
    background: bool = False
    params: list[schema.Param] | None = None
    actions: list[schema.Action] = []
    short_label: str | None = None
    pipeline: bool = False
    category: str | None = None  # set by register_step
    hidden: bool = False
    # distributions whose versions the History entries and the script header
    # record (the distribution defining the class is recorded without listing it)
    packages: tuple[str, ...] = ()
    lazy_ok: bool = False  # runs before X is loaded (see ProcessorStepBase)
    _widgets = False  # ProcessorStepBase built its widgets

    run_button_description = "Run"

    def __init__(self, parent, fixed_params: dict[str, Any] | None = None):
        self._init_state(parent, fixed_params)
        super().__init__(parent.broker)

    def _init_state(self, parent, fixed_params: dict[str, Any] | None):
        assert self.name
        assert self.description

        self.parent = parent
        self.fixed_params = {} if fixed_params is None else fixed_params
        self.values: dict[str, Any] = {}  # the panel's values, without widgets
        self._syncing = False  # applying the resolved params to the widgets
        self._omitted: set[str] = set()  # hidden params not passed (omit_hidden)
        self.events = [
            f"step_{self.name}_started",
            f"step_{self.name}_ended",
        ]
        self.output = NullOutput()
        self._running = False
        self._reason: str | None = None
        self._warning: str | None = None
        self._error: tuple[str, dict] | None = None  # (text, control params)

    def _omitted_params(self, state: dict) -> set[str]:
        return {
            p.name
            for p in self.params
            if p.omit_hidden and not state[p.name]["visible"]
        }

    def _current_values(self) -> dict:
        """The panel's values by name: ``values`` (the widgets' in the dashboard)."""
        return dict(self.values)

    def _resolve(self, values: dict) -> dict:
        """:func:`schema.resolve`; without widgets, ``values`` holds only what
        callers set (run, panel_state, a replay...): theirs, never a default's."""
        return schema.resolve(self, values, () if self._widgets else values.keys())

    def _sync_params(self):
        """Resolve ``params`` (see :func:`schema.resolve`) into ``values``."""
        state = self._resolve(self._current_values())
        # only the values set: the others keep following their defaults
        self.values = {k: s["value"] for k, s in state.items() if k in self.values}
        self._omitted = self._omitted_params(state)

    def _action_state(self, action: schema.Action, params: dict) -> dict:
        enabled = action.enabled is None or bool(action.enabled(self, params))
        tooltip = action.tooltip
        if callable(tooltip):
            tooltip = tooltip(self, params)
        return {"enabled": enabled, "tooltip": tooltip or action.help}

    def panel_state(self, params: dict | None = None) -> dict:
        """The panel of a step declaring ``params``, as plain data.

        ``params``: the values to resolve, by name (default: the panel's).
        Returns ``{"params": {name: {"value", "visible", "enabled", "label"
        (if it varies), and "options" ([label, value] pairs) or "min"/"max"}},
        "unavailable", "needs", "reason", "warning", "error", "tool", "running",
        "actions": {name: {"enabled", "tooltip"}}}``; a File param also has
        ``resources``, as in ``step_schema``. The texts are plain text
        (not HTML), None when there is none: ``unavailable``, why it cannot run
        here for lack of a package (:meth:`unavailable`); ``reason``, why it
        cannot run with these inputs (:meth:`validate`, unless it gave the
        ``unavailable`` text); ``warning`` (only when neither: :meth:`warning`,
        and "Counts layer 'x' does not look like raw counts (...)" when the
        ``layer`` param is a counts layer that does not, joined by "; ") and
        ``error`` (of the last run). ``needs``: the pip/micropip distributions to
        install for ``unavailable`` (``[]`` if none, or not pip-installable).
        A choice whose options need optional packages (all listed, installed
        or not; see ``schema.Choice.unavailable``) also has ``option_needs``:
        ``{option value: the "needs" choosing it would give}``, every option
        present, ``[]`` when it needs nothing installed (or nothing
        pip-installable, e.g. R packages: its ``unavailable`` says so once
        chosen). With alternatives (scDblFinder in R or Python), the
        alternative the other params choose (its Backend).
        """
        if self.params is None:
            raise TypeError(f"Step {self.description!r} declares no params")
        if params is None:
            params = self._current_values()
        state = self._resolve(params)
        omitted = self._omitted_params(state)
        run = {
            **self.fixed_params,
            **{k: s["value"] for k, s in state.items() if k not in omitted},
        }
        unavailable = self.unavailable(run)
        reason = (
            self._not_loaded() or _param_reason(state, omitted) or self._validate(run)
        )
        if reason == unavailable:  # validate may return it: reported once
            reason = None
        for p in self.params:
            s = state[p.name]
            if "options" in s:
                s["options"] = [list(o) for o in schema.option_pairs(s["options"])]
            if isinstance(p, schema.File):
                s["resources"] = resources.choices(p.kind)
            if getattr(p, "unavailable", None) is not None:
                s["option_needs"] = {
                    v: list(getattr(p.unavailable(self, run, v), "needs", []))
                    for _, v in s["options"]
                }
        blocked = unavailable is not None or reason is not None
        return {
            "params": state,
            "unavailable": None if unavailable is None else str(unavailable),
            "needs": list(getattr(unavailable, "needs", [])),
            "reason": reason,
            "warning": None if blocked else self._warnings(run),
            "error": None if self._error is None else self._error[0],
            "tool": self.tool(run),
            "running": self._running,
            "actions": {a.name: self._action_state(a, run) for a in self.actions},
        }

    @property
    def variable_params(self):
        """The params the panel passes to :meth:`function` (hidden ones omitted)."""
        if self.params is None:
            return {}
        state = self._resolve(self._current_values())
        omitted = self._omitted_params(state)
        return {k: s["value"] for k, s in state.items() if k not in omitted}

    def _control_params(self) -> dict:
        return {**self.fixed_params, **self.variable_params}

    @classmethod
    def estimate(cls, params: dict, n_obs: int, n_vars: int) -> dict | None:
        """Optional: rough peak memory and time of a run, for steps sclab has
        no built-in model for (:func:`sclab.estimate`'s models win for its own
        steps). Override as a classmethod; the base returns None (no model).

        ``params`` are the params the run would record, ``n_obs`` and
        ``n_vars`` the data's shape. Return a dict with the keys of
        :func:`sclab.estimate`: ``memory_bytes`` (int, the expected peak memory
        above the current usage), ``seconds_hint`` (float, a rough
        single-threaded run time) and ``basis`` (str, the model in words, e.g.
        ``"~ 0.9 GB: 38k cells"``); or None for no model. It is called by
        :meth:`sclab.session.Session.estimate` and in ``panel_state()``, so it
        must be cheap; an exception is logged and counts as no model.
        """
        return None

    def validate(self, params: dict) -> str | None:
        """Why the step cannot run with ``params``, or None if it can.

        ``params`` are the merged params :meth:`function` would get. Override
        to check the inputs the step needs, e.g. a chosen column or a computed
        neighbor graph, returning a short reason for the user ("Choose a
        'Group by' column"). While it returns a reason the Run button is
        disabled and shows it, and :meth:`run` raises ``ValueError``. It is
        re-checked when the step's controls or the dataset change, so it must
        be cheap. Leave rarer cases to the library's own errors.
        """
        return None

    def _validate(self, params: dict) -> str | None:
        """Why a :class:`schema.GeneSets` value is not valid, else
        :meth:`validate`'s reason (which so only sees valid sets)."""
        for p in self.params or ():
            if isinstance(p, schema.GeneSets):
                if reason := schema._gene_sets_problem(p, params.get(p.name)):
                    return reason
        return self.validate(params)

    def warning(self, params: dict) -> str | None:
        """A caveat about a run with ``params`` that does not block it, or None.

        Shown below the Run button (prefixed "Warning:") while :meth:`validate`
        gives no reason; re-checked with it, so it must be cheap. The default
        is None.
        """
        return None

    def _warnings(self, params: dict) -> str | None:
        """:meth:`warning`, and the dataset's ``counts_warning`` when the
        ``layer`` param is the counts layer (e.g. QC, Preprocess)."""
        dataset = self.parent.dataset
        layer = params.get("layer")
        counts = dataset.counts_warning if layer == dataset.counts_layer else None
        return "; ".join(w for w in (self.warning(params), counts) if w) or None

    def unavailable(self, params: dict) -> str | None:
        """Why a run with ``params`` cannot happen here for lack of a package.

        None if it can. Unlike :meth:`validate` it must not depend on the
        data: replaying a history (:meth:`Processor.apply_step_history`)
        checks every recorded entry with it before applying any. Override
        (calling ``super()``) for packages a method, flavor or backend needs;
        :meth:`validate` may return it too. A :class:`sclab._compat.Missing`
        (e.g. from ``sclab._compat.missing``) also gives the distributions to
        install (``panel_state()["needs"]``). The default is
        :meth:`scanpy_missing`.
        """
        return self.scanpy_missing(params)

    def replay_problem(self, params: dict) -> str | None:
        """Why replaying the recorded ``params`` would run with others here.

        None if it would not. A step that substitutes params depending on what
        is installed (e.g. dropping a flavor) overrides this: a replay then
        refuses up front (:meth:`Processor.apply_step_history`) instead of
        running the step and finding the recorded params changed. Interactive
        runs still substitute. Like :meth:`unavailable`, it must not depend on
        the data. The default is None.
        """
        return None

    def replay_params(self, params: dict) -> dict:
        """The params a replay runs the recorded ``params`` with, also those
        :meth:`unavailable` and :meth:`replay_problem` check. Override to fill
        in what older entries did not record (e.g. the ``backend`` they ran
        with). The default: ``params``, as recorded."""
        return params

    @staticmethod
    def scanpy_missing(params: dict, *features: str) -> str | None:
        """For a run recorded with ``backend="scanpy"``: the reason if scanpy,
        or another of the ``features`` it ran with, is missing. A replay does not
        switch to sclab's native port: its results may differ."""
        if params.get("backend") != "scanpy":
            return None
        for feature in ("scanpy", *features):
            if reason := missing(feature):
                return Missing(
                    f"{reason} (recorded with backend 'scanpy', not replayed with "
                    "sclab's native port as results may differ: run the step "
                    "again to use it)",
                    reason.needs,
                )
        return None

    def tool(self, params: dict) -> str:
        """The tool the step runs with ``params``, shown below the Run button.

        Language and package -> function, e.g. ``"Python · scanpy.pp.pca"``
        or ``"R · scDblFinder::scDblFinder"``. Override to describe the
        method, flavor or backend chosen in ``params`` (the merged params
        :meth:`function` would get); it is re-rendered with :meth:`validate`,
        so it must be cheap. The default, "", shows nothing.
        """
        return ""

    def _not_loaded(self) -> str | None:
        """The reason a step that is not ``lazy_ok`` cannot run yet: the data
        was read with ``read_adata(lazy=True)`` and X is not loaded."""
        if self.lazy_ok or _lazy_store(self.parent.dataset.adata) is None:
            return None
        return LOAD_FIRST

    def _check(self, params: dict):
        unknown = None
        if self.params is not None:  # a value a caller set that is not offered
            state = self._resolve(self._current_values())
            unknown = _param_reason(state, self._omitted_params(state))
        reason = self._not_loaded() or unknown or self._validate(params)
        if reason is not None:
            error = (
                NotRawCountsError if isinstance(reason, NotRawReason) else ValueError
            )
            raise error(str(reason))

    def refresh(self, *_, **__):
        """Bring the panel up to date with the data: nothing to do without widgets."""

    def _render_status(self):
        """Show the reason, warning and error below the Run button; no widgets here."""

    def show_error(self, error: BaseException | str):
        """Show ``error`` below the Run button until the step's controls change."""
        self._error = (error_text(error), self._control_params())
        self._render_status()

    def guarded(self, fn: callable) -> callable:
        """``fn``, showing its exceptions in the panel (and Logs) instead of raising.

        For widget callbacks (``observe``, ``on_click``), whose exceptions
        would otherwise reach only the kernel's log.
        """

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except Exception as e:
                self.broker._log_exception(e)
                self.show_error(e)

        return wrapper

    def function(self, *pargs, **kwargs):
        raise NotImplementedError

    def compute(self, fn: callable, *args, **kwargs):
        """The heavy work of :meth:`function`: ``fn(adata, *args, **kwargs)``.

        Use as ``result = yield from self.compute(fn, ...)`` (making
        :meth:`function` a generator). ``fn`` gets a shallow copy of the
        dataset's adata (see :func:`_shallow_copy`) and runs in the job's
        worker thread for a background run, inline for :meth:`run`. What it
        sets or deletes in the copy is then applied to the adata on the main
        thread, so a cancelled or failed run leaves the adata unchanged.
        ``fn`` must not touch widgets nor modify arrays in place, nor change
        the shape.
        """
        adata = self.parent.dataset.adata
        work, entries = _shallow_copy(adata)
        result = yield functools.partial(fn, work, *args, **kwargs)
        _apply_changes(adata, work, entries)
        return result

    def resolved_params(self, params: dict) -> dict:
        """Return the params to record in the step history.

        ``params`` are the merged fixed, widget and extra params passed to
        :meth:`function`. The default fills in :meth:`function`'s defaults for
        params not given, and adds the record of each :class:`schema.File`
        param's file (``<prefix>_file``, ``_sha256``, ``_size``, and
        ``_resource`` for a file of :mod:`sclab.resources`). Override
        (calling ``super()``) to add implicit inputs the step reads at run
        time, e.g. ``self.parent.batch_key``, or
        to resolve placeholders such as ``layer=None`` -> the counts layer.
        """
        defaults = {
            name: p.default
            for name, p in inspect.signature(self.function).parameters.items()
            if p.default is not p.empty and name not in params
        }
        resolved = {**params, **defaults}
        for p in self._file_params():
            path = resolved.get(p.name)
            if path and os.path.isfile(path):  # else the run reports it
                resolved.update(schema.file_record(p, path))
                if name := resources.name_of(path):
                    resolved[f"{p.prefix}_resource"] = name
        return resolved

    def _file_params(self) -> list[schema.File]:
        return [p for p in self.params or () if isinstance(p, schema.File)]

    def file_problem(self, params: dict) -> str | None:
        """Why the files the recorded ``params`` name (its :class:`schema.File`
        params) cannot be replayed: one is missing or its sha256 differs.
        Checked by a replay after :meth:`replay_problem`. None if they can."""
        return next(
            (r for p in self._file_params() if (r := schema.file_problem(p, params))),
            None,
        )

    def to_code(self, params: dict) -> str | None:
        """Python code reproducing a run of this step with ``params``.

        ``params`` are the recorded params of a history entry (see
        :meth:`resolved_params`); values equal to the dashboard's counts layer
        or batch key arrive as the variable names ``counts_layer`` /
        ``batch_key`` (see :mod:`sclab.dataset.processor._codegen`, whose
        ``call`` helper renders a call with explicit keyword arguments). Return
        None if the step does not change the data (e.g. a plot). Steps that do
        not override this get a "no code available" comment in the script.
        """
        return None

    @staticmethod
    def outputs(params: dict, adata: AnnData) -> list[dict]:
        """Where a run with ``params`` writes: its results, for the results
        registry (see :mod:`sclab.dataset.processor._results`), and the other
        data it writes.

        Called after the run with its recorded params (see
        :meth:`resolved_params`) and the dataset's adata; also on the class,
        to reconstruct the records of data saved before results were
        recorded, so it must not use ``self``: keep it a ``staticmethod``.
        Also before a run (``Session.panel_state()["outputs"]``), on the
        params the run would record, which may be incomplete (a param not
        chosen yet is missing or None): it must not raise, return what it can
        (or []). A raise is logged and counts as [].

        Return one dict per result, ``{"kind": ..., "location": ...,
        "title": ...}`` (kind: one of ``"table"``, ``"obs_columns"``,
        ``"var_columns"``, ``"embedding"``, ``"graph"``), and one
        ``{"location": ...}`` without ``kind`` for the other data it writes,
        which is not a result (e.g. X, a library's params in ``uns``). A
        location maps a slot to a key (str) or keys (list): ``"obs"``,
        ``"var"``, ``"obsm"``, ``"varm"``, ``"obsp"``, ``"varp"``,
        ``"layers"``, ``"uns"``; a result's ``"table"`` names the table in its
        ``uns`` entry; ``{"X": "X"}``, in a record without ``kind``: the run
        replaces X (e.g. Preprocess). Keys of a result's location not in the
        data are left out of its record. The default: none.
        """
        return []

    @staticmethod
    def inputs(params: dict, adata: AnnData) -> list[dict]:
        """Where a run with ``params`` reads its data: one ``{"location":
        ...}`` per input, locations as in :meth:`outputs` (e.g.
        ``{"location": {"obsp": ["connectivities"], "uns": "neighbors"}}``;
        ``{"X": "X"}``: it reads X). For a UI, e.g. a queue of steps that
        lets a step read what a step queued before it will write
        (``Session.panel_state()["inputs"]``).

        Called with the params the run would record (see
        :meth:`resolved_params`), which may be incomplete (a param not chosen
        yet is missing or None), and the dataset's adata. Keep it a
        ``staticmethod`` (no ``self``); it must not raise: return what it can
        (or []). A raise is logged and counts as []. The default: [], unknown
        (not declared), not "reads nothing".
        """
        return []

    def run(self, **extra_params):
        """Run the step now, on this thread, also if it is a background step.

        One flush of coalesced renders after the whole step. Refused (raises
        ``RuntimeError``) while a background job runs, and (``ValueError``)
        while :meth:`validate` gives a reason; nothing is recorded then.
        """
        self.broker.jobs.run(self._run(extra_params))

    def _show_run(self, state: str):
        """Show the run's progress on the Run button; no widgets here.

        ``state``: "running", then "success", "cancelled" or "failed", then
        "ended".
        """

    def update_output(self, message: str | Any | None, clear: bool = True):
        """Show ``message`` below the step's controls; no widgets here."""

    def _run(self, extra_params: dict):
        """The run as a job: :meth:`run` and the Run button drive it."""
        # extra params will override fixed and variable params
        params = {**self.fixed_params, **self.variable_params, **extra_params}
        for p in self.params or ():  # also those given to run(), e.g. by a replay
            if isinstance(p, schema.GeneSets) and p.name in params:
                value = params[p.name]
                params[p.name] = schema._gene_set_list(value, p.kind, self.parent)
        # a selection param's stored mask id is recorded as the mask itself
        params = embed_masks(self.parent.dataset.adata, params)
        self._check(params)
        self.output.clear_output(wait=False)
        self._error = None
        self._render_status()
        shape_before = self.parent.dataset.adata.shape
        recorded = params
        info = {}
        status = None
        n_exceptions = len(self.broker.exceptions_log)
        try:
            self._running = True
            self._show_run("running")

            self.broker.publish(f"step_{self.name}_started")
            recorded = self.resolved_params(params)
            result = self.function(**params)
            if inspect.isgenerator(result):
                yield from result
            for p in self._file_params():
                if name := recorded.get(f"{p.prefix}_resource"):
                    resources.cite(name, self.parent.dataset.adata)

            self.parent.append_to_step_history(
                self.description, recorded, shape_before=shape_before
            )
            info = dict(status="success")
            status = "success"
            self._show_run(status)

        except KeyboardInterrupt as e:
            # StepCancelled: the job was cancelled, nothing was applied. A plain
            # interrupt (the caller's) may have changed the data: recorded, re-raised.
            cancelled = isinstance(e, StepCancelled)
            self._show_run("cancelled")
            self.parent.append_to_step_history(
                self.description,
                recorded,
                status="cancelled",
                shape_before=shape_before,
            )
            info = dict(status="cancelled")
            if cancelled:
                self.update_output("Cancelled. Data unchanged.")
            else:
                self.update_output("Interrupted. The data may be partly changed.")
                raise

        except Exception as e:
            self._show_run("failed")
            self.parent.append_to_step_history(
                self.description,
                recorded,
                status="failed",
                error=f"{type(e).__name__}: {e}".split("\n")[0][:200],
                shape_before=shape_before,
            )

            info = dict(status="failed", error=e, traceback=traceback.format_exc())
            self.broker.log_traceback(traceback.format_exc())
            self.show_error(e)

        finally:
            self._running = False
            self._show_run("ended")
            self.broker.publish(f"step_{self.name}_ended", **info)
            self.refresh()  # re-enables the button, if the inputs are still valid
            if self.broker._batch_depth == 1:  # outermost: run the deferred renders now
                self.broker.flush()
            # a failed redraw or event callback does not leave the button green
            failed = len(self.broker.exceptions_log) > n_exceptions
            if failed and status == "success":
                self._show_run("failed")
                self.show_error("Step ran, updating the dashboard failed")
