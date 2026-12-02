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
>>> s.run("QC", {"min_genes": 10})
{'step': 'QC', 'params': {...}, 'status': 'success', ...}
>>> print(s.to_code())
"""

import importlib
from typing import Any, Callable

from anndata import AnnData

from .dataset._dataset import DatasetCore
from .dataset.processor import _history
from .dataset.processor._core import ProcessorCore, _UnavailableStep
from .dataset.processor.schema import step_schema
from .dataset.processor.step import BasicProcessorStep
from .utils import layer_keys

__all__ = ["Session", "read_step_history"]


def read_step_history(adata: AnnData) -> list[dict]:
    """The step history sclab saved in ``adata.uns``, one dict per step run.

    See :mod:`sclab.dataset.processor._history` for the entries' fields. Long
    lists (e.g. the cells of a selection) are summarized there.
    """
    return _history.loads_uns(adata)


class Session:
    """sclab's processing steps on ``adata``, without widgets.

    Parameters
    ----------
    adata : AnnData
        The data; modified in place unless ``copy``.
    counts_layer : str or None
        The raw counts layer (created from ``X`` if missing). None: the one
        stored by sclab in ``adata.uns``, else "counts" (as the dashboard).
    batch_key : str or None
        The obs column of batches. None: the stored one, else "batch" if
        there is such a column; "": none.
    copy : bool
        Work on a copy of ``adata``. Default is False.
    source, max_barcodes :
        Where the data was read from, and how (for :meth:`to_code`).

    Steps are named by their ``description`` (as in the history), or
    ``name``. Steps run synchronously, background ones included.
    """

    def __init__(
        self,
        adata: AnnData,
        *,
        counts_layer: str | None = None,
        batch_key: str | None = None,
        copy: bool = False,
        source: str | None = None,
        max_barcodes: int | None = None,
    ):
        # as SCLabDashboard: the arguments, else the stored settings, else defaults
        stored = dict(adata.uns.get(_history.UNS_KEY, {}).get("settings", {}))
        if counts_layer is None:
            counts_layer = stored.get("counts_layer")
            if counts_layer not in layer_keys(adata):
                counts_layer = "counts"
        stored_key = stored.get("batch_key")
        if batch_key is None and (stored_key == "" or stored_key in adata.obs):
            batch_key = stored_key
        self.dataset = DatasetCore(adata, counts_layer=str(counts_layer), copy=copy)
        self.processor = ProcessorCore(
            self.dataset, batch_key=batch_key, source=source, max_barcodes=max_barcodes
        )

    @property
    def adata(self) -> AnnData:
        return self.dataset.adata

    @property
    def broker(self):
        return self.dataset.broker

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
        inside another step's panel) are left out."""
        out = []
        for st in self.processor.steps.values():
            if isinstance(st, BasicProcessorStep):  # filter_rows, apply_label
                continue
            missing = isinstance(st, _UnavailableStep)
            schema = step_schema(st.step if missing else type(st))
            if schema["hidden"]:
                continue
            reason = (str(st.error) or repr(st.error)) if missing else None
            needs = st.needs if missing else []
            out.append(
                {**schema, "available": not missing, "unavailable": reason, "needs": needs}
            )
        return out

    def refresh(self) -> None:
        """Re-check which steps are available, after installing packages (e.g.
        with micropip): steps that were unavailable are rebuilt, and Doublet
        Detection re-lists its methods. The data and history are kept."""
        importlib.invalidate_caches()  # so find_spec sees the new packages
        self.processor.refresh_availability()

    def panel_state(self, step: str, params: dict | None = None) -> dict:
        """The step's panel as plain data (see ``Step.panel_state``), with
        ``params`` (by name; the others keep their values) set as its values."""
        st = self._step(step)
        if params is not None:
            st.values = {**st.values, **params}
        return st.panel_state()

    def _new_entry(self, n: int) -> dict | None:
        history = self.processor.step_history
        return dict(history[-1]) if len(history) > n else None

    def run(self, step: str, params: dict | None = None) -> dict | None:
        """Run the step with ``params`` (by name; the others keep their values),
        as its Run button does. Returns the new history entry (None if the
        step records none); its ``status`` is "failed" if the step raised.

        Raises ``ValueError`` if the step cannot run with these params (the
        panel's ``reason``)."""
        st = self._step(step)
        n = len(self.processor.step_history)
        if isinstance(st, BasicProcessorStep):  # filter_rows, apply_label
            st.run(**(params or {}))
        else:
            if params:
                st.values = {**st.values, **params}
            st.run()
        return self._new_entry(n)

    def run_action(
        self, step: str, action: str, params: dict | None = None
    ) -> dict | None:
        """Call one of the step's ``actions`` (see the schema), as its button
        does, e.g. ``run_action("Combine Doublet Calls", "drop_doublets")``.
        ``params`` as in :meth:`run`. Returns the new history entry, if any.
        Raises ``ValueError`` if the action is disabled."""
        st = self._step(step)
        if action not in {a.name for a in st.actions}:
            raise KeyError(f"Step {step!r} has no action {action!r}")
        state = self.panel_state(step, params)["actions"][action]
        if not state["enabled"]:
            raise ValueError(f"{action!r} is disabled: {state['tooltip']}")
        n = len(self.processor.step_history)
        getattr(st, action)()
        return self._new_entry(n)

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
        stay applied."""
        n = len(self.processor.step_history)
        self.processor._loaded_step_history = [
            _history.normalize_entry(e) for e in entries
        ]
        self.processor.apply_step_history(on_step)
        return [dict(e) for e in self.processor.step_history[n:]]

    def history(self) -> list[dict[str, Any]]:
        """The steps run (and those recorded in ``adata``), one dict each."""
        return [dict(e) for e in self.processor.step_history]

    def to_code(self) -> str:
        """A Python script reproducing the history (as the dashboard's Code)."""
        return self.processor.generate_code()
