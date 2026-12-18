"""Results registry: what each step run produced, and where it lives.

After a successful run, a step's ``outputs(params, adata)`` hook (see
:meth:`sclab.dataset.processor.step.Step.outputs`) lists what it produced;
each result becomes a record in ``adata.uns["sclab"]["results"]`` (its
records without a ``kind``, the other data it writes such as X, do not)::

    {
        "id": "obsm:X_2Dumap",          # "<slot>:<first key>" of its location
        "step": "UMAP",                 # step description (as in the history)
        "kind": "embedding",            # one of KINDS
        "location": {"obsm": "X_2Dumap"},
        "title": "UMAP (2D)",
        "history": 5,                   # index of the history entry that made it
        "created": "2026-12-02T10:15:42+01:00",  # that entry's time
    }

``location`` maps a slot of the AnnData to a key (str: ``uns``, ``obsm``,
``varm``) or keys (list: ``obs`` and ``var`` columns, ``obsp``, ``varp``,
``layers``); ``"table"`` names the table inside ``uns[location["uns"]]``.
The data stays where the step put it. A record replaces the records with
the same id or sharing a key with it (a re-run overwriting the same data).
Records whose data is gone (e.g. an obs column dropped) are left out on read.

Stored as a single JSON string, like the history (h5ad cannot store nested
mixed-type lists). Data saved without records get them reconstructed from
the step history on read; they are written only when a step runs.
"""

import json
import logging
import warnings

from . import _history

logger = logging.getLogger(__name__)

RESULTS_KEY = "results"
KINDS = ("table", "obs_columns", "var_columns", "embedding", "graph")
SLOTS = ("obs", "var", "obsm", "varm", "obsp", "varp", "layers", "uns", "table")


def _keys(value) -> list[str]:
    return [value] if isinstance(value, str) else list(value)


def _present(adata, location: dict) -> dict | None:
    """``location`` restricted to the keys found in ``adata``; None if a single
    key (str) or the table is missing, or no key of a list is left."""
    out = {}
    for slot, value in location.items():
        if slot == "table":
            if value not in adata.uns.get(location.get("uns"), {}):
                return None
            out[slot] = value
            continue
        where = getattr(adata, slot)
        where = where.columns if slot in ("obs", "var") else where
        keys = [k for k in _keys(value) if k in where]
        if isinstance(value, str) and not keys:
            return None
        if keys:
            out[slot] = value if isinstance(value, str) else keys
    return out if set(out) - {"table"} else None


def _problem(record) -> str | None:
    """Why ``record`` (from a step's ``outputs``) is malformed, if it is."""
    if not isinstance(record, dict) or not isinstance(record.get("title"), str):
        return "not a dict with a 'title' string"
    if record.get("kind") not in KINDS:
        return f"kind {record.get('kind')!r} is not one of {KINDS}"
    location = record.get("location")
    if not isinstance(location, dict) or not set(location) - {"table"}:
        return "'location' must be a dict naming at least one slot"
    if unknown := set(location) - set(SLOTS):
        return f"unknown location slots {sorted(unknown)}; see SLOTS"
    return None


def _slot_keys(record: dict) -> set[tuple[str, str]]:
    location = record["location"]
    return {(s, k) for s, v in location.items() if s != "table" for k in _keys(v)}


def _upsert(records: list[dict], new: list[dict]) -> list[dict]:
    for record in new:
        taken = _slot_keys(record)
        records = [
            r
            for r in records
            if r["id"] != record["id"] and not _slot_keys(r) & taken
        ]
        records.append(record)
    return records


def step_records(step, entry: dict, index: int, adata) -> list[dict]:
    """The records of a successful run of ``step`` (history ``entry`` at ``index``).

    A step without an ``outputs`` hook makes none. A failing hook or a
    malformed record is warned about and skipped: it never fails the run.
    """
    hook = getattr(step, "outputs", None)
    if hook is None:
        return []
    try:
        produced = list(hook(entry["params"], adata))
    except Exception as e:
        warnings.warn(f"{entry['step']}: outputs() failed, no results recorded: {e}")
        return []
    records = []
    for r in produced:
        if isinstance(r, dict) and r.get("kind") is None and "location" in r:
            continue  # not a result: other data the run writes (e.g. X)
        if problem := _problem(r):
            warnings.warn(f"{entry['step']}: result skipped, {problem}: {r!r}")
            continue
        location = _present(adata, r["location"])
        if location is None:
            continue
        slot = next(s for s in location if s != "table")
        records.append(
            {
                "id": f"{slot}:{_keys(location[slot])[0]}",
                "step": entry["step"],
                "kind": r["kind"],
                "location": location,
                "title": r["title"],
                "history": index,
                "created": entry.get("time"),
            }
        )
    return records


def _registered_steps() -> dict:
    """sclab's registered step classes (no notebook-only ones) by description."""
    from ..._methods_registry import LazyStep, get_sclab_methods
    from ...examples.processor_steps import CombineDoublets

    steps = {
        s.description: s
        for group in get_sclab_methods(load=False).values()
        for s in group
        if not isinstance(s, LazyStep)
    }
    return {**steps, CombineDoublets.description: CombineDoublets}


def _backfill(adata, steps: dict | None) -> list[dict]:
    """The records the history's steps would have made, for data saved
    before results were recorded."""
    steps = _registered_steps() if steps is None else steps
    records = []
    for i, entry in enumerate(_history.loads_uns(adata)):
        if entry.get("status", "success") == "success" and entry["step"] in steps:
            new = step_records(steps[entry["step"]], entry, i, adata)
            records = _upsert(records, new)
    return records


def read(adata, steps: dict | None = None) -> list[dict]:
    """The records of ``adata`` whose data is still there.

    ``steps``: step description -> step (instance or class), for the
    reconstruction from the history; None: sclab's registered steps.
    """
    stored = adata.uns.get(_history.UNS_KEY, {}).get(RESULTS_KEY)
    records = _backfill(adata, steps) if stored is None else json.loads(stored)
    return [r for r in records if _present(adata, r["location"]) == r["location"]]


def write(adata, records: list[dict]) -> None:
    adata.uns.setdefault(_history.UNS_KEY, {})[RESULTS_KEY] = json.dumps(records)


def register(adata, step, entry: dict, index: int, steps: dict | None) -> None:
    """Add the records of a successful run (see :func:`step_records`)."""
    new = step_records(step, entry, index, adata)
    if new:
        write(adata, _upsert(read(adata, steps), new))


def shift_history(adata, n: int) -> None:
    """Shift the records' history indices by ``n`` (entries put before them)."""
    stored = adata.uns.get(_history.UNS_KEY, {}).get(RESULTS_KEY)
    if n and stored is not None:
        records = json.loads(stored)
        for r in records:
            r["history"] += n
        write(adata, records)
