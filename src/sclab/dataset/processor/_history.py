"""Step history: the record of processor steps applied to a dataset.

``Processor.step_history`` is a list of entries, one per step run (failed
runs included), each a JSON-serializable dict::

    {
        "step": "Preprocess",            # step description (key in Processor.steps)
        "params": {...},                 # params actually used, see below
        "status": "success",             # or "failed", "cancelled"
        "error": None,                   # "ExcType: message" (first line) if failed
        "time": "2026-11-03T10:15:42+01:00",  # ISO 8601, local time, when it ended
        "shape_before": [n_obs, n_vars],
        "shape_after": [n_obs, n_vars],
        "versions": {"sclab": "...", "scanpy": "...", "anndata": "..."},
        "step_versions": {"mypkg": "1.2"},  # only if the step declares packages
                                         # or comes from a plugin package, see
                                         # step_versions()
        "slot": "neighbors_2",           # only if run from a workflow slot that
                                         # is not the step's first (sclab.workflows)
        "slot_label": "Neighbors (BBKNN)",  # only if its starting values came
    }                                    # from a slot: its label, else the step's

``slot`` and ``slot_label`` are provenance only: a replay runs with the
recorded ``params`` and records them again as they were. The workflow itself
is never stored with the data.

``params`` are the merged fixed, widget and extra params passed to the step's
``function``, plus whatever the step's ``resolved_params`` hook adds: filled-in
function defaults and implicit inputs read at run time (e.g. ``batch_key``,
``counts_layer``). Values are normalized to JSON types (tuples and
``pd.Index`` become lists). Replay passes back only the params the step's
``function`` accepts (including the recorded ``backend`` of the steps that
have one: a replay runs with it, not with ``"auto"``); the rest are
informational.

The history is mirrored to ``adata.uns["sclab"]["history"]`` as a single JSON
string (h5ad cannot store nested mixed-type lists), with long lists (e.g. the
obs names of a Keep/Drop selection) replaced by a summary
``{"__summary__": "list", "len": n, "sha256": "<16 hex chars>"}``. Summarized
entries can be displayed and compared but not replayed.

Pre-0.5 entries ``{"step_description": ..., "params": ...}`` are still accepted.
"""

import functools
import json
from datetime import datetime
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, packages_distributions, version

UNS_KEY = "sclab"
UNS_LIST_LIMIT = 50  # lists longer than this are summarized in adata.uns


def _json_default(value):
    if hasattr(value, "tolist"):  # pd.Index, np.ndarray, numpy scalars
        return value.tolist()
    return str(value)


def to_json(value):
    """Deep copy of ``value`` using JSON types only."""
    return json.loads(json.dumps(value, default=_json_default))


def compact(value):
    """Replace long lists by a ``{"__summary__": "list", "len", "sha256"}`` dict."""
    if isinstance(value, list) and len(value) > UNS_LIST_LIMIT:
        digest = sha256(json.dumps(value).encode()).hexdigest()[:16]
        return {"__summary__": "list", "len": len(value), "sha256": digest}
    if isinstance(value, list):
        return [compact(v) for v in value]
    if isinstance(value, dict):
        return {k: compact(v) for k, v in value.items()}
    return value


def is_summarized(value) -> bool:
    if isinstance(value, dict):
        return value.get("__summary__") == "list" or any(
            is_summarized(v) for v in value.values()
        )
    if isinstance(value, list):
        return any(is_summarized(v) for v in value)
    return False


@functools.cache
def _versions() -> dict:
    from ... import __version__

    versions = {"sclab": __version__}
    for package in ("scanpy", "anndata"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


@functools.cache
def _package_version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


@functools.cache
def _defining_distributions(module: str) -> tuple[str, ...]:
    return tuple(packages_distributions().get(module.partition(".")[0], ()))


def step_versions(step) -> dict:
    """Versions of the packages ``step`` declares (``Step.packages``) and of the
    distribution defining its class, unless that is sclab (installed ones only)."""
    names = list(getattr(step, "packages", ()))
    names += [
        d for d in _defining_distributions(type(step).__module__) if d != "sclab"
    ]
    found = {n: _package_version(n) for n in names}
    return {n: v for n, v in found.items() if v is not None}


def header_versions(entries: list[dict]) -> dict:
    """The versions a generated script's header lists: the last entry's
    ``versions``, then every entry's ``step_versions`` (later ones win)."""
    out = dict(next((e["versions"] for e in entries[::-1] if e.get("versions")), {}))
    for e in entries:
        out.update(e.get("step_versions") or {})
    return out


def make_entry(
    step: str,
    params: dict,
    status: str,
    error: str | None,
    shape_before,
    shape_after,
    step_versions: dict | None = None,
) -> dict:
    entry = {
        "step": step,
        "params": to_json(params),
        "status": status,
        "error": error,
        "time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "shape_before": None if shape_before is None else list(shape_before),
        "shape_after": list(shape_after),
        "versions": dict(_versions()),
    }
    if step_versions:
        entry["step_versions"] = step_versions
    return entry


def normalize_entry(entry: dict) -> dict:
    """Upgrade a pre-0.5 ``{step_description, params}`` entry."""
    if "step" in entry:
        return entry
    return {
        "step": entry["step_description"],
        "params": to_json(entry["params"]),
        "status": "success",
    }


def succeeded(history: list[dict]) -> list[dict]:
    return [e for e in history if e.get("status", "success") == "success"]


def entry_key(entry: dict) -> dict:
    """What identifies a step for comparison and hashing (uns-compacted)."""
    return compact({"step": entry["step"], "params": entry["params"]})


def history_hash(history: list[dict]) -> str:
    """The sha256 (hex) of the successful entries of ``history`` (a list of
    entries as ``Session.history()`` gives them), from each entry's step and
    params only: two histories that ran the same steps with the same params
    hash alike. A pinned view's ``history_hash`` is this hash of the steps
    that changed the data (``Processor.data_hash``)."""
    keys = [entry_key(e) for e in succeeded(history)]
    return sha256(json.dumps(keys, sort_keys=True).encode()).hexdigest()


def dumps_uns(history: list[dict]) -> str:
    return json.dumps([compact(e) for e in history])


def loads_uns(adata) -> list[dict]:
    history = adata.uns.get(UNS_KEY, {}).get("history")
    return [normalize_entry(e) for e in json.loads(history)] if history else []


def format_params(params: dict) -> str:
    """Compact one-line ``k=v`` rendering of step params; a selection's ``not``
    as ``not (lasso on UMAP \u00b7 leiden = 3)``."""
    from ._selection_code import SELECTION_KEYS, describe_selection  # circular

    parts = []
    for k, v in params.items():
        if k == "not" and isinstance(v, dict) and set(v) <= set(SELECTION_KEYS):
            try:
                parts.append(f"not ({describe_selection(v)})")
                continue
            except (AttributeError, TypeError):
                pass  # a failed step's malformed selection: shown as other dicts
        if isinstance(v, dict) and v.get("__summary__") == "list":
            v = f"list({v['len']})"
        elif isinstance(v, dict):  # e.g. the filters of a Keep/Drop selection
            v = format_params(v).join("{}")
        elif isinstance(v, list | tuple) and len(v) > 4:
            v = f"list({len(v)})"
        elif isinstance(v, list | tuple):
            v = ", ".join(map(str, v)).join("()")
        elif isinstance(v, float):
            v = f"{v:.6g}"  # slider floats like 1.0000000000000002
        elif v is None:
            v = "None"
        elif not isinstance(v, int | float | str):
            v = type(v).__name__
        parts.append(f"{k}={v}")
    return ", ".join(parts)
