"""Dataset lineage: where a dataset came from, as a compact record in the AnnData.

The record (schema ``sclab.lineage/1``) is a JSON string in
``adata.uns["sclab"]["lineage"]``, so it travels with h5ad, zarr and
:func:`sclab.io.write_web_zarr` stores::

    {"schema": "sclab.lineage/1",
     "id": "urn:uuid:<uuid4>",               # the dataset entry, not its content
     "content_signature": "cs1:<sha256 hex>", # see content_signature()
     "signature_layer": "counts",            # or "X"
     "created": "2026-12-24T10:15:42Z",
     "sources": [{"id": "urn:sha256:<hex>", "file_sha256": "<hex>",
                  "file_name": "x.h5", "size": 123,
                  "content_signature": "cs1:...", "role": "raw"}],
     "derived_from": [{"id": "urn:uuid:...", "content_signature": "cs1:...",
                       "name": None, "relation": "merge_input",  # | "split_of" | "processed"
                       "steps": {"from": 1, "to": 4, "history_hash": "..."} or None,
                       "cells": {"label": "sample", "value": "A",
                                 "barcode": {"suffix": "-A"},
                                 "barcode_set": "sha256:<hex>"} or None}],
     "content_history": [{"content_signature": "cs1:...", "history_hash": "...",
                          "step": 3}],
     "activity": {"type": "load", "sclab_version": "..."}}  # | merge | split | save_as

The id follows the dataset entry: a new one is minted only when a raw file is
read (:func:`sclab.io.read_adata` of a file without a record), by
:func:`save_as`, by :func:`sclab.preprocess.merge_datasets` and by
:func:`sclab.preprocess.split_by_input`. QC, Keep / Drop, subsampling and
normalization keep the id: when they change the content signature, an entry
is appended to ``content_history`` (``step``: the index of the step history
entry, None before any) and ``content_signature`` updated. The signature is
recomputed after the steps that change the cells or genes (the shape) or
write the signature layer (as their ``Step.outputs`` declare), and by
:func:`refresh`. ``content_history`` starts with the signature the record
was created with. A signature is None where it is not computed yet (lazy
data over HTTP until :func:`sclab.io.load_x`; ``read_adata(...,
sign=False)`` until :func:`refresh`).

A ``save_as`` entry's ``steps``: the step history entries run under the
previous id (see :func:`save_as`).

``sources`` lists the raw files the content came from: the read file, carried
over by :func:`save_as` and gathered from the inputs by a merge (a split
part has none; its ``derived_from`` leads to them). An unhashable source (a
URL to a ``.zarr``) has ``id`` and ``file_sha256`` None.

Stdlib and numpy only (h5py / zarr for lazy data): it runs in Pyodide.
"""

import hashlib
import itertools
import json
import math
import re
import uuid
from datetime import datetime, timezone
from os import PathLike
from pathlib import Path

import numpy as np

__all__ = [
    "SCHEMA",
    "content_signature",
    "file_signature",
    "read",
    "refresh",
    "save_as",
    "to_prov",
    "validate",
]

SCHEMA = "sclab.lineage/1"
UNS_KEY, LINEAGE_KEY = "sclab", "lineage"  # adata.uns["sclab"]["lineage"]
SIGNATURE_LAYER = "counts"  # else X
RELATIONS = ("merge_input", "split_of", "processed")
ACTIVITIES = ("load", "merge", "split", "save_as")
PROV_NAMESPACE = "https://sclab.readthedocs.io/ns/lineage#"
_CHUNK = 1 << 22  # values per chunk of the signature's total
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_UUID_URN = re.compile(
    r"^urn:uuid:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)


# ---------------------------------------------------------------- signatures


def _signature_layer(adata) -> str:
    from ._io import _lazy_store

    store = _lazy_store(adata)
    if store is not None:
        return SIGNATURE_LAYER if SIGNATURE_LAYER in store.get("layers", {}) else "X"
    return SIGNATURE_LAYER if SIGNATURE_LAYER in adata.layers else "X"


def _chunks(adata, layer: str):
    """The stored values of X or ``layer`` as 1-D numpy chunks: a sparse
    matrix's ``data``, a dense one's rows; lazily read data in one pass over
    its store (as :func:`sclab.io.load_x` reads it)."""
    from scipy.sparse import issparse

    from ._io import _SPARSE, _lazy_store

    store = _lazy_store(adata)
    if store is not None:
        if layer == "X" and "X" not in store:  # no X: no values
            return
        elem = store["X"] if layer == "X" else store["layers"][layer]
        encoding = elem.attrs.get("encoding-type")
        arr = elem["data"] if encoding in _SPARSE else elem
        if encoding not in (*_SPARSE, "array"):
            raise ValueError(f"Cannot sign a {encoding!r} element ({layer})")
    else:
        M = adata.X if layer == "X" else adata.layers[layer]
        if M is None:
            return
        arr = M.data if issparse(M) else np.asarray(M)
    if arr.ndim == 0:
        yield np.asarray(arr).reshape(1)
        return
    rows = max(_CHUNK // max(int(np.prod(arr.shape[1:])), 1), 1)
    for start in range(0, arr.shape[0], rows):
        yield np.asarray(arr[start : start + rows]).ravel()


def _int_sum(c: np.ndarray) -> int:
    """Exact sum of integral values (int64 accumulation, guarding overflow)."""
    if c.size == 0:
        return 0
    if c.dtype.kind == "f":
        if np.abs(c).max() >= 2**53:  # beyond int64-safe: exact via Python ints
            return sum(int(v) for v in c.tolist())
        c = c.astype(np.int64)
    elif c.dtype.kind == "b":
        return int(np.count_nonzero(c))
    bound = int(max(abs(int(c.max())), abs(int(c.min()))))
    if bound * c.size < 2**63:
        return int(c.sum(dtype=np.int64))
    return sum(int(v) for v in c.tolist())


def _exact_floats(n: int):
    """``n`` (a Python int) as float64s summing exactly to it, for fsum."""
    while n:
        f = float(n)
        yield f
        n -= int(f)


def _integral(c: np.ndarray) -> bool:
    if c.dtype.kind in "biu":
        return True
    if c.dtype.kind != "f":
        return False
    return bool(np.isfinite(c).all()) and np.array_equal(c, np.trunc(c))


def _total(chunks) -> str:
    """The exact Python int sum if every value is integral, else
    ``repr(math.fsum(values))``: one pass over the chunks."""
    chunks = iter(chunks)
    exact = 0
    for c in chunks:
        if _integral(c):
            exact += _int_sum(c)
            continue
        rest = (x.astype(np.float64).tolist() for x in itertools.chain([c], chunks))
        values = itertools.chain(
            _exact_floats(exact), itertools.chain.from_iterable(rest)
        )
        try:
            return repr(math.fsum(values))
        except (ValueError, OverflowError):  # inf - inf, or a non-finite overflow
            return repr(float("nan"))
    return str(exact)


def _names_block(names) -> bytes:
    return "\n".join(sorted(map(str, names))).encode()


def content_signature(adata, layer: str | None = None) -> str:
    """The ``cs1`` content signature of ``adata``: ``"cs1:<sha256 hex>"``.

    The sha256 of ``b"cs1\\n<n_obs>\\n<n_vars>\\n"``, the sorted obs names
    joined by ``"\\n"`` (UTF-8), ``b"\\n\\0\\n"``, the sorted var names
    likewise, ``b"\\n\\0\\n"`` and the total of the signature layer (ASCII):
    the exact integer sum when every stored value is integral (also as
    floats, e.g. float32 counts), else ``repr(math.fsum(values))`` (exactly
    rounded, order-independent). The layer name is not hashed: the same
    values in X and in a counts layer sign alike.

    So the signature does not change with the order of the cells or genes,
    with a sparse or dense matrix, or with saving and reading the data again
    (h5ad, zarr, :func:`sclab.io.write_web_zarr`); it changes when cells,
    genes or the counts change.

    Parameters
    ----------
    adata : AnnData
        Also one read with ``read_adata(..., lazy=True)`` before
        :func:`sclab.io.load_x`: its values are read from the store in one
        chunked pass.
    layer : str, optional
        The layer to total; ``"X"`` for X. Default None: ``"counts"`` if
        present, else X.
    """
    layer = layer or _signature_layer(adata)
    h = hashlib.sha256(f"cs1\n{adata.n_obs}\n{adata.n_vars}\n".encode())
    h.update(_names_block(adata.obs_names))
    h.update(b"\n\0\n")
    h.update(_names_block(adata.var_names))
    h.update(b"\n\0\n")
    h.update(_total(_chunks(adata, layer)).encode())
    return "cs1:" + h.hexdigest()


def file_signature(source) -> dict:
    """``{"file_sha256", "size", "file_name"}`` of a file, streamed with hashlib.

    ``source``: a path, bytes (``bytes``, ``bytearray``, ``memoryview``) or a
    binary file object (read from its position to the end, then put back if
    it can seek). ``file_name`` is the path's (or the file object's ``name``)
    last component, for display only; None for bytes. A folder (a 10x mtx
    folder, a ``.zarr`` store): ``file_sha256`` is the sha256 of its manifest,
    one ``"<sha256>  <relative path>\\n"`` line per file in sorted order (as
    ``sha256sum`` prints it), ``size`` the bytes of its files.
    """
    if isinstance(source, (bytes, bytearray, memoryview)):
        data = memoryview(source).cast("B")
        return {
            "file_sha256": hashlib.sha256(data).hexdigest(),
            "size": data.nbytes,
            "file_name": None,
        }
    if isinstance(source, (str, PathLike)):
        path = Path(source)
        if path.is_dir():
            lines, size = [], 0
            for f in sorted(p for p in path.rglob("*") if p.is_file()):
                with open(f, "rb") as fh:
                    lines.append(
                        f"{hashlib.file_digest(fh, 'sha256').hexdigest()}  "
                        f"{f.relative_to(path).as_posix()}\n"
                    )
                size += f.stat().st_size
            digest = hashlib.sha256("".join(lines).encode()).hexdigest()
            return {"file_sha256": digest, "size": size, "file_name": path.name}
        with open(path, "rb") as fh:
            digest = hashlib.file_digest(fh, "sha256").hexdigest()
        return {
            "file_sha256": digest,
            "size": path.stat().st_size,
            "file_name": path.name,
        }
    start = source.tell() if source.seekable() else None
    h, size = hashlib.sha256(), 0
    while chunk := source.read(1 << 20):
        h.update(chunk)
        size += len(chunk)
    if start is not None:
        source.seek(start)
    name = getattr(source, "name", None)
    return {
        "file_sha256": h.hexdigest(),
        "size": size,
        "file_name": Path(name).name if isinstance(name, str) else None,
    }


def _barcode_set(barcodes) -> str:
    """``"sha256:<hex>"`` of the sorted barcodes joined by ``"\\n"`` (UTF-8)."""
    return "sha256:" + hashlib.sha256(_names_block(barcodes)).hexdigest()


# ---------------------------------------------------------------- the record


def read(adata) -> dict | None:
    """The lineage record of ``adata`` (a dict, see the module doc); None if
    it has none or it is not valid JSON."""
    raw = adata.uns.get(UNS_KEY, {}).get(LINEAGE_KEY)
    try:
        record = json.loads(raw) if raw else None
    except (TypeError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def _write(adata, record: dict) -> None:
    sclab = dict(adata.uns.get(UNS_KEY, {}))
    sclab[LINEAGE_KEY] = json.dumps(record)
    adata.uns[UNS_KEY] = sclab


def _history(adata) -> list[dict]:
    from .dataset.processor import _history

    return _history.loads_uns(adata)


def _history_hash(history: list[dict]) -> str:
    from .dataset.processor import _history

    return _history.history_hash(history)


def _now() -> str:
    return (
        datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    )


def _new_record(
    adata, activity: str, *, sources=(), derived_from=(), signature=True
) -> dict:
    """A record with a new id; ``signature=False``: content_signature None
    (lazy data over HTTP: filled by :func:`sclab.io.load_x`)."""
    from . import __version__

    layer = _signature_layer(adata)
    cs = content_signature(adata, layer) if signature else None
    history = _history(adata)
    return {
        "schema": SCHEMA,
        "id": f"urn:uuid:{uuid.uuid4()}",
        "content_signature": cs,
        "signature_layer": layer,
        "created": _now(),
        "sources": list(sources),
        "derived_from": list(derived_from),
        "content_history": [
            {
                "content_signature": cs,
                "history_hash": _history_hash(history),
                "step": len(history) - 1 if history else None,
            }
        ],
        "activity": {"type": activity, "sclab_version": __version__},
    }


def _signed(adata, record: dict | None) -> tuple[str | None, str]:
    """``(id, content_signature)`` of a dataset: its record's, the signature
    computed if the record has none; without a record, a new id (not stored)."""
    if record is None:
        return f"urn:uuid:{uuid.uuid4()}", content_signature(adata)
    return record["id"], record.get("content_signature") or content_signature(adata)


def _on_load(
    adata, path, file_sha256=None, file_name=None, *, signature=True, file_hash=True
) -> None:
    """:func:`sclab.io.read_adata`'s hook: a record for data read from a raw
    file; a record already there is kept (a re-open). ``file_hash=False``:
    the file is not hashed (``file_sha256`` None unless given)."""
    if read(adata) is not None:
        return
    if file_sha256 is not None and not (
        isinstance(file_sha256, str) and _HEX64.match(file_sha256.lower())
    ):
        raise ValueError(f"file_sha256 must be 64 hex digits, not {file_sha256!r}")
    local = not (isinstance(path, str) and path.startswith(("http://", "https://")))
    if file_sha256 is None and local and file_hash:
        sig = file_signature(path)
    else:
        sig = {"file_sha256": file_sha256, "size": None, "file_name": None}
        if local and Path(path).is_file():
            sig["size"] = Path(path).stat().st_size
    sha = sig["file_sha256"].lower() if sig["file_sha256"] else None
    name = file_name or sig["file_name"] or Path(str(path).rstrip("/")).name or None
    record = _new_record(adata, "load", signature=signature)
    record["sources"] = [
        {
            "id": f"urn:sha256:{sha}" if sha else None,
            "file_sha256": sha,
            "file_name": name,
            "size": sig["size"],
            "content_signature": record["content_signature"],
            "role": "raw",
        }
    ]
    _write(adata, record)


def _on_load_x(adata) -> None:
    """:func:`sclab.io.load_x`'s hook: sign data read lazily from a URL."""
    record = read(adata)
    if record is None or record.get("content_signature"):
        return
    _fill_signature(adata, record)


def _fill_signature(adata, record: dict) -> None:
    """Sign an unsigned record in place: its signature, the first
    ``content_history`` entry's and a load's source's, where None."""
    cs = content_signature(adata)
    record["content_signature"] = cs
    record["signature_layer"] = _signature_layer(adata)
    for entry in record.get("content_history", [])[:1]:
        entry["content_signature"] = entry["content_signature"] or cs
    if record["activity"]["type"] == "load":
        for s in record.get("sources", [])[:1]:
            s["content_signature"] = s["content_signature"] or cs
    _write(adata, record)


def _update(adata, record: dict, history: list[dict]) -> dict:
    layer = _signature_layer(adata)
    cs = content_signature(adata, layer)
    if cs != record.get("content_signature"):
        record.setdefault("content_history", []).append(
            {
                "content_signature": cs,
                "history_hash": _history_hash(history),
                "step": len(history) - 1 if history else None,
            }
        )
        record["content_signature"] = cs
    record["signature_layer"] = layer
    _write(adata, record)
    return record


def _writes_signature_layer(step, params: dict, adata, layer: str) -> bool:
    outputs = getattr(step, "outputs", None)
    if outputs is None:  # filter_rows, apply_label, column edits: the shape tells
        return False
    try:
        declared = list(outputs(params, adata) or ())
    except Exception:  # unknown: assume it does
        return True
    for record in declared:
        location = record.get("location") or {}
        if layer == "X" and "X" in location:
            return True
        keys = location.get("layers") or []
        if layer in ([keys] if isinstance(keys, str) else keys):
            return True
    return False


def _after_step(adata, step, entry: dict, shape_before, history: list[dict]) -> None:
    """The processor's hook after a successful step: the signature again if
    the step changed the shape or wrote the signature layer (an unknown step,
    e.g. a host's own entry, may have: always). Lazy data without a signature
    keeps none (signing would read the whole store)."""
    from ._io import _lazy_store

    record = read(adata)
    if record is None:
        return
    if record.get("content_signature") is None and _lazy_store(adata) is not None:
        return  # unsigned lazy data (read_adata(sign=False)): no full read here
    changed = (
        shape_before is None
        or tuple(shape_before) != tuple(adata.shape)
        or step is None
        or _writes_signature_layer(
            step, entry.get("params") or {}, adata, record.get("signature_layer") or "X"
        )
    )
    if changed:
        _update(adata, record, history)


def _shift_steps(adata, n: int) -> None:
    """Shift the record's step indices by ``n`` (history entries put before)."""
    record = read(adata)
    if not n or record is None:
        return
    for e in record.get("content_history", []):
        if e.get("step") is not None:
            e["step"] += n
    for d in record.get("derived_from", []):
        if d.get("steps"):
            d["steps"]["from"] += n
            d["steps"]["to"] += n
    _write(adata, record)


def refresh(adata) -> dict | None:
    """Recompute the content signature of ``adata`` now (e.g. after changing
    it outside sclab's steps). If it changed, a ``content_history`` entry is
    appended (``step``: the last step history entry). A record without a
    signature (``read_adata(..., sign=False)``) gets it in place: also its
    first ``content_history`` entry's and, for a load, its source's, where
    None. Lazily read data is read from its store in one chunked pass.
    Returns the record; None (nothing written) if ``adata`` has none."""
    record = read(adata)
    if record is None:
        return None
    if record.get("content_signature") is None:
        _fill_signature(adata, record)
    return _update(adata, record, _history(adata))


def save_as(adata, name: str | None = None) -> dict:
    """Make ``adata`` a new dataset entry, as an app's "Save as" does: a new
    id, activity ``"save_as"``, and a ``derived_from`` entry (relation
    ``"processed"``) to the previous id and its signature (refreshed first).
    ``name``: the display name of the dataset it is saved from, recorded in
    that entry. The sources are carried over. Without a record, the new one
    derives from nothing. Returns the new record.

    The entry's ``steps`` are the step history entries run under the
    previous id: ``from`` the first entry after the one its id was made at
    (its first ``content_history`` entry's ``step`` + 1; 0 if that is None:
    the start of the history), ``to`` the last entry, and ``history_hash``
    the hash of the whole history (as ``content_history`` entries have it).
    None if no entry was run under the previous id."""
    old = refresh(adata)
    derived = []
    if old is not None:
        history = _history(adata)
        made_at = (old.get("content_history") or [{}])[0].get("step")
        first, last = 0 if made_at is None else made_at + 1, len(history) - 1
        steps = None
        if first <= last:
            steps = {"from": first, "to": last, "history_hash": _history_hash(history)}
        derived.append(
            {
                "id": old["id"],
                "content_signature": old["content_signature"],
                "name": name,
                "relation": "processed",
                "steps": steps,
                "cells": None,
            }
        )
    record = _new_record(
        adata,
        "save_as",
        sources=old.get("sources", []) if old else [],
        derived_from=derived,
    )
    _write(adata, record)
    return record


def _union_sources(records) -> list[dict]:
    out, seen = [], set()
    for r in records:
        for s in (r or {}).get("sources", []):
            key = s.get("id") or (s.get("file_name"), s.get("size"))
            if key not in seen:
                seen.add(key)
                out.append(s)
    return out


# ---------------------------------------------------------------- validation


def validate(record) -> list[str]:
    """The problems of a lineage record against schema ``sclab.lineage/1``;
    ``[]``: valid."""
    if not isinstance(record, dict):
        return ["the record is not a JSON object"]
    problems = []

    def check(ok, message):
        if not ok:
            problems.append(message)

    def sig(value, where, nullable=True):
        ok = (value is None and nullable) or (
            isinstance(value, str)
            and value.startswith("cs1:")
            and bool(_HEX64.match(value[4:]))
        )
        check(ok, f"{where}: content_signature must be 'cs1:<64 hex>'")

    def urn(value, where):
        check(
            value is None or (isinstance(value, str) and bool(_UUID_URN.match(value))),
            f"{where}: id must be 'urn:uuid:<uuid>'",
        )

    check(record.get("schema") == SCHEMA, f"schema must be {SCHEMA!r}")
    check(
        isinstance(record.get("id"), str) and bool(_UUID_URN.match(record["id"])),
        "id must be 'urn:uuid:<uuid>'",
    )
    sig(record.get("content_signature"), "record")
    check(
        record.get("signature_layer") is None
        or isinstance(record["signature_layer"], str),
        "signature_layer must be a string",
    )
    check(isinstance(record.get("created"), str), "created must be an ISO-8601 string")
    for key in ("sources", "derived_from", "content_history"):
        check(isinstance(record.get(key), list), f"{key} must be a list")
    for i, s in enumerate(record.get("sources") or []):
        where = f"sources[{i}]"
        if not isinstance(s, dict):
            problems.append(f"{where} must be an object")
            continue
        sha = s.get("file_sha256")
        check(
            sha is None or (isinstance(sha, str) and bool(_HEX64.match(sha))),
            f"{where}: file_sha256 must be 64 hex digits",
        )
        check(
            s.get("id") == (f"urn:sha256:{sha}" if sha else None),
            f"{where}: id must be 'urn:sha256:<file_sha256>'",
        )
        check(
            s.get("size") is None or isinstance(s["size"], int),
            f"{where}: size must be an int",
        )
        check(
            s.get("file_name") is None or isinstance(s["file_name"], str),
            f"{where}: file_name must be a string",
        )
        check(isinstance(s.get("role"), str), f"{where}: role must be a string")
        sig(s.get("content_signature"), where)
    for i, d in enumerate(record.get("derived_from") or []):
        where = f"derived_from[{i}]"
        if not isinstance(d, dict):
            problems.append(f"{where} must be an object")
            continue
        urn(d.get("id"), where)
        sig(d.get("content_signature"), where)
        check(
            d.get("relation") in RELATIONS,
            f"{where}: relation must be one of {RELATIONS}",
        )
        steps = d.get("steps")
        check(
            steps is None
            or (
                isinstance(steps, dict)
                and isinstance(steps.get("from"), int)
                and isinstance(steps.get("to"), int)
                and isinstance(steps.get("history_hash"), str)
            ),
            f"{where}: steps must be null or {{from, to, history_hash}}",
        )
        cells = d.get("cells")
        check(
            cells is None
            or (isinstance(cells, dict) and isinstance(cells.get("label"), str)),
            f"{where}: cells must be null or an object with a label",
        )
    for i, e in enumerate(record.get("content_history") or []):
        where = f"content_history[{i}]"
        if not isinstance(e, dict):
            problems.append(f"{where} must be an object")
            continue
        sig(e.get("content_signature"), where)
        check(
            isinstance(e.get("history_hash"), str),
            f"{where}: history_hash must be a string",
        )
        check(
            e.get("step") is None or isinstance(e["step"], int),
            f"{where}: step must be an int",
        )
    activity = record.get("activity")
    check(
        isinstance(activity, dict) and activity.get("type") in ACTIVITIES,
        f"activity.type must be one of {ACTIVITIES}",
    )
    return problems


# ---------------------------------------------------------------- W3C PROV


def _local(value: str | None) -> str:
    return (value or "unknown").rsplit(":", 1)[-1]


def to_prov(adata_or_record) -> dict:
    """The lineage record (of an AnnData, or the record itself) as a W3C
    PROV-JSON document (https://www.w3.org/submissions/prov-json/).

    Entities: each state of a dataset (``sclab:ds-<uuid>-<first 16 hex of
    its signature>``: this dataset's ``content_history`` states and the
    ``derived_from`` datasets, so documents of related records share
    identifiers) and each source file (``sclab:file-<sha256>``). Activities:
    the record's creation (``sclab:<load|merge|split|save_as>-<uuid>``) and
    each ``content_history`` change (``sclab:step-<uuid>-<i>``). Relations:
    ``used``, ``wasGeneratedBy`` and ``wasDerivedFrom``. The ``sclab:``
    prefix names everything; the original ids and signatures are attributes.
    """
    record = (
        adata_or_record if isinstance(adata_or_record, dict) else read(adata_or_record)
    )
    if record is None:
        raise ValueError("No lineage record")
    uid = _local(record["id"])
    doc = {
        "prefix": {"sclab": PROV_NAMESPACE},
        "entity": {},
        "activity": {},
        "used": {},
        "wasGeneratedBy": {},
        "wasDerivedFrom": {},
    }
    n = itertools.count(1)

    def qtype(name):
        return {"$": f"sclab:{name}", "type": "xsd:QName"}

    def state(id_, cs, name=None):
        key = f"sclab:ds-{_local(id_)}-{(cs or 'cs1:unsigned')[4:20]}"
        entity = {
            "prov:type": qtype("DatasetState"),
            "sclab:dataset": id_ or "unknown",
            "sclab:content_signature": cs or "unsigned",
        }
        if name:
            entity["prov:label"] = name
        doc["entity"].setdefault(key, entity)
        return key

    def relation(kind, **props):
        doc[kind][f"_:{kind}{next(n)}"] = {
            f"prov:{k}": v for k, v in props.items() if v
        }

    created = record.get("activity", {}).get("type", "load")
    creation = f"sclab:{created}-{uid}"
    doc["activity"][creation] = {
        "prov:type": qtype(created),
        "prov:endTime": record.get("created"),
        "sclab:sclab_version": record.get("activity", {}).get("sclab_version")
        or "unknown",
    }
    history = record.get("content_history") or [
        {
            "content_signature": record.get("content_signature"),
            "history_hash": None,
            "step": None,
        }
    ]
    first = state(record["id"], history[0]["content_signature"])
    relation(
        "wasGeneratedBy", entity=first, activity=creation, time=record.get("created")
    )
    for s in record.get("sources", []):
        key = f"sclab:file-{s.get('file_sha256') or _local(s.get('file_name'))}"
        entity = {
            "prov:type": qtype("SourceFile"),
            "sclab:role": s.get("role") or "raw",
        }
        for attr in ("file_name", "file_sha256", "size", "content_signature"):
            if s.get(attr) is not None:
                entity[f"sclab:{attr}"] = s[attr]
        doc["entity"].setdefault(key, entity)
        if created == "load":
            relation("used", activity=creation, entity=key)
            relation(
                "wasDerivedFrom",
                generatedEntity=first,
                usedEntity=key,
                activity=creation,
            )
    for d in record.get("derived_from", []):
        parent = state(d.get("id"), d.get("content_signature"), d.get("name"))
        relation("used", activity=creation, entity=parent)
        props = {}
        if d.get("steps"):
            props = {
                "sclab:steps_from": d["steps"]["from"],
                "sclab:steps_to": d["steps"]["to"],
                "sclab:history_hash": d["steps"]["history_hash"],
            }
        if d.get("cells"):
            props["sclab:cells"] = (
                f"{d['cells'].get('label')}={d['cells'].get('value')}"
            )
        key = f"_:wasDerivedFrom{next(n)}"
        doc["wasDerivedFrom"][key] = {
            "prov:generatedEntity": first,
            "prov:usedEntity": parent,
            "prov:activity": creation,
            "prov:type": qtype(d.get("relation")),
            **props,
        }
    previous = first
    for i, e in enumerate(history[1:], 1):
        activity = f"sclab:step-{uid}-{i}"
        doc["activity"][activity] = {
            "prov:type": qtype("step"),
            "sclab:history_hash": e.get("history_hash") or "unknown",
        }
        if e.get("step") is not None:
            doc["activity"][activity]["sclab:step"] = e["step"]
        current = state(record["id"], e["content_signature"])
        relation("used", activity=activity, entity=previous)
        relation("wasGeneratedBy", entity=current, activity=activity)
        relation(
            "wasDerivedFrom",
            generatedEntity=current,
            usedEntity=previous,
            activity=activity,
        )
        previous = current
    return {k: v for k, v in doc.items() if v}
