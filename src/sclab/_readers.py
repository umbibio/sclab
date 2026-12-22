"""File readers plugins register (``sclab.io.register_reader``). Standard
library only: plugins register on import."""

from dataclasses import dataclass, field
from typing import Callable

from ._plugins import caller_package

# what sclab reads itself: read_adata (besides mtx folders) and read_table
ADATA_SUFFIXES = (".h5", ".h5ad", ".zarr")
TABLE_SUFFIXES = (".csv", ".tsv", ".txt", ".xlsx", ".csv.gz", ".tsv.gz", ".txt.gz")
BUILTIN = {"adata": ADATA_SUFFIXES, "table": TABLE_SUFFIXES}
# the format names readers() gives sclab's own suffixes
_LABELS = {
    ".h5": "10x Genomics HDF5",
    ".h5ad": "AnnData HDF5",
    ".zarr": "AnnData Zarr",
    ".csv": "CSV",
    ".tsv": "TSV",
    ".txt": "TSV",
    ".xlsx": "Excel",
}


@dataclass(frozen=True)
class Reader:
    path: str  # module:qualname of fn: a module reload re-registers the same reader
    label: str
    plugin: str | None
    fn: Callable = field(compare=False)


_readers: dict[str, dict[str, Reader]] = {"adata": {}, "table": {}}


def _suffixes(suffixes, kind: str) -> tuple[str, ...]:
    if kind not in BUILTIN:
        raise ValueError(f"kind must be 'adata' or 'table', not {kind!r}")
    suffixes = (suffixes,) if isinstance(suffixes, str) else tuple(suffixes)
    if not suffixes or not all(isinstance(s, str) and s[:1] == "." for s in suffixes):
        raise ValueError(f"Suffixes start with '.', e.g. '.foo': {suffixes!r}")
    return tuple(s.lower() for s in suffixes)


def register_reader(
    suffixes: str | tuple[str, ...],
    fn: Callable,
    *,
    kind: str = "adata",
    label: str | None = None,
    plugin: str | None = None,
) -> None:
    """Read files ending in ``suffixes`` (e.g. ``".loom"`` or ``(".foo",
    ".foo.gz")``, any case) with ``fn``.

    ``kind="adata"``: ``fn(path) -> AnnData``, used by ``read_adata`` (and
    the dashboard's data loader; a URL is downloaded first). ``kind="table"``:
    ``fn(path, **kwargs) -> pandas.DataFrame``, used wherever sclab reads an
    obs/var table (``read_table``: Attach Metadata, scType markers); kwargs
    are ``read_table``'s (e.g. ``nrows=0`` for the header only), which a
    reader may ignore; ``read_table`` makes its ``on`` column text. File
    params accepting ``"table"`` then offer the suffixes too.

    ``label``: a name for the format (default: the function's name).
    ``plugin``: default the calling module's top-level package. A suffix sclab
    reads itself, or one another reader has, raises ``ValueError``; the same
    reader again (also after a module reload) replaces it.
    """
    if plugin is None:
        plugin = caller_package()
    suffixes = _suffixes(suffixes, kind)
    path = f"{fn.__module__}:{fn.__qualname__}"
    entry = Reader(path, label or fn.__name__, plugin, fn)
    for s in suffixes:  # all checked before any is set
        if s in BUILTIN[kind]:
            raise ValueError(f"Cannot register a {kind} reader for {s!r}: sclab's own")
        if (old := _readers[kind].get(s, entry)) != entry:
            raise ValueError(
                f"Cannot register a {kind} reader for {s!r}: {old.label!r} "
                f"({old.plugin}) reads it; unregister_reader it first"
            )
    for s in suffixes:
        _readers[kind][s] = entry


def unregister_reader(suffixes: str | tuple[str, ...], *, kind: str = "adata") -> None:
    """Forget the readers of ``suffixes``. ``KeyError`` if one has none."""
    for s in _suffixes(suffixes, kind):
        del _readers[kind][s]


def reader_for(name: str, kind: str) -> Reader | None:
    """The registered reader of the file ``name`` (longest suffix first), or None."""
    name = str(name).lower()
    found = [s for s in _readers[kind] if name.endswith(s)]
    return _readers[kind][max(found, key=len)] if found else None


def table_suffixes() -> tuple[str, ...]:
    """sclab's table suffixes, then the registered table readers'."""
    return (*TABLE_SUFFIXES, *_readers["table"])


def adata_suffixes() -> tuple[str, ...]:
    """``read_adata``'s file suffixes (not mtx folders), then the registered ones."""
    return (*ADATA_SUFFIXES, *_readers["adata"])


def readers(kind: str = "adata") -> list[dict]:
    """The file types sclab reads, sclab's own first, then the registered
    readers': ``[{suffix, label, plugin}]``, ``plugin`` "sclab" for sclab's
    own (and the registering package, or None, for the others).

    ``kind``: "adata" (what ``read_adata`` reads; 10x mtx folders are not
    listed) or "table" (what ``read_table`` reads); another raises
    ``ValueError``.
    """
    if kind not in BUILTIN:
        raise ValueError(f"kind must be 'adata' or 'table', not {kind!r}")
    own = [
        {"suffix": s, "label": _LABELS[s.removesuffix(".gz")], "plugin": "sclab"}
        for s in BUILTIN[kind]
    ]
    return own + [
        {"suffix": s, "label": r.label, "plugin": r.plugin}
        for s, r in _readers[kind].items()
    ]
