"""Files a plugin offers for download: references, marker lists, models.

A plugin registers each file once, on import, by URL and sha256; :func:`get`
downloads it on first use into sclab's cache and returns its path::

    from sclab import resources

    resources.register(
        "panglaodb_markers",
        "https://example.org/panglaodb_markers.csv",
        "3f2a...",                      # sha256 of the file
        kind="markers",                 # offered by File params of this kind
        license="CC BY-NC 4.0",
        citation="franzen2019",         # a citation key: runs using it cite it
        description="PanglaoDB cell type markers",
    )
    path = resources.get("panglaodb_markers")

A step's :class:`~sclab.dataset.processor.schema.File` param of ``kind`` k
offers the resources of that kind: the dashboard's picker lists them, and
``step_schema`` / ``panel_state`` give them as the param's ``resources``.
A run on a resource's file records its name as ``<prefix>_resource``.

The cache: ``$SCLAB_CACHE_DIR``, else ``$XDG_CACHE_HOME/sclab``, else
``~/.cache/sclab``; a file is kept as ``resources/<sha256>/<filename>``.
"""

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import unquote, urlparse

from ._plugins import caller_package, put

__all__ = [
    "available",
    "cache_dir",
    "get",
    "is_cached",
    "name_of",
    "path",
    "register",
    "unregister",
]


@dataclass(frozen=True)
class Resource:
    name: str
    url: str
    sha256: str
    filename: str
    kind: str | None = None
    license: str | None = None
    citation: str | None = None
    description: str = ""
    size: int | None = None
    plugin: str | None = None


_registry: dict[str, Resource] = {}


def register(
    name: str,
    url: str,
    sha256: str,
    *,
    filename: str | None = None,
    kind: str | None = None,
    license: str | None = None,
    citation: str | None = None,
    description: str = "",
    size: int | None = None,
    plugin: str | None = None,
) -> None:
    """Offer the file at ``url`` as ``name``; nothing is downloaded until :func:`get`.

    ``sha256``: the file's hex digest, checked after the download.
    ``filename``: its name in the cache (default: the URL's last path part).
    ``kind``: the File params offering it (their ``kind``). ``license``,
    ``description`` and ``size`` (bytes) are shown to the user;
    ``citation``: a citation key (see :func:`sclab.citations.register`),
    recorded by a run that used the file, or a free text. ``plugin``: the
    registering package (default: the calling module's top-level package).

    The same registration again is a no-op; another one under ``name``
    raises ``ValueError``.
    """
    if plugin is None:
        plugin = caller_package()
    filename = filename or Path(unquote(urlparse(url).path)).name
    sha256 = sha256.lower()
    if len(sha256) != 64 or any(c not in "0123456789abcdef" for c in sha256):
        raise ValueError(f"Resource {name!r}: sha256 must be 64 hex digits")
    if not filename or Path(filename).name != filename:
        raise ValueError(f"Resource {name!r}: give a filename (no folders)")
    entry = Resource(
        name, url, sha256, filename, kind, license, citation, description, size, plugin
    )
    put(_registry, name, entry, "resource")


def unregister(name: str) -> None:
    """Forget the resource ``name`` (its cached file stays). ``KeyError`` if none."""
    del _registry[name]


def available(kind: str | None = None) -> list[dict]:
    """The registered resources (of ``kind``, if given), as dicts of
    :func:`register`'s arguments."""
    return [asdict(r) for r in _registry.values() if kind is None or r.kind == kind]


def choices(kind: str | None) -> list[dict]:
    """What a File param of ``kind`` offers: ``name``, ``description``,
    ``size``, ``license``, ``citation`` of each resource of that kind."""
    keys = ("name", "description", "size", "license", "citation")
    return [{k: r[k] for k in keys} for r in available(kind)] if kind else []


def cache_dir() -> Path:
    """``$SCLAB_CACHE_DIR``, else ``$XDG_CACHE_HOME/sclab``, else ``~/.cache/sclab``."""
    if path := os.environ.get("SCLAB_CACHE_DIR"):
        return Path(path)
    xdg = os.environ.get("XDG_CACHE_HOME")
    return (Path(xdg) if xdg else Path.home() / ".cache") / "sclab"


def _path(r: Resource) -> Path:
    return cache_dir() / "resources" / r.sha256 / r.filename


def path(name: str) -> str | None:
    """Where resource ``name``'s file is, or goes, in the cache (see the
    module doc), as text, without downloading it: e.g. to put a file fetched
    another way where :func:`get` finds it. None if ``name`` is not
    registered. :func:`is_cached` says whether the file is there."""
    return str(_path(_registry[name])) if name in _registry else None


def is_cached(name: str) -> bool:
    """Whether resource ``name``'s file is in the cache (:func:`get` then
    returns it without downloading). False if ``name`` is not registered."""
    return name in _registry and _path(_registry[name]).is_file()


def get(name: str, progress=None) -> Path:
    """The local path of resource ``name``, downloaded into the cache on
    first use (see the module doc) and its sha256 checked.

    ``progress(bytes_done, bytes_total)``: as in ``sclab._io.download``
    (``bytes_total`` None if unknown; not called in Pyodide). Raises
    ``KeyError`` for an unknown name, ``ValueError`` if the download's sha256
    differs (nothing is kept).
    """
    import sys
    import tempfile

    from ._io import _download_url, download, get_file_hash, suffix_of

    if name not in _registry:
        raise KeyError(f"No resource {name!r}; see sclab.resources.available()")
    r = _registry[name]
    path = _path(r)
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        if sys.platform == "emscripten":  # JS fetch into MEMFS, as read_adata
            got = _download_url(r.url, tmp)
        else:  # any file type: the URL's own suffix
            suffix = suffix_of(Path(unquote(urlparse(r.url).path)).name)
            got = download(r.url, tmp, progress, suffixes=(suffix,))
        if (sha256 := get_file_hash(got)) != r.sha256:
            raise ValueError(
                f"Resource {name!r}: the download from {r.url} has sha256 "
                f"{sha256}, not the registered {r.sha256}"
            )
        os.replace(got, path)
    return path


def name_of(path) -> str | None:
    """The registered resource whose cached file is ``path`` (where
    :func:`path` says it is or goes; symlinks resolved, the file need not be
    there), or None."""
    if not path:
        return None
    path = Path(path).resolve()
    return next((n for n, r in _registry.items() if _path(r).resolve() == path), None)


def cite(name: str, adata) -> None:
    """Record resource ``name``'s citation for ``adata``, if it is a known key."""
    from ._citations import REFERENCES, record_citations

    key = _registry[name].citation if name in _registry else None
    if key in REFERENCES:
        record_citations(adata, key)
