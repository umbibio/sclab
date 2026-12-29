"""Citation keys a plugin adds for its methods.

Register the key before decorating with ``@cites`` (which checks its keys)::

    from sclab import citations
    from sclab._citations import cites

    citations.register("myplugin2025", '''@article{myplugin2025,
      author = {Doe, Jane and Roe, Richard},
      title = {{MyPlugin}: a method},
      journal = {Bioinformatics}, year = {2025}, doi = {10.1000/xyz}
    }''')

    @cites("myplugin2025")
    def my_method(adata): ...

The key then renders everywhere sclab's own do: the citations panel,
``sclab.active_citations`` (text, BibTeX, RIS, dict) and ``citation(key)``.
"""

import re
from copy import deepcopy

from . import _citations
from ._plugins import caller_package

__all__ = ["register", "registered", "unregister"]

KINDS = ("article", "preprint", "software")
FIELDS = ("use", "kind", "authors", "title", "journal", "year")  # required
OPTIONAL = ("volume", "issue", "pages", "doi", "url")

_registered: dict[str, str | None] = {}  # key -> plugin
_FIELD = re.compile(r"\s*,?\s*(\w+)\s*=\s*")  # a BibTeX field's "name ="


def register(key: str, entry: "str | dict", *, plugin: str | None = None) -> None:
    """Add the reference ``key``, so ``@cites(key)`` records it.

    ``entry``: a BibTeX entry (its own key is ignored; ``use`` is the title),
    or a dict as ``sclab._citations.REFERENCES`` holds: ``use`` (what it is
    cited for), ``kind`` ("article", "preprint" or "software"), ``authors``
    (``(family, given)`` pairs), ``title``, ``journal``, ``year``, and
    optionally ``volume``, ``issue``, ``pages``, ``doi``, ``url`` (one of
    ``doi`` and ``url`` is required). ``plugin``: default the calling
    module's top-level package.

    The same entry again is a no-op; another one under ``key`` (also one of
    sclab's) raises ``ValueError``.
    """
    if plugin is None:
        plugin = caller_package()
    entry = _checked(_from_bibtex(entry) if isinstance(entry, str) else dict(entry))
    old = _citations.REFERENCES.get(key, entry)
    if {k: v for k, v in old.items() if v} != entry:  # sclab's have some None
        raise ValueError(
            f"Cannot register citation {key!r}: another entry has that key "
            f"({old['title']!r}); choose another key"
        )
    if key not in _citations.REFERENCES:
        _registered[key] = plugin
    _citations.REFERENCES[key] = entry


def registered() -> dict[str, dict]:
    """The references :func:`register` added (not sclab's own), by key, each
    in the dict format ``register`` takes (copies)."""
    return {key: deepcopy(_citations.REFERENCES[key]) for key in _registered}


def unregister(key: str) -> None:
    """Remove a key :func:`register` added. ``KeyError`` for sclab's own or unknown."""
    del _registered[key]
    del _citations.REFERENCES[key]


def _checked(entry: dict) -> dict:
    if unknown := [k for k in entry if k not in FIELDS + OPTIONAL]:
        raise ValueError(f"Unknown citation fields {unknown}")
    if missing := [k for k in FIELDS if not entry.get(k)]:
        raise ValueError(f"A citation needs {missing}")
    if not (entry.get("doi") or entry.get("url")):
        raise ValueError("A citation needs a doi or a url")
    if entry["kind"] not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, not {entry['kind']!r}")
    authors = [tuple(a) for a in entry["authors"]]
    if not all(len(a) == 2 and all(isinstance(n, str) for n in a) for a in authors):
        raise ValueError("authors: (family, given) pairs")
    entry["authors"] = authors
    entry["year"] = int(entry["year"])
    return {k: entry[k] for k in FIELDS + OPTIONAL if entry.get(k)}


def _bibtex_fields(body: str) -> dict[str, str]:
    """``name = {value}`` / ``"value"`` / bare fields, braces nested."""
    fields, i = {}, 0
    while m := _FIELD.match(body, i):
        name, i = m.group(1).lower(), m.end()
        if body[i : i + 1] == "{":
            depth, j = 0, i
            for j in range(i, len(body)):
                depth += {"{": 1, "}": -1}.get(body[j], 0)
                if depth == 0:
                    break
            value, i = body[i + 1 : j], j + 1
        elif body[i : i + 1] == '"':
            j = body.index('"', i + 1)
            value, i = body[i + 1 : j], j + 1
        else:
            value = re.match(r"[^,\s}]*", body[i:]).group()
            i += len(value)
        fields[name] = " ".join(value.replace("{", "").replace("}", "").split())
    return fields


def _from_bibtex(text: str) -> dict:
    m = re.fullmatch(r"\s*@(\w+)\s*\{\s*[^,\s]+\s*,(.*)\}\s*", text, flags=re.S)
    if not m:
        raise ValueError("Not a BibTeX entry: @type{key, field = {value}, ...}")
    kind, f = m.group(1).lower(), _bibtex_fields(m.group(2))
    authors = []
    for name in re.split(r"\s+and\s+", f.get("author", "")):
        family, comma, given = name.partition(",")
        if not comma:  # "Given Family"
            *first, family = name.split() or [""]
            given = " ".join(first)
        authors.append((family.strip(), given.strip()))
    source = ("journal", "booktitle", "howpublished", "publisher", "archiveprefix")
    return {
        "use": f.get("title"),
        "kind": {"misc": "software", "software": "software", "manual": "software"}.get(
            kind, "preprint" if kind == "unpublished" else "article"
        ),
        "authors": authors if f.get("author") else [],
        "title": f.get("title"),
        "journal": next((f[k] for k in source if f.get(k)), None),
        "year": f.get("year"),
        "volume": f.get("volume"),
        "issue": f.get("number"),
        "pages": (f.get("pages") or "").replace("--", "-") or None,
        "doi": f.get("doi"),
        "url": f.get("url"),
    }
