"""Python code that reproduces a step history (the History tab's script).

Each successful history entry (see :mod:`._history`) becomes one block: a
``# <step>`` comment line and the library calls the step made, with the params
it actually used. The code comes from, in this order:

1. a function registered with :func:`register_step_codegen` for the step name,
   ``fn(params) -> str | None`` (for steps that are not
   :class:`~.step.ProcessorStepBase` subclasses, e.g. ``add_step_func`` steps);
2. the step's ``to_code(params)`` method.

``None`` means the step does not change the data (e.g. a plot): the entry is
skipped. A step with neither gets a ``# <step>: no code available`` comment.

Before a generator sees them, params equal to the dashboard's counts layer or
batch key are replaced by the variable names ``counts_layer`` / ``batch_key``
(a :class:`Name`), which the script header defines. Use :func:`call` to render
a function call with explicit keyword arguments.

A block may start with plain ``import x`` / ``from x import y`` lines: they are
moved to the script's imports at the top (once each). The helpers are public as
:mod:`sclab.dataset.processor.codegen`.
"""

import json
import re
from typing import Callable

from ..._io import _format_implied, _format_suffix
from . import _history
from ._column_edit import (
    add_column_code,
    drop_columns_code,
    set_categories_code,
    to_categorical_code,
)
from ._selection_code import apply_label_code, filter_rows_code

LOAD_PLACEHOLDER = "adata = ...  # load your data here"
MAX_LINE = 88

_CODEGEN: dict[str, Callable[[dict], str | None]] = {}
_NOT_SET = object()  # history_to_code's counts_layer default (None: no raw counts)

# params whose value, if it equals the header variable's, is rendered as the name
_VARIABLE_KEYS = {
    "counts_layer": "counts_layer",
    "layer": "counts_layer",
    "batch_key": "batch_key",
}


def register_step_codegen(step: str, fn: Callable[[dict], str | None]) -> None:
    """Register ``fn(params) -> str | None`` as the code generator of ``step``."""
    _CODEGEN[step] = fn


class Name(str):
    """A variable name; :func:`literal` renders it unquoted, so
    ``call("f", Name("x"))`` is ``f(x)``."""


ADATA = Name("adata")
"""The script's dataset variable: ``call("sc.pp.log1p", ADATA)`` is
``sc.pp.log1p(adata)``."""


def literal(value) -> str:
    """Python source for a JSON-type ``value`` (double-quoted strings)."""
    if isinstance(value, Name):
        return str(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return "[" + ", ".join(map(literal, value)) + "]"
    if isinstance(value, tuple):
        return "(" + ", ".join(map(literal, value)) + ("," * (len(value) == 1)) + ")"
    if isinstance(value, dict):
        items = (f"{literal(k)}: {literal(v)}" for k, v in value.items())
        return "{" + ", ".join(items) + "}"
    return repr(value)


def call(func: str, *args, **kwargs) -> str:
    """``func(arg, ..., key=value, ...)``, one argument per line if long."""
    parts = [*map(literal, args), *(f"{k}={literal(v)}" for k, v in kwargs.items())]
    line = f"{func}({', '.join(parts)})"
    if len(line) <= MAX_LINE:
        return line
    return "\n".join([f"{func}(", *(f"    {p}," for p in parts), ")"])


def _merge_code(params: dict) -> str:
    """The merge of a Workspace dataset; ``adatas`` holds its parents by name."""
    keys = ("join", "label", "counts_layer", "equalize_depth", "random_state")
    kwargs = {k: params[k] for k in keys}
    return "adata = " + call(
        "sclab.preprocess.merge_datasets", Name("adatas"), **kwargs
    )


def _drop_embeddings_code(params: dict) -> str | None:
    keys = dict.fromkeys(params["keys"])
    return "\n".join(f"del adata.obsm[{literal(k)}]" for k in keys) or None


register_step_codegen("filter_rows", filter_rows_code)
register_step_codegen("apply_label", apply_label_code)
register_step_codegen("drop_columns", drop_columns_code)
register_step_codegen("add_column", add_column_code)
register_step_codegen("set_categories", set_categories_code)
register_step_codegen("to_categorical", to_categorical_code)
register_step_codegen("drop_embeddings", _drop_embeddings_code)
register_step_codegen("load", lambda params: None)  # the script's load line
register_step_codegen("merge", _merge_code)
_SCLAB_CODEGEN = dict(_CODEGEN)  # sclab's own, above: they stay


def unregister_step_codegen(step: str) -> None:
    """Remove the generator :func:`register_step_codegen` set for ``step``.

    One that replaced sclab's own gives sclab's back. ``KeyError`` if ``step``
    has no generator other than sclab's.
    """
    own = _SCLAB_CODEGEN.get(step)
    if _CODEGEN.get(step) is own:  # none, or sclab's
        raise KeyError(f"No registered code generator for step {step!r}")
    if own is None:
        del _CODEGEN[step]
    else:
        _CODEGEN[step] = own


def _entry_code(entry: dict, steps: dict, variables: dict, used: set) -> str | None:
    from .step import ProcessorStepBase

    name, params = entry["step"], dict(entry["params"])
    names = set()
    for key, var in _VARIABLE_KEYS.items():
        value = variables.get(var, _NOT_SET)
        if value is None and key != var:  # counts_layer None: not every None layer
            continue
        if key in params and params[key] == value:
            params[key] = Name(var)
            names.add(var)

    if refs := _history.unresolved_gene_sets(params):
        return f"# {name}: gene sets {refs} are not in the data, no code available"

    fn = _CODEGEN.get(name)
    if fn is None:
        to_code = getattr(steps.get(name), "to_code", None)
        if to_code is None or to_code.__func__ is ProcessorStepBase.to_code:
            return f"# {name}: no code available for this step"
        if _history.is_summarized(params):
            return f"# {name}: params were summarized in adata.uns, no code available"
        fn = to_code
    try:
        code = fn(params)
    except Exception as e:  # e.g. an old entry lacking a param: keep the script
        return f"# {name}: code generation failed ({type(e).__name__}: {e})"
    if code is None:
        return None
    used.update(n for n in names if re.search(rf"\b{n}\b", code))
    return f"# {name}\n{code}"


def _load_line(
    source: str | None,
    history: list[dict] = (),
    max_barcodes: int | None = None,
    *,
    source_format: str | None = None,
) -> str:
    """The script's load line; ``history``'s "load" entry may add a comment and
    its ``max_barcodes`` (else the argument's, if any). ``format=`` only if
    ``read_adata`` would not read ``source`` as ``source_format`` without it."""
    if source_format is not None:
        _format_suffix(source_format)  # ValueError, as read_adata
    if source is None:
        return LOAD_PLACEHOLDER
    load = history[0]["params"] if history and history[0]["step"] == "load" else {}
    max_barcodes = load.get("max_barcodes", max_barcodes)
    kwargs = {"max_barcodes": max_barcodes} if max_barcodes else {}
    if source_format is not None and not _format_implied(str(source), source_format):
        kwargs["format"] = source_format
    line = f"adata = {call('sclab.io.read_adata', str(source), **kwargs)}"
    if load.get("uploaded"):
        line += "  # uploaded through the dashboard and saved to this file"
    return line


def _imports(code: str) -> list[str]:
    imports = []
    if re.search(r"\bnp\.", code):
        imports.append("import numpy as np")
    if re.search(r"\bpd\.", code):
        imports.append("import pandas as pd")
    if re.search(r"\bsc\.", code):
        imports.append("import scanpy as sc")
    modules = re.findall(r"\b(sclab(?:\.\w+)+)\.\w+\(", code)
    imports += [f"import {m}" for m in sorted(set(modules))]
    return imports


_BLOCK_IMPORTS = re.compile(
    r"^(# [^\n]*\n)((?:(?:import \S+(?: as \w+)?|from (?!__future__)\S+ import \w+"
    r"(?: as \w+)?(?:, \w+(?: as \w+)?)*)\n)+)",
    re.MULTILINE,
)


def hoist_imports(body: str) -> tuple[list[str], str]:
    """Move the plain import lines that start a block (right after its ``# name``
    comment) out of ``body``: ``(imports in order, the body without them)``."""
    found: list[str] = []

    def take(m: re.Match) -> str:
        found.extend(m.group(2).splitlines())
        return m.group(1)

    return found, _BLOCK_IMPORTS.sub(take, body)


def script_imports(setup_and_body: str, hoisted: list[str] = ()) -> list[str]:
    """The script's import lines: those its code needs, then ``hoisted``, once each."""
    return list(dict.fromkeys([*_imports(setup_and_body), *hoisted]))


def history_to_code(
    history: list[dict],
    *,
    steps: dict | None = None,
    header: bool = True,
    source: str | None = None,
    counts_layer: str | None = _NOT_SET,
    batch_key: str | None = None,
    max_barcodes: int | None = None,
    source_format: str | None = None,
) -> str:
    """A Python script reproducing the successful entries of ``history``.

    Parameters
    ----------
    history
        Step history entries (``Processor.step_history``).
    steps
        Step description -> step object; their ``to_code`` methods generate
        the code (see :mod:`sclab.dataset.processor._codegen`).
    header
        Prepend imports, versions, the load line and the ``counts_layer`` /
        ``batch_key`` variables.
    source
        Path or URL the data was loaded from; without it the load line is a
        placeholder to fill in.
    counts_layer, batch_key
        The dashboard's counts layer and batch key. ``counts_layer=None`` (no
        raw counts) is kept in the script (``counts_layer = None``); not
        given, params are not replaced by a ``counts_layer`` variable.
    max_barcodes
        The ``max_barcodes`` ``source`` was read with, for the load line (a
        "load" entry's own wins).
    source_format
        What ``source`` is, whatever its name (``read_adata``'s ``format``);
        in the load line only if the name does not already say so.
    """
    steps = steps or {}
    variables = {"counts_layer": counts_layer} if counts_layer is not _NOT_SET else {}
    variables |= {"batch_key": batch_key} if batch_key is not None else {}
    used: set[str] = set()
    entries = _history.succeeded(history)
    blocks = [_entry_code(e, steps, variables, used) for e in entries]
    body = "\n\n".join(b for b in blocks if b is not None)
    if not header:
        return body + "\n"
    hoisted, body = hoist_imports(body)

    load = _load_line(source, history, max_barcodes, source_format=source_format)
    lines = ["# Generated by sclab from the dashboard's step history."]
    versions = _history.header_versions(entries)
    if versions:
        lines.append("# " + ", ".join(f"{k} {v}" for k, v in versions.items()))
    setup = [load]
    if "counts_layer" in used:  # as the dashboard does on load
        setup += [
            f"counts_layer = {literal(variables['counts_layer'])}",
            "sclab.dataset.ensure_x_and_counts(adata, counts_layer)",
        ]
    imports = script_imports("\n".join(setup) + "\n" + body, hoisted)
    lines += ["", *imports, "", *setup]
    if "batch_key" in used:
        lines.append(f"batch_key = {literal(variables['batch_key'])}")
    return "\n".join(lines) + "\n\n" + body + "\n"
