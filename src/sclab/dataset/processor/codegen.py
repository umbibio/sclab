"""Helpers for a step's ``to_code``: render the Python code of a run.

``call("sc.pp.pca", ADATA, n_comps=Name("n"))`` is ``sc.pp.pca(adata, n_comps=n)``;
:func:`literal` renders one value. A step's code may start with plain
``import x`` / ``from x import y`` lines: they move to the top of the generated
script, once each.

A step without ``to_code`` (e.g. an ``add_step_func`` one) gets its code from
:func:`register_step_codegen`.
"""

from ._codegen import (
    ADATA,
    Name,
    call,
    literal,
    register_step_codegen,
    unregister_step_codegen,
)

__all__ = [
    "ADATA",
    "Name",
    "call",
    "literal",
    "register_step_codegen",
    "unregister_step_codegen",
]
