"""Helpers for a step's ``to_code``: render the Python code of a run.

``call("sc.pp.pca", ADATA, n_comps=Name("n"))`` is ``sc.pp.pca(adata, n_comps=n)``;
:func:`literal` renders one value. A step's code may start with plain
``import x`` / ``from x import y`` lines: they move to the top of the generated
script, once each.
"""

from ._codegen import ADATA, Name, call, literal

__all__ = ["ADATA", "Name", "call", "literal"]
