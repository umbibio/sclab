"""Reading and writing data: ``read_adata`` (paths and URLs, h5/h5ad/zarr,
optionally lazy with ``load_x``), ``write_web_zarr``, ``open_zarr`` and
``gene_values`` (a Zarr store served over HTTP); ``mtx_missing`` says what a
10x mtx folder lacks to be read, ``peek_shape`` a file's shape without reading
it, ``peek_sclab`` what sclab recorded in a saved dataset (its lineage, dataset
info, history hash, columns and keys) without reading its data;
``zarr_store``: the store a lazily read AnnData is still in.
``register_reader``: a plugin's reader of another file type
(``unregister_reader`` forgets it; ``readers`` lists sclab's and the
registered ones). ``read_table``: a
csv / tsv / txt / xlsx table (and the plugins' table types).

``import sclab.io`` stays light (plugins register readers on import): the
readers load anndata on first use."""

from typing import TYPE_CHECKING

from ._lazy import lazy_attrs
from ._readers import readers, register_reader, unregister_reader

if TYPE_CHECKING:  # for type checkers and the API docs; loaded on first access
    from ._io import (
        gene_values,
        load_x,
        mtx_missing,
        open_zarr,
        peek_sclab,
        peek_shape,
        read_adata,
        write_web_zarr,
        zarr_store,
    )
    from ._gene_annotation import read_gene_annotation
    from .preprocess._add_metadata import read_table

__all__ = [
    "gene_values",
    "load_x",
    "mtx_missing",
    "open_zarr",
    "peek_sclab",
    "peek_shape",
    "read_adata",
    "read_gene_annotation",
    "read_table",
    "readers",
    "register_reader",
    "unregister_reader",
    "write_web_zarr",
    "zarr_store",
]

__getattr__, __dir__ = lazy_attrs(
    __name__,
    {n: f"sclab._io:{n}" for n in __all__ if "reader" not in n}
    | {
        "read_gene_annotation": "sclab._gene_annotation:read_gene_annotation",
        "read_table": "sclab.preprocess._add_metadata:read_table",
    },
)
