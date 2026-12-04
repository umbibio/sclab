"""Reading and writing data: ``read_adata`` (paths and URLs, h5/h5ad/zarr,
optionally lazy with ``load_x``), ``write_web_zarr``, ``open_zarr`` and
``gene_values`` (a Zarr store served over HTTP); ``mtx_missing`` says what a
10x mtx folder lacks to be read."""

from ._io import (
    gene_values,
    load_x,
    mtx_missing,
    open_zarr,
    read_adata,
    write_web_zarr,
)

__all__ = [
    "gene_values",
    "load_x",
    "mtx_missing",
    "open_zarr",
    "read_adata",
    "write_web_zarr",
]
