import gzip
import hashlib
import os
import sys
import tempfile
import warnings
from collections.abc import Callable, Sequence
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from urllib.parse import unquote, urlparse

import numpy as np
import pandas as pd
from anndata import AnnData, read_h5ad

from ._readers import ADATA_SUFFIXES, _readers, reader_for

if TYPE_CHECKING:
    import h5py
    import zarr
    from zarr.abc.store import Store
    from zarr.storage import StoreLike

_URL_SUFFIXES = (".h5", ".h5ad")
UNS_KEY = "sclab"  # as in sclab.dataset.processor._history (circular import)
# adata.uns["sclab"]["top_barcodes"]: what read_adata(max_barcodes=...) kept
TOP_BARCODES_KEY = "top_barcodes"


def suffix_of(name: str | Path) -> str:
    """The extension of ``name``; ``.csv.gz`` (not ``.gz``) for a gzipped table."""
    path = Path(name)
    if len(path.suffixes) > 1 and path.suffix.lower() == ".gz":
        return "".join(path.suffixes[-2:])
    return path.suffix


def read_adata(
    path: str | Path,
    var_names: str = "gene_ids",
    max_barcodes: int | None = None,
    *,
    progress: Callable[[int, int], None] | None = None,
    lazy: bool = False,
    genome: str | None = None,
    file_sha256: str | None = None,
    file_name: str | None = None,
    sign: bool = True,
    format: str | None = None,
) -> AnnData:
    """Read an AnnData object from a local file or an http(s) URL.

    Supports 10x Genomics HDF5 (.h5), AnnData HDF5 (.h5ad, also with gzip
    compression), AnnData Zarr (.zarr) and 10x MTX folders, and the file
    types plugins registered (:func:`sclab.io.register_reader`; also as a
    URL, downloaded first). If a column named
    ``var_names`` exists in ``adata.var``, it is promoted to the index. When
    that is ``"gene_ids"``, the old index (a 10x file's symbols) is kept as
    ``var["gene_symbols"]``, unless it is all integers, equals a column, or
    ``var`` already has ``gene_symbols``.

    A URL to a ``.h5``/``.h5ad`` file is downloaded to a temporary file, read
    and the file removed. In Pyodide the download goes through JavaScript's
    ``fetch`` into the in-memory file system, so the bytes stay outside wasm
    memory. A Zarr URL is read in place: through zarr's fsspec support
    (needs ``fsspec`` and ``aiohttp``), or in Pyodide through
    :class:`sclab._fetchstore.FetchStore` (needs consolidated metadata). URLs
    in Pyodide need JSPI (``pyodide.ffi.can_run_sync()``).

    The CSC X of an ``x="csc"`` preview (:func:`write_web_zarr`) is returned
    as CSR, as every other store's X (also by :func:`load_x`): the conversion
    holds X twice for a moment.

    Parameters
    ----------
    path : str or Path
        Path to a ``.h5`` file (10x HDF5), a ``.h5ad`` file, a ``.zarr``
        store, or a directory containing 10x MTX files (``matrix.mtx.gz``,
        ``features.tsv.gz``, ``barcodes.tsv.gz``; or uncompressed
        ``matrix.mtx``, ``genes.tsv``, ``barcodes.tsv``), optionally all with
        one prefix, as in GEO's ``GSM123_matrix.mtx.gz`` (see
        :func:`mtx_missing`); or an ``http://``/``https://``
        URL to a ``.h5``, ``.h5ad`` or ``.zarr`` (any name with ``format``).
    var_names : str, optional
        Column in ``adata.var`` to use as the variable index. Default is
        ``"gene_ids"``.
    max_barcodes : int, optional
        10x ``.h5`` only: if the file has more barcodes, read only the
        ``max_barcodes`` with the most counts ("Gene Expression" features):
        exactly that many; among barcodes tied at the cut-off, the earliest
        in the file. The totals are summed in chunks and only the kept
        columns are read: the full matrix is never in memory. The kept
        barcodes stay in file order.
        ``adata.uns["sclab"]["top_barcodes"]`` then holds
        ``n_barcodes_in_file``, ``max_barcodes``, ``min_total_kept`` (the
        cut-off) and ``totals``: the counts of all barcodes in the file,
        sorted descending (float32), for a barcode-rank (knee) plot. Default
        None: read all barcodes.
    progress : callable, optional
        ``.zarr`` and ``.h5ad`` (also URLs, after the download): called as
        ``progress(bytes_read, bytes_total)`` while X and the layers are read
        in pieces of about 32 MB: first with 0, then after each piece, last
        with ``bytes_read == bytes_total``. The bytes are the decoded
        (uncompressed) sizes of the arrays of X and the layers, exact, from
        the store's metadata, as stored (sparse ``indices``/``indptr`` are
        cast to int32 on reading, so the memory taken can be larger: see
        ``Session.bytes_to_load``); not the bytes transferred. obs, var, obsm, uns
        and the rest are read before, without calls. 10x ``.h5``, mtx folders
        and files written by anndata < 0.7 are read whole, without calls.
        **To cancel**, raise an exception from ``progress`` (e.g. when a
        cancel flag is set): it propagates out of ``read_adata``, which
        returns nothing, so no partially read data is left (a downloaded
        temporary file is removed). Default None: read X and the layers whole,
        as before.
    lazy : bool, optional
        ``.zarr`` and local ``.h5ad`` only: read everything but X and the
        layers. ``adata.X`` is None and ``adata.layers`` empty until
        :func:`load_x`; meanwhile :func:`gene_values` (with :func:`open_zarr`)
        and :func:`sclab.tools.group_summary` read single genes from the
        store's gene-major copies (:func:`write_web_zarr` writes them; an
        ``.h5ad`` has none, so those need :func:`load_x` first). An ``.h5ad``
        stays open, read-only, until :func:`load_x` closes it. An ``.h5ad``
        URL is not read lazily (its download is temporary): download it and
        read the file. Default False.
    genome : str, optional
        10x ``.h5`` only: read only this genome's features. Default None: all
        of them. A legacy (Cell Ranger < 3) file with several genomes, e.g.
        10x's barnyard ``hgmm`` (hg19 and mm10), then has their features side
        by side and ``var["genome"]`` naming each one's genome, as Cell Ranger
        >= 3 files have (a legacy file with one genome reads as before). With
        ``max_barcodes`` the barcodes are ranked by their counts summed over
        all the file's genomes, also with ``genome``. :func:`peek_shape`'s
        ``genomes`` lists the file's genomes.
    file_sha256 : str, optional
        The sha256 (64 hex digits) of the file, for its lineage record (see
        :mod:`sclab.lineage`), when the caller has it (e.g. a web app that
        hashed it while reading it). Data without a lineage record gets one
        (a new id, activity ``"load"``, the file as ``sources[0]``); data
        with one (saved by sclab) keeps it. Default None: computed from a
        local file or folder (:func:`sclab.lineage.file_signature`); none
        for a URL to a ``.zarr``.
    file_name : str, optional
        The file's name for that record, for display only. Default None:
        the name of ``path``.
    sign : bool, optional
        False: do not sign the data on load: neither its content signature
        (which reads all of X or the counts layer, also from the store of a
        ``lazy`` read) nor the file's sha256 is computed. The new record
        still gets an id and ``sources`` (``file_sha256`` None unless
        ``file_sha256`` is given); its ``content_signature`` stays None
        until :func:`sclab.lineage.refresh` computes it (:func:`load_x`
        does not; steps on lazy data leave it None). Default True.
    format : str, optional
        What ``path`` is, whatever its name: ``"zarr"``, ``"h5ad"``, ``"h5"``
        (10x HDF5), ``"mtx"`` (a local 10x mtx folder) or a plugin reader's
        suffix without the dot (e.g. ``"loom"``). E.g. ``format="zarr"`` for
        a store at ``https://host/datasets/atlas-v2/``. The other parameters
        then apply as to a file of that type. Default None: by the suffix
        (an mtx folder by its files).

    Returns
    -------
    AnnData
        Loaded annotated data matrix.

    Raises
    ------
    ValueError
        If the file extension is not ``.h5``, ``.h5ad``, ``.zarr``, or an
        empty string (directory) and ``format`` is None; if ``format`` is not
        one of the values above; if ``max_barcodes`` is not a positive
        integer, or it or ``genome`` is set for a file other than a 10x
        ``.h5``; if ``genome`` is not in the file; if ``lazy``
        is set for anything but a ``.zarr`` store or a local ``.h5ad`` file
        written by anndata >= 0.7.

    Examples
    --------
    In a web worker, with a cancel flag set from the page:

    >>> def report(done, total):
    ...     if cancelled:
    ...         raise RuntimeError("cancelled")  # any exception cancels
    ...     post_progress(done / total if total else 1.0)
    >>> adata = sclab.io.read_adata(url, progress=report)

    View first, load later:

    >>> adata = sclab.io.read_adata(url, lazy=True)  # adata.X is None
    >>> sclab.io.load_x(adata, progress=report)
    """
    from anndata import read_zarr

    if max_barcodes is not None and (
        isinstance(max_barcodes, bool)
        or not isinstance(max_barcodes, (int, np.integer))
        or max_barcodes < 1
    ):
        raise ValueError(
            f"max_barcodes must be a positive integer, not {max_barcodes!r}"
        )
    forced = None if format is None else _format_suffix(format)
    if lazy:
        lazy_suffix = (
            Path(urlparse(str(path)).path).suffix if forced is None else forced
        )
        if lazy_suffix not in (".zarr", ".h5ad"):
            raise ValueError(
                f"lazy=True is for .zarr stores and .h5ad files only, not {str(path)!r}"
            )
        if lazy_suffix == ".h5ad" and _is_http(path):  # its download is temporary
            raise ValueError(
                "lazy=True for an .h5ad URL needs a local file: download it and "
                f"read its path, not {path!r}"
            )

    if _is_http(path):
        if format == "mtx":
            raise ValueError(f"format='mtx' is for local folders, not {path!r}")
        url_path = urlparse(path).path
        suffix = _detected_suffix(path) if forced is None else forced
        # download to a temporary file and read that
        name = url_path if forced is None else forced  # picks a plugin's reader
        if suffix in _URL_SUFFIXES or reader_for(name, "adata"):
            with tempfile.TemporaryDirectory() as tmpdir:
                if forced is None:
                    path = _download_url(path, tmpdir)
                else:
                    path = _download_url(path, tmpdir, any_suffix=True)
                return read_adata(
                    path,
                    var_names,
                    max_barcodes,
                    progress=progress,
                    genome=genome,
                    file_sha256=file_sha256,
                    file_name=file_name,
                    sign=sign,
                    format=format,
                )
        if suffix != ".zarr":
            supported = ", ".join((*_URL_SUFFIXES, ".zarr", *_readers["adata"]))
            raise ValueError(
                f"Unsupported file type {suffix!r} in URL; supported types: {supported}"
            )
    else:
        path = Path(path)
        suffix = _detected_suffix(path) if forced is None else forced

    if max_barcodes is not None and suffix != ".h5":
        raise ValueError(f"max_barcodes is for 10x .h5 files only, not {str(path)!r}")
    if genome is not None and suffix != ".h5":
        raise ValueError(f"genome is for 10x .h5 files only, not {str(path)!r}")

    match suffix:
        case ".h5":
            adata = _read_10x_h5(path, max_barcodes, genome)
        case ".h5ad" if progress is not None or lazy:
            import h5py

            f = h5py.File(path, "r")
            try:
                adata = _read_in_parts(f, progress, lazy, lambda: read_h5ad(path))
            except BaseException:
                f.close()
                raise
            if not lazy:  # lazy: open until load_x closes it
                f.close()
        case ".h5ad":
            adata = read_h5ad(path)
        case ".zarr" if progress is not None or lazy:
            group = open_zarr(path)
            adata = _read_in_parts(group, progress, lazy, lambda: read_zarr(group))
        case ".zarr":
            group = open_zarr(path)
            adata = read_zarr(_prefetched(group))
            if _preview_x(group) == "csc":  # as load_x: CSR, int32 indices
                adata.X = _upcast_indices(adata.X).tocsr()
        case "":
            if format == "mtx" and not path.is_dir():
                raise ValueError(f"format='mtx' needs a folder, not {str(path)!r}")
            assert path.is_dir()
            if sys.platform == "emscripten":
                _pyodide_serial_mmread()
            from .scanpy.readwrite import read_10x_mtx  # imports matplotlib

            adata = read_10x_mtx(path, prefix=_mtx_names(path)[0])
        case _ if (
            reader := reader_for(path.name if forced is None else forced, "adata")
        ) is not None:
            adata = reader.fn(path)  # a plugin's (sclab.io.register_reader)
        case _:
            plugins = ", ".join(_readers["adata"])
            raise ValueError(
                "Input file must be a 10x h5, h5ad, zarr or a folder of 10x mtx files"
                + (f", or one of {plugins}" if plugins else "")
            )

    if var_names in adata.var:
        old = adata.var_names.astype(str)
        keep = (
            var_names == "gene_ids"  # else the old index may not be symbols
            and "gene_symbols" not in adata.var
            and not old.str.isdigit().all()  # not a default 0..n-1 index
            and not any(np.array_equal(old, adata.var[c].astype(str)) for c in adata.var)
        )
        adata.var = adata.var.set_index(var_names)
        if keep:  # 10x: the symbols, under scanpy's name
            adata.var["gene_symbols"] = old.to_numpy(dtype=object)

    _upcast_adata_indices(adata)
    from .lineage import _on_load

    # lazy over HTTP: signed by load_x, reading X here would defeat lazy
    signature = sign and not (lazy and _is_http(path))
    _on_load(adata, path, file_sha256, file_name, signature=signature, file_hash=sign)
    if lazy and not sign:  # load_x leaves it unsigned too
        setattr(adata, _UNSIGNED_ATTR, True)
    return adata


def _format_suffix(format: str) -> str:
    """The suffix :func:`read_adata` reads as ``format``; "" for mtx folders."""
    suffixes = {s[1:]: s for s in _readers["adata"]}  # plugins'
    suffixes |= {"zarr": ".zarr", "h5ad": ".h5ad", "h5": ".h5", "mtx": ""}
    if format not in suffixes:
        accepted = ", ".join(map(repr, suffixes))
        raise ValueError(f"format must be None or one of {accepted}, not {format!r}")
    return suffixes[format]


def _detected_suffix(path) -> str:
    """The suffix :func:`read_adata` goes by without ``format``; "" for mtx folders."""
    if _is_http(path):
        return Path(urlparse(path).path).suffix
    path = Path(path)  # an mtx folder, whatever its name
    return "" if is_mtx_dir(path) else path.suffix


def _format_implied(path: str, format: str) -> bool:
    """Whether :func:`read_adata` reads ``path`` the same without ``format``."""
    forced, found = _format_suffix(format), _detected_suffix(path)
    if found in (*ADATA_SUFFIXES, ""):
        return found == forced
    name = urlparse(path).path if _is_http(path) else Path(path).name
    reader = reader_for(name, "adata")  # a plugin's
    return reader is not None and reader == reader_for(forced, "adata")


def _upcast_dtype(indices_dtype, indptr_dtype, nnz: int, shape):
    """The dtype :func:`_upcast_indices` casts ``indices`` and ``indptr`` to:
    int32 (int64 if ``nnz`` or a dimension needs it), or None if they are
    int32/int64 already."""
    if indices_dtype in (np.int32, np.int64) and indptr_dtype in (np.int32, np.int64):
        return None
    # not scipy.sparse.get_index_dtype: not public in older scipy
    big = max(nnz, *shape) > np.iinfo(np.int32).max
    return np.dtype(np.int64 if big else np.int32)


def _upcast_indices(m):
    """Cast the ``indices``/``indptr`` of a CSR/CSC matrix to int32 (int64 if
    nnz or a dimension needs it), in place, if they are not int32/int64.

    :func:`write_web_zarr` keeps them in the smallest unsigned dtype (uint16,
    ...), which sklearn's ``mean_variance_axis`` (PCA) rejects. Returns ``m``.
    """
    if getattr(m, "format", None) in ("csr", "csc"):
        dtype = _upcast_dtype(m.indices.dtype, m.indptr.dtype, m.nnz, m.shape)
        if dtype is not None:
            m.indices = m.indices.astype(dtype, copy=False)
            m.indptr = m.indptr.astype(dtype, copy=False)
    return m


def _upcast_adata_indices(adata: AnnData) -> None:
    """:func:`_upcast_indices` of X, every layer and raw.X (those in memory)."""
    for m in (adata.X, *adata.layers.values(), getattr(adata.raw, "X", None)):
        _upcast_indices(m)


def _top_barcodes(totals: np.ndarray, max_barcodes: int) -> tuple[np.ndarray, dict]:
    """Mask of the ``max_barcodes`` barcodes with the most ``totals`` and the
    ``top_barcodes`` record of :func:`read_adata`."""
    n = len(totals)
    cutoff = np.partition(totals, n - max_barcodes)[n - max_barcodes]
    keep = totals > cutoff
    tied = np.flatnonzero(totals == cutoff)  # in file order: the earliest win
    keep[tied[: max_barcodes - keep.sum()]] = True
    return keep, {
        "n_barcodes_in_file": n,
        "max_barcodes": int(max_barcodes),
        "min_total_kept": float(cutoff),
        "totals": np.sort(totals)[::-1].astype(np.float32),
    }


def _read_10x_h5(path: Path, max_barcodes: int | None, genome: str | None) -> AnnData:
    """:func:`read_adata` of a 10x .h5: the top ``max_barcodes`` (see there)."""
    from .scanpy.readwrite import barcode_totals, read_10x_h5

    if (genomes := _legacy_genomes(path)) is not None and len(genomes) > 1:
        return _read_legacy_genomes(path, genomes, max_barcodes, genome)
    shape = None if max_barcodes is None else _file_shape(path, ".h5")
    if shape is None or shape[0] <= max_barcodes:  # unreadable: read_10x_h5 says why
        return read_10x_h5(path, genome=genome)
    keep, top = _top_barcodes(barcode_totals(path), max_barcodes)
    adata = read_10x_h5(path, genome=genome, barcodes=keep)
    adata.uns[UNS_KEY] = {TOP_BARCODES_KEY: top}
    return adata


def _legacy_genomes(path: Path) -> list[str] | None:
    """The genomes (a group each) of a legacy (Cell Ranger < 3) 10x .h5; None
    for a newer or unreadable file."""
    import h5py

    try:
        with h5py.File(path, "r") as f:
            return None if "matrix" in f else list(f)
    except OSError:  # read_10x_h5 says why
        return None


def _legacy_barcodes(f, genomes: list[str]) -> tuple[np.ndarray, list | None]:
    """``(barcodes, None)`` if the legacy ``genomes`` of the open file ``f``
    all have the same barcodes (Cell Ranger repeats them), else ``(union,
    positions)``: their union in order of appearance and each genome's
    positions in it. Barcodes as bytes, as stored."""
    names = [f[g]["barcodes"][()] for g in genomes]
    if all(np.array_equal(names[0], other) for other in names[1:]):
        return names[0], None
    union = pd.Index(np.concatenate(names)).unique()
    return union.to_numpy().astype("S"), [union.get_indexer(n) for n in names]


def _column_totals(group) -> np.ndarray:
    """The sum of each column (barcode) of a 10x h5 matrix group, read in chunks."""
    from .scanpy.readwrite import _column_chunks

    indptr = group["indptr"][()].astype(np.int64)
    totals = np.zeros(len(indptr) - 1)
    for a, b in _column_chunks(indptr):
        lo, hi = int(indptr[a]), int(indptr[b])
        sums = np.concatenate(([0.0], np.cumsum(group["data"][lo:hi], dtype=float)))
        totals[a:b] = np.diff(sums[(indptr[a : b + 1] - lo).astype(np.intp)])
    return totals


def _read_legacy_genomes(
    path: Path, genomes: list[str], max_barcodes: int | None, genome: str | None
) -> AnnData:
    """:func:`_read_10x_h5` of a legacy .h5 with several ``genomes``: the
    features of each (or of ``genome`` only) side by side, ``var["genome"]``
    naming theirs. Every genome gets the same barcodes, ranked by their counts
    summed over all genomes; a barcode a genome lacks has zeros there."""
    import h5py
    from anndata import concat

    from .scanpy.readwrite import read_10x_h5

    if genome is not None and genome not in genomes:
        raise ValueError(
            f"Could not find genome {genome!r} in {str(path)!r}. "
            f"Available genomes are: {genomes}"
        )
    with h5py.File(path, "r") as f:
        barcodes, aligned = _legacy_barcodes(f, genomes)
        positions = aligned or [slice(None)] * len(genomes)
        keep = top = None
        if max_barcodes is not None and len(barcodes) > max_barcodes:
            totals = np.zeros(len(barcodes))
            for g, pos in zip(genomes, positions):
                np.add.at(totals, pos, _column_totals(f[g]))
            keep, top = _top_barcodes(totals, max_barcodes)
    parts = []
    for g, pos in zip(genomes, positions):
        if genome in (None, g):
            mask = None if keep is None else keep[pos]
            part = read_10x_h5(path, genome=g, barcodes=mask)
            part.var["genome"] = g
            parts.append(part)
    adata = concat(parts, axis=1, join="outer") if len(parts) > 1 else parts[0]
    if aligned is not None:  # outer join: the union of the barcodes, in file order
        kept = barcodes if keep is None else barcodes[keep]
        order = pd.Index(kept.astype(str)).intersection(adata.obs_names, sort=False)
        adata = adata[order].copy()
    if top is not None:
        adata.uns[UNS_KEY] = {TOP_BARCODES_KEY: top}
    return adata


def _is_http(path) -> bool:
    return isinstance(path, str) and urlparse(path).scheme in ("http", "https")


def _require_run_sync() -> None:
    """Pyodide: synchronous reads over the network need JSPI (``run_sync``)."""
    try:
        from pyodide.ffi import can_run_sync
    except ImportError:  # an older Pyodide
        can_run_sync = None
    if can_run_sync is None or not can_run_sync():
        raise RuntimeError(
            "Reading a URL in Pyodide needs JSPI (WebAssembly JavaScript Promise "
            "Integration) and code run through runPythonAsync: "
            "pyodide.ffi.can_run_sync() is False here. Fetch the file from "
            "JavaScript into the Pyodide file system and read its path instead."
        )


def _download_url(url: str, dest_dir: str | Path, any_suffix: bool = False) -> Path:
    """Download ``url`` into ``dest_dir``; in Pyodide via JS ``fetch`` into MEMFS.

    In Pyodide the file's bytes stay in the JavaScript heap (MEMFS) rather than
    being copied into wasm memory, as ``pyfetch().bytes()`` would.
    """
    if sys.platform != "emscripten":
        if any_suffix:
            return download(url, dest_dir, any_suffix=True)
        return download(url, dest_dir)
    from js import Uint8Array, fetch
    from pyodide.ffi import run_sync
    from pyodide_js import FS

    _require_run_sync()

    async def get():
        response = await fetch(url)
        if not response.ok:
            raise OSError(f"GET {url}: HTTP {response.status}")
        return await response.arrayBuffer()

    path = Path(dest_dir) / _url_file_name(url)
    FS.writeFile(str(path), Uint8Array.new(run_sync(get())))
    return path


def _url_file_name(url: str) -> str:
    """The URL's last path component, to save it as; "data" if it has none."""
    name = Path(unquote(urlparse(url).path)).name
    return "data" if name in ("", "..") else name


def open_zarr(path: str | Path):
    """Open the zarr group at a local path or an http(s) URL, read-only.

    The store is opened as :func:`read_adata` opens it: a local folder
    directly; a URL through zarr's fsspec HTTP store natively (needs
    ``fsspec`` and ``aiohttp``), or in Pyodide through
    :class:`sclab._fetchstore.FetchStore` (``pyodide.http.pyfetch`` with
    Range requests; no threads, no fsspec; needs consolidated metadata, as
    :func:`write_web_zarr` writes, and JSPI). Only metadata is read here.

    Parameters
    ----------
    path : str or Path
        A zarr folder, or an ``http://``/``https://`` URL to one (any name;
        a trailing slash is fine).

    Returns
    -------
    zarr.Group
        The root group, for :func:`gene_values`, ``anndata.read_zarr`` or
        ``anndata.io.read_elem``.

    Raises
    ------
    ImportError
        Natively, for a URL without ``fsspec``/``aiohttp`` installed.
    RuntimeError
        In Pyodide, for a URL without JSPI (``pyodide.ffi.can_run_sync()``).

    Examples
    --------
    >>> group = sclab.io.open_zarr("https://example.org/data/pbmc.zarr")
    >>> sclab.io.gene_values(group, "CD3E")
    """
    import zarr

    if sys.platform == "emscripten":
        _pyodide_zarr_scalars()
    if not _is_http(path):
        return zarr.open_group(path, mode="r")
    if sys.platform == "emscripten":
        from ._fetchstore import FetchStore

        _require_run_sync()
        return zarr.open_group(FetchStore(path), mode="r")
    try:
        return zarr.open_group(path, mode="r")  # zarr's fsspec HTTP store
    except ImportError as e:
        raise ImportError(
            "Reading a .zarr URL needs fsspec and aiohttp: pip install fsspec aiohttp"
        ) from e


_zarr_group = open_zarr  # the old private name


def _read_zarr_scalar(elem, *, _reader):
    """anndata's ``numeric-scalar`` reader for zarr arrays (``elem[()].item()``)
    that also works in Pyodide, where zarr's ``sync`` returns the value through
    a JS promise: a float64 as a Python float (an int if integral), which has
    no ``.item()``. The array's dtype restores the type."""
    return elem.dtype.type(elem[()]).item()


def _pyodide_serial_mmread() -> None:
    """Make ``scipy.io.mmread`` (fast_matrix_market) read on one thread: its
    default (all cores) starts C++ threads, which wasm cannot run (fatal
    "RuntimeError: unreachable"). The attribute is private: absent in old scipy."""
    import scipy.io

    fmm = getattr(scipy.io, "_fast_matrix_market", None)
    if fmm is not None and hasattr(fmm, "PARALLELISM"):
        fmm.PARALLELISM = 1


def _pyodide_zarr_scalars() -> None:
    """Make anndata read zarr numeric scalars with :func:`_read_zarr_scalar`
    (any ``uns`` float, e.g. Guided Pseudotime's ``params["min_snr"]``)."""
    import zarr
    from anndata._io.specs.registry import _REGISTRY, IOSpec

    spec = IOSpec("numeric-scalar", "0.2.0")
    _REGISTRY.register_read(zarr.Array, spec)(_read_zarr_scalar)

# read_adata(progress=...): X and the layers are read in pieces of about this
# many decoded bytes; progress (and so cancelling) happens between pieces.
_PIECE_BYTES = 32_000_000
# arrays (outside X and the layers) at most this large, decoded, are fetched
# together before reading (see _prefetched); larger ones take their own requests
_PREFETCH_BYTES = 1_000_000
# the store (zarr group or open h5py.File) a lazy read_adata left X and the
# layers in (gone once loaded; copies and views of the AnnData do not carry it)
_LAZY_ATTR = "_sclab_zarr"
# set on a lazy read_adata(sign=False): load_x does not sign it
_UNSIGNED_ATTR = "_sclab_unsigned"
# why a step cannot run on such an AnnData before load_x (a validate reason)
LOAD_FIRST = "Load the data into memory first"
# why a store has no expression matrix: peek_sclab's x["reason"] and the
# KeyError of the gene-major reads
_NO_X_PREVIEW = (
    "No expression matrix · preview written without one (write_web_zarr x='none')"
)
_NO_X = "No expression matrix · the file has no X and no layers"


def _preview_x(group) -> str | None:
    """``"csc"`` or ``"none"`` for a :func:`write_web_zarr` preview, else None."""
    return group.attrs.get(UNS_KEY, {}).get("x")


def _no_matrix_reason(group) -> str | None:
    """Why the zarr/h5py group has no expression matrix; None if it has one."""
    if "X" in group or ("layers" in group and len(group["layers"])):
        return None
    return _NO_X_PREVIEW if _preview_x(group) == "none" else _NO_X


def _lazy_store(adata: AnnData):
    """The zarr group or h5py file X and the layers of ``adata`` are still in
    (it was read with ``read_adata(lazy=True)`` and not loaded yet), else None."""
    return getattr(adata, _LAZY_ATTR, None)


def zarr_store(adata: AnnData):
    """The store X and the layers of ``adata`` are still in: the zarr group
    or open ``h5py.File`` of a ``read_adata(..., lazy=True)`` not loaded yet
    (:func:`load_x`), for view-only reads; None for any other AnnData (also
    a copy or a view of a lazy one, and once loaded)."""
    return _lazy_store(adata)


def _prefetched(group, skip=("X", "layers")):
    """``group`` reopened on a store that holds the objects of its arrays of
    at most ``_PREFETCH_BYTES`` (outside ``skip``), all fetched first, at once.

    anndata reads arrays one after the other, so over HTTP each one costs a
    request round trip (uns tables: one per column and per scalar); fetched
    together they cost one. Each object is served from memory once, then
    dropped. ``group`` itself if it has no consolidated metadata (h5py, or an
    older store: listing its arrays would cost requests) or zarr < 3.
    """
    consolidated = getattr(group, "metadata", None)
    if getattr(consolidated, "consolidated_metadata", None) is None:
        return group
    import asyncio
    import itertools

    import zarr
    from zarr.core.buffer import default_buffer_prototype
    from zarr.core.sync import sync  # zarr's own bridge: JSPI in Pyodide
    from zarr.storage import WrapperStore

    keys = [
        f"{a.path}/{a.metadata.encode_chunk_key(c)}"
        for name, a in group.members(max_depth=None)
        if isinstance(a, zarr.Array)
        and name.split("/")[0] not in skip
        and a.nbytes <= _PREFETCH_BYTES
        for c in itertools.product(*map(range, a.cdata_shape))
    ]

    async def fetch():
        proto = default_buffer_prototype()
        bufs = await asyncio.gather(*(group.store.get(k, proto) for k in keys))
        return {k: None if b is None else b.to_bytes() for k, b in zip(keys, bufs)}

    fetched = sync(fetch())  # key: bytes, or None if the object does not exist

    class Prefetched(WrapperStore):
        async def get(self, key, prototype, byte_range=None):
            data = fetched.pop(key, False) if byte_range is None else False
            if data is False:
                return await self._store.get(key, prototype, byte_range)
            return None if data is None else prototype.buffer.from_bytes(data)

    fmt = group.metadata.zarr_format
    return zarr.open_group(
        Prefetched(group.store), path=group.path, mode="r", zarr_format=fmt
    )


def _read_in_parts(group, progress, lazy: bool, read_whole) -> AnnData:
    """:func:`read_adata` of an open zarr group or h5py file: what
    ``anndata.read_zarr``/``read_h5ad`` build, X and the layers read last, in
    pieces (or, ``lazy``, not at all). ``read_whole()`` reads older layouts."""
    from anndata.io import read_elem

    if group.attrs.get("encoding-type") != "anndata":
        # anndata 0.7 marked obs (and sparse groups), not the root
        obs = group.get("obs")
        if obs is None or obs.attrs.get("encoding-type") != "dataframe":  # < 0.7
            if lazy:
                raise ValueError("lazy=True needs a store written by anndata >= 0.7")
            return read_whole()
    fast = _prefetched(group)
    adata = AnnData(
        **{k: read_elem(fast[k]) for k in group if k not in ("X", "layers")}
    )
    setattr(adata, _LAZY_ATTR, group)
    if not lazy:
        load_x(adata, progress)
    return adata


def load_x(
    adata: AnnData,
    progress: Callable[[int, int], None] | None = None,
    layers: list[str] | None = None,
) -> None:
    """Load X and the layers of an AnnData read with ``read_adata(..., lazy=True)``.

    Reads them from the ``.zarr`` store or ``.h5ad`` file the AnnData was read
    from, in place, in pieces of about 32 MB, then closes an ``.h5ad`` file.
    Afterwards ``adata`` is what :func:`read_adata` without ``lazy`` returns
    (with the obs, var and uns changes made meanwhile): the CSC X of an
    ``x="csc"`` preview becomes CSR, holding X twice for a moment.

    Parameters
    ----------
    adata : AnnData
        Returned by ``read_adata(..., lazy=True)``, X not loaded yet. Copies
        and views of it (``adata.copy()``, ``adata[cells]``) cannot load X.
    progress : callable, optional
        ``progress(bytes_read, bytes_total)``, as in :func:`read_adata`
        (the total is the decoded stored bytes read);
        raise from it to cancel: ``adata`` is then left unchanged (X still
        None, no layers, an ``.h5ad`` still open) and ``load_x`` can be
        called again.
    layers : list of str, optional
        Load only these layers, ``"X"`` among them for X; None (default): X
        and all layers. With ``"X"``, ``adata`` is then loaded: the layers not
        listed are left out of it (and of what is saved from it; they stay in
        the source). Without it, the listed layers are added and ``adata``
        stays lazy, for a later ``load_x`` to load X. Ignored if ``adata`` has
        nothing left to load.

    Raises
    ------
    ValueError
        If ``adata`` was not read lazily or its X is loaded already (without
        ``layers``), its shape changed since, or the store has no layer of a
        name in ``layers``.
    """
    import h5py

    group = getattr(adata, _LAZY_ATTR, None)
    if group is None:
        if layers is not None:
            return
        raise ValueError(
            "adata has no X to load: it was not read with read_adata(lazy=True), "
            "is a copy or view of such an AnnData, or X is loaded already"
        )
    names = None
    if layers is not None:
        names = {"X" if n == "X" else f"layers/{n}" for n in layers}
        if unknown := sorted(names - _x_and_layers(group).keys()):
            unknown = [n.removeprefix("layers/") for n in unknown]
            raise ValueError(f"the store has no {unknown}")
    arrays = _read_x_and_layers(group, progress, names)
    X = arrays.pop("X", None)
    if X is not None and _preview_x(group) == "csc":
        X = X.tocsr()  # cell-major, as from every other store: one transient copy
    for name, layer in arrays.items():  # raises if adata's shape changed
        adata.layers[name.removeprefix("layers/")] = layer
    if X is not None:  # after the layers: anndata >= 0.13 lists X as layers[None]
        adata.X = X
    elif "X" in group:  # not in layers: still lazy, X can be loaded later
        return
    delattr(adata, _LAZY_ATTR)
    if isinstance(group, h5py.File):  # read_adata of an .h5ad: not needed now
        group.close()
    from .lineage import _on_load_x

    if not vars(adata).pop(_UNSIGNED_ATTR, False):
        _on_load_x(adata)


_PARTS = ("data", "indices", "indptr")  # of a csr/csc group; X/csc is not read
_SPARSE = ("csr_matrix", "csc_matrix")


def _x_and_layers(group, names=None) -> dict:
    """``{"X": X, "layers/<name>": layer}``: the elements of a zarr/h5py group,
    only those keys in ``names`` unless None."""
    elems = {"X": group["X"]} if "X" in group else {}
    if "layers" in group:
        elems |= {f"layers/{k}": group["layers"][k] for k in group["layers"]}
    return elems if names is None else {k: v for k, v in elems.items() if k in names}


def _encoding(elem) -> str | None:
    """``encoding-type``; "array" for an array without one (anndata 0.7)."""
    default = "array" if hasattr(elem, "shape") else None
    return elem.attrs.get("encoding-type", default)


def _arrays_of(elem) -> list:
    """The arrays of a sparse or dense element (none for other encodings)."""
    encoding = _encoding(elem)
    if encoding in _SPARSE:
        return [elem[p] for p in _PARTS]
    return [elem] if encoding == "array" else []


def _decoded_bytes(group, names=None) -> int:
    """The decoded size of X and the layers in ``group``, from its metadata:
    the ``bytes_total`` of ``progress`` (the bytes read). In memory the index
    arrays of sparse ones can be larger, see :func:`_memory_bytes`."""
    elems = _x_and_layers(group, names).values()
    return sum(int(a.nbytes) for e in elems for a in _arrays_of(e))


def _memory_bytes(group, names=None) -> int:
    """The memory X and the layers in ``group`` take once loaded, from its
    metadata: :func:`_decoded_bytes`, with the ``indices`` and ``indptr`` of
    sparse ones at the itemsize :func:`_upcast_indices` casts them to."""
    total = 0
    for elem in _x_and_layers(group, names).values():
        arrays = _arrays_of(elem)
        total += sum(int(a.nbytes) for a in arrays)
        if elem.attrs.get("encoding-type") in _SPARSE:
            data, indices, indptr = arrays
            dtype = _upcast_dtype(
                indices.dtype,
                indptr.dtype,
                int(data.shape[0]),
                [int(n) for n in elem.attrs["shape"]],
            )
            if dtype is not None:
                size = int(indices.size) + int(indptr.size)
                total += size * dtype.itemsize - int(indices.nbytes + indptr.nbytes)
    return total


def _read_x_and_layers(group, progress, names=None) -> dict:
    """``{"X": X, "layers/<name>": layer}`` of a zarr/h5py group, each as
    ``anndata.io.read_elem`` reads it, arrays read in pieces with progress."""
    import scipy.sparse as sp
    from anndata import settings
    from anndata.io import read_elem

    elems = _x_and_layers(group, names)
    total = _decoded_bytes(group, names)
    done = 0

    def read(arr) -> np.ndarray:
        nonlocal done
        out = np.empty(arr.shape, arr.dtype)
        rows = max(_PIECE_BYTES * len(out) // max(out.nbytes, 1), 1)
        chunk = (getattr(arr, "chunks", None) or (1,))[0]  # whole chunks per piece
        step = max(rows // chunk, 1) * chunk
        for start in range(0, len(out), step):
            out[start : start + step] = arr[start : start + step]
            done += out[start : start + step].nbytes
            if progress is not None:
                progress(done, total)
        return out

    if progress is not None:
        progress(0, total)
    result = {}
    for name, elem in elems.items():
        encoding = _encoding(elem)
        if encoding == "array":
            result[name] = read(elem)
        elif encoding in _SPARSE:  # as anndata's sparse_dataset(elem).to_memory()
            sparray = getattr(settings, "use_sparse_array_on_read", False)
            kind = "array" if sparray else "matrix"
            cls = getattr(sp, f"{encoding[:3]}_{kind}")
            m = cls(
                tuple(int(n) for n in elem.attrs["shape"]), dtype=elem["data"].dtype
            )
            m.data, m.indices, m.indptr = (read(elem[p]) for p in _PARTS)
            result[name] = m
        else:  # e.g. a dataframe layer: not in bytes_total
            result[name] = read_elem(elem)
    return {k: _upcast_indices(v) for k, v in result.items()}


def _mtx_names(path: Path) -> tuple[str, list[str]]:
    """The prefix of the mtx files in ``path`` and the file names expected with it.

    The prefix is what precedes ``matrix.mtx[.gz]`` (``""`` if there is none).
    ``ValueError`` if the folder has several. As scanpy's ``read_10x_mtx``:
    legacy files (``genes.tsv`` present) are not compressed, the others are.
    """
    prefixes = (
        sorted(
            {
                p.name.removesuffix(".gz").removesuffix("matrix.mtx")
                for p in path.iterdir()
                if p.is_file() and p.name.endswith(("matrix.mtx", "matrix.mtx.gz"))
            }
        )
        if path.is_dir()
        else []
    )
    if len(prefixes) > 1:
        raise ValueError(
            f"{path} has mtx files with several prefixes "
            f"({', '.join(map(repr, prefixes))}): keep one dataset per folder"
        )
    prefix = prefixes[0] if prefixes else ""
    if (path / f"{prefix}genes.tsv").is_file():  # legacy (Cell Ranger < 3)
        names = ("matrix.mtx", "genes.tsv", "barcodes.tsv")
    else:
        names = ("matrix.mtx.gz", "features.tsv.gz", "barcodes.tsv.gz")
    return prefix, [prefix + n for n in names]


def mtx_missing(path: str | Path) -> list[str]:
    """The files :func:`read_adata` needs in the mtx folder ``path`` that are absent.

    The prefix before ``matrix.mtx[.gz]`` (GEO: ``GSM123_matrix.mtx.gz``) is
    detected and kept in the names, e.g. ``["GSM123_barcodes.tsv.gz"]``. Empty:
    readable. Without any ``matrix.mtx`` file the names are those of a Cell
    Ranger 3+ folder without prefix. ``ValueError`` if the folder has files
    with several prefixes (naming them): there is no one dataset to read.
    """
    path = Path(path)
    return [n for n in _mtx_names(path)[1] if not (path / n).is_file()]


def is_mtx_dir(path: str | Path) -> bool:
    """Whether ``path`` is a folder of 10x mtx files that :func:`read_adata` reads.

    False for a folder with several prefixes (see :func:`mtx_missing`).
    """
    path = Path(path)
    try:
        return path.is_dir() and not mtx_missing(path)
    except ValueError:
        return False


class _Shape(tuple):
    """``(n_obs, n_vars)`` from :func:`peek_shape`, with ``genomes``."""

    def __new__(cls, shape, genomes: list[str] | None = None):
        self = super().__new__(cls, shape)
        self.genomes = genomes
        return self


def peek_shape(path: str | Path) -> tuple[int, int] | None:
    """``read_adata(path).shape`` from the file's metadata, without reading X.

    For 10x files only the "Gene Expression" features are counted, as
    :func:`read_adata` keeps only those. None if unknown or unreadable.

    For a 10x ``.h5`` the tuple also has ``genomes``: the file's genomes in
    file order, e.g. ``["hg19", "mm10"]`` (None if a Cell Ranger >= 3 file
    names none); ``getattr(shape, "genomes", None)`` for any file.
    """
    path = Path(path)
    return _file_shape(path, path.suffix)


def _file_shape(path: Path, suffix: str) -> tuple[int, int] | None:
    """:func:`peek_shape` of ``path`` read as a ``suffix`` file."""
    import h5py

    try:
        if is_mtx_dir(path):
            _, (matrix, features, _) = _mtx_names(path)
            legacy = not matrix.endswith(".gz")
            opener = open if legacy else gzip.open
            with opener(path / matrix, "rt") as f:  # features x barcodes
                header = next(line for line in f if not line.startswith("%"))
            n_vars, n_obs = map(int, header.split()[:2])
            if not legacy:
                with gzip.open(path / features, "rt") as f:
                    types = [line.rstrip("\n").split("\t")[2] for line in f]
                n_vars = types.count("Gene Expression")
            return n_obs, n_vars
        if suffix == ".h5ad":
            with h5py.File(path, "r") as f:
                X = f.get("X")
                if isinstance(X, h5py.Dataset):
                    return tuple(int(n) for n in X.shape)
                if X is None:
                    return None
                return _peek_shape(f)  # sparse group
        if suffix == ".h5":
            with h5py.File(path, "r") as f:
                if "matrix" in f:  # Cell Ranger >= 3
                    types = f["matrix/features/feature_type"][:].astype(str)
                    gex = types == "Gene Expression"
                    n_obs = int(f["matrix/shape"][1])
                    genomes = f["matrix/features"].get("genome")
                    if genomes is not None:
                        genomes = pd.unique(genomes[:][gex].astype(str)).tolist()
                    return _Shape((n_obs, int(gex.sum())), genomes)
                # legacy: a group per genome, read side by side
                genomes = list(f)
                n_vars = sum(int(f[g]["shape"][0]) for g in genomes)
                if len(genomes) > 1:  # their barcodes compared, as read_adata does
                    n_obs = len(_legacy_barcodes(f, genomes)[0])
                else:  # one genome (none: ValueError)
                    (n_obs,) = (int(f[g]["shape"][1]) for g in genomes)
                return _Shape((n_obs, n_vars), genomes)
    except (OSError, KeyError, ValueError, IndexError, StopIteration, TypeError):
        return None
    return None


def _peek_json(group, key: str):
    """The JSON string at ``key`` of an AnnData group, parsed; None if absent
    or not JSON."""
    import json

    from anndata.io import read_elem

    if key not in group:
        return None
    try:
        value = read_elem(group[key])
        return json.loads(value.decode() if isinstance(value, bytes) else str(value))
    except (TypeError, ValueError):
        return None


def _compound_fields(elem) -> tuple[str, ...] | None:
    """The field names of a compound array (how anndata 0.6 wrote obs, var and
    obsm), None for anything else."""
    return getattr(getattr(elem, "dtype", None), "names", None)


def _peek_columns(frame) -> list[str]:
    if fields := _compound_fields(frame):
        return list(fields[1:])  # the first is the index
    return [str(c) for c in frame.attrs.get("column-order", [])]


def _peek_frame(group, uns=None) -> list[dict]:
    """``[{"name", "dtype", "n_categories"?}]`` of an obs/var dataframe group,
    from its metadata (shapes, dtypes, attributes) only. ``uns``: where anndata
    0.6 kept the categories of a compound array's columns."""
    out = []
    for name in _peek_columns(group):
        if _compound_fields(group):
            dtype = group.dtype[name]
            item = {"name": name, "dtype": str(dtype)}
            if uns is not None and f"{name}_categories" in uns:
                item["dtype"] = "category"
                item["n_categories"] = int(uns[f"{name}_categories"].shape[0])
            elif dtype.kind in "SO":
                item["dtype"] = "string"
            out.append(item)
            continue
        elem = group[name]
        encoding = elem.attrs.get("encoding-type")
        if encoding == "categorical":
            item = {"name": name, "dtype": "category"}
            item["n_categories"] = int(elem["categories"].shape[0])
        elif "categories" in elem.attrs:  # anndata 0.7: the codes
            item = {"name": name, "dtype": "category"}
            item["n_categories"] = int(group["__categories"][name].shape[0])
        elif encoding == "nullable-integer":
            item = {"name": name, "dtype": str(elem["values"].dtype).capitalize()}
        elif encoding == "nullable-boolean":
            item = {"name": name, "dtype": "boolean"}
        elif encoding in ("string-array", "nullable-string-array"):
            item = {"name": name, "dtype": "string"}
        elif encoding is None and elem.dtype.kind in "SOT":  # anndata 0.7
            item = {"name": name, "dtype": "string"}
        else:
            item = {"name": name, "dtype": str(getattr(elem, "dtype", encoding))}
        out.append(item)
    return out


def _peek_shape(group) -> tuple[int, int] | None:
    X = group.get("X")
    if X is not None:
        # "h5sparse_shape": a sparse X of anndata 0.6, which may have neither
        old = X.attrs.get("h5sparse_shape", getattr(X, "shape", None))
        shape = X.attrs.get("shape", old)
        if shape is not None:
            return tuple(int(n) for n in shape)
    sizes = []
    for axis in ("obs", "var"):
        frame = group.get(axis)
        if _compound_fields(frame):
            sizes.append(int(frame.shape[0]))
            continue
        if frame is None or "_index" not in frame.attrs:
            return None
        index = frame[frame.attrs["_index"]]
        if not hasattr(index, "shape"):  # a group: pandas 3's nullable strings
            index = index["codes" if "codes" in index else "values"]
        sizes.append(int(index.shape[0]))
    return tuple(sizes)


def _peek_x(group) -> dict:
    """:func:`peek_sclab`'s ``x`` entry of a zarr/h5py group."""
    X = group.get("X")
    kind = "none"
    if X is not None:
        sparse = {"csr_matrix": "csr", "csc_matrix": "csc"}
        old = X.attrs.get("h5sparse_format", "dense")  # anndata 0.6
        kind = sparse.get(X.attrs.get("encoding-type"), old)
    gene_major = kind == "csc" or (kind == "csr" and "csc" in X)  # as _gene_major
    return {"kind": kind, "gene_major": gene_major, "reason": _no_matrix_reason(group)}


def peek_sclab(
    path: "str | Path | zarr.Group | h5py.Group", *, format: str | None = None
) -> dict:
    """What sclab recorded in a saved dataset, from its metadata only.

    Reads an ``.h5ad`` (h5py) or a ``.zarr`` store (a local folder or an
    http(s) URL, as :func:`open_zarr` opens it; :func:`write_web_zarr`
    stores too) without reading X or any layer's data: the attributes, the
    shapes and dtypes, and the small ``uns["sclab"]`` strings. Works in
    Pyodide.

    Parameters
    ----------
    path : str, Path, zarr.Group or h5py.Group
        The file, store or URL; or an already open one (a zarr group, e.g.
        from :func:`open_zarr`, so a URL is not opened twice, or an
        ``h5py.File``/group), which is left open.
    format : str, optional
        What ``path`` is, whatever its name, as in :func:`read_adata`
        (``"zarr"``, ``"h5ad"``, ...); not used for an open group. Default
        None: by the suffix.

    Returns
    -------
    dict
        ``lineage`` (the record, see :mod:`sclab.lineage`), ``dataset_info``
        (sclab's fields, see :mod:`sclab.dataset_info`), ``history_hash``
        (:func:`sclab.history_hash` of the saved step history), ``shape``
        (``(n_obs, n_vars)``), ``obs`` (``[{"name", "dtype"}]``, plus
        ``"n_categories"`` for a categorical: ``"category"``, ``"string"``,
        ``"boolean"``, ``"Int64"`` ... or the numpy dtype), ``var`` (the
        column names), ``layers`` and ``obsm`` (the keys). A record or
        element that is not there is None. Another file type (10x ``.h5``,
        mtx folder): only ``shape`` (:func:`peek_shape`), the rest None.

        ``x`` describes the stored X: ``{"kind", "gene_major", "reason"}``.
        ``kind``: ``"csr"``, ``"csc"``, ``"dense"`` or ``"none"`` (no X).
        ``gene_major``: the file has a gene-major copy of X for
        :func:`gene_values` and lazy reads (``X/csc`` of a
        :func:`write_web_zarr` store, or a CSC X itself, as in an ``x="csc"``
        preview). ``reason``: None if there is an expression matrix (X or a
        layer), else why not: ``"No expression matrix · preview written
        without one (write_web_zarr x='none')"`` or ``"No expression matrix ·
        the file has no X and no layers"``. :func:`gene_values` and lazy reads
        raise a ``KeyError`` with the same text (``error.args[0]``).

    Raises
    ------
    ValueError
        If ``format`` is not a value :func:`read_adata` accepts.
    """
    from .dataset.processor import _history

    empty = dict.fromkeys(
        ("lineage", "dataset_info", "history_hash", "shape", "obs", "var", "layers", "obsm", "x")
    )
    forced = None if format is None else _format_suffix(format)
    handle = None  # what is opened here, to close
    if hasattr(path, "attrs"):  # an open zarr group or h5py file/group
        group = path
    else:
        suffix = Path(urlparse(str(path)).path).suffix if forced is None else forced
        if suffix not in (".h5ad", ".zarr"):
            if forced is None:
                shape = peek_shape(path)
            else:
                shape = _file_shape(Path(path), forced)
            return {**empty, "shape": tuple(shape) if shape else None}
        if suffix == ".h5ad":
            import h5py

            handle = group = h5py.File(path, "r")
        else:
            group = open_zarr(path)
    try:
        history = _peek_json(group, f"uns/{UNS_KEY}/history")
        history = [_history.normalize_entry(e) for e in history or []]
        sets = _peek_json(group, f"uns/{UNS_KEY}/{_history.GENE_SETS_KEY}")
        history = _history.expand_history(history, sets or {})
        frames = {a: group[a] for a in ("obs", "var") if a in group}
        uns, obsm = group.get("uns"), group.get("obsm")
        return {
            "lineage": _peek_json(group, f"uns/{UNS_KEY}/lineage"),
            "dataset_info": _peek_json(group, f"uns/{UNS_KEY}/dataset_info"),
            "history_hash": _history.history_hash(history) if history else None,
            "shape": _peek_shape(group),
            "obs": _peek_frame(frames["obs"], uns) if "obs" in frames else None,
            "var": _peek_columns(frames["var"]) if "var" in frames else None,
            "layers": sorted(group["layers"]) if "layers" in group else None,
            "obsm": None
            if obsm is None
            else sorted(_compound_fields(obsm) or obsm),
            "x": _peek_x(group),
        }
    finally:
        if handle is not None:
            handle.close()


def unique_path(path: Path) -> Path:
    """``path``, or ``<stem>-2<suffix>``, ``-3``, ... if it exists."""
    suffix, i = suffix_of(path), 1
    stem = path.name.removesuffix(suffix)
    while path.exists():
        i += 1
        path = path.with_name(f"{stem}-{i}{suffix}")
    return path


def download(
    url: str,
    dest_dir: str | Path,
    progress: Callable[[int, int | None], None] | None = None,
    suffixes: tuple[str, ...] | None = None,
    *,
    any_suffix: bool = False,
) -> Path:
    """Download a 10x .h5 or .h5ad file (or ``suffixes``) from ``url`` to ``dest_dir``.

    The file is named after the URL's last path component (``-2``, ``-3``...
    appended if that file exists) and written via a temporary ``.part`` file,
    so a failed download leaves nothing behind.

    Parameters
    ----------
    url : str
        URL whose path ends in ``.h5`` or ``.h5ad``.
    dest_dir : str or Path
        Folder to save the file in; created if missing.
    progress : callable, optional
        Called as ``progress(bytes_done, bytes_total)`` after each chunk;
        ``bytes_total`` is None if the server does not send a length.
    suffixes : tuple of str, optional
        The file types accepted, e.g. ``(".csv",)``. Default: ``.h5``, ``.h5ad``.
    any_suffix : bool, optional
        Accept any name (``suffixes`` is not checked): the caller knows the
        type. Default False.

    Returns
    -------
    Path
        The downloaded file.

    Raises
    ------
    ValueError
        If ``url`` is not valid or does not point to a file of ``suffixes``.
    requests.HTTPError
        If the server returns an error status.
    """
    suffixes = suffixes or _URL_SUFFIXES
    if not is_valid_url(url):
        raise ValueError(f"URL is not valid: {url!r}")
    name = _url_file_name(url)
    if not any_suffix and suffix_of(name) not in suffixes:
        supported = ", ".join(suffixes)
        raise ValueError(
            f"Unsupported file type {suffix_of(name)!r} in URL; "
            f"supported types: {supported}"
        )
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = unique_path(dest_dir / name)
    tmp = path.with_name(f".{path.name}.part")
    import requests

    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0)) or None
        done = 0
        try:
            with open(tmp, "wb") as f:
                for chunk in response.iter_content(1 << 20):
                    f.write(chunk)
                    done += len(chunk)
                    if progress is not None:
                        progress(done, total)
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    return path


def _read_adata_bytes(
    content: BytesIO | bytes,
    suffix: str,
    var_names: str = "gene_ids",
) -> AnnData:
    """Read an AnnData object from the raw bytes of a ``.h5`` or ``.h5ad`` file.

    The readers need a real file path, so the bytes are written to a file in a
    temporary directory (not a ``NamedTemporaryFile``, which cannot be reopened
    on Windows), read fully into memory, and the directory is removed.

    Parameters
    ----------
    content : BytesIO or bytes
        Raw file content.
    suffix : str
        File extension including the dot, e.g. ``".h5"`` or ``".h5ad"``. It
        selects the reader (see :func:`read_adata`).
    var_names : str, optional
        Column in ``adata.var`` to use as the variable index. Default is
        ``"gene_ids"``.

    Returns
    -------
    AnnData
        Loaded annotated data matrix (in memory, not backed by a file).

    Raises
    ------
    ValueError
        If ``suffix`` is not a supported file extension.
    """
    data = content.getvalue() if isinstance(content, BytesIO) else bytes(content)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / f"data{suffix}"
        path.write_bytes(data)
        adata = read_adata(path, var_names=var_names)
        if adata.isbacked:
            adata = adata.to_memory()

    return adata


def load_adata_from_url(
    url: str,
    var_names: str = "gene_ids",
    progress: bool = True,
) -> AnnData:
    """
    Load an AnnData object from a URL to a 10x .h5 or an .h5ad file.

    Parameters:
    -----------
    url : str
        URL to the .h5 (10x HDF5) or .h5ad file
    var_names : str
        Name of the variable column to use as the variable index
    progress : bool
        Whether to show a progress bar

    Returns:
    --------
    anndata.AnnData
        Loaded AnnData object

    Raises:
    -------
    ValueError
        If ``url`` is not a valid URL or does not point to a ``.h5`` or
        ``.h5ad`` file.
    """
    if not is_valid_url(url):
        raise ValueError(f"URL is not valid: {url!r}")

    suffix = Path(urlparse(url).path).suffix
    if suffix not in _URL_SUFFIXES:
        supported = ", ".join(_URL_SUFFIXES)
        raise ValueError(
            f"Unsupported file type {suffix!r} in URL; supported types: {supported}"
        )

    file_content = fetch_file(url, progress=progress)
    return _read_adata_bytes(file_content, suffix, var_names=var_names)


def fetch_file(url: str, progress: bool = True) -> BytesIO:
    """Download a file from a URL into an in-memory buffer.

    Parameters
    ----------
    url : str
        URL to download.
    progress : bool, optional
        If True, display a tqdm progress bar. Default is True.

    Returns
    -------
    BytesIO
        In-memory buffer containing the downloaded file content.

    Raises
    ------
    requests.HTTPError
        If the HTTP request returns an error status code.
    """
    import requests
    from tqdm.auto import tqdm

    response = requests.get(url, stream=True)
    response.raise_for_status()

    total_size_in_bytes = int(response.headers.get("content-length", 0))
    block_size = 1024  # 1 Kibibyte

    if progress:
        progress_bar = tqdm(total=total_size_in_bytes, unit="iB", unit_scale=True)

    result = BytesIO()
    for data in response.iter_content(block_size):
        result.write(data)
        if progress:
            progress_bar.update(len(data))

    if progress:
        progress_bar.close()

    return result


def is_valid_url(url: str) -> bool:
    """Check whether a string is a valid URL.

    Parameters
    ----------
    url : str
        String to validate.

    Returns
    -------
    bool
        True if ``url`` has both a scheme and a netloc, False otherwise.
    """
    if not isinstance(url, str):
        return False

    result = urlparse(url)
    return all([result.scheme, result.netloc])


def get_file_hash(file_path, algorithm="sha256") -> str:
    """Compute the hash of a file using ``hashlib.file_digest`` (Python 3.11+).

    Parameters
    ----------
    file_path : str or Path
        Path to the file to hash.
    algorithm : str, optional
        Hash algorithm name accepted by :mod:`hashlib`, e.g. ``"sha256"`` or
        ``"md5"``. Default is ``"sha256"``.

    Returns
    -------
    str
        Hexadecimal digest string of the file contents.
    """
    with open(file_path, "rb") as f:
        digest = hashlib.file_digest(f, algorithm)

    return digest.hexdigest()


# ~64 MB shards: in the web data-path spike a 1 GB shard request (anndata's
# default) aborted in Pyodide.
_WEB_SHARD_BYTES = 64_000_000
# the uns["sclab"] entries a write_web_zarr preview keeps (X/X_scaled: x="csc")
_PREVIEW_UNS = ("dataset_info", "lineage", "X", "X_scaled")


def write_web_zarr(
    adata: AnnData,
    path: "str | Path | Store | StoreLike",
    csc_layers: Sequence[str] | None = None,
    *,
    x: Literal["both", "csc", "none"] = "both",
    obs_columns: Sequence[str] | None = None,
    obsm_keys: Sequence[str] | None = None,
) -> None:
    """Write ``adata`` to a ``.zarr`` store laid out for reading over HTTP.

    ``anndata.read_zarr`` and :func:`read_adata` read the store as usual. The
    layout follows sclab's web data-path spike (Pyodide reading AnnData from
    S3-compatible buckets; branch ``worktree-agent-adbe36657cf8ab1cd``,
    ``spikes/web-s3/results.md``):

    - Zarr v3 with consolidated metadata, so opening the store is one GET.
    - Every array is zstd-compressed (zarr's default codec) and sharded at
      about 64 MB rather than anndata's 1 GB: one object (request) per shard.
    - ``X`` is CSR (a dense or CSC ``X`` is converted) with the smallest
      unsigned index dtype that fits ``n_vars`` (uint16 below 65,536 genes)
      and anndata's default chunks.
    - ``X/csc`` is a gene-major copy of X: the same matrix as an anndata
      ``csc_matrix`` group (``data``, ``indices`` with the smallest unsigned
      dtype that fits ``n_obs``, ``indptr``) in chunks of about the mean
      number of non-zeros per gene (a power of two, 4,096 to 1,048,576
      elements), so one gene reads about three chunks. Gene ``j`` is
      ``data[a:b]`` and ``indices[a:b]`` (its cells) with
      ``a, b = indptr[j:j + 2]``; :func:`gene_values` reads it. anndata reads
      only ``X/data``, ``X/indices`` and ``X/indptr`` and ignores this group
      (checked with anndata 0.13: ``read_zarr``, ``read_lazy``,
      ``sparse_dataset``); a top-level group would make ``read_zarr`` fail,
      and one under ``uns`` would be loaded with it.
    - The layers in ``csc_layers`` are written as X is: CSR (a dense layer is
      converted, so it reads back sparse) with a gene-major copy at
      ``layers/<name>/csc``, which ``gene_values(..., layer=name)`` reads.
    - obs, var, obsm and the rest are written as ``anndata.write_zarr``
      writes them.

    A preview (``x="csc"`` or ``"none"``) is a small copy for a viewer that
    reads only obs, var, obsm and the gene-major matrix. It has no layers,
    varm, obsp, varp or raw, and its ``uns`` holds only
    ``uns["sclab"]``'s ``dataset_info`` and ``lineage`` (and, with
    ``x="csc"``, ``X`` and ``X_scaled``: what X holds). The root group's
    attributes declare it: ``"sclab": {"preview": true, "x": "csc"}`` (or
    ``"none"``); a full store has no ``"sclab"`` attribute.

    **Previews keep only** ``uns["sclab"]``'s ``dataset_info`` and
    ``lineage`` (and, for ``x="csc"``, the ``X``/``X_scaled`` notes above):
    **no History and no layer roles.**

    - ``x="csc"``: ``X`` itself is the gene-major matrix, an anndata
      ``csc_matrix`` group with exactly the arrays (and chunks) a full
      store's ``X/csc`` has; there is no ``X/csc`` and no CSR copy.
      ``anndata.read_zarr`` reads X as a ``csc_matrix``: a ``csc`` group
      under an ``X`` that is not a matrix fails it (anndata reads ``X`` as a
      dict), and so does any extra top-level group. :func:`gene_values`
      reads such an X; :func:`read_adata` and :func:`load_x` return it as
      CSR.
    - ``x="none"``: no ``X``; ``anndata.read_zarr`` gives ``X=None``.

    X is never densified; building a CSC copy holds about one more X (or
    layer) in memory while it is written. A CSC copy takes more space than
    its CSR matrix, as its small chunks compress less: on synthetic data
    (20,000 to 80,000 cells, 3,000 genes, 16% non-zero) 1.6x to 2.1x for
    counts and 3.0x to 3.5x for log-normalized values.

    Parameters
    ----------
    adata : AnnData
        The data. ``adata.X`` must be set.
    path : str, Path, zarr Store or StoreLike
        The ``.zarr`` folder to write; replaced if it exists. A zarr v3
        ``Store`` (or anything ``zarr.open_group`` takes, e.g. a dict) may be
        passed instead, which then gets the objects shard by shard: each
        shard, chunk and metadata document is one ``Store.set`` call (see
        Notes).
    csc_layers : sequence of str, optional
        Layers that also get a gene-major copy. Default None: the layer the
        dashboard's Gene Expression step plots by default
        (:func:`sclab.utils.unscaled_layer`: the log-normalized layer kept
        when X is scaled), if that is a layer and not X; else none. ``[]``:
        none. A preview has no layers: ignored if None, else must be empty.
    x : {"both", "csc", "none"}, optional
        ``"both"``: X as CSR plus its gene-major copy ``X/csc`` (a full
        store). ``"csc"``: a preview with only the gene-major X. ``"none"``:
        a preview without X. Default ``"both"``.
    obs_columns : sequence of str, optional
        The obs columns to write (any mode). Default None: all.
    obsm_keys : sequence of str, optional
        The obsm keys to write (any mode). Default None: all.

    Raises
    ------
    ValueError
        If ``adata.X`` is None (unless ``x="none"``); if ``x`` is not one of
        the above, or ``csc_layers`` is not empty for a preview; if a name in
        ``obs_columns`` or ``obsm_keys`` is not in ``adata``.
    KeyError
        If a name in ``csc_layers`` is not a layer.

    Notes
    -----
    Writing to a store (not a path) runs with ``zarr.config``
    ``async.concurrency`` 1, so a subclass's ``set`` calls are sequential, in a
    fixed order, and an exception from ``set`` propagates out of this
    function. ``set`` is an ``async def`` that may block (e.g. a synchronous
    request per shard): zarr awaits it on its I/O event loop (natively the
    ``zarr_io`` thread, not the caller's), one call at a time. Its value is a
    zarr ``Buffer``: ``value.as_buffer_like()`` is a zero-copy ``memoryview``,
    ``value.to_bytes()`` a copy.
    Besides ``set``, zarr calls ``delete_dir("")`` and ``clear`` first (the
    store is emptied: ``mode="w"``), ``get`` of the ``zarr.json`` of the
    groups and arrays it wrote (and of chunk keys it is about to set, which
    must answer ``None`` until set), ``set_if_not_exists`` of group
    ``zarr.json`` and, to consolidate metadata, ``get`` of ``.zgroup``,
    ``.zattrs`` and ``.zmetadata`` (not there), ``list_dir`` and ``get`` of
    every ``zarr.json``; no shard or chunk is read back. A group or array's
    ``zarr.json`` is set several times (the last one wins); each shard once.
    """
    import anndata as ad
    import scipy.sparse as sp
    import zarr
    from anndata.experimental import write_dispatched

    from .utils import unscaled_layer

    if x not in ("both", "csc", "none"):
        raise ValueError(f"x must be 'both', 'csc' or 'none', not {x!r}")
    preview = x != "both"
    if adata.X is None and x != "none":
        raise ValueError("write_web_zarr needs adata.X (or x='none')")
    for names, keys, what in (
        (obs_columns, adata.obs.columns, "obs_columns"),
        (obsm_keys, adata.obsm.keys(), "obsm_keys"),
    ):
        if names is not None and (missing := [k for k in names if k not in keys]):
            raise ValueError(f"{what} not in adata: {missing}")
    if preview and csc_layers:
        raise ValueError("A preview (x='csc' or 'none') has no layers: csc_layers")
    if csc_layers is None and not preview:
        default = unscaled_layer(adata)
        csc_layers = [] if default == "X" else [default]
    if missing := [k for k in csc_layers or [] if k not in adata.layers]:
        raise KeyError(f"csc_layers not in adata.layers: {missing}")
    gene_major = {"/X", *(f"/layers/{k}" for k in csc_layers or [])}
    skipped = {"/layers", "/varm", "/obsp", "/varp", "/raw"} if preview else set()
    if x == "none":
        skipped.add("/X")
    kept_uns = _PREVIEW_UNS if x == "csc" else _PREVIEW_UNS[:2]

    def callback(write, group, key, elem, *, dataset_kwargs, iospec):
        name = f"{group.name.rstrip('/')}/{key}"
        if name in skipped:
            return
        if name == "/obs" and obs_columns is not None:
            elem = elem[list(obs_columns)]
        elif name == "/obsm" and obsm_keys is not None:
            elem = {k: elem[k] for k in obsm_keys}
        elif name == "/uns" and preview:
            sclab = elem.get(UNS_KEY, {})
            elem = {UNS_KEY: {k: sclab[k] for k in kept_uns if k in sclab}}
        if name not in gene_major:
            return write(group, key, elem, dataset_kwargs=dataset_kwargs)
        M = elem if sp.issparse(elem) and elem.format == "csr" else sp.csr_matrix(elem)
        per_gene = max(M.nnz / max(M.shape[1], 1), 1)
        chunk = int(np.clip(2 ** np.ceil(np.log2(per_gene)), 4096, 1 << 20))
        csc_kwargs = {**dataset_kwargs, "chunks": (chunk,)}
        if x == "csc":  # X is the gene-major copy itself (see above)
            return ad.io.write_elem(group, key, M.tocsc(), dataset_kwargs=csc_kwargs)
        ad.io.write_elem(group, key, M, dataset_kwargs=dataset_kwargs)
        ad.io.write_elem(group[key], "csc", M.tocsc(), dataset_kwargs=csc_kwargs)

    config = {"array.target_shard_size_bytes": _WEB_SHARD_BYTES}
    if not isinstance(path, str | Path):  # a store: sequential, in a fixed order
        config["async.concurrency"] = 1
    with (
        ad.settings.override(write_csr_csc_indices_with_min_possible_dtype=True),
        zarr.config.set(config),
    ):
        root = zarr.open_group(path, mode="w", zarr_format=3)
        write_dispatched(root, "/", adata, callback=callback)
        if preview:  # JSON, in the root zarr.json: one GET for a JS reader
            root = zarr.open_group(root.store, mode="r+")  # anndata's attributes too
            root.attrs[UNS_KEY] = {"preview": True, "x": x}
        with warnings.catch_warnings():  # as anndata.write_zarr: not in the v3 spec
            warnings.filterwarnings("ignore", r".*[Cc]onsolidated metadata.*")
            zarr.consolidate_metadata(root.store)


def gene_values(
    store, gene: str | int, layer: str | None = None, *, var_names: str = "gene_ids"
) -> np.ndarray:
    """One gene's values in every cell, from a :func:`write_web_zarr` store.

    Reads only ``X/csc/indptr[j:j + 2]`` and that gene's ``data``/``indices``
    range (plus ``var``'s index, and if needed its ``var_names`` column, when
    ``gene`` is a name), so over HTTP it costs a few small Range requests
    whatever the size of X.

    Parameters
    ----------
    store : str, Path or zarr.Group
        The store: a local path or an http(s) URL (opened as
        :func:`open_zarr` opens it), or an open zarr group.
    gene : str or int
        A name in the store's var index (as written), else in its var column
        ``var_names`` (the names ``read_adata(..., var_names=...)`` gives the
        AnnData); or a column position.
    layer : str or None, optional
        Read this layer's gene-major copy (``layers/<layer>/csc``, written by
        ``write_web_zarr(..., csc_layers=[layer])``) instead of X's. None or
        ``"X"``: X. Default None.
    var_names : str, optional
        The var column :func:`read_adata` promoted to the AnnData's
        ``var_names``, where a name not in the index is looked up. Default
        ``"gene_ids"``, as in :func:`read_adata`.

    Returns
    -------
    numpy.ndarray
        The gene's column of X (or the layer), length ``n_obs``, its dtype.

    Raises
    ------
    KeyError
        If ``gene`` is in neither the var index nor the column
        ``var_names``, or the store has no gene-major copy of ``layer``
        (no expression matrix at all: with :func:`peek_sclab`'s
        ``x["reason"]`` as the message).

    Examples
    --------
    >>> group = sclab.io.open_zarr(url)
    >>> values = sclab.io.gene_values(group, "CD3E", layer="counts")
    """
    import zarr
    from anndata.io import read_elem

    group = store if isinstance(store, zarr.Group) else open_zarr(store)
    if isinstance(gene, str):
        var = group["var"]
        names = pd.Index(read_elem(var[var.attrs["_index"]]))
        if gene not in names and var_names in var:  # promoted by read_adata
            names = pd.Index(read_elem(var[var_names]))
        gene = names.get_loc(gene)
    # a slice, not [gene]: list indexing reads all of X (web data-path spike)
    column = _gene_major(group, layer)[:, gene : gene + 1]
    return column.toarray().ravel()


def _gene_major(group, layer: str | None):
    """The gene-major (CSC) copy of X or ``layer`` in a :func:`write_web_zarr`
    store (X itself if it is CSC, as in an ``x="csc"`` preview), as an
    ``anndata`` sparse dataset (nothing read yet)."""
    from anndata.io import sparse_dataset

    key = "X/csc" if layer in (None, "X") else f"layers/{layer}/csc"
    if key == "X/csc" and "X" in group:
        if group["X"].attrs.get("encoding-type") == "csc_matrix":
            key = "X"
    if key not in group:
        if reason := _no_matrix_reason(group):
            raise KeyError(reason)
        hint = f"; write_web_zarr(csc_layers=[{layer!r}])"
        if key == "X/csc":
            hint = " (write_web_zarr writes it unless x='none')"
        raise KeyError(f"No gene-major copy {key!r} in the store{hint}")
    return sparse_dataset(group[key])


def _lazy_gene_columns(adata: AnnData, idx, layer: str | None):
    """Columns ``idx`` of X (or ``layer``) as CSR, read from the gene-major
    copy in the store of an AnnData read with ``read_adata(lazy=True)``;
    None if ``adata`` holds its X (not lazy, or loaded)."""
    import scipy.sparse as sp

    group = getattr(adata, _LAZY_ATTR, None)
    if group is None:
        return None
    columns = _gene_major(group, layer)
    if tuple(columns.shape) != adata.shape:
        raise ValueError(f"adata's shape changed since read: {columns.shape}")
    pieces = [columns[:, j : j + 1] for j in idx]  # slices: see gene_values
    if not pieces:
        return sp.csr_matrix((adata.n_obs, 0), dtype=columns.dtype)
    return sp.hstack(pieces, format="csr")
