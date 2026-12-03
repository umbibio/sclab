"""read_adata from URLs and .zarr stores; write_web_zarr and gene_values."""

import functools
import io
import re
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from sclab._io import _PARTS, gene_values, read_adata, write_web_zarr

zarr = pytest.importorskip("zarr")  # not a dependency of old anndata


class _RangeHandler(SimpleHTTPRequestHandler):
    """http.server plus single byte ranges (zarr reads shards by Range)."""

    served: list[tuple[str, int]] = []  # (path, body bytes) per request

    def log_message(self, *args):
        pass

    def send_head(self):
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        path = Path(self.translate_path(self.path))
        if not m or not path.is_file():
            f = super().send_head()
            if f is not None and hasattr(f, "fileno"):
                self.served.append((self.path, path.stat().st_size))
            return f
        data = path.read_bytes()
        start, end = m.groups()
        if not start:  # suffix range: the last `end` bytes
            start, end = len(data) - int(end), len(data)
        else:
            start, end = int(start), int(end) + 1 if end else len(data)
        body = data[start:end]
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{end - 1}/{len(data)}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.served.append((self.path, len(body)))
        return io.BytesIO(body)


@pytest.fixture
def server(tmp_path):
    """A Range-capable local http.server over ``tmp_path / "srv"``."""
    folder = tmp_path / "srv"
    folder.mkdir()
    handler = functools.partial(_RangeHandler, directory=str(folder))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    _RangeHandler.served = []
    yield folder, f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()
    httpd.server_close()


def make_adata(n_obs=300, n_vars=300, seed=0) -> ad.AnnData:
    rng = np.random.default_rng(seed)
    X = sp.random(n_obs, n_vars, density=0.1, format="csr", dtype=np.float32, rng=rng)
    X.data = np.ceil(X.data * 10)
    adata = ad.AnnData(
        X,
        obs=pd.DataFrame(
            {"group": pd.Categorical(rng.choice(list("abc"), n_obs))},
            index=[f"c{i}" for i in range(n_obs)],
        ),
        var=pd.DataFrame(
            {"gene_ids": [f"ENSG{i}" for i in range(n_vars)]},
            index=[f"G{i}" for i in range(n_vars)],
        ),
    )
    adata.obsm["X_umap"] = rng.normal(size=(n_obs, 2)).astype(np.float32)
    return adata


def assert_same(a: ad.AnnData, b: ad.AnnData) -> None:
    assert sp.issparse(b.X) and b.X.format == "csr"
    np.testing.assert_array_equal(b.X.toarray(), np.asarray(a.X.todense()))
    pd.testing.assert_frame_equal(b.obs, a.obs)
    pd.testing.assert_index_equal(b.var_names, a.var_names)
    np.testing.assert_array_equal(b.obsm["X_umap"], a.obsm["X_umap"])


# --------------------------------------------------------------------------
# write_web_zarr / gene_values
# --------------------------------------------------------------------------
def test_write_web_zarr_round_trip_and_layout(tmp_path):
    adata = make_adata()
    path = tmp_path / "web.zarr"
    write_web_zarr(adata, path)

    back = ad.read_zarr(path)
    assert_same(adata, back)
    assert back.X.indices.dtype == np.uint16  # 300 genes
    assert list(back.uns) == []  # X/csc is not read into the AnnData

    group = zarr.open_group(path, mode="r")
    assert group.metadata.zarr_format == 3
    assert group.metadata.consolidated_metadata is not None
    assert group["X/csc"].attrs["encoding-type"] == "csc_matrix"
    assert group["X/csc/indices"].dtype == np.uint16  # 300 cells
    assert group["X/csc/data"].chunks == (4096,)
    assert all("Zstd" in type(c).__name__ for c in group["X/data"].compressors)


def test_gene_values_match_x_columns(tmp_path):
    adata = make_adata()
    path = tmp_path / "web.zarr"
    write_web_zarr(adata, path)
    group = zarr.open_group(path, mode="r")
    dense = adata.X.toarray()
    for j in range(adata.n_vars):
        np.testing.assert_array_equal(gene_values(group, j), dense[:, j])
    np.testing.assert_array_equal(gene_values(path, "G7"), dense[:, 7])
    with pytest.raises(KeyError):
        gene_values(group, "nope")


def test_gene_values_by_the_names_read_adata_promotes(tmp_path):
    from sclab.tools import group_summary
    from sclab.utils import gene_values as adata_gene_values

    adata = make_adata()  # var index G<i>, gene_ids ENSG<i>
    path = tmp_path / "web.zarr"
    write_web_zarr(adata, path)
    dense = adata.X.toarray()
    np.testing.assert_array_equal(gene_values(path, "ENSG7"), dense[:, 7])
    np.testing.assert_array_equal(gene_values(path, "G7"), dense[:, 7])  # index first
    with pytest.raises(KeyError):
        gene_values(path, "ENSG7", var_names="none")
    # a lazy AnnData has the promoted names; its readers map them to positions
    lazy = read_adata(path, lazy=True)
    assert lazy.var_names[7] == "ENSG7"
    np.testing.assert_array_equal(
        adata_gene_values(lazy, "ENSG7", "X"), dense[:, 7]
    )
    summary = group_summary(lazy, ["ENSG7", "ENSG3"], "group")
    eager = read_adata(path)
    expected = group_summary(eager, ["ENSG7", "ENSG3"], "group")
    pd.testing.assert_frame_equal(summary, expected)


def test_write_web_zarr_dense_x_and_uint32_cell_indices(tmp_path):
    n_obs = 70_000  # more cells than uint16 holds
    X = np.zeros((n_obs, 3), dtype=np.float32)
    X[[0, 65_536, 69_999], [0, 1, 1]] = [1, 2, 3]
    adata = ad.AnnData(X)
    path = tmp_path / "web.zarr"
    write_web_zarr(adata, path)
    group = zarr.open_group(path, mode="r")
    assert group["X/csc/indices"].dtype == np.uint32
    assert group["X/indices"].dtype == np.uint8  # 3 genes
    back = ad.read_zarr(path)
    assert sp.issparse(back.X)  # stored as CSR
    np.testing.assert_array_equal(back.X.toarray(), X)
    for j in range(3):
        np.testing.assert_array_equal(gene_values(group, j), X[:, j])


def test_write_web_zarr_needs_x(tmp_path):
    with pytest.raises(ValueError, match="adata.X"):
        write_web_zarr(ad.AnnData(obs=pd.DataFrame(index=["a"])), tmp_path / "w.zarr")


def test_gene_values_of_layers(tmp_path):
    adata = make_adata(n_vars=40)
    adata.layers["counts"] = adata.X.copy()
    adata.layers["log"] = np.log1p(adata.X.toarray())  # dense: written as CSR
    adata.layers["other"] = adata.X * 3
    path = tmp_path / "web.zarr"
    write_web_zarr(adata, path, csc_layers=["counts", "log"])
    group = zarr.open_group(path, mode="r")
    for layer in ("counts", "log"):
        dense = adata.layers[layer]
        dense = dense if isinstance(dense, np.ndarray) else dense.toarray()
        for j in range(adata.n_vars):
            np.testing.assert_array_equal(gene_values(group, j, layer), dense[:, j])
    np.testing.assert_array_equal(
        gene_values(path, "G7", layer="X"), adata.X[:, 7].toarray().ravel()
    )
    with pytest.raises(KeyError, match="csc_layers=\\['other'\\]"):
        gene_values(group, 0, layer="other")

    back = ad.read_zarr(path)  # anndata ignores the copies
    assert sp.issparse(back.layers["log"]) and back.layers["log"].format == "csr"
    np.testing.assert_array_equal(back.layers["log"].toarray(), adata.layers["log"])
    assert "csc" not in group["layers/other"]
    with pytest.raises(KeyError, match="nope"):
        write_web_zarr(adata, tmp_path / "w2.zarr", csc_layers=["nope"])


def test_write_web_zarr_default_csc_layer_and_raw(tmp_path):
    from sclab.utils import set_x_name

    adata = make_adata(n_vars=40)
    adata.raw = adata  # 40 genes; X keeps 30
    adata = adata[:, :30].copy()
    adata.layers["counts_log1p"] = adata.X.copy()
    write_web_zarr(adata, tmp_path / "plain.zarr")  # X not scaled: X/csc only
    assert "csc" not in zarr.open_group(tmp_path / "plain.zarr")["layers/counts_log1p"]

    set_x_name(adata, "counts_log1p_scale", scaled=True)
    write_web_zarr(adata, tmp_path / "web.zarr")
    group = zarr.open_group(tmp_path / "web.zarr", mode="r")
    assert "csc" in group["layers/counts_log1p"]  # what Gene Expression plots
    back = ad.read_zarr(tmp_path / "web.zarr")
    assert back.raw.shape == (adata.n_obs, 40)  # raw/X is raw's, not X
    np.testing.assert_array_equal(back.raw.X.toarray(), adata.raw.X.toarray())
    assert "csc" not in group["raw/X"]


# --------------------------------------------------------------------------
# read_adata: local .zarr and URLs
# --------------------------------------------------------------------------
@pytest.mark.parametrize("web", [False, True])
def test_read_adata_local_zarr(tmp_path, web):
    adata = make_adata()
    path = tmp_path / "x.zarr"
    write_web_zarr(adata, path) if web else adata.write_zarr(path)
    back = read_adata(path)
    assert back.var_names.tolist() == adata.var["gene_ids"].tolist()  # promoted
    np.testing.assert_array_equal(back.X.toarray(), adata.X.toarray())


@pytest.mark.parametrize("compression", [None, "gzip"])
def test_read_adata_h5ad_url(server, compression):
    folder, base = server
    adata = make_adata()
    adata.write_h5ad(folder / "x.h5ad", compression=compression)
    back = read_adata(f"{base}/x.h5ad")
    assert back.var_names.tolist() == adata.var["gene_ids"].tolist()
    back.var_names = adata.var_names
    assert_same(adata, back)


def test_read_adata_zarr_url_and_gene_values_reads_little(server):
    pytest.importorskip("aiohttp")  # zarr's fsspec HTTP store
    folder, base = server
    adata = make_adata(n_obs=2000, n_vars=300)
    write_web_zarr(adata, folder / "web.zarr")
    url = f"{base}/web.zarr"

    back = read_adata(url, var_names="none")
    assert_same(adata, back)

    _RangeHandler.served = []
    group = zarr.open_group(url, mode="r")  # one GET: consolidated zarr.json
    values = gene_values(group, 5)
    np.testing.assert_array_equal(values, adata.X[:, 5].toarray().ravel())
    # one GET for zarr.json, then indptr, data and indices of X/csc (shard index
    # + chunk each): measured 6 requests, 11 kB here
    served = [(p, n) for p, n in _RangeHandler.served if p != "/web.zarr/zarr.json"]
    assert all(p.startswith("/web.zarr/X/csc/") for p, _ in served)
    assert len(served) <= 6
    x_bytes = sum(f.stat().st_size for f in (folder / "web.zarr" / "X").rglob("*"))
    assert sum(n for _, n in served) < x_bytes / 10


def test_read_adata_rejects_unknown_url_suffix():
    with pytest.raises(ValueError, match=r"'\.csv'.*\.zarr"):
        read_adata("https://example.org/table.csv")


# --------------------------------------------------------------------------
# open_zarr
# --------------------------------------------------------------------------
def test_open_zarr_path_and_url(tmp_path, server):
    import sclab._io
    from sclab import io

    folder, base = server
    adata = make_adata()
    write_web_zarr(adata, folder / "web.zarr")
    assert sclab._io._zarr_group is io.open_zarr  # the old private name
    group = io.open_zarr(folder / "web.zarr")
    assert isinstance(group, zarr.Group) and group.read_only
    np.testing.assert_array_equal(
        gene_values(group, 3), adata.X[:, 3].toarray().ravel()
    )
    pytest.importorskip("aiohttp")  # zarr's fsspec HTTP store
    remote = io.open_zarr(f"{base}/web.zarr")
    assert isinstance(remote, zarr.Group) and remote.read_only
    np.testing.assert_array_equal(
        gene_values(remote, 3), adata.X[:, 3].toarray().ravel()
    )


# --------------------------------------------------------------------------
# read_adata(progress=..., lazy=True), load_x
# --------------------------------------------------------------------------
def rich_adata() -> ad.AnnData:
    """make_adata plus a sparse and a dense layer, raw, varm and uns."""
    adata = make_adata(n_obs=200, n_vars=50)
    adata.layers["counts"] = adata.X.copy()
    adata.layers["dense"] = adata.X.toarray() * 2
    adata.raw = adata
    adata.varm["loadings"] = np.ones((adata.n_vars, 3))
    adata.uns["params"] = {"a": 1, "b": np.arange(3)}
    return adata


def assert_identical(a: ad.AnnData, b: ad.AnnData) -> None:
    from anndata.tests.helpers import assert_equal

    assert_equal(a, b)
    assert list(a.layers) == list(b.layers)
    for x, y in [(a.X, b.X), *((a.layers[k], b.layers[k]) for k in a.layers)]:
        assert type(x) is type(y) and x.dtype == y.dtype
        if sp.issparse(x):
            assert x.indices.dtype == y.indices.dtype
            assert x.indptr.dtype == y.indptr.dtype


def write(adata, path, how):
    if how == "web":
        write_web_zarr(adata, path)
    elif how == "zarr":
        adata.write_zarr(path)
    else:
        adata.write_h5ad(path, compression="gzip")


@pytest.fixture
def small_pieces(monkeypatch):
    import sclab._io

    monkeypatch.setattr(sclab._io, "_PIECE_BYTES", 4096)  # many pieces


@pytest.mark.usefixtures("small_pieces")
@pytest.mark.parametrize(
    ("how", "suffix"), [("web", ".zarr"), ("zarr", ".zarr"), ("h5ad", ".h5ad")]
)
def test_read_adata_progress_same_result_monotonic(tmp_path, how, suffix):
    path = tmp_path / f"x{suffix}"
    write(rich_adata(), path, how)
    calls = []
    back = read_adata(path, progress=lambda done, total: calls.append((done, total)))
    assert_identical(read_adata(path), back)

    done = [d for d, _ in calls]
    total = calls[0][1]
    assert len(calls) >= 8 and done[0] == 0 and done[-1] == total  # 7 arrays
    assert all(t == total for _, t in calls) and done == sorted(done)
    stored = ad.read_zarr(path) if suffix == ".zarr" else ad.read_h5ad(path)  # as written
    arrays = [stored.layers["dense"]] + [
        getattr(m, p)
        for m in (stored.X, stored.layers["counts"])
        for p in ("data", "indices", "indptr")
    ]
    assert total == sum(a.nbytes for a in arrays)  # decoded bytes, X and layers


@pytest.mark.usefixtures("small_pieces")
def test_arrays_read_in_whole_chunk_pieces(tmp_path):
    from anndata.io import read_elem, write_elem

    from sclab._io import _read_x_and_layers

    X = make_adata(n_obs=400).X  # ~12,000 values
    group = zarr.open_group(tmp_path / "g.zarr", mode="w")
    write_elem(group, "X", X, dataset_kwargs={"chunks": (1000,)})
    calls = []
    back = _read_x_and_layers(group, lambda *a: calls.append(a))["X"]
    assert_identical(ad.AnnData(read_elem(group["X"])), ad.AnnData(back))
    # data (float32) and indices (int32): 4 kB pieces = 1,000 values, one chunk
    n_values = -(-X.nnz // 1000)
    assert len(calls) == 1 + 2 * n_values + 1  # + indptr in one piece
    assert calls[-1][0] == calls[-1][1]


def test_read_adata_progress_url(server):
    folder, base = server
    rich_adata().write_h5ad(folder / "x.h5ad")
    calls = []
    back = read_adata(f"{base}/x.h5ad", progress=lambda *a: calls.append(a))
    assert_identical(read_adata(folder / "x.h5ad"), back)
    assert calls[-1][0] == calls[-1][1] > 0


class Cancelled(Exception):
    pass


def cancel_after(n):
    calls = []

    def progress(done, total):
        calls.append(done)
        if len(calls) > n:
            raise Cancelled

    return progress


@pytest.mark.usefixtures("small_pieces")
@pytest.mark.parametrize("suffix", [".zarr", ".h5ad"])
def test_read_adata_cancel(tmp_path, suffix):
    path = tmp_path / f"x{suffix}"
    write(rich_adata(), path, "web" if suffix == ".zarr" else "h5ad")
    with pytest.raises(Cancelled):
        read_adata(path, progress=cancel_after(3))
    assert_identical(read_adata(path), read_adata(path, progress=lambda *a: None))


def test_small_arrays_are_fetched_together_before_reading(tmp_path):
    import asyncio
    import json

    from anndata.io import read_elem
    from anndata.tests.helpers import assert_equal
    from zarr.storage import LocalStore, WrapperStore

    from sclab._io import _prefetched
    from sclab.io import load_x

    class Counting(WrapperStore):
        async def get(self, key, prototype, byte_range=None):
            gets.append(key)
            await asyncio.sleep(0)
            return await self._store.get(key, prototype, byte_range)

    path = tmp_path / "web.zarr"
    adata = rich_adata()
    write_web_zarr(adata, path)
    gets = []
    group = zarr.open_group(Counting(LocalStore(path, read_only=True)), mode="r")
    fast = _prefetched(group)
    assert any(k.startswith("uns/params/") for k in gets)
    assert not any(k.startswith(("X/", "layers/")) for k in gets)
    gets.clear()  # anndata's reads come from memory: no request each
    assert read_elem(fast["uns"])["params"]["a"] == 1
    pd.testing.assert_frame_equal(read_elem(fast["obs"]), adata.obs)
    assert gets == []
    eager = read_adata(path)

    # a store without consolidated metadata (older ones) is read as before
    meta = json.loads((path / "zarr.json").read_text())
    del meta["consolidated_metadata"]
    (path / "zarr.json").write_text(json.dumps(meta))
    group = zarr.open_group(path, mode="r")
    assert _prefetched(group) is group
    assert_equal(read_adata(path), eager)  # layers listed in the store's order
    lazy = read_adata(path, lazy=True)
    load_x(lazy)
    assert_equal(lazy, eager)


@pytest.mark.usefixtures("small_pieces")
def test_lazy_read_then_load_x_equals_eager(tmp_path):
    from sclab.io import load_x

    path = tmp_path / "web.zarr"
    write_web_zarr(rich_adata(), path)
    eager = read_adata(path)

    lazy = read_adata(path, lazy=True)
    assert lazy.X is None and list(lazy.layers) == []
    pd.testing.assert_frame_equal(lazy.obs, eager.obs)
    pd.testing.assert_frame_equal(lazy.var, eager.var)  # var_names promoted too
    np.testing.assert_array_equal(lazy.obsm["X_umap"], eager.obsm["X_umap"])
    assert lazy.raw is not None and lazy.uns["params"]["a"] == 1
    with pytest.raises(ValueError, match="no X to load"):
        load_x(lazy.copy())  # copies do not carry the store

    # cancelled: nothing changes, and loading again works
    with pytest.raises(Cancelled):
        load_x(lazy, progress=cancel_after(3))
    assert lazy.X is None and list(lazy.layers) == []

    calls = []
    load_x(lazy, progress=lambda *a: calls.append(a))
    assert calls[-1][0] == calls[-1][1]
    assert_identical(eager, lazy)
    with pytest.raises(ValueError, match="no X to load"):
        load_x(lazy)  # loaded already


def test_lazy_is_for_zarr_only(tmp_path):
    from sclab.io import load_x

    adata = make_adata()
    adata.write_h5ad(tmp_path / "x.h5ad")
    with pytest.raises(ValueError, match="lazy"):
        read_adata(tmp_path / "x.h5ad", lazy=True)
    with pytest.raises(ValueError, match="no X to load"):
        load_x(adata)


@pytest.mark.parametrize("lazy", [False, True])
def test_read_upcasts_min_dtype_indices_so_pca_runs(tmp_path, lazy):
    import sclab.preprocess as pp
    from sclab.io import load_x

    adata = make_adata()
    adata.layers["counts"] = adata.X.copy()
    adata.raw = adata
    path = tmp_path / "web.zarr"
    write_web_zarr(adata, path)
    assert zarr.open_group(path, mode="r")["X/indices"].dtype == np.uint16  # the store

    out = read_adata(path, lazy=lazy)
    if lazy:
        load_x(out)
    for m in (out.X, out.layers["counts"], out.raw.X):
        assert m.indices.dtype == m.indptr.dtype == np.int32
    pp.pca(out, n_comps=5)
    assert out.obsm["X_pca"].shape == (300, 5)
    # gene_values reads dense values from the store: indices dtypes do not matter
    np.testing.assert_array_equal(
        gene_values(path, "G3"), np.asarray(adata.X[:, 3].todense()).ravel()
    )


def test_bytes_to_load_is_memory_progress_total_is_stored_bytes(tmp_path):
    from sclab.io import load_x
    from sclab.session import Session

    adata = make_adata()
    adata.layers["counts"] = adata.X.copy()
    adata.raw = adata
    path = tmp_path / "web.zarr"
    write_web_zarr(adata, path)
    store = zarr.open_group(path, mode="r")
    assert store["X/indices"].dtype == np.uint16

    lazy = read_adata(path, lazy=True)
    memory = Session(lazy).bytes_to_load
    calls = []
    load_x(lazy, progress=lambda *a: calls.append(a))

    stored = sum(
        store[f"{k}/{p}"].nbytes for k in ("X", "layers/counts") for p in _PARTS
    )
    assert calls[-1] == (stored, stored)  # the bytes read, as stored
    loaded = [lazy.X, lazy.layers["counts"]]  # raw.X is not loaded by load_x
    assert memory == sum(
        a.nbytes for m in loaded for a in (m.data, m.indices, m.indptr)
    )
    assert memory > stored  # uint16 indices are int32 in memory


def _pyodide_sync(sync):
    """zarr's sync() as in Pyodide: the result comes back through a JS promise,
    so a float (np.float64 too) becomes a JS number, then a Python float, or an
    int if integral."""

    def wrapped(*args, **kwargs):
        result = sync(*args, **kwargs)
        if isinstance(result, float):
            return int(result) if result.is_integer() else float(result)
        return result

    return wrapped


@pytest.mark.parametrize("pyodide", [False, True])
def test_uns_scalar_params_round_trip_eager_and_lazy(tmp_path, monkeypatch, pyodide):
    # Guided Pseudotime's params: "min_snr" failed to read in Pyodide
    from anndata._io.specs.registry import _REGISTRY, IOSpec

    from sclab import _io

    params = {"min_snr": 0.25, "roughness": 0.0, "n": 5, "periodic": True, "s": "x"}
    adata = make_adata()
    adata.uns["pseudotime"] = {"params": params}
    path = tmp_path / "web.zarr"
    write_web_zarr(adata, path)
    if pyodide:
        key = (zarr.Array, IOSpec("numeric-scalar", "0.2.0"), frozenset())
        monkeypatch.setitem(_REGISTRY.read, key, _REGISTRY.read[key])  # restored after
        sync = zarr.core.array.sync
        monkeypatch.setattr(zarr.core.array, "sync", _pyodide_sync(sync))
        with pytest.raises(AttributeError, match="has no attribute 'item'"):
            ad.read_zarr(path)  # anndata alone: the bug
        _io._pyodide_zarr_scalars()  # open_zarr does this in Pyodide

    for lazy in (False, True):
        back = read_adata(path, lazy=lazy).uns["pseudotime"]["params"]
        assert back == params
        assert {k: type(v) for k, v in back.items()} == {
            k: type(v) for k, v in params.items()
        }
