"""read_adata from URLs and .zarr stores; write_web_zarr and gene_values."""

import asyncio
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

from sclab._io import (
    _PARTS,
    _lazy_gene_columns,
    gene_values,
    read_adata,
    write_web_zarr,
)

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


class RecordingStore(zarr.storage.MemoryStore):
    """A MemoryStore that logs every call (name, key) in ``calls``, each ``set``
    with its size in ``sizes``, and the most ``set`` calls ever in flight; with
    ``fail_on``, a ``set`` of a key containing it raises OSError."""

    def __init__(self, fail_on=None, **kwargs):  # zarr reopens it with store_dict
        super().__init__(**kwargs)
        self.calls, self.sizes, self.fail_on = [], [], fail_on
        self.in_flight = self.max_in_flight = 0
        self.threads = set()

    def _log(self, name, key=""):
        self.calls.append((name, key))

    async def set(self, key, value, byte_range=None):
        self._log("set", key)
        self.sizes.append((key, len(value.to_bytes())))
        self.threads.add(threading.get_ident())
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            await asyncio.sleep(0)  # lets a concurrent set start
            if self.fail_on and self.fail_on in key:
                raise OSError(f"network error at {key}")
            await super().set(key, value, byte_range)
        finally:
            self.in_flight -= 1

    async def get(self, key, prototype, byte_range=None):
        self._log("get", key)
        return await super().get(key, prototype, byte_range)

    async def set_if_not_exists(self, key, value):
        self._log("set_if_not_exists", key)
        return await super().set_if_not_exists(key, value)

    async def delete_dir(self, prefix):
        self._log("delete_dir", prefix)
        return await super().delete_dir(prefix)

    async def clear(self):
        self._log("clear")
        return await super().clear()

    def list_dir(self, prefix):
        self._log("list_dir", prefix)
        return super().list_dir(prefix)

    def list_prefix(self, prefix):
        self._log("list_prefix", prefix)
        return super().list_prefix(prefix)

    @property
    def objects(self):
        return {k: v.to_bytes() for k, v in self._store_dict.items()}


def test_write_web_zarr_to_a_store_equals_the_path(tmp_path):
    adata = make_adata()
    adata.layers["counts"] = adata.X.copy()
    path = tmp_path / "web.zarr"
    write_web_zarr(adata, path, csc_layers=["counts"])
    plain = {}  # a StoreLike
    write_web_zarr(adata, plain, csc_layers=["counts"])
    store = zarr.storage.MemoryStore()
    write_web_zarr(adata, store, csc_layers=["counts"])

    files = {  # the same objects, byte for byte
        p.relative_to(path).as_posix(): p.read_bytes()
        for p in path.rglob("*")
        if p.is_file()
    }
    objects = {k: v.to_bytes() for k, v in store._store_dict.items()}
    assert set(objects) == set(files) == set(plain)
    assert objects == files
    assert_same(adata, ad.read_zarr(store))
    assert_same(adata, ad.read_zarr(path))
    group = zarr.open_group(store, mode="r")
    assert group.metadata.consolidated_metadata is not None
    dense = adata.X.toarray()
    for j in (0, 7, adata.n_vars - 1):
        np.testing.assert_array_equal(gene_values(group, j), dense[:, j])
        np.testing.assert_array_equal(gene_values(group, j, layer="counts"), dense[:, j])

    folder = tmp_path / "from_store.zarr"  # and sclab's reader on it
    for key, data in objects.items():
        (folder / key).parent.mkdir(parents=True, exist_ok=True)
        (folder / key).write_bytes(data)
    assert_identical(read_adata(path), read_adata(folder))

    old = zarr.storage.MemoryStore()  # written before: replaced, not merged
    zarr.open_group(old, mode="w").create_array("stale", shape=(3,), dtype="i4")
    write_web_zarr(adata, old, csc_layers=["counts"])
    assert {k: v.to_bytes() for k, v in old._store_dict.items()} == objects


def test_write_web_zarr_hands_each_object_to_the_store_once(monkeypatch):
    """Every shard is one ``set``; the order is fixed and the calls are
    sequential; the store answers from what it holds (no shard is read back)."""
    import sclab._io

    monkeypatch.setattr(sclab._io, "_WEB_SHARD_BYTES", 20_000)  # several shards
    adata = make_adata(n_obs=3000, n_vars=100)
    stores = [RecordingStore(), RecordingStore()]
    for store in stores:
        write_web_zarr(adata, store, csc_layers=[])
    store, again = stores
    assert [c for c in store.calls if c[0] == "set"] == [
        c for c in again.calls if c[0] == "set"
    ]  # the same order twice
    assert store.max_in_flight == 1  # sequential, not gathered
    assert len(store.threads) == 1  # all on zarr's one I/O thread
    sets = [k for k, _ in store.sizes]
    shards = [(k, n) for k, n in store.sizes if not k.endswith("zarr.json")]
    assert len({k for k, _ in shards}) == len(shards) > 5  # each shard once
    assert any(k.startswith("X/data/c/") for k, _ in shards)
    assert max(n for _, n in shards) < 2 * 20_000  # about one shard
    assert sets[-1] == "zarr.json"  # the consolidated root, last
    assert_same(adata, ad.read_zarr(store))

    names = {name for name, _ in store.calls}
    assert names == {
        "set", "get", "set_if_not_exists", "delete_dir", "clear", "list_dir", "list_prefix"
    }  # no exists, delete or get_partial_values
    assert store.calls[:2] == [("delete_dir", ""), ("list_prefix", "")]
    set_at = {}
    for i, (name, key) in enumerate(store.calls):
        if name == "set":
            set_at.setdefault(key, i)
    for i, (name, key) in enumerate(store.calls):
        if name == "get" and not key.endswith("zarr.json"):
            # only a chunk about to be written, or consolidation's probes
            assert key.startswith(".z") or set_at.get(key, i + 1) > i, key
    reads = {k for name, k in store.calls if name == "get"}
    assert all(k.endswith("zarr.json") or k.startswith(".z") or "/c/" in k for k in reads)


def test_write_web_zarr_store_error_propagates():
    adata = make_adata()
    store = RecordingStore(fail_on="X/data/c/0")
    with pytest.raises(OSError, match="network error at X/data/c/0"):
        write_web_zarr(adata, store, csc_layers=[])
    assert store.in_flight == 0  # nothing left running
    with pytest.raises(OSError, match="network error at zarr.json"):
        write_web_zarr(adata, RecordingStore(fail_on="zarr.json"), csc_layers=[])
    write_web_zarr(adata, RecordingStore(), csc_layers=[])  # and it still writes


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
# write_web_zarr previews (x="csc" / "none")
# --------------------------------------------------------------------------
NO_X_PREVIEW = (
    "No expression matrix · preview written without one (write_web_zarr x='none')"
)
NO_X = "No expression matrix · the file has no X and no layers"


def preview_adata() -> ad.AnnData:
    """make_adata with everything a preview drops."""
    adata = make_adata(n_vars=40)
    adata.raw = adata
    adata.obs["n"] = np.arange(adata.n_obs)
    adata.obsm["X_pca"] = np.ones((adata.n_obs, 3), dtype=np.float32)
    adata.layers["counts"] = adata.X.copy()
    adata.obsp["connectivities"] = sp.identity(adata.n_obs, format="csr")
    adata.varp["corr"] = sp.identity(adata.n_vars, format="csr")
    adata.varm["PCs"] = np.ones((adata.n_vars, 3))
    adata.uns["sclab"] = {
        "dataset_info": "{}", "lineage": "{}", "X": "counts", "X_scaled": False,
        "history": "[]",
    }
    adata.uns["other"] = {"a": 1}
    return adata


def files_of(path) -> dict:
    return {
        p.relative_to(path).as_posix(): p.read_bytes()
        for p in Path(path).rglob("*")
        if p.is_file()
    }


@pytest.mark.parametrize("x", ["csc", "none"])
def test_write_web_zarr_preview(tmp_path, x):
    adata = preview_adata()
    write_web_zarr(adata, tmp_path / "full.zarr")
    path = tmp_path / "preview.zarr"
    write_web_zarr(adata, path, x=x)

    back = ad.read_zarr(path)
    pd.testing.assert_frame_equal(back.obs, adata.obs)
    pd.testing.assert_frame_equal(back.var, adata.var)
    assert set(back.obsm) == {"X_umap", "X_pca"}
    np.testing.assert_array_equal(back.obsm["X_umap"], adata.obsm["X_umap"])
    assert back.raw is None
    assert not back.layers and not back.obsp and not back.varp and not back.varm
    sclab = {"dataset_info": "{}", "lineage": "{}"}
    if x == "csc":
        sclab |= {"X": "counts", "X_scaled": False}
    assert set(back.uns) == {"sclab"} and back.uns["sclab"] == sclab

    group = zarr.open_group(path, mode="r")
    assert group.attrs["sclab"] == {"preview": True, "x": x}
    assert group.attrs["encoding-type"] == "anndata"  # anndata's, kept
    assert "sclab" not in zarr.open_group(tmp_path / "full.zarr", mode="r").attrs
    full = files_of(tmp_path / "full.zarr")
    files = files_of(path)
    dropped = ("layers", "raw", "obsp", "varp", "varm")
    assert not any(k.startswith(dropped) for k in files)
    if x == "none":
        assert back.X is None and "X" not in group
        assert not any(k.startswith("X/") for k in files)
        with pytest.raises(KeyError) as error:
            gene_values(group, 0)
        assert error.value.args == (NO_X_PREVIEW,)
        return
    # X is the full store's X/csc, object for object; no CSR, no X/csc
    x_files = {k: v for k, v in files.items() if k.startswith("X/")}
    assert x_files == {
        k.replace("X/csc/", "X/"): v for k, v in full.items() if k.startswith("X/csc/")
    }
    assert group["X"].attrs["encoding-type"] == "csc_matrix" and "csc" not in group["X"]
    assert sp.issparse(back.X) and back.X.format == "csc"
    np.testing.assert_array_equal(back.X.toarray(), adata.X.toarray())
    dense = adata.X.toarray()
    for j in (0, 7, adata.n_vars - 1):
        np.testing.assert_array_equal(gene_values(group, j), dense[:, j])


@pytest.mark.parametrize("x", ["csc", "none"])
def test_read_adata_of_a_preview(tmp_path, x):
    from sclab.io import load_x
    from sclab.utils import gene_values as adata_gene_values

    adata = preview_adata()
    del adata.uns["sclab"]  # read_adata signs it: X or nothing
    path = tmp_path / "preview.zarr"
    write_web_zarr(adata, path, x=x)
    eager = read_adata(path)
    lazy = read_adata(path, lazy=True)
    load = read_adata(path, lazy=True)
    load_x(load)
    for back in (eager, lazy, load):
        assert back.shape == adata.shape
        assert list(back.obs.columns) == list(adata.obs.columns)
    if x == "none":
        assert eager.X is None and load.X is None
        return
    dense = adata.X.toarray()
    np.testing.assert_array_equal(eager.X.toarray(), dense)
    np.testing.assert_array_equal(load.X.toarray(), dense)
    np.testing.assert_array_equal(adata_gene_values(lazy, "ENSG7", "X"), dense[:, 7])
    pieces = read_adata(path, progress=lambda *a: None)
    for back in (eager, load, pieces):  # cell-major again, int32 indices
        assert back.X.format == "csr"
        assert back.X.indices.dtype == back.X.indptr.dtype == np.int32
        np.testing.assert_array_equal(back.X.toarray(), dense)
    np.testing.assert_array_equal(gene_values(path, 7), dense[:, 7])  # on disk: CSC


def test_peek_sclab_of_a_preview(tmp_path):
    from sclab.io import peek_sclab

    adata = preview_adata()
    for x in ("csc", "none"):
        write_web_zarr(adata, tmp_path / f"{x}.zarr", x=x)
        peek = peek_sclab(tmp_path / f"{x}.zarr")
        assert peek["shape"] == adata.shape
        assert peek["layers"] is None and peek["obsm"] == ["X_pca", "X_umap"]


@pytest.mark.parametrize(
    "x, kind, gene_major, reason",
    [
        ("both", "csr", True, None),
        ("csc", "csc", True, None),
        ("none", "none", False, NO_X_PREVIEW),
    ],
)
def test_peek_sclab_x_and_open_group(tmp_path, x, kind, gene_major, reason):
    from sclab.io import peek_sclab

    path = tmp_path / "w.zarr"
    write_web_zarr(preview_adata(), path, x=x)
    peek = peek_sclab(path)
    assert peek["x"] == {"kind": kind, "gene_major": gene_major, "reason": reason}
    assert peek_sclab(zarr.open_group(path, mode="r")) == peek


@pytest.mark.parametrize("suffix", [".zarr", ".h5ad"])
def test_no_x_and_no_layers(tmp_path, suffix):
    import h5py

    from sclab.io import peek_sclab

    adata = make_adata()
    path = tmp_path / f"x{suffix}"
    empty = ad.AnnData(obs=adata.obs, var=adata.var)
    write(empty, path, suffix[1:])
    peek = peek_sclab(path)
    assert peek["x"] == {"kind": "none", "gene_major": False, "reason": NO_X}
    if suffix == ".zarr":
        assert peek_sclab(zarr.open_group(path, mode="r")) == peek
    else:
        with h5py.File(path, "r") as f:
            assert peek_sclab(f) == peek
            assert "obs" in f  # left open
    lazy = read_adata(path, lazy=True)
    with pytest.raises(KeyError) as error:
        _lazy_gene_columns(lazy, [0], None)
    assert error.value.args == (NO_X,)

    # a dense X; no X but a layer (not "no matrix")
    path = tmp_path / f"y{suffix}"  # lazy holds the .h5ad open
    write(ad.AnnData(np.ones((3, 2), dtype=np.float32)), path, suffix[1:])
    assert peek_sclab(path)["x"] == {
        "kind": "dense", "gene_major": False, "reason": None,
    }
    empty.layers["counts"] = adata.X
    write(empty, path, suffix[1:])
    assert peek_sclab(path)["x"] == {
        "kind": "none", "gene_major": False, "reason": None,
    }


def test_write_web_zarr_subsets(tmp_path):
    adata = preview_adata()
    for x in ("both", "csc", "none"):
        path = tmp_path / f"{x}.zarr"
        write_web_zarr(adata, path, x=x, obs_columns=["n"], obsm_keys=["X_umap"])
        back = ad.read_zarr(path)
        assert list(back.obs.columns) == ["n"] and list(back.obsm) == ["X_umap"]
    assert "counts" in ad.read_zarr(tmp_path / "both.zarr").layers  # kept
    empty = tmp_path / "empty.zarr"
    write_web_zarr(adata, empty, x="none", obs_columns=[], obsm_keys=[])
    back = ad.read_zarr(empty)
    assert back.shape == adata.shape and not len(back.obs.columns) and not back.obsm
    # all names: the same objects as no subset
    write_web_zarr(
        adata, tmp_path / "all.zarr", obs_columns=list(adata.obs),
        obsm_keys=list(adata.obsm),
    )
    write_web_zarr(adata, tmp_path / "default.zarr")
    assert files_of(tmp_path / "all.zarr") == files_of(tmp_path / "default.zarr")


def test_write_web_zarr_preview_bad_arguments(tmp_path):
    adata = preview_adata()
    path = tmp_path / "w.zarr"
    with pytest.raises(ValueError, match=r"obs_columns not in adata: \['nope'\]"):
        write_web_zarr(adata, path, obs_columns=["group", "nope"])
    with pytest.raises(ValueError, match=r"obsm_keys not in adata: \['X_tsne'\]"):
        write_web_zarr(adata, path, x="csc", obsm_keys=["X_tsne"])
    with pytest.raises(ValueError, match="x must be"):
        write_web_zarr(adata, path, x="csr")
    with pytest.raises(ValueError, match="no layers"):
        write_web_zarr(adata, path, x="csc", csc_layers=["counts"])
    write_web_zarr(adata, path, x="csc", csc_layers=[])  # empty is fine
    no_x = ad.AnnData(obs=adata.obs, var=adata.var)
    with pytest.raises(ValueError, match="adata.X"):
        write_web_zarr(no_x, path, x="csc")
    write_web_zarr(no_x, path, x="none")
    assert ad.read_zarr(path).X is None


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
# format=: what a path or URL is, whatever its name
# --------------------------------------------------------------------------
def test_format_zarr_local_folder_without_suffix(tmp_path):
    from sclab.io import load_x, peek_sclab

    adata = make_adata()
    path = tmp_path / "atlas-v2"
    write_web_zarr(adata, path)
    eager = read_adata(path, format="zarr", var_names="none")
    assert_same(adata, eager)
    pieces = read_adata(
        path, format="zarr", var_names="none", progress=lambda *a: None
    )
    assert_same(adata, pieces)
    lazy = read_adata(path, format="zarr", var_names="none", lazy=True)
    assert lazy.X is None
    load_x(lazy)
    assert_same(adata, lazy)
    assert peek_sclab(path, format="zarr")["shape"] == adata.shape
    with pytest.raises(FileNotFoundError):  # as before: taken for an mtx folder
        read_adata(path)
    assert peek_sclab(path)["shape"] is None


@pytest.mark.parametrize("url_path", ["atlas-v2", "atlas-v2/", "atlas.v2/"])
def test_format_zarr_url_without_suffix(server, url_path):
    pytest.importorskip("aiohttp")  # zarr's fsspec HTTP store
    from sclab.io import load_x, peek_sclab
    from sclab.lineage import read

    folder, base = server
    adata = make_adata()
    write_web_zarr(adata, folder / url_path)
    url = f"{base}/{url_path}"
    eager = read_adata(url, format="zarr", var_names="none")
    assert_same(adata, eager)
    source = read(eager)["sources"][0]
    assert source["file_sha256"] is None
    assert source["file_name"] == url_path.rstrip("/")
    lazy = read_adata(url, format="zarr", var_names="none", lazy=True)
    load_x(lazy)
    assert_same(adata, lazy)
    assert peek_sclab(url, format="zarr")["shape"] == adata.shape
    with pytest.raises(ValueError, match="Unsupported file type"):
        read_adata(url)


@pytest.mark.parametrize("name", ["renamed.bin", "content"])
def test_format_h5ad_path_and_url(server, name):
    from sclab.io import peek_sclab

    folder, base = server
    adata = make_adata()
    adata.write_h5ad(folder / name)
    assert_same(adata, read_adata(folder / name, format="h5ad", var_names="none"))
    assert peek_sclab(folder / name, format="h5ad")["shape"] == adata.shape
    url = f"{base}/{name}"
    back = read_adata(url, format="h5ad", var_names="none", progress=lambda *a: None)
    assert_same(adata, back)


def test_format_h5_url_and_max_barcodes(server):
    import h5py

    from sclab.io import peek_sclab

    folder, base = server
    X = sp.csc_matrix(np.arange(1, 13).reshape(3, 4))  # genes x barcodes
    with h5py.File(folder / "content", "w") as f:
        g = f.create_group("matrix")
        g["barcodes"] = np.array([b"a", b"b", b"c", b"d"])
        g["data"], g["indices"], g["indptr"] = X.data, X.indices, X.indptr
        g["shape"] = np.array(X.shape)
        features = g.create_group("features")
        features["id"] = features["name"] = np.array([b"g1", b"g2", b"g3"])
        features["feature_type"] = np.array([b"Gene Expression"] * 3)
        features["genome"] = np.array([b"x"] * 3)
    for path in (folder / "content", f"{base}/content"):
        back = read_adata(path, format="h5", max_barcodes=2)
        assert list(back.obs_names) == ["c", "d"]
    assert peek_sclab(folder / "content", format="h5")["shape"] == (4, 3)


def test_format_plugin_reader(tmp_path, server):
    from sclab.io import register_reader, unregister_reader

    folder, base = server
    (folder / "content").write_text("x")
    register_reader(".foo", lambda path: make_adata(n_obs=5), plugin="t")
    try:
        for path in (folder / "content", f"{base}/content"):
            assert read_adata(path, format="foo").n_obs == 5
    finally:
        unregister_reader(".foo")


def test_format_bad_value(tmp_path):
    from sclab.io import peek_sclab

    for read in (read_adata, peek_sclab):
        with pytest.raises(ValueError, match="'zarr', 'h5ad'.*not 'parquet'"):
            read(tmp_path / "x.zarr", format="parquet")
    with pytest.raises(ValueError, match="local folders"):
        read_adata("https://example.org/data", format="mtx")
    (tmp_path / "f").write_text("x")
    with pytest.raises(ValueError, match="needs a folder"):
        read_adata(tmp_path / "f", format="mtx")


def test_fetchstore_keys_under_a_url_without_suffix(tmp_path, monkeypatch):
    """Pyodide's store, with pyfetch serving a local folder: base + "/" + key."""
    import sys
    import types

    adata = make_adata()
    write_web_zarr(adata, tmp_path / "atlas-v2")
    base = "https://host/datasets/atlas-v2"
    requested = []

    async def pyfetch(url, headers=None, method="GET"):
        requested.append(url)
        file = tmp_path / "atlas-v2" / url.removeprefix(base + "/")
        data = file.read_bytes() if file.is_file() else None
        rng = (headers or {}).get("Range")
        if rng and data is not None:
            start, end = rng.removeprefix("bytes=").split("-")
            if not start:
                data = data[-int(end) :]
            else:
                data = data[int(start) : int(end) + 1 if end else None]

        async def body():
            return data

        status = 404 if data is None else 200
        return types.SimpleNamespace(status=status, ok=data is not None, bytes=body)

    http = types.ModuleType("pyodide.http")
    http.pyfetch = pyfetch
    monkeypatch.setitem(sys.modules, "pyodide", types.ModuleType("pyodide"))
    monkeypatch.setitem(sys.modules, "pyodide.http", http)
    monkeypatch.setitem(sys.modules, "sclab._fetchstore", None)  # restored after
    del sys.modules["sclab._fetchstore"]
    from sclab._fetchstore import FetchStore

    group = zarr.open_group(FetchStore(base + "/"), mode="r")
    assert_same(adata, ad.read_zarr(group))
    assert requested and all(u.startswith(base + "/") for u in requested)
    assert not any("//" in u.removeprefix("https://") for u in requested)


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


def without_lineage(adata: ad.AnnData) -> ad.AnnData:
    """``adata`` without its lineage record: each read of a file mints its own id."""
    adata.uns.get("sclab", {}).pop("lineage", None)
    return adata


def assert_identical(a: ad.AnnData, b: ad.AnnData) -> None:
    from anndata.tests.helpers import assert_equal

    assert_equal(without_lineage(a), without_lineage(b))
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
    without_lineage(eager)
    # layers listed in the store's order
    assert_equal(without_lineage(read_adata(path)), eager)
    lazy = read_adata(path, lazy=True)
    load_x(lazy)
    assert_equal(without_lineage(lazy), eager)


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


def test_lazy_is_for_zarr_and_h5ad_only(tmp_path):
    from sclab.io import load_x

    adata = make_adata()
    with pytest.raises(ValueError, match="lazy"):
        read_adata(tmp_path / "x.h5", lazy=True)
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
