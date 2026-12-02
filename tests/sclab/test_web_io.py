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

from sclab._io import gene_values, read_adata, write_web_zarr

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
