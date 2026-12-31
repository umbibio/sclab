"""read_adata(path.h5ad, lazy=True) and load_x: as for a .zarr store, the
file is kept open read-only until load_x. No zarr needed (old envs too)."""

import json

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata.tests.helpers import assert_equal

from sclab import _io
from sclab._estimate import estimate
from sclab._io import _lazy_store, read_adata
from sclab.io import load_x
from sclab.session import Session


def make_adata() -> ad.AnnData:
    rng = np.random.default_rng(0)
    X = sp.random(
        80, 20, density=0.2, format="csr", dtype=np.float32, random_state=rng
    )
    X.data = np.ceil(X.data * 10)
    adata = ad.AnnData(
        X,
        obs=pd.DataFrame(
            {"group": pd.Categorical(rng.choice(list("abc"), 80))},
            index=[f"c{i}" for i in range(80)],
        ),
        var=pd.DataFrame(
            {"gene_ids": [f"ENSG{i}" for i in range(20)]},
            index=[f"G{i}" for i in range(20)],
        ),
    )
    adata.obsm["X_umap"] = rng.normal(size=(80, 2)).astype(np.float32)
    adata.layers["counts"] = adata.X.copy()
    adata.layers["dense"] = adata.X.toarray() * 2
    adata.raw = adata
    adata.uns["params"] = {"a": 1}
    return adata


def is_open(path) -> bool:
    """Whether this process still holds ``path`` open (HDF5 then refuses r+)."""
    try:
        h5py.File(path, "r+").close()
    except OSError:
        return True
    return False


def layer_names(adata) -> list[str]:  # anndata >= 0.13 lists X as layers[None]
    return [k for k in adata.layers if k is not None]


class Cancelled(Exception):
    pass


@pytest.mark.parametrize("compression", [None, "gzip"])
def test_lazy_h5ad_then_load_x_equals_eager(tmp_path, monkeypatch, compression):
    monkeypatch.setattr(_io, "_PIECE_BYTES", 1024)  # several pieces
    path = tmp_path / "x.h5ad"
    make_adata().write_h5ad(path, compression=compression)
    eager = read_adata(path)
    assert not is_open(path)

    lazy = read_adata(path, lazy=True)
    assert lazy.X is None and list(lazy.layers) == []
    pd.testing.assert_frame_equal(lazy.obs, eager.obs)
    pd.testing.assert_frame_equal(lazy.var, eager.var)  # var_names promoted too
    np.testing.assert_array_equal(lazy.obsm["X_umap"], eager.obsm["X_umap"])
    assert lazy.raw is not None and lazy.uns["params"]["a"] == 1
    store = _lazy_store(lazy)
    assert isinstance(store, h5py.File) and store and is_open(path)

    def cancel(done, total):
        if done:
            raise Cancelled

    with pytest.raises(Cancelled):  # nothing changes, the file stays open
        load_x(lazy, progress=cancel)
    assert lazy.X is None and list(lazy.layers) == [] and store

    calls = []
    load_x(lazy, progress=lambda *a: calls.append(a))
    assert len(calls) > 3 and calls[-1][0] == calls[-1][1] > 0
    for a in (lazy, eager):  # each read of a file mints its own lineage id
        a.uns["sclab"].pop("lineage")
    assert_equal(lazy, eager)
    assert list(lazy.layers) == list(eager.layers)
    assert not store and not is_open(path)  # closed by load_x
    assert _lazy_store(lazy) is None
    with pytest.raises(ValueError, match="no X to load"):
        load_x(lazy)


def test_lazy_h5ad_of_an_old_layout_raises_and_closes(tmp_path):
    path = tmp_path / "old.h5ad"
    with h5py.File(path, "w") as f:  # anndata < 0.7: obs is a compound array
        f["obs"] = np.zeros(1, dtype=[("index", "S2")])
    with pytest.raises(ValueError, match="anndata >= 0.7"):
        read_adata(path, lazy=True)
    assert not is_open(path)


def _write_07(f, adata) -> None:
    """``adata`` in the layout anndata 0.7 wrote (``_io/h5ad.py``, ``zarr.py``)
    into an h5py file or zarr v2 group: no ``encoding-type`` on the root or on
    dense arrays; categoricals are codes pointing at ``__categories/<name>``."""
    h5 = isinstance(f, h5py.File)

    def put(g, name, value):
        value = np.asarray(value)
        if value.dtype.kind in "OU":
            if h5:
                value, dtype = value.astype(object), h5py.string_dtype()
                return g.create_dataset(name, data=value, dtype=dtype)
            a = g.create_array(name, shape=value.shape, dtype=str)
        elif h5:
            return g.create_dataset(name, data=value)
        else:
            a = g.create_array(name, shape=value.shape, dtype=value.dtype)
        a[...] = value
        return a

    def group(g, name, kind, **attrs):
        g = g.create_group(name)
        if kind:
            g.attrs.update({"encoding-type": kind, "encoding-version": "0.1.0"})
        g.attrs.update(attrs)
        return g

    def matrix(g, name, M):
        if not sp.issparse(M):
            return put(g, name, M)
        m = group(g, name, "csr_matrix", shape=list(M.shape))
        for part in ("data", "indices", "indptr"):
            put(m, part, getattr(M, part))

    def frame(g, name, df):
        g = group(g, name, "dataframe", _index="_index")
        g.attrs["column-order"] = list(df.columns)
        put(g, "_index", df.index.to_numpy())
        for col, s in df.items():
            if not isinstance(s.dtype, pd.CategoricalDtype):
                put(g, col, s.to_numpy())
                continue
            key = f"__categories/{col}"
            categories = put(g, key, s.cat.categories.to_numpy())
            categories.attrs["ordered"] = bool(s.cat.ordered)
            put(g, col, s.cat.codes.to_numpy()).attrs["categories"] = (
                categories.ref if h5 else key
            )

    matrix(f, "X", adata.X)
    frame(f, "obs", adata.obs)
    frame(f, "var", adata.var)
    obsm, layers = group(f, "obsm", None), group(f, "layers", None)
    for k, v in adata.obsm.items():
        put(obsm, k, v)
    for k in layer_names(adata):
        matrix(layers, k, adata.layers[k])
    raw = group(f, "raw", "raw", shape=list(adata.raw.shape))
    matrix(raw, "X", adata.raw.X)
    frame(raw, "var", adata.raw.var)
    params = group(group(f, "uns", None), "params", None)
    params.create_dataset("a", data=1) if h5 else put(params, "a", 1)


@pytest.mark.filterwarnings("ignore::anndata.OldFormatWarning")
@pytest.mark.parametrize("fmt", ["h5ad", "zarr"])
@pytest.mark.parametrize("dense", [False, True])
def test_lazy_anndata_07(tmp_path, monkeypatch, fmt, dense):
    monkeypatch.setattr(_io, "_PIECE_BYTES", 64)  # several pieces
    adata = make_adata()
    adata.obs["name"] = [f"n{i}" for i in range(80)]
    if dense:
        adata.X = adata.X.toarray()
    path = tmp_path / f"old.{fmt}"
    if fmt == "h5ad":
        with h5py.File(path, "w") as f:
            _write_07(f, adata)
        eager = ad.read_h5ad(path)
    else:
        zarr = pytest.importorskip("zarr", minversion="3")
        _write_07(zarr.open_group(path, mode="w", zarr_format=2), adata)
        eager = ad.read_zarr(path)
    assert eager.obs["group"].dtype == "category"  # the layout is read as such

    assert _io.peek_shape(path) == ((80, 20) if fmt == "h5ad" else None)
    peek = _io.peek_sclab(path)
    assert peek["shape"] == (80, 20) and peek["var"] == ["gene_ids"]
    assert peek["obs"] == [
        {"name": "group", "dtype": "category", "n_categories": 3},
        {"name": "name", "dtype": "string"},
    ]
    assert peek["x"]["kind"] == ("dense" if dense else "csr")
    assert peek["layers"] == ["counts", "dense"]

    eager = read_adata(path)
    lazy = read_adata(path, lazy=True)
    assert lazy.X is None and list(lazy.layers) == []
    nbytes = [
        m.nbytes if isinstance(m, np.ndarray)
        else m.data.nbytes + m.indices.nbytes + m.indptr.nbytes
        for m in (eager.X, eager.layers["counts"], eager.layers["dense"])
    ]
    assert Session(lazy).bytes_to_load == sum(nbytes)
    assert estimate("pca", None, lazy) == estimate("pca", None, eager)
    signatures = [
        json.loads(a.uns["sclab"]["lineage"])["content_signature"] for a in (lazy, eager)
    ]
    assert signatures[0] == signatures[1] is not None

    calls = []
    whole = read_adata(path, progress=lambda *a: calls.append(a))
    assert len(calls) > 3 and calls[-1][0] == calls[-1][1] > 0
    load_x(lazy)
    for a in (lazy, whole, eager):  # each read mints its own lineage id
        a.uns["sclab"].pop("lineage")
    assert_equal(lazy, eager)
    assert_equal(whole, eager)


def test_lazy_h5ad_url_needs_a_local_file(monkeypatch):
    def no_download(*args):
        raise AssertionError("downloaded")

    monkeypatch.setattr(_io, "_download_url", no_download)
    with pytest.raises(ValueError, match="needs a local file"):
        read_adata("https://example.org/data/x.h5ad", lazy=True)


def test_load_x_of_some_layers(tmp_path):
    path = tmp_path / "x.h5ad"
    make_adata().write_h5ad(path)
    eager = read_adata(path)

    lazy = read_adata(path, lazy=True)
    with pytest.raises(ValueError, match="nope"):
        load_x(lazy, layers=["counts", "nope"])

    calls = []
    load_x(lazy, progress=lambda *a: calls.append(a), layers=["counts"])
    assert lazy.X is None and layer_names(lazy) == ["counts"]
    assert _lazy_store(lazy) is not None  # X can still be loaded
    assert calls[-1][0] == calls[-1][1] > 0

    load_x(lazy, layers=["X"])  # X: loaded now, "dense" left out
    assert layer_names(lazy) == ["counts"] and not is_open(path)
    np.testing.assert_array_equal(lazy.X.toarray(), eager.X.toarray())
    load_x(lazy, layers=["dense"])  # not lazy: ignored
    assert layer_names(lazy) == ["counts"]

    lazy = read_adata(path, lazy=True)
    load_x(lazy, layers=["X", "dense"])
    assert layer_names(lazy) == ["dense"] and _lazy_store(lazy) is None
    np.testing.assert_array_equal(lazy.layers["dense"], eager.layers["dense"])


def test_session_load_x_of_some_layers(tmp_path):
    path = tmp_path / "x.h5ad"
    make_adata().write_h5ad(path)
    session = Session(read_adata(path, lazy=True))
    everything = session.bytes_to_load

    session.load_x(layers=["counts"])
    assert session.adata.X is None and 0 < session.bytes_to_load < everything
    session.load_x(layers=["X", "counts"])
    assert session.adata.X is not None and session.bytes_to_load is None
    assert layer_names(session.adata) == ["counts"]
    assert session.dataset.counts_layer == "counts"
    session.load_x(layers=["counts"])  # not lazy: ignored
