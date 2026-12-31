"""read_adata(path.h5ad, lazy=True) and load_x: as for a .zarr store, the
file is kept open read-only until load_x. No zarr needed (old envs too)."""

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata.tests.helpers import assert_equal

from sclab import _io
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
    make_adata().write_h5ad(path)
    with h5py.File(path, "r+") as f:  # anndata < 0.8 wrote no encoding-type
        del f.attrs["encoding-type"]
    with pytest.raises(ValueError, match="anndata >= 0.8"):
        read_adata(path, lazy=True)
    assert not is_open(path)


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
