"""sclab.tools.cluster.leiden: native port vs scanpy.tl.leiden(flavor="igraph")."""

import random
from importlib.metadata import version

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from packaging.version import Version

from sclab import _compat

from sclab._citations import CITATIONS_KEY, UNS_KEY
from sclab.preprocess import neighbors
from sclab.tools.cluster import _leiden as leiden_mod
from sclab.tools.cluster import leiden


def make_graph(n_obs=600, seed=0) -> AnnData:
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 3, (8, 12))
    x = centers[rng.integers(0, 8, n_obs)] + rng.normal(size=(n_obs, 12))
    adata = AnnData(np.zeros((n_obs, 1), dtype=np.float32))
    adata.obsm["X_pca"] = x.astype(np.float32)
    neighbors(adata, backend="native")
    return adata


def test_native_labels():
    adata = make_graph()
    state = random.getstate()
    leiden(adata, backend="native")
    assert random.getstate() == state  # igraph's generator is restored
    labels = adata.obs["leiden"]
    assert isinstance(labels.dtype, pd.CategoricalDtype)
    n = len(labels.cat.categories)
    assert list(labels.cat.categories) == [str(i) for i in range(n)] and n > 1
    params = adata.uns["leiden"]["params"]
    assert params == dict(resolution=1.0, random_state=0, n_iterations=2)
    assert 0 < adata.uns["leiden"]["modularity"] < 1
    assert {"leiden", "igraph"} <= set(adata.uns[UNS_KEY][CITATIONS_KEY])

    again = make_graph()
    leiden(again, backend="native")
    assert again.obs["leiden"].equals(labels)  # seeded


@pytest.mark.parametrize("resolution, seed", [(1.0, 0), (0.3, 1), (3.0, 42)])
def test_native_matches_scanpy(resolution, seed):
    sc = pytest.importorskip("scanpy")
    if Version(version("scanpy")) < Version("1.12"):  # no "modularity" in uns
        pytest.skip("parity is with scanpy >= 1.12")
    a = make_graph(n_obs=1500)
    b = a.copy()
    sc.tl.leiden(
        a,
        resolution=resolution,
        flavor="igraph",
        n_iterations=2,
        directed=False,
        random_state=seed,
    )
    leiden(b, resolution, random_state=seed, backend="native")
    pd.testing.assert_series_equal(a.obs["leiden"], b.obs["leiden"])
    assert a.uns["leiden"]["params"] == b.uns["leiden"]["params"]
    assert a.uns["leiden"]["modularity"] == b.uns["leiden"]["modularity"]


def test_needs_a_graph():
    adata = AnnData(np.zeros((10, 1), dtype=np.float32))
    with pytest.raises(ValueError, match="neighbor"):
        leiden(adata, backend="native")


class SpyExecutor:
    """A spawn executor that keeps the futures of what it ran."""

    def __init__(self):
        self.executor = leiden_mod._spawn_executor()
        self.futures = []

    def submit(self, *args):
        self.futures.append(self.executor.submit(*args))
        return self.futures[-1]

    def shutdown(self, **kwargs):
        self.executor.shutdown(**kwargs)

    def ran(self) -> bool:
        return bool(self.futures) and all(f.exception() is None for f in self.futures)


@pytest.mark.parametrize("backend", ["native", "scanpy"])
def test_in_subprocess_matches_inline(backend, monkeypatch):
    if backend == "scanpy":
        pytest.importorskip("scanpy")
    a = make_graph(n_obs=1500)
    b = a.copy()
    kwargs = dict(resolution=0.5, random_state=3, key_added="cl", backend=backend)
    leiden(a, **kwargs)
    spy = SpyExecutor()
    monkeypatch.setattr(leiden_mod, "_spawn_executor", lambda: spy)
    monkeypatch.setattr(leiden_mod, "SUBPROCESS_ABOVE_N_CELLS", 0)
    leiden_mod.leiden_in_subprocess(leiden, b, **kwargs)
    assert spy.ran()
    pd.testing.assert_series_equal(a.obs["cl"], b.obs["cl"])
    assert a.uns["cl"] == b.uns["cl"]
    assert a.uns[UNS_KEY] == b.uns[UNS_KEY]  # citations


def test_small_graphs_run_inline(monkeypatch):
    a = make_graph()
    b = a.copy()
    leiden(a, backend="native")
    spy = SpyExecutor()
    monkeypatch.setattr(leiden_mod, "_spawn_executor", lambda: spy)
    monkeypatch.setattr(leiden_mod, "SUBPROCESS_ABOVE_N_CELLS", a.n_obs)
    leiden_mod.leiden_in_subprocess(leiden, b, backend="native")
    monkeypatch.setattr(leiden_mod, "SUBPROCESS_ABOVE_N_CELLS", None)  # never
    c = a.copy()
    leiden_mod.leiden_in_subprocess(leiden, c, backend="native")
    spy.shutdown()
    assert not spy.futures
    pd.testing.assert_series_equal(a.obs["leiden"], b.obs["leiden"])
    pd.testing.assert_series_equal(a.obs["leiden"], c.obs["leiden"])


def test_in_subprocess_falls_back_inline(monkeypatch):
    a = make_graph()
    b = a.copy()
    leiden(a, backend="native")
    monkeypatch.setattr(leiden_mod, "SUBPROCESS_ABOVE_N_CELLS", 0)
    monkeypatch.setattr(_compat, "IS_WASM", True)
    leiden_mod.leiden_in_subprocess(leiden, b, backend="native")
    pd.testing.assert_series_equal(a.obs["leiden"], b.obs["leiden"])
    no_graph = AnnData(np.zeros((10, 1)))
    with pytest.raises(ValueError, match="neighbor"):  # inline: fn's own error
        leiden_mod.leiden_in_subprocess(leiden, no_graph, backend="native")


def test_scanpy_leiden_in_subprocess(monkeypatch):
    sc = pytest.importorskip("scanpy")
    a = make_graph(n_obs=1500)
    b = a.copy()
    kwargs = dict(resolution=2.0, flavor="igraph", n_iterations=2, random_state=1)
    sc.tl.leiden(a, **kwargs)
    inline = sc.tl.leiden
    spy = SpyExecutor()
    monkeypatch.setattr(leiden_mod, "_spawn_executor", lambda: spy)
    monkeypatch.setattr(leiden_mod, "SUBPROCESS_ABOVE_N_CELLS", 0)
    with leiden_mod.scanpy_leiden_in_subprocess():
        sc.tl.leiden(b, **kwargs)
    assert sc.tl.leiden is inline and spy.ran()
    pd.testing.assert_series_equal(a.obs["leiden"], b.obs["leiden"])
    assert a.uns["leiden"] == b.uns["leiden"]
