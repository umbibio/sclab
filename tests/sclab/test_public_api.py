"""The public names over private internals clients used (api-status.md):
each gives what the private one gives, as plain JSON-able data (except
``zarr_store`` and ``selection_mask``, which return objects)."""

import json
import subprocess
import sys
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import pytest

import sclab
from sclab import _compat, _io, _readers, resources
from sclab._estimate import _n_hvg
from sclab._methods_registry import LazyStep, get_sclab_methods, methods_registry
from sclab.dataset.processor import _column_edit, _history
from sclab.dataset.processor._selection_code import _mask_lines, selection_mask
from sclab.session import Session


def counts_adata(n_obs=40, n_vars=30):
    X = np.random.default_rng(0).poisson(2, (n_obs, n_vars)).astype(np.float32)
    adata = anndata.AnnData(X)
    adata.obs["grp"] = pd.Categorical(np.where(np.arange(n_obs) % 2, "a", "b"))
    adata.obs["n"] = np.arange(n_obs, dtype=float)
    return adata


def test_features_exposes_every_feature_field():
    got = sclab.features()
    json.dumps(got)
    assert [f["name"] for f in got] == list(_compat.FEATURES)
    for f in got:
        feature = _compat.FEATURES[f["name"]]
        assert {k: v for k, v in f.items() if k not in ("name", "installed")} == {
            k: list(v) if isinstance(v, tuple) else v
            for k, v in feature._asdict().items()
        }
        assert f["installed"] is (not _compat._missing_modules(f["name"]))
    rows = sclab.optional_dependencies(print_table=False)
    assert rows["available"].tolist() == [f["installed"] for f in got]


def test_features_imports_nothing():
    code = (
        "import sys, sclab; before = set(sys.modules); sclab.features(); "
        "new = set(sys.modules) - before; "
        "assert not new, new"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_warm_imports_reports_and_never_raises(monkeypatch):
    monkeypatch.setitem(
        _compat.FEATURES,
        "fake",
        _compat.Feature("x", ("json", "no_such_module_xyz", "json"), None, ()),
    )
    got = sclab.warm_imports(["fake", "nope"])
    json.dumps(got)
    assert got[0] == {"module": "json", "ok": True}
    assert got[1]["module"] == "no_such_module_xyz" and not got[1]["ok"]
    assert got[1]["error"].startswith("ModuleNotFoundError")
    assert got[2] == {"module": "nope", "ok": False, "error": "unknown feature 'nope'"}
    assert len(got) == 3  # json once
    assert sclab.warm_imports("fake") == got[:2]  # one name


def test_list_steps_equals_the_registry_plus_reserved():
    got = sclab.methods.list_steps()
    json.dumps(got)
    registered = [m for ms in get_sclab_methods(load=False).values() for m in ms]
    steps = [s for s in got if not s["reserved"]]
    assert [s["name"] for s in steps] == [m.name for m in registered]
    assert [s["description"] for s in steps] == [m.description for m in registered]
    qc = next(s for s in steps if s["name"] == "qc")
    assert qc == {
        "name": "qc",
        "description": "QC",
        "label": "QC",
        "short_label": None,
        "category": "pipeline",
        "order": 10,
        "pipeline": True,
        "hidden": False,
        "plugin": "sclab",
        "reserved": False,
        "loaded": True,
    }
    reserved = [s["name"] for s in got if s["reserved"]]
    reserved_names = ["filter_rows", "apply_label", *_column_edit.EDITS]
    assert reserved == [*reserved_names, "drop_embeddings"]
    names = {st["name"] for st in Session(counts_adata()).steps()}
    assert names <= {s["name"] for s in got}


def test_list_steps_keeps_lazy_steps_unloaded():
    lazy = LazyStep(
        "sclab.examples.processor_steps:QC",  # any importable class
        name="lazy_plug",
        description="Lazy Plug",
        title="Lazy plug",
    )
    lazy.category, lazy.order = "Plug", 3
    methods_registry["Plug"] = [lazy]
    try:
        (got,) = [s for s in sclab.methods.list_steps() if s["name"] == "lazy_plug"]
        assert got["loaded"] is False and lazy._cls is None
        assert got["label"] == "Lazy plug" and got["category"] == "Plug"
        assert got["order"] == 3 and got["plugin"] == "sclab"
        json.dumps(got)
    finally:
        del methods_registry["Plug"]


def test_registered_steps_equals_the_private_registry():
    from sclab.methods import LazyStep as PublicLazyStep
    from sclab.methods import registered_steps

    assert PublicLazyStep is LazyStep
    lazy = LazyStep(
        "sclab.examples.processor_steps:QC",
        name="lazy_plug",
        description="Lazy Plug",
        title="Lazy plug",
    )
    lazy.category, lazy.order = "Plug", 3
    methods_registry["Plug"] = [lazy]
    try:
        got = registered_steps()  # load=False is the default
        assert got == get_sclab_methods(load=False)
        assert got["Plug"] == [lazy] and lazy._cls is None
        for steps in got.values():
            assert [s.order for s in steps] == sorted(s.order for s in steps)
        assert registered_steps(load=True)["Plug"] == [lazy.load()]
    finally:
        del methods_registry["Plug"]


def test_warm_imports_core_covers_building_a_session():
    code = """
import sys, anndata, numpy as np, sclab
assert "sclab.dataset.processor._core" not in sys.modules
got = sclab.warm_imports("core")
assert [r["module"] for r in got] == list(sclab._compat.CORE_MODULES), got
assert all(r["ok"] for r in got), got
assert "sclab.dataset.processor._core" in sys.modules
before = set(sys.modules)
sclab.session.Session(anndata.AnnData(np.ones((4, 3), dtype=np.float32)))
new = {m for m in set(sys.modules) - before if m.startswith("sclab")}
assert not new, new
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_warm_imports_none_is_core_then_every_feature(monkeypatch):
    feature = _compat.Feature("x", ("json",), None, ())
    monkeypatch.setattr(_compat, "FEATURES", {"fake": feature})
    got = sclab.warm_imports()
    assert [r["module"] for r in got] == [*_compat.CORE_MODULES, "json"]
    assert sclab.warm_imports(["core", "fake"]) == got


def test_zarr_store_and_peek_shape(tmp_path):
    path = tmp_path / "a.h5ad"
    counts_adata().write_h5ad(path)
    assert sclab.io.peek_shape is _io.peek_shape
    assert sclab.io.peek_shape(path) == (40, 30)
    eager = sclab.io.read_adata(path)
    assert sclab.io.zarr_store(eager) is None is _io._lazy_store(eager)
    lazy = sclab.io.read_adata(path, lazy=True)
    store = sclab.io.zarr_store(lazy)
    assert store is not None and store is _io._lazy_store(lazy)
    sclab.io.load_x(lazy)
    assert sclab.io.zarr_store(lazy) is None


def test_readers_lists_own_and_registered():
    def read_foo(path):
        raise NotImplementedError

    sclab.io.register_reader((".foo", ".foo.gz"), read_foo, label="Foo")
    try:
        got = sclab.io.readers()
        json.dumps(got)
        assert [r["suffix"] for r in got] == list(_readers.adata_suffixes())
        h5 = {"suffix": ".h5", "label": "10x Genomics HDF5", "plugin": "sclab"}
        assert got[0] == h5
        assert got[-1] == {"suffix": ".foo.gz", "label": "Foo", "plugin": "tests"}
        assert _readers.reader_for("x.foo.gz", "adata").label == "Foo"
        tables = sclab.io.readers("table")
        assert [r["suffix"] for r in tables] == list(_readers.table_suffixes())
        assert {r["plugin"] for r in tables} == {"sclab"}
        with pytest.raises(ValueError, match="kind"):
            sclab.io.readers("image")
    finally:
        sclab.io.unregister_reader((".foo", ".foo.gz"))


def test_estimate_n_hvg_equals_private():
    for params in (
        {},
        {"n_top_genes": 500},
        {"hvg_methods": ["seurat"]},
        {"hvg_methods": "seurat", "n_top_genes": 100},
        {"hvg_combine": "intersection"},
    ):
        got = sclab.estimate_n_hvg(params, 3000)
        assert got == _n_hvg(params, 3000)
        json.dumps(got)
    assert sclab.estimate_n_hvg({}, 1000)[0] == 1000


def test_session_selection_mask_and_mask_lines():
    adata = counts_adata()
    s = Session(adata)
    filters = {"n": {"ge": 10}, "grp": {"isin": ["a"]}}
    sid = s.store_selection(np.arange(adata.n_obs) < 30)
    got = s.selection_mask(filters, mask=sid)
    assert np.array_equal(got, selection_mask(s.adata, filters, None, sid))
    assert got.sum() == s.selection_count(filters, mask=sid)["selected"]
    assert s.selection_mask().all()
    params = {"filters": filters, "mask": sid}
    lines = s.mask_lines(params)
    assert lines == _mask_lines(params)
    json.dumps(lines)


def test_history_hash():
    s = Session(counts_adata())
    assert s.history_hash() == sclab.history_hash([]) == _history.history_hash([])
    s.run("QC", {})
    h = s.history_hash()
    json.dumps(h)
    assert h == sclab.history_hash(s.history()) == s.processor.step_history_hash
    assert h != sclab.history_hash([])


def test_match_metadata_is_public():
    from sclab.preprocess._add_metadata import match_metadata

    assert sclab.preprocess.match_metadata is match_metadata
    assert "match_metadata" in sclab.preprocess.__all__


def test_resources_path_and_is_cached(tmp_path, monkeypatch):
    monkeypatch.setenv("SCLAB_CACHE_DIR", str(tmp_path / "cache"))
    resources.register("pub_x", "https://example.org/x.csv", "a" * 64)
    try:
        path = resources.path("pub_x")
        json.dumps(path)
        assert path == str(resources._path(resources._registry["pub_x"]))
        assert "name_of" in resources.__all__
        assert resources.name_of(path) == "pub_x"
        assert resources.name_of(tmp_path / "other.csv") is None
        assert resources.name_of(None) is None
        assert not resources.is_cached("pub_x")
        Path(path).parent.mkdir(parents=True)
        Path(path).write_text("x")
        assert resources.is_cached("pub_x") and resources.get("pub_x") == Path(path)
        assert resources.path("nope") is None and resources.is_cached("nope") is False
    finally:
        resources.unregister("pub_x")


def test_public_names_stay_light():
    """``import sclab`` and the registries stay as light as before."""
    src = Path(__file__).resolve().parents[2] / "src"
    code = (
        f"import sys; sys.path.insert(0, {str(src)!r}); "
        "import sclab, sclab.io, sclab.resources; "
        "sclab.features(); sclab.io.readers(); sclab.resources.is_cached('x'); "
        "heavy = ['anndata', 'pandas', 'scanpy', 'matplotlib']; "
        "loaded = [m for m in heavy if m in sys.modules]; assert not loaded, loaded"
    )
    subprocess.run([sys.executable, "-I", "-c", code], check=True)
