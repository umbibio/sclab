"""Workspace: switching datasets keeps edits safe and frees what it can."""

import threading
from importlib.metadata import version
from types import SimpleNamespace

import h5py
import pytest
from anndata import AnnData, read_h5ad
from ipywidgets import Widget
from packaging.version import Version

import sclab._sclab as sclab_module
import sclab._workspace as workspace_module
from sclab import SCLabDashboard, Workspace
from sclab._workspace import SaveDialog, _open_lazy
from sclab.dataset.processor import _history

from .test_utils import live_widget_ids, run_step, simple_loop_adata


@pytest.fixture
def files(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    paths = {}
    for name, n_obs in [("a", 300), ("b", 200)]:
        paths[name] = data / f"{name}.h5ad"
        simple_loop_adata(n_obs=n_obs, n_vars=50).write_h5ad(paths[name])
    return paths


def edit(ws: Workspace) -> str:
    """Run QC and pin a view on the active dataset; return the view id."""
    run_step(ws.dash, "QC")
    return ws.dash.plotter.views.pin("mine")["id"]


def test_history_and_views_survive_switching(files, tmp_path):
    ws = Workspace(files, workspace_dir=tmp_path / "ws")
    assert ws.active == "a"
    view_id = edit(ws)
    assert ws.is_dirty("a")

    ws.activate("b")
    a = ws.datasets["a"]
    assert a.adata is None and a.dash is None
    assert a.cache_path == tmp_path / "ws" / "a.h5ad" and a.cache_path.exists()
    assert ws.dash.ds.adata.n_obs == 200

    ws.activate("a")
    assert [e["step"] for e in ws.dash.processor.step_history] == ["load", "QC"]
    assert [v["id"] for v in ws.dash.plotter.views.views] == [view_id]
    assert not ws.is_dirty("a")  # matches its cache
    assert "cached" not in ws._label(a) and "modified" in ws._label(a)


def test_dirty_switch_without_workspace_dir_raises(files, tmp_path):
    ws = Workspace(files)
    edit(ws)
    before = set(tmp_path.rglob("*"))
    with pytest.raises(RuntimeError, match="workspace_dir"):
        ws.activate("b")
    assert set(tmp_path.rglob("*")) == before
    assert ws.active == "a" and ws.dash is not None
    assert ws.datasets["a"].adata is not None

    ws._ui(ws.activate, "b")  # the UI shows the error instead
    assert "workspace_dir" in ws.message.value
    assert ws.active == "a" and ws.selector.value == "a"


def test_in_memory_dataset_is_kept_without_workspace_dir(files):
    adata = simple_loop_adata(n_obs=100, n_vars=50)
    ws = Workspace({"mem": adata, "b": files["b"]})
    run_step(ws.dash, "QC")
    ws.activate("b")
    mem = ws.datasets["mem"]
    assert mem.adata is adata and mem.cache_path is None
    ws.activate("mem")
    assert [e["step"] for e in ws.dash.processor.step_history] == ["QC"]


def test_clean_file_dataset_is_freed_and_reread(files, monkeypatch):
    reads = []
    read_adata = workspace_module.read_adata
    monkeypatch.setattr(
        workspace_module,
        "read_adata",
        lambda p, **kw: reads.append(p) or read_adata(p, **kw),
    )
    ws = Workspace(files)
    ws.activate("b")
    assert ws.datasets["a"].adata is None
    assert "on disk" in ws._label(ws.datasets["a"])
    ws.activate("a")
    assert reads == [files["a"], files["b"], files["a"]]
    assert ws.dash.ds.adata.shape == (300, 50)


def test_failed_write_refuses_switch(files, tmp_path, monkeypatch):
    ws = Workspace(files, workspace_dir=tmp_path / "ws")
    edit(ws)
    dash = ws.dash

    def fail(self, *args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(AnnData, "write_h5ad", fail)
    with pytest.raises(OSError, match="disk full"):
        ws.activate("b")
    assert ws.active == "a" and ws.dash is dash and dash.comm is not None
    assert ws.datasets["a"].adata is not None and ws.datasets["a"].cache_path is None
    assert list((tmp_path / "ws").iterdir()) == []  # no partial file left behind


def test_switching_closes_the_dashboard_widgets(files):
    ws = Workspace(files)
    old = ws.dash
    figure, button = old.plotter.g, old.processor.steps["QC"].run_button
    ws.activate("b")
    assert old.comm is None and figure.comm is None and button.comm is None

    counts = []
    for name in ["a", "b", "a", "b"]:
        ws.activate(name)
        counts.append(len(live_widget_ids()))
    assert counts[2:] == counts[:2]

    widgets = live_widget_ids()
    ws.close()
    assert ws.comm is None and ws.datasets["b"].dash.comm is None
    assert len(live_widget_ids()) < len(widgets)


@pytest.mark.parametrize("make", ["dashboard", "workspace"])
def test_garbage_collection_closes_only_the_widget_itself(make, files, monkeypatch):
    if make == "dashboard":
        root = SCLabDashboard(simple_loop_adata(n_obs=100, n_vars=50))
    else:
        root = Workspace(files)
    figure = (root if make == "dashboard" else root.dash).plotter.g  # in use elsewhere

    def shutdown():  # the registry lookup at interpreter shutdown
        raise ImportError("sys.meta_path is None, Python is likely shutting down")

    monkeypatch.setattr(sclab_module, "_widget_registry", shutdown)
    # GC calls __del__ (also at shutdown): no error, and the widgets it holds,
    # which may be displayed elsewhere, stay open
    root.__del__()
    assert root.comm is None and figure.comm is not None
    Widget.close(figure)


def test_backed_listing_reads_shape_without_x(files, monkeypatch):
    monkeypatch.setattr(workspace_module, "_lazy_reader", lambda: None)
    opened = []
    read_h5ad = workspace_module.read_h5ad
    monkeypatch.setattr(
        workspace_module,
        "read_h5ad",
        lambda p, **kw: opened.append(read_h5ad(p, **kw)) or opened[-1],
    )
    assert _open_lazy(files["a"]) == (300, 50)
    (adata,) = opened
    assert adata.isbacked and not adata.file.is_open

    ws = Workspace(files)
    assert ws.datasets["b"].adata is None and ws.datasets["b"].shape == (200, 50)
    assert "200×50 · on disk · clean" in ws._label(ws.datasets["b"])


def test_lazy_listing_uses_read_lazy(files, monkeypatch):
    seen = []

    def fake_read_lazy(f):
        seen.append(isinstance(f, h5py.Group))
        return SimpleNamespace(shape=(300, 50))

    monkeypatch.setattr(workspace_module, "_lazy_reader", lambda: fake_read_lazy)
    monkeypatch.setattr(workspace_module, "read_h5ad", None)  # never the fallback
    assert _open_lazy(files["a"]) == (300, 50)
    assert seen == [True]


@pytest.mark.skipif(
    Version(version("anndata")) < Version("0.12"),
    reason="anndata.experimental.read_lazy needs anndata >= 0.12",
)
def test_read_lazy_shape(files):
    pytest.importorskip("xarray")
    pytest.importorskip("dask")
    assert workspace_module._lazy_reader() is not None
    assert _open_lazy(files["b"]) == (200, 50)


def test_tenx_listing_is_deferred(tmp_path):
    assert _open_lazy(tmp_path / "x.h5") is None
    assert _open_lazy(tmp_path) is None


def test_add_rename_remove(files, tmp_path):
    ws = Workspace({"a": files["a"]})
    with pytest.raises(ValueError, match="already exists"):
        ws.add("a", files["b"])
    with pytest.raises(ValueError, match="Invalid"):
        ws.add("../b", files["b"])
    ws.add("b", files["b"])
    ws.rename("a", "first")
    assert list(ws.datasets) == ["first", "b"] and ws.active == "first"
    ws.remove("first")
    assert list(ws.datasets) == ["b"] and ws.active is None and ws.dash is None
    assert ws.selector.value is None


def test_load_button_adds_a_defined_adata(files):
    extra = simple_loop_adata(n_obs=80, n_vars=50)  # noqa: F841 - listed by the loader
    ws = Workspace({"a": files["a"]})
    ws.load_button.click()
    (loader,) = ws.loader_box.children
    loader.defined_adatas.value = "extra"
    loader.continue_button.click()
    assert ws.active == "extra" and ws.dash.ds.adata.shape == (80, 50)
    assert ws.loader_box.children == () and loader.comm is None


def labels(ws: Workspace) -> list[str]:
    return [label for label, _ in ws.selector.options]


def test_label_follows_history_and_views_of_the_active_dataset(files, tmp_path):
    ws = Workspace(files, workspace_dir=tmp_path / "ws")
    assert "clean" in labels(ws)[0]
    broker = ws.dash.broker
    ws.dash.plotter.views.pin("mine")  # not a top-bar action
    assert "modified" in labels(ws)[0] and ws.active == "a"
    assert ws.selector.value == "a"
    run_step(ws.dash, "QC")
    assert "modified" in labels(ws)[0] and "clean" in labels(ws)[1]
    watcher = ws._watcher
    ws.activate("b")
    assert watcher not in broker._subscribers.get("dset_state_change", [])
    run_step(ws.dash, "QC")
    assert "modified" in labels(ws)[1]


def test_label_is_refreshed_after_a_background_step(files, tmp_path):
    from .test_background_jobs import FakeLoop

    ws = Workspace(files, workspace_dir=tmp_path / "ws")
    jobs = ws.dash.broker.jobs
    jobs.loop, jobs.beat_timeout = FakeLoop(), 0
    ws.dash.processor.steps["QC"].run_button.click()
    jobs.loop.pump(jobs)
    assert ws.dash.processor.step_history[-1]["step"] == "QC"
    assert "modified" in labels(ws)[0]


def test_rename_updates_the_dashboard_and_the_cache_file(files, tmp_path):
    ws = Workspace(files, workspace_dir=tmp_path / "ws")
    edit(ws)
    ws.activate("b")  # a is written to its cache
    old = ws.datasets["a"].cache_path
    ws.rename("a", "first")
    assert not old.exists() and ws.datasets["first"].cache_path == old.with_name(
        "first.h5ad"
    )
    assert ws.datasets["first"].cache_path.exists()
    ws.activate("first")
    assert [e["step"] for e in ws.dash.processor.step_history] == ["load", "QC"]
    ws.rename("first", "second")
    assert ws.dash.name == ws.dash.dataset.name == "second"
    assert ws.datasets["second"].cache_path.name == "second.h5ad"
    assert "second" in labels(ws)[0]


def test_rename_refuses_an_existing_cache_file(files, tmp_path):
    ws = Workspace(files, workspace_dir=tmp_path / "ws")
    edit(ws)
    ws.activate("b")
    (tmp_path / "ws" / "taken.h5ad").write_bytes(b"x")
    with pytest.raises(FileExistsError):
        ws.rename("a", "taken")
    assert list(ws.datasets) == ["a", "b"]
    assert ws.datasets["a"].cache_path.name == "a.h5ad"
    assert ws.datasets["a"].cache_path.exists()


def test_unload_file_dataset_then_reactivate_from_the_selector(files, tmp_path):
    ws = Workspace(files, workspace_dir=tmp_path / "ws")
    edit(ws)
    dash = ws.dash
    ws.unload_button.click()
    assert ws.active is None and ws.dash is None and ws.body.children == ()
    assert ws.selector.value is None and "a" in ws.datasets
    assert ws.datasets["a"].adata is None and ws.datasets["a"].cache_path.exists()
    assert dash.comm is None
    assert ws.unload_button.disabled and ws.remove_button.disabled
    ws.selector.value = "a"  # the same dataset again: must fire a change
    assert ws.active == "a" and ws.body.children == (ws.dash,)
    assert [e["step"] for e in ws.dash.processor.step_history][-1] == "QC"
    assert not ws.unload_button.disabled


def test_unload_in_memory_dataset_keeps_adata(files):
    adata = simple_loop_adata(n_obs=100, n_vars=50)
    ws = Workspace({"mem": adata})
    run_step(ws.dash, "QC")
    ws.unload()
    assert ws.active is None and ws.datasets["mem"].adata is adata
    ws.selector.value = "mem"
    assert ws.active == "mem"
    assert [e["step"] for e in ws.dash.processor.step_history] == ["QC"]


def test_unload_refuses_while_a_job_is_running(files, tmp_path):
    from .test_background_jobs import FakeLoop

    ws = Workspace(files, workspace_dir=tmp_path / "ws")
    jobs = ws.dash.broker.jobs
    jobs.loop, jobs.beat_timeout = FakeLoop(), 0
    release = threading.Event()

    def slow():
        yield lambda: release.wait(10)

    jobs.start(slow(), "slow")
    assert jobs.busy
    ws.unload_button.click()
    assert "is running" in ws.message.value
    assert ws.active == "a" and ws.selector.value == "a"
    assert not ws.unload_button.disabled
    release.set()
    jobs.loop.pump(jobs)
    ws.unload()
    assert ws.active is None


def test_unload_with_unsaved_edits_and_no_workspace_dir_refuses(files):
    ws = Workspace(files)
    edit(ws)
    ws.unload_button.click()
    assert "workspace_dir" in ws.message.value
    assert ws.active == "a" and ws.dash is not None
    assert ws.datasets["a"].adata is not None


def test_unload_button_disabled_when_nothing_is_active(files):
    ws = Workspace()
    buttons = (ws.unload_button, ws.rename_button, ws.remove_button, ws.save_button)
    assert all(b.disabled for b in buttons)
    ws.add("a", files["a"])  # added, not activated
    assert all(b.disabled for b in buttons)
    ws.activate("a")
    assert not any(b.disabled for b in buttons)
    ws.remove("a")
    assert all(b.disabled for b in buttons)


def test_save_default_path_in_workspace_dir(files, tmp_path):
    ws = Workspace(files, workspace_dir=tmp_path / "ws")
    view_id = edit(ws)
    path = ws.save()
    assert path == tmp_path / "ws" / "a.h5ad" and path.exists()
    assert "Saved to" in ws.message.value
    assert not ws.is_dirty("a")
    assert ws.datasets["a"].cache_path == path
    assert ws.datasets["a"].source == files["a"]  # untouched
    assert [e["step"] for e in ws.history("a")] == ["load", "QC"]
    assert not [f for f in path.parent.iterdir() if f.name.startswith(".")]  # no temp
    ws.activate("b")  # clean: read back, not rewritten
    stamp = path.stat().st_mtime_ns
    ws.activate("a")
    assert path.stat().st_mtime_ns == stamp
    assert [e["step"] for e in ws.dash.processor.step_history] == ["load", "QC"]
    assert [v["id"] for v in ws.dash.plotter.views.views] == [view_id]


def test_label_reads_saved_after_save_and_modified_after_new_edits(files, tmp_path):
    ws = Workspace(files, workspace_dir=tmp_path / "ws")
    a = ws.datasets["a"]
    assert "clean" in ws._label(a)
    run_step(ws.dash, "QC")
    assert "modified" in ws._label(a)
    ws.save()
    assert "saved" in ws._label(a) and "saved" in ws.selector.options[0][0]
    ws.activate("b")  # clean since the save: still "saved", read back from it
    assert "saved" in ws._label(a)
    ws.activate("a")
    ws.dash.plotter.views.pin("v2")
    assert "modified" in ws._label(a)
    ws.activate("b")  # edits written to the workspace cache copy
    assert "modified" in ws._label(a) and not a.saved


def test_save_default_path_is_cwd_without_workspace_dir(files, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ws = Workspace(files)
    assert ws.save() == tmp_path / "a.h5ad"
    assert (tmp_path / "a.h5ad").exists()


def test_save_custom_path_then_unload_reads_it_back(files, tmp_path):
    ws = Workspace(files)  # no workspace_dir: the saved file carries the edits
    edit(ws)
    out = tmp_path / "out" / "mine.h5ad"
    assert ws.save(path=out) == out and out.exists()
    assert not ws.is_dirty("a")
    ws.unload()  # was refused before saving: unsaved edits
    assert ws.datasets["a"].adata is None
    ws.selector.value = "a"
    assert [e["step"] for e in ws.dash.processor.step_history] == ["load", "QC"]
    ws.rename("a", "z")  # the user's file is not renamed along
    assert out.exists() and ws.datasets["z"].cache_path == out


def test_save_refuses_existing_unless_overwrite(files, tmp_path):
    ws = Workspace(files)
    out = tmp_path / "x.h5ad"
    out.write_bytes(b"old")
    ws._ui(ws.save, None, out)
    assert "exists" in ws.message.value and out.read_bytes() == b"old"
    ws._ui(ws.save, None, out, True)
    assert "Saved to" in ws.message.value
    with h5py.File(out, "r") as f:
        assert "uns" in f


def test_save_never_overwrites_a_source_file(files):
    ws = Workspace(files)
    before = files["a"].read_bytes()
    with pytest.raises(FileExistsError, match="source"):
        ws.save(path=files["a"], overwrite=True)
    with pytest.raises(FileExistsError, match="source"):  # another dataset's too
        ws.save(path=files["b"].parent / ".." / "data" / "b.h5ad", overwrite=True)
    assert files["a"].read_bytes() == before
    assert ws.datasets["a"].cache_path is None


def test_save_requires_h5ad_suffix(files, tmp_path):
    ws = Workspace(files)
    with pytest.raises(ValueError, match=".h5ad"):
        ws.save(path=tmp_path / "x.txt")


def test_save_refuses_while_a_job_is_running(files, tmp_path):
    from .test_background_jobs import FakeLoop

    ws = Workspace(files, workspace_dir=tmp_path / "ws")
    jobs = ws.dash.broker.jobs
    jobs.loop, jobs.beat_timeout = FakeLoop(), 0
    release = threading.Event()

    def slow():
        yield lambda: release.wait(10)

    jobs.start(slow(), "slow")
    ws._ui(ws.save)
    assert "is running" in ws.message.value
    assert not (tmp_path / "ws").exists()
    release.set()
    jobs.loop.pump(jobs)
    assert ws.save().exists()


def test_save_in_memory_dataset(tmp_path):
    adata = simple_loop_adata(n_obs=100, n_vars=50)
    ws = Workspace({"mem": adata}, workspace_dir=tmp_path / "ws")
    run_step(ws.dash, "QC")
    assert ws.is_dirty("mem")
    path = ws.save()
    assert path == tmp_path / "ws" / "mem.h5ad"
    mem = ws.datasets["mem"]
    assert not ws.is_dirty("mem") and mem.adata is adata and mem.cache_path is None
    ws.unload()
    assert ws.datasets["mem"].adata is adata  # still kept: the caller holds it
    assert [e["step"] for e in ws.history("mem")] == ["QC"]
    assert [e["step"] for e in _history.loads_uns(read_h5ad(path))] == ["QC"]


def test_save_panel_saves_and_closes_on_success(files, tmp_path):
    ws = Workspace(files)
    ws.save_button.click()
    (panel,) = ws.loader_box.children
    out = tmp_path / "p.h5ad"
    out.write_bytes(b"old")
    panel.path.value = str(out)
    panel.save_button.click()  # exists: error shown, panel kept
    assert "exists" in ws.message.value and ws.loader_box.children == (panel,)
    panel.overwrite.value = True
    panel.save_button.click()
    assert "Saved to" in ws.message.value and ws.loader_box.children == ()
    assert out.stat().st_size > 3


def x_compression(path):
    with h5py.File(path, "r") as f:
        x = f["X"]
        return (x["data"] if isinstance(x, h5py.Group) else x).compression


def test_save_panel_layout_path_flexes_and_checkboxes_adjacent():
    panel = SaveDialog("/x/a.h5ad", lambda *a: None)
    assert panel.path.layout.flex == "1 1 auto" and panel.path.layout.width is None
    row = panel.children[-1].children
    assert row.index(panel.compress) == row.index(panel.overwrite) + 1


def test_save_in_wasm_offers_a_download(files, tmp_path, monkeypatch):
    monkeypatch.setattr(workspace_module._compat, "IS_WASM", True)
    ws = Workspace(files, workspace_dir=tmp_path / "ws")
    sent = []
    monkeypatch.setattr(ws.download, "save", lambda *a: sent.append(a))
    ws.save_button.click()
    (panel,) = ws.loader_box.children  # no path or overwrite, only compression
    assert panel.compress.value is False
    panel.save_button.click()
    ((data, filename, mime),) = sent
    assert filename == "a.h5ad" and data[:8] == b"\x89HDF\r\n\x1a\n"
    assert "Downloading" in ws.message.value
    assert not (tmp_path / "ws").exists() and ws.datasets["a"].cache_path is None
    assert ws.loader_box.children == ()
    panel.compress.value = True  # honoured: through the panel and the API
    ws.save(compression="gzip")
    assert len(sent[1][0]) < len(data)


def test_save_gzip_reads_back_identically(files, tmp_path):
    ws = Workspace(files)
    plain = ws.save(path=tmp_path / "plain.h5ad")
    gz = ws.save(path=tmp_path / "gz.h5ad", compression="gzip")
    assert x_compression(plain) is None and x_compression(gz) == "gzip"
    a, b = read_h5ad(plain), read_h5ad(gz)
    assert abs(a.X - b.X).sum() == 0
    assert a.obs.equals(b.obs) and a.var.equals(b.var)


def test_save_rejects_other_compression(files, tmp_path):
    ws = Workspace(files)
    for bad in ("lzf", "zstd", "", True):
        with pytest.raises(ValueError, match="gzip"):
            ws.save(path=tmp_path / "x.h5ad", compression=bad)
    assert not (tmp_path / "x.h5ad").exists()


def test_save_panel_compress_is_off_by_default(files, tmp_path):
    ws = Workspace(files)
    out = tmp_path / "p.h5ad"
    ws.save_button.click()
    (panel,) = ws.loader_box.children
    assert panel.compress.value is False
    panel.path.value = str(out)
    panel.save_button.click()
    assert x_compression(out) is None
    ws.save_button.click()
    (panel,) = ws.loader_box.children
    panel.path.value = str(out)
    panel.overwrite.value = panel.compress.value = True
    panel.save_button.click()
    assert x_compression(out) == "gzip"


def test_workspace_code_unchanged_by_save(files, tmp_path):
    ws = Workspace(files, workspace_dir=tmp_path / "ws")
    edit(ws)
    before = workspace_module.workspace_to_code(ws, "a")
    ws.save(path=tmp_path / "s.h5ad")
    assert workspace_module.workspace_to_code(ws, "a") == before
    ws.unload()  # no dashboard: no step code, but the history is read from the file
    assert [e["step"] for e in ws.history("a")] == ["load", "QC"]
