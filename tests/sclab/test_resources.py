"""sclab.resources: plugin files downloaded once into the cache, offered by
File params of their kind, recorded in the History and cited."""

import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

import sclab.methods  # noqa: F401 - the built-in steps, before the fixture saves them
from sclab import _io, resources
from sclab._methods_registry import methods_registry, register_step
from sclab.dataset.processor import schema
from sclab.dataset.processor.step import ProcessorStepBase
from sclab.session import Session

from .dataset.test_codegen import make_adata

URL = "https://example.org/data/meta.csv"
STEP = "Plug Resource Table"


class PlugTable(ProcessorStepBase):
    name = "plug_resource_table"
    description = STEP
    params = [schema.File("path", "Table", (".csv",), kind="plug_table")]

    def function(self, path: str):
        from sclab.preprocess import add_metadata

        add_metadata(
            self.parent.dataset.adata, path, on="grp", key="grp", columns=["v"]
        )


@pytest.fixture
def served(tmp_path, monkeypatch):
    """A file 'at' URL: download is mocked to copy it (no network)."""
    source = tmp_path / "served.csv"
    pd.DataFrame({"grp": list("ABC"), "v": [1, 2, 3]}).to_csv(source, index=False)
    calls = []

    def fake_download(url, dest_dir, progress=None, suffixes=None):
        calls.append(url)
        assert suffixes == (".csv",)
        path = Path(dest_dir) / Path(url).name
        shutil.copy(source, path)
        return path

    monkeypatch.setattr(_io, "download", fake_download)
    monkeypatch.setenv("SCLAB_CACHE_DIR", str(tmp_path / "cache"))
    saved = dict(resources._registry)
    steps = {k: list(v) for k, v in methods_registry.items()}
    yield source, calls
    resources._registry.clear()
    resources._registry.update(saved)
    methods_registry.clear()
    methods_registry.update(steps)


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_get_downloads_once_and_checks_sha(served, tmp_path):
    source, calls = served
    resources.register("meta", URL, sha(source), kind="plug_table", license="CC0")
    (info,) = resources.available("plug_table")
    assert info["plugin"] == "tests" and info["filename"] == "meta.csv"
    path = resources.get("meta")
    assert path == tmp_path / "cache" / "resources" / sha(source) / "meta.csv"
    assert path.read_bytes() == source.read_bytes()
    assert resources.get("meta") == path and calls == [URL]  # the cache is reused
    assert resources.name_of(path) == "meta" and resources.name_of(source) is None

    resources.register("bad", URL, "0" * 64, filename="bad.csv")
    with pytest.raises(ValueError, match="sha256"):
        resources.get("bad")
    assert not list((tmp_path / "cache" / "resources" / ("0" * 64)).iterdir())
    with pytest.raises(KeyError):
        resources.get("nope")


def test_register_is_idempotent_and_clash_raises(served):
    source, _ = served
    resources.register("meta", URL, sha(source), kind="plug_table")
    resources.register("meta", URL, sha(source).upper(), kind="plug_table")
    with pytest.raises(ValueError, match="resource 'meta'"):
        resources.register("meta", URL, sha(source), kind="other")
    with pytest.raises(ValueError, match="64 hex"):
        resources.register("short", URL, "abc")
    resources.unregister("meta")
    assert resources.available("plug_table") == []


def test_file_param_offers_records_and_cites(served):
    source, _ = served
    register_step("Plugins")(PlugTable)
    resources.register(
        "meta", URL, sha(source), kind="plug_table", citation="alra", size=24
    )
    offered = [
        {
            "name": "meta",
            "description": "",
            "size": 24,
            "license": None,
            "citation": "alra",
        }
    ]
    (param,) = json.loads(json.dumps(schema.step_schema(PlugTable)))["params"]
    assert param["resources"] == offered

    session = Session(make_adata())
    assert session.panel_state(STEP)["params"]["path"]["resources"] == offered
    entry = session.run(STEP, {"path": str(resources.get("meta"))})
    assert entry["status"] == "success"
    assert entry["params"]["path_resource"] == "meta"
    assert entry["params"]["path_sha256"] == sha(source)
    assert "alra" in list(session.adata.uns["sclab"]["citations"])

    entry = session.run(STEP, {"path": str(source)})  # not a resource's file
    assert "path_resource" not in entry["params"]


def test_dashboard_picker_lists_and_fetches(served):
    from sclab import SCLabDashboard

    source, _ = served
    register_step("Plugins")(PlugTable)
    resources.register("meta", URL, sha(source), kind="plug_table")
    step = SCLabDashboard(make_adata()).processor.steps[STEP]
    control = step.variable_controls["path"]
    assert control.resources.options == (("—", None), ("meta", "meta"))
    control.resources.value = "meta"
    assert control.value == str(resources.get("meta"))
    assert not step.run_button.disabled
