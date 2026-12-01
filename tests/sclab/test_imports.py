import subprocess
import sys

# a meta path finder refusing the widget and plotting libraries, as if missing
BLOCK_UI = """
import importlib.abc, sys
UI = ("ipywidgets", "plotly", "itables", "IPython")
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in UI:
            raise ImportError(f"blocked: {name}")
sys.meta_path.insert(0, Block())
"""


def run_without_ui(code: str):
    """Run ``code`` in a new interpreter where the UI libraries cannot import."""
    subprocess.run([sys.executable, "-c", BLOCK_UI + code], check=True)


def test_sclab_imports():
    from sclab import __version__

    assert __version__

    from sclab import SCLabDashboard

    assert SCLabDashboard

    from sclab.dataset.processor.step import ProcessorStepBase

    assert ProcessorStepBase


def test_import_sclab_loads_no_ui_library():
    run_without_ui(
        """
import sclab, sclab.io, sclab.preprocess, sclab.tools, sclab.utils
assert sclab.io.read_adata and sclab.utils.layer_keys
loaded = [m for m in UI if m in sys.modules]
assert not loaded, loaded
"""
    )
