import subprocess
import sys
from pathlib import Path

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


def test_import_methods_stays_light():
    """Plugins import sclab.methods; heavy libraries load on first use."""
    src = Path(__file__).resolve().parents[2] / "src"
    # -I ignores PYTHONPATH, so put src on sys.path inside the child
    code = (
        f"import sys; sys.path.insert(0, {str(src)!r}); "
        "import sclab.methods, sclab.workflows; from sclab.session import Session; "
        "heavy = ['matplotlib', 'sklearn', 'scanpy', 'numba', "
        "'seaborn', 'umap', 'pynndescent', 'scipy.stats', 'scipy.signal', "
        "'scipy.integrate']; "
        "loaded = [m for m in heavy if m in sys.modules]; assert not loaded, loaded"
    )
    subprocess.run(
        [sys.executable, "-I", "-c", code],
        check=True,
    )


def test_open_h5ad_and_session_stay_light(tmp_path):
    """The first dataset open does not import matplotlib, scanpy or the tools
    the steps run (sclab.tools.differential_expression loads: the DE step's
    method options come from it)."""
    import anndata
    import numpy as np

    path = tmp_path / "small.h5ad"
    anndata.AnnData(np.ones((5, 4), dtype=np.float32)).write_h5ad(path)
    src = Path(__file__).resolve().parents[2] / "src"
    code = (
        f"import sys; sys.path.insert(0, {str(src)!r}); "
        "from sclab._io import read_adata; from sclab.session import Session; "
        f"a = read_adata({str(path)!r}); Session(a).steps(); "
        "heavy = ['matplotlib', 'scanpy', 'sclab.scanpy', 'sclab.tools.cellflow', "
        "'sclab.tools.labeling', 'joblib']; "
        "loaded = [m for m in heavy if m in sys.modules]; assert not loaded, loaded"
    )
    subprocess.run([sys.executable, "-I", "-c", code], check=True)


def test_tools_names_import_on_access():
    """sclab.tools loads its parts on first access, by either spelling."""
    code = (
        "from sclab.tools import differential_expression, expression_by_group, "
        "select_box, de; import sclab.tools; "
        "DE = 'sclab.tools.differential_expression'; "
        "assert differential_expression.__name__ == DE; "
        "assert de is differential_expression.differential_expression; "
        "assert callable(expression_by_group) and callable(select_box); "
        "assert sclab.tools.cellflow.__name__ == 'sclab.tools.cellflow'; "
        "assert set(sclab.tools.__all__) <= set(dir(sclab.tools))"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_r_off_never_imports_rpy2(tmp_path):
    """With ``sclab.settings.use_r`` off (the default), opening a dataset, a
    Session, its steps, every panel and a dashboard import no rpy2 (R does
    not start), also with scDblFinder chosen."""
    import os

    import anndata
    import numpy as np

    path = tmp_path / "counts.h5ad"
    counts = np.random.default_rng(0).poisson(1, (60, 40)).astype(np.float32)
    anndata.AnnData(counts).write_h5ad(path)
    src = Path(__file__).resolve().parents[2] / "src"
    code = (
        f"import sys; sys.path.insert(0, {str(src)!r}); "
        "from sclab._io import read_adata; from sclab.session import Session; "
        "import sclab; assert not sclab.settings.use_r; "
        f"s = Session(read_adata({str(path)!r})); "
        "[s.panel_state(st['description']) for st in s.steps() if st['available']]; "
        "s.panel_state('Doublet Detection', {'flavor': 'scDblFinder'}); "
        f"sclab.SCLabDashboard(read_adata({str(path)!r})); "
        "assert 'rpy2' not in sys.modules, 'rpy2 imported'"
    )
    env = {k: v for k, v in os.environ.items() if k != "SCLAB_USE_R"}
    subprocess.run([sys.executable, "-I", "-c", code], check=True, env=env)


def test_plugin_registries_stay_light():
    """Plugins register on import: no anndata, scanpy or matplotlib then."""
    src = Path(__file__).resolve().parents[2] / "src"
    code = (
        f"import sys; sys.path.insert(0, {str(src)!r}); "
        "import sclab.resources, sclab.io, sclab.plot_presets, sclab.citations; "
        "assert sclab.io.register_reader; "
        "heavy = ['anndata', 'pandas', 'scanpy', 'matplotlib']; "
        "loaded = [m for m in heavy if m in sys.modules]; assert not loaded, loaded"
    )
    subprocess.run([sys.executable, "-I", "-c", code], check=True)
