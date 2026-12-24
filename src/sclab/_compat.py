"""Platform flags and the registry of optional dependencies.

The step reasons ("Needs scanpy: ...") and sclab's ``ImportError`` messages
are built from :data:`FEATURES`, as is :func:`optional_dependencies`.
"""

import sys
from importlib.util import find_spec
from typing import NamedTuple

IS_WASM = sys.platform == "emscripten"  # Pyodide: no threads, no native extensions

# Pyodide runtime hint: above this many cells the exact k-NN (Neighbors,
# scrublet) gets slow (minutes), as its time grows with the square of the cells
SLOW_ABOVE_N_CELLS = 20_000


class Feature(NamedTuple):
    used_by: str  # what needs it, for the user
    modules: tuple[str, ...]  # import names, checked with find_spec
    extra: str | None  # the sclab extra installing them, or None
    pip: tuple[str, ...]  # distribution names, for pip without an extra / micropip
    steps: tuple[str, ...] = ()  # names of the steps (Session.steps()) needing it


FEATURES: dict[str, Feature] = {
    "scanpy": Feature(
        "QC, Preprocess, PCA, Neighbors, UMAP, Cluster and wilcoxon/t-test/logreg "
        "DE use it when installed (else sclab's native port)",
        ("scanpy",),
        "scanpy",
        ("scanpy",),
        steps=(
            "qc",
            "preprocess",
            "pca",
            "neighbors",
            "umap",
            "cluster",
            "differential_expression",
        ),
    ),
    "skmisc": Feature(
        "Highly variable genes, flavors seurat_v3 and seurat_v3_paper (loess)",
        ("skmisc",),
        None,
        ("scikit-misc",),
        steps=("preprocess", "pca"),
    ),
    "bbknn": Feature(
        "Neighbors with Group by batch uses it when installed with scanpy "
        "(else sclab's native port)",
        ("bbknn",),
        "bbknn",
        ("bbknn",),
        steps=("neighbors",),
    ),
    "scanorama": Feature(
        "Integration flavor scanorama",
        ("scanorama", "scanpy"),
        None,
        ("scanorama", "scanpy"),
        steps=("integration",),
    ),
    "scrublet": Feature(
        "Doublet detection: scrublet", ("scrublet",), "doublets", ("scrublet",),
        steps=("doublet_detection",),
    ),
    "doubletdetection": Feature(
        "Doublet detection: doubletdetection",
        ("doubletdetection",),
        "doubletdetection",
        ("doubletdetection",),
        steps=("doublet_detection",),
    ),
    "scDblFinder": Feature(
        "Doublet detection: scDblFinder (also needs R with scDblFinder, scater)",
        ("rpy2", "anndata2ri"),
        "r",
        ("rpy2", "anndata2ri"),
        steps=("doublet_detection",),
    ),
    "scDblFinder-py": Feature(
        "Doublet detection: scDblFinder without R (backend='python')",
        ("pyscdblfinder", "igraph"),
        "scdblfinder-py",
        ("pyscdblfinder", "igraph"),
        steps=("doublet_detection",),
    ),
    "pylimma": Feature(
        "pseudobulk_limma DE",
        ("pylimma",),
        "de",
        ("pylimma",),
        steps=("differential_expression",),
    ),
    "edgepython": Feature(
        "pseudobulk_edger DE",
        ("edgepython",),
        "de-edger",
        ("edgepython",),
        steps=("differential_expression",),
    ),
    "pydeseq2": Feature(
        "pseudobulk_deseq2 DE", ("pydeseq2",), "de-deseq2", ("pydeseq2",),
        steps=("differential_expression",),
    ),
    "jscatter": Feature(
        "jscatter 2D plot backend", ("jscatter",), "jscatter", ("jupyter-scatter",)
    ),
    "openpyxl": Feature(
        "Attach metadata from .xlsx tables; scType .xlsx marker files",
        ("openpyxl",),
        None,
        ("openpyxl",),
        steps=("attach_metadata", "sctype"),
    ),
    "lazy": Feature(
        "Lazy loading of large datasets", ("xarray", "dask"), "lazy", ("xarray", "dask")
    ),
    "R": Feature(
        "R methods: edgeR and limma (R), ALRA imputation (also need R packages)",
        ("rpy2", "anndata2ri"),
        "r",
        ("rpy2", "anndata2ri"),
        steps=("differential_expression",),
    ),
}


# why micropip cannot install them: dependencies with neither a wasm build nor a
# pure Python wheel (checked with micropip 0.11.1 under Pyodide 2026.0)
NOT_IN_PYODIDE = {
    "scanpy": "scanpy needs numba; sclab's native ports run instead "
    "(backend 'auto' or 'native')",
    "bbknn": "bbknn needs annoy and numba; sclab's native port runs instead "
    "(backend 'auto' or 'native')",
    "scanorama": "scanorama needs annoy and fbpca, scanpy numba",
    "doubletdetection": "doubletdetection needs scanpy (numba) and phenograph "
    "(leidenalg); scrublet works",
}


def install_command(feature: str) -> str:
    """How to install ``feature``'s packages: micropip under Pyodide, else pip."""
    f = FEATURES[feature]
    if IS_WASM and f.extra == "r":
        return "not available under Pyodide (no R)"
    if IS_WASM and feature in NOT_IN_PYODIDE:
        return f"not available under Pyodide ({NOT_IN_PYODIDE[feature]})"
    if IS_WASM and feature == "edgepython":  # without numba (no wasm build)
        return (
            "await micropip.install(['statsmodels', 'matplotlib']); "
            "await micropip.install('edgepython', deps=False)"
        )
    if IS_WASM and feature == "scrublet":  # without annoy, umap-learn, numba
        return (
            "await micropip.install(['scikit-learn', 'scikit-image', 'matplotlib']); "
            "await micropip.install('scrublet', deps=False)"
        )
    if IS_WASM:
        return f"await micropip.install({list(f.pip)!r})"
    if f.extra is not None:
        return f"pip install 'sclab[{f.extra}]'"
    return f"pip install {' '.join(f.pip)}"


def installable(feature: str) -> bool:
    """Whether ``feature``'s packages can be pip/micropip-installed on this platform
    (under Pyodide: not those needing R or listed in :data:`NOT_IN_PYODIDE`)."""
    return not IS_WASM or (
        FEATURES[feature].extra != "r" and feature not in NOT_IN_PYODIDE
    )


def default_option(options, is_installed, is_installable):
    """The default of a Choice listing options whether installed or not: the first
    installed, else the first installable on this platform, else the first listed."""
    options = list(options)
    for ok in (is_installed, is_installable):
        for o in options:
            if ok(o):
                return o
    return options[0]


def _missing_modules(feature: str) -> list[str]:
    return [m for m in FEATURES[feature].modules if find_spec(m) is None]


def requirement(feature: str) -> str:
    """``"<packages>: <install command>"``, e.g. for "pseudobulk_limma needs ..."."""
    return f"{', '.join(FEATURES[feature].modules)}: {install_command(feature)}"


class Missing(str):
    """A reason (``str``) a step cannot run for lack of a package, carrying
    ``needs``: the pip/micropip distributions to install (``panel_state``)."""

    needs: list[str]

    def __new__(cls, reason: str, needs=()):
        self = super().__new__(cls, reason)
        self.needs = list(needs)
        return self

    @classmethod
    def of(cls, feature: str, reason: str | None = None) -> "Missing":
        """``reason`` (default ``"Needs <requirement>"``) needing ``feature``."""
        return cls(reason or f"Needs {requirement(feature)}", FEATURES[feature].pip)


def missing(feature: str) -> Missing | None:
    """A step's :meth:`validate` reason if ``feature``'s packages are not installed."""
    if not _missing_modules(feature):
        return None
    return Missing.of(feature)


class MissingDependency(ImportError):
    """``ImportError`` carrying ``needs``: the pip/micropip distributions to install."""

    def __init__(self, message: str, needs):
        super().__init__(message)
        self.needs = list(needs)


def require(feature: str):
    """Raise :class:`MissingDependency` (an ``ImportError``) with the
    :func:`missing` reason, if any."""
    if reason := missing(feature):
        raise MissingDependency(reason, reason.needs)


def optional_dependencies(print_table: bool = True):
    """The optional features of sclab, their packages, and whether they are installed.

    Availability is checked with :func:`importlib.util.find_spec`: nothing is
    imported (R packages are not checked).

    Parameters
    ----------
    print_table : bool, optional
        Print the table. Default is True.

    Returns
    -------
    pandas.DataFrame
        One row per feature: ``feature``, ``used_by``, ``packages``,
        ``available``, ``missing`` and ``install``.
    """
    import pandas as pd

    rows = []
    for name, f in FEATURES.items():
        missing_modules = _missing_modules(name)
        rows.append(
            dict(
                feature=name,
                used_by=f.used_by,
                packages=", ".join(f.modules),
                available=not missing_modules,
                missing=", ".join(missing_modules),
                install=install_command(name),
            )
        )
    df = pd.DataFrame(rows)
    if print_table:  # left-aligned, the long text last
        cols = ["feature", "available", "install", "used_by"]
        text = df[cols].astype(str)
        widths = [max(len(c), text[c].str.len().max()) for c in cols]
        for row in [cols, *text.itertuples(index=False)]:
            print("  ".join(v.ljust(w) for v, w in zip(row, widths)).rstrip())
    return df


def features() -> list[dict]:
    """sclab's optional features, one JSON-able dict each.

    ``{name, used_by, extra, pip, steps, modules, installed}``: the fields of
    the feature (``pip``: the distributions to install, ``steps``: the names
    of the steps needing it, ``modules``: its import names, ``extra``: the
    sclab extra installing them, or None) and ``installed``: whether every
    module is found. Nothing is imported (:func:`importlib.util.find_spec`;
    R packages are not checked).
    """
    return [
        {
            "name": name,
            "used_by": f.used_by,
            "extra": f.extra,
            "pip": list(f.pip),
            "steps": list(f.steps),
            "modules": list(f.modules),
            "installed": not _missing_modules(name),
        }
        for name, f in FEATURES.items()
    ]


# sclab's own modules that ``Session(adata)`` imports, some only when built
# (sclab.methods: the steps and their preprocess / tools / gui modules)
CORE_MODULES = (
    "sclab.dataset.processor._core",
    "sclab.session",
    "sclab.workflows",
    "sclab.methods",
)


def warm_imports(features: "list[str] | str | None" = None) -> list[dict]:
    """Import the ``modules`` of ``features`` (names as in :func:`features`),
    so a later step does not wait for them. Never raises.

    The name ``"core"`` (alone or in a list) is what building a
    :class:`~sclab.session.Session` imports: ``sclab.dataset.processor._core``,
    ``sclab.session``, ``sclab.workflows`` and ``sclab.methods`` (sclab's
    steps), with what those import. None: ``"core"``, then every feature.

    Returns one ``{module, ok}`` per module, in order, without repeats, plus
    ``error`` (``"ExcType: message"``) when ``ok`` is False; an unknown
    feature name gives ``{module: <name>, ok: False, error}``. With None the R
    features' modules are imported too (``anndata2ri`` starts R if installed).
    """
    from importlib import import_module

    names = [features] if isinstance(features, str) else features
    out, seen = [], set()
    for name in ("core", *FEATURES) if names is None else names:
        if name != "core" and name not in FEATURES:
            error = f"unknown feature {name!r}"
            out.append({"module": name, "ok": False, "error": error})
            continue
        for module in CORE_MODULES if name == "core" else FEATURES[name].modules:
            if module in seen:
                continue
            seen.add(module)
            try:
                import_module(module)
                out.append({"module": module, "ok": True})
            except Exception as e:  # noqa: BLE001 - reported, never raised
                error = f"{type(e).__name__}: {e}"
                out.append({"module": module, "ok": False, "error": error})
    return out
