from ._citations import active_citations, citation, known_citations
from ._compat import (
    SLOW_ABOVE_N_CELLS,
    Missing,
    features,
    optional_dependencies,
    warm_imports,
)
from ._lazy import lazy_attrs
from ._settings import settings

__all__ = [
    "active_citations",
    "citation",
    "citations",
    "dataset_info",
    "estimate",
    "estimate_n_hvg",
    "features",
    "gene_sets",
    "genomes",
    "history_hash",
    "io",
    "known_citations",
    "lineage",
    "Missing",
    "methods",
    "optional_dependencies",
    "plot_presets",
    "read_results",
    "read_step_history",
    "resources",
    "SCLabDashboard",
    "session",
    "settings",
    "SLOW_ABOVE_N_CELLS",
    "warm_imports",
    "Workspace",
    "workflows",
]

__version__ = "0.5.0.dev104"

# imported on first access: `import sclab` loads no widget or plotting library
__getattr__, __dir__ = lazy_attrs(
    __name__,
    {
        "citations": ".citations",
        "dataset_info": ".dataset_info",
        "estimate": "._estimate:estimate",
        "estimate_n_hvg": "._estimate:estimate_n_hvg",
        "gene_sets": ".gene_sets",
        "genomes": ".genomes",
        "history_hash": ".dataset.processor._history:history_hash",
        "io": ".io",
        "lineage": ".lineage",
        "methods": ".methods",
        "plot_presets": ".plot_presets",
        "read_results": ".session:read_results",
        "read_step_history": ".session:read_step_history",
        "resources": ".resources",
        "SCLabDashboard": "._sclab:SCLabDashboard",
        "session": ".session",
        "Workspace": "._workspace:Workspace",
        "workflows": ".workflows",
    },
)
