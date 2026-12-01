from ._citations import active_citations, citation, known_citations
from ._compat import optional_dependencies
from ._lazy import lazy_attrs

__all__ = [
    "active_citations",
    "citation",
    "io",
    "known_citations",
    "methods",
    "optional_dependencies",
    "SCLabDashboard",
    "Workspace",
]

__version__ = "0.5.0.dev22"

# imported on first access: `import sclab` loads no widget or plotting library
__getattr__, __dir__ = lazy_attrs(
    __name__,
    {
        "io": ".io",
        "methods": ".methods",
        "SCLabDashboard": "._sclab:SCLabDashboard",
        "Workspace": "._workspace:Workspace",
    },
)
