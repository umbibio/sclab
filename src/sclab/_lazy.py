"""Package attributes imported on first access (PEP 562 ``__getattr__``).

Keeps ``import sclab`` (and its headless parts) from loading ipywidgets,
plotly, itables or IPython: the modules that need them load when a name
defined there is first used.
"""

from importlib import import_module


def lazy_attrs(package: str, names: dict[str, str]):
    """``__getattr__`` and ``__dir__`` for ``package``.

    ``names`` maps an attribute to ``"module"`` (a submodule, relative to
    ``package``) or ``"module:attr"``.
    """

    def __getattr__(name: str):
        if name not in names:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        module, _, attr = names[name].partition(":")
        value = import_module(module, package)
        return getattr(value, attr) if attr else value

    def __dir__():
        return sorted({*vars(import_module(package)), *names})

    return __getattr__, __dir__
