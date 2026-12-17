"""Named plot views a plugin offers, e.g. "Spatial (tissue)" or "Cell cycle".

A preset is a plot state in the format of a workflow slot's ``plot`` table
(the keys of :data:`sclab.workflows.PLOT_KEYS`), offered while its ``when``
holds::

    from sclab import plot_presets

    plot_presets.register(
        "spatial",
        "Spatial (tissue)",
        plot={"data_key": "X_spatial", "aspect_equal": True},
        when="obsm:X_spatial",
    )

``when``: None (always), a workflow condition (``"has_batches"``,
``"has_counts"``), ``"obs:<column>"`` or ``"obsm:<key>"`` (that column or
embedding exists). ``Session.plot_presets()`` lists those that hold; the
dashboard's Views dropdown (above the plot controls) applies one.
"""

from ._plugins import caller_package, put

__all__ = ["available", "register", "unregister"]

_registry: dict[str, dict] = {}


def _when_problem(when) -> str | None:
    from .workflows import CONDITIONS

    if when is None or when in CONDITIONS:
        return None
    where, _, key = when.partition(":") if isinstance(when, str) else ("", "", "")
    if where in ("obs", "obsm") and key:
        return None
    return f"when must be None, {', '.join(CONDITIONS)}, 'obs:<column>' or 'obsm:<key>'"


def register(
    name: str,
    label: str,
    *,
    plot: dict,
    when: str | None = None,
    plugin: str | None = None,
) -> None:
    """Offer the plot state ``plot`` as ``label`` (``name``: its key).

    ``plot``: plot controls, as a workflow slot's ``plot`` (an unknown key or
    a value that is not text, a number or true/false raises ``ValueError``).
    ``when``: see the module doc. ``plugin``: default the calling module's
    top-level package. The same preset again is a no-op; another one under
    ``name`` raises ``ValueError``.
    """
    from .workflows import _check_plot

    if plugin is None:
        plugin = caller_package()
    problems = []
    _check_plot(plot, lambda field, message, level="error": problems.append(message))
    if message := _when_problem(when):
        problems.append(message)
    if problems:
        raise ValueError(f"Plot preset {name!r}: " + "; ".join(problems))
    entry = dict(name=name, label=label, plot=dict(plot), when=when, plugin=plugin)
    put(_registry, name, entry, "plot preset")


def unregister(name: str) -> None:
    """Forget the preset ``name``. ``KeyError`` if none."""
    del _registry[name]


def available() -> list[dict]:
    """Every registered preset: ``name``, ``label``, ``plot``, ``when``, ``plugin``."""
    return [{**p, "plot": dict(p["plot"])} for p in _registry.values()]


def applicable(adata, condition) -> list[dict]:
    """The presets whose ``when`` holds for ``adata``; ``condition(when)``
    decides the workflow conditions (``ProcessorCore.condition``)."""

    def holds(when) -> bool:
        where, _, key = (when or "").partition(":")
        if where == "obs":
            return key in adata.obs.columns
        if where == "obsm":
            return key in adata.obsm
        return condition(when)

    return [p for p in available() if holds(p["when"])]
