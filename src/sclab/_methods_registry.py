from importlib import import_module
from typing import Callable, Type


# full class definition is in .dataset/processor/step/_processor_step_base.py
class ProcessorStepBase:
    name: str
    description: str
    order: int
    short_label: str | None
    pipeline: bool
    category: str | None


class LazyStep:
    """A step class registered by its import path, imported on first use.

    For steps whose module imports widget libraries: a headless session
    lists them from these attributes without importing them.
    :func:`get_sclab_methods` (by default) and :meth:`load` import the class
    and give it the attributes set at registration.
    """

    # what step_schema reads, for a step that has no params (notebook only)
    params = None
    actions = ()
    title = short_label = category = None
    pipeline = background = hidden = False
    order = 1000
    run_button_description = "Run"

    def __init__(self, path: str, *, name: str, description: str, title: str):
        self.path, self.name, self.title = path, name, title
        self.description = description
        self._cls = None

    def load(self) -> type:
        if self._cls is None:
            module, _, attr = self.path.partition(":")
            cls = getattr(import_module(module), attr)
            for key in ("order", "short_label", "pipeline", "category"):
                if key in vars(self):  # set by register_step
                    setattr(cls, key, vars(self)[key])
            self._cls = cls
        return self._cls


methods_registry: dict[str, list[ProcessorStepBase | LazyStep]] = {}


def _path(entry) -> str:
    """``module:qualname`` of a registered class (or a LazyStep's path)."""
    if isinstance(entry, LazyStep):
        return entry.path
    return f"{entry.__module__}:{entry.__qualname__}"


def _entries():
    return [(c, m) for c, ms in methods_registry.items() for m in ms]


def _forget(category: str, entry) -> None:
    methods_registry[category].remove(entry)
    if not methods_registry[category]:
        del methods_registry[category]


def register_step(
    category: str,
    name: str | None = None,
    description: str | None = None,
    order: int | None = None,
    short_label: str | None = None,
    pipeline: bool | None = None,
    replace: bool = False,
) -> Callable:
    """
    Decorator to register a class as a sclab method.

    Args:
        category: The category to register the method under (e.g., "Processing")
        name: Optional display name for the method. If None, uses the class name.
        description: Optional description of the method.
        order: Optional ordering within the category. Lower numbers appear first.
            sclab's own steps use multiples of 10 (QC 10, Preprocess 20, PCA 30,
            Neighbors 40, UMAP 50, Cluster 60), so a step can slot in between.
        short_label: Optional label of at most 14 characters, for a compact
            list of steps (default: the description).
        pipeline: Optional; True for a step of the core pipeline, which a UI
            may show as a strip sorted by ``order``.
        replace: Optional; True to take the place of the registered step that
            has both this name and this description, e.g. by a subclass of it
            (which inherits them, and ``order``, ``short_label`` and
            ``pipeline``). History entries record the description, so they
            replay with the new class. Dashboards, sessions and processors
            built earlier keep the class they had. With no such step, the class
            is registered as usual.

    Returns:
        Decorated class

    Raises:
        ValueError: if the step's name or description is already registered by
            a different class (nothing is changed), unless ``replace`` and both
            are that step's. Registering the same class
            again, also after a module reload (same module and qualified name),
            replaces the earlier entry, so it is safe to repeat. See
            :func:`unregister_step`.
    """
    # sclab's own steps first, as when `import sclab` registered them
    import sclab.methods  # noqa: F401

    def decorator(cls: Type[ProcessorStepBase]) -> Type[ProcessorStepBase]:
        new_name = name or getattr(cls, "name", None)
        new_description = description or getattr(cls, "description", None)
        old = []  # entries cls takes the place of
        for entry_category, entry in _entries():
            if _path(entry) == _path(cls) or (
                replace
                and (entry.name, entry.description) == (new_name, new_description)
            ):
                old.append((entry_category, entry))
                continue
            for what, value in (("name", new_name), ("description", new_description)):
                if value is not None and value == getattr(entry, what, None):
                    raise ValueError(
                        f"Cannot register {_path(cls)} as a sclab method: the "
                        f"{what} {value!r} is already registered by {_path(entry)} "
                        f"(category {entry_category!r}); choose another {what}, or "
                        "call unregister_step first"
                    )
        position = None  # of the entry replaced, to keep the steps' order
        for entry_category, entry in old:  # or a repeat, or a module reload
            if entry_category == category:
                position = methods_registry[category].index(entry)
            _forget(entry_category, entry)

        if name:
            cls.name = name

        if description:
            cls.description = description

        if order is not None:
            cls.order = order

        if short_label is not None:
            cls.short_label = short_label

        if pipeline is not None:
            cls.pipeline = pipeline

        cls.category = category

        # Initialize the category in the registry if it doesn't exist
        if category not in methods_registry:
            methods_registry[category] = []

        methods_list = methods_registry[category]

        # Add the class to the registry
        methods_list.insert(len(methods_list) if position is None else position, cls)

        # Sort the methods by order
        methods_registry[category] = sorted(methods_list, key=lambda x: x.order)

        return cls

    return decorator


def unregister_step(step: "str | type") -> type:
    """Remove a registered step, by its name, its description or its class.

    Dashboards, sessions and processors built afterwards no longer have it;
    those already built keep the steps they made. Raises ``KeyError`` if no
    step matches. Returns the class (a lazily registered step is imported).
    """
    for category, entry in _entries():
        match = (
            _path(entry) == _path(step)
            if isinstance(step, type)
            else step in (entry.name, entry.description)
        )
        if match:
            _forget(category, entry)
            return entry.load() if isinstance(entry, LazyStep) else entry
    raise KeyError(f"No registered sclab method {step!r}")


def get_sclab_methods(load: bool = True):
    """The registered step classes by category, sorted by ``order``.

    ``load=False``: :class:`LazyStep` entries stay unimported.
    """
    import sclab.methods  # noqa: F401 - registers sclab's own steps

    methods = {}

    for category, methods_list in methods_registry.items():
        if load:
            methods_list[:] = [
                m.load() if isinstance(m, LazyStep) else m for m in methods_list
            ]
        methods[category] = sorted(methods_list, key=lambda x: x.order)

    return methods


def registered_steps(load: bool = False) -> dict[str, list]:
    """The registered step classes by category, each sorted by ``order``.

    These are the classes; :func:`list_steps` is their JSON-able metadata (and
    has the reserved steps too, which have no class here). ``load=False``:
    steps registered by import path stay :class:`~sclab.methods.LazyStep`
    entries, unimported (``.load()`` gives the class); ``load=True`` imports
    them all. The dict and its lists are copies.
    """
    return get_sclab_methods(load=load)


def list_steps(load: bool = False) -> list[dict]:
    """The steps a session can have, as JSON-able dicts, without a session.

    The registered steps by category, each sorted by ``order`` (as
    :func:`get_sclab_methods`), then the reserved steps every session adds
    itself (Keep / Drop ``filter_rows``, ``apply_label`` and the column edits
    ``drop_columns``, ``add_column``, ``set_categories``, ``to_categorical``,
    and ``drop_embeddings``),
    whose names a plugin step cannot take. Each::

        {"name", "description", "label", "short_label", "category",
         "order", "pipeline", "hidden", "plugin", "reserved", "loaded"}

    ``description`` is the step's key (of the history), ``label`` the name a
    UI shows, ``category`` as in ``step_schema`` ("pipeline", "processing",
    "analysis", "annotation" or a plugin's own; None for a reserved step),
    ``plugin`` the top-level package that defines the step ("sclab" for
    sclab's own), ``hidden``: registered and runnable, but a UI should not
    list it, ``loaded`` whether its class is imported. ``load=False``:
    steps registered by import path stay unimported (``loaded`` False);
    ``load=True`` imports them.
    """
    from .dataset.processor import _column_edit
    from .dataset.processor.schema import step_category, step_title

    out = [
        {
            "name": m.name,
            "description": m.description,
            "label": step_title(m),
            "short_label": m.short_label,
            "category": step_category(m),
            "order": m.order,
            "pipeline": bool(m.pipeline),
            "hidden": bool(m.hidden),
            "plugin": _path(m).partition(".")[0].partition(":")[0],
            "reserved": False,
            "loaded": not isinstance(m, LazyStep),
        }
        for methods in get_sclab_methods(load=load).values()
        for m in methods
    ]
    reserved = ("filter_rows", "apply_label", *_column_edit.EDITS, "drop_embeddings")
    return out + [
        {
            "name": name,
            "description": name,
            "label": name,
            "short_label": None,
            "category": None,
            "order": None,
            "pipeline": False,
            "hidden": False,
            "plugin": "sclab",
            "reserved": True,
            "loaded": True,
        }
        for name in reserved
    ]
