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
                if key in vars(self):  # set by register_sclab_method
                    setattr(cls, key, vars(self)[key])
            self._cls = cls
        return self._cls


methods_registry: dict[str, list[ProcessorStepBase | LazyStep]] = {}


def register_sclab_method(
    category: str,
    name: str | None = None,
    description: str | None = None,
    order: int | None = None,
    short_label: str | None = None,
    pipeline: bool | None = None,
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

    Returns:
        Decorated class
    """
    # sclab's own steps first, as when `import sclab` registered them
    import sclab.methods  # noqa: F401

    def decorator(cls: Type[ProcessorStepBase]) -> Type[ProcessorStepBase]:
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
        methods_list.append(cls)

        # Sort the methods by order
        methods_registry[category] = sorted(methods_list, key=lambda x: x.order)

        return cls

    return decorator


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
