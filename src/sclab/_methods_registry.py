from typing import Callable, Type


# full class definition is in .dataset/processor/step/_processor_step_base.py
class ProcessorStepBase:
    name: str
    description: str
    order: int
    short_label: str | None
    pipeline: bool


methods_registry: dict[str, list[ProcessorStepBase]] = {}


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


def get_sclab_methods():
    import sclab.methods  # noqa: F401 - registers sclab's own steps

    methods = {}

    for category, methods_list in methods_registry.items():
        methods[category] = sorted(methods_list, key=lambda x: x.order)

    return methods
