from .._lazy import lazy_attrs
from ._exceptions import InvalidRowSubset

__all__ = [
    "plotter",
    "processor",
    "SCLabDataset",
    "InvalidRowSubset",
    "ensure_x_and_counts",
]

__getattr__, __dir__ = lazy_attrs(
    __name__,
    {
        "plotter": ".plotter",
        "processor": ".processor",
        "SCLabDataset": "._dataset:SCLabDataset",
        "ensure_x_and_counts": "._dataset:ensure_x_and_counts",
    },
)
