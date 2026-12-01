from ..._lazy import lazy_attrs

__all__ = [
    "step",
    "Processor",
    "ProcessorCore",
]

__getattr__, __dir__ = lazy_attrs(
    __name__,
    {
        "step": ".step",
        "Processor": "._processor:Processor",
        "ProcessorCore": "._core:ProcessorCore",
    },
)
