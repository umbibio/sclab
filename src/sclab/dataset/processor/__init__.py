from ..._lazy import lazy_attrs

__all__ = [
    "codegen",
    "step",
    "Processor",
    "ProcessorCore",
]

__getattr__, __dir__ = lazy_attrs(
    __name__,
    {
        "codegen": ".codegen",
        "step": ".step",
        "Processor": "._processor:Processor",
        "ProcessorCore": "._core:ProcessorCore",
    },
)
