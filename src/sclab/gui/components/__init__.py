from ..._lazy import lazy_attrs

__all__ = [
    "AttachMetadata",
    "GuidedPseudotime",
    "TransferMetadata",
]

__getattr__, __dir__ = lazy_attrs(
    __name__,
    {
        "AttachMetadata": "._attach_metadata:AttachMetadata",
        "GuidedPseudotime": "._guided_pseudotime:GuidedPseudotime",
        "TransferMetadata": "._transfer_metadata:TransferMetadata",
    },
)
