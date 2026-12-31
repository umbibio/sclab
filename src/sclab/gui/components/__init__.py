from ..._lazy import lazy_attrs

__all__ = [
    "AttachGeneInfo",
    "AttachMetadata",
    "DatasetInfo",
    "GuidedPseudotime",
    "SplitGenomes",
    "TransferMetadata",
]

__getattr__, __dir__ = lazy_attrs(
    __name__,
    {
        "AttachGeneInfo": "._attach_gene_info:AttachGeneInfo",
        "AttachMetadata": "._attach_metadata:AttachMetadata",
        "DatasetInfo": "._dataset_info:DatasetInfo",
        "GuidedPseudotime": "._guided_pseudotime:GuidedPseudotime",
        "SplitGenomes": "._split_genomes:SplitGenomes",
        "TransferMetadata": "._transfer_metadata:TransferMetadata",
    },
)
