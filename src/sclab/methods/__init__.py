from .._methods_registry import register_sclab_method
from ..examples.processor_steps import (
    PCA,
    QC,
    UMAP,
    Cluster,
    CombineDoublets,
    DifferentialExpression,
    DoubletDetection,
    GeneExpression,
    Integration,
    Neighbors,
    Preprocess,
)
from ..gui.components import AttachMetadata, GuidedPseudotime, TransferMetadata

__all__ = [
    "QC",
    "Preprocess",
    "PCA",
    "Integration",
    "Neighbors",
    "UMAP",
    "Cluster",
    "DoubletDetection",
    "CombineDoublets",
    "GeneExpression",
    "DifferentialExpression",
    "GuidedPseudotime",
    "AttachMetadata",
]

register_sclab_method("Processing")(AttachMetadata)
register_sclab_method("Processing")(QC)
register_sclab_method("Processing")(Preprocess)
register_sclab_method("Processing")(PCA)
register_sclab_method("Processing")(Integration)
register_sclab_method("Processing")(Neighbors)
register_sclab_method("Processing")(TransferMetadata)
register_sclab_method("Processing")(UMAP)
register_sclab_method("Processing")(Cluster)
# without a backend its panel says what to install (checked when the step is built)
register_sclab_method("Processing")(DoubletDetection)
register_sclab_method("Processing")(CombineDoublets)

register_sclab_method("Analysis")(GeneExpression)
register_sclab_method("Analysis")(DifferentialExpression)
register_sclab_method("Analysis")(GuidedPseudotime)
