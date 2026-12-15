from .._methods_registry import register_sclab_method, unregister_sclab_method
from ..examples.processor_steps import (
    PCA,
    QC,
    UMAP,
    Cluster,
    DifferentialExpression,
    DoubletDetection,
    GeneExpression,
    Integration,
    Neighbors,
    Preprocess,
    SubsampleCells,
)
from ..gui.components import AttachMetadata, GuidedPseudotime, TransferMetadata

__all__ = [
    "register_sclab_method",
    "unregister_sclab_method",
    "QC",
    "Preprocess",
    "PCA",
    "Integration",
    "Neighbors",
    "UMAP",
    "Cluster",
    "DoubletDetection",
    "SubsampleCells",
    "GeneExpression",
    "DifferentialExpression",
    "GuidedPseudotime",
    "AttachMetadata",
]

# order: the accordion's (and the pipeline strip's) order. The pipeline steps
# use multiples of 10 (Integration, needed only with batches, sits between PCA
# and Neighbors), so plugin steps can slot in between; the others keep their
# place around them. short_label: for labels over 14 characters.
register_sclab_method("Processing", order=5, short_label="Metadata")(AttachMetadata)
register_sclab_method("Processing", order=10, pipeline=True)(QC)
register_sclab_method("Processing", order=20, pipeline=True)(Preprocess)
register_sclab_method("Processing", order=30, pipeline=True)(PCA)
register_sclab_method("Processing", order=35, pipeline=True)(Integration)
register_sclab_method("Processing", order=40, pipeline=True)(Neighbors)
register_sclab_method("Processing", order=45, short_label="Transfer")(TransferMetadata)
register_sclab_method("Processing", order=50, pipeline=True)(UMAP)
register_sclab_method("Processing", order=60, pipeline=True)(Cluster)
# without a backend its panel says what to install (checked when the step is built)
register_sclab_method("Processing", order=70, short_label="Doublets")(DoubletDetection)
register_sclab_method("Processing", order=80, short_label="Subsample")(SubsampleCells)

register_sclab_method("Analysis", short_label="Expression")(GeneExpression)
register_sclab_method("Analysis", short_label="DE")(DifferentialExpression)
register_sclab_method("Analysis", short_label="Pseudotime")(GuidedPseudotime)
