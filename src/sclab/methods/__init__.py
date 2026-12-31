from .._methods_registry import (
    LazyStep,
    list_steps,
    register_step,
    registered_steps,
    unregister_step,
)
from ..dataset.processor.viewers import register_viewer, unregister_viewer
from ..workflows import register as register_workflow
from ..examples.processor_steps import (
    PCA,
    QC,
    UMAP,
    Cluster,
    DifferentialExpression,
    DoubletDetection,
    Enrichment,
    GeneExpression,
    GeneSetScores,
    Integration,
    Neighbors,
    PeriodicGenes,
    Preprocess,
    ScType,
    SubsampleCells,
)
from ..gui.components import (
    AttachGeneInfo,
    AttachMetadata,
    DatasetInfo,
    GuidedPseudotime,
    SplitGenomes,
    TransferMetadata,
)

__all__ = [
    "LazyStep",
    "list_steps",
    "registered_steps",
    "register_step",
    "register_viewer",
    "register_workflow",
    "unregister_step",
    "unregister_viewer",
    "QC",
    "GeneSetScores",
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
    "Enrichment",
    "ScType",
    "PeriodicGenes",
    "GuidedPseudotime",
    "TransferMetadata",
    "AttachMetadata",
    "AttachGeneInfo",
    "SplitGenomes",
    "DatasetInfo",
]

# order: the accordion's (and the pipeline strip's) order. The pipeline steps
# use multiples of 10 (Integration, needed only with batches, sits between PCA
# and Neighbors), so plugin steps can slot in between; the others keep their
# place around them. short_label: for labels over 14 characters.
register_step("Processing", order=5, short_label="Metadata")(AttachMetadata)
# before Attach gene info (same order): split prefixes, then attach per genome
register_step("Processing", order=6)(SplitGenomes)
register_step("Processing", order=6, short_label="Gene info")(AttachGeneInfo)
register_step("Processing", order=7, short_label="Dataset info")(DatasetInfo)
register_step("Processing", order=10, pipeline=True)(QC)
register_step("Processing", order=15, short_label="Gene sets")(GeneSetScores)
register_step("Processing", order=20, pipeline=True)(Preprocess)
register_step("Processing", order=30, pipeline=True)(PCA)
register_step("Processing", order=35, pipeline=True)(Integration)
register_step("Processing", order=40, pipeline=True)(Neighbors)
register_step("Processing", order=45, short_label="Transfer")(TransferMetadata)
register_step("Processing", order=50, pipeline=True)(UMAP)
register_step("Processing", order=60, pipeline=True)(Cluster)
# without a backend its panel says what to install (checked when the step is built)
register_step("Processing", order=70, short_label="Doublets")(DoubletDetection)
register_step("Processing", order=80, short_label="Subsample")(SubsampleCells)

register_step("Analysis", short_label="Expression")(GeneExpression)
register_step("Analysis", short_label="DE")(DifferentialExpression)
register_step("Analysis", short_label="Enrichment")(Enrichment)
register_step("Analysis", short_label="Pseudotime")(GuidedPseudotime)
# not in the Standard workflow: listed under "More steps", as Pseudotime
register_step("Analysis")(PeriodicGenes)

register_step("Annotation", short_label="scType")(ScType)
