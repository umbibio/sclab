from .._methods_registry import LazyStep, register_sclab_method
from ..examples.processor_steps import (
    PCA,
    QC,
    UMAP,
    Cluster,
    DoubletDetection,
    Integration,
    Neighbors,
    Preprocess,
)
from ..gui.components import TransferMetadata

__all__ = [
    "QC",
    "Preprocess",
    "PCA",
    "Integration",
    "Neighbors",
    "UMAP",
    "Cluster",
    "DoubletDetection",
    "GeneExpression",
    "DifferentialExpression",
    "GuidedPseudotime",
    "AttachMetadata",
]

# steps whose panels are widgets (they declare no params): imported when a
# dashboard is built or the name is used, so a headless session imports no
# widget library. name, description and title are the classes'.
_NOTEBOOK_ONLY = {
    "AttachMetadata": LazyStep(
        "sclab.gui.components._attach_metadata:AttachMetadata",
        name="attach_metadata",
        description="Attach Metadata",
        title="Attach metadata",
    ),
    "GeneExpression": LazyStep(
        "sclab.examples.processor_steps._gene_expression:GeneExpression",
        name="gene_expression",
        description="Gene Expression",
        title="Gene expression",
    ),
    "DifferentialExpression": LazyStep(
        "sclab.examples.processor_steps._differential_expression:DifferentialExpression",
        name="differential_expression",
        description="Differential Expression",
        title="Differential expression",
    ),
    "GuidedPseudotime": LazyStep(
        "sclab.gui.components._guided_pseudotime:GuidedPseudotime",
        name="guided_pseudotime",
        description="Guided Pseudotime",
        title="Guided pseudotime",
    ),
}


def __getattr__(name: str):
    if name in _NOTEBOOK_ONLY:
        return _NOTEBOOK_ONLY[name].load()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


lazy = _NOTEBOOK_ONLY

# order: the accordion's (and the pipeline strip's) order. The pipeline steps
# use multiples of 10 (Integration, needed only with batches, sits between PCA
# and Neighbors), so plugin steps can slot in between; the others keep their
# place around them. short_label: for labels over 14 characters.
register_sclab_method("Processing", order=5, short_label="Metadata")(
    lazy["AttachMetadata"]
)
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

register_sclab_method("Analysis", short_label="Expression")(lazy["GeneExpression"])
register_sclab_method("Analysis", short_label="DE")(lazy["DifferentialExpression"])
register_sclab_method("Analysis", short_label="Pseudotime")(lazy["GuidedPseudotime"])

del lazy
