from ..._lazy import lazy_attrs

__all__ = [
    "QC",
    "GeneSetScores",
    "Preprocess",
    "PCA",
    "Integration",
    "Neighbors",
    "UMAP",
    "Cluster",
    "DoubletDetection",
    "CombineDoublets",
    "SubsampleCells",
    "GeneExpression",
    "DifferentialExpression",
    "Enrichment",
    "ScType",
    "PeriodicGenes",
]

__getattr__, __dir__ = lazy_attrs(
    __name__,
    {
        "Cluster": "._cluster:Cluster",
        "CombineDoublets": "._combine_doublets:CombineDoublets",
        "DifferentialExpression": "._differential_expression:DifferentialExpression",
        "DoubletDetection": "._doublet_detection:DoubletDetection",
        "Enrichment": "._enrichment:Enrichment",
        "GeneExpression": "._gene_expression:GeneExpression",
        "GeneSetScores": "._gene_set_scores:GeneSetScores",
        "Integration": "._integration:Integration",
        "Neighbors": "._neighbors:Neighbors",
        "PCA": "._pca:PCA",
        "PeriodicGenes": "._periodic_genes:PeriodicGenes",
        "Preprocess": "._preprocess:Preprocess",
        "QC": "._qc:QC",
        "ScType": "._sctype:ScType",
        "SubsampleCells": "._subsample:SubsampleCells",
        "UMAP": "._umap:UMAP",
    },
)
