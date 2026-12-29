from .._lazy import lazy_attrs

__all__ = [
    "annotate",
    "cellflow",
    "de",
    "differential_expression",
    "enrichment",
    "expression_by_group",
    "expression_trend",
    "group_summary",
    "labeling",
    "pca",
    "score_genes",
    "select_box",
    "select_polygon",
]

# imported on first access: opening a dataset loads none of the tools
__getattr__, __dir__ = lazy_attrs(
    __name__,
    {
        "annotate": ".annotate",
        "cellflow": ".cellflow",
        "de": ".differential_expression:differential_expression",
        "differential_expression": ".differential_expression",
        "enrichment": ".enrichment",
        "expression_by_group": "._gene_expression_summary:expression_by_group",
        "expression_trend": "._gene_expression_summary:expression_trend",
        "group_summary": "._group_summary:group_summary",
        "labeling": ".labeling",
        "pca": ".pca",
        "score_genes": "._score_genes:score_genes",
        "select_box": "._select:select_box",
        "select_polygon": "._select:select_polygon",
    },
)
