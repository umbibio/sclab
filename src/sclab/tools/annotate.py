"""Gene annotation: attach a gene table (``sclab.io.read_gene_annotation``)
to ``adata.var``, split genome prefixes off gene names and guess a
dataset's organisms and genomes. Pure Python plus numpy / pandas."""

from .._gene_annotation import (
    attach_gene_info,
    guess_genomes,
    guess_organisms,
    split_genomes,
)

__all__ = ["attach_gene_info", "guess_genomes", "guess_organisms", "split_genomes"]
