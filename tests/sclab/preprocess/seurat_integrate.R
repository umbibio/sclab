# Reference run of Seurat's IntegrateLayers for test_seurat_integrate_r.py.
# Usage: Rscript seurat_integrate.R <dir> <rpca|cca> <reference: "" or "1,3">
#        <k.filter: NA or integer> [<nn.method: rann> [<svd.method: rspectra>]]
# Reads <dir>/counts.mtx (genes x cells), genes.txt, cells.csv (cell, batch),
# features.txt; writes pca.csv, integrated.csv, anchors.csv, tree.csv.
# By default exact nearest neighbours everywhere (nn.method = "rann";
# FindWeights, which does not take nn.method, is patched to use it) and
# RSpectra for the CCA; "annoy" and "irlba" give Seurat's defaults.
suppressPackageStartupMessages({
  library(Seurat)
  library(Matrix)
})
args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]
method <- switch(args[2], rpca = RPCAIntegration, cca = CCAIntegration)
reference <- if (nzchar(args[3])) as.integer(strsplit(args[3], ",")[[1]]) else NULL
k.filter <- if (args[4] == "NA") NA else as.integer(args[4])
nn.method <- if (length(args) > 4) args[5] else "rann"
svd.method <- if (length(args) > 5) args[6] else "rspectra"

counts <- as(readMM(file.path(dir, "counts.mtx")), "CsparseMatrix")
cells <- read.csv(file.path(dir, "cells.csv"))
dimnames(counts) <- list(readLines(file.path(dir, "genes.txt")), cells$cell)
features <- readLines(file.path(dir, "features.txt"))

obj <- CreateSeuratObject(counts = counts)
obj$batch <- factor(cells$batch, levels = unique(cells$batch))
obj[["RNA"]] <- split(obj[["RNA"]], f = obj$batch)
obj <- NormalizeData(obj, verbose = FALSE)
obj <- ScaleData(obj, features = features, verbose = FALSE)
obj <- RunPCA(obj, features = features, npcs = 30, verbose = FALSE)

weights <- Seurat:::FindWeights
formals(weights)$nn.method <- nn.method
assignInNamespace("FindWeights", weights, "Seurat")
trace("FindIntegrationAnchors", where = asNamespace("Seurat"), print = FALSE,
      exit = quote(assign(".anchors", returnValue(), envir = globalenv())))
.tree <- NULL
trace("PairwiseIntegrateReference", where = asNamespace("Seurat"), print = FALSE,
      exit = quote(assign(".tree", tryCatch(Seurat:::GetIntegrationData(
        returnValue(), "Integration", "sample.tree"), error = function(e) NULL),
        envir = globalenv())))

obj <- IntegrateLayers(
  obj, method = method, orig.reduction = "pca", new.reduction = "integrated",
  features = features, reference = reference, k.filter = k.filter,
  nn.method = nn.method, svd.method = svd.method, verbose = FALSE
)

write.csv(Embeddings(obj, "pca"), file.path(dir, "pca.csv"))
write.csv(Embeddings(obj, "integrated"), file.path(dir, "integrated.csv"))
a <- .anchors@anchors
names <- lapply(.anchors@object.list, colnames)
write.csv(data.frame(
  cell1 = mapply(function(d, i) names[[d]][i], a$dataset1, a$cell1),
  cell2 = mapply(function(d, i) names[[d]][i], a$dataset2, a$cell2),
  score = a$score, dataset1 = a$dataset1, dataset2 = a$dataset2
), file.path(dir, "anchors.csv"), row.names = FALSE)
if (!is.null(.tree)) write.csv(.tree, file.path(dir, "tree.csv"), row.names = FALSE)
