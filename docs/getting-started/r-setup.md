# R Setup (optional)

R is an **optional** dependency required only for:

- **Differential expression** — `pseudobulk_edger`, `pseudobulk_limma`
- **Imputation** — ALRA

All other SCLab features work without R.

---

## Using R backends

R is off by default: the dashboard and `Session` do not list R backends
(scDblFinder's R backend in Doublet Detection), never import `rpy2` and never
start R. Turn it on before creating a dashboard or Session:

```python
import sclab

sclab.settings.use_r = True
```

or set the environment variable `SCLAB_USE_R=1` before starting Python. A
dashboard or Session that already exists picks up a change after
`Session.refresh()`.

With R on, R backends are listed as "R" and Python stays the default wherever
a Python implementation is installed. R is checked when you first choose an R
backend, not when the dashboard opens.

With R off, a step that needs R says "Uses R: set sclab.settings.use_r = True
(or SCLAB_USE_R=1)", and replaying a history recorded with an R backend is
refused with that message.

Calling a library function directly with `backend="r"` (for example
`sclab.tools.doublet_detection.scdblfinder(adata, backend="r")`), or
`pseudobulk_edger`, `pseudobulk_limma` or `alra`, runs R whatever the setting.
`backend="auto"` only picks R when the setting is on and no Python backend
is installed.

---

## Step 1 — Install R

Download and install R (≥ 4.2) from [https://cran.r-project.org](https://cran.r-project.org).

Verify the installation:

```bash
R --version
```

---

## Step 2 — Install R packages

Open an R console and run:

```r
if (!require("BiocManager", quietly = TRUE)) install.packages("BiocManager")

# For differential expression
BiocManager::install(c("edgeR", "limma", "MAST", "SingleCellExperiment"))

# For imputation (ALRA)
BiocManager::install("ALRA")
```

---

## Step 3 — Install Python R bridge

```bash
pip install rpy2 anndata2ri
```

Or with uv:

```bash
uv add rpy2 anndata2ri
```

---

## Step 4 — Verify

```python
from sclab.tools.differential_expression import edger_is_available, limma_is_available

print("edgeR available:", edger_is_available())
print("limma available:", limma_is_available())
```

---

## Troubleshooting

**`rpy2` cannot find R**

Make sure R is on your `PATH`. You can set the `R_HOME` environment variable explicitly:

```bash
export R_HOME=$(R RHOME)
```

**Package not found in R**

Re-run the BiocManager install commands inside the same R version that `rpy2` is pointing to.
