import inspect
import warnings

from sclab._citations import record_citations
from sclab import _compat
from sclab.dataset.processor import ProcessorCore, schema
from sclab.dataset.processor._codegen import ADATA, call
from sclab.dataset.processor.step import ProcessorStepBase
from sclab.dataset.processor.step._step import declare
from sclab.event._jobs import capture

SEURAT = {"rpca": "rpca", "cca_anchors": "cca"}  # flavor: seurat_integrate method
NBATCH_CCA = ("mcca", "procrustes")  # N-batch CCA flavors, on the genes of X by default
GENES = {"Highly variable genes": "highly_variable", "All genes": None}  # mask_var


def _reads_genes(params: dict) -> bool:
    """The run reads genes of X: the anchors, or CCA on X (no 'Use representation')."""
    flavor = params.get("flavor")
    on_x = params.get("use_rep") is None and flavor in ("cca", *NBATCH_CCA)
    return flavor in SEURAT or on_x


def _genes(step, params) -> dict:
    """``GENES``, then the other boolean var columns (e.g. "periodic"), as PCA's
    'Genes mask' offers them."""
    columns = schema.VarColumns("bool")(step, params)
    return {**GENES, **{c: c for c in columns.values() if c not in GENES.values()}}


def _hvg_default(step, params) -> str | None:
    """The highly variable genes if the data has them, else all genes."""
    var = step.parent.dataset.adata.var
    return "highly_variable" if "highly_variable" in var else None


class Integration(ProcessorStepBase):
    """Batch integration step for multi-sample single-cell data.

    Corrects batch effects in a cell embedding by applying one of these
    integration algorithms: CCA (canonical correlation analysis), Harmony,
    Seurat's anchors (reciprocal PCA or CCA), multi-set CCA, Procrustes-chained
    pairwise CCA or Scanorama. The corrected
    embedding is stored under a new
    ``obsm`` key named ``{use_rep}_{flavor}`` and selected in the plotter. The
    anchor flavors also add the ``obs`` column ``{use_rep}_{flavor}_anchor_score``,
    the summed anchor score of each cell (low or 0: weak or no anchors, so an
    extrapolated correction).

    Available flavors:

    - ``"cca"`` — canonical correlation analysis via
      :func:`~sclab.preprocess.cca_integrate`.
    - ``"harmony"`` — Harmony via :func:`~sclab.preprocess.harmony_integrate`.
    - ``"rpca"`` — Seurat's reciprocal PCA anchors via
      :func:`~sclab.preprocess.seurat_integrate` (``method="rpca"``).
    - ``"cca_anchors"`` — Seurat's CCA anchors via
      :func:`~sclab.preprocess.seurat_integrate` (``method="cca"``).
    - ``"mcca"`` — multi-set CCA of all batches via
      :func:`~sclab.preprocess.mcca_integrate`.
    - ``"procrustes"`` — pairwise CCA spaces aligned by orthogonal Procrustes
      via :func:`~sclab.preprocess.procrustes_integrate` (with a reference
      batch, only the pairs that include it).
    - ``"scanorama"`` — Scanorama via
      :func:`scanpy.external.pp.scanorama_integrate`; needs ``scanorama``
      and ``scanpy``: without them (always under Pyodide: no annoy or numba
      there) it is listed, giving the reason instead of running.

    ``"cca"``, ``"mcca"`` and ``"procrustes"`` build a new embedding from
    features: with no ``Use representation`` they use the genes of ``X`` (key
    ``X_{flavor}``), otherwise the chosen representation. ``Genes``
    (``mask_var``) chooses which genes of ``X`` these and the anchor flavors
    use: the highly variable ones (the default when the data has them), all
    genes (the default otherwise; slower and heavier with many genes) or
    those of any other boolean var column (e.g. ``"periodic"``, from
    :func:`~sclab.tools.cellflow.periodic_genes`).
    """

    parent: ProcessorCore
    name: str = "integration"
    description: str = "Integration"
    params = [
        # None (the default): X, the genes chosen in mask_var
        schema.Choice(
            "use_rep",
            "Use representation",
            lambda step, params: {
                "X": None,
                **{k: k for k in schema.ObsmKeys()(step, params)},
            },
        ),
        # the dashboard's batch key ("batch" if there is such a column)
        schema.Choice("group_by", "Group by", schema.ObsColumns(), schema.BatchKey()),
        schema.Choice(
            "reference_batch", "Reference batch", schema.ObsValues("group_by")
        ),
        schema.Choice(
            "flavor",
            "Flavor",
            ("cca", "harmony", "rpca", "cca_anchors", *NBATCH_CCA, "scanorama"),
            "cca",
            unavailable=lambda step, params, flavor: step.unavailable(
                {**params, "flavor": flavor}
            ),
        ),
        # the genes of X the anchors / CCA on X use (None: all); recorded
        schema.Choice(
            "mask_var",
            "Genes",
            _genes,
            _hvg_default,
            visible=lambda step, params: _reads_genes(params),
        ),
        schema.Int("max_iters", "Max iterations", 20),
    ]

    def unavailable(self, params: dict) -> str | None:
        if params.get("flavor") == "scanorama":
            return _compat.missing("scanorama")  # e.g. under Pyodide
        return super().unavailable(params)

    def validate(self, params: dict) -> str | None:
        obs = self.parent.dataset.adata.obs
        group_by, flavor = params.get("group_by"), params.get("flavor")
        if reason := self.unavailable(params):
            return reason
        if group_by is None:
            return "Choose a 'Group by' column with at least 2 batches"
        if group_by not in obs:
            return f"No column {group_by!r} in the data"
        groups = obs[group_by].dropna().unique()
        if len(groups) < 2:
            return f"{group_by!r} has a single batch: integration needs at least 2"
        if flavor == "cca" and len(groups) != 2:
            return f"CCA integrates 2 batches, {group_by!r} has {len(groups)}"
        use_rep = params.get("use_rep")
        adata = self.parent.dataset.adata
        if use_rep is None and flavor not in ("cca", *NBATCH_CCA):  # these can use X
            if not adata.obsm:
                return "Choose a 'Use representation' (run PCA first)"
            example = "X_pca" if "X_pca" in adata.obsm else next(iter(adata.obsm))
            return (
                f"{flavor} needs a representation: choose 'Use representation' "
                f"(e.g. {example})"
            )
        if use_rep is not None and use_rep not in adata.obsm:
            return f"No representation {use_rep!r} in the data"
        mask_var = params.get("mask_var") if _reads_genes(params) else None
        if mask_var not in (None, "highly_variable") and mask_var not in adata.var:
            return f"No column {mask_var!r} in adata.var: choose other 'Genes'"
        if mask_var is not None and mask_var not in adata.var:
            return (
                "Run Preprocess with HVG methods first for the highly variable "
                "genes, or choose 'Genes': All genes"
            )
        reference = params.get("reference_batch")
        if reference is not None:
            if flavor == "cca":
                return "CCA does not take a reference batch: clear it or use harmony"
            if flavor == "mcca":
                return "MCCA takes no reference batch: clear it or use procrustes"
            if reference not in groups:
                return f"Reference batch {reference!r} is not in {group_by!r}"
        if flavor in NBATCH_CCA:  # the library's check
            from sclab.preprocess import mcca_integrate
            from sclab.preprocess._cca_integrate import nbatch_problem

            if use_rep is not None:
                n_features = adata.obsm[use_rep].shape[1]
            elif mask_var is None:
                n_features = adata.n_vars
            else:
                n_features = adata.var[mask_var].sum()
            counts = obs[group_by].value_counts(sort=False)
            return nbatch_problem(
                counts[counts > 0].to_dict(),
                int(n_features),
                inspect.signature(mcca_integrate).parameters["n_components"].default,
            )
        if flavor in SEURAT:  # the library's check (k_weight is lowered to fit, with a warning)
            from sclab.preprocess import seurat_integrate
            from sclab.preprocess._seurat_anchors import batch_size_problem

            default = inspect.signature(seurat_integrate).parameters
            counts = obs[group_by].value_counts(sort=False)
            return batch_size_problem(
                counts[counts > 0].to_dict(),
                default["dims"].default,
                max(default["k_anchor"].default, default["k_score"].default),
            )
        return None

    def warning(self, params: dict) -> str | None:
        if _reads_genes(params) and params.get("mask_var") is None:
            n = self.parent.dataset.adata.n_vars
            return f"All {n:,} genes: can be slow and memory-heavy with many genes"
        return None

    def tool(self, params: dict) -> str:
        return {
            "cca": "Python · sclab.preprocess.cca_integrate",
            "harmony": "Python · sclab.preprocess.harmony_integrate (harmonypy)",
            "rpca": "Python · sclab.preprocess.seurat_integrate (Seurat RPCA anchors)",
            "cca_anchors": "Python · sclab.preprocess.seurat_integrate "
            "(Seurat CCA anchors)",
            "mcca": "Python · sclab.preprocess.mcca_integrate (multi-set CCA)",
            "procrustes": "Python · sclab.preprocess.procrustes_integrate "
            "(pairwise CCA + Procrustes)",
            "scanorama": "Python · scanorama (scanpy.external.pp)",
        }.get(params.get("flavor"), "")

    @staticmethod
    def _kwargs(
        use_rep, group_by, flavor, reference_batch, max_iters, random_state, mask_var
    ) -> dict:
        basis = use_rep or "X"
        kwargs = dict(key=group_by, basis=basis, adjusted_basis=f"{basis}_{flavor}")
        if flavor == "cca":
            if use_rep is None:
                kwargs.update(mask_var=mask_var)
            kwargs.update(reference_batch=reference_batch, random_state=random_state)
        elif flavor == "harmony":
            kwargs.update(
                reference_batch=reference_batch,
                max_iter_harmony=max_iters,
                random_state=random_state,
            )
        elif flavor in SEURAT:
            kwargs.update(
                method=SEURAT[flavor],
                reference_batch=reference_batch,
                mask_var=mask_var,
                random_state=random_state,
            )
        elif flavor in NBATCH_CCA:
            if use_rep is None:
                kwargs.update(mask_var=mask_var)
            if flavor == "procrustes":
                kwargs.update(reference_batch=reference_batch)
            kwargs.update(random_state=random_state)
        return kwargs

    def to_code(self, params: dict) -> str:
        functions = {
            "cca": "sclab.preprocess.cca_integrate",
            "harmony": "sclab.preprocess.harmony_integrate",
            "rpca": "sclab.preprocess.seurat_integrate",
            "cca_anchors": "sclab.preprocess.seurat_integrate",
            "mcca": "sclab.preprocess.mcca_integrate",
            "procrustes": "sclab.preprocess.procrustes_integrate",
            "scanorama": "sc.external.pp.scanorama_integrate",
        }
        # histories from before mask_var: what ran then (cca: all genes)
        legacy = None if params["flavor"] == "cca" else "highly_variable"
        kwargs = self._kwargs(
            params["use_rep"],
            params["group_by"],
            params["flavor"],
            params["reference_batch"],
            params["max_iters"],
            params["random_state"],
            params.get("mask_var", legacy),
        )
        return call(functions[params["flavor"]], ADATA, **kwargs)

    @staticmethod
    def inputs(params: dict, adata) -> list[dict]:
        use_rep, genes = params.get("use_rep"), _reads_genes(params)
        return declare(
            obsm=use_rep,
            X="X" if genes or use_rep is None else None,
            var=[params.get("mask_var") if genes else None],
            obs=[params.get("group_by")],
        )

    @staticmethod
    def outputs(params: dict, adata) -> list[dict]:
        flavor = params.get("flavor")
        if not flavor:
            return []
        key = f"{params.get('use_rep') or 'X'}_{flavor}"
        location = {"obsm": key, "obs": [f"{key}_anchor_score"]}  # anchor flavors
        title = f"Integrated embedding ({flavor}, by {params.get('group_by')})"
        embedding = {"kind": "embedding", "location": location, "title": title}
        return [embedding, {"location": {"uns": key}}]  # the method's params

    def function(
        self,
        use_rep: str | None,
        group_by: str,
        flavor: str,
        reference_batch: str | None,
        max_iters: int,
        random_state: int = 0,
        mask_var: str | None = "highly_variable",
    ):
        adata = self.parent.dataset.adata
        kwargs = self._kwargs(
            use_rep,
            group_by,
            flavor,
            reference_batch,
            max_iters,
            random_state,
            mask_var,
        )

        self.broker.std_output.clear_output(wait=False)
        with capture(self.broker.std_output):
            match flavor:
                case "cca":
                    from sclab.preprocess import cca_integrate

                    cca_integrate(adata, **kwargs)

                case "harmony":
                    from sclab.preprocess import harmony_integrate

                    harmony_integrate(adata, **kwargs)

                case "rpca" | "cca_anchors":
                    from sclab.preprocess import seurat_integrate

                    with warnings.catch_warnings():
                        # the lowered-k_weight warning shows in the step output
                        # on every run, not only the first
                        warnings.simplefilter("always")
                        seurat_integrate(adata, **kwargs)

                case "mcca" | "procrustes":
                    from sclab.preprocess import mcca_integrate, procrustes_integrate

                    integrate = {
                        "mcca": mcca_integrate,
                        "procrustes": procrustes_integrate,
                    }[flavor]
                    with warnings.catch_warnings():
                        warnings.simplefilter("always")  # shown on every run
                        integrate(adata, **kwargs)

                case "scanorama":
                    _compat.require("scanorama")
                    from scanpy.external.pp import scanorama_integrate

                    scanorama_integrate(adata, **kwargs)
                    record_citations(adata, "scanpy", "scanorama")
                case _:
                    raise ValueError(f"Unknown flavor: {flavor}")

        self.broker.publish(
            "dset_data_dict_change",
            self.parent.dataset.data_dict,
            kwargs["adjusted_basis"],
        )
        if flavor in SEURAT:  # the per-cell anchor score is a new obs column
            column = adata.uns[kwargs["adjusted_basis"]]["anchor_score_key"]
            self.broker.publish(
                "dset_metadata_change", self.parent.dataset.metadata, column
            )
