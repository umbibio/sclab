import inspect
import warnings

from ipywidgets import Dropdown, IntText

from sclab._citations import record_citations
from sclab import _compat
from sclab.dataset.processor import Processor
from sclab.dataset.processor._codegen import ADATA, call
from sclab.dataset.processor.step import ProcessorStepBase
from sclab.event._jobs import capture
from sclab.utils import text_or_category_columns

SEURAT = {"rpca": "rpca", "cca_anchors": "cca"}  # flavor: seurat_integrate method
NBATCH_CCA = ("mcca", "procrustes")  # N-batch CCA flavors, on the HVGs of X by default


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
      :func:`scanpy.external.pp.scanorama_integrate`; offered only when
      ``scanorama`` and ``scanpy`` are installed. Under Pyodide it is shown
      disabled, with the reason (no annoy or numba there).

    ``"mcca"`` and ``"procrustes"`` build a new embedding from features: with
    no ``Use rep.`` they use the highly variable genes of ``X`` (key
    ``X_{flavor}``), otherwise the chosen representation.
    """

    parent: Processor
    name: str = "integration"
    description: str = "Integration"

    def __init__(self, parent: Processor) -> None:
        flavors = ["cca", "harmony", "rpca", "cca_anchors", *NBATCH_CCA]
        if _compat.IS_WASM or _compat.missing("scanorama") is None:
            flavors.append("scanorama")
        cat_options = {
            "": None,
            **{c: c for c in text_or_category_columns(parent.dataset._metadata)},
        }

        variable_controls = dict(
            use_rep=Dropdown(
                options=tuple(parent.dataset.adata.obsm.keys()),
                value=None,
                description="Use rep.",
            ),
            group_by=Dropdown(
                options=cat_options,
                # the dashboard's batch key ("batch" if there is such a column)
                value=parent.batch_key if parent.batch_key in cat_options else None,
                description="GroupBy",
            ),
            reference_batch=Dropdown(
                description="Reference Batch",
            ),
            flavor=Dropdown(
                options=flavors,
                value="cca",
                description="Flavor",
            ),
            max_iters=IntText(
                value=20,
                description="Max iters",
            ),
        )

        def update_reference_batch(*args, **kwargs):
            group_by = variable_controls["group_by"].value
            if (
                group_by is None
                or group_by not in self.parent.dataset.adata.obs.columns
            ):
                variable_controls["reference_batch"].options = {"": None}
                return

            options = {
                "": None,
                **{
                    c: c
                    for c in self.parent.dataset.adata.obs[group_by]
                    .sort_values()
                    .unique()
                },
            }
            variable_controls["reference_batch"].options = options

        super().__init__(
            parent=parent,
            fixed_params={},
            variable_controls=variable_controls,
        )

        variable_controls["group_by"].observe(
            self.guarded(update_reference_batch), names="value"
        )
        update_reference_batch()

    def dspr_batch_key_change_callback(self, old: str | None, new: str | None):
        group_by = self.variable_controls["group_by"]
        if group_by.value == old and new in group_by.options.values():  # not chosen
            group_by.value = new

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
            return "Choose a 'GroupBy' column with at least 2 batches"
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
            return "Choose a 'Use rep.' representation (run PCA first)"
        if use_rep is not None and use_rep not in adata.obsm:
            return f"No representation {use_rep!r} in the data"
        hvg = "highly_variable" in adata.var
        if flavor in SEURAT and not hvg:
            return "Run Preprocess first: anchors use the highly variable genes"
        if flavor in NBATCH_CCA and use_rep is None and not hvg:
            return (
                "Run Preprocess first (this uses the highly variable genes) "
                "or choose a 'Use rep.'"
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

            n_features = (
                adata.var["highly_variable"].sum()
                if use_rep is None
                else adata.obsm[use_rep].shape[1]
            )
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
        use_rep, group_by, flavor, reference_batch, max_iters, random_state
    ) -> dict:
        basis = use_rep or "X"
        kwargs = dict(key=group_by, basis=basis, adjusted_basis=f"{basis}_{flavor}")
        if flavor == "cca":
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
                random_state=random_state,
            )
        elif flavor in NBATCH_CCA:
            if use_rep is None:
                kwargs.update(mask_var="highly_variable")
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
        kwargs = self._kwargs(
            params["use_rep"],
            params["group_by"],
            params["flavor"],
            params["reference_batch"],
            params["max_iters"],
            params["random_state"],
        )
        return call(functions[params["flavor"]], ADATA, **kwargs)

    def function(
        self,
        use_rep: str | None,
        group_by: str,
        flavor: str,
        reference_batch: str | None,
        max_iters: int,
        random_state: int = 0,
    ):
        adata = self.parent.dataset.adata
        kwargs = self._kwargs(
            use_rep, group_by, flavor, reference_batch, max_iters, random_state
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
