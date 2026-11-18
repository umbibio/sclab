from typing import Literal

import pandas as pd
from anndata import AnnData

# the flavors (``key_added`` prefixes) of the detection functions of this package
DOUBLET_METHODS = ("doubletdetection", "scDblFinder", "scrublet")
RULES = ("any", "majority", "all")


def available_doublet_calls(adata: AnnData) -> list[str]:
    """The :data:`DOUBLET_METHODS` that have a ``{method}_label`` in ``adata.obs``."""
    return [m for m in DOUBLET_METHODS if f"{m}_label" in adata.obs]


def combine_doublets(
    adata: AnnData,
    methods: list[str] | None = None,
    rule: Literal["any", "majority", "all"] = "any",
    key_added: str = "doublet",
) -> None:
    """Combine the doublet calls of several detection methods into one.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix, with the ``{method}_label`` columns the
        detection functions of this package add to ``adata.obs``
        (``"singlet"`` / ``"doublet"``). Modified in-place.
    methods : list of str or None, optional
        The methods whose calls to combine, i.e. the ``key_added`` they ran
        with (``"scrublet"``, ``"scDblFinder"``, ``"doubletdetection"``).
        None combines every one of those that has a ``{method}_label``
        column. Default is None.
    rule : {"any", "majority", "all"}, optional
        A cell is a doublet if ``"any"`` method called it one, if more than
        half of the methods did (``"majority"``), or if ``"all"`` did.
        Default is ``"any"``.
    key_added : str, optional
        Prefix for the columns added to ``adata.obs``. Default is
        ``"doublet"``.

    Returns
    -------
    None
        Adds the following columns to ``adata.obs``:

        - ``{key_added}_n_calls`` (int): in how many of the methods the cell
          is a doublet.
        - ``{key_added}_label`` (Categorical): ``"singlet"`` or ``"doublet"``.

        and ``adata.uns[key_added] = {"params": {"methods": [...], "rule": ...}}``.
    """
    if rule not in RULES:
        raise ValueError(f"Unknown rule: {rule!r}, expected one of {RULES}")
    if methods is None:
        methods = available_doublet_calls(adata)
        if not methods:
            raise ValueError(
                "No doublet calls found in adata.obs: run a doublet detection "
                "method first (it adds a column '{method}_label')"
            )
    methods = list(methods)
    if not methods:
        raise ValueError("methods is empty")
    unknown = [m for m in methods if f"{m}_label" not in adata.obs]
    if unknown:
        raise ValueError(
            f"No doublet calls for {unknown}: adata.obs has no "
            f"{[f'{m}_label' for m in unknown]}"
        )

    calls = pd.concat([adata.obs[f"{m}_label"] == "doublet" for m in methods], axis=1)
    n_calls = calls.sum(axis=1).astype(int)
    n = len(methods)
    is_doublet = {"any": n_calls >= 1, "majority": 2 * n_calls > n, "all": n_calls == n}
    labels = is_doublet[rule].map({True: "doublet", False: "singlet"})

    adata.obs[f"{key_added}_n_calls"] = n_calls.to_numpy()
    adata.obs[f"{key_added}_label"] = pd.Categorical(
        labels.to_numpy(), ["singlet", "doublet"]
    )
    adata.uns[key_added] = {"params": {"methods": methods, "rule": rule}}
