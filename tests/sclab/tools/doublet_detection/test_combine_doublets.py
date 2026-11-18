import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from sclab.tools.doublet_detection import combine_doublets

# per cell: calls of (scrublet, scDblFinder, doubletdetection)
CALLS = np.array(
    [
        [0, 0, 0],
        [1, 0, 0],
        [1, 1, 0],
        [1, 1, 1],
        [0, 0, 1],
    ],
    dtype=bool,
)


@pytest.fixture
def adata() -> AnnData:
    obs = pd.DataFrame(index=[f"c{i}" for i in range(len(CALLS))])
    for method, column in zip(["scrublet", "scDblFinder", "doubletdetection"], CALLS.T):
        obs[f"{method}_label"] = pd.Categorical(
            np.where(column, "doublet", "singlet"), ["singlet", "doublet"]
        )
        obs[f"{method}_score"] = column.astype(float)
    return AnnData(np.zeros((len(obs), 2)), obs=obs)


@pytest.mark.parametrize(
    "rule, expected",
    [
        ("any", [0, 1, 1, 1, 1]),
        ("majority", [0, 0, 1, 1, 0]),
        ("all", [0, 0, 0, 1, 0]),
    ],
)
def test_rules(adata, rule, expected):
    combine_doublets(adata, rule=rule)
    label = adata.obs["doublet_label"]
    assert list(label.cat.categories) == ["singlet", "doublet"]
    assert (label == "doublet").tolist() == [bool(e) for e in expected]
    assert adata.obs["doublet_n_calls"].tolist() == CALLS.sum(axis=1).tolist()
    assert adata.obs["doublet_n_calls"].dtype.kind == "i"
    assert adata.uns["doublet"]["params"] == dict(
        methods=["doubletdetection", "scDblFinder", "scrublet"], rule=rule
    )


def test_majority_is_more_than_half(adata):
    combine_doublets(adata, methods=["scrublet", "scDblFinder"], rule="majority")
    # 1 of 2 is not a majority
    assert (adata.obs["doublet_label"] == "doublet").tolist() == [0, 0, 1, 1, 0]


def test_methods_subset_and_key_added(adata):
    combine_doublets(adata, methods=["scrublet"], key_added="x")
    assert (adata.obs["x_label"] == "doublet").tolist() == CALLS[:, 0].tolist()
    assert adata.obs["x_n_calls"].tolist() == CALLS[:, 0].astype(int).tolist()
    assert "doublet_label" not in adata.obs


def test_none_uses_every_available_method(adata):
    del adata.obs["scDblFinder_label"]
    combine_doublets(adata, rule="all")
    assert adata.uns["doublet"]["params"]["methods"] == ["doubletdetection", "scrublet"]


def test_errors(adata):
    with pytest.raises(ValueError, match="Unknown rule"):
        combine_doublets(adata, rule="some")
    with pytest.raises(ValueError, match="No doublet calls for"):
        combine_doublets(adata, methods=["scrublet", "nope"])
    with pytest.raises(ValueError, match="methods is empty"):
        combine_doublets(adata, methods=[])
    with pytest.raises(ValueError, match="No doublet calls found"):
        combine_doublets(AnnData(np.zeros((2, 2))))
    assert "doublet_label" not in adata.obs
