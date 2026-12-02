import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy import sparse

from sclab.tools import group_summary


def make_adata(fmt=np.asarray) -> AnnData:
    rng = np.random.default_rng(0)
    X = rng.poisson(0.7, (60, 8)).astype(np.float32)
    adata = AnnData(fmt(X))
    adata.var_names = [f"g{i}" for i in range(8)]
    groups = np.array(["b", "a", "c"])[rng.integers(0, 3, 60)].astype(object)
    groups[:3] = None  # left out
    adata.obs["grp"] = pd.Categorical(groups, ["c", "b", "a", "empty"])
    adata.layers["double"] = fmt(2 * X)
    return adata


@pytest.mark.parametrize("fmt", [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
def test_mean_and_fraction_per_group_and_gene(fmt):
    adata = make_adata(fmt)
    genes = ["g5", "g1"]
    df = group_summary(adata, genes, "grp")
    assert list(df.columns) == ["group", "gene", "n_cells", "mean", "fraction"]
    assert list(df["group"]) == ["c", "c", "b", "b", "a", "a"]  # category order
    assert list(df["gene"]) == genes * 3
    X = make_adata().to_df()
    obs = adata.obs["grp"]
    for row in df.itertuples():
        values = X.loc[obs == row.group, row.gene]
        assert row.n_cells == len(values)
        assert row.mean == pytest.approx(values.mean())
        assert row.fraction == pytest.approx((values != 0).mean())
    assert df["n_cells"].sum() == 2 * (obs.notna().sum())

    doubled = group_summary(adata, genes, "grp", layer="double")
    np.testing.assert_allclose(doubled["mean"], 2 * df["mean"])
    np.testing.assert_allclose(doubled["fraction"], df["fraction"])
    pd.testing.assert_frame_equal(group_summary(adata, genes, "grp", layer="X"), df)


def test_explicit_zeros_are_not_expressed_and_errors():
    adata = make_adata(sparse.csr_matrix)
    adata.X.data[:] = 0  # stored zeros
    assert (group_summary(adata, "g0", "grp")["fraction"] == 0).all()
    with pytest.raises(KeyError, match="nope"):
        group_summary(adata, ["g0", "nope"], "grp")
    with pytest.raises(KeyError):
        group_summary(adata, ["g0"], "no_column")


def test_lazy_zarr_same_as_loaded(tmp_path):
    pytest.importorskip("zarr")
    from sclab.io import load_x, read_adata, write_web_zarr

    adata = make_adata(sparse.csr_matrix)
    adata.layers["other"] = adata.X.copy()
    path = tmp_path / "web.zarr"
    write_web_zarr(adata, path, csc_layers=["double"])
    lazy = read_adata(path, lazy=True)
    assert lazy.X is None
    eager = read_adata(path)
    genes = ["g5", "g1", "g5", "g0"]
    for layer in (None, "double"):
        pd.testing.assert_frame_equal(
            group_summary(lazy, genes, "grp", layer=layer),
            group_summary(eager, genes, "grp", layer=layer),
            check_exact=True,
        )
    assert group_summary(lazy, [], "grp").empty
    with pytest.raises(KeyError, match="csc_layers"):
        group_summary(lazy, genes, "grp", layer="other")
    load_x(lazy)  # in memory from now on: any layer
    assert len(group_summary(lazy, genes, "grp", layer="other")) == 12
