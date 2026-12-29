"""sclab.tools.pca: top genes per PC and sign, obs association (R² against a
hand computation), pole-wise enrichment through ora, and select_pcs feeding
neighbors."""

import anndata
import numpy as np
import pandas as pd
import pytest

from sclab.preprocess import neighbors, pca
from sclab.tools.pca import (
    drop_pc_subset,
    pc_enrichment,
    pc_obs_association,
    pc_top_genes,
    select_pcs,
)

N_HVG = 15


@pytest.fixture
def adata():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 25)).astype(np.float32)
    X[:40, :3] += 3  # a program: g0-g2 up in the first half
    a = anndata.AnnData(X)
    a.var_names = [f"g{i}" for i in range(25)]
    a.var["highly_variable"] = np.arange(25) < N_HVG
    a.obs["half"] = pd.Categorical(np.where(np.arange(80) < 40, "a", "b"))
    a.obs["grp"] = pd.Categorical(np.arange(80) % 3)
    a.obs["t"] = np.arange(80, dtype=float)
    a.obs["const"] = 1.0
    a.obs["empty"] = np.nan
    a.obs["ids"] = [f"c{i}" for i in range(80)]  # 80 levels: not a default key
    pca(a, n_comps=6, mask_var="highly_variable")
    return a


def test_top_genes_split_signs_and_skip_zero_loadings(adata):
    top = pc_top_genes(adata, n=4, pcs=[1, 2])
    assert list(top.columns) == ["pc", "sign", "rank", "gene", "loading"]
    assert set(top["pc"]) == {1, 2}
    L = adata.varm["PCs"]
    for (pc, sign), rows in top.groupby(["pc", "sign"]):
        assert rows["rank"].tolist() == list(range(1, len(rows) + 1))
        v = L[adata.var_names.get_indexer(rows["gene"]), pc - 1]
        np.testing.assert_array_equal(rows["loading"], v)
        assert (v > 0).all() if sign == "+" else (v < 0).all()
        assert np.all(np.diff(np.abs(v)) <= 0)  # largest first
    # 15 genes have non-zero loadings: asking for 20 per pole never yields a non-HVG
    everything = pc_top_genes(adata, n=20)
    assert set(everything["gene"]) <= set(adata.var_names[:N_HVG])
    assert (everything["loading"] != 0).all()
    assert everything.groupby("pc").size().max() <= N_HVG


def test_top_genes_validates(adata):
    with pytest.raises(ValueError, match="out of range"):
        pc_top_genes(adata, pcs=[7])
    with pytest.raises(ValueError, match="out of range"):
        pc_top_genes(adata, pcs=0)
    del adata.varm["PCs"]
    with pytest.raises(ValueError, match="run sclab.preprocess.pca"):
        pc_top_genes(adata)


def test_obs_association_against_hand_computation(adata):
    df = pc_obs_association(adata, pcs=[1, 2])
    assert list(df.columns) == ["pc", "key", "kind", "stat", "value"]
    assert set(df["key"]) == {"half", "grp", "t"}  # const, empty, ids skipped
    S = adata.obsm["X_pca"][:, :2]
    for pc in (1, 2):
        s = S[:, pc - 1]
        g = adata.obs["grp"].to_numpy()
        between = sum((g == c).sum() * (s[g == c].mean() - s.mean()) ** 2 for c in set(g))
        r2 = between / ((s - s.mean()) ** 2).sum()
        got = df.query("pc == @pc and key == 'grp'")
        assert got["kind"].item() == "categorical" and got["stat"].item() == "r2"
        assert got["value"].item() == pytest.approx(r2)
        t = adata.obs["t"].to_numpy()
        rows = df.query("pc == @pc and key == 't'").set_index("stat")["value"]
        assert rows["pearson"] == pytest.approx(np.corrcoef(t, s)[0, 1])
        ranks = pd.Series(s).rank().to_numpy()
        assert rows["spearman"] == pytest.approx(np.corrcoef(t, ranks)[0, 1])
    # the planted program separates the halves on PC1
    assert df.query("pc == 1 and key == 'half'")["value"].item() > 0.5


def test_obs_association_validates(adata):
    with pytest.raises(ValueError, match="Not in adata.obs"):
        pc_obs_association(adata, keys=["nope"])
    with pytest.raises(ValueError, match="out of range"):
        pc_obs_association(adata, pcs=[1, 9])
    adata.obs.loc[adata.obs_names[:5], "t"] = np.nan  # missing cells left out
    assert pc_obs_association(adata, keys="t", pcs=1)["value"].notna().all()


def gene_set(id, genes):
    return {
        "id": id,
        "name": id,
        "kind": "enrichment",
        "component": None,
        "genes": list(genes),
        "source": {"kind": "custom"},
    }


def test_enrichment_tests_poles_apart_within_annotated_pca_genes(adata):
    top = pc_top_genes(adata, n=3, pcs=1)
    up = top.query("sign == '+'")["gene"].tolist()
    down = top.query("sign == '-'")["gene"].tolist()
    # g20-g22 have zero loadings; down[2] and 10 other HVGs are unannotated
    sets = [gene_set("S", up + ["g20", "g21"]), gene_set("T", down[:2] + ["g22"])]
    coll = {"id": "c", "name": "c", "source": {"kind": "custom"}, "sets": sets}
    df = pc_enrichment(adata, coll, n=3, pcs=[1], min_size=1)
    assert list(df.columns[:2]) == ["pc", "sign"]
    assert set(zip(df["pc"], df["sign"], df["list"].astype(str))) == {
        (1, "+", "PC1+"),
        (1, "-", "PC1-"),
    }
    assert (df["N"] == 5).all()  # background: the annotated HVGs only
    assert df.set_index("set_id")["K"].to_dict() == {"S": 3, "T": 2}
    plus = df.query("sign == '+'").set_index("set_id")
    assert plus.loc["S", "n"] == 3 and plus.loc["S", "k"] == 3
    assert sorted(plus.loc["S", "genes"]) == sorted(up)
    minus = df.query("sign == '-'").set_index("set_id")
    assert minus.loc["T", "n"] == 2  # the unannotated down[2] is not counted
    assert minus.loc["T", "k"] == 2 and minus.loc["S", "k"] == 0
    assert "pc_enrichment" in adata.uns and "enrichment" not in adata.uns


def test_select_pcs_feeds_neighbors(adata):
    key = select_pcs(adata, [5, 1, 3])
    assert key == "X_pca_pcs_1_3_5"
    np.testing.assert_array_equal(adata.obsm[key], adata.obsm["X_pca"][:, [0, 2, 4]])
    assert adata.uns["pc_subsets"] == {key: {"pcs": [1, 3, 5], "source": "X_pca"}}
    assert key not in adata.uns
    neighbors(adata, use_rep=key, dims=(1, 3), n_neighbors=5)
    graph = adata.obsp["connectivities"].copy()
    neighbors(adata, use_rep=key, n_neighbors=5)  # default dims: all 3 columns
    assert (adata.obsp["connectivities"] != graph).nnz == 0
    assert adata.uns["neighbors"]["params"]["use_rep"] == key


@pytest.mark.parametrize(
    "pcs, name",
    [
        ([1, 2, 3, 4, 5, 7], "X_pca_pcs_1-5_7"),
        (3, "X_pca_pcs_3"),
        ([6, 1, 4], "X_pca_pcs_1_4_6"),
        (np.array([5, 4, 2, 1]), "X_pca_pcs_1-2_4-5"),
    ],
)
def test_select_pcs_key_names(adata, pcs, name):
    pca(adata, n_comps=8, mask_var="highly_variable")  # the fixture has 6
    assert select_pcs(adata, pcs) == name


def test_pc_subsets_coexist_and_drop(adata, tmp_path):
    a = select_pcs(adata, [1, 2, 3])
    assert select_pcs(adata, [3, 1, 2]) == a  # same set: same key
    b = select_pcs(adata, [2, 4])
    assert list(adata.uns["pc_subsets"]) == [a, b]
    assert adata.obsm[a].shape[1] == 3 and adata.obsm[b].shape[1] == 2

    adata.write_h5ad(tmp_path / "a.h5ad")
    back = anndata.read_h5ad(tmp_path / "a.h5ad")
    assert set(back.uns["pc_subsets"]) == {a, b}
    assert list(back.uns["pc_subsets"][b]["pcs"]) == [2, 4]
    assert back.uns["pc_subsets"][b]["source"] == "X_pca"
    neighbors(back, use_rep=b, n_neighbors=5)  # default dims after reading

    copy = back.copy()
    drop_pc_subset(back, a)
    assert a not in back.obsm and list(back.uns["pc_subsets"]) == [b]
    assert a in copy.obsm and a in copy.uns["pc_subsets"]
    drop_pc_subset(back, b)
    assert b not in back.obsm and "pc_subsets" not in back.uns
    with pytest.raises(KeyError):
        drop_pc_subset(back, b)
    with pytest.raises(KeyError):
        drop_pc_subset(back, "X_pca")
    assert "X_pca" in back.obsm


def test_neighbors_default_dims_unchanged_for_x_pca():
    rng = np.random.default_rng(1)
    a = anndata.AnnData(rng.normal(size=(60, 30)).astype(np.float32))
    pca(a, n_comps=15)
    neighbors(a, n_neighbors=5)
    ten = a.obsp["distances"].copy()
    neighbors(a, dims=(1, 10), n_neighbors=5)
    assert (a.obsp["distances"] != ten).nnz == 0
    neighbors(a, dims=(1, 15), n_neighbors=5)
    assert (a.obsp["distances"] != ten).nnz > 0


def test_select_pcs_validates(adata):
    with pytest.raises(ValueError, match="out of range"):
        select_pcs(adata, [1, 7])
    with pytest.raises(ValueError, match="repeated"):
        select_pcs(adata, [1, 1])
    with pytest.raises(ValueError, match="empty"):
        select_pcs(adata, [])
    with pytest.raises(ValueError, match="differ"):
        select_pcs(adata, [1], key_added="X_pca")
    with pytest.raises(ValueError, match="run sclab.preprocess.pca"):
        select_pcs(adata, [1], key="X_nope")
