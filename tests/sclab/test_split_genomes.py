"""Genome prefixes of combined references: detect_prefixes, find_genome,
split_genomes, and attach_gene_info on the columns they write (synthetic)."""

import json
import time

import anndata
import numpy as np
import pandas as pd
import pytest

from sclab import genomes
from sclab.genomes import detect_prefixes, find_genome
from sclab.io import read_adata
from sclab.tools.annotate import attach_gene_info, split_genomes

HUMAN = {"genome": "builtin:GRCh38", "code": "Homo_sapiens.GRCh38"}
MOUSE = {"genome": "builtin:GRCm38", "code": "Mus_musculus.GRCm38"}


def listed(values) -> list:
    return [None if pd.isna(v) else v for v in values]


def ensg(n, start=1):
    return [f"ENSG{i:011d}" for i in range(start, start + n)]


def ensmusg(n):
    return [f"ENSMUSG{i:011d}" for i in range(1, n + 1)]


def symbols(n, seed=0):
    """Distinct symbol-like names (``ABCD12``)."""
    rng = np.random.default_rng(seed)
    letters = np.array(list("ABCDEFGHIKLMNPRSTVWXYZ"))
    out = []
    while len(out) < n:
        s = "".join(rng.choice(letters, rng.integers(3, 6))) + str(rng.integers(1, 30))
        if s not in out:
            out.append(s)
    return out


def cellranger(n_human=300, n_mouse=200):
    return [f"GRCh38_{x}" for x in ensg(n_human)] + [
        f"mm10___{x}" for x in ensmusg(n_mouse)
    ]


def cellranger_var(n_human=300, n_mouse=200):
    return pd.DataFrame(
        {"genome": pd.Categorical(["GRCh38"] * n_human + ["mm10"] * n_mouse)},
        index=cellranger(n_human, n_mouse),
    )


def rows(items):
    return [(r["prefix"], r["genome"], r["n"], r["how"], r["needs_split"]) for r in items]


# -- detect_prefixes ------------------------------------------------------------


def test_cellranger_with_a_genome_column():
    var = cellranger_var()
    got = detect_prefixes(var.index, var=var)
    assert rows(got) == [
        ("GRCh38_", "builtin:GRCh38", 300, "genome column", True),
        ("mm10___", "builtin:GRCm38", 200, "genome column", True),
    ]
    assert [r["column"] for r in got] == ["genome", "genome"]
    assert [r["column"] for r in detect_prefixes(var.index)] == [None, None]
    assert got[0]["examples"] == ["GRCh38_ENSG00000000001", "GRCh38_ENSG00000000002",
                                  "GRCh38_ENSG00000000003"]  # fmt: skip


def test_cellranger_without_a_genome_column():
    got = detect_prefixes(cellranger())
    assert rows(got) == [
        ("GRCh38_", "builtin:homo-sapiens-ensembl", 300, "id pattern", True),
        ("mm10___", "builtin:mus-musculus-ensembl", 200, "id pattern", True),
    ]


def test_handmade_prefixes_by_id_pattern_and_reference():
    names = [f"Pf_PF3D7_{i:07d}" for i in range(150)] + ["Pf_PF3D7_API04900"]
    names += [f"Hs-{x}" for x in ensg(250)]
    got = detect_prefixes(names)
    assert rows(got) == [
        ("Hs-", "builtin:homo-sapiens-ensembl", 250, "id pattern", True),
        ("Pf_", "builtin:3D7", 151, "id pattern", True),  # API04900: no id, same prefix
    ]
    registry = {"references": [{"id": "hs-pf", "name": "Human + Pf", "components": [
        {"genome": "builtin:GRCh38"}, {"genome": "builtin:3D7"}]}]}  # fmt: skip
    got = detect_prefixes(names, registry, reference="hs-pf")
    assert [(r["prefix"], r["genome"]) for r in got] == [
        ("Hs-", "builtin:GRCh38"), ("Pf_", "builtin:3D7")
    ]  # fmt: skip


def test_arbitrary_prefixes_by_common_prefix():
    names = [f"TG_{s}" for s in symbols(200, 1)] + [f"HS_{s}" for s in symbols(600, 2)]
    got = detect_prefixes(names)
    assert rows(got) == [
        ("HS_", None, 600, "common prefix", True),
        ("TG_", None, 200, "common prefix", True),
    ]


def test_unprefixed_gives_one_row():
    for names in (ensg(500), [f"PF3D7_{i:07d}" for i in range(500)]):
        (row,) = detect_prefixes(names)
        assert row == {"prefix": "", "genome": None, "n": 500, "how": "none",
                       "examples": names[:3], "needs_split": False,
                       "column": None}  # fmt: skip
    assert detect_prefixes([]) == []
    var = pd.DataFrame({"genome": ["GRCh38"] * 3}, index=ensg(3))  # one genome, clean
    assert rows(detect_prefixes(var.index, var=var)) == [("", None, 3, "none", False)]


def human_symbols() -> list[str]:
    """A realistic human gene-symbol list: families and locus names with
    separators, none of them a genome prefix."""
    names = symbols(3000, 3)
    names += [f"MT-{x}" for x in ("CO1", "CO2", "CO3", "ND1", "ND2", "ND3", "ND4",
                                  "ND4L", "ND5", "ND6", "CYB", "ATP6", "ATP8")]  # fmt: skip
    names += [f"RPL{i}" for i in range(3, 41)] + [f"RPS{i}" for i in range(2, 30)]
    names += [f"HLA-{x}" for x in ("A", "B", "C", "E", "F", "G", "DRA", "DRB1",
                                   "DQA1", "DQB1", "DPA1", "DPB1")]  # fmt: skip
    names += [f"RP11-{i}{'ABCDEFGHIJKLMNOP'[i % 16]}{i % 23}.{i % 7}" for i in range(400)]
    names += [f"CTD-{2000 + i}K{i % 20}.1" for i in range(60)]
    names += [f"{s}-AS1" for s in symbols(300, 4)] + ["MIR4435-2HG", "SNORD115-1"]
    names += [f"KRTAP{i}-{j}" for i in range(1, 6) for j in range(1, 6)]
    return names


def test_human_symbols_give_no_prefixes():
    names = human_symbols()
    assert rows(detect_prefixes(names)) == [("", None, len(names), "none", False)]


def test_symbol_stems_are_not_prefixes_even_when_frequent():
    # MT- / HLA- tails: short; a family's tails repeat; locus numbers: digits
    names = symbols(300, 5)
    names += [f"MT-{x}" for x in ("CO1", "CO2", "ND1", "ND2", "A", "B")] * 1
    names += [f"HLA-{x}{i}" for i in range(20) for x in "AB"]  # 40 short tails
    names += [f"cgd{c}_{i * 10}" for c in range(1, 4) for i in range(30)]
    assert rows(detect_prefixes(names)) == [("", None, len(names), "none", False)]


def _best(fn, n=3):
    times = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return min(times)


def test_detect_is_fast_on_60k_genes():
    """Best of 5 (other test workers load the machine): ~0.5 s, ~0.02 s and
    ~0.07 s here when idle."""
    mixed = cellranger(30_000, 30_000)
    clean = ensg(60_000)  # the app's check on load: no split needed
    symbol_like = (human_symbols() * 15)[:60_000]
    times = [_best(lambda x=x: detect_prefixes(x), 5) for x in (mixed, clean, symbol_like)]
    # generous bounds: the full suite runs 6 workers; idle targets are ~10x lower
    assert times[0] < 3.0 and times[1] < 1.0 and times[2] < 1.0, times


def test_find_genome_by_id_code_name_alias_and_build():
    assert find_genome("builtin:3D7")["id"] == "builtin:3D7"
    assert find_genome("Pfalciparum3D7")["id"] == "builtin:3D7"
    assert find_genome("TgondiiME49")["id"] == "builtin:ME49"
    assert find_genome("Homo_sapiens.GRCh38")["id"] == "builtin:GRCh38"
    assert find_genome("GRCh38")["id"] == "builtin:GRCh38"
    assert find_genome("HsapiensGRCh38")["id"] == "builtin:GRCh38"
    assert find_genome("Mus_musculus.GRCm38")["id"] == "builtin:GRCm38"
    assert find_genome("MmusculusGRCm38")["id"] == "builtin:GRCm38"
    assert find_genome("mm10")["id"] == "builtin:GRCm38"
    assert find_genome("nope") is None
    user = {"organisms": [{"id": "o", "name": "Fooia barii"}],
            "genomes": [{"id": "g", "name": "FB1", "organism": "o"}]}  # fmt: skip
    assert find_genome("Fooia_barii.FB1", user)["id"] == "g"


# -- split_genomes --------------------------------------------------------------


def cellranger_adata(**kw):
    var = cellranger_var(**kw)
    return anndata.AnnData(np.ones((2, len(var)), dtype=np.float32), var=var)


def test_split_writes_ids_codes_and_a_record():
    adata = cellranger_adata(n_human=3, n_mouse=2)
    summary = split_genomes(adata, {"GRCh38_": HUMAN, "mm10___": MOUSE})
    var = adata.var
    assert var["gene_id"].tolist() == ensg(3) + ensmusg(2)
    assert isinstance(var["gene_genome"].dtype, pd.CategoricalDtype)
    assert listed(var["gene_genome"]) == ["Homo_sapiens.GRCh38"] * 3 + [
        "Mus_musculus.GRCm38"
    ] * 2
    assert var.index.tolist() == cellranger(3, 2)  # var_names unchanged
    assert summary["rows"] == [
        {"prefix": "GRCh38_", "target": HUMAN, "n": 3},
        {"prefix": "mm10___", "target": MOUSE, "n": 2},
    ]
    assert summary["counts"] == {"Homo_sapiens.GRCh38": 3, "Mus_musculus.GRCm38": 2}
    assert (summary["n_unmapped"], summary["n_extra"], summary["total"]) == (0, 0, 5)
    assert summary["duplicates"] == {"n": 0, "examples": []}
    assert summary["added"] == ["gene_id", "gene_genome", "gene_name"]
    assert summary["name_column"] == "gene_name"
    assert var["gene_name"].tolist() == var["gene_id"].tolist()
    record = json.loads(adata.uns["sclab"]["split_genomes"])
    assert record["prefixes"] == {"GRCh38_": HUMAN, "mm10___": MOUSE}
    assert record["rows"] == summary["rows"] and record["genome_column"] is None

    by_column = cellranger_adata(n_human=3, n_mouse=2)
    split_genomes(by_column, {"GRCh38_": HUMAN, "mm10___": MOUSE}, genome_column="genome")
    pd.testing.assert_frame_equal(by_column.var, var)


def test_split_targets_not_a_prefix_extra_and_unprefixed():
    names = ["Hs-A1", "Hs-A2", "Pf_B1", "tg-GFP", "plain"]
    adata = anndata.AnnData(np.ones((1, 5), dtype=np.float32),
                            var=pd.DataFrame(index=names))  # fmt: skip
    prefixes = {"Hs-": {"genome": None, "code": "Hs"}, "Pf_": None, "tg-": "extra",
                "": {"genome": None, "code": "Other"}}  # fmt: skip
    preview = split_genomes(adata, prefixes, inplace=False)
    assert "gene_id" not in adata.var and "sclab" not in adata.uns
    assert preview["var"]["gene_id"].tolist() == ["A1", "A2", "Pf_B1", "GFP", "plain"]
    assert listed(preview["var"]["gene_genome"]) == ["Hs", "Hs", None, "extra", "Other"]
    assert preview["counts"] == {"Hs": 2, "Other": 1, "extra": 1}
    assert (preview["n_unmapped"], preview["n_extra"]) == (1, 1)
    assert [r["n"] for r in preview["rows"]] == [2, 1, 1, 1]


def test_split_name_column_strips_mapped_prefixes_only():
    names = ["Hs-A1", "Pf_B1", "tg-GFP", "plain", "marker"]
    var = pd.DataFrame({"gene_id": [None, None, None, None, "from-file"],
                        "gene_genome": pd.Categorical([None] * 4 + ["extra"])},
                       index=names)  # fmt: skip
    adata = anndata.AnnData(np.ones((1, 5), dtype=np.float32), var=var)
    prefixes = {"Hs-": {"genome": None, "code": "Hs"}, "Pf_": None, "tg-": "extra"}
    summary = split_genomes(adata, prefixes, on_conflict="replace")
    # unmapped / "not a prefix" keep their names; the file's extra its id only
    assert adata.var["gene_name"].tolist() == ["A1", "Pf_B1", "GFP", "plain", "marker"]
    assert adata.var["gene_id"].tolist() == ["A1", "Pf_B1", "GFP", "plain", "from-file"]
    assert summary["name_column"] == "gene_name" and "gene_name" in summary["added"]
    record = json.loads(adata.uns["sclab"]["split_genomes"])
    assert record["name_column"] is True
    assert record["added"] == ["gene_id", "gene_genome", "gene_name"]

    off = cellranger_adata(n_human=1, n_mouse=1)
    summary = split_genomes(off, {"GRCh38_": HUMAN}, name_column=False)
    assert "gene_name" not in off.var and summary["name_column"] is None
    assert summary["added"] == ["gene_id", "gene_genome"]
    assert json.loads(off.uns["sclab"]["split_genomes"])["name_column"] is False
    preview = split_genomes(cellranger_adata(n_human=1, n_mouse=1), {"mm10___": MOUSE},
                            inplace=False)  # fmt: skip
    assert preview["var"]["gene_name"].tolist() == ["GRCh38_ENSG00000000001",
                                                    "ENSMUSG00000000001"]  # fmt: skip


@pytest.mark.parametrize(
    "column", ["gene_name", "symbol", "gene_symbols", "Name", "feature_name"]
)
@pytest.mark.parametrize("on_conflict", ["error", "replace"])
def test_split_keeps_an_existing_name_column(column, on_conflict):
    adata = cellranger_adata(n_human=1, n_mouse=1)
    adata.var[column] = ["TP53", "Trp53"]
    summary = split_genomes(adata, {"GRCh38_": HUMAN, "mm10___": MOUSE},
                            on_conflict=on_conflict)  # fmt: skip
    assert summary["name_column"] == f"kept existing {column}"
    assert summary["added"] == ["gene_id", "gene_genome"]
    assert adata.var[column].tolist() == ["TP53", "Trp53"]
    assert column == "gene_name" or "gene_name" not in adata.var
    # the file's gene_name stays the file's: a second split keeps it too
    again = split_genomes(adata, {"GRCh38_": HUMAN}, on_conflict="replace")
    assert again["name_column"] == f"kept existing {column}"
    assert adata.var[column].tolist() == ["TP53", "Trp53"]


def test_split_own_gene_name_follows_on_conflict():
    adata = cellranger_adata(n_human=1, n_mouse=1)
    split_genomes(adata, {"GRCh38_": HUMAN})
    assert adata.var["gene_name"].tolist() == ["ENSG00000000001",
                                               "mm10___ENSMUSG00000000001"]  # fmt: skip
    del adata.var["gene_id"], adata.var["gene_genome"]  # only gene_name left
    with pytest.raises(ValueError, match=r"already has \['gene_name'\]"):
        split_genomes(adata, {"GRCh38_": HUMAN, "mm10___": MOUSE})
    skipped = split_genomes(adata, {"mm10___": MOUSE}, on_conflict="skip")
    assert skipped["added"] == [] and "gene_id" not in adata.var
    replaced = split_genomes(adata, {"GRCh38_": HUMAN, "mm10___": MOUSE},
                             on_conflict="replace")  # fmt: skip
    assert replaced["name_column"] == "gene_name"
    assert adata.var["gene_name"].tolist() == ["ENSG00000000001", "ENSMUSG00000000001"]
    # name_column=False leaves the old one as it is
    split_genomes(adata, {"GRCh38_": HUMAN}, name_column=False, on_conflict="replace")
    assert adata.var["gene_name"].tolist() == ["ENSG00000000001", "ENSMUSG00000000001"]


def test_split_conflicts_keep_extra_tags_and_warn_on_duplicates():
    names = ["GRCh38_X1", "mm10___X1", "GFP"]
    var = pd.DataFrame({"gene_id": ["a", "b", "GFP"],
                        "gene_genome": pd.Categorical([None, None, "extra"]),
                        "gene_extra_flag": [None, None, "marker"]}, index=names)  # fmt: skip
    adata = anndata.AnnData(np.ones((1, 3), dtype=np.float32), var=var)
    prefixes = {"GRCh38_": HUMAN, "mm10___": MOUSE, "": HUMAN}
    with pytest.raises(ValueError, match=r"already has \['gene_id', 'gene_genome'\]"):
        split_genomes(adata, prefixes)
    with pytest.warns(UserWarning, match="2 genes share a gene_id"):
        skipped = split_genomes(adata, prefixes, on_conflict="skip")
    assert skipped["added"] == [] and adata.var["gene_id"].tolist() == ["a", "b", "GFP"]
    with pytest.warns(UserWarning):
        s = split_genomes(adata, prefixes, on_conflict="replace")
    assert adata.var["gene_id"].tolist() == ["X1", "X1", "GFP"]
    assert listed(adata.var["gene_genome"]) == [HUMAN["code"], MOUSE["code"], "extra"]
    assert s["duplicates"] == {"n": 2, "examples": ["X1"]} and s["n_extra"] == 1
    record = json.loads(adata.uns["sclab"]["split_genomes"])
    assert record["duplicates"] == s["duplicates"]


@pytest.mark.parametrize("target", [None, {"genome": None, "code": "Tg"}])
def test_split_replace_undoes_a_splits_extra_not_the_files(target):
    names = ["GRCh38_X1", "tg-GFP", "tg-marker"]
    var = pd.DataFrame(
        {
            "gene_id": ["X1", "GFP", "from-file"],
            "gene_genome": pd.Categorical([None, None, "extra"]),
            "gene_extra_flag": [None, None, "marker"],
        },
        index=names,
    )
    adata = anndata.AnnData(np.ones((1, 3), dtype=np.float32), var=var)
    split_genomes(adata, {"GRCh38_": HUMAN, "tg-": "extra"}, on_conflict="replace")
    assert listed(adata.var["gene_genome"]) == [HUMAN["code"], "extra", "extra"]
    assert adata.var["gene_id"].tolist() == ["X1", "GFP", "from-file"]
    assert adata.var["gene_extra_flag"].notna().tolist() == [False, False, True]

    new = {"GRCh38_": HUMAN, "tg-": target}
    assert split_genomes(adata, new, on_conflict="skip")["n_extra"] == 2
    split_genomes(adata, new, on_conflict="replace")
    code = target and target["code"]
    assert listed(adata.var["gene_genome"]) == [HUMAN["code"], code, "extra"]
    gfp = "GFP" if target else "tg-GFP"
    assert adata.var["gene_id"].tolist() == ["X1", gfp, "from-file"]


def test_split_replace_undoes_an_extra_split_by_genome_column():
    adata = cellranger_adata(n_human=1, n_mouse=1)
    split_genomes(adata, {"mm10___": "extra"}, genome_column="genome")
    split_genomes(adata, {"mm10___": MOUSE}, on_conflict="replace")
    assert listed(adata.var["gene_genome"]) == [None, MOUSE["code"]]


def test_split_plain_string_targets():
    adata = cellranger_adata(n_human=2, n_mouse=1)
    prefixes = {"GRCh38_": "HsapiensGRCh38", "mm10___": "MyMouse"}
    summary = split_genomes(adata, prefixes)
    targets = {"GRCh38_": {"genome": "builtin:GRCh38", "code": "HsapiensGRCh38"},
               "mm10___": {"genome": None, "code": "MyMouse"}}  # fmt: skip
    assert [r["target"] for r in summary["rows"]] == list(targets.values())
    assert summary["counts"] == {"HsapiensGRCh38": 2, "MyMouse": 1}
    assert json.loads(adata.uns["sclab"]["split_genomes"])["prefixes"] == targets


@pytest.mark.parametrize(
    "value, match",
    [
        ("", "must be"),
        (3, "must be"),
        ({"code": "Hs"}, "must be"),
        ({"genome": None, "code": ""}, "must be"),
        ({"genome": None, "code": "extra"}, "reserved"),
    ],
)
def test_split_refuses_bad_targets(value, match):
    adata = cellranger_adata(n_human=2, n_mouse=1)
    with pytest.raises(ValueError, match=match):
        split_genomes(adata, {"GRCh38_": value})
    with pytest.raises(ValueError, match="on_conflict"):
        split_genomes(adata, {}, on_conflict="keep_both")


def barnyard_adata():
    """Cell Ranger barnyard read with symbols as var_names: ``gene_ids``
    prefixed as they are; CD3E in both genomes."""
    names = ["GRCh38_CD3E", "GRCh38_ACTB", "mm10___CD3E", "mm10___Gapdh"]
    ids = ["GRCh38_ENSG00000198851", "GRCh38_ENSG00000075624",
           "mm10___ENSMUSG00000032093", "mm10___ENSMUSG00000057666"]  # fmt: skip
    var = pd.DataFrame({"gene_ids": ids, "feature_types": "Gene Expression",
                        "genome": pd.Categorical(["GRCh38"] * 2 + ["mm10"] * 2)},
                       index=names)  # fmt: skip
    return anndata.AnnData(np.ones((2, 4), dtype=np.float32), var=var)


BARNYARD = {"GRCh38_": HUMAN, "mm10___": MOUSE}


@pytest.mark.parametrize("lazy", [False, True])
def test_split_after_read_adata_keeps_the_symbols(tmp_path, lazy):
    path = tmp_path / "barnyard.h5ad"
    barnyard_adata().write_h5ad(path)
    adata = read_adata(path, lazy=lazy)
    names = barnyard_adata().var_names.tolist()
    assert adata.var_names.tolist() == barnyard_adata().var["gene_ids"].tolist()
    assert adata.var["gene_symbols"].tolist() == names
    assert not isinstance(adata.var["gene_symbols"].dtype, pd.CategoricalDtype)
    split_genomes(adata, BARNYARD)
    assert adata.var["gene_id"].tolist() == [
        "ENSG00000198851", "ENSG00000075624",
        "ENSMUSG00000032093", "ENSMUSG00000057666"]  # fmt: skip
    assert adata.var["gene_name"].tolist() == ["CD3E", "ACTB", "CD3E", "Gapdh"]


@pytest.mark.parametrize(
    "index, columns",
    [
        (["A", "B"], {}),  # no gene_ids
        (["A", "B"], {"gene_ids": ["i1", "i2"], "gene_symbols": ["x", "y"]}),
        (["A", "B"], {"gene_ids": ["i1", "i2"], "symbol": ["A", "B"]}),
        (["0", "1"], {"gene_ids": ["i1", "i2"]}),  # a default index
    ],
)
def test_read_adata_adds_no_gene_symbols(tmp_path, index, columns):
    path = tmp_path / "x.h5ad"
    var = pd.DataFrame(columns, index=index)
    anndata.AnnData(np.ones((2, 2), dtype=np.float32), var=var).write_h5ad(path)
    var = read_adata(path).var
    assert list(var.columns) == [c for c in columns if c != "gene_ids"]
    assert var.index.tolist() == columns.get("gene_ids", index)
    if "gene_symbols" in columns:
        assert var["gene_symbols"].tolist() == columns["gene_symbols"]


def test_read_adata_other_var_names_adds_no_gene_symbols(tmp_path):
    path = tmp_path / "x.h5ad"
    var = pd.DataFrame({"feature_name": ["CD3E", "ACTB"]}, index=ensg(2))
    anndata.AnnData(np.ones((2, 2), dtype=np.float32), var=var).write_h5ad(path)
    var = read_adata(path, var_names="feature_name").var
    assert var.index.tolist() == ["CD3E", "ACTB"]
    assert list(var.columns) == []


@pytest.mark.parametrize("genome_column", [None, "genome"])
def test_split_ids_from_gene_ids_are_unique(genome_column):
    adata = barnyard_adata()
    summary = split_genomes(adata, BARNYARD, genome_column=genome_column)
    var = adata.var
    ids = adata.var["gene_ids"].str.split("_").str[-1].tolist()
    assert var["gene_id"].tolist() == ids
    assert ids == ["ENSG00000198851", "ENSG00000075624",
                   "ENSMUSG00000032093", "ENSMUSG00000057666"]  # fmt: skip
    assert var["gene_name"].tolist() == ["CD3E", "ACTB", "CD3E", "Gapdh"]
    assert listed(var["gene_genome"]) == [HUMAN["code"]] * 2 + [MOUSE["code"]] * 2
    assert var["gene_ids"].tolist()[0] == "GRCh38_ENSG00000198851"  # kept
    assert summary["duplicates"] == {"n": 0, "examples": []}
    assert (summary["id_column"], summary["n_id_fallback"]) == ("gene_ids", 0)
    assert summary["name_source"] is None and summary["name_column"] == "gene_name"
    record = json.loads(adata.uns["sclab"]["split_genomes"])
    assert record["id_column"] == "gene_ids" and record["n_id_fallback"] == 0
    assert record["duplicates"]["n"] == 0 and record["name_source"] is None
    explicit = barnyard_adata()
    split_genomes(explicit, BARNYARD, id_column="gene_ids")
    pd.testing.assert_frame_equal(explicit.var, var)


def test_split_id_column_none_is_the_names():
    old = barnyard_adata()
    with pytest.warns(UserWarning, match="2 genes share a gene_id"):
        summary = split_genomes(old, BARNYARD, id_column=None)
    assert old.var["gene_id"].tolist() == ["CD3E", "ACTB", "CD3E", "Gapdh"]
    assert old.var["gene_name"].tolist() == old.var["gene_id"].tolist()
    assert summary["duplicates"] == {"n": 2, "examples": ["CD3E"]}
    assert (summary["id_column"], summary["n_id_fallback"]) == (None, 0)
    # as before id_column: no gene_ids column, or one not prefixed as the names
    plain = barnyard_adata()
    plain.var["gene_ids"] = plain.var["gene_ids"].str.split("_").str[-1]
    with pytest.warns(UserWarning, match="share a gene_id"):
        auto = split_genomes(plain, BARNYARD)
    assert auto["id_column"] is None
    assert plain.var["gene_id"].tolist() == old.var["gene_id"].tolist()
    with pytest.raises(ValueError, match="id_column: adata.var has no column 'ids'"):
        split_genomes(barnyard_adata(), BARNYARD, id_column="ids")


def test_split_id_fallback_and_disagreements():
    adata = barnyard_adata()
    adata.var["gene_ids"] = ["GRCh38_ENSG00000198851", "ENSG00000075624",
                             "GRCh38_ENSG00000000001", None]  # fmt: skip
    with pytest.warns(UserWarning, match="1 genes' gene_ids prefix names another"):
        summary = split_genomes(adata, BARNYARD, id_column="gene_ids")
    # no prefix, another genome's, missing: from the names, counted
    assert adata.var["gene_id"].tolist() == ["ENSG00000198851", "ACTB", "CD3E", "Gapdh"]
    assert summary["n_id_fallback"] == 3 and summary["id_column"] == "gene_ids"
    # auto: most mapped genes lack the prefix, so not the id column
    again = barnyard_adata()
    again.var["gene_ids"] = adata.var["gene_ids"].tolist()
    with pytest.warns(UserWarning, match="share a gene_id"):
        assert split_genomes(again, BARNYARD)["id_column"] is None
    # a gene without a genome keeps its id as it is
    mixed = barnyard_adata()
    split_genomes(mixed, {"GRCh38_": HUMAN, "mm10___": None})
    assert mixed.var["gene_id"].tolist()[2:] == mixed.var["gene_ids"].tolist()[2:]


@pytest.mark.parametrize("column", ["gene_symbols", "feature_name"])
def test_split_name_from_a_prefixed_name_column(column):
    adata = cellranger_adata(n_human=2, n_mouse=1)  # ids as var_names
    adata.var[column] = ["GRCh38_CD3E", "TP53", "mm10___Cd3e"]  # TP53: no prefix
    summary = split_genomes(adata, {"GRCh38_": HUMAN, "mm10___": MOUSE})
    assert adata.var["gene_name"].tolist() == ["CD3E", "ENSG00000000002", "Cd3e"]
    assert adata.var[column].tolist() == ["GRCh38_CD3E", "TP53", "mm10___Cd3e"]
    assert adata.var["gene_id"].tolist() == ensg(2) + ensmusg(1)
    assert (summary["name_column"], summary["name_source"]) == ("gene_name", column)
    assert summary["added"] == ["gene_id", "gene_genome", "gene_name"]
    assert json.loads(adata.uns["sclab"]["split_genomes"])["name_source"] == column
    # never over the file's gene_name, even prefixed
    own = cellranger_adata(n_human=1, n_mouse=1)
    own.var["gene_name"] = ["GRCh38_CD3E", "mm10___Cd3e"]
    kept = split_genomes(own, {"GRCh38_": HUMAN, "mm10___": MOUSE},
                         on_conflict="replace")  # fmt: skip
    assert kept["name_column"] == "kept existing gene_name"
    assert own.var["gene_name"].tolist() == ["GRCh38_CD3E", "mm10___Cd3e"]


# -- attach_gene_info on the split / sclab-reads columns ------------------------


def table(ids, names):
    return pd.DataFrame({"symbol": names}, index=pd.Index(ids, name="gene_id"))


HUMAN_TABLE = table(ensg(2), ["TP53", "GAPDH"])  # the 3rd human gene is not in it
MOUSE_TABLE = table(ensmusg(2) + ensg(1), ["Trp53", "Gapdh", "HumanInMouse"])


def split_adata():
    adata = cellranger_adata(n_human=3, n_mouse=2)
    split_genomes(adata, {"GRCh38_": HUMAN, "mm10___": MOUSE})
    return adata


def test_attach_selects_a_genome_by_its_tag():
    adata = split_adata()
    s = attach_gene_info(adata, HUMAN_TABLE, genome=HUMAN["code"], columns=["symbol"])
    assert s["var_key"] == "gene_id"  # the default with sclab-reads' columns
    assert (s["n_selected"], s["selected_by"], s["matched"], s["total"]) == (
        3, "tag", 2, 3
    )  # fmt: skip
    assert "n_tagged" not in s and s["added"] == ["symbol"]  # gene_genome not re-tagged
    assert s["provenance"]["n_selected"] == 3 and s["provenance"]["n_extra"] == 0
    s = attach_gene_info(adata, MOUSE_TABLE, genome=MOUSE["code"], columns=["symbol"])
    assert (s["n_selected"], s["matched"]) == (2, 2)  # ENSG…01 is human's: not used
    assert listed(adata.var["symbol"]) == ["TP53", "GAPDH", None, "Trp53", "Gapdh"]
    assert listed(adata.var["gene_genome"]) == [HUMAN["code"]] * 3 + [MOUSE["code"]] * 2
    records = json.loads(adata.uns["sclab"]["gene_info"])
    assert set(records) == {HUMAN["code"], MOUSE["code"]}

    # key=None still matches var_names (prefixed here: nothing)
    s = attach_gene_info(split_adata(), HUMAN_TABLE, key=None, genome=HUMAN["code"])
    assert s["var_key"] is None and s["matched"] == 0


def test_attach_by_tag_with_aliases_marks_missing_genes_unknown():
    adata = split_adata()
    aliases = pd.DataFrame({"alias": ["OLD1"], "gene_id": [ensg(1)[0]],
                            "kind": ["old_id"], "source": ["x"]})  # fmt: skip
    s = attach_gene_info(adata, HUMAN_TABLE, genome=HUMAN["code"], aliases=aliases,
                         columns=["symbol"])  # fmt: skip
    assert s["status_counts"] == {"same": 2, "renamed": 0, "ambiguous": 0, "unknown": 1}
    assert listed(adata.var["gene_id_status"]) == ["same", "same", "unknown", None, None]


def test_attach_membership_mode_without_a_gene_genome_column():
    """dev114: no gene_genome column: the table's genes are handled and tagged."""
    names = ensg(3) + ensmusg(2)
    adata = anndata.AnnData(np.ones((1, 5), dtype=np.float32),
                            var=pd.DataFrame(index=names))  # fmt: skip
    s = attach_gene_info(adata, HUMAN_TABLE, genome="human", columns=["symbol"])
    assert (s["n_tagged"], s["n_conflict"]) == (2, 0) and "n_selected" not in s
    s = attach_gene_info(adata, MOUSE_TABLE, genome="mouse", columns=["symbol"])
    assert (s["n_tagged"], s["n_conflict"]) == (2, 1)  # ENSG…01: human's already
    assert s["var_key"] is None  # its own tags: var_names stay the key
    assert listed(adata.var["gene_genome"]) == ["human", "human", None, "mouse", "mouse"]


def reads_adata():
    """As sclab-reads writes it: clean gene_id, gene_genome codes, an extra."""
    var = pd.DataFrame(
        {
            "gene_id": ensg(2) + ["GFP"],
            "gene_genome": pd.Categorical([HUMAN["code"]] * 2 + ["extra"]),
            "gene_extra_flag": [None, None, "marker"],
        },
        index=["TP53-ish", "GAPDH-ish", "GFP"],
    )
    return anndata.AnnData(np.ones((1, 3), dtype=np.float32), var=var)


def test_attach_skips_extra_genes_and_counts_them():
    gfp = table(ensg(2) + ["GFP"], ["TP53", "GAPDH", "gfp-symbol"])
    adata = reads_adata()
    s = attach_gene_info(adata, gfp, columns=["symbol"])  # no genome=
    assert (s["var_key"], s["matched"], s["total"], s["n_extra"]) == ("gene_id", 2, 2, 1)
    assert listed(adata.var["symbol"]) == ["TP53", "GAPDH", None]
    adata = reads_adata()
    s = attach_gene_info(adata, gfp, genome=HUMAN["code"], columns=["symbol"])
    assert (s["n_selected"], s["n_extra"]) == (2, 1)
    assert s["provenance"]["n_extra"] == 1
    assert listed(adata.var["gene_genome"]) == [HUMAN["code"]] * 2 + ["extra"]
    with pytest.raises(ValueError, match="reserved"):
        attach_gene_info(adata, gfp, genome="extra")


def test_public_names():
    assert "detect_prefixes" in genomes.__all__ and "find_genome" in genomes.__all__
    import sclab.tools.annotate as annotate

    assert "split_genomes" in annotate.__all__
