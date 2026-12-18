import pandas as pd
import pytest

from sclab.utils import gene_id_kind

CLASSES = {
    "Ensembl": ["ENSG00000141510", "ENSMUSG00000059552.4", "ENSDART00000012345"],
    "Entrez": ["7157", "22059", "1"],
    "FlyBase": ["FBgn0000008", "FBgn0261573"],
    "WormBase": ["WBGene00000001", "WBGene00006789"],
    "MGI": ["MGI:98834", "MGI:1100000"],
    "HGNC": ["HGNC:11998", "HGNC:5"],
    "Arabidopsis AGI": ["AT1G01010", "ATCG00500", "AT3G18780.1"],
    "yeast systematic": ["YAL001C", "YDR342W", "YAL067W-A"],
    "RefSeq": ["NM_000546", "NR_046018.2", "XM_011520005.3"],
    "locus tags": [
        "TGME49_233460",
        "TGGT1_209010",
        "PF3D7_0102200",
        "PBANKA_0100100",
        "Tb927.1.100",
        "LmjF.01.0010",
        "SPAC1002.01",
        "b0001_001",
    ],
}
SYMBOLS = [
    "TP53",
    "C1orf112",
    "MT-CO1",
    "RP11-34P13.7",
    "LINC00115",
    "AL627309.1",
    "AC004556.1",
    "Gm12345",
    "4930562F07Rik",
    "Actb",
    "HLA-DRB1",
    "Hist1h2ba",
    "mt-Nd1",
]


@pytest.mark.parametrize("pattern", CLASSES)
def test_each_id_class(pattern):
    for name in CLASSES[pattern]:
        got = gene_id_kind([name] * 5)
        kind = "ensembl" if pattern == "Ensembl" else "id"
        assert got == {"kind": kind, "share": 1.0, "pattern": pattern}, name


@pytest.mark.parametrize("name", SYMBOLS)
def test_symbols_stay_symbols(name):
    assert gene_id_kind([name]) == {"kind": "symbol", "share": 1.0, "pattern": None}


def test_barnyard_prefixes_are_ensembl():
    names = ["GRCh38_ENSG00000141510", "mm10___ENSMUSG00000059552", "hg19_ENSG00000000003"]
    assert gene_id_kind(names)["kind"] == "ensembl"


def test_parasite_locus_tags_and_index_input():
    toxo = pd.Index([f"TGME49_{200000 + i}" for i in range(100)])
    assert gene_id_kind(toxo) == {"kind": "id", "share": 1.0, "pattern": "locus tags"}
    plasmo = pd.Index([f"PF3D7_{i:07d}" for i in range(1000, 1100)])
    assert gene_id_kind(plasmo)["pattern"] == "locus tags"


def test_majority_mixed_and_shares():
    ids = [f"ENSG{i:011d}" for i in range(30)]
    syms = [f"GENE{i}X" for i in range(70)]
    assert gene_id_kind(ids + syms) == {"kind": "symbol", "share": 0.7, "pattern": None}
    assert gene_id_kind(syms[:20] + ids)["kind"] == "ensembl"
    half = gene_id_kind(ids[:20] + [f"TGME49_{i + 100000}" for i in range(20)] + syms[:40])
    assert half["kind"] == "mixed" and half["share"] == 0.5 and half["pattern"] is None
    # ensembl and other ids together are the majority
    ids_mix = ids[:20] + [f"TGME49_{i + 100000}" for i in range(20)] + syms[:30]
    got = gene_id_kind(ids_mix)
    assert got["kind"] == "id" and got["share"] == pytest.approx(40 / 70)


def test_human_symbols_with_some_clone_names_stay_symbols():
    names = [f"GENE{i}X" for i in range(80)] + [f"AL{600000 + i}.1" for i in range(20)]
    assert gene_id_kind(names)["kind"] == "symbol"


def test_sample_is_deterministic_and_evenly_spaced():
    names = [f"ENSG{i:011d}" for i in range(500)] + [f"G{i}x" for i in range(500)]
    a = gene_id_kind(names, sample=100)
    assert a == gene_id_kind(names, sample=100)
    assert a["kind"] == "mixed" and a["share"] == 0.5
    # all names are used when there are fewer than sample
    assert gene_id_kind(names, sample=5000)["share"] == 0.5


def test_empty():
    assert gene_id_kind([]) == {"kind": "mixed", "share": 0.0, "pattern": None}
    assert gene_id_kind(pd.Index([], dtype=str))["kind"] == "mixed"
