import gzip
import io
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import pytest

from sclab import dataset_info as di
from sclab import genomes
from sclab._gene_annotation import guess_genomes, read_gene_annotation
from sclab.session import Session

T = "\t"

# -- guess_genomes as it was before sclab.genomes (0.5.0.dev84), frozen -------
_OLD_ID_PATTERNS = [
    (r"ENSG\d{6}", "ENSG", "Homo sapiens", None),
    (r"ENSMUSG\d", "ENSMUSG", "Mus musculus", None),
    (r"ENSRNOG\d", "ENSRNOG", "Rattus norvegicus", None),
    (r"ENSDARG\d", "ENSDARG", "Danio rerio", None),
    (r"ENSGALG\d", "ENSGALG", "Gallus gallus", None),
    (r"ENSSSCG\d", "ENSSSCG", "Sus scrofa", None),
    (r"ENSBTAG\d", "ENSBTAG", "Bos taurus", None),
    (r"ENSMMUG\d", "ENSMMUG", "Macaca mulatta", None),
    (r"ENSMFAG\d", "ENSMFAG", "Macaca fascicularis", None),
    (r"ENSPTRG\d", "ENSPTRG", "Pan troglodytes", None),
    (r"ENSCAFG\d", "ENSCAFG", "Canis lupus familiaris", None),
    (r"ENSXETG\d", "ENSXETG", "Xenopus tropicalis", None),
    (r"FBgn\d", "FBgn", "Drosophila melanogaster", None),
    (r"WBGene\d", "WBGene", "Caenorhabditis elegans", None),
    (r"AT[1-5CM]G\d{5}", "AT#G", "Arabidopsis thaliana", None),
    (r"Y[A-P][LR]\d{3}[WC]", "yeast ORF", "Saccharomyces cerevisiae", None),
    (r"PF3D7_\d", "PF3D7_", "Plasmodium falciparum", "3D7"),
    (r"PBANKA_\d", "PBANKA_", "Plasmodium berghei", "ANKA"),
    (r"PY17X_\d", "PY17X_", "Plasmodium yoelii", "17X"),
    (r"PVP01_\d", "PVP01_", "Plasmodium vivax", "P01"),
    (r"PKNH_\d", "PKNH_", "Plasmodium knowlesi", "H"),
    (r"TGME49_\d", "TGME49_", "Toxoplasma gondii", "ME49"),
    (r"TGGT1_\d", "TGGT1_", "Toxoplasma gondii", "GT1"),
    (r"LmjF\.\d", "LmjF.", "Leishmania major", "Friedlin"),
    (r"Tb927\.\d", "Tb927.", "Trypanosoma brucei", "TREU927"),
]
_OLD_ID_REGEX = (
    "(?<![A-Za-z0-9])(?:"
    + "|".join(f"(?P<p{i}>{p[0]})" for i, p in enumerate(_OLD_ID_PATTERNS))
    + ")"
)
_OLD_BUILDS = [
    (r"GRCh|hg\d", "Homo sapiens"),
    (r"GRCm|mm\d", "Mus musculus"),
    (r"mRatBN|Rnor|rn\d", "Rattus norvegicus"),
    (r"GRCz|danRer", "Danio rerio"),
    (r"GRCg|galGal|bGalGal", "Gallus gallus"),
    (r"BDGP|dm\d", "Drosophila melanogaster"),
    (r"WBcel|ce\d", "Caenorhabditis elegans"),
    (r"TAIR", "Arabidopsis thaliana"),
    (r"R64|sacCer", "Saccharomyces cerevisiae"),
    (r"Mmul|rheMac", "Macaca mulatta"),
]
_OLD_TAXIDS = {
    "9606": "Homo sapiens",
    "10090": "Mus musculus",
    "10116": "Rattus norvegicus",
    "7955": "Danio rerio",
    "9031": "Gallus gallus",
    "7227": "Drosophila melanogaster",
    "6239": "Caenorhabditis elegans",
    "3702": "Arabidopsis thaliana",
    "559292": "Saccharomyces cerevisiae",
    "4932": "Saccharomyces cerevisiae",
    "36329": "Plasmodium falciparum",
    "5811": "Toxoplasma gondii",
}
_OLD_CONFIDENCE = {"high": 0, "medium": 1, "low": 2}


def _old_build_organism(build):
    return next(
        (o for p, o in _OLD_BUILDS if re.match(p, build, flags=re.IGNORECASE)), None
    )


def old_guess_genomes(data):
    var = data.var if hasattr(data, "var_names") else data
    attrs = getattr(var, "attrs", {}) or {}
    records = []
    keys = ("genome-version", "genome-build")
    build_key = next((k for k in keys if attrs.get(k)), None)
    if build_key:
        build = attrs[build_key].split()[0]
        records.append((_old_build_organism(build), build, f"#!{build_key}", "high", 0))
    elif m := re.search(r"id=(\d+)", attrs.get("species", "")):
        if organism := _OLD_TAXIDS.get(m.group(1)):
            records.append((organism, None, "##species", "high", 0))
    if isinstance(var, pd.DataFrame):
        ids = [var.index.astype(str)]
        ids += [var[c].astype(str) for c in ("gene_ids", "gene_id") if c in var.columns]
        ids = pd.Series(np.concatenate([np.asarray(i) for i in ids]))
        if "genome" in var.columns:
            for g in pd.unique(var["genome"].dropna().astype(str)):
                records.append((_old_build_organism(g), g, "var['genome']", "high", 0))
    else:
        ids = pd.Series(list(data), dtype=object).astype(str)
    if len(ids):
        counts = ids.str.extract(_OLD_ID_REGEX).notna().sum()
        for i, (_, label, organism, genome) in enumerate(_OLD_ID_PATTERNS):
            if n := int(counts[f"p{i}"]):
                confidence = "medium" if n >= 0.05 * len(ids) else "low"
                records.append((organism, genome, f"{label} prefix", confidence, -n))
    records.sort(key=lambda r: (_OLD_CONFIDENCE[r[3]], r[4]))
    with_genome = {r[0] for r in records if r[1] is not None}
    out, seen = [], set()
    for organism, genome, evidence, confidence, _ in records:
        if (organism, genome) in seen or (genome is None and organism in with_genome):
            continue
        seen.add((organism, genome))
        out.append(
            {
                "organism": organism,
                "genome": genome,
                "evidence": evidence,
                "confidence": confidence,
            }
        )
    return out


# -- fixtures -----------------------------------------------------------------

TOXO_GFF3 = f"""##gff-version 3
##species https://www.ncbi.nlm.nih.gov/Taxonomy/Browser/wwwtax.cgi?id=5811
TGME49_chrIa{T}VEuPathDB{T}protein_coding_gene{T}9583{T}12001{T}.{T}-{T}.{T}ID=TGME49_200010;description=hypothetical protein
TGME49_chrIa{T}VEuPathDB{T}mRNA{T}9583{T}12001{T}.{T}-{T}.{T}ID=TGME49_200010-t26_1;Parent=TGME49_200010
TGME49_chrIa{T}VEuPathDB{T}protein_coding_gene{T}20000{T}25000{T}.{T}+{T}.{T}ID=TGME49_200020;Name=SRS29B
TGME49_chrIa{T}VEuPathDB{T}protein_coding_gene{T}30000{T}35000{T}.{T}+{T}.{T}ID=TGME49_201130
##FASTA
>x
ACGT
"""
ENSEMBL_GTF = f"""#!genome-build GRCh38.p14
#!genome-version GRCh38
1{T}havana{T}gene{T}11869{T}14409{T}.{T}+{T}.{T}gene_id "ENSG00000223972"; gene_name "DDX11L1";
1{T}havana{T}exon{T}11869{T}12227{T}.{T}+{T}.{T}gene_id "ENSG00000223972"; exon_number "1";
1{T}ensembl{T}gene{T}65419{T}71585{T}.{T}+{T}.{T}gene_id "ENSG00000186092"; gene_name "OR4F5";
"""


def write(path: Path, text: str, gz=False) -> Path:
    if gz:
        with gzip.open(path, "wt") as f:
            f.write(text)
    else:
        path.write_text(text)
    return path


def var_frame(index, attrs=None, **columns):
    df = pd.DataFrame(columns, index=pd.Index(index, dtype=object))
    df.attrs.update(attrs or {})
    return df


HUMAN = [f"ENSG{i:011d}" for i in range(60)]
MOUSE = [f"ENSMUSG{i:011d}" for i in range(40)]
COPY_ME49 = {
    "genomes": [
        {
            "id": "me49-copy",
            "name": "ME49 (copy)",
            "organism": "builtin:toxoplasma-gondii",
            "id_patterns": [{"prefix": "TGME49_"}],
        }
    ]
}


def regression_inputs(tmp_path):
    adata = anndata.AnnData(
        np.zeros((2, 100), dtype=np.float32),
        var=var_frame(
            [f"G{i}" for i in range(100)],
            gene_ids=[f"GRCh38_{g}" for g in HUMAN] + [f"mm10___{g}" for g in MOUSE],
            genome=["GRCh38"] * 60 + ["mm10"] * 40,
        ),
    )
    return {
        "human": HUMAN + ["Gapdh"],
        "mouse": MOUSE,
        "barnyard": [f"GRCh38_{g}" for g in HUMAN] + [f"mm10___{g}" for g in MOUSE],
        "barnyard adata": adata,
        "stray": HUMAN + MOUSE + ["FBgn0000001"],
        "chicken not human": [f"ENSGALG{i:011d}" for i in range(10)],
        "me49 gt1": ["TGME49_200010", "TGME49_200020", "TGGT1_200010"],
        "plasmodium": ["PF3D7_0100100", "PBANKA_0100100", "PY17X_01", "PVP01_1"],
        "trypanosomatids": ["LmjF.01.0010", "Tb927.1.100", "LmjF.x"],
        "AT#G": ["AT1G01010", "AT5G01010", "ATCG00010", "AT6G01010"],
        "yeast": ["YAL001C", "YPR200W", "YZL001C", "Q0010"],
        "symbols": ["Gapdh", "Actb"],
        "empty": [],
        "var genome": var_frame(
            ["a", "b", "c", "d"], genome=["GRCh38", "ME49", None, "WBcel235"]
        ),
        "ensembl gtf": read_gene_annotation(write(tmp_path / "e.gtf", ENSEMBL_GTF)),
        "toxo gff": read_gene_annotation(write(tmp_path / "t.gff", TOXO_GFF3)),
        "species yeast": var_frame(["YAL001C"], {"species": "x?id=559292"}),
        "species 3D7": var_frame(["x"], {"species": "x?id=36329"}),
        "species unknown": var_frame(["x"], {"species": "x?id=1"}),
        "unknown build": var_frame(["x"], {"genome-build": "ASM123 v2"}),
        "builds": var_frame(
            list("abcdefghij"),
            genome=[
                "hg19",
                "mm9",
                "Rnor_6.0",
                "danRer11",
                "galGal6",
                "dm6",
                "ce11",
                "TAIR10",
                "sacCer3",
                "rheMac10",
            ],  # fmt: skip
        ),
    }


# -- tests --------------------------------------------------------------------


def test_guess_genomes_unchanged_without_registry(tmp_path):
    for name, data in regression_inputs(tmp_path).items():
        old, new = old_guess_genomes(data), guess_genomes(data)
        assert json.dumps(new) == json.dumps(old), name


# ##species ids that resolved to nothing before every built-in had a taxon id
_NEW_TAXIDS = {
    "9823": "Sus scrofa",
    "9913": "Bos taurus",
    "9544": "Macaca mulatta",
    "9541": "Macaca fascicularis",
    "9598": "Pan troglodytes",
    "9615": "Canis lupus familiaris",
    "8364": "Xenopus tropicalis",
    "5821": "Plasmodium berghei",
    "5861": "Plasmodium yoelii",
    "5855": "Plasmodium vivax",
    "5850": "Plasmodium knowlesi",
    "5664": "Leishmania major",
    "5691": "Trypanosoma brucei",
    "5833": "Plasmodium falciparum",
}


@pytest.mark.parametrize("taxon_id, organism", _NEW_TAXIDS.items())
def test_guess_genomes_new_taxon_ids(taxon_id, organism):
    data = var_frame(["x"], {"species": f"x?id={taxon_id}"})
    assert old_guess_genomes(data) == []
    assert guess_genomes(data) == [
        {
            "organism": organism,
            "genome": None,
            "evidence": "##species",
            "confidence": "high",
        }
    ]


def test_guess_genomes_new_taxon_id_outranks_prefix():
    data = var_frame(["ENSSSCG00000000001"], {"species": "x?id=9823"})
    assert old_guess_genomes(data)[0]["evidence"] == "ENSSSCG prefix"
    (rec,) = guess_genomes(data, {})
    assert (rec["evidence"], rec["genome_id"]) == ("##species", None)


def test_taxon_alias_yields_to_exact_id():
    data = var_frame(["x"], {"species": "x?id=36329"})
    mine = {"organisms": [{"id": "o", "name": "Mine", "taxon_id": "36329"}]}
    assert guess_genomes(data, mine)[0]["organism"] == "Mine"


def test_presets_have_taxon_ids():
    for o in genomes.presets().organisms:
        assert o["taxon_id"] and o["taxon_id"].isdigit(), o["id"]


def test_guess_with_presets_registry_adds_genome_id(tmp_path):
    for name, data in regression_inputs(tmp_path).items():
        plain = guess_genomes(data)
        with_ids = guess_genomes(data, genomes.presets())
        assert [{k: v for k, v in r.items() if k != "genome_id"} for r in with_ids] == (
            plain
        ), name
        assert all("genome_id" in r for r in with_ids)
    found = guess_genomes(["TGME49_200010", "GRCh38_ENSG00000000001"], {})
    assert {r["genome_id"] for r in found} == {
        "builtin:ME49",
        "builtin:homo-sapiens-ensembl",
    }
    (rec,) = guess_genomes(var_frame(["a"], genome=["GRCh38"]), {})
    assert rec["genome_id"] == "builtin:GRCh38"
    (rec,) = guess_genomes(var_frame(["a"], {"species": "id=9606"}), {})
    assert rec["genome_id"] is None and rec["organism"] == "Homo sapiens"


def test_presets_schema():
    reg = genomes.presets()
    assert reg == genomes.presets() and reg is not genomes.presets()
    data = reg.to_dict()
    assert data["version"] == 1 and data["annotations"] == []
    for section, keys in [
        ("organisms", {"id", "name", "taxon_id", "strain", "source_kind"}),
        (
            "genomes",
            {
                "id",
                "name",
                "organism",
                "aliases",
                "build_regex",
                "id_patterns",
                "organism_level",
                "source",
                "organism_name",
                "taxon_id",
                "source_kind",
            },
        ),  # fmt: skip
    ]:
        ids = [e["id"] for e in data[section]]
        assert len(ids) == len(set(ids))
        for e in data[section]:
            assert set(e) == keys
            assert e["id"].startswith("builtin:") and e["source_kind"] == "preset"
    by_id = {g["id"]: g for g in data["genomes"]}
    assert by_id["builtin:GRCh38"]["organism"] == "builtin:homo-sapiens"
    assert by_id["builtin:GRCh38"]["taxon_id"] == "9606"
    assert by_id["builtin:ME49"]["id_patterns"] == [
        {"prefix": "TGME49_", "label": "TGME49_"}
    ]
    assert by_id["builtin:ME49"]["organism_level"] is False
    ensembl = by_id["builtin:homo-sapiens-ensembl"]
    assert ensembl["organism_level"] and ensembl["id_patterns"] == [
        {"regex": r"ENSG\d{6}", "label": "ENSG"}
    ]
    # regex only where a prefix is not equivalent
    regexes = {p["label"] for g in data["genomes"] for p in g["id_patterns"]
               if "regex" in p}  # fmt: skip
    assert regexes == {"ENSG", "AT#G", "yeast ORF"}


def test_load_partial_and_round_trip(tmp_path):
    partial = {
        "organisms": [{"id": "pb", "name": "Plasmodium berghei", "taxon_id": "5821"}],
        "genomes": [{"id": "anka2", "name": "ANKA v2", "organism": "pb"}],
        "annotations": [
            {"id": "pb68", "genome": "anka2", "release": "PlasmoDB 68", "url": "x"}
        ],
    }
    reg = genomes.load(partial)
    assert reg.organisms[0] == {
        "id": "pb", "name": "Plasmodium berghei", "taxon_id": "5821",
        "strain": None, "source_kind": "user",
    }  # fmt: skip
    assert reg.genomes[0]["organism_name"] == "Plasmodium berghei"
    assert reg.genomes[0]["taxon_id"] == "5821"
    assert reg.annotations[0] | {} == {
        "id": "pb68", "genome": "anka2", "release": "PlasmoDB 68", "date": None,
        "source": None, "url": "x", "table": None, "source_kind": "user",
        "genome_name": "ANKA v2", "organism_id": "pb", "taxon_id": "5821",
    }  # fmt: skip
    assert len(reg.genomes) == len(genomes.presets().genomes) + 1
    # organism-only rows, no taxon id
    alone = genomes.load({"organisms": [{"id": "o", "name": "O"}]}, presets=False)
    assert alone.genomes == () and alone.organisms[0]["taxon_id"] is None
    # JSON round trips: dict, string, path
    assert genomes.load(reg.to_dict()) == reg
    assert genomes.load(reg.to_json()) == reg
    path = tmp_path / "reg.json"
    path.write_text(json.dumps(partial))
    assert genomes.load(path) == reg == genomes.load(str(path))
    assert genomes.load(partial, presets=False).genomes == reg.genomes[:1]


def test_load_override_keeps_ids_and_kind():
    preset = next(o for o in genomes.presets().organisms
                  if o["id"] == "builtin:toxoplasma-gondii")  # fmt: skip
    renamed = {"id": "builtin:toxoplasma-gondii", "name": "T. gondii"}
    reg = genomes.load({"organisms": [renamed]})
    toxo = [o for o in reg.organisms if o["id"] == renamed["id"]]
    assert len(toxo) == 1 and toxo[0]["source_kind"] == "user"
    me49 = next(g for g in reg.genomes if g["id"] == "builtin:ME49")
    assert me49["organism_name"] == "T. gondii" and me49["taxon_id"] is None
    # an entry stored as is (e.g. by a step) stays a preset
    same = genomes.load({"organisms": [preset]})
    assert same == genomes.presets()


@pytest.mark.parametrize(
    "data, match",
    [
        ({"genomes": [{"id": "g", "name": "G", "organism": "nope"}]},
         "genomes entry 'g': unknown organism id 'nope'"),
        ({"annotations": [{"id": "a", "genome": "nope", "release": "1"}]},
         "annotations entry 'a': unknown genome id 'nope'"),
        ({"genomes": [{"id": "bad", "name": "B", "organism": "builtin:homo-sapiens",
                       "id_patterns": [{"regex": "ENS("}]}]},
         "genomes entry 'bad': invalid regex"),
        ({"genomes": [{"id": "bad", "name": "B", "organism": "builtin:homo-sapiens",
                       "build_regex": "["}]},
         "genomes entry 'bad': invalid build_regex"),
        ({"genomes": [{"id": "x", "name": "X", "organism": "builtin:homo-sapiens",
                       "id_patterns": [{"prefix": "A", "regex": "B"}]}]},
         "an id pattern is"),
        ({"organisms": [{"id": "o", "name": "O"}, {"id": "o", "name": "P"}]},
         "id listed twice"),
        ({"organisms": [{"id": "o", "name": "O", "taxid": "1"}]}, "unknown keys"),
        ({"organisms": [{"id": "o"}]}, "'name' must be non-empty str"),
        ({"version": 2}, "Unsupported genome registry version"),
    ],
)  # fmt: skip
def test_load_errors(data, match):
    with pytest.raises(ValueError, match=re.escape(match)):
        genomes.load(data)


def test_prefix_vs_regex():
    names = ["TGME49_200010", "GRCh38_TGME49_1", "XTGME49_1", "TGME49_API01", "a"]
    prefix = [{"prefix": "TGME49_"}]
    # a prefix: at the start (or after a non-alphanumeric), followed by a digit
    assert genomes.count_matches(prefix, names) == {"matched": 2, "total": 5}
    # prefixes are escaped: "." is a dot
    assert (
        genomes.count_matches([{"prefix": "Lm.F"}], ["LmjF1", "Lm.F1"])["matched"] == 1
    )
    regex = [{"regex": r"TGME49_[A-Z]"}]
    assert genomes.count_matches(regex, names) == {"matched": 1, "total": 5}


def test_user_copy_wins():
    ids = [f"TGME49_2{i:05d}" for i in range(20)]
    found = guess_genomes(ids, COPY_ME49)
    assert found == [
        {
            "organism": "Toxoplasma gondii",
            "genome": "ME49 (copy)",
            "evidence": "TGME49_ prefix",
            "confidence": "medium",
            "genome_id": "me49-copy",
        }
    ]
    assert guess_genomes(ids)[0]["genome"] == "ME49"  # without it: the built-in


def test_count_matches():
    reg = genomes.load(COPY_ME49)
    names = [f"TGME49_{i:06d}" for i in range(60_000)] + ["Actb"] * 218
    start = time.perf_counter()
    assert genomes.count_matches(reg.genomes[0], names) == {
        "matched": 60_000,
        "total": 60_218,
    }
    assert time.perf_counter() - start < 2
    assert genomes.count_matches({"id": "g"}, names)["matched"] == 0
    assert genomes.count_matches([], pd.Index(["a"])) == {"matched": 0, "total": 1}
    with pytest.raises(ValueError, match="invalid regex"):
        genomes.count_matches([{"regex": "("}], names)


@pytest.mark.parametrize("gz", [False, True])
def test_sniff_annotation(tmp_path, gz):
    toxo = write(tmp_path / f"t.gff{'.gz' if gz else ''}", TOXO_GFF3, gz=gz)
    expected = {
        "taxon_id": "5811",
        "build": None,
        "id_prefix": "TGME49_",
        "source": "VEuPathDB",
        "organism": "Toxoplasma gondii",
    }
    assert genomes.sniff_annotation(toxo) == expected
    gtf = write(tmp_path / f"e.gtf{'.gz' if gz else ''}", ENSEMBL_GTF, gz=gz)
    assert genomes.sniff_annotation(gtf) == {
        "taxon_id": None,
        "build": "GRCh38",
        "id_prefix": "ENSG",
        "source": "havana",
        "organism": "Homo sapiens",
    }
    # buffers: binary (gz or not), left open at their position; text
    buffer = io.BytesIO(toxo.read_bytes())
    assert genomes.sniff_annotation(buffer) == expected
    assert not buffer.closed and buffer.tell() == 0
    assert genomes.sniff_annotation(io.StringIO(TOXO_GFF3)) == expected
    # an unknown taxon id: no organism
    other = write(tmp_path / "o.gff", TOXO_GFF3.replace("id=5811", "id=1"))
    assert "organism" not in genomes.sniff_annotation(other)
    user = {"organisms": [{"id": "x", "name": "Mine", "taxon_id": "1"}]}
    assert genomes.sniff_annotation(other, registry=user)["organism"] == "Mine"


def test_sniff_reads_only_the_head(tmp_path):
    rows = "".join(
        f"c{T}src{T}gene{T}1{T}2{T}.{T}+{T}.{T}ID=Smp_{i:06d}\n" for i in range(5000)
    )
    path = write(tmp_path / "big.gff", "##gff-version 3\n" + rows + "garbage\xff\n")
    assert genomes.sniff_annotation(path)["id_prefix"] == "Smp_"
    assert genomes.sniff_annotation(io.StringIO("x\n"))["id_prefix"] is None


def test_dataset_info_genome_hints():
    adata = anndata.AnnData(np.ones((2, 2), dtype=np.float32))
    di.write(adata, {"genome": [
        {"assembly": "ME49", "id": "builtin:ME49"},
        {"assembly": "hg38"},
    ]})  # fmt: skip
    assert di.read(adata)["genome"][0]["id"] == "builtin:ME49"

    def genome_item(registry=None):
        return next(i for i in di.check(adata, registry) if i["field"] == "genome")

    assert genome_item() == genome_item({}) | {"message": ""}
    assert genome_item({})["status"] == "present"
    di.write(adata, {"genome": [
        {"assembly": "Mine1", "id": "nope"},
        {"assembly": "GRCh99"},
    ]})  # fmt: skip
    item = genome_item({})
    assert item["status"] == "present"
    assert item["message"] == (
        "unknown genome id 'nope'; "
        "assembly 'GRCh99' is not a known genome name or alias"
    )
    assert genome_item()["message"] == ""  # no registry: no hints
    di.write(adata, {"genome": {"assembly": "X", "id": 3}})
    assert genome_item({})["status"] == "invalid"
    with pytest.raises(ValueError):
        di.check(adata, {"version": 9})


def test_session_dataset_info_registry():
    adata = anndata.AnnData(
        np.ones((2, 3), dtype=np.float32),
        var=var_frame(["TGME49_200010", "TGME49_200020", "TGME49_200030"]),
    )
    session = Session(adata, workflow="")
    assert session.dataset_info()["suggested"] == {
        "genome": [
            {"assembly": "ME49", "annotation": None, "organism": "Toxoplasma gondii"}
        ],
        "organism_ontology_term_id": "NCBITaxon:5811",
    }
    out = session.dataset_info(COPY_ME49)
    assert out["suggested"]["genome"] == [
        {
            "assembly": "ME49 (copy)",
            "annotation": None,
            "organism": "Toxoplasma gondii",
            "id": "me49-copy",
        }
    ]
    assert json.loads(json.dumps(out)) == out


def test_import_is_light():
    src = Path(__file__).resolve().parents[2] / "src"
    code = (
        f"import sys; sys.path.insert(0, {str(src)!r}); "
        "import sclab.genomes as g; g.presets(); g.count_matches([], []); "
        "heavy = ['pandas', 'numpy', 'anndata', 'scanpy', 'matplotlib']; "
        "loaded = [m for m in heavy if m in sys.modules]; assert not loaded, loaded"
    )
    subprocess.run([sys.executable, "-I", "-c", code], check=True)
