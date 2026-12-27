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
    for s in genomes.presets().strains:  # P01 has no NCBI strain taxon
        assert (s["taxon_id"] or "").isdigit() == (s["name"] != "P01"), s["id"]


def test_builtin_accessions():
    reg = genomes.presets()
    for g in reg.genomes:
        for key, pattern in [("accession", r"GC[AF]_\d{9}\.\d+"),
                             ("refseq_accession", r"GCF_\d{9}\.\d+")]:  # fmt: skip
            assert g[key] is None or re.fullmatch(pattern, g[key]), g["id"]
        if g["organism_level"]:
            assert g["accession"] is g["strain"] is None, g["id"]
        else:
            assert g["accession"].startswith("GCA_"), g["id"]
    by_id = {g["id"]: g for g in reg.genomes}
    assert by_id["builtin:GRCh38"]["accession"] == "GCA_000001405.15"
    assert by_id["builtin:ME49"]["refseq_accession"] == "GCF_000006565.2"
    # every strain genome names its source strain, of its organism
    strains = {s["id"]: s for s in reg.strains}
    for g in reg.genomes:
        if g["source"] == "VEuPathDB" or g["id"] == "builtin:R64":
            assert strains[g["strain"]]["name"] == g["strain_name"]
            assert strains[g["strain"]]["organism"] == g["organism"]
    assert by_id["builtin:R64"]["strain_name"] == "S288C"
    assert by_id["builtin:R64"]["strain_taxon_id"] == "559292"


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
    assert data["version"] == 2 and data["annotations"] == []
    for section, keys in [
        ("organisms", {"id", "name", "taxon_id", "source_kind"}),
        ("strains", {"id", "name", "organism", "taxon_id", "aliases",
                     "organism_name", "source_kind"}),
        (
            "genomes",
            {
                "id",
                "name",
                "organism",
                "strain",
                "accession",
                "refseq_accession",
                "strain_name",
                "strain_taxon_id",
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
        "source_kind": "user",
    }  # fmt: skip
    assert reg.genomes[0]["organism_name"] == "Plasmodium berghei"
    assert reg.genomes[0]["taxon_id"] == "5821"
    assert reg.annotations[0] | {} == {
        "id": "pb68", "genome": "anka2", "release": "PlasmoDB 68", "date": None,
        "source": None, "url": "x", "table": None, "source_kind": "user",
        "genome_name": "ANKA v2", "organism_id": "pb", "taxon_id": "5821",
        "accession": None,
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
        ({"version": 3}, "Unsupported genome registry version"),
        ({"version": 2, "organisms": [{"id": "o", "name": "O", "strain": "K"}]},
         "unknown keys ['strain']"),
        ({"genomes": [{"id": "g", "name": "G", "organism": "builtin:homo-sapiens",
                       "accession": "GCA_000001405"}]},
         "genomes entry 'g': accession must be a versioned NCBI assembly"),
        ({"genomes": [{"id": "g", "name": "G", "organism": "builtin:homo-sapiens",
                       "refseq_accession": "GCA_000001405.15"}]},
         "refseq_accession must be"),
        ({"genomes": [{"id": "g", "name": "G", "organism": "builtin:homo-sapiens",
                       "organism_level": True, "accession": "GCA_000001405.15"}]},
         "genomes entry 'g': an organism_level genome has no strain or accession"),
        ({"genomes": [{"id": "g", "name": "G", "organism": "builtin:homo-sapiens",
                       "strain": "nope"}]},
         "genomes entry 'g': unknown strain id 'nope'"),
        ({"genomes": [{"id": "g", "name": "G", "organism": "builtin:homo-sapiens",
                       "strain": "builtin:toxoplasma-gondii-me49"}]},
         "strain 'builtin:toxoplasma-gondii-me49' is of organism "
         "'builtin:toxoplasma-gondii', not 'builtin:homo-sapiens'"),
        ({"strains": [{"id": "s", "name": "S", "organism": "nope"}]},
         "strains entry 's': unknown organism id 'nope'"),
        ({"version": 2, "genomes": [
            {"id": "g", "name": "G",
             "organism": "builtin:saccharomyces-cerevisiae-s288c"}]},
         "unknown organism id 'builtin:saccharomyces-cerevisiae-s288c'"),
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
    # the reference's accession: checked by form, and against the registry's
    di.write(adata, {"genome": {"assembly": "ME49", "accession": "GCA_000006565.2"}})
    assert genome_item({}) == genome_item() | {"message": ""}
    assert genome_item({})["status"] == "present"
    di.write(adata, {"genome": {"assembly": "me49", "accession": "GCF_000006565.2"}})
    assert genome_item({})["message"] == ""  # the paired RefSeq one
    di.write(adata, {"genome": [
        {"assembly": "GRCh38.p14", "accession": "GCA_000001405.29"},  # not GRCh38
        {"assembly": "x", "id": "builtin:GRCh38", "accession": "GCA_000001405.29"},
    ]})  # fmt: skip
    assert genome_item({})["message"] == (
        "assembly 'GRCh38.p14' is not a known genome name or alias; "
        "accession 'GCA_000001405.29' is not genome 'builtin:GRCh38''s "
        "(GCA_000001405.15)"
    )
    for bad in ["GCA_6565.2", "GCA_000006565", 2]:
        di.write(adata, {"genome": {"assembly": "ME49", "accession": bad}})
        item = genome_item()
        assert item["status"] == "invalid" and "accession" in item["message"]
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
            {"assembly": "ME49", "annotation": None, "organism": "Toxoplasma gondii",
             "accession": "GCA_000006565.2"}
        ],
        "organisms": [{"organism": "Toxoplasma gondii"}],  # no registry: names
        "organism_ontology_term_id": "NCBITaxon:5811",
    }  # fmt: skip
    out = session.dataset_info(COPY_ME49)
    assert out["suggested"]["organisms"] == [
        {"organism": "builtin:toxoplasma-gondii"}  # never the genome's strain
    ]
    assert out["suggested"]["genome"] == [
        {
            "assembly": "ME49 (copy)",
            "annotation": None,
            "organism": "Toxoplasma gondii",
            "id": "me49-copy",
        }
    ]
    assert json.loads(json.dumps(out)) == out


# -- format v1 (sclab 0.5.0.dev85-dev89) -------------------------------------

GOLDEN = Path(__file__).parent / "golden"


def test_v1_dump_loads_as_presets():
    # presets().to_dict() as dev89 wrote it: every entry stays the built-in,
    # now with strains and accessions
    v1 = json.loads((GOLDEN / "genomes_v1_dev89.json").read_text())
    assert v1["version"] == 1
    assert genomes.load(v1) == genomes.presets()
    assert genomes.load(json.dumps(v1)).to_dict()["version"] == 2
    # dev85-dev88 stored the built-in organisms without (most) taxon ids
    old = [{"id": "builtin:plasmodium-falciparum", "name": "Plasmodium falciparum",
            "taxon_id": "36329", "strain": None, "source_kind": "preset"},
           {"id": "builtin:sus-scrofa", "name": "Sus scrofa", "taxon_id": None,
            "strain": None, "source_kind": "preset"}]  # fmt: skip
    assert genomes.load({"version": 1, "organisms": old}) == genomes.presets()
    # alone, the s288c organism migrates to the built-in strain
    s288c = [o for o in v1["organisms"] if o["strain"]]
    assert genomes.load({"version": 1, "organisms": s288c}) == genomes.presets()


def test_v1_migration():
    v1 = {
        "version": 1,
        "organisms": [
            # a user strain organism with no species entry: one is made
            {"id": "k1", "name": "Foo bar", "taxon_id": "123", "strain": "K1"},
            {"id": "o", "name": "O", "taxon_id": None, "strain": None},
        ],
        "genomes": [
            {"id": "r64-copy", "name": "R64 copy", "aliases": ["mine"],
             "organism": "builtin:saccharomyces-cerevisiae-s288c"},
            {"id": "k1-v1", "name": "K1 v1", "organism": "k1",
             "id_patterns": [{"prefix": "FOOK1_"}]},
            # a renamed built-in stays the user's, without the new keys
            {"id": "builtin:ME49", "name": "ME49 (old)",
             "organism": "builtin:toxoplasma-gondii",
             "id_patterns": [{"prefix": "TGME49_"}], "source": "VEuPathDB"},
        ],
        "annotations": [{"id": "a", "genome": "k1-v1", "release": "1"}],
    }  # fmt: skip
    reg = genomes.load(v1)
    assert [o["id"] for o in reg.organisms[:3]] == ["k1-species", "o",
                                                    "builtin:homo-sapiens"]  # fmt: skip
    assert reg.organisms[0] == {"id": "k1-species", "name": "Foo bar",
                                "taxon_id": None, "source_kind": "user"}  # fmt: skip
    assert reg.strains[0] == {
        "id": "k1", "name": "K1", "organism": "k1-species", "taxon_id": "123",
        "aliases": [], "source_kind": "user", "organism_name": "Foo bar",
    }  # fmt: skip
    copy, k1, me49 = reg.genomes[:3]
    assert (copy["organism"], copy["strain"], copy["strain_name"]) == (
        "builtin:saccharomyces-cerevisiae",
        "builtin:saccharomyces-cerevisiae-s288c",
        "S288C",
    )
    assert copy["accession"] is None and copy["taxon_id"] == "4932"
    assert (k1["organism"], k1["strain"], k1["strain_taxon_id"]) == (
        "k1-species", "k1", "123"
    )  # fmt: skip
    assert me49["source_kind"] == "user" and me49["accession"] is None
    assert reg.annotations[0]["accession"] is None
    # reloads as is; the strain's taxon id names its organism
    assert genomes.load(reg.to_dict()) == reg
    (rec,) = guess_genomes(var_frame(["x"], {"species": "id=123"}), reg)
    assert rec["organism"] == "Foo bar"
    # a strain organism named as an organism of the input joins it
    reg = genomes.load({"organisms": [
        {"id": "sp", "name": "Foo bar", "taxon_id": "1"},
        {"id": "k1", "name": "Foo bar", "strain": "K1"},
    ]}, presets=False)  # fmt: skip
    assert [o["id"] for o in reg.organisms] == ["sp"]
    assert reg.strains[0]["organism"] == "sp"


def test_v2_format():
    mine = {
        "version": 2,
        "organisms": [{"id": "tg", "name": "T. gondii", "taxon_id": "5811"}],
        "strains": [{"id": "rh", "name": "RH", "organism": "tg",
                     "aliases": ["RH-88"]}],
        "genomes": [{"id": "rh-asm", "name": "RH asm", "organism": "tg",
                     "strain": "rh", "accession": "GCA_999999999.1"}],
        "annotations": [{"id": "a", "genome": "rh-asm", "release": "1"}],
    }  # fmt: skip
    reg = genomes.load(mine)
    assert reg.strains[0]["organism_name"] == "T. gondii"
    assert reg.strains[0]["aliases"] == ["RH-88"]
    g = reg.genomes[0]
    assert (g["strain_name"], g["strain_taxon_id"]) == ("RH", None)
    assert g["taxon_id"] == "5811"
    assert reg.annotations[0]["accession"] == "GCA_999999999.1"
    assert genomes.load(reg.to_json()) == reg
    assert genomes.load(mine, presets=False).strains == reg.strains[:1]


# strain (or isolate) taxon ids: resolved through the strain to its organism
_STRAIN_TAXIDS = {
    "559292": ("Saccharomyces cerevisiae", "S288C"),
    "36329": ("Plasmodium falciparum", "3D7"),
    "5823": ("Plasmodium berghei", "ANKA"),
    "1323249": ("Plasmodium yoelii", "17X"),
    "5851": ("Plasmodium knowlesi", "H"),
    "508771": ("Toxoplasma gondii", "ME49"),
    "507601": ("Toxoplasma gondii", "GT1"),
    "347515": ("Leishmania major", "Friedlin"),
    "185431": ("Trypanosoma brucei", "TREU927"),
}


@pytest.mark.parametrize("taxon_id, names", _STRAIN_TAXIDS.items())
def test_strain_taxon_ids(tmp_path, taxon_id, names):
    organism, strain = names
    (rec,) = guess_genomes(var_frame(["x"], {"species": f"x?id={taxon_id}"}))
    assert (rec["organism"], rec["genome"]) == (organism, None)
    gff = write(tmp_path / "s.gff", TOXO_GFF3.replace("id=5811", f"id={taxon_id}"))
    out = genomes.sniff_annotation(gff)
    assert (out["organism"], out["strain"]) == (organism, strain)


def test_sample_strain_is_not_the_genome_strain():
    # RH-strain cells aligned to the ME49 genome: both recorded, nothing flagged
    adata = anndata.AnnData(np.ones((2, 2), dtype=np.float32))
    di.write(adata, {
        "strain": "RH",
        "genome": {"assembly": "ME49", "annotation": "ToxoDB 68",
                   "id": "builtin:ME49", "accession": "GCA_000006565.2"},
    })  # fmt: skip
    items = {i["field"]: i for i in di.check(adata, {})}
    assert items["strain"] == {"field": "strain", "location": "obs",
                               "status": "present", "message": ""}  # fmt: skip
    assert items["genome"]["status"] == "present"
    assert items["genome"]["message"] == ""
    assert "strain" not in {i["field"] for i in di.cellxgene_check(adata)}
    me49 = next(g for g in genomes.presets().genomes if g["id"] == "builtin:ME49")
    assert me49["strain_name"] == "ME49" != di.read(adata)["strain"]


def test_import_is_light():
    src = Path(__file__).resolve().parents[2] / "src"
    code = (
        f"import sys; sys.path.insert(0, {str(src)!r}); "
        "import sclab.genomes as g; g.presets(); g.count_matches([], []); "
        "heavy = ['pandas', 'numpy', 'anndata', 'scanpy', 'matplotlib']; "
        "loaded = [m for m in heavy if m in sys.modules]; assert not loaded, loaded"
    )
    subprocess.run([sys.executable, "-I", "-c", code], check=True)


# -- references (the alignment reference library) ----------------------------

LIBRARY = {
    "annotations": [
        {"id": "ensembl-115", "genome": "builtin:GRCh38", "release": "Ensembl 115"}
    ],
    "references": [
        {
            "id": "lab:hs-tg-gfp",
            "name": "Human + T. gondii ME49 + GFP",
            "components": [
                {"genome": "builtin:GRCh38", "annotation": "ensembl-115"},
                {"genome": "builtin:ME49", "annotation": None},
            ],
            "extras": [
                {"id": "gfp", "name": "eGFP", "flag": "marker", "genes": ["eGFP"]},
                {"id": "dhfr-ts", "name": "DHFR-TS*", "flag": "construct",
                 "genes": ["DHFR-TS-M2M3"]},
            ],
        },
        {"id": "lab:me49", "name": "ME49 only",
         "components": [{"genome": "builtin:ME49"}]},
    ],
}  # fmt: skip
MIXED = [
    "ENSG00000141510",
    "ENSG00000141511.5",  # versioned: matched as count_matches does
    "GRCh38_ENSG00000000003",  # barnyard-style id
    "TGME49_200010",
    "TGME49_200020",
    "eGFP",
    "DHFR-TS-M2M3",
    "Gapdh",
]


def test_references_load_and_normalize():
    reg = genomes.load(LIBRARY)
    hs, me49 = reg.references
    assert hs == {
        **LIBRARY["references"][0],
        "source_kind": "user",
        "organisms": ["builtin:homo-sapiens", "builtin:toxoplasma-gondii"],
        "strains": ["builtin:toxoplasma-gondii-me49"],
        "accessions": ["GCA_000001405.15", "GCA_000006565.2"],
    }
    assert me49["components"] == [{"genome": "builtin:ME49", "annotation": None}]
    assert me49["extras"] == []
    assert me49["strains"] == ["builtin:toxoplasma-gondii-me49"]
    # an extra's optional keys; an organism-level genome has no accession
    reg = genomes.load({"references": [{
        "id": "r", "name": "R",
        "components": [{"genome": "builtin:homo-sapiens-ensembl"}],
        "extras": [{"id": "x"}],
    }]})  # fmt: skip
    (r,) = reg.references
    assert r["extras"] == [{"id": "x", "name": None, "flag": None, "genes": []}]
    assert r["accessions"] == [None] and r["strains"] == []
    # round trips (derived keys ignored on input); v2 without the section
    reg = genomes.load(LIBRARY)
    assert genomes.load(reg.to_dict()) == reg == genomes.load(reg.to_json())
    assert reg.to_dict()["version"] == 2
    assert genomes.presets().references == ()
    assert genomes.presets().to_dict()["references"] == []
    assert genomes.load(genomes.presets().to_dict()) == genomes.presets()
    v2 = {k: v for k, v in genomes.presets().to_dict().items() if k != "references"}
    assert genomes.load(v2) == genomes.presets()


def test_references_user_override():
    first = genomes.load(LIBRARY)
    renamed = {**LIBRARY["references"][1], "name": "Renamed"}
    # the same id again over a stored registry: the user entry replaces it
    data = first.to_dict()
    data["references"] = [renamed] + data["references"][:1]
    reg = genomes.load(data)
    assert [r["id"] for r in reg.references] == ["lab:me49", "lab:hs-tg-gfp"]
    assert reg.references[0]["name"] == "Renamed"
    with pytest.raises(ValueError, match="listed twice"):
        genomes.load({"references": [renamed, renamed]})


def _ref(**changes):
    return {"references": [{**LIBRARY["references"][0], **changes}],
            "annotations": LIBRARY["annotations"]}  # fmt: skip


@pytest.mark.parametrize(
    "data, match",
    [
        (_ref(components=[]), "at least one component"),
        (_ref(components=[{"genome": "nope"}]), "unknown genome id 'nope'"),
        (_ref(components=[{"genome": "builtin:ME49"}] * 2), "listed twice"),
        (_ref(components=[{"genome": "builtin:ME49", "annotation": "ensembl-115"}]),
         "annotation 'ensembl-115' is of genome 'builtin:GRCh38'"),
        (_ref(components=[{"genome": "builtin:ME49", "annotation": "x"}]),
         "unknown annotation id 'x'"),
        (_ref(components=[{"genome": "builtin:ME49", "x": 1}]), "unknown keys"),
        (_ref(extras=[{"id": "a"}, {"id": "a"}]), "extra ids must be unique"),
        (_ref(extras=[{"id": "builtin:ME49"}]), "extra ids must be unique"),
        (_ref(extras=[{"id": "a", "genes": ["g"]}, {"id": "b", "genes": ["g"]}]),
         "gene id is listed twice"),
        (_ref(extras=[{"id": "a", "flag": "gfp"}]), "flag must be one of"),
        (_ref(extras=[{"id": "a", "genes": [""]}]), "genes must be non-empty"),
        (_ref(extras=[{"name": "a"}]), "'id' must be str"),
        (_ref(components="builtin:ME49"), "'components' must be"),
        (_ref(name=None), "'name' must be"),
    ],
)  # fmt: skip
def test_references_errors(data, match):
    with pytest.raises(ValueError, match=match):
        genomes.load(data)


GFP_GTF = (
    f'GFP{T}construct{T}exon{T}1{T}720{T}.{T}+{T}.{T}gene_id "eGFP"; transcript_id "t1";\n'
    f'GFP{T}construct{T}CDS{T}1{T}717{T}.{T}+{T}.{T}gene_id "eGFP"; transcript_id "t1";\n'
    f'DHFR{T}construct{T}exon{T}1{T}900{T}.{T}+{T}.{T}gene_id "DHFR-TS-M2M3";\n'
)


@pytest.mark.parametrize("gz", [False, True])
def test_gtf_gene_ids(tmp_path, gz):
    ext = ".gz" if gz else ""
    expected = ["eGFP", "DHFR-TS-M2M3"]
    gtf = write(tmp_path / f"c.gtf{ext}", GFP_GTF, gz=gz)
    assert genomes.gtf_gene_ids(gtf) == expected
    assert genomes.gtf_gene_ids(str(gtf)) == expected
    assert genomes.gtf_gene_ids(gtf.read_bytes()) == expected
    buffer = io.BytesIO(gtf.read_bytes())
    assert genomes.gtf_gene_ids(buffer) == expected
    assert not buffer.closed and buffer.tell() == 0
    assert genomes.gtf_gene_ids(io.StringIO(GFP_GTF)) == expected
    # GFF3: gene features' ID= (FASTA section ignored)
    gff = write(tmp_path / f"t.gff{ext}", TOXO_GFF3, gz=gz)
    assert genomes.gtf_gene_ids(gff) == [
        "TGME49_200010", "TGME49_200020", "TGME49_201130"
    ]  # fmt: skip
    # Ensembl / NCBI GFF3: ID=gene:… / gene-… stripped; gene_id= of any feature
    gff3 = (
        f"##gff-version 3\n"
        f"1{T}e{T}gene{T}1{T}9{T}.{T}+{T}.{T}ID=gene:ENSG00000223972;gene_id=ENSG00000223972\n"
        f"1{T}n{T}gene{T}1{T}9{T}.{T}+{T}.{T}ID=gene-TP53;Name=TP53\n"
        f"1{T}c{T}exon{T}1{T}9{T}.{T}+{T}.{T}ID=e1;gene_id=mCherry\n"
        f"1{T}c{T}exon{T}1{T}9{T}.{T}+{T}.{T}ID=e2;Parent=t\n"
    )
    assert genomes.gtf_gene_ids(gff3.encode()) == ["ENSG00000223972", "TP53", "mCherry"]


def test_assign_components():
    reg = genomes.load(LIBRARY)
    s = genomes.assign_components(pd.Index(MIXED), "lab:hs-tg-gfp", reg)
    assert list(s.index) == MIXED and str(s.dtype) == "category"
    categories = ["builtin:GRCh38", "builtin:ME49", "gfp", "dhfr-ts"]
    assert list(s.cat.categories) == categories
    assert s.astype(object).where(s.notna(), None).tolist() == [
        "builtin:GRCh38", "builtin:GRCh38", "builtin:GRCh38",
        "builtin:ME49", "builtin:ME49", "gfp", "dhfr-ts", None,
    ]  # fmt: skip
    # a normalized dict works as the id; components restrict the matching
    only = genomes.assign_components(MIXED, reg.references[1], reg)
    assert only.notna().tolist() == [False] * 3 + [True] * 2 + [False] * 3
    with pytest.raises(ValueError, match="Unknown reference id"):
        genomes.assign_components(MIXED, "nope", reg)
    with pytest.raises(ValueError, match="Unknown reference id"):
        genomes.assign_components(MIXED, "lab:me49")  # built-ins: no references


def test_assign_summary():
    reg = genomes.load(LIBRARY)
    rows = genomes.assign_summary(MIXED, "lab:hs-tg-gfp", reg)
    n = len(MIXED)
    pattern = {"method": "pattern", "n_table": None, "ambiguous": 0}
    listed = {"method": "list", "n_table": None, "ambiguous": 0}
    none = {"method": None, "n_table": None, "ambiguous": 0}
    assert rows == [
        {"component": "builtin:GRCh38", "kind": "genome", "n_genes": 3, "fraction": 3 / n, **pattern},
        {"component": "builtin:ME49", "kind": "genome", "n_genes": 2, "fraction": 2 / n, **pattern},
        {"component": "gfp", "kind": "extra", "n_genes": 1, "fraction": 1 / n, **listed},
        {"component": "dhfr-ts", "kind": "extra", "n_genes": 1, "fraction": 1 / n, **listed},
        {"component": None, "kind": None, "n_genes": 1, "fraction": 1 / n, **none},
    ]  # fmt: skip
    empty = genomes.assign_summary([], "lab:me49", reg)
    assert empty == [
        {"component": "builtin:ME49", "kind": "genome", "n_genes": 0, "fraction": 0.0, **pattern},
        {"component": None, "kind": None, "n_genes": 0, "fraction": 0.0, **none},
    ]  # fmt: skip
    assert json.loads(json.dumps(rows)) == rows


# -- assignment by gene table ---------------------------------------------------


def _old_assign_components(var_names, reference, registry=None):
    """assign_components as it was before gene_tables (0.5.0.dev95), frozen."""
    reg = genomes._as_registry(registry)
    ref = genomes._reference(reg, reference)
    index = pd.Index(var_names)
    names = pd.Series(index.astype(str), dtype=object)
    extras = ref.get("extras") or []
    out = names.map({g: x["id"] for x in extras for g in x["genes"]}).astype(object)
    patterns = [
        (c["genome"], p)
        for c in ref["components"]
        for p in genomes._component_patterns(reg, c["genome"])
    ]
    rest = out.isna()
    if patterns and rest.any():
        regex = genomes._id_regex([p for _, p in patterns])
        hit = names[rest].str.extract(regex).notna()
        group = {f"p{i}": genome_id for i, (genome_id, _) in enumerate(patterns)}
        out[rest] = hit.idxmax(axis=1).map(group).where(hit.any(axis=1))
    categories = [c["genome"] for c in ref["components"]] + [x["id"] for x in extras]
    return pd.Series(
        pd.Categorical(out, categories=categories), index=index, name="component"
    )


# both components claim genes by pattern; overlapping patterns (human ENSG
# and a lab genome whose prefix is "ENS") show that the first one wins
OVERLAP = {
    "genomes": [{"id": "ens", "name": "ENS*", "organism": "builtin:homo-sapiens",
                 "id_patterns": [{"prefix": "ENS"}, {"regex": r"TGME49_2"}]}],
    "references": [
        {"id": "a", "name": "a", "components": [{"genome": "builtin:GRCh38"},
                                                 {"genome": "ens"}]},
        {"id": "b", "name": "b", "components": [{"genome": "ens"},
                                                 {"genome": "builtin:ME49"}],
         "extras": [{"id": "gfp", "genes": ["eGFP", "TGME49_200010"]}]},
    ],
}  # fmt: skip


@pytest.mark.parametrize(
    "library, reference",
    [(LIBRARY, "lab:hs-tg-gfp"), (LIBRARY, "lab:me49"), (OVERLAP, "a"), (OVERLAP, "b")],
)
@pytest.mark.parametrize(
    "names",
    [MIXED, [], ["ENS1", "X_ENSG00000000001", "TGME49_200010.2", "TGME49_300001"],
     HUMAN[:5] + MOUSE[:3] + ["eGFP", "nan", "1"]],
)  # fmt: skip
def test_assign_unchanged_without_gene_tables(library, reference, names):
    reg = genomes.load(library)
    expected = _old_assign_components(names, reference, reg)
    for tables in (None, {}):
        s = genomes.assign_components(names, reference, reg, gene_tables=tables)
        pd.testing.assert_series_equal(s, expected)
    rows = genomes.assign_summary(names, reference, reg)
    counts = expected.value_counts().reindex(expected.cat.categories, fill_value=0)
    assert [(r["component"], r["n_genes"]) for r in rows] == [
        *((c, int(n)) for c, n in counts.items()),
        (None, int(expected.isna().sum())),
    ]
    assert {r["method"] for r in rows} <= {"pattern", "list", None}
    assert all(r["n_table"] is None and r["ambiguous"] == 0 for r in rows)


SYMBOLS = [f"GENE{i}" for i in range(2000)]
SYMBOL_REF = {
    "references": [
        {"id": "hs", "name": "GRCh38", "components": [{"genome": "builtin:GRCh38"}]}
    ]
}


def test_symbols_matched_by_table_names():
    reg = genomes.load(SYMBOL_REF)
    # by pattern: no symbol looks like ENSG, all 2,000 "not in this reference"
    rows = genomes.assign_summary(SYMBOLS, "hs", reg)
    assert rows[-1]["n_genes"] == 2000
    table = pd.DataFrame(
        {"gene_id": [f"ENSG{i:011d}.3" for i in range(2500)],
         "gene_name": SYMBOLS + [None] * 500}
    )  # fmt: skip
    for t in (table, table.set_index("gene_id"), table.to_dict("list")):
        tables = {"builtin:GRCh38": t}
        rows = genomes.assign_summary(SYMBOLS, "hs", reg, gene_tables=tables)
        assert rows == [
            {"component": "builtin:GRCh38", "kind": "genome", "n_genes": 2000,
             "fraction": 1.0, "method": "table", "n_table": 2500, "ambiguous": 0},
            {"component": None, "kind": None, "n_genes": 0, "fraction": 0.0,
             "method": None, "n_table": None, "ambiguous": 0},
        ]  # fmt: skip
    # other column spellings
    for id_col, name_col in [("id", "symbol"), ("ID", "Name"), ("gene_id", "name")]:
        t = table.rename(columns={"gene_id": id_col, "gene_name": name_col})
        s = genomes.assign_components(SYMBOLS, "hs", reg, {"builtin:GRCh38": t})
        assert s.notna().all()
    with pytest.raises(ValueError, match="gene id column"):
        bad = {"builtin:GRCh38": pd.DataFrame({"x": [1]})}
        genomes.assign_components(SYMBOLS, "hs", reg, bad)
    with pytest.raises(ValueError, match="not text"):
        genomes.assign_components(SYMBOLS, "hs", reg, {"builtin:GRCh38": "genes.gtf"})
    with pytest.raises(ValueError, match="not component genomes"):
        genomes.assign_components(SYMBOLS, "hs", reg, {"builtin:ME49": ["x"]})


def test_ensg_not_in_small_table_unassigned():
    reg = genomes.load(SYMBOL_REF)
    rows = genomes.assign_summary(HUMAN, "hs", reg)  # by pattern: every ENSG
    assert rows[0]["n_genes"] == len(HUMAN)
    table = HUMAN[:47]
    tables = {"builtin:GRCh38": table}
    rows = genomes.assign_summary(HUMAN, "hs", reg, gene_tables=tables)
    keys = ("component", "n_genes", "method", "n_table")
    assert [tuple(r[k] for k in keys) for r in rows] == [
        ("builtin:GRCh38", 47, "table", 47),
        (None, len(HUMAN) - 47, None, None),
    ]


def test_table_strips_versions_on_both_sides():
    reg = genomes.load(SYMBOL_REF)
    names = ["ENSG00000000001.5", "ENSG00000000002", "ENSG00000000003.1_PAR_Y", "TP53"]
    table = ["ENSG00000000001", "ENSG00000000002.7", "ENSG00000000003.2_PAR_Y"]
    s = genomes.assign_components(names, "hs", reg, {"builtin:GRCh38": table})
    assert s.notna().tolist() == [True, True, True, False]
    # a pattern match is not stripped: a barnyard id is not in a plain table
    s = genomes.assign_components(["GRCh38_ENSG00000000001"], "hs", reg,
                                  {"builtin:GRCh38": table})  # fmt: skip
    assert s.isna().all()


AMBIGUOUS = {
    "genomes": [{"id": "lab:x", "name": "X", "organism": "builtin:toxoplasma-gondii"}],
    "references": [{"id": "r", "name": "r",
                    "components": [{"genome": "builtin:ME49"}, {"genome": "lab:x"},
                                   {"genome": "builtin:GRCh38"}],
                    "extras": [{"id": "gfp", "genes": ["GFP", "SAG1"]}]}],
}  # fmt: skip


def test_ambiguous_names_go_to_the_first_component():
    reg = genomes.load(AMBIGUOUS)
    names = ["SAG1", "ACT1", "MIC2", "ROP1", "GFP", "ENSG00000000001", "nope"]
    tables = {
        "builtin:ME49": pd.DataFrame({"gene_id": ["TGME49_1", "TGME49_2", "TGME49_9"],
                                      "gene_name": ["SAG1", "ACT1", "ROP1"]}),
        "lab:x": ["ACT1", "MIC2", "ROP1", "SAG1"],
    }  # fmt: skip
    s = genomes.assign_components(names, "r", reg, tables)
    assert s.astype(object).where(s.notna(), None).tolist() == [
        "gfp", "builtin:ME49", "lab:x", "builtin:ME49", "gfp", "builtin:GRCh38", None
    ]  # fmt: skip
    rows = {r["component"]: r for r in genomes.assign_summary(names, "r", reg, tables)}
    # ACT1 and ROP1 are in both tables (SAG1 too, but it is an extra's)
    assert rows["builtin:ME49"] == {
        "component": "builtin:ME49", "kind": "genome", "n_genes": 2,
        "fraction": 2 / 7, "method": "table", "n_table": 3, "ambiguous": 2,
    }  # fmt: skip
    assert (rows["lab:x"]["method"], rows["lab:x"]["n_table"]) == ("table", 4)
    assert rows["lab:x"]["ambiguous"] == 0
    # mixed: GRCh38 without a table falls back to its organism's ENSG pattern
    assert rows["builtin:GRCh38"]["method"] == "pattern"
    assert rows["builtin:GRCh38"]["n_genes"] == 1
    assert rows["gfp"]["method"] == "list"
    assert rows[None]["n_genes"] == 1


def test_table_and_pattern_components_mixed():
    reg = genomes.load(LIBRARY)
    names = ["TP53", "GAPDH", "ENSG00000141510", "TGME49_200010", "TGME49_999",
             "eGFP", "Gapdh"]  # fmt: skip
    tables = {"builtin:GRCh38": pd.DataFrame({"gene_id": ["ENSG00000141510"],
                                              "gene_name": ["TP53"]}),
              "builtin:ME49": None}  # None: no table  # fmt: skip
    s = genomes.assign_components(names, "lab:hs-tg-gfp", reg, tables)
    assert s.astype(object).where(s.notna(), None).tolist() == [
        "builtin:GRCh38", None, "builtin:GRCh38", "builtin:ME49", "builtin:ME49",
        "gfp", None,
    ]  # fmt: skip
    rows = genomes.assign_summary(names, "lab:hs-tg-gfp", reg, tables)
    assert [(r["component"], r["method"], r["n_table"]) for r in rows] == [
        ("builtin:GRCh38", "table", 1),
        ("builtin:ME49", "pattern", None),
        ("gfp", "list", None),
        ("dhfr-ts", "list", None),
        (None, None, None),
    ]
    assert json.loads(json.dumps(rows)) == rows


@pytest.mark.parametrize("gz", [False, True])
def test_gtf_genes(tmp_path, gz):
    ext = ".gz" if gz else ""
    gtf = write(tmp_path / f"e.gtf{ext}", ENSEMBL_GTF, gz=gz)
    expected = pd.DataFrame(
        {"gene_id": ["ENSG00000223972", "ENSG00000186092"],
         "gene_name": ["DDX11L1", "OR4F5"], "description": [None, None]},
        dtype=object,
    )  # fmt: skip
    for src in (gtf, str(gtf), gtf.read_bytes(), io.BytesIO(gtf.read_bytes())):
        pd.testing.assert_frame_equal(genomes.gtf_genes(src), expected)
    # a construct GTF without gene_name: None
    genes = genomes.gtf_genes(io.StringIO(GFP_GTF))
    assert genes.to_dict("list") == {"gene_id": ["eGFP", "DHFR-TS-M2M3"],
                                     "gene_name": [None, None],
                                     "description": [None, None]}  # fmt: skip
    # GFF3: Name= of gene features
    gff = write(tmp_path / f"t.gff{ext}", TOXO_GFF3, gz=gz)
    assert genomes.gtf_genes(gff).to_dict("list") == {
        "gene_id": ["TGME49_200010", "TGME49_200020", "TGME49_201130"],
        "gene_name": [None, "SRS29B", None],
        "description": ["hypothetical protein", None, None],
    }
    gff3 = (
        f"1{T}n{T}gene{T}1{T}9{T}.{T}+{T}.{T}ID=gene-TP53;Name=TP53%2A\n"
        f"1{T}c{T}exon{T}1{T}9{T}.{T}+{T}.{T}ID=e1;Name=exon1;gene_id=mCherry\n"
    )
    assert genomes.gtf_genes(gff3.encode()).to_dict("list") == {
        "gene_id": ["TP53", "mCherry"], "gene_name": ["TP53*", None],
        "description": [None, None],
    }  # fmt: skip
    # a loaded GFF / GTF is a gene table with symbols
    reg = genomes.load(LIBRARY)
    tables = {"builtin:GRCh38": genomes.gtf_genes(gtf)}
    s = genomes.assign_components(["OR4F5", "ENSG00000223972.1", "TP53"],
                                  "lab:hs-tg-gfp", reg, tables)  # fmt: skip
    assert s.notna().tolist() == [True, True, False]


def test_session_suggests_reference():
    adata = anndata.AnnData(
        np.ones((2, len(MIXED)), dtype=np.float32), var=var_frame(MIXED)
    )
    session = Session(adata, workflow="")
    suggested = session.dataset_info(LIBRARY)["suggested"]
    assert suggested["reference"] == "lab:hs-tg-gfp"  # GRCh38 for the ENSG guess
    assert suggested["organisms"] == [
        {"organism": "builtin:homo-sapiens"},
        {"organism": "builtin:toxoplasma-gondii"},
    ]
    assert "organism_ontology_term_id" not in suggested  # two organisms
    assert "reference" not in session.dataset_info()["suggested"]  # no registry
    me49 = Session(
        anndata.AnnData(np.ones((2, 2), dtype=np.float32),
                        var=var_frame(["TGME49_1", "TGME49_2"])),
        workflow="",
    )  # fmt: skip
    assert me49.dataset_info(LIBRARY)["suggested"]["reference"] == "lab:me49"
    gt1 = Session(
        anndata.AnnData(np.ones((2, 1), dtype=np.float32), var=var_frame(["TGGT1_1"])),
        workflow="",
    )
    assert "reference" not in gt1.dataset_info(LIBRARY)["suggested"]


def test_dataset_info_organisms_and_reference():
    adata = anndata.AnnData(np.ones((2, 2), dtype=np.float32))
    reg = genomes.load(LIBRARY)

    def item(field, registry=reg):
        return next(i for i in di.check(adata, registry) if i["field"] == field)

    assert item("organisms")["status"] == item("reference")["status"] == "missing"
    di.write(adata, {
        "organisms": [{"organism": "builtin:homo-sapiens"},
                      {"organism": "Toxoplasma gondii", "strain": "ME49"}],
        "reference": "lab:hs-tg-gfp",
    })  # fmt: skip
    assert di.read(adata)["reference"] == "lab:hs-tg-gfp"
    assert item("organisms") | {} == {
        "field": "organisms", "location": "sclab", "status": "present", "message": ""
    }  # fmt: skip
    assert item("reference")["status"] == "present"
    assert item("reference")["message"] == (
        "accessions GCA_000001405.15, GCA_000006565.2 (from the reference)"
    )
    # a sample strain other than the reference's is fine: RH cells on ME49
    rh = {"version": 2, **LIBRARY, "strains": [{
        "id": "rh", "name": "RH", "organism": "builtin:toxoplasma-gondii"}]}  # fmt: skip
    di.write(adata, {"organisms": [{"organism": "Toxoplasma gondii", "strain": "RH"}]})
    assert item("organisms", rh)["status"] == "present"
    # barnyard: the reference has a species the sample lacks: a hint only
    reference = item("reference", rh)
    assert reference["status"] == "present"
    assert reference["message"].endswith(
        "organisms does not list Homo sapiens of the reference "
        "(fine if the sample has none, e.g. with a barnyard reference)"
    )
    # unknown ids: invalid, with a hint
    assert item("organisms")["status"] == "invalid"  # RH not in this registry
    assert "unknown strain 'RH' of Toxoplasma gondii" in item("organisms")["message"]
    di.write(adata, {"organisms": [{"organism": "Nope"}], "reference": "lab:nope"})
    assert item("organisms")["message"] == (
        "unknown organism 'Nope': add it to the genome registry"
    )
    assert item("reference")["status"] == "invalid"
    assert "unknown reference id 'lab:nope'" in item("reference")["message"]
    # no registry: shape only
    assert item("organisms", None)["status"] == item("reference", None)["status"]
    assert item("reference", None)["status"] == "present"
    di.write(adata, {"organisms": [{"strain": "ME49"}]})
    assert item("organisms", None)["status"] == "invalid"


def test_cellxgene_organisms():
    adata = anndata.AnnData(np.ones((2, 2), dtype=np.float32))

    def problem():
        return [p for p in di.cellxgene_check(adata) if p["field"] == "organisms"]

    assert problem() == []
    di.write(adata, {"organisms": [{"organism": "Homo sapiens"},
                                   {"organism": "Toxoplasma gondii"}]})  # fmt: skip
    (p,) = problem()
    assert p["status"] == "invalid"
    assert p["message"].startswith("CELLxGENE allows one organism per dataset")
    # one species: none, and organism_ontology_term_id derives from it
    di.write(adata, {"organisms": [{"organism": "Toxoplasma gondii", "strain": "RH"}]})
    assert problem() == []
    adata.var_names = ["ENSG00000141510", "ENSG00000141511"]  # guessed: human
    session = Session(adata, workflow="")
    assert session.dataset_info()["suggested"]["organism_ontology_term_id"] == (
        "NCBITaxon:5811"
    )
    di.write(session.adata, {"organisms": [{"organism": "Homo sapiens"},
                                           {"organism": "Mus musculus"}]})  # fmt: skip
    assert "organism_ontology_term_id" not in session.dataset_info()["suggested"]
    di.write(session.adata, {"organisms": None})  # without it: as before
    assert session.dataset_info()["suggested"]["organism_ontology_term_id"] == (
        "NCBITaxon:9606"
    )


def test_gene_table_sha_definition():
    import hashlib

    table = pd.DataFrame({"gene_id": ["B.2", "A", "C"],
                          "gene_name": ["b", None, np.nan], "other": [1, 2, 3]})  # fmt: skip
    text = "A\t\nB.2\tb\nC\t"  # id and name per row, None/NaN empty, sorted
    expected = "sha256:" + hashlib.sha256(text.encode()).hexdigest()
    assert genomes.gene_table_sha(table) == expected
    # the row order, other columns and column names do not matter
    same = table.iloc[::-1].rename(columns={"gene_id": "id"}).drop(columns="other")
    assert genomes.gene_table_sha(same) == expected
    assert genomes.gene_table_sha(same.to_dict("list")) == expected
    ids = "sha256:" + hashlib.sha256(b"A\nB.2").hexdigest()
    assert genomes.gene_table_sha(["B.2", "A"]) == ids
    assert genomes.gene_table_sha(pd.DataFrame({"gene_id": ["A", "B.2"]})) == ids
    with pytest.raises(ValueError, match="not text"):
        genomes.gene_table_sha("genes.gtf")


def test_gtf_genes_of_a_url(tmp_path, monkeypatch):
    import shutil

    import sclab._io

    gtf = write(tmp_path / "e.gtf.gz", ENSEMBL_GTF, gz=True)
    fetched = []

    def download(url, dest_dir):
        fetched.append(url)
        return Path(shutil.copy(gtf, Path(dest_dir) / "e.gtf.gz"))

    monkeypatch.setattr(sclab._io, "_download_url", download)
    url = "https://example.org/e.gtf.gz"
    pd.testing.assert_frame_equal(genomes.gtf_genes(url), genomes.gtf_genes(gtf))
    assert genomes.gtf_gene_ids(url) == ["ENSG00000223972", "ENSG00000186092"]
    assert fetched == [url, url]


# -- gene id prefixes, descriptions, table sources -----------------------------

ENSEMBL_GFF3 = f"""##gff-version 3
#!genome-build GRCh38.p14
1{T}ensembl_havana{T}gene{T}1{T}9{T}.{T}-{T}.{T}ID=gene:ENSG00000141510;Name=TP53;biotype=protein_coding;description=tumor protein p53 [Source:HGNC Symbol%3BAcc:HGNC:11998];gene_id=ENSG00000141510;logic_name=ensembl_havana_gene_homo_sapiens;version=19
1{T}ensembl_havana{T}mRNA{T}1{T}9{T}.{T}-{T}.{T}ID=transcript:ENST00000269305;Parent=gene:ENSG00000141510;Name=TP53-201;biotype=protein_coding;transcript_id=ENST00000269305
1{T}ensembl_havana{T}exon{T}1{T}9{T}.{T}-{T}.{T}Parent=transcript:ENST00000269305;Name=ENSE00001146308;exon_id=ENSE00001146308
1{T}havana{T}ncRNA_gene{T}20{T}29{T}.{T}+{T}.{T}ID=gene:ENSG00000243485;Name=MIR1302-2HG;biotype=lncRNA;description=MIR1302-2 host gene [Source:HGNC Symbol%3BAcc:HGNC:52482];gene_id=ENSG00000243485
1{T}havana{T}lnc_RNA{T}20{T}29{T}.{T}+{T}.{T}ID=transcript:ENST00000473358;Parent=gene:ENSG00000243485;biotype=lncRNA
1{T}havana{T}pseudogene{T}40{T}49{T}.{T}+{T}.{T}ID=gene:ENSG00000223972;Name=DDX11L1;biotype=transcribed_unprocessed_pseudogene;description=DEAD/H-box helicase 11 like 1 (pseudogene) [Source:HGNC Symbol%3BAcc:HGNC:37102];gene_id=ENSG00000223972
1{T}havana{T}pseudogenic_transcript{T}40{T}49{T}.{T}+{T}.{T}ID=transcript:ENST00000450305;Parent=gene:ENSG00000223972;biotype=transcribed_unprocessed_pseudogene
"""
NCBI_GFF3 = f"""##gff-version 3
#!genome-build GRCh38.p14
NC_000017.11{T}BestRefSeq{T}gene{T}7661779{T}7687538{T}.{T}-{T}.{T}ID=gene-TP53;Dbxref=GeneID:7157,HGNC:HGNC:11998;Name=TP53;description=tumor protein p53;gbkey=Gene;gene=TP53;gene_biotype=protein_coding
NC_000017.11{T}BestRefSeq{T}mRNA{T}7661779{T}7687538{T}.{T}-{T}.{T}ID=rna-NM_000546.6;Parent=gene-TP53;Dbxref=GeneID:7157;Name=NM_000546.6;gbkey=mRNA;gene=TP53;product=tumor protein p53%2C transcript variant 1;transcript_id=NM_000546.6
NC_000017.11{T}BestRefSeq{T}CDS{T}7661779{T}7661822{T}.{T}-{T}0{T}ID=cds-NP_000537.3;Parent=rna-NM_000546.6;Dbxref=GeneID:7157;Name=NP_000537.3;gbkey=CDS;gene=TP53;product=cellular tumor antigen p53;protein_id=NP_000537.3
NC_000001.11{T}BestRefSeq{T}gene{T}14362{T}29370{T}.{T}-{T}.{T}ID=gene-WASH7P;Dbxref=GeneID:653635,HGNC:HGNC:38034;Name=WASH7P;gbkey=Gene;gene=WASH7P;gene_biotype=transcribed_pseudogene;pseudo=true
NC_000001.11{T}BestRefSeq{T}transcript{T}14362{T}29370{T}.{T}-{T}.{T}ID=rna-NR_024540.1;Parent=gene-WASH7P;Dbxref=GeneID:653635;gbkey=misc_RNA;gene=WASH7P;product=WASP family homolog 7%2C pseudogene;pseudo=true
NC_000001.11{T}BestRefSeq{T}exon{T}29321{T}29370{T}.{T}-{T}.{T}ID=exon-NR_024540.1-1;Parent=rna-NR_024540.1;gbkey=misc_RNA;product=other
"""
VEUPATH_GFF3 = f"""##gff-version 3
TGME49_chrIa{T}VEuPathDB{T}protein_coding_gene{T}9583{T}12001{T}.{T}-{T}.{T}ID=TGME49_200010;description=hypothetical protein;ebi_biotype=protein_coding
TGME49_chrIa{T}VEuPathDB{T}mRNA{T}9583{T}12001{T}.{T}-{T}.{T}ID=TGME49_200010-t26_1;Parent=TGME49_200010;description=hypothetical protein;gene_ebi_biotype=protein_coding
TGME49_chrIa{T}VEuPathDB{T}exon{T}9583{T}12001{T}.{T}-{T}.{T}ID=exon_TGME49_200010-E1;Parent=TGME49_200010-t26_1
TGME49_chrIa{T}VEuPathDB{T}ncRNA_gene{T}20000{T}20100{T}.{T}+{T}.{T}ID=TGME49_412270;description=unspecified product;ebi_biotype=snRNA
TGME49_chrIa{T}VEuPathDB{T}snRNA{T}20000{T}20100{T}.{T}+{T}.{T}ID=TGME49_412270-t26_1;Parent=TGME49_412270;description=unspecified product
TGME49_chrIa{T}VEuPathDB{T}protein_coding_gene{T}30000{T}35000{T}.{T}+{T}.{T}ID=TGME49_200020;Name=SRS29B;description=SAG-related sequence SRS29B%2C putative
"""


def test_gtf_genes_of_ensembl_ncbi_and_veupathdb_gff3():
    ens = genomes.gtf_genes(ENSEMBL_GFF3.encode())
    assert ens.to_dict("list") == {
        "gene_id": ["ENSG00000141510", "ENSG00000243485", "ENSG00000223972"],
        "gene_name": ["TP53", "MIR1302-2HG", "DDX11L1"],
        "description": [
            "tumor protein p53 [Source:HGNC Symbol;Acc:HGNC:11998]",
            "MIR1302-2 host gene [Source:HGNC Symbol;Acc:HGNC:52482]",
            "DEAD/H-box helicase 11 like 1 (pseudogene) "
            "[Source:HGNC Symbol;Acc:HGNC:37102]",
        ],
    }  # fmt: skip
    # NCBI: the gene's description=, else the product= of its first child
    ncbi = genomes.gtf_genes(io.StringIO(NCBI_GFF3))
    assert ncbi.to_dict("list") == {
        "gene_id": ["TP53", "WASH7P"],
        "gene_name": ["TP53", "WASH7P"],
        "description": ["tumor protein p53", "WASP family homolog 7, pseudogene"],
    }
    assert genomes.gtf_gene_ids(NCBI_GFF3.encode()) == ["TP53", "WASH7P"]
    veu = genomes.gtf_genes(VEUPATH_GFF3.encode())
    assert veu.to_dict("list") == {
        "gene_id": ["TGME49_200010", "TGME49_412270", "TGME49_200020"],
        "gene_name": [None, None, "SRS29B"],
        "description": ["hypothetical protein", "unspecified product",
                        "SAG-related sequence SRS29B, putative"],
    }  # fmt: skip
    # GTF: gene_description / description
    gtf = (
        f'1{T}e{T}gene{T}1{T}9{T}.{T}+{T}.{T}gene_id "A"; gene_description "alpha";\n'
        f'1{T}e{T}exon{T}1{T}9{T}.{T}+{T}.{T}gene_id "B"; description "beta";\n'
    )
    assert genomes.gtf_genes(gtf.encode())["description"].tolist() == ["alpha", "beta"]


def test_gene_ids_lose_their_prefix_everywhere():
    # the gene_id= fallback (any feature) kept its prefix up to 0.5.0.dev97
    gff3 = (
        f"##gff-version 3\n"
        f"1{T}c{T}exon{T}1{T}9{T}.{T}+{T}.{T}ID=e1;gene_id=gene:mCherry\n"
        f"1{T}c{T}exon{T}1{T}9{T}.{T}+{T}.{T}ID=e2;gene_id=transcript-GFP\n"
    )
    assert genomes.gtf_gene_ids(gff3.encode()) == ["mCherry", "GFP"]
    # GTF too; one prefix only
    gtf = f'1{T}e{T}exon{T}1{T}9{T}.{T}+{T}.{T}gene_id "rna-gene:X";\n'
    assert genomes.gtf_gene_ids(gtf.encode()) == ["gene:X"]


REPRO_GFF3 = f"""##gff-version 3
1{T}lab{T}gene{T}1{T}100{T}.{T}+{T}.{T}ID=gene:X1;Name=gene3;gene_id=X1
1{T}lab{T}gene{T}200{T}300{T}.{T}+{T}.{T}ID=gene:X2;Name=gene4;gene_id=X2
"""


def test_read_gene_annotation_id_attr_loses_the_prefix(tmp_path):
    gff = write(tmp_path / "x.gff3", REPRO_GFF3)
    assert genomes.gtf_gene_ids(gff) == ["X1", "X2"]
    assert genomes.gtf_genes(gff)["gene_id"].tolist() == ["X1", "X2"]
    for id_attr in (None, "ID", "gene_id"):
        df = read_gene_annotation(gff, feature="gene", id_attr=id_attr)
        assert df.index.tolist() == ["X1", "X2"], id_attr
    # var names that still carry it match on the retry (prefixes stripped)
    adata = anndata.AnnData(np.ones((1, 2)), var=var_frame(["gene:X1", "gene:X2"]))
    table = read_gene_annotation(gff, id_attr="ID")
    summary = attach(adata, table)
    assert summary["matched"] == 2 and summary["strip_version"] is True
    assert adata.var["symbol"].tolist() == ["gene3", "gene4"]


def attach(adata, table):
    from sclab._gene_annotation import attach_gene_info

    return attach_gene_info(adata, table, columns=["symbol"])


def test_gene_table_sha_normalizes_ids_only():
    plain = pd.DataFrame({"gene_id": ["ENSG1", "TP53"], "gene_name": ["gene-a", "b"]})
    prefixed = plain.assign(gene_id=["gene:ENSG1", "gene-TP53"])
    sha = genomes.gene_table_sha(plain)
    assert genomes.gene_table_sha(prefixed) == sha
    assert genomes.gene_table_sha(["rna-ENSG1", "TP53"]) == genomes.gene_table_sha(
        ["ENSG1", "TP53"]
    )
    # names are not ids: kept
    assert genomes.gene_table_sha(plain.assign(gene_name=["a", "b"])) != sha
    # descriptions are not read
    described = plain.assign(description=["one", "two"])
    assert genomes.gene_table_sha(described) == sha
    # as 0.5.0.dev97 hashed it: ids as they are
    assert genomes._table_sha(prefixed, normalize_ids=False) != sha
    assert genomes._table_sha(plain, normalize_ids=False) == sha


def test_assign_components_strips_id_prefixes():
    reg = genomes.load(LIBRARY)
    names = ["gene:TGME49_200010", "TGME49_200020.1", "SRS29B", "gene-TGME49_9"]
    table = ["TGME49_200010", "rna-TGME49_200020"]
    s = genomes.assign_components(names, "lab:hs-tg-gfp", reg,
                                  {"builtin:ME49": table})  # fmt: skip
    assert s.notna().tolist() == [True, True, False, False]
    frame = pd.DataFrame({"gene_id": ["gene:TGME49_200010"], "gene_name": ["SRS29B"]})
    s = genomes.assign_components(names, "lab:hs-tg-gfp", reg,
                                  {"builtin:ME49": frame})  # fmt: skip
    assert s.notna().tolist() == [True, False, True, False]


def test_read_gene_table(tmp_path):
    tsv = ("gene_id\tgene_name\tdescription\tother\n"
           "gene:A1\tsym1\tfirst gene\tx\nB2\t\t\ty\n")  # fmt: skip
    expected = {"gene_id": ["A1", "B2"], "gene_name": ["sym1", None],
                "description": ["first gene", None]}  # fmt: skip
    path = write(tmp_path / "genes.tsv", tsv)
    gz = write(tmp_path / "genes.txt.gz", tsv, gz=True)
    for src in (path, str(path), gz, tsv.encode(), io.BytesIO(gz.read_bytes()),
                io.StringIO(tsv)):  # fmt: skip
        assert genomes.read_gene_table(src).to_dict("list") == expected
    # a CSV: by its extension, or a header with commas and no tab; aliases
    csv = "\ufeffID,symbol,product\nA1,\"sym,1\",p\n"
    got = {"gene_id": ["A1"], "gene_name": ["sym,1"], "description": ["p"]}
    path = write(tmp_path / "g.csv", csv)
    assert genomes.read_gene_table(path).to_dict("list") == got
    assert genomes.read_gene_table(csv.encode()).to_dict("list") == got
    # the columns found only
    ids = genomes.read_gene_table(b"id\nA1\nA2\n")
    assert ids.to_dict("list") == {"gene_id": ["A1", "A2"]}
    assert genomes.gene_table_sha(ids) == genomes.gene_table_sha(["A1", "A2"])
    with pytest.raises(ValueError, match="needs a gene id column"):
        genomes.read_gene_table(b"foo\tbar\n1\t2\n")


def test_read_gene_source_dispatch(tmp_path, monkeypatch):
    import shutil

    import sclab._io

    tsv = "gene_id\tgene_name\nENSG00000141510\tTP53\n"
    table = {"gene_id": ["ENSG00000141510"], "gene_name": ["TP53"]}
    for name in ("t.tsv", "t.txt", "t.tsv.gz", "t.unknown", "t"):
        p = write(tmp_path / name, tsv, gz=name.endswith(".gz"))
        assert genomes.read_gene_source(p).to_dict("list") == table, name
    gff = write(tmp_path / "e.gff3.gz", ENSEMBL_GFF3, gz=True)
    genes = genomes.gtf_genes(gff)
    for src in (gff, str(gff), ENSEMBL_GFF3.encode(), io.StringIO(ENSEMBL_GFF3),
                write(tmp_path / "e.dat", ENSEMBL_GFF3)):  # fmt: skip
        pd.testing.assert_frame_equal(genomes.read_gene_source(src), genes)
    # a GTF without a header, by its content
    gtf = genomes.read_gene_source(ENSEMBL_GTF.split("\n", 2)[2].encode())
    assert gtf["gene_id"].tolist() == ["ENSG00000223972", "ENSG00000186092"]

    class Stream(io.RawIOBase):  # not seekable
        def __init__(self, data):
            self.data = io.BytesIO(data)

        def readable(self):
            return True

        def readinto(self, b):
            return self.data.readinto(b)

    stream = io.BufferedReader(Stream(gzip.compress(tsv.encode())))
    got = genomes.read_gene_source(stream)
    assert got.to_dict("list") == table
    # a prefix-stripped table of the same annotation: the same sha
    stripped = genomes.read_gene_table(
        genes[["gene_id", "gene_name"]].to_csv(sep="\t", index=False).encode()
    )
    prefixed = genomes.read_gene_table(  # an id column as the GFF3 has it: gene:…
        b"gene_id\tgene_name\ngene:ENSG00000141510\tTP53\n"
        b"gene:ENSG00000243485\tMIR1302-2HG\ngene:ENSG00000223972\tDDX11L1\n"
    )
    assert genomes.gene_table_sha(stripped) == genomes.gene_table_sha(genes)
    assert genomes.gene_table_sha(prefixed) == genomes.gene_table_sha(genes)

    # URLs: downloaded once, the extension of the URL's path decides
    fetched = []

    def download(url, dest_dir):
        fetched.append(url)
        src = tmp_path / ("t.tsv" if ".tsv" in url else "e.gff3.gz")
        return Path(shutil.copy(src, Path(dest_dir) / Path(url.split("?")[0]).name))

    monkeypatch.setattr(sclab._io, "_download_url", download)
    url = "https://example.org/data/t.tsv?download=1"
    assert genomes.read_gene_source(url).to_dict("list") == table
    assert genomes.read_gene_table(url).to_dict("list") == table
    gff_url = "https://example.org/e.gff3.gz"
    pd.testing.assert_frame_equal(genomes.read_gene_source(gff_url), genes)
    assert fetched == [url, url, gff_url]


def test_read_gene_table_biomart_headers_and_overrides():
    biomart = ("Gene stable ID\tGene name\tGene description\n"
               "ENSG00000141510\tTP53\ttumor protein p53\n")  # fmt: skip
    expected = {"gene_id": ["ENSG00000141510"], "gene_name": ["TP53"],
                "description": ["tumor protein p53"]}  # fmt: skip
    assert genomes.read_gene_table(biomart.encode()).to_dict("list") == expected
    # case, spaces and underscores ignored; gene_symbol is a name
    for header in ("GENE_ID\tGene Name\tDESC", "Gene_Id\tgene_symbol\tProduct"):
        text = header + "\nENSG00000141510\tTP53\ttumor protein p53\n"
        assert genomes.read_gene_table(text.encode()).to_dict("list") == expected
    # the columns named instead
    text = b"acc\tlabel\tnote\tName\ngene:A1\ts1\tn1\tother\n"
    got = genomes.read_gene_table(
        text, id_column="acc", name_column="label", description_column="note"
    )
    assert got.to_dict("list") == {
        "gene_id": ["A1"], "gene_name": ["s1"], "description": ["n1"]
    }
    assert genomes.read_gene_table(text, id_column="acc").to_dict("list") == {
        "gene_id": ["A1"], "gene_name": ["other"]
    }
    with pytest.raises(ValueError, match=r"No column\(s\) \['nope'\]"):
        genomes.read_gene_table(text, name_column="nope")
    with pytest.raises(ValueError, match="needs a gene id column.*id_column="):
        genomes.read_gene_table(b"acc\tlabel\nA1\ts1\n")


def test_table_column_picks_unchanged_for_exact_aliases():
    # an exact alias wins over a case variant, in the aliases' order, as before
    frame = pd.DataFrame({"GENE_ID": ["X1"], "id": ["A1"], "Name": ["n"],
                          "SYMBOL": ["s"]})  # fmt: skip
    assert list(genomes._table_frame(frame).columns) == ["id", "Name"]
    frame = pd.DataFrame({"ID": ["A1"], "gene_id": ["B2"], "name": ["n"]})
    assert list(genomes._table_frame(frame).columns) == ["gene_id", "name"]
    # the same sha for the same picks, whatever the headers
    a = pd.DataFrame({"gene_id": ["gene:A1", "B2"], "gene_name": ["a", None]})
    b = pd.DataFrame({"Gene stable ID": ["B2", "A1"], "Gene name": [None, "a"]})
    assert genomes.gene_table_sha(a) == genomes.gene_table_sha(b)
    assert genomes.gene_table_sha(a) == genomes._table_sha(a, normalize_ids=True)
    # assign_components reads the same aliases (also an index so named)
    reg = genomes.load(LIBRARY)
    names = ["TGME49_200010", "SRS29B", "TGME49_9"]
    biomart = pd.DataFrame({"GENE NAME": ["SRS29B"]},
                           index=pd.Index(["TGME49_200010"], name="Gene stable ID"))
    s = genomes.assign_components(names, "lab:me49", reg, {"builtin:ME49": biomart})
    assert s.notna().tolist() == [True, True, False]


# tables and the gene_table_sha sclab 0.5.0.dev98 (3b6d401) gave of its
# read_gene_source of each: exact aliases only (computed with that code)
DEV98_TABLES = {
    "a.tsv": ("gene_id\tGene name\ngene:TGME49_200010\tSAG1\nTGME49_200030.2\t"
              "Actb\n", "sha256:f0a09e822a52319609adced151f084887fcca3f593417f21b8"
              "83c39968ee9a98"),
    "b.tsv": ("GENE_ID\tName\tdescription\nTGME49_200010\tSAG1\tsurface antigen\n"
              "TGME49_200030.2\tActb\t\n", "sha256:6d836c66b885098c45f3dfb68df385"
              "5e0ee07aa1dfec87af70d9243472671060"),
    "c.csv": ("Gene stable ID,symbol,Gene description\nTGME49_200010,SAG1,x\n"
              "TGME49_200030.2,,y\n", "sha256:ecd1a7720b0044a2f4583a612344ef347c"
              "9055493fbec52e0a10f87a73b48185"),
    "d.tsv": ("gene_id\tgene_name\ngene:TGME49_200010\tSAG1\nTGME49_200030.2\t"
              "Actb\n", "sha256:0810b96e28434af9007cade3d6473fd62430e8ce2986d62f"
              "7609d90291447429"),
}  # fmt: skip


@pytest.mark.parametrize("name", list(DEV98_TABLES))
def test_dev98_table_reading_reproduces_its_sha(tmp_path, name):
    text, dev98_sha = DEV98_TABLES[name]
    path = write(tmp_path / name, text)
    old = genomes.read_gene_source(path, _dev98=True)
    assert genomes.gene_table_sha(old) == dev98_sha
    today = genomes.gene_table_sha(genomes.read_gene_source(path))
    # only the exact aliases read the same as today
    assert (today == dev98_sha) is (name == "d.tsv")
    # an annotation was read as today: no dev98 reading
    gtf = write(tmp_path / "g.gtf", 'c\ts\tgene\t1\t9\t.\t+\t.\tgene_id "A1";\n')
    assert genomes.read_gene_source(gtf, _dev98=True) is None


def test_source_holds(tmp_path):
    tsv = write(tmp_path / "g.tsv", "gene_id\tgene_name\ngene:A1\ta\nB2\tb\n")
    table = genomes.read_gene_source(tsv)
    got = genomes.source_holds(tsv, table)
    sha = genomes.gene_table_sha(table)
    assert got == {"ok": True, "source_n": 2, "source_sha": sha, "table_n": 2,
                   "table_sha": sha, "error": None}  # fmt: skip
    other = ["A1"]
    got = genomes.source_holds(str(tsv), other)
    assert got["ok"] is False and got["error"] is None
    assert (got["source_n"], got["table_n"]) == (2, 1)
    assert got["table_sha"] == genomes.gene_table_sha(other) != got["source_sha"]
    got = genomes.source_holds(tmp_path / "missing.tsv", table)
    assert got["ok"] is False and got["error"].startswith("FileNotFoundError: ")
    assert got["source_n"] is None and got["source_sha"] is None
    assert (got["table_n"], got["table_sha"]) == (2, sha)
    with pytest.raises(ValueError):  # not a table: the caller's error
        genomes.source_holds(tsv, "A1")
