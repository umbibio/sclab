"""Gene alias tables: reading (hosted long TSV, VEuPathDB GeneAliases),
resolving old ids, and attach_gene_info through them. All data made up."""

import gzip
import io
import json
import shutil
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import pytest

from sclab import genomes
from sclab._gene_annotation import attach_gene_info, read_gene_annotation
from sclab.preprocess._add_metadata import read_table

T = "\t"
STEM = "PlasmoDB-72_PfakeX"
# VEuPathDB GeneAliases: no header, LF, current id then any number of past ids
VEUPATHDB = (
    "PFX_0100100\tOLD_1\tOLD_1b\n"
    "PFX_0100200\tOLD_2\n"
    "PFX_0100300\tOLD_SPLIT\n"
    "PFX_0100400\tOLD_SPLIT\tMAL1.100\n"
    "PFX_0100500\tPFX_0100200\n"  # an old id that is another gene's current id
)
# the hosted long table: symbols next to old ids; transcript-suffixed targets
LONG = (
    "alias\tgene_id\tkind\tsource\n"
    "OLD_1\tPFX_0100100\told_id\tPlasmoDB\n"
    "VAR1\tPFX_0100100\tsymbol\tGFF\n"
    "RIF\tPFX_0100300\tsymbol\tGFF\n"
    "RIF\tPFX_0100400\tsymbol\tGFF\n"
    "OLD_T\tPFX_0100600.1\told_id\tPlasmoDB\n"
    "OLD_T\tPFX_0100600.2\told_id\tPlasmoDB\n"
    "syn6\tPFX_0100600\tsynonym\tPlasmoDB\n"
)
GENES = (
    "gene_id\tname\tdescription\tbiotype\n"
    "PFX_0100100\tVAR1\terythrocyte membrane protein 1, PfEMP1\tprotein_coding\n"
    "PFX_0100200\t\trifin\tprotein_coding\n"
    "PFX_0100300\tRIF\tprotein A\tprotein_coding\n"
    "PFX_0100400\tRIF\tprotein B\tprotein_coding\n"
    "PFX_0100500\t\tunspecified product\tncRNA\n"
    "PFX_0100600\tSIX\tsix\tprotein_coding\n"
)
# VEuPathDB-style GFF3: three gene feature types, Name on some only,
# URL-encoded descriptions, ebi_biotype
GFF = (
    "##gff-version 3\n"
    f"c1{T}VEuPathDB{T}protein_coding_gene{T}1{T}90{T}.{T}+{T}.{T}"
    "ID=PFX_0100100;Name=VAR1;description=erythrocyte membrane protein 1%2C PfEMP1"
    ";ebi_biotype=protein_coding\n"
    f"c1{T}VEuPathDB{T}mRNA{T}1{T}90{T}.{T}+{T}.{T}"
    "ID=PFX_0100100.1;Parent=PFX_0100100;description=other%3B text\n"
    f"c1{T}VEuPathDB{T}ncRNA_gene{T}100{T}190{T}.{T}-{T}.{T}"
    "ID=PFX_0100500;description=unspecified product;ebi_biotype=ncRNA\n"
    f"c1{T}VEuPathDB{T}pseudogene{T}200{T}290{T}.{T}+{T}.{T}"
    "ID=PFX_0100700;description=SAG-related sequence%2C pseudogene"
    ";ebi_biotype=pseudogene\n"
)


def listed(values) -> list:
    """Values as a list, missing ones None (pandas 3 strings give NaN)."""
    return [None if pd.isna(v) else v for v in values]


def write(path: Path, text: str, gz: bool = False) -> Path:
    if gz:
        with gzip.open(path, "wt") as f:
            f.write(text)
    else:
        path.write_text(text)
    return path


@pytest.fixture
def files(tmp_path):
    return {
        "veupathdb": write(tmp_path / f"{STEM}_GeneAliases.txt", VEUPATHDB),
        "long": write(tmp_path / f"{STEM}.aliases.tsv.gz", LONG, gz=True),
        "genes": write(tmp_path / f"{STEM}.genes.tsv.gz", GENES, gz=True),
        "gff": write(tmp_path / "PlasmoDB-68_PfakeX.gff", GFF),
    }


def test_stem_parts_and_hosted_urls():
    assert genomes._stem_parts("Ensembl-116_Homo_sapiens.GRCh38") == {
        "source": "Ensembl", "release": "116", "genome": "Homo_sapiens.GRCh38"
    }  # fmt: skip
    for name in (
        "PlasmoDB-72_Pfalciparum3D7",
        "PlasmoDB-72_Pfalciparum3D7_GeneAliases.txt",
        "/data/PlasmoDB-72_Pfalciparum3D7.gff",
        "https://ref.sclab.bio/v1/PlasmoDB-72_Pfalciparum3D7/"
        "PlasmoDB-72_Pfalciparum3D7.aliases.tsv.gz",
    ):
        assert genomes._stem_parts(name) == {
            "source": "PlasmoDB", "release": "72", "genome": "Pfalciparum3D7"
        }, name  # fmt: skip
    hs = genomes._stem_parts("Ensembl-116_Homo_sapiens.GRCh38.genes.tsv.gz")
    assert hs["genome"] == "Homo_sapiens.GRCh38"
    assert genomes._stem_parts("Homo_sapiens.GRCh38.116.gtf.gz") == {}
    assert genomes._stem_parts("genes.tsv") == {}
    assert genomes._hosted("Ensembl-116_Homo_sapiens.GRCh38", "genes.tsv.gz") == (
        "https://ref.sclab.bio/v1/Ensembl-116_Homo_sapiens.GRCh38/"
        "Ensembl-116_Homo_sapiens.GRCh38.genes.tsv.gz"
    )
    for not_stem in ("genes.tsv", "PlasmoDB-72_Pf3D7_GeneAliases.txt",
                     "data/PlasmoDB-72_Pf3D7", "https://x.org/PlasmoDB-72_Pf3D7"):  # fmt: skip
        assert genomes._hosted(not_stem, "genes.tsv.gz") == not_stem


def test_read_gene_aliases_veupathdb(files):
    got = genomes.read_gene_aliases(files["veupathdb"])
    assert list(got.columns) == list(genomes.ALIAS_COLUMNS)
    assert got[["alias", "gene_id"]].values.tolist() == [
        ["OLD_1", "PFX_0100100"], ["OLD_1b", "PFX_0100100"],
        ["OLD_2", "PFX_0100200"], ["OLD_SPLIT", "PFX_0100300"],
        ["OLD_SPLIT", "PFX_0100400"], ["MAL1.100", "PFX_0100400"],
        ["PFX_0100200", "PFX_0100500"],
    ]  # fmt: skip
    assert set(got["kind"]) == {"old_id"} and set(got["source"]) == {"PlasmoDB"}
    assert set(got["source_release"]) == {"72"} and set(got["genome"]) == {"PfakeX"}
    assert got.attrs["source"] == str(files["veupathdb"])
    # explicit format; CRLF and blank lines; bytes have no file name
    crlf = VEUPATHDB.replace("\n", "\r\n") + "\r\n"
    same = genomes.read_gene_aliases(crlf.encode(), format="veupathdb")
    assert same[["alias", "gene_id", "kind"]].equals(got[["alias", "gene_id", "kind"]])
    assert same["source"].isna().all() and same["genome"].isna().all()


def test_read_gene_aliases_long(files):
    got = genomes.read_gene_aliases(files["long"])
    assert got["kind"].tolist() == ["old_id", "symbol", "symbol", "symbol",
                                    "old_id", "old_id", "synonym"]  # fmt: skip
    assert got["source"].tolist()[:2] == ["PlasmoDB", "GFF"]  # the file's own
    assert set(got["source_release"]) == {"72"} and set(got["genome"]) == {"PfakeX"}
    plain = genomes.read_gene_aliases(io.StringIO("alias\tgene_id\nA\tB\n"))
    assert plain.values.tolist() == [["A", "B", None, None, None, None]]
    with pytest.raises(ValueError, match="format must be one of"):
        genomes.read_gene_aliases(files["long"], format="ncbi")
    with pytest.raises(ValueError, match="needs the columns"):
        genomes.read_gene_aliases(b"alias\tx\nA\tB\n", format="long")


def test_stems_and_urls_are_downloaded(files, monkeypatch, tmp_path):
    import sclab._io

    fetched = []

    def download(url, dest_dir):
        fetched.append(url)
        kind = "long" if url.endswith("aliases.tsv.gz") else "genes"
        return Path(shutil.copy(files[kind], Path(dest_dir) / Path(url).name))

    monkeypatch.chdir(tmp_path / "..")  # no file named like the stem here
    monkeypatch.setattr(sclab._io, "_download_url", download)
    aliases = genomes.read_gene_aliases(STEM)
    assert len(aliases) == 7 and aliases.attrs["source"] == STEM
    assert set(aliases["source_release"]) == {"72"}
    genes = genomes.read_gene_source(STEM)
    assert genes.columns.tolist() == ["gene_id", "gene_name", "description", "biotype"]
    url = f"https://ref.sclab.bio/v1/{STEM}/{STEM}"
    assert fetched == [f"{url}.aliases.tsv.gz", f"{url}.genes.tsv.gz"]


def test_hosted_genes_tsv_reads(files):
    got = genomes.read_gene_table(files["genes"])
    assert got.columns.tolist() == ["gene_id", "gene_name", "description", "biotype"]
    assert got.iloc[0].tolist() == [
        "PFX_0100100", "VAR1", "erythrocyte membrane protein 1, PfEMP1",
        "protein_coding",
    ]  # fmt: skip
    assert got["gene_name"].tolist()[1] is None
    # biotype does not change the sha (ids and names only)
    no_biotype = got.drop(columns="biotype")
    assert genomes.gene_table_sha(got) == genomes.gene_table_sha(no_biotype)


def test_veupathdb_gff_feature_types_and_decoding(files):
    genes = read_gene_annotation(files["gff"])
    assert genes.index.tolist() == ["PFX_0100100", "PFX_0100500", "PFX_0100700"]
    assert listed(genes["symbol"]) == ["VAR1", None, None]
    assert listed(genes["biotype"]) == ["protein_coding", "ncRNA", "pseudogene"]
    assert listed(genes["description"]) == [
        "erythrocyte membrane protein 1, PfEMP1", "unspecified product",
        "SAG-related sequence, pseudogene",
    ]  # fmt: skip
    table = genomes.gtf_genes(files["gff"])
    assert table["gene_id"].tolist() == genes.index.tolist()
    assert table["description"].tolist() == listed(genes["description"])


IDS = {
    "PFX_0100100": ("PFX_0100100", "same", "PFX_0100100"),
    "gene:PFX_0100300.1": ("PFX_0100300", "same", "PFX_0100300"),  # prefix, version
    "PFX_0100200": ("PFX_0100200", "same", "PFX_0100200"),  # current beats alias
    "OLD_1": ("PFX_0100100", "renamed", "PFX_0100100"),
    "OLD_1b.2": ("PFX_0100100", "renamed", "PFX_0100100"),  # version stripped
    "MAL1.100": ("PFX_0100400", "renamed", "PFX_0100400"),  # exact match first
    "OLD_SPLIT": (None, "ambiguous", "PFX_0100300;PFX_0100400"),
    "NOPE": (None, "unknown", ""),
}


def test_resolve_gene_ids_statuses(files):
    aliases = genomes.read_gene_aliases(files["veupathdb"])
    got = genomes.resolve_gene_ids(list(IDS), aliases)
    assert got.index.tolist() == list(IDS)
    assert list(got.columns) == ["gene_id", "status", "targets"]
    assert [tuple(r) for r in got.values.tolist()] == list(IDS.values())


def test_resolve_symbols_synonyms_and_transcript_targets(files):
    aliases = genomes.read_gene_aliases(files["long"])
    ids = ["VAR1", "RIF", "OLD_T", "syn6", "PFX_0100600"]
    got = genomes.resolve_gene_ids(ids, aliases)
    assert got["status"].tolist() == ["renamed", "ambiguous", "renamed", "renamed",
                                      "same"]  # fmt: skip
    assert got.loc["VAR1", "gene_id"] == "PFX_0100100"
    assert got.loc["RIF", "targets"] == "PFX_0100300;PFX_0100400"
    assert got.loc["OLD_T", "gene_id"] == "PFX_0100600"  # .1 / .2: one target
    # a gene table extends the current ids
    genes = genomes.read_gene_table(files["genes"])
    alone = genomes.resolve_gene_ids(["PFX_0100500"], aliases)
    assert alone["status"].tolist() == ["unknown"]
    extended = genomes.resolve_gene_ids(["PFX_0100500"], aliases, genes=genes)
    assert extended["status"].tolist() == ["same"]


def test_resolve_versioned_current_ids():
    aliases = pd.DataFrame(
        {"alias": ["OLD_A", "MAL13P1.100", "OLD_B"],
         "gene_id": ["ENSGF1", "PF_1", "ENSGF2.1"]}
    )  # fmt: skip
    genes = ["ENSGF1.15", "ENSGF2.7", "ENSGF3.2", "MAL13P1.5", "TWO.1", "TWO.2"]
    cases = {
        "ENSGF1": ("ENSGF1.15", "same"),  # aliases write it without
        "ENSGF2": ("ENSGF2.7", "same"),
        "gene:ENSGF3": ("ENSGF3.2", "same"),
        "ENSGF3.9": (None, "unknown"),  # another version: not the same gene
        "OLD_A.4": ("ENSGF1.15", "renamed"),  # the target as the table writes it
        "MAL13P1.100": ("PF_1", "renamed"),  # an alias beats MAL13P1.5's base
        "MAL13P1.200": (None, "unknown"),  # nor the alias MAL13P1.100
        "ENSGF1.3": (None, "unknown"),  # aliases write ENSGF1, the table .15
        "PF_1.3": ("PF_1", "same"),  # a version the current id lacks
        "MAL13P1.5": ("MAL13P1.5", "same"),
        "TWO": (None, "unknown"),  # two current ids share the base
        "TWO.2": ("TWO.2", "same"),
    }
    got = genomes.resolve_gene_ids(list(cases), aliases, genes=genes)
    assert dict(zip(got.index, zip(got["gene_id"], got["status"]))) == cases
    # no alias shares its base: not a version of MAL13P1.5
    alone = genomes.resolve_gene_ids(
        ["MAL13P1.200"], aliases[:0], genes=["MAL13P1.5"]
    )
    assert alone["status"].tolist() == ["unknown"]


def test_attach_versioned_table_unversioned_names(files):
    table = pd.DataFrame(
        {"symbol": ["HA"]}, index=pd.Index(["ENSGF1.15"], name="gene_id")
    )
    adata = anndata.AnnData(np.ones((2, 2), dtype=np.float32),
                            var=pd.DataFrame(index=["ENSGF1", "ENSGF9"]))  # fmt: skip
    attach_gene_info(adata, table, aliases=str(files["veupathdb"]))
    assert listed(adata.var["gene_id_status"]) == ["same", "unknown"]
    assert listed(adata.var["gene_id_current"]) == ["ENSGF1.15", None]
    assert listed(adata.var["symbol"]) == ["HA", None]


def make_adata():
    names = ["PFX_0100100", "OLD_2", "OLD_SPLIT", "NOPE", "OLD_1"]
    return anndata.AnnData(np.ones((3, 5), dtype=np.float32),
                           var=pd.DataFrame(index=names))  # fmt: skip


def test_attach_through_aliases(files):
    adata = make_adata()
    summary = attach_gene_info(
        adata, str(files["genes"]), aliases=str(files["veupathdb"]),
        alignment_release="68",
    )  # fmt: skip
    var = adata.var
    assert var.index.tolist() == make_adata().var_names.tolist()  # never renamed
    assert listed(var["gene_id_current"]) == [
        "PFX_0100100", "PFX_0100200", None, None, "PFX_0100100"
    ]  # fmt: skip
    assert listed(var["gene_id_status"]) == [
        "same", "renamed", "ambiguous", "unknown", "renamed"
    ]  # fmt: skip
    assert listed(var["symbol"]) == ["VAR1", None, None, None, "VAR1"]
    assert listed(var["biotype"])[:3] == ["protein_coding", "protein_coding", None]
    assert listed(var["description"]) == [
        "erythrocyte membrane protein 1, PfEMP1",
        "rifin · now PFX_0100200",
        "now one of PFX_0100300, PFX_0100400",
        None,
        "erythrocyte membrane protein 1, PfEMP1 · now PFX_0100100",
    ]
    assert summary["matched"] == 3 and summary["total"] == 5
    assert summary["added"] == ["symbol", "biotype", "description",
                                "gene_id_current", "gene_id_status",
                                "gene_id_targets"]  # fmt: skip
    assert var["gene_id_targets"].tolist() == [
        "", "PFX_0100200", "PFX_0100300;PFX_0100400", "", "PFX_0100100"
    ]  # fmt: skip
    counts = {"same": 1, "renamed": 2, "ambiguous": 1, "unknown": 1}
    assert summary["status_counts"] == counts
    provenance = summary["provenance"]
    aliases = genomes.read_gene_aliases(files["veupathdb"])
    assert provenance == {
        "genome": "PfakeX",
        "alignment_release": "68",
        "gene_info": {"source": str(files["genes"]), "release": "72", "n": 6,
                      "sha": genomes.gene_table_sha(
                          genomes.read_gene_table(files["genes"]))},
        "aliases": {"source": str(files["veupathdb"]), "release": "72", "n": 7,
                    "sha": genomes._aliases_sha(aliases)},
        "status_counts": counts,
    }  # fmt: skip
    assert json.loads(adata.uns["sclab"]["gene_info"]) == {"PfakeX": provenance}


def test_attach_without_aliases_unchanged(files):
    a, b = make_adata(), make_adata()
    table = read_gene_annotation(files["gff"])
    s = attach_gene_info(a, table)
    assert "gene_id_status" not in a.var and "sclab" not in a.uns
    assert "provenance" not in s and "status_counts" not in s
    attach_gene_info(b, files["gff"])  # a GFF path: read_gene_annotation, as before
    pd.testing.assert_frame_equal(a.var, b.var)


def test_attach_per_genome_with_a_mask(files, tmp_path):
    tg_aliases = write(tmp_path / "ToxoDB-72_TfakeY_GeneAliases.txt",
                       "TGY_200010\tTgOld_1\n")  # fmt: skip
    tg_genes = pd.DataFrame(
        {"symbol": ["SAG1"], "description": ["surface antigen"]},
        index=pd.Index(["TGY_200010"], name="gene_id"),
    )
    names = ["PFX_0100100", "OLD_2", "TgOld_1", "TGY_200010"]
    adata = anndata.AnnData(np.ones((2, 4), dtype=np.float32),
                            var=pd.DataFrame(index=names))  # fmt: skip
    adata.var["pf"] = [True, True, False, False]
    attach_gene_info(adata, str(files["genes"]), aliases=str(files["veupathdb"]),
                     genes="pf", columns=["symbol", "description"])  # fmt: skip
    assert listed(adata.var["gene_id_status"]) == ["same", "renamed", None, None]
    s = attach_gene_info(adata, tg_genes, aliases=str(tg_aliases),
                         genes=~adata.var["pf"].to_numpy(), on_conflict="replace",
                         columns=["symbol", "description"])  # fmt: skip
    assert s["total"] == 2 and s["matched"] == 2
    var = adata.var
    assert listed(var["gene_id_status"]) == ["same", "renamed", "renamed", "same"]
    assert listed(var["gene_id_current"]) == [
        "PFX_0100100", "PFX_0100200", "TGY_200010", "TGY_200010"
    ]  # fmt: skip
    assert listed(var["symbol"]) == ["VAR1", None, "SAG1", "SAG1"]
    assert listed(var["description"])[1:3] == [
        "rifin · now PFX_0100200", "surface antigen · now TGY_200010"
    ]  # fmt: skip
    records = json.loads(adata.uns["sclab"]["gene_info"])
    assert set(records) == {"PfakeX", "TfakeY"}
    assert records["TfakeY"]["status_counts"] == {
        "same": 1, "renamed": 1, "ambiguous": 0, "unknown": 0
    }  # fmt: skip
    assert records["TfakeY"]["gene_info"]["source"] is None  # a DataFrame given
    with pytest.raises(ValueError, match="boolean mask"):
        attach_gene_info(adata, tg_genes, genes=[1, 0, 1, 0])


@pytest.mark.parametrize("sep", [T, ","])
def test_a_table_read_by_read_table(tmp_path, files, sep):
    """A genes table not indexed by gene_id: its gene_id column still makes a
    gene without an alias row current, and its name is the symbol column."""
    path = tmp_path / ("g.csv" if sep == "," else "g.tsv")
    pd.read_csv(io.StringIO(GENES), sep=T).to_csv(path, sep=sep, index=False)
    names = ["PFX_0100600", "OLD_1"]  # PFX_0100600: no VEuPathDB alias row
    aliases = str(files["veupathdb"])
    for id_column in (None, "gene_id"):
        adata = anndata.AnnData(np.ones((2, 2), dtype=np.float32),
                                var=pd.DataFrame(index=names))  # fmt: skip
        s = attach_gene_info(adata, read_table(path), aliases=aliases,
                             id_column=id_column, columns=["name"])  # fmt: skip
        assert adata.var["gene_id_status"].tolist() == ["same", "renamed"]
        assert listed(adata.var["symbol"]) == ["SIX", "VAR1"]
        assert "name" not in adata.var and s["added"][0] == "symbol"
    # the same table and sha however it is read
    by_path = attach_gene_info(adata, path, aliases=aliases, inplace=False,
                               on_conflict="replace")  # fmt: skip
    assert by_path["provenance"]["gene_info"]["sha"] == s["provenance"]["gene_info"]["sha"]


@pytest.mark.parametrize("missing", [None, np.nan, pd.NA, ""])
def test_missing_description_leaves_only_the_new_id(files, missing):
    table = pd.DataFrame(
        {"description": pd.Series([missing] * 2, dtype=object)},
        index=pd.Index(["PFX_0100100", "PFX_0100300"], name="gene_id"),
    )
    adata = anndata.AnnData(np.ones((2, 2), dtype=np.float32),
                            var=pd.DataFrame(index=["OLD_1", "OLD_SPLIT"]))  # fmt: skip
    attach_gene_info(adata, table, aliases=str(files["veupathdb"]))
    assert adata.var["description"].tolist() == [
        "now PFX_0100100", "now one of PFX_0100300, PFX_0100400"
    ]  # fmt: skip


def test_genome_names_the_record_and_copy_suffix(tmp_path, files):
    for name in (
        "PlasmoDB-72_PfakeX_GeneAliases (2).txt",
        "PlasmoDB-72_PfakeX (1).genes.tsv.gz",
        "PlasmoDB-72_PfakeX.genes.tsv(3).gz",
    ):
        assert genomes._stem_parts(name) == {
            "source": "PlasmoDB", "release": "72", "genome": "PfakeX"
        }, name  # fmt: skip
    copy = write(tmp_path / f"{STEM}_GeneAliases (2).txt", VEUPATHDB)
    adata = make_adata()
    s = attach_gene_info(adata, str(files["genes"]), aliases=str(copy))
    assert s["provenance"]["genome"] == "PfakeX"
    assert s["provenance"]["aliases"]["release"] == "72"
    adata = make_adata()
    attach_gene_info(adata, str(files["genes"]), aliases=str(copy), genome="mine")
    assert list(json.loads(adata.uns["sclab"]["gene_info"])) == ["mine"]


def hosted(ids, names):
    return pd.DataFrame(
        {"symbol": names}, index=pd.Index(ids, name="gene_id"), dtype=object
    )


def test_genome_overlap_and_existing_values():
    a_table = hosted(["A1", "BOTH"], ["a1", "both_a"])
    b_table = hosted(["B1", "BOTH"], ["b1", "both_b"])
    adata = anndata.AnnData(np.ones((2, 4), dtype=np.float32),
                            var=pd.DataFrame(index=["A1", "B1", "BOTH", "X"]))  # fmt: skip
    attach_gene_info(adata, a_table, genome="a", use_symbols=True)
    s = attach_gene_info(adata, b_table, genome="b", use_symbols=True)
    # BOTH is var_name "both_a" now, so no member of b by id
    assert (s["n_tagged"], s["n_conflict"], s["total"], s["matched"]) == (1, 0, 1, 1)
    assert adata.var_names.tolist() == ["a1", "b1", "both_a", "X"]
    assert listed(adata.var["gene_id"]) == ["A1", "B1", "BOTH", None]
    assert listed(adata.var["gene_genome"]) == ["a", "b", "a", None]

    # the same genome again: its columns hold values, so on_conflict applies
    with pytest.raises(ValueError, match="already has"):
        attach_gene_info(adata, a_table, genome="a", key="gene_id")
    s = attach_gene_info(adata, a_table, genome="a", key="gene_id",
                         on_conflict="replace")  # fmt: skip
    assert (s["n_tagged"], s["n_conflict"]) == (2, 0)
    assert listed(adata.var["symbol"]) == ["a1", "b1", "both_a", None]

    # all its genes are another genome's: nothing written
    before = adata.var.copy()
    s = attach_gene_info(adata, hosted(["BOTH"], ["z"]), genome="z", key="gene_id")
    assert (s["matched"], s["n_tagged"], s["n_conflict"]) == (0, 0, 1)
    pd.testing.assert_frame_equal(adata.var, before)

    # a mask is intersected with the table's genes
    fresh = anndata.AnnData(np.ones((2, 3), dtype=np.float32),
                            var=pd.DataFrame(index=["A1", "BOTH", "X"]))  # fmt: skip
    attach_gene_info(fresh, a_table, genome="a", genes=np.array([False, True, True]))
    assert listed(fresh.var["gene_genome"]) == [None, "a", None]

    with pytest.raises(ValueError, match="needs a gene table with a gene_id"):
        attach_gene_info(fresh, pd.DataFrame({"ensembl": ["A1"]}), genome="a")


# -- real VEuPathDB files: local only, never copied into the repository --------

REAL = Path("/mnt/wsl")
REAL_CASES = [("PlasmoDB", "Pfalciparum3D7"), ("ToxoDB", "TgondiiME49")]


@pytest.mark.parametrize(("site", "genome"), REAL_CASES)
def test_real_release_68_ids_against_72_aliases(site, genome):
    gff = REAL / f"{site}-68_{genome}.gff"
    aliases_72 = REAL / f"{site}-72_{genome}_GeneAliases.txt"
    if not (gff.exists() and aliases_72.exists()):
        pytest.skip("the real VEuPathDB files are not here")
    aliases = genomes.read_gene_aliases(aliases_72)
    assert set(aliases["source"]) == {site} and set(aliases["genome"]) == {genome}
    ids = genomes.gtf_genes(gff)["gene_id"]
    got = genomes.resolve_gene_ids(ids, aliases)
    counts = got["status"].value_counts().to_dict()
    assert sum(counts.values()) == len(ids) and counts.get("same", 0) > 0
    # every past id resolves (renamed, or ambiguous for split / merged genes)
    old = genomes.resolve_gene_ids(aliases["alias"].unique(), aliases)
    assert not (old["status"] == "unknown").any()
