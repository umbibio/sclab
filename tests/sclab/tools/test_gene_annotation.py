import gzip
import json
import subprocess
import sys
import tracemalloc
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import pytest

from sclab._gene_annotation import (
    attach_gene_info,
    guess_genomes,
    guess_organisms,
    read_gene_annotation,
)

T = "\t"

ENSEMBL_GTF = f"""#!genome-build GRCh38.p14
#!genome-version GRCh38
#!genome-date 2013-12
1{T}havana{T}gene{T}11869{T}14409{T}.{T}+{T}.{T}gene_id "ENSG00000223972"; gene_version "5"; gene_name "DDX11L1"; gene_source "havana"; gene_biotype "transcribed_unprocessed_pseudogene";
1{T}havana{T}transcript{T}11869{T}14409{T}.{T}+{T}.{T}gene_id "ENSG00000223972"; gene_version "5"; transcript_id "ENST00000456328"; gene_name "DDX11L1";
1{T}havana{T}exon{T}11869{T}12227{T}.{T}+{T}.{T}gene_id "ENSG00000223972"; transcript_id "ENST00000456328"; exon_number "1";
1{T}ensembl_havana{T}gene{T}65419{T}71585{T}.{T}+{T}.{T}gene_id "ENSG00000186092"; gene_version "7"; gene_name "OR4F5"; gene_source "ensembl_havana"; gene_biotype "protein_coding";
1{T}havana{T}gene{T}89295{T}133723{T}.{T}-{T}.{T}gene_id "ENSG00000238009"; gene_version "6"; gene_source "havana"; gene_biotype "lncRNA";
"""

GENCODE_GTF = f"""##description: evidence-based annotation of the human genome (GRCh38), version 44 (Ensembl 110)
##provider: GENCODE
##format: gtf
chr1{T}HAVANA{T}gene{T}11869{T}14409{T}.{T}+{T}.{T}gene_id "ENSG00000223972.5"; gene_type "transcribed_unprocessed_pseudogene"; gene_name "DDX11L1"; level 2; hgnc_id "HGNC:37102"; tag "a"; tag "b";
chrX{T}HAVANA{T}gene{T}276322{T}303356{T}.{T}+{T}.{T}gene_id "ENSG00000182378.15"; gene_type "protein_coding"; gene_name "PLCXD1"; level 2;
chrY{T}HAVANA{T}gene{T}276322{T}303356{T}.{T}+{T}.{T}gene_id "ENSG00000182378.15_PAR_Y"; gene_type "protein_coding"; gene_name "PLCXD1"; level 2;
chr1{T}HAVANA{T}transcript{T}11869{T}14409{T}.{T}+{T}.{T}gene_id "ENSG00000223972.5"; transcript_id "ENST00000456328.2";
"""

ENSEMBL_GFF3 = f"""##gff-version 3
##sequence-region   1 1 248956422
#!genome-build  GRCh38.p14
#!genome-version GRCh38
1{T}havana{T}pseudogene{T}11869{T}14409{T}.{T}+{T}.{T}ID=gene:ENSG00000223972;Name=DDX11L1;biotype=transcribed_unprocessed_pseudogene;description=DEAD/H-box helicase 11 like 1 (pseudogene) [Source:HGNC Symbol%3BAcc:HGNC:37102];gene_id=ENSG00000223972;logic_name=havana_homo_sapiens;version=5
1{T}havana{T}ncRNA_gene{T}29554{T}31109{T}.{T}+{T}.{T}ID=gene:ENSG00000243485;Name=MIR1302-2HG;biotype=lncRNA;description=MIR1302-2 host gene [Source:HGNC Symbol%3BAcc:HGNC:52482];gene_id=ENSG00000243485;logic_name=havana_homo_sapiens;version=5
1{T}havana{T}lnc_RNA{T}29554{T}31097{T}.{T}+{T}.{T}ID=transcript:ENST00000473358;Parent=gene:ENSG00000243485;Name=MIR1302-2HG-202;biotype=lncRNA
1{T}ensembl_havana{T}gene{T}65419{T}71585{T}.{T}+{T}.{T}ID=gene:ENSG00000186092;Name=OR4F5;biotype=protein_coding;description=olfactory receptor family 4 subfamily F member 5 [Source:HGNC Symbol%3BAcc:HGNC:14825];gene_id=ENSG00000186092;logic_name=ensembl_havana_gene_homo_sapiens;version=7
###
"""

NCBI_GFF3 = f"""##gff-version 3
#!gff-spec-version 1.21
#!processor NCBI annotwriter
#!genome-build GRCh38.p14
#!genome-build-accession NCBI_Assembly:GCF_000001405.40
##species https://www.ncbi.nlm.nih.gov/Taxonomy/Browser/wwwtax.cgi?id=9606
NC_000017.11{T}BestRefSeq{T}gene{T}7661779{T}7687538{T}.{T}-{T}.{T}ID=gene-TP53;Dbxref=GeneID:7157,HGNC:HGNC:11998,MIM:191170;Name=TP53;description=tumor protein p53;gbkey=Gene;gene=TP53;gene_biotype=protein_coding;gene_synonym=BCC7,LFS1
NC_000017.11{T}BestRefSeq{T}mRNA{T}7661779{T}7687538{T}.{T}-{T}.{T}ID=rna-NM_000546.6;Parent=gene-TP53;Dbxref=GeneID:7157;gene=TP53
NC_000001.11{T}BestRefSeq{T}gene{T}1{T}100{T}.{T}+{T}.{T}ID=gene-FOO1;Dbxref=GeneID:999;gene=FOO1;gene_biotype=protein_coding
##FASTA
>seq1
ACGT
"""

NCBI_GTF = f"""#gtf-version 2.2
#
NC_000017.11{T}BestRefSeq{T}gene{T}7661779{T}7687538{T}.{T}-{T}.{T}gene_id "TP53"; transcript_id ""; db_xref "GeneID:7157"; db_xref "HGNC:HGNC:11998"; description "tumor protein p53"; gbkey "Gene"; gene "TP53"; gene_biotype "protein_coding";
"""

TOXODB_GFF3 = f"""##gff-version 3
##species https://www.ncbi.nlm.nih.gov/Taxonomy/Browser/wwwtax.cgi?id=508771
TGME49_chrIa{T}VEuPathDB{T}protein_coding_gene{T}9583{T}12001{T}.{T}-{T}.{T}ID=TGME49_200010;description=hypothetical protein;ebi_biotype=protein_coding
TGME49_chrIa{T}VEuPathDB{T}mRNA{T}9583{T}12001{T}.{T}-{T}.{T}ID=TGME49_200010-t26_1;Parent=TGME49_200010
TGME49_chrIa{T}VEuPathDB{T}protein_coding_gene{T}20000{T}25000{T}.{T}+{T}.{T}ID=TGME49_200020;Name=SRS29B;description=SAG-related sequence SRS29B%2C putative;ebi_biotype=protein_coding
"""


def header(df) -> dict:
    """``df.attrs`` without the reader's ``"stats"``: the header lines."""
    return {k: v for k, v in df.attrs.items() if k != "stats"}


def write(tmp_path, name, text, gz=False):
    path = tmp_path / name
    if gz:
        with gzip.open(path, "wt") as f:
            f.write(text)
    else:
        path.write_text(text)
    return path


def test_ensembl_gtf(tmp_path):
    df = read_gene_annotation(
        write(tmp_path, "a.gtf", ENSEMBL_GTF), fields=["gene_version", "absent"]
    )
    assert df.index.name == "gene_id"
    assert list(df.index) == ["ENSG00000223972", "ENSG00000186092", "ENSG00000238009"]
    assert list(df.columns) == [
        "symbol", "biotype", "seqid", "start", "end", "strand", "gene_version", "absent"
    ]  # fmt: skip
    assert "description" not in df.columns  # none in the file
    assert df.loc["ENSG00000186092", "symbol"] == "OR4F5"
    assert pd.isna(df.loc["ENSG00000238009", "symbol"])  # no gene_name
    assert df.loc["ENSG00000223972", "gene_version"] == "5"
    assert df["absent"].isna().all()
    assert df["start"].dtype == np.int64 and df.loc["ENSG00000186092", "end"] == 71585
    assert header(df) == {
        "genome-build": "GRCh38.p14",
        "genome-version": "GRCh38",
        "genome-date": "2013-12",
    }


def test_gencode_gtf_gzip_and_versions(tmp_path):
    path = write(tmp_path, "g.gtf.gz", GENCODE_GTF, gz=True)
    df = read_gene_annotation(path, fields=["tag", "level"])
    assert list(df.index) == [
        "ENSG00000223972.5", "ENSG00000182378.15", "ENSG00000182378.15_PAR_Y"
    ]  # fmt: skip
    assert df["biotype"].tolist()[1] == "protein_coding"
    assert df.loc["ENSG00000223972.5", "tag"] == "a,b"  # repeated keys joined
    assert df.loc["ENSG00000223972.5", "level"] == "2"  # unquoted value
    assert df.attrs["provider"] == "GENCODE"
    assert df.attrs["description"].startswith("evidence-based annotation")

    stripped = read_gene_annotation(path, strip_version=True)
    assert list(stripped.index) == [
        "ENSG00000223972", "ENSG00000182378", "ENSG00000182378_PAR_Y"
    ]  # fmt: skip
    assert stripped["gene_id_version"].tolist() == list(df.index)


def test_ensembl_gff3(tmp_path):
    df = read_gene_annotation(write(tmp_path, "e.gff3", ENSEMBL_GFF3))
    # gene-level types: pseudogene, ncRNA_gene, gene; not lnc_RNA
    assert list(df.index) == ["ENSG00000223972", "ENSG00000243485", "ENSG00000186092"]
    assert df.loc["ENSG00000243485", "biotype"] == "lncRNA"
    assert df.loc["ENSG00000223972", "description"] == (
        "DEAD/H-box helicase 11 like 1 (pseudogene) "
        "[Source:HGNC Symbol;Acc:HGNC:37102]"
    )
    assert header(df) == {
        "gff-version": "3",
        "genome-build": "GRCh38.p14",
        "genome-version": "GRCh38",
    }
    # another feature type: matched exactly; its transcript: prefix stripped too
    rna = read_gene_annotation(tmp_path / "e.gff3", feature="lnc_RNA")
    assert list(rna.index) == ["ENST00000473358"]


def test_ncbi(tmp_path):
    df = read_gene_annotation(write(tmp_path, "n.gff", NCBI_GFF3))
    assert list(df.index) == ["7157", "999"]  # stops at ##FASTA
    assert df.loc["7157", "symbol"] == "TP53"
    assert df.loc["999", "symbol"] == "FOO1"  # the gene attribute
    assert df.loc["7157", "description"] == "tumor protein p53"
    assert df.attrs["species"].endswith("id=9606")
    assert "FASTA" not in df.attrs

    gtf = read_gene_annotation(write(tmp_path, "n.gtf", NCBI_GTF))
    assert list(gtf.index) == ["7157"]  # GeneID from repeated db_xref
    assert gtf.loc["7157", ["symbol", "biotype"]].tolist() == ["TP53", "protein_coding"]


def test_veupathdb_gff3(tmp_path):
    df = read_gene_annotation(write(tmp_path, "t.gff", TOXODB_GFF3))
    assert list(df.index) == ["TGME49_200010", "TGME49_200020"]
    assert pd.isna(df.loc["TGME49_200010", "symbol"])  # no Name
    assert df.loc["TGME49_200020", "symbol"] == "SRS29B"
    description = df.loc["TGME49_200020", "description"]
    assert description == "SAG-related sequence SRS29B, putative"
    assert df["biotype"].tolist() == ["protein_coding"] * 2


def test_not_an_annotation(tmp_path):
    with pytest.raises(ValueError, match="No 'gene' rows"):
        read_gene_annotation(write(tmp_path, "x.csv", "a,b\n1,2\n"))


def test_streams_a_large_file(tmp_path):
    """Memory follows the genes kept, not the file: 30k exon lines per 1k
    genes, a few MB, read with a small peak."""
    path = tmp_path / "big.gtf.gz"
    n_genes, per_gene = 2000, 30
    attrs = 'gene_id "ENSG{:011d}.1"; transcript_id "ENST{:011d}.1"; exon_number "{}";'
    with gzip.open(path, "wt", compresslevel=1) as f:
        for g in range(n_genes):
            f.write(f'1\tx\tgene\t{g}\t{g + 9}\t.\t+\t.\tgene_id "ENSG{g:011d}.1";\n')
            f.writelines(
                f"1\tx\texon\t{g}\t{g + 9}\t.\t+\t.\t{attrs.format(g, g, e)}\n"
                for e in range(per_gene)
            )
    size = sum(len(line) for line in gzip.open(path, "rt"))
    assert size > 5_000_000
    tracemalloc.start()
    df = read_gene_annotation(path, strip_version=True)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert len(df) == n_genes and df.index[-1] == f"ENSG{n_genes - 1:011d}"
    assert peak < size / 4, (peak, size)


def make_adata(names, var=None):
    return anndata.AnnData(
        np.zeros((2, len(names)), dtype=np.float32),
        var=pd.DataFrame(var, index=pd.Index(names, dtype=object)),
    )


@pytest.fixture
def table(tmp_path):
    return read_gene_annotation(write(tmp_path, "e.gff3", ENSEMBL_GFF3))


def test_attach_on_gene_id_with_versions(table, tmp_path):
    adata = make_adata(["ENSG00000223972.5", "ENSG00000186092.7", "NOPE"])
    summary = attach_gene_info(adata, table)
    assert summary == {
        "matched": 2,
        "total": 3,
        "on": "gene_id",
        "var_key": None,
        "strip_version": True,
        "columns": ["symbol", "biotype", "description"],
        "added": ["symbol", "biotype", "description"],
    }
    # pandas 3 string dtype stores missing as NaN, pandas 2 object keeps None
    symbols = adata.var["symbol"]
    assert symbols.tolist()[:2] == ["DDX11L1", "OR4F5"] and pd.isna(symbols.iloc[2])
    assert adata.var_names[0] == "ENSG00000223972.5"  # unchanged
    adata.write_h5ad(tmp_path / "out.h5ad")  # None values write

    with pytest.raises(ValueError, match=r"already has the column\(s\) \['symbol'"):
        attach_gene_info(adata, table)


def test_attach_on_symbols_and_key(table):
    adata = make_adata(["c1", "c2", "c3"], {"name": ["OR4F5", "X", "DDX11L1"]})
    summary = attach_gene_info(adata, table, key="name", columns=("biotype",))
    assert summary["on"] == "symbol" and summary["var_key"] == "name"
    assert summary["matched"] == 2
    biotype = adata.var["biotype"]
    assert biotype.iloc[[0, 2]].tolist() == [
        "protein_coding", "transcribed_unprocessed_pseudogene"
    ]  # fmt: skip
    assert pd.isna(biotype.iloc[1])


def test_attach_use_symbols_dedup(table):
    table = pd.concat(
        [table, table.loc[["ENSG00000186092"]].rename(index=lambda _: "ENSGDUP")]
    )
    adata = make_adata(["ENSG00000186092", "ENSGDUP", "ENSG00000223972", "OTHER"])
    preview = attach_gene_info(adata, table, use_symbols=True, inplace=False)
    assert "symbol" not in adata.var.columns and preview["matched"] == 3
    assert list(preview["var_names"]) == ["OR4F5", "OR4F5-1", "DDX11L1", "OTHER"]

    attach_gene_info(adata, table, use_symbols=True)
    assert list(adata.var_names) == ["OR4F5", "OR4F5-1", "DDX11L1", "OTHER"]
    assert adata.var["gene_id"].tolist() == [
        "ENSG00000186092", "ENSGDUP", "ENSG00000223972", "OTHER"
    ]  # fmt: skip


def test_attach_from_path_and_no_match(tmp_path):
    adata = make_adata(["a", "b"])
    summary = attach_gene_info(adata, write(tmp_path, "t.gff", TOXODB_GFF3))
    assert summary["matched"] == 0 and summary["on"] is None
    assert summary["columns"] == [] and adata.var.columns.empty


def test_stats(tmp_path):
    df = read_gene_annotation(write(tmp_path, "a.gtf", ENSEMBL_GTF))
    stats = df.attrs["stats"]
    assert json.loads(json.dumps(stats)) == stats  # JSON-able
    assert stats["features"] == {"gene": 3, "transcript": 1, "exon": 1}
    assert stats["rows"] == 3 and stats["missing_ids"] == stats["repeated_ids"] == 0
    filled = stats["filled"]
    assert filled["gene_id"] == filled["gene_version"] == 1.0
    assert filled["gene_name"] == pytest.approx(2 / 3)
    assert "transcript_id" not in filled  # only the kept rows' attributes
    assert df.loc[["ENSG00000186092"]].attrs["stats"] == stats  # survives a subset

    # a repeated id (its rows all kept) and a missing one
    by_source = read_gene_annotation(tmp_path / "a.gtf", id_attr="gene_source")
    assert list(by_source.index) == ["havana", "ensembl_havana", "havana"]
    assert by_source.attrs["stats"]["repeated_ids"] == 1
    by_name = read_gene_annotation(tmp_path / "a.gtf", id_attr="gene_name")
    assert by_name.attrs["stats"]["missing_ids"] == 1 and by_name.index.isna()[2]


def test_id_attr_fields_and_location(tmp_path):
    path = write(tmp_path, "e.gff3", ENSEMBL_GFF3)
    df = read_gene_annotation(path, id_attr="ID")  # its gene: prefix stripped
    assert df.index.name == "gene_id" and df.index[0] == "ENSG00000223972"
    rna = read_gene_annotation(
        path, feature="lnc_RNA", id_attr="Parent", fields=["Name"], location=False
    )
    assert list(rna.index) == ["ENSG00000243485"]
    assert list(rna.columns) == ["symbol", "biotype", "Name"]
    assert rna["Name"].tolist() == ["MIR1302-2HG-202"]
    assert rna.attrs["stats"]["features"]["lnc_RNA"] == 1
    # GTF: an attribute of another feature type
    exon = read_gene_annotation(
        write(tmp_path, "a.gtf", ENSEMBL_GTF), feature="exon", fields=["exon_number"]
    )
    assert exon["exon_number"].tolist() == ["1"]


def test_attach_id_column(tmp_path, table):
    adata = make_adata(["DDX11L1", "OR4F5", "NOPE"])
    summary = attach_gene_info(adata, table, id_column="symbol", columns=["biotype"])
    assert summary["on"] == "symbol" and summary["matched"] == 2
    # any table: a column of ids, versions retried when nothing matches as given
    gene_table = pd.DataFrame(
        {"ID": ["ENSG1.3", "ENSG2.1", None], "note": ["a", "b", "c"]}
    )
    adata = make_adata(["ENSG2", "ENSG1", "ENSG3"])
    summary = attach_gene_info(adata, gene_table, id_column="ID", columns=["note"])
    assert summary["strip_version"] and summary["matched"] == 2
    assert adata.var["note"].tolist()[:2] == ["b", "a"]
    assert pd.isna(adata.var["note"].iloc[2])  # unmatched: missing
    # the index, by its name
    gencode = read_gene_annotation(write(tmp_path, "g.gtf", GENCODE_GTF))
    adata = make_adata(["ENSG00000223972", "ENSG00000182378"])
    summary = attach_gene_info(adata, gencode, id_column="gene_id", inplace=False)
    assert summary["strip_version"] and summary["matched"] == 2
    with pytest.raises(ValueError, match="No column 'nope'"):
        attach_gene_info(adata, gencode, id_column="nope")


def test_attach_any_table_detects_the_id_column():
    adata = anndata.AnnData(
        np.ones((2, 4)), var=pd.DataFrame(index=["G1", "G2", "G3", "G4"])
    )
    table = pd.DataFrame(  # ids in the second column, versioned; free text first
        {
            "note": ["a", "b", "c", "d", "e"],
            "ensembl": ["G4.1", "G3.1", "G2.1", "G1.1", "G9.1"],
            "n": [1, 2, 3, 4, 5],
        }
    )
    summary = attach_gene_info(adata, table, columns=["note", "n"], inplace=False)
    assert (summary["on"], summary["matched"], summary["strip_version"]) == (
        "ensembl",
        4,
        True,
    )
    assert summary["var"]["note"].tolist() == ["d", "c", "b", "a"]
    # an index that is not "gene_id" is tried too (not a plain row number)
    indexed = table.set_index("ensembl")
    assert attach_gene_info(adata, indexed, inplace=False)["on"] == "ensembl"
    # the first of equal matches wins
    both = table.assign(other=table["ensembl"])
    assert attach_gene_info(adata, both, inplace=False)["on"] == "ensembl"
    with pytest.raises(ValueError, match="No column 'zz'"):
        attach_gene_info(adata, table, id_column="zz")


def test_attach_on_conflict(table):
    names = ["ENSG00000223972", "ENSG00000186092", "NOPE"]
    adata = make_adata(names, {"symbol": ["a", "b", "c"], "symbol_2": ["x"] * 3})
    with pytest.raises(ValueError, match="already has"):
        attach_gene_info(adata, table)
    assert list(adata.var.columns) == ["symbol", "symbol_2"]  # unchanged

    summary = attach_gene_info(adata, table, on_conflict="keep_both")
    assert summary["columns"] == ["symbol", "biotype", "description"]
    assert summary["added"] == ["symbol_3", "biotype", "description"]
    assert adata.var["symbol"].tolist() == ["a", "b", "c"]
    assert adata.var["symbol_3"].tolist()[:2] == ["DDX11L1", "OR4F5"]
    assert pd.isna(adata.var["symbol_3"].iloc[2])

    summary = attach_gene_info(adata, table, on_conflict="skip")
    assert summary["columns"] == summary["added"] == [] and summary["matched"] == 2
    assert list(adata.var.columns) == [
        "symbol", "symbol_2", "symbol_3", "biotype", "description"
    ]  # fmt: skip

    summary = attach_gene_info(adata, table, columns=["symbol"], on_conflict="replace")
    assert summary["added"] == ["symbol"]
    assert adata.var["symbol"].tolist()[:2] == ["DDX11L1", "OR4F5"]
    assert pd.isna(adata.var["symbol"].iloc[2])  # unmatched: missing, not kept

    with pytest.raises(ValueError, match="on_conflict must be one of"):
        attach_gene_info(adata, table, on_conflict="merge")


def test_attach_use_symbols_existing_gene_id(table):
    adata = make_adata(["ENSG00000186092", "X"], {"gene_id": ["old", "old"]})
    with pytest.raises(ValueError, match="already has"):
        attach_gene_info(adata, table, columns=(), use_symbols=True)
    with pytest.raises(ValueError, match="use_symbols keeps the old"):
        attach_gene_info(adata, table, columns=(), use_symbols=True, on_conflict="skip")
    kwargs = {"columns": (), "use_symbols": True}
    attach_gene_info(adata, table, **kwargs, on_conflict="keep_both")
    assert list(adata.var_names) == ["OR4F5", "X"]
    assert adata.var["gene_id_2"].tolist() == ["ENSG00000186092", "X"]


def test_guess_genomes(tmp_path, table):
    assert guess_organisms is guess_genomes
    assert guess_genomes(table) == [
        {
            "organism": "Homo sapiens",
            "genome": "GRCh38",
            "evidence": "#!genome-version",
            "confidence": "high",
        }
    ]
    ids = [f"ENSMUSG{i:011d}" for i in range(50)] + ["Gapdh"]
    assert guess_genomes(ids) == [
        {
            "organism": "Mus musculus",
            "genome": None,
            "evidence": "ENSMUSG prefix",
            "confidence": "medium",
        }
    ]
    # strain-specific prefixes keep the strain as the genome
    toxo = guess_genomes(read_gene_annotation(write(tmp_path, "t.gff", TOXODB_GFF3)))
    assert toxo == [
        {
            "organism": "Toxoplasma gondii",
            "genome": "ME49",
            "evidence": "TGME49_ prefix",
            "confidence": "medium",
        }
    ]
    found = guess_genomes(["TGGT1_200010", "PF3D7_0100100"])
    assert sorted(r["genome"] for r in found) == ["3D7", "GT1"]
    assert guess_genomes(["Gapdh", "Actb"]) == []


def test_guess_genomes_barnyard():
    human = [f"GRCh38_ENSG{i:011d}" for i in range(60)]
    mouse = [f"mm10___ENSMUSG{i:011d}" for i in range(40)]
    found = guess_genomes(human + mouse)  # ids only: two organisms
    assert [(r["organism"], r["genome"]) for r in found] == [
        ("Homo sapiens", None),
        ("Mus musculus", None),
    ]
    # Cell Ranger's var["genome"]: high, and supersedes the prefixes
    adata = make_adata(
        [f"G{i}" for i in range(100)],
        {"gene_ids": human + mouse, "genome": ["GRCh38"] * 60 + ["mm10"] * 40},
    )
    assert guess_genomes(adata) == [
        {
            "organism": "Homo sapiens",
            "genome": "GRCh38",
            "evidence": "var['genome']",
            "confidence": "high",
        },
        {
            "organism": "Mus musculus",
            "genome": "mm10",
            "evidence": "var['genome']",
            "confidence": "high",
        },
    ]
    # a few stray ids: low
    assert guess_genomes(human + mouse + ["FBgn0000001"])[-1]["confidence"] == "low"


def test_imports_stay_light():
    src = Path(__file__).resolve().parents[3] / "src"
    code = (
        f"import sys; sys.path.insert(0, {str(src)!r}); "
        "import sclab.io, sclab.tools; sclab.io.read_gene_annotation; "
        "import sclab.tools.annotate; "
        "heavy = ['scanpy', 'matplotlib', 'anndata', 'sklearn', 'numba']; "
        "loaded = [m for m in heavy if m in sys.modules]; assert not loaded, loaded"
    )
    subprocess.run([sys.executable, "-I", "-c", code], check=True)


def test_id_prefix_stripped_from_id_attributes_only(tmp_path):
    gff = (
        "##gff-version 3\n"
        f"c{T}s{T}gene{T}1{T}9{T}.{T}+{T}.{T}ID=gene-A1;Name=gene-x;"
        "description=gene-rich region;locus_tag=rna-L1\n"
    )
    path = write(tmp_path, "p.gff3", gff)
    # not ID-like: kept as is (dev98 stripped them: "rich region", "x")
    assert read_gene_annotation(path, id_attr="description").index[0] == (
        "gene-rich region"
    )
    assert read_gene_annotation(path, id_attr="Name").index[0] == "gene-x"
    assert read_gene_annotation(path, id_attr="locus_tag").index[0] == "rna-L1"
    # ID-like (any case) and the dialect's id: stripped
    assert read_gene_annotation(path, id_attr="ID").index[0] == "A1"
    assert read_gene_annotation(path).index[0] == "A1"
    # forced either way
    forced = read_gene_annotation(path, id_attr="locus_tag", strip_prefix=True)
    assert forced.index[0] == "L1"
    assert read_gene_annotation(path, id_attr="ID", strip_prefix=False).index[0] == (
        "gene-A1"
    )
    assert read_gene_annotation(path, strip_prefix=False).index[0] == "gene-A1"


def test_ncbi_description_falls_back_to_a_child_product(tmp_path):
    gff = (
        "##gff-version 3\n"
        f"c{T}s{T}gene{T}1{T}90{T}.{T}+{T}.{T}ID=gene-A1;Dbxref=GeneID:1;gene=A1\n"
        f"c{T}s{T}mRNA{T}1{T}90{T}.{T}+{T}.{T}ID=rna-NM_1;Parent=gene-A1;"
        "product=alpha%2C one\n"
        f"c{T}s{T}exon{T}1{T}90{T}.{T}+{T}.{T}ID=exon-1;Parent=rna-NM_1;product=x\n"
        f"c{T}s{T}mRNA{T}1{T}90{T}.{T}+{T}.{T}ID=rna-NM_2;Parent=gene-A1;product=y\n"
        f"c{T}s{T}gene{T}1{T}90{T}.{T}+{T}.{T}ID=gene-B2;Dbxref=GeneID:2;gene=B2;"
        "description=own\n"
        f"c{T}s{T}ncRNA{T}1{T}90{T}.{T}+{T}.{T}Parent=gene-B2;product=not used\n"
        f"c{T}s{T}gene{T}1{T}90{T}.{T}+{T}.{T}ID=gene-C3;Dbxref=GeneID:3;gene=C3\n"
    )
    path = write(tmp_path, "n.gff3", gff)
    df = read_gene_annotation(path)
    # the first child with a product; the gene's own description wins
    assert df["description"].tolist()[:2] == ["alpha, one", "own"]
    assert pd.isna(df["description"].iloc[2])  # None (pandas 3: NaN)
    assert "description_source" not in df  # the columns as before
    assert df.attrs["stats"]["rows"] == 3
    src = read_gene_annotation(path, description_source=True)
    assert list(src.columns[:4]) == [
        "symbol", "biotype", "description", "description_source"
    ]
    sources = src["description_source"]
    assert sources.tolist()[:2] == ["product (mRNA)", "description"]
    assert pd.isna(sources.iloc[2])
