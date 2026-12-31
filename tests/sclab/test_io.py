from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import h5py
import numpy as np
import pytest
import requests
import scipy.sparse as sp
from anndata import AnnData

from sclab import _io
from sclab._io import (
    fetch_file,
    get_file_hash,
    is_valid_url,
    _read_adata_bytes,
    load_adata_from_url,
    read_adata,
)

from .test_utils import _tenx_files as tx


def _dense(adata: AnnData) -> np.ndarray:
    X = adata.X
    return X.toarray() if hasattr(X, "toarray") else np.asarray(X)


# --------------------------------------------------------------------------
# read_adata
# --------------------------------------------------------------------------
class TestReadAdata:
    def test_h5_v3_filters_gex_and_promotes_gene_ids(self, tmp_path):
        p = tx.write_10x_h5_v3(tmp_path / "v3.h5")
        adata = read_adata(p)
        # Antibody Capture feature dropped; index promoted from gene_ids
        assert adata.shape == (4, 2)
        assert adata.var_names.tolist() == tx.GENE_IDS[:2]
        assert adata.obs_names.tolist() == tx.BARCODES
        np.testing.assert_array_equal(_dense(adata), tx.counts_cxg()[:, :2])

    def test_h5_legacy(self, tmp_path):
        p = tx.write_10x_h5_legacy(tmp_path / "legacy.h5")
        adata = read_adata(p)
        assert adata.shape == (4, 3)
        assert adata.var_names.tolist() == tx.GENE_IDS
        np.testing.assert_array_equal(_dense(adata), tx.counts_cxg())

    def test_var_names_none_found_keeps_default_index(self, tmp_path):
        p = tx.write_10x_h5_v3(tmp_path / "v3.h5")
        adata = read_adata(p, var_names="not_a_column")
        assert adata.var_names.tolist() == tx.GENE_NAMES[:2]
        assert "gene_ids" in adata.var

    def test_h5ad_roundtrip(self, tmp_path):
        import pandas as pd

        src = AnnData(
            tx.counts_cxg(),
            obs=pd.DataFrame(index=tx.BARCODES),
            var=pd.DataFrame({"gene_ids": tx.GENE_IDS}, index=tx.GENE_NAMES),
        )
        p = tmp_path / "x.h5ad"
        src.write_h5ad(p)
        adata = read_adata(p)
        assert adata.var_names.tolist() == tx.GENE_IDS
        assert "gene_ids" not in adata.var  # moved to the index
        np.testing.assert_array_equal(_dense(adata), tx.counts_cxg())

    def test_h5ad_without_var_column(self, tmp_path):
        src = AnnData(tx.counts_cxg())
        p = tmp_path / "x.h5ad"
        src.write_h5ad(p)
        adata = read_adata(str(p))  # str path accepted
        assert adata.shape == (4, 3)
        assert adata.var_names.tolist() == ["0", "1", "2"]

    def test_mtx_folder_v3(self, tmp_path):
        folder = tx.write_10x_mtx_v3(tmp_path / "mtx")
        adata = read_adata(folder)
        assert adata.shape == (4, 2)
        assert adata.var_names.tolist() == tx.GENE_IDS[:2]
        assert adata.obs_names.tolist() == tx.BARCODES
        np.testing.assert_array_equal(_dense(adata), tx.counts_cxg()[:, :2])

    def test_mtx_folder_legacy(self, tmp_path):
        folder = tx.write_10x_mtx_legacy(tmp_path / "mtx")
        adata = read_adata(folder)
        assert adata.shape == (4, 3)
        assert adata.var_names.tolist() == tx.GENE_IDS
        np.testing.assert_array_equal(_dense(adata), tx.counts_cxg())

    @pytest.mark.parametrize("legacy", [False, True])
    def test_mtx_folder_with_prefix(self, tmp_path, legacy):
        write = tx.write_10x_mtx_legacy if legacy else tx.write_10x_mtx_v3
        folder = write(tmp_path / "mtx")
        plain = read_adata(folder)
        assert _io.mtx_missing(folder) == []
        for f in list(folder.iterdir()):
            f.rename(folder / f"GSM123_{f.name}")
        assert _io.is_mtx_dir(folder)
        assert _io.mtx_missing(folder) == []
        adata = read_adata(folder)
        assert adata.shape == plain.shape
        assert adata.var_names.tolist() == plain.var_names.tolist()
        assert adata.obs_names.tolist() == tx.BARCODES
        np.testing.assert_array_equal(_dense(adata), _dense(plain))
        assert _io.peek_shape(folder) == adata.shape

    def test_mtx_missing_names_the_prefixed_file(self, tmp_path):
        folder = tx.write_10x_mtx_v3(tmp_path / "mtx")
        assert _io.mtx_missing(folder) == []
        for f in list(folder.iterdir()):
            f.rename(folder / f"GSM123_{f.name}")
        (folder / "GSM123_barcodes.tsv.gz").unlink()
        assert _io.mtx_missing(folder) == ["GSM123_barcodes.tsv.gz"]
        assert not _io.is_mtx_dir(folder)
        assert _io.peek_shape(folder) is None
        # no matrix file: the unprefixed Cell Ranger 3+ names
        assert _io.mtx_missing(tmp_path) == [
            "matrix.mtx.gz",
            "features.tsv.gz",
            "barcodes.tsv.gz",
        ]
        # scanpy reads legacy files uncompressed only: a gzipped genes file is missing
        (folder / "GSM123_features.tsv.gz").rename(folder / "GSM123_genes.tsv.gz")
        assert _io.mtx_missing(folder) == [
            "GSM123_features.tsv.gz",
            "GSM123_barcodes.tsv.gz",
        ]

    def test_mtx_folder_with_several_prefixes(self, tmp_path):
        folder = tx.write_10x_mtx_v3(tmp_path / "mtx")
        for f in list(folder.iterdir()):
            (folder / f"B_{f.name}").write_bytes(f.read_bytes())
            f.rename(folder / f"A_{f.name}")
        with pytest.raises(ValueError, match="several prefixes.*'A_', 'B_'"):
            _io.mtx_missing(folder)
        with pytest.raises(ValueError, match="several prefixes"):
            read_adata(folder)
        assert not _io.is_mtx_dir(folder)
        assert _io.peek_shape(folder) is None

    def test_unsupported_extension(self, tmp_path):
        p = tmp_path / "data.csv"
        p.write_text("a,b\n1,2\n")
        with pytest.raises(ValueError, match="10x h5, h5ad"):
            read_adata(p)

    def test_missing_directory_raises(self, tmp_path):
        with pytest.raises(AssertionError):
            read_adata(tmp_path / "does_not_exist")

    def test_missing_h5_file_raises(self, tmp_path):
        with pytest.raises(OSError):
            read_adata(tmp_path / "nope.h5")


# --------------------------------------------------------------------------
# read_adata(max_barcodes=...)
# --------------------------------------------------------------------------
# genes x 9 barcodes: 2 Gene Expression (totals 5 0 9 3 3 7 1 3 0) and
# 1 Antibody Capture, high on barcodes 1 and 6 (not counted); barcode 8 empty
TOP_COUNTS = np.array(
    [
        [5, 0, 4, 1, 3, 7, 0, 0, 0],
        [0, 0, 5, 2, 0, 0, 1, 3, 0],
        [0, 100, 0, 0, 0, 0, 50, 0, 0],
    ],
    dtype=np.int32,
)
TOP_TOTALS = [5, 0, 9, 3, 3, 7, 1, 3, 0]


class TestMaxBarcodes:
    @pytest.mark.parametrize("chunk", [1 << 20, 1, 2, 3])
    @pytest.mark.parametrize(
        "n,kept",  # 9 7 5, then 3 3 3 at barcodes 3, 4, 7: the earliest win
        [(4, [0, 2, 3, 5]), (5, [0, 2, 3, 4, 5]), (6, [0, 2, 3, 4, 5, 7])],
    )
    def test_exactly_n_ties_broken_by_file_order(
        self, tmp_path, monkeypatch, chunk, n, kept
    ):
        from sclab.scanpy import readwrite

        monkeypatch.setattr(readwrite, "_CHUNK", chunk)  # columns span chunks
        p = tx.write_10x_h5_v3(tmp_path / "raw.h5", counts_gxc=TOP_COUNTS)
        full = read_adata(p)
        adata = read_adata(p, max_barcodes=n)
        assert adata.n_obs == n
        assert adata.obs_names.tolist() == full.obs_names[kept].tolist()
        assert adata.var_names.tolist() == full.var_names.tolist()  # GEX only
        np.testing.assert_array_equal(_dense(adata), _dense(full)[kept])
        assert adata.X.dtype == full.X.dtype
        top = adata.uns["sclab"]["top_barcodes"]
        assert top["n_barcodes_in_file"] == 9
        assert top["max_barcodes"] == n
        assert top["min_total_kept"] == 3.0
        assert top["totals"].dtype == np.float32
        np.testing.assert_array_equal(top["totals"], sorted(TOP_TOTALS, reverse=True))

    def test_index_arrays_are_intp_as_on_32_bit_builds(self, tmp_path, monkeypatch):
        """wasm32 (Pyodide): np.intp is int32, and reduceat/repeat reject the h5's
        int64 offsets. Emulate it: ``np.intp`` is int32 in readwrite, whose
        reduceat and repeat refuse anything that does not cast safely to it."""
        from types import SimpleNamespace

        from sclab.scanpy import readwrite

        real = np

        def safe(idx):
            idx = real.asarray(idx)
            assert real.can_cast(idx.dtype, real.int32, "safe"), idx.dtype
            return idx

        class Add:  # np.add, with a checking reduceat
            def reduceat(self, x, idx, *args, **kw):
                return real.add.reduceat(x, safe(idx), *args, **kw)

        class Np:
            intp = real.int32
            add = Add()

            def repeat(self, a, counts, *args, **kw):
                return real.repeat(a, safe(counts), *args, **kw)

            def __getattr__(self, name):
                return getattr(real, name)

        monkeypatch.setattr(readwrite, "np", Np())
        monkeypatch.setattr(readwrite, "_CHUNK", 3)  # several chunks
        p = tx.write_10x_h5_v3(tmp_path / "raw.h5", counts_gxc=TOP_COUNTS)
        adata = read_adata(p, max_barcodes=4)
        assert adata.obs_names.tolist() == [tx.BARCODES_9[i] for i in (0, 2, 3, 5)] if hasattr(tx, "BARCODES_9") else adata.n_obs == 4

    @pytest.mark.parametrize("n", [9, 100])
    def test_at_most_max_barcodes_reads_all(self, tmp_path, n):
        p = tx.write_10x_h5_v3(tmp_path / "raw.h5", counts_gxc=TOP_COUNTS)
        adata = read_adata(p, max_barcodes=n)
        assert adata.shape == (9, 2)
        np.testing.assert_array_equal(_dense(adata), _dense(read_adata(p)))
        assert "top_barcodes" not in adata.uns.get("sclab", {})

    def test_legacy_h5_and_h5ad_round_trip(self, tmp_path):
        p = tx.write_10x_h5_legacy(tmp_path / "old.h5")  # totals 6 3 2 10
        adata = read_adata(p, max_barcodes=2)
        assert adata.obs_names.tolist() == [tx.BARCODES[0], tx.BARCODES[3]]
        np.testing.assert_array_equal(_dense(adata), tx.counts_cxg()[[0, 3]])
        adata.write_h5ad(tmp_path / "top.h5ad")
        top = read_adata(tmp_path / "top.h5ad").uns["sclab"]["top_barcodes"]
        np.testing.assert_array_equal(top["totals"], [10, 6, 3, 2])

    def test_barcode_rank_matches_the_full_file(self, tmp_path):
        from sclab.preprocess import qc

        p = tx.write_10x_h5_v3(tmp_path / "raw.h5", counts_gxc=TOP_COUNTS)
        # a cut-off that splits a tie (4, 5) changes the tied barcodes' ranks
        full, top = read_adata(p), read_adata(p, max_barcodes=6)
        for adata in (full, top):
            qc(adata, min_counts=1, min_genes=1, min_cells=0, backend="native")
        np.testing.assert_array_equal(
            top.obs["barcode_rank"], full.obs.loc[top.obs_names, "barcode_rank"]
        )

    @pytest.mark.parametrize("n", [0, -1, 2.5, True, "10"])
    def test_invalid_max_barcodes(self, tmp_path, n):
        p = tx.write_10x_h5_v3(tmp_path / "raw.h5")
        with pytest.raises(ValueError, match="positive integer"):
            read_adata(p, max_barcodes=n)

    def test_other_formats_refuse_max_barcodes(self, tmp_path):
        AnnData(np.ones((2, 2), dtype=np.float32)).write_h5ad(tmp_path / "a.h5ad")
        tx.write_10x_mtx_v3(tmp_path / "mtx")
        for p in (tmp_path / "a.h5ad", tmp_path / "mtx"):
            with pytest.raises(ValueError, match="10x .h5 files only"):
                read_adata(p, max_barcodes=1)


# --------------------------------------------------------------------------
# legacy (Cell Ranger 2) 10x h5 with several genomes, as 10x's barnyard hgmm
# --------------------------------------------------------------------------
GENOME_COUNTS = {  # genes x barcodes; per barcode, hg19 4 2 4 0 1, all 4 7 5 0 5
    "hg19": np.array([[1, 0, 4, 0, 0], [0, 2, 0, 0, 1], [3, 0, 0, 0, 0]]),
    "mm10": np.array([[0, 5, 0, 0, 2], [0, 0, 1, 0, 2]]),
}
GENOME_BARCODES = [f"AC{i}-1" for i in range(5)]


def write_legacy_genomes(path, counts=GENOME_COUNTS, barcodes=None):
    """Cell Ranger 2's layout: a group per genome with its matrix (CSC, genes x
    barcodes), barcodes, gene ids and names."""
    import h5py
    from scipy.sparse import csc_matrix

    with h5py.File(path, "w") as f:
        for genome, gxc in counts.items():
            m = csc_matrix(gxc)
            g = f.create_group(genome)
            g.create_dataset("data", data=m.data.astype(np.int32))
            g.create_dataset("indices", data=m.indices.astype(np.int64))
            g.create_dataset("indptr", data=m.indptr.astype(np.int64))
            g.create_dataset("shape", data=np.array(m.shape, dtype=np.int32))
            bcs = (barcodes or {}).get(genome, GENOME_BARCODES)
            g.create_dataset("barcodes", data=np.array(bcs, dtype="S"))
            ids = [f"{genome}_ID{i}" for i in range(len(gxc))]
            g.create_dataset("genes", data=np.array(ids, dtype="S"))
            names = [f"{genome}_G{i}" for i in range(len(gxc))]
            g.create_dataset("gene_names", data=np.array(names, dtype="S"))
    return path


def _genome_ids(genome):
    return [f"{genome}_ID{i}" for i in range(len(GENOME_COUNTS[genome]))]


class TestLegacyGenomes:
    def test_reads_every_genome_side_by_side(self, tmp_path):
        p = write_legacy_genomes(tmp_path / "hgmm.h5")
        adata = read_adata(p)
        assert adata.obs_names.tolist() == GENOME_BARCODES
        assert adata.var_names.tolist() == _genome_ids("hg19") + _genome_ids("mm10")
        assert adata.var["genome"].tolist() == ["hg19"] * 3 + ["mm10"] * 2
        assert adata.X.format == "csr" and adata.X.dtype == np.float32
        expected = np.vstack(list(GENOME_COUNTS.values())).T
        np.testing.assert_array_equal(_dense(adata), expected)
        shape = _io.peek_shape(p)
        assert shape == adata.shape
        assert shape.genomes == ["hg19", "mm10"]

    def test_genome_keeps_one(self, tmp_path):
        p = write_legacy_genomes(tmp_path / "hgmm.h5")
        adata = read_adata(p, genome="mm10")
        assert adata.var_names.tolist() == _genome_ids("mm10")
        assert adata.var["genome"].tolist() == ["mm10"] * 2
        np.testing.assert_array_equal(_dense(adata), GENOME_COUNTS["mm10"].T)
        available = r"Available genomes are: \['hg19', 'mm10'\]"
        with pytest.raises(ValueError, match=available):
            read_adata(p, genome="GRCh38")
        AnnData(np.ones((2, 2), dtype=np.float32)).write_h5ad(tmp_path / "a.h5ad")
        with pytest.raises(ValueError, match="10x .h5 files only"):
            read_adata(tmp_path / "a.h5ad", genome="mm10")

    @pytest.mark.parametrize("chunk", [1 << 20, 1, 2])
    @pytest.mark.parametrize("genome", [None, "hg19"])
    def test_max_barcodes_ranks_the_summed_counts(
        self, tmp_path, monkeypatch, chunk, genome
    ):
        from sclab.scanpy import readwrite

        monkeypatch.setattr(readwrite, "_CHUNK", chunk)
        p = write_legacy_genomes(tmp_path / "raw.h5")
        # summed 4 7 5 0 5: 7, then 5 5 tied, the earliest (hg19 alone: 0 and 2)
        adata = read_adata(p, max_barcodes=2, genome=genome)
        assert adata.obs_names.tolist() == GENOME_BARCODES[1:3]
        full = read_adata(p, genome=genome)
        assert adata.var_names.tolist() == full.var_names.tolist()
        np.testing.assert_array_equal(_dense(adata), _dense(full)[1:3])
        top = adata.uns["sclab"]["top_barcodes"]
        assert top["n_barcodes_in_file"] == 5
        assert top["min_total_kept"] == 5.0
        np.testing.assert_array_equal(top["totals"], [7, 5, 5, 4, 0])

    @pytest.mark.parametrize("max_barcodes", [None, 3])
    def test_different_barcodes_are_aligned(self, tmp_path, max_barcodes):
        counts = {
            "hg19": np.array([[1, 2, 0], [0, 0, 9]]),
            "mm10": np.array([[5, 3, 1]]),
        }
        # hg19 A B C, mm10 C A D: totals by barcode A 4, B 2, C 14, D 1
        barcodes = {"hg19": ["A-1", "B-1", "C-1"], "mm10": ["C-1", "A-1", "D-1"]}
        p = write_legacy_genomes(tmp_path / "x.h5", counts, barcodes)
        assert _io.peek_shape(p) == (4, 3)
        adata = read_adata(p, max_barcodes=max_barcodes)
        expected = {
            "A-1": [1, 0, 3],
            "B-1": [2, 0, 0],
            "C-1": [0, 9, 5],
            "D-1": [0, 0, 1],
        }
        if max_barcodes:
            del expected["D-1"]
        assert adata.obs_names.tolist() == list(expected)
        np.testing.assert_array_equal(_dense(adata), list(expected.values()))

    def test_one_genome_reads_as_before(self, tmp_path):
        p = tx.write_10x_h5_legacy(tmp_path / "legacy.h5")
        adata = read_adata(p)
        assert adata.var.columns.tolist() == ["gene_symbols"]  # no "genome"
        assert adata.var_names.tolist() == tx.GENE_IDS
        np.testing.assert_array_equal(_dense(adata), tx.counts_cxg())
        assert _io.peek_shape(p).genomes == ["hg19"]
        assert read_adata(p, genome="hg19").shape == adata.shape

    def test_peek_shape_of_cell_ranger_3_genomes(self, tmp_path):
        p = tx.write_10x_h5_v3(
            tmp_path / "v3.h5",
            feature_types=("Gene Expression",) * 3,
            genomes=("GRCh38", "mm10", "mm10"),
        )
        assert _io.peek_shape(p).genomes == ["GRCh38", "mm10"]
        assert read_adata(p, genome="mm10").var_names.tolist() == tx.GENE_IDS[1:]

    def test_data_loader_lists_the_genomes(self, tmp_path):
        from sclab._sclab import _describe

        p = write_legacy_genomes(tmp_path / "hgmm.h5")
        assert _describe(p).endswith("5×5 · 2 genomes · hg19, mm10")
        assert "genomes" not in _describe(tx.write_10x_h5_legacy(tmp_path / "1.h5"))


# --------------------------------------------------------------------------
# vendored scanpy readers used by sclab
# --------------------------------------------------------------------------
class TestVendoredReaders:
    def test_read_10x_h5_genome_filter(self, tmp_path):
        from sclab.scanpy.readwrite import read_10x_h5

        p = tx.write_10x_h5_v3(
            tmp_path / "v3.h5",
            feature_types=("Gene Expression",) * 3,
            genomes=("hg", "mm", "mm"),
        )
        adata = read_10x_h5(p, genome="mm")
        assert adata.var_names.tolist() == tx.GENE_NAMES[1:]
        assert not adata.is_view
        with pytest.raises(ValueError, match="Could not find data"):
            read_10x_h5(p, genome="zz")

    def test_read_10x_h5_gex_only_false_keeps_all(self, tmp_path):
        from sclab.scanpy.readwrite import read_10x_h5

        p = tx.write_10x_h5_v3(tmp_path / "v3.h5")
        adata = read_10x_h5(p, gex_only=False)
        assert adata.n_vars == 3
        assert adata.var["feature_types"].tolist() == [
            "Gene Expression",
            "Gene Expression",
            "Antibody Capture",
        ]

    def test_read_10x_h5_legacy_multi_genome_requires_genome(self, tmp_path):
        import h5py

        from sclab.scanpy.readwrite import read_10x_h5

        p = tx.write_10x_h5_legacy(tmp_path / "legacy.h5", genome="hg19")
        with h5py.File(p, "a") as f:
            f.copy("hg19", "mm10")
        with pytest.raises(ValueError, match="more than one genome"):
            read_10x_h5(p)
        assert read_10x_h5(p, genome="mm10").shape == (4, 3)
        with pytest.raises(ValueError, match="Could not find genome"):
            read_10x_h5(p, genome="nope")

    def test_read_10x_mtx_var_names_options(self, tmp_path):
        from sclab.scanpy.readwrite import read_10x_mtx

        folder = tx.write_10x_mtx_v3(tmp_path / "mtx")
        by_symbol = read_10x_mtx(folder)
        assert by_symbol.var_names.tolist() == tx.GENE_NAMES[:2]
        assert by_symbol.var["gene_ids"].tolist() == tx.GENE_IDS[:2]
        by_id = read_10x_mtx(folder, var_names="gene_ids", gex_only=False)
        assert by_id.var_names.tolist() == tx.GENE_IDS
        assert by_id.var["gene_symbols"].tolist() == tx.GENE_NAMES
        with pytest.raises(ValueError, match="var_names"):
            read_10x_mtx(folder, var_names="bogus")

    def test_read_10x_mtx_prefix_and_make_unique(self, tmp_path):
        from sclab.scanpy.readwrite import read_10x_mtx

        folder = tx.write_10x_mtx_legacy(tmp_path / "mtx")
        for f in list(folder.iterdir()):
            f.rename(folder / f"pA_{f.name}")
        # duplicate gene symbol
        genes = folder / "pA_genes.tsv"
        genes.write_text("ENSG1\tDUP\nENSG2\tDUP\nENSG3\tGC\n")
        adata = read_10x_mtx(folder, prefix="pA_")
        assert adata.var_names.is_unique
        assert adata.var_names.tolist() == ["DUP", "DUP-1", "GC"]


# --------------------------------------------------------------------------
# URL helpers
# --------------------------------------------------------------------------
class _FakeResponse:
    def __init__(self, content: bytes, status: int = 200, headers=None):
        self._content = content
        self.status_code = status
        self.headers = (
            headers if headers is not None else {"content-length": str(len(content))}
        )

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")

    def iter_content(self, block_size):
        for i in range(0, len(self._content), block_size):
            yield self._content[i : i + block_size]


@pytest.fixture
def fake_get(monkeypatch):
    calls = []
    store = {}

    def get(url, stream=False, **kw):
        calls.append((url, stream))
        return store[url]

    monkeypatch.setattr(requests, "get", get)
    get.calls = calls
    get.store = store
    return get


class TestUrlHelpers:
    @pytest.mark.parametrize(
        "url,expected",
        [
            ("https://example.com/a.h5ad", True),
            ("http://localhost:8000/x", True),
            ("ftp://host/file", True),
            ("example.com/a.h5ad", False),
            ("/local/path.h5ad", False),
            ("https://", False),
            ("", False),
            (None, False),
            (123, False),
        ],
    )
    def test_is_valid_url(self, url, expected):
        assert is_valid_url(url) is expected

    def test_fetch_file_concatenates_chunks(self, fake_get):
        payload = bytes(range(256)) * 20  # 5120 bytes -> several 1 KiB blocks
        fake_get.store["https://x.org/f"] = _FakeResponse(payload)
        buf = fetch_file("https://x.org/f", progress=False)
        assert isinstance(buf, BytesIO)
        assert buf.getvalue() == payload
        assert fake_get.calls == [("https://x.org/f", True)]

    def test_fetch_file_with_progress_and_missing_length(self, fake_get):
        payload = b"abc" * 1000
        fake_get.store["https://x.org/f"] = _FakeResponse(payload, headers={})
        buf = fetch_file("https://x.org/f", progress=True)
        assert buf.getvalue() == payload

    def test_fetch_file_http_error(self, fake_get):
        fake_get.store["https://x.org/f"] = _FakeResponse(b"", status=404)
        with pytest.raises(requests.HTTPError):
            fetch_file("https://x.org/f", progress=False)

    def test_load_adata_from_url_h5ad(self, tmp_path, fake_get):
        import pandas as pd

        src = AnnData(
            tx.counts_cxg(),
            obs=pd.DataFrame(index=tx.BARCODES),
            var=pd.DataFrame({"gene_ids": tx.GENE_IDS}, index=tx.GENE_NAMES),
        )
        p = tmp_path / "x.h5ad"
        src.write_h5ad(p)
        url = "https://x.org/data/x.h5ad?download=1"
        fake_get.store[url] = _FakeResponse(p.read_bytes())
        adata = load_adata_from_url(url, progress=False)
        assert adata.var_names.tolist() == tx.GENE_IDS
        np.testing.assert_array_equal(_dense(adata), tx.counts_cxg())

    @pytest.mark.parametrize("url", ["not a url", "example.com/a.h5ad", ""])
    def test_load_adata_from_url_rejects_invalid_url(self, url):
        with pytest.raises(ValueError, match="URL is not valid"):
            load_adata_from_url(url)

    def test_load_adata_from_url_rejects_unknown_suffix(self, fake_get):
        url = "https://x.org/data.csv"
        fake_get.store[url] = _FakeResponse(b"a,b\n")
        with pytest.raises(ValueError, match=r"'\.csv'.*\.h5.*\.h5ad"):
            load_adata_from_url(url, progress=False)

    def test_load_adata_from_url_10x_h5(self, tmp_path, fake_get):
        p = tx.write_10x_h5_v3(tmp_path / "v3.h5")
        url = "https://x.org/data/v3.h5"
        fake_get.store[url] = _FakeResponse(p.read_bytes())
        adata = load_adata_from_url(url, progress=False)
        assert adata.shape == (4, 2)
        assert adata.var_names.tolist() == tx.GENE_IDS[:2]
        np.testing.assert_array_equal(_dense(adata), tx.counts_cxg()[:, :2])


class TestReadAdataBytes:
    def test_h5_from_bytesio(self, tmp_path):
        p = tx.write_10x_h5_v3(tmp_path / "v3.h5")
        adata = _read_adata_bytes(BytesIO(p.read_bytes()), ".h5")
        assert adata.shape == (4, 2)
        assert adata.var_names.tolist() == tx.GENE_IDS[:2]
        np.testing.assert_array_equal(_dense(adata), tx.counts_cxg()[:, :2])

    def test_h5_from_raw_bytes_and_var_names(self, tmp_path):
        p = tx.write_10x_h5_v3(tmp_path / "v3.h5")
        adata = _read_adata_bytes(p.read_bytes(), ".h5", var_names="not_a_column")
        assert adata.var_names.tolist() == tx.GENE_NAMES[:2]

    def test_h5ad_roundtrip_is_in_memory(self, tmp_path):
        import pandas as pd

        src = AnnData(
            tx.counts_cxg(),
            obs=pd.DataFrame(index=tx.BARCODES),
            var=pd.DataFrame({"gene_ids": tx.GENE_IDS}, index=tx.GENE_NAMES),
        )
        p = tmp_path / "x.h5ad"
        src.write_h5ad(p)
        adata = _read_adata_bytes(BytesIO(p.read_bytes()), ".h5ad")
        assert not adata.isbacked
        assert adata.var_names.tolist() == tx.GENE_IDS
        np.testing.assert_array_equal(_dense(adata), tx.counts_cxg())

    def test_temp_dir_is_removed(self, tmp_path, monkeypatch):
        import tempfile

        seen = []
        real = tempfile.TemporaryDirectory

        class Spy(real):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                seen.append(self.name)

        monkeypatch.setattr(_io.tempfile, "TemporaryDirectory", Spy)
        p = tx.write_10x_h5_v3(tmp_path / "v3.h5")
        _read_adata_bytes(p.read_bytes(), ".h5")
        assert len(seen) == 1
        assert not Path(seen[0]).exists()

    def test_unsupported_suffix(self):
        with pytest.raises(ValueError, match="10x h5, h5ad"):
            _read_adata_bytes(b"a,b\n", ".csv")


class TestDataLoaderOnUpload:
    @staticmethod
    def _loader(tmp_path):
        from sclab._sclab import DataLoader

        loaded = []
        loader = DataLoader(
            lambda adata, source: loaded.append((adata, source)),
            user_ns={},
            dest_dir=tmp_path / "ws",
        )
        return loader, loaded

    @staticmethod
    def _upload(name: str, content: bytes) -> tuple:
        return (
            {
                "name": name,
                "type": "application/octet-stream",
                "size": len(content),
                "last_modified": datetime.now(timezone.utc),
                "content": memoryview(content),
            },
        )

    def test_upload_10x_h5(self, tmp_path):
        loader, loaded = self._loader(tmp_path)
        p = tx.write_10x_h5_v3(tmp_path / "v3.h5")
        loader.upload.value = self._upload("v3.h5", p.read_bytes())
        ((adata, source),) = loaded
        assert source == str(tmp_path / "ws" / "uploads" / "v3.h5")
        assert adata.shape == (4, 2)
        assert adata.var_names.tolist() == tx.GENE_IDS[:2]

    def test_upload_unsupported_suffix_loads_nothing(self, tmp_path):
        loader, loaded = self._loader(tmp_path)
        loader.upload.value = self._upload("data.csv", b"a,b\n")
        assert loaded == [] and "Cannot read data.csv" in loader.status.value


# --------------------------------------------------------------------------
# get_file_hash
# --------------------------------------------------------------------------
class TestFileHash:
    def test_known_digests(self, tmp_path):
        p = tmp_path / "f.txt"
        p.write_bytes(b"abc")
        assert (
            get_file_hash(p)
            == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        )
        assert get_file_hash(p, "md5") == "900150983cd24fb0d6963f7d28e17f72"
        assert get_file_hash(str(p), algorithm="sha1") == (
            "a9993e364706816aba3e25717850c26c9cd0d89d"
        )

    def test_empty_file_and_content_sensitivity(self, tmp_path):
        a, b = tmp_path / "a", tmp_path / "b"
        a.write_bytes(b"")
        b.write_bytes(b"x")
        assert get_file_hash(a, "md5") == "d41d8cd98f00b204e9800998ecf8427e"
        assert get_file_hash(a) != get_file_hash(b)

    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            get_file_hash(tmp_path / "nope")

    def test_unknown_algorithm(self, tmp_path):
        p = tmp_path / "f"
        p.write_bytes(b"x")
        with pytest.raises(ValueError):
            get_file_hash(p, "not-a-hash")


def test_unique_path_keeps_a_double_extension(tmp_path):
    for name, new in [("meta.csv.gz", "meta-2.csv.gz"), ("a.b.h5ad", "a.b-2.h5ad")]:
        (tmp_path / name).touch()
        assert _io.unique_path(tmp_path / name) == tmp_path / new
    (tmp_path / "meta-2.csv.gz").touch()
    assert _io.unique_path(tmp_path / "meta.csv.gz").name == "meta-3.csv.gz"


def test_download_checks_the_full_gz_suffix(tmp_path):
    with pytest.raises(ValueError, match="Unsupported file type '.csv.gz'"):
        _io.download("https://x.org/meta.csv.gz", tmp_path)  # datasets only
    with pytest.raises(ValueError, match="Unsupported file type '.json.gz'"):
        _io.download("https://x.org/m.json.gz", tmp_path, suffixes=(".csv.gz",))
    with pytest.raises(ValueError, match="Unsupported file type '.gz'"):
        _io.download("https://x.org/m.gz", tmp_path, suffixes=(".csv.gz",))


def _write_h5ad_06(path, x):
    """The layout anndata 0.6 wrote: obs, var and obsm as compound arrays (the
    index first, categoricals as codes with their categories in uns), a sparse
    X as a group with ``h5sparse_*`` attributes."""
    obs = np.zeros(4, dtype=[("index", "S4"), ("leiden", "i1"), ("n", "<i4")])
    obs["index"] = ["c0", "c1", "c2", "c3"]
    var = np.zeros(3, dtype=[("index", "S4"), ("symbol", "S4")])
    var["index"] = var["symbol"] = ["g0", "g1", "g2"]
    with h5py.File(path, "w") as f:
        f["obs"], f["var"] = obs, var
        f["obsm"] = np.zeros(4, dtype=[("X_umap", "<f4", (2,))])
        f["uns/leiden_categories"] = np.array([b"0", b"1"])
        if x != "none":
            X = sp.csr_matrix(np.eye(4, 3, dtype=np.float32))
            g = f.create_group("X")
            g["data"], g["indices"], g["indptr"] = X.data, X.indices, X.indptr
            if x == "attrs":
                g.attrs["h5sparse_format"] = "csr"
                g.attrs["h5sparse_shape"] = np.array(X.shape)


@pytest.mark.parametrize("x", ["attrs", "bare", "none"])
def test_peek_anndata_06_h5ad(tmp_path, x):
    path = tmp_path / "old.h5ad"
    _write_h5ad_06(path, x)

    assert _io.peek_shape(path) == (None if x == "none" else (4, 3))
    got = _io.peek_sclab(path)
    assert got["shape"] == (4, 3)
    assert got["obs"] == [
        {"name": "leiden", "dtype": "category", "n_categories": 2},
        {"name": "n", "dtype": "int32"},
    ]
    assert got["var"] == ["symbol"]
    assert got["obsm"] == ["X_umap"]
    assert got["layers"] is None
    assert got["x"]["kind"] == {"attrs": "csr", "bare": "dense", "none": "none"}[x]
    if x != "bare":  # anndata cannot read a sparse X without attributes
        a = _io.read_adata(path)
        assert a.shape == got["shape"]
        assert list(a.obs) == [c["name"] for c in got["obs"]]
