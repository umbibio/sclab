"""Dataset lineage records: signatures, ids, merge / split, peek, PROV."""

import hashlib
import io
from importlib.util import find_spec
import json
import math
import re

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from sclab import lineage
from sclab._io import peek_sclab, read_adata, write_web_zarr
from sclab.io import load_x
from sclab.preprocess import merge_datasets, split_by_input
from sclab.session import Session


HAS_ZARR = find_spec("zarr") is not None  # not a dependency of old anndata
ZARR = pytest.mark.skipif(not HAS_ZARR, reason="zarr not installed")
STORES = ["h5ad", pytest.param("zarr", marks=ZARR), pytest.param("web", marks=ZARR)]


def save(adata, path, kind):
    """``adata`` written as an .h5ad, a .zarr or a write_web_zarr store."""
    path = path.with_suffix(".h5ad" if kind == "h5ad" else ".zarr")
    if kind == "h5ad":
        adata.write_h5ad(path)
    elif kind == "zarr":
        adata.write_zarr(path)
    else:
        write_web_zarr(adata, path, csc_layers=[])
    return path


def counts(n_obs=60, n_vars=40, seed=0, low=10):
    """Poisson counts; the first ``low`` cells nearly empty (QC drops them)."""
    rng = np.random.default_rng(seed)
    X = rng.poisson(3, (n_obs, n_vars)).astype(np.float32)
    X[:low] = 0
    X[:low, :2] = 1
    adata = ad.AnnData(sp.csr_matrix(X))
    adata.obs_names = [f"AAAC{i:04d}-1" for i in range(n_obs)]
    adata.var_names = [f"GENE{i}X" for i in range(n_vars)]
    adata.layers["counts"] = adata.X.copy()
    return adata


def write(adata, path):
    adata.write_h5ad(path)
    return path


def no_record(adata):
    adata.uns.get("sclab", {}).pop("lineage", None)
    return adata


# ---------------------------------------------------------------- signatures


def test_signature_invariant_to_order_format_and_layer_name():
    a = counts()
    cs = lineage.content_signature(a)
    shuffled = a[::-1, ::-1].copy()
    assert lineage.content_signature(shuffled) == cs
    dense = a.copy()
    dense.layers["counts"] = dense.layers["counts"].toarray()
    assert lineage.content_signature(dense) == cs
    as_int = a.copy()
    as_int.layers["counts"] = as_int.layers["counts"].astype(np.int32).tocsc()
    assert lineage.content_signature(as_int) == cs
    in_x = ad.AnnData(
        a.layers["counts"].copy(), obs=a.obs, var=a.var
    )  # no counts layer
    assert lineage._signature_layer(in_x) == "X"
    assert lineage.content_signature(in_x) == cs  # the layer name is not hashed


def test_signature_changes_with_cells_genes_and_counts():
    a = counts()
    cs = lineage.content_signature(a)
    assert lineage.content_signature(a[1:].copy()) != cs
    assert lineage.content_signature(a[:, 1:].copy()) != cs
    changed = a.copy()
    changed.layers["counts"][5, 5] += 1
    assert lineage.content_signature(changed) != cs
    renamed = a.copy()
    renamed.obs_names = [f"x{i}" for i in range(a.n_obs)]
    assert lineage.content_signature(renamed) != cs
    # X is not the signature layer while counts exists
    other_x = a.copy()
    other_x.X = other_x.X * 2.5
    assert lineage.content_signature(other_x) == cs


def test_signature_encoding():
    a = ad.AnnData(np.array([[1, 2], [3, 4]], dtype=np.int64))
    a.obs_names, a.var_names = ["c2", "c1"], ["g1", "g0"]
    raw = b"cs1\n2\n2\nc1\nc2\n\0\ng0\ng1\n\0\n10"
    assert lineage.content_signature(a) == "cs1:" + hashlib.sha256(raw).hexdigest()


def test_totals_integral_float_and_overflow():
    total = lineage._total
    assert total([np.array([1.0, 2.0], np.float32), np.array([3], np.int8)]) == "6"
    tenths = [np.full(5, 0.1), np.full(5, 0.1)]
    assert total(tenths) == repr(math.fsum([0.1] * 10)) == "1.0"
    # integral chunks first, then fractions: the integer part is kept exact
    mixed = [np.array([2.0**60, 1.0]), np.array([0.5])]
    assert total(mixed) == repr(math.fsum([2.0**60, 1.0, 0.5]))
    big = np.full(4, 2**62, dtype=np.int64)  # int64 accumulation would overflow
    assert total([big]) == str(4 * 2**62)
    huge = np.array([2.0**60] * 3 + [1.0])  # beyond 2**53: Python ints
    assert total([huge]) == str(3 * 2**60 + 1)
    assert total([np.array([True, False, True])]) == "2"
    assert total([np.array([np.nan])]) == "nan"
    assert total([]) == "0"


@pytest.mark.parametrize("kind", STORES)
def test_signature_survives_saving(tmp_path, kind):
    a = counts()
    path = save(a, tmp_path / "a", kind)
    assert lineage.content_signature(read_adata(path)) == lineage.content_signature(a)


@pytest.mark.parametrize("kind", STORES)
def test_lazy_signature_equals_eager(tmp_path, kind):
    a = counts()
    a.X = a.X.toarray() * 0.5  # dense, not integral: X read in row blocks
    lazy = read_adata(save(a, tmp_path / "a", kind), lazy=True)
    assert lazy.X is None
    for layer in ("counts", "X"):
        assert lineage.content_signature(lazy, layer) == lineage.content_signature(
            a, layer
        )
    assert lineage.read(lazy)["content_signature"] == lineage.content_signature(a)
    if kind == "h5ad":
        lazy._sclab_zarr.close()


def test_load_x_signs_a_lazy_record_left_unsigned(tmp_path):
    a = counts()
    lazy = read_adata(write(a, tmp_path / "a.h5ad"), lazy=True)
    record = lineage.read(lazy)
    record["content_signature"] = record["sources"][0]["content_signature"] = None
    record["content_history"][0]["content_signature"] = None
    lineage._write(lazy, record)
    load_x(lazy)
    record = lineage.read(lazy)
    cs = lineage.content_signature(a)
    assert (
        record["content_signature"] == record["sources"][0]["content_signature"] == cs
    )
    assert record["content_history"][0]["content_signature"] == cs


# ---------------------------------------------------------------- raw sources


def test_load_mints_a_record_and_reopen_keeps_it(tmp_path):
    path = write(counts(), tmp_path / "raw.h5ad")
    a = read_adata(path)
    record = lineage.read(a)
    assert lineage.validate(record) == []
    assert record["activity"]["type"] == "load"
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    (source,) = record["sources"]
    assert source == {
        "id": f"urn:sha256:{sha}",
        "file_sha256": sha,
        "file_name": "raw.h5ad",
        "size": path.stat().st_size,
        "content_signature": record["content_signature"],
        "role": "raw",
    }
    assert record["content_history"] == [
        {
            "content_signature": record["content_signature"],
            "history_hash": record["content_history"][0]["history_hash"],
            "step": None,
        }
    ]
    assert lineage.read(read_adata(path))["id"] != record["id"]  # a new load
    a.write_h5ad(tmp_path / "saved.h5ad")
    assert lineage.read(read_adata(tmp_path / "saved.h5ad")) == record  # re-open
    if HAS_ZARR:
        for kind in ("zarr", "web"):
            saved = save(a, tmp_path / f"saved-{kind}", kind)
            assert lineage.read(read_adata(saved)) == record


def test_app_file_sha256_passthrough(tmp_path):
    path = write(counts(), tmp_path / "upload.h5ad")
    sha = "AB" * 32
    a = read_adata(path, file_sha256=sha, file_name="pbmc.h5ad")
    (source,) = lineage.read(a)["sources"]
    assert (
        source["file_sha256"] == "ab" * 32 and source["id"] == "urn:sha256:" + "ab" * 32
    )
    assert source["file_name"] == "pbmc.h5ad" and source["size"] == path.stat().st_size
    with pytest.raises(ValueError, match="64 hex"):
        read_adata(path, file_sha256="not-a-hash")


def test_file_signature_of_path_bytes_buffer_and_folder(tmp_path):
    data = b"x" * 3_000_000
    (tmp_path / "f.bin").write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    expected = {"file_sha256": sha, "size": len(data), "file_name": "f.bin"}
    assert lineage.file_signature(tmp_path / "f.bin") == expected
    assert lineage.file_signature(data) == {**expected, "file_name": None}
    buf = io.BytesIO(data)
    assert lineage.file_signature(buf) == {**expected, "file_name": None}
    assert buf.tell() == 0
    with open(tmp_path / "f.bin", "rb") as f:
        assert lineage.file_signature(f) == expected
    folder = tmp_path / "mtx"
    (folder / "sub").mkdir(parents=True)
    (folder / "b.txt").write_bytes(b"b")
    (folder / "sub" / "a.txt").write_bytes(b"a")
    manifest = "".join(
        f"{hashlib.sha256(c).hexdigest()}  {n}\n"
        for n, c in [("b.txt", b"b"), ("sub/a.txt", b"a")]
    )
    assert lineage.file_signature(folder) == {
        "file_sha256": hashlib.sha256(manifest.encode()).hexdigest(),
        "size": 2,
        "file_name": "mtx",
    }


# ---------------------------------------------------------------- steps keep the id


def test_id_kept_across_qc_keep_drop_and_preprocess(tmp_path):
    a = read_adata(write(counts(), tmp_path / "raw.h5ad"))
    first = lineage.read(a)
    s = Session(a)
    s.run("QC", {"min_genes": 5, "min_cells": 0, "min_counts": 10})
    record = lineage.read(s.adata)
    assert s.adata.n_obs < 60
    assert record["id"] == first["id"]
    assert len(record["content_history"]) == 2
    qc = record["content_history"][1]
    assert (
        qc["step"] == len(s.history()) - 1 and s.history()[qc["step"]]["step"] == "QC"
    )
    assert qc["content_signature"] == record["content_signature"]
    assert qc["content_signature"] == lineage.content_signature(s.adata)
    assert qc["history_hash"] == s.history_hash()

    s.run("Preprocess")  # X changes, the counts layer (the signature's) does not
    assert lineage.read(s.adata)["content_history"] == record["content_history"]

    mask = np.arange(s.adata.n_obs) % 2 == 0
    s.run("filter_rows", {"mask": s.store_selection(mask)})
    after = lineage.read(s.adata)
    assert after["id"] == first["id"] and len(after["content_history"]) == 3
    assert after["content_signature"] == lineage.content_signature(s.adata)
    assert lineage.validate(after) == []


def test_x_signature_follows_steps_declaring_x(tmp_path):
    a = counts()
    del a.layers["counts"]
    a = read_adata(write(a, tmp_path / "x.h5ad"))
    assert lineage.read(a)["signature_layer"] == "X"

    class WritesX:
        @staticmethod
        def outputs(params, adata):
            return [{"location": {"X": "X"}}] if params.get("x") else []

    history = [{"step": "s", "params": {}, "status": "success"}]
    a.X = a.X * 0.5
    lineage._after_step(a, WritesX, {"params": {}}, a.shape, history)  # declares none
    assert len(lineage.read(a)["content_history"]) == 1
    lineage._after_step(a, WritesX, {"params": {"x": 1}}, a.shape, history)
    record = lineage.read(a)
    assert (
        len(record["content_history"]) == 2
        and record["content_history"][1]["step"] == 0
    )
    assert record["content_signature"] == lineage.content_signature(a, "X")
    a.X = a.X * 2
    lineage._after_step(a, None, {"params": {}}, a.shape, history)  # unknown: checked
    assert len(lineage.read(a)["content_history"]) == 3


def test_refresh_after_an_outside_change(tmp_path):
    a = read_adata(write(counts(), tmp_path / "raw.h5ad"))
    before = lineage.read(a)
    assert lineage.refresh(a)["content_history"] == before["content_history"]
    a._inplace_subset_obs(a.obs_names[5:])
    record = lineage.refresh(a)
    assert record["id"] == before["id"] and len(record["content_history"]) == 2
    assert lineage.refresh(counts()) is None  # no record: nothing minted


def test_save_as_mints_a_processed_id(tmp_path):
    a = read_adata(write(counts(), tmp_path / "raw.h5ad"))
    old = lineage.read(a)
    a.layers["counts"][0, 0] += 7  # unsaved outside edit: refreshed first
    new = lineage.save_as(a, name="raw")
    assert lineage.read(a) == new and lineage.validate(new) == []
    assert new["id"] != old["id"] and new["activity"]["type"] == "save_as"
    assert new["sources"] == old["sources"]
    (d,) = new["derived_from"]
    assert d["id"] == old["id"] and d["relation"] == "processed" and d["name"] == "raw"
    assert (
        d["content_signature"]
        == new["content_signature"]
        == lineage.content_signature(a)
    )


def test_save_as_records_the_steps_since_the_previous_id(tmp_path):
    s = Session(read_adata(write(counts(), tmp_path / "raw.h5ad")))
    s.run("QC", {"min_genes": 5, "min_cells": 0, "min_counts": 10})
    s.run("Preprocess")
    n = len(s.history())
    first = lineage.save_as(s.adata, name="raw")
    (d,) = first["derived_from"]
    assert d["steps"] == {"from": 0, "to": n - 1, "history_hash": s.history_hash()}
    assert lineage.validate(first) == []
    mask = np.arange(s.adata.n_obs) % 2 == 0
    s.run("filter_rows", {"mask": s.store_selection(mask)})
    second = lineage.save_as(s.adata)
    (d,) = second["derived_from"]
    assert d["id"] == first["id"]
    assert d["steps"] == {"from": n, "to": n, "history_hash": s.history_hash()}
    (d,) = lineage.save_as(s.adata)["derived_from"]  # no step since: none
    assert d["id"] == second["id"] and d["steps"] is None


def test_save_as_after_a_merge(tmp_path):
    s = Session(merge_datasets(dict(zip("AB", two_inputs(tmp_path)))))
    merged = lineage.read(s.adata)
    s.run("filter_rows", {"mask": s.store_selection(np.arange(s.adata.n_obs) > 3)})
    s.run("filter_rows", {"mask": s.store_selection(np.arange(s.adata.n_obs) > 5)})
    record = lineage.save_as(s.adata, name="merged")
    (d,) = record["derived_from"]
    assert d["id"] == merged["id"] and lineage.validate(record) == []
    last = len(s.history()) - 1
    assert s.history()[0]["step"] == "merge" and last == 2
    assert d["steps"] == {"from": 1, "to": last, "history_hash": s.history_hash()}


# ---------------------------------------------------------------- merge and split


def two_inputs(tmp_path):
    a = read_adata(write(counts(seed=1), tmp_path / "a.h5ad"))
    b = read_adata(write(counts(n_obs=50, seed=2), tmp_path / "b.h5ad"))
    return a, b


def test_merge_records_inputs_and_barcode_sets(tmp_path):
    a, b = two_inputs(tmp_path)
    merged = merge_datasets({"A": a, "B": b})
    record = lineage.read(merged)
    assert lineage.validate(record) == []
    assert record["activity"]["type"] == "merge"
    assert record["sources"] == lineage.read(a)["sources"] + lineage.read(b)["sources"]
    assert record["content_signature"] == lineage.content_signature(merged)
    for d, (name, x) in zip(record["derived_from"], {"A": a, "B": b}.items()):
        assert d["relation"] == "merge_input" and d["name"] == name
        assert d["id"] == lineage.read(x)["id"]
        assert d["content_signature"] == lineage.read(x)["content_signature"]
        cells = d["cells"]
        assert cells["label"] == "sample" and cells["value"] == name
        expected = "\n".join(sorted(x.obs_names)).encode()
        assert cells["barcode_set"] == "sha256:" + hashlib.sha256(expected).hexdigest()
        # the suffix is what concat's index_unique really appended
        names = merged.obs_names[merged.obs["sample"] == name]
        assert names.tolist() == [n + cells["barcode"]["suffix"] for n in x.obs_names]
    params = json.loads(merged.uns["sclab"]["history"])[0]["params"]
    assert set(params) == {
        "parents",
        "join",
        "label",
        "keys",
        "index_unique",
        "counts_layer",
        "equalize_depth",
        "random_state",
    }


def test_merge_of_inputs_without_records():
    a, b = counts(seed=1), counts(seed=2)
    record = lineage.read(merge_datasets({"A": a, "B": b}))
    assert [d["content_signature"] for d in record["derived_from"]] == [
        lineage.content_signature(a),
        lineage.content_signature(b),
    ]
    assert all(d["id"].startswith("urn:uuid:") for d in record["derived_from"])
    assert "lineage" not in a.uns.get("sclab", {})  # the parents are not modified


def test_merge_with_given_lineage_ids(tmp_path):
    import uuid

    a, b = two_inputs(tmp_path)
    before = lineage.read(a), lineage.read(b)
    ids = {
        "A": {"id": f"urn:uuid:{uuid.uuid4()}", "name": "A (processed)"},
        "B": {"id": f"urn:uuid:{uuid.uuid4()}", "content_signature": "cs1:" + "0" * 64},
    }
    merged = merge_datasets({"A": a, "B": b}, lineage_ids=ids)
    record = lineage.read(merged)
    assert lineage.validate(record) == []
    da, db = record["derived_from"]
    assert da["id"] == ids["A"]["id"] and da["name"] == "A (processed)"
    assert da["content_signature"] == before[0]["content_signature"]
    assert db["id"] == ids["B"]["id"] and db["name"] == "B"
    assert db["content_signature"] == ids["B"]["content_signature"]
    assert (lineage.read(a), lineage.read(b)) == before  # parents unchanged
    plain = merge_datasets({"A": a, "B": b})  # the same merge otherwise
    assert (merged.X != plain.X).nnz == 0
    pd.testing.assert_frame_equal(merged.obs, plain.obs)
    # the two merges can straddle a second boundary: compare without "time"
    no_time = re.compile(r'"time": "[^"]*"')
    assert no_time.sub("", merged.uns["sclab"]["history"]) == no_time.sub(
        "", plain.uns["sclab"]["history"]
    )
    assert [d["cells"] for d in record["derived_from"]] == [
        d["cells"] for d in lineage.read(plain)["derived_from"]
    ]
    assert list(split_by_input(merged)) == ["A", "B"]


@pytest.mark.parametrize(
    "given, message",
    [
        ({"A": {"id": "1234"}}, "id must be 'urn:uuid:<uuid>'"),
        ({"A": {}}, "id must be"),
        ({"A": {"id": "urn:uuid:x", "content_signature": None}}, "id must be"),
        (
            {"A": {"id": "urn:uuid:00000000-0000-4000-8000-000000000000",
                   "content_signature": "cs1:zz"}},
            "content_signature must be",
        ),
        ({"C": {"id": "urn:uuid:00000000-0000-4000-8000-000000000000"}},
         "not datasets being merged"),
    ],
)  # fmt: skip
def test_merge_refuses_bad_lineage_ids(tmp_path, given, message):
    a, b = two_inputs(tmp_path)
    with pytest.raises(ValueError, match=re.escape(message)):
        merge_datasets({"A": a, "B": b}, lineage_ids=given)


def test_split_restores_inputs_and_links_them(tmp_path):
    a, b = two_inputs(tmp_path)
    merged = merge_datasets({"A": a, "B": b})
    merged.obsm["X_test"] = np.arange(merged.n_obs * 2).reshape(-1, 2)
    m_record = lineage.read(merged)
    parts = split_by_input(merged)
    assert list(parts) == ["A", "B"]
    for name, x in {"A": a, "B": b}.items():
        part = parts[name]
        assert part.obs_names.tolist() == x.obs_names.tolist()
        assert list(part.obs.columns) == list(
            x.obs.columns
        )  # label, original_barcode gone
        np.testing.assert_array_equal(
            part.layers["counts"].toarray(), x.layers["counts"].toarray()
        )
        assert part.obsm["X_test"].shape == (x.n_obs, 2)
        record = lineage.read(part)
        assert lineage.validate(record) == [] and record["activity"]["type"] == "split"
        assert record["id"] not in (m_record["id"], lineage.read(x)["id"])
        split_of, processed = record["derived_from"]
        assert split_of["relation"] == "split_of" and split_of["id"] == m_record["id"]
        assert split_of["cells"]["value"] == name
        assert processed == {
            "id": lineage.read(x)["id"],
            "content_signature": lineage.read(x)["content_signature"],
            "name": name,
            "relation": "processed",
            "steps": None,  # no step since the merge
            "cells": None,
        }
        # unprocessed: the same content as the input
        assert record["content_signature"] == lineage.read(x)["content_signature"]


def test_split_links_the_input_only_with_all_its_cells(tmp_path):
    a, b = two_inputs(tmp_path)
    s = Session(merge_datasets({"A": a, "B": b}))
    # drop 3 cells of A only
    s.run(
        "filter_rows",
        {
            "mask": s.store_selection(
                ~s.adata.obs_names.isin([f"AAAC{i:04d}-1-A" for i in (20, 21, 22)])
            )
        },
    )
    parts = split_by_input(s.adata)
    assert parts["A"].n_obs == a.n_obs - 3
    assert [d["relation"] for d in lineage.read(parts["A"])["derived_from"]] == [
        "split_of"
    ]
    b_links = lineage.read(parts["B"])["derived_from"]
    assert [d["relation"] for d in b_links] == ["split_of", "processed"]
    assert b_links[1]["steps"] == {"from": 1, "to": 1, "history_hash": s.history_hash()}


def test_split_of_a_merge_of_merges(tmp_path):
    a, b = two_inputs(tmp_path)
    c = read_adata(write(counts(n_obs=30, seed=3), tmp_path / "c.h5ad"))
    m1 = merge_datasets({"A": a, "B": b})  # A and B share barcodes
    m2 = merge_datasets({"M1": m1, "C": c}, label="run")
    (d_m1, _) = lineage.read(m2)["derived_from"]
    first = "\n".join(sorted(m1.obs["original_barcode"])).encode()
    assert d_m1["cells"]["barcode_set"] == "sha256:" + hashlib.sha256(first).hexdigest()
    parts = split_by_input(m2)
    part = parts["M1"]
    assert part.obs_names.tolist() == m1.obs_names.tolist()  # "-A" / "-B" kept
    assert part.obs["original_barcode"].tolist() == m1.obs["original_barcode"].tolist()
    assert list(part.obs.columns) == list(m1.obs.columns)
    links = lineage.read(part)["derived_from"]
    assert [d["relation"] for d in links] == ["split_of", "processed"]
    assert links[1]["id"] == lineage.read(m1)["id"]
    assert "original_barcode" not in parts["C"].obs


def test_split_without_a_merge_record_raises():
    with pytest.raises(ValueError, match="No merge record"):
        split_by_input(counts())


# ---------------------------------------------------------------- peek


@pytest.fixture
def no_matrix_reads(monkeypatch):
    """Call it to record every h5py / zarr array read from then on, failing
    on one under X or layers; returns the list of the arrays read."""
    read = []

    def spy(cls, attr):
        real = getattr(cls, attr)

        def wrapped(self, *args, **kwargs):
            name = (getattr(self, "name", None) or getattr(self, "path", "")).lstrip(
                "/"
            )
            read.append(name)
            assert not name.startswith(("X", "layers")), f"read {name}"
            return real(self, *args, **kwargs)

        monkeypatch.setattr(cls, attr, wrapped)

    def watch():
        spy(h5py.Dataset, "__getitem__")
        spy(h5py.Dataset, "read_direct")
        if HAS_ZARR:
            import zarr

            spy(zarr.Array, "__getitem__")
            spy(zarr.Array, "get_basic_selection")
        return read

    return watch


@pytest.mark.parametrize("kind", STORES)
def test_peek_sclab_reads_no_matrix(tmp_path, kind, no_matrix_reads):
    import sclab.dataset_info as di

    a = read_adata(write(counts(), tmp_path / "raw.h5ad"))
    s = Session(a)
    s.run("QC", {"min_genes": 5, "min_cells": 0, "min_counts": 10})
    a = s.adata
    a.obs["grp"] = pd.Categorical(np.where(np.arange(a.n_obs) % 2, "x", "y"))
    a.obs["n"] = np.arange(a.n_obs)
    a.obsm["X_umap"] = np.zeros((a.n_obs, 2))
    di.write(a, {"description": "test"})
    path = save(a, tmp_path / "saved", kind)
    read = no_matrix_reads()
    got = peek_sclab(path)
    assert read  # the spy saw the uns strings
    assert got["lineage"] == lineage.read(a)
    assert got["dataset_info"] == {"description": "test"}
    assert got["history_hash"] == s.history_hash()
    assert got["shape"] == a.shape
    by_name = {o["name"]: o for o in got["obs"]}
    assert by_name["grp"] == {"name": "grp", "dtype": "category", "n_categories": 2}
    assert by_name["n"]["dtype"] == str(a.obs["n"].dtype)
    assert got["var"] == [str(c) for c in a.var.columns]
    assert got["layers"] == sorted(
        k for k in a.layers if k is not None
    )  # anndata 0.13: X
    assert got["obsm"] == ["X_umap"]


def test_peek_sclab_missing_records(tmp_path):
    counts().write_h5ad(tmp_path / "plain.h5ad")
    got = peek_sclab(tmp_path / "plain.h5ad")
    assert got["lineage"] is got["dataset_info"] is got["history_hash"] is None
    assert got["shape"] == (60, 40)


@pytest.mark.parametrize("kind", ["h5ad", pytest.param("zarr", marks=ZARR)])
def test_lazy_read_without_signing(tmp_path, kind, no_matrix_reads, monkeypatch):
    a = counts()
    path = save(a, tmp_path / "a", kind)

    def no_hash(*args, **kwargs):
        raise AssertionError("the file was hashed")

    monkeypatch.setattr(lineage, "file_signature", no_hash)
    read = no_matrix_reads()  # fails on any X / layers read
    lazy = read_adata(path, lazy=True, sign=False)
    record = lineage.read(lazy)
    assert lineage.validate(record) == []
    assert record["content_signature"] is None
    assert record["content_history"][0]["content_signature"] is None
    (source,) = record["sources"]
    assert source["file_sha256"] is None and source["id"] is None
    assert source["content_signature"] is None and source["file_name"] == path.name
    assert record["id"].startswith("urn:uuid:")
    # the step hook leaves lazy data unsigned (an unknown step: would sign)
    lineage._after_step(lazy, None, {"params": {}}, None, [])
    assert lineage.read(lazy) == record
    assert read and not any(n.startswith(("X", "layers")) for n in read)
    monkeypatch.undo()  # reads allowed again

    record = lineage.refresh(lazy)  # chunked from the store
    cs = lineage.content_signature(a)
    assert record["content_signature"] == cs
    assert record["content_history"] == [
        {**record["content_history"][0], "content_signature": cs}
    ]
    assert record["sources"][0]["content_signature"] == cs
    assert lazy.X is None and lineage.validate(record) == []
    load_x(lazy)
    eager = read_adata(path)
    assert (lazy.layers["counts"] != eager.layers["counts"]).nnz == 0
    assert lineage.read(eager)["content_signature"] == cs


def test_load_x_leaves_an_unsigned_read_unsigned(tmp_path):
    path = write(counts(), tmp_path / "a.h5ad")
    sha = "ab" * 32
    lazy = read_adata(path, lazy=True, sign=False, file_sha256=sha)
    assert lineage.read(lazy)["sources"][0]["file_sha256"] == sha
    load_x(lazy)
    assert lineage.read(lazy)["content_signature"] is None
    eager = read_adata(path, sign=False)  # not lazy: unsigned as well
    assert lineage.read(eager)["content_signature"] is None
    assert lineage.read(eager)["sources"][0]["file_sha256"] is None
    assert (lazy.X != eager.X).nnz == 0
    cs = lineage.content_signature(counts())
    assert lineage.refresh(lazy)["content_signature"] == cs


# ---------------------------------------------------------------- PROV


PROV_RELATIONS = {  # required properties, from the PROV-JSON schema
    "wasGeneratedBy": {"prov:entity"},
    "used": {"prov:entity"},
    "wasDerivedFrom": {"prov:generatedEntity", "prov:usedEntity"},
}


def check_prov(doc):
    """The structure the PROV-JSON submission's schema asks for
    (https://www.w3.org/submissions/prov-json/), and references resolved."""
    assert set(doc) <= {"prefix", "entity", "activity", *PROV_RELATIONS}
    prefixes = {"prov", "xsd", "_", *doc["prefix"]}
    assert all(isinstance(v, str) for v in doc["prefix"].values())

    def value_ok(v):
        if isinstance(v, (str, int, float, bool)):
            return True
        if isinstance(v, dict):
            return set(v) <= {"$", "type", "lang"} and isinstance(v["$"], str)
        return isinstance(v, list) and v and all(value_ok(x) for x in v)

    for kind in ("entity", "activity"):
        for key, attrs in doc.get(kind, {}).items():
            assert key.split(":")[0] in prefixes
            assert all(
                k.split(":")[0] in prefixes and value_ok(v) for k, v in attrs.items()
            )
    for kind, required in PROV_RELATIONS.items():
        for key, rel in doc.get(kind, {}).items():
            assert key.startswith("_:") and required <= set(rel)
            assert all(value_ok(v) for v in rel.values())
            for prop in ("prov:entity", "prov:generatedEntity", "prov:usedEntity"):
                if prop in rel:
                    assert rel[prop] in doc["entity"]
            if "prov:activity" in rel:
                assert rel["prov:activity"] in doc["activity"]


def test_to_prov_structure(tmp_path):
    a, b = two_inputs(tmp_path)
    s = Session(merge_datasets({"A": a, "B": b}))
    s.run("filter_rows", {"mask": s.store_selection(np.arange(s.adata.n_obs) > 3)})
    for x in (a, s.adata, *split_by_input(s.adata).values()):
        doc = lineage.to_prov(x)
        json.dumps(doc)
        check_prov(doc)
    doc = lineage.to_prov(lineage.read(s.adata))
    record = lineage.read(s.adata)
    uid = record["id"].rsplit(":", 1)[1]
    assert (
        f"sclab:merge-{uid}" in doc["activity"]
        and f"sclab:step-{uid}-1" in doc["activity"]
    )
    assert doc["activity"][f"sclab:step-{uid}-1"]["sclab:step"] == 1
    used = {r["prov:entity"] for r in doc["used"].values()}
    parents = {
        f"sclab:ds-{d['id'].rsplit(':', 1)[1]}-{d['content_signature'][4:20]}"
        for d in record["derived_from"]
    }
    assert parents <= used
    files = [k for k in lineage.to_prov(a)["entity"] if k.startswith("sclab:file-")]
    assert files == [f"sclab:file-{lineage.read(a)['sources'][0]['file_sha256']}"]
    with pytest.raises(ValueError, match="No lineage record"):
        lineage.to_prov(counts())


def test_validate_reports_problems():
    assert lineage.validate([]) == ["the record is not a JSON object"]
    record = lineage._new_record(counts(), "load")
    assert lineage.validate(record) == []
    bad = {
        **record,
        "id": "x",
        "activity": {"type": "copy"},
        "derived_from": [
            {"id": None, "content_signature": "cs1:zz", "relation": "child"}
        ],
    }
    problems = lineage.validate(bad)
    assert any(p.startswith("id must") for p in problems)
    assert any("activity.type" in p for p in problems)
    assert any("derived_from[0]: relation" in p for p in problems)
    assert any("derived_from[0]: content_signature" in p for p in problems)
