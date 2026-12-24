# Dataset Lineage

sclab keeps a small lineage record in each dataset: which raw file it was
read from, which datasets it was merged from or split out of, and how its
content changed. The record is a JSON string in
`adata.uns["sclab"]["lineage"]`, so it is saved with the `.h5ad` or `.zarr`
and read back with it.

```python
import sclab
from sclab import lineage

adata = sclab.io.read_adata("pbmc.h5")
lineage.read(adata)
```

```json
{"schema": "sclab.lineage/1",
 "id": "urn:uuid:6f1c…",
 "content_signature": "cs1:9b2e…",
 "signature_layer": "counts",
 "created": "2026-12-24T10:15:42Z",
 "sources": [{"id": "urn:sha256:a3f0…", "file_sha256": "a3f0…",
              "file_name": "pbmc.h5", "size": 52428800,
              "content_signature": "cs1:9b2e…", "role": "raw"}],
 "derived_from": [],
 "content_history": [{"content_signature": "cs1:9b2e…",
                      "history_hash": "…", "step": null}],
 "activity": {"type": "load", "sclab_version": "0.5.0"}}
```

## Ids

The `id` names the dataset, not its content. It stays the same while you
filter cells, subsample or normalize. A new id is made only when:

- a file without a record is read (`sclab.io.read_adata`): activity `"load"`,
  with the file in `sources`;
- you call `lineage.save_as(adata, name=None)`: activity `"save_as"`, with a
  `derived_from` entry (relation `"processed"`) to the previous id;
- datasets are merged (`sclab.preprocess.merge_datasets`): activity
  `"merge"`;
- a merged dataset is split (`sclab.preprocess.split_by_input`): activity
  `"split"`.

Reading a file that already has a record keeps its id: that is the same
dataset opened again. Saving (`write_h5ad`, `write_zarr`,
`sclab.io.write_web_zarr`) keeps it too.

## Content signatures

`lineage.content_signature(adata)` is a sha256 of the number of cells and
genes, the sorted cell and gene names, and the total of the counts (the
`"counts"` layer, else X). It does not change when cells or genes are
reordered or the data is saved and read again. It changes when cells, genes
or counts change. The same values in X or in a counts layer give the same
signature.

The total is exact: the integer sum when every value is a whole number,
otherwise `math.fsum` of the values. On 77 million non-zero values it takes
under half a second for counts and about 3 s for non-integer values.

After a step that changes the cells or genes, or writes the counts layer,
sclab computes the signature again. If it changed, an entry is added to
`content_history` with the step's index in the step history. After changes
made outside sclab's steps, call `lineage.refresh(adata)`.

## Raw files

A source is matched by its content (`file_sha256`), not its name. When you
read a file, sclab hashes it. A caller that has the hash already can pass
it:

```python
adata = sclab.io.read_adata(path, file_sha256=sha, file_name="pbmc.h5")
lineage.file_signature(path)  # {"file_sha256", "size", "file_name"}
```

A folder (a 10x mtx folder, a `.zarr`) is hashed by its manifest: one
`"<sha256>  <relative path>"` line per file. A `.zarr` read from a URL has no
hash unless you pass one.

## Merge and split

`merge_datasets` records one `derived_from` entry per input (relation
`"merge_input"`). Each holds the input's id and signature, its name, and
`cells`: the label column, the input's value in it, the suffix the merge
added to its cell names (`{"suffix": "-A"}`), and `barcode_set`, a hash of
the input's original cell names.

`split_by_input` undoes the merge:

```python
parts = sclab.preprocess.split_by_input(merged)  # {"A": AnnData, "B": AnnData}
```

Each part holds one input's cells with their original names, as processed
since the merge. It gets a new id with a `"split_of"` entry to the merged
dataset. When the part still has every cell of the input, it also gets a
`"processed"` entry to the input's own id, with the steps run since the
merge.

## Reading records without the data

`sclab.io.peek_sclab(path)` reads the lineage record, the dataset info, the
history hash, the shape, the obs columns, the var columns, and the layer and
obsm keys of an `.h5ad` or `.zarr` without reading the matrix. It works in
Pyodide and on `.zarr` URLs.

## W3C PROV

`lineage.to_prov(adata)` returns the record as a
[W3C PROV-JSON](https://www.w3.org/submissions/prov-json/) document.
Dataset states and source files are entities. Load, merge, split, save as
and the content changes are activities. `used`, `wasGeneratedBy` and
`wasDerivedFrom` connect them. Two related records name the same dataset
state alike, so their documents can be combined.

!!! note "Open: namespace URI"
    The `sclab:` prefix currently maps to
    `https://sclab.readthedocs.io/ns/lineage#`, which may change if the docs
    move. A permanent identifier (e.g. `https://w3id.org/sclab/lineage#`,
    registered through a pull request to the w3id.org repository) is under
    consideration before the format is published.

`lineage.validate(record)` lists what does not follow the schema (`[]`:
valid).
