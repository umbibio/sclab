"""Read-only zarr v3 store over HTTP(S) for Pyodide.

Ported from sclab's own data-path spike (branch ``worktree-agent-adbe36657cf8ab1cd``,
``spikes/web-s3/fetchstore.py``, commit b545f65, GPL-3.0-or-later), which measured
it reading AnnData Zarr stores from a public S3-compatible bucket in Pyodide.

Reads are GET + ``Range`` through ``pyodide.http.pyfetch``; listing uses S3
ListObjectsV2 on a path-style URL (``https://host/bucket/prefix``). A store
written with consolidated metadata (as :func:`sclab._io.write_web_zarr` and
``anndata.write_zarr`` do) opens with one GET and needs no listing, so any
static HTTP server with Range support serves it.

zarr's synchronous API (used by anndata) runs this async store through JSPI
(WebAssembly JavaScript Promise Integration, ``pyodide.ffi.run_sync``); without
JSPI only ``zarr.api.asynchronous`` works. fsspec's HTTP filesystem does not
work in Pyodide, hence this store.
"""

import asyncio
import xml.etree.ElementTree as ET
from collections.abc import AsyncIterator
from urllib.parse import quote, urlsplit

from pyodide.http import pyfetch
from zarr.abc.store import (
    ByteRequest,
    OffsetByteRequest,
    RangeByteRequest,
    Store,
    SuffixByteRequest,
)
from zarr.core.buffer import Buffer, BufferPrototype

_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"


async def list_objects(bucket_url: str, prefix: str = "", delimiter: str | None = None):
    """Anonymous S3 ListObjectsV2: ``([(key, size)], [common prefixes])``."""
    keys, prefixes, token = [], [], None
    while True:
        q = f"?list-type=2&prefix={quote(prefix, safe='')}"
        q += f"&delimiter={quote(delimiter, safe='')}" if delimiter else ""
        q += f"&continuation-token={quote(token, safe='')}" if token else ""
        r = await pyfetch(bucket_url.rstrip("/") + "/" + q)
        if not r.ok:
            raise OSError(f"ListObjectsV2 {r.status}: {await r.string()}")
        root = ET.fromstring(await r.string())
        keys += [
            (c.findtext(f"{_NS}Key"), int(c.findtext(f"{_NS}Size")))
            for c in root.iter(f"{_NS}Contents")
        ]
        prefixes += [
            c.findtext(f"{_NS}Prefix") for c in root.iter(f"{_NS}CommonPrefixes")
        ]
        if root.findtext(f"{_NS}IsTruncated") != "true":
            return keys, prefixes
        token = root.findtext(f"{_NS}NextContinuationToken")


def _range_header(byte_range: ByteRequest | None) -> dict:
    match byte_range:
        case None:
            return {}
        case RangeByteRequest(start, end):
            return {"Range": f"bytes={start}-{end - 1}"}
        case OffsetByteRequest(offset):
            return {"Range": f"bytes={offset}-"}
        case SuffixByteRequest(suffix):
            return {"Range": f"bytes=-{suffix}"}
    raise TypeError(byte_range)


class FetchStore(Store):
    """A read-only zarr store at ``url`` (a zarr folder over HTTP(S), any name)."""

    supports_writes = False
    supports_deletes = False
    supports_listing = True
    supports_partial_writes = False

    def __init__(self, url: str):
        super().__init__(read_only=True)
        self.url = url.rstrip("/")
        parts = urlsplit(self.url)  # path-style: /bucket/prefix
        bucket, _, self._prefix = parts.path.lstrip("/").partition("/")
        self._bucket_url = f"{parts.scheme}://{parts.netloc}/{bucket}"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, FetchStore) and other.url == self.url

    async def get(
        self,
        key: str,
        prototype: BufferPrototype,
        byte_range: ByteRequest | None = None,
    ) -> Buffer | None:
        r = await pyfetch(f"{self.url}/{key}", headers=_range_header(byte_range))
        if r.status in (403, 404):  # anonymous S3 answers 403 for missing keys
            return None
        if not r.ok:
            raise OSError(f"GET {self.url}/{key}: HTTP {r.status}")
        return prototype.buffer.from_bytes(await r.bytes())

    async def get_partial_values(self, prototype, key_ranges):
        return await asyncio.gather(
            *(self.get(k, prototype, br) for k, br in key_ranges)
        )

    async def exists(self, key: str) -> bool:
        return (await pyfetch(f"{self.url}/{key}", method="HEAD")).ok

    async def set(self, key, value):
        raise NotImplementedError("read-only store")

    async def delete(self, key):
        raise NotImplementedError("read-only store")

    async def list(self) -> AsyncIterator[str]:
        async for k in self.list_prefix(""):
            yield k

    async def list_prefix(self, prefix: str) -> AsyncIterator[str]:
        keys, _ = await list_objects(self._bucket_url, f"{self._prefix}/{prefix}")
        for k, _size in keys:
            yield k.removeprefix(f"{self._prefix}/")

    async def list_dir(self, prefix: str) -> AsyncIterator[str]:
        p = f"{self._prefix}/{prefix.rstrip('/')}/" if prefix else f"{self._prefix}/"
        keys, dirs = await list_objects(self._bucket_url, p, delimiter="/")
        for k, _size in keys:
            yield k.removeprefix(p)
        for d in dirs:
            yield d.removeprefix(p).rstrip("/")
