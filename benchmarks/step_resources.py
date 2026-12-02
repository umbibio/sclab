"""Peak memory and time of sclab's steps, to fit :func:`sclab.estimate`.

Natively (Linux), single-threaded, each size in a fresh process; the
results go to a JSON-lines file (not committed):

    PYTHONPATH=src python benchmarks/step_resources.py measure OUT.jsonl [SIZE ...]
    PYTHONPATH=src python benchmarks/step_resources.py fit OUT.jsonl
    PYTHONPATH=src python benchmarks/step_resources.py check OUT.jsonl

``SIZE`` is ``CELLS:GENES:VALUES_PER_CELL`` (default: :data:`SIZES`).
``fit`` rewrites ``src/sclab/_estimate_coef.py`` (non-negative least squares
on the forms of :data:`sclab._estimate.FORMS`); ``check`` prints measured vs
predicted. ``BACKEND=native`` (default) or ``auto`` (scanpy if installed)
for the steps that have both; ``STEPS=qc,pca,...`` measures only these labels
(see :data:`STEPS`). The :data:`VARIANTS` are measured only when named, in a
run of their own: ``STEPS=preprocess_subset_hvg`` runs it instead of
Preprocess.

Under Pyodide (no subprocesses, no RSS): write this file to the file system,
then ``import step_resources; step_resources.run([(5000, 20000, 2000)])``:
one JSON line per step, ``peak_bytes`` being the growth of the wasm memory
during the step. The memory never shrinks, so a step reusing memory freed by
an earlier one shows less than its peak: for exact numbers run one step per
fresh Pyodide (``steps=[...]`` measures only those labels; the steps they
need still run). Save the lines to a file and ``check`` it natively: its
ratio column (native prediction / wasm measured) gives the inverse of the
wasm factors of :data:`sclab._estimate.PLATFORMS`.

Each step's peak is the process' peak RSS above its RSS before the step, after
``gc.collect()`` and ``malloc_trim(0)``; on Linux reset by
``/proc/self/clear_refs`` and read from ``VmHWM`` (else sampled every 10 ms).
"""

import os

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

import gc  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy import sparse  # noqa: E402

SIZES = [(5000, 20000, 2000), (20000, 20000, 2000), (50000, 20000, 2000),
         (20000, 20000, 1000), (20000, 10000, 2000), (40000, 10000, 400)]  # fmt: skip
IS_WASM = sys.platform == "emscripten"
# run also when not measured: the steps after them need their results
PREREQUISITES = ("qc", "preprocess", "pca", "neighbors", "umap", "cluster")
# measured only when named in ``steps``: then run instead of their step's
# prerequisite
VARIANTS = ("preprocess_subset_hvg",)

DE = "Differential Expression"
# (label, step, params, the backend param applies, run only up to N cells)
STEPS = [
    ("qc", "QC", {}, True, None),
    ("preprocess", "Preprocess", {}, True, None),
    ("preprocess_subset_hvg", "Preprocess", {"subset_hvg": True, "n_top_genes": "2000"}, True, None),
    ("pca", "PCA", {}, True, None),
    ("neighbors", "Neighbors", {"group_by_batch": False, "use_rep": "X_pca"}, True, None),
    ("neighbors_bbknn", "Neighbors", {"group_by_batch": True, "use_rep": "X_pca"}, True, None),
    ("umap", "UMAP", {}, True, None),
    ("cluster", "Cluster", {}, True, None),
    ("integration_cca", "Integration", {"flavor": "cca", "use_rep": None, "group_by": "pair"}, False, None),
    *[
        (f"integration_{f}", "Integration", {"flavor": f, "use_rep": "X_pca", "group_by": "batch"}, False, None)
        for f in ("harmony", "rpca", "cca_anchors")
    ],
    *[
        (f"integration_{f}", "Integration", {"flavor": f, "use_rep": None, "group_by": "batch"}, False, None)
        for f in ("mcca", "procrustes")
    ],
    ("doublet_detection_scrublet", "Doublet Detection", {"flavor": "scrublet"}, False, None),
    *[
        (f"differential_expression_{m}", DE, {"method": m, "groupby": "celltype"}, True, n)
        for m, n in (("wilcoxon", None), ("t-test", None), ("logreg", 20000))
    ],
    *[  # more contrasts: each leiden cluster vs the rest
        (f"differential_expression_{m}", DE, {"method": m, "groupby": "leiden"}, True, None)
        for m in ("wilcoxon", "t-test")
    ],
    *[
        (f"differential_expression_{m}", DE, {"method": m, "groupby": "celltype", "sample_key": "batch"}, False, None)
        for m in ("pseudobulk_limma", "pseudobulk_edger", "pseudobulk_deseq2")
    ],
    # 2 groups crossed with 6 samples (a paired design), as the web app's runs
    ("differential_expression_pseudobulk_deseq2", DE, {"method": "pseudobulk_deseq2", "groupby": "group", "sample_key": "sample"}, False, None),
]  # fmt: skip


def make_counts(n_obs, n_vars=20000, per_cell=2000, n_batches=3, n_types=8, seed=0):
    """Synthetic raw counts: ``per_cell`` genes per cell (float32 CSR), cell
    types and batches changing the genes' rates; obs "celltype", "batch",
    "pair" (2 batches) and, random, "group" (2) and "sample" (6)."""
    import anndata
    import pandas as pd

    rng = np.random.default_rng(seed)
    base = np.log(rng.gamma(0.3, 1.0, n_vars) + 1e-6)
    types = rng.integers(n_types, size=n_obs)
    batches = rng.integers(n_batches, size=n_obs)
    logp = {
        (t, b): base + rng.normal(0, 1, n_vars) + rng.normal(0, 0.3, n_vars)
        for t in range(n_types)
        for b in range(n_batches)
    }
    indices = np.empty((n_obs, per_cell), np.int32)
    data = np.empty((n_obs, per_cell), np.float32)
    for i in range(0, n_obs, 500):  # Gumbel top-k: genes drawn without replacement
        rows = slice(i, min(i + 500, n_obs))
        keys = np.stack([logp[t, b] for t, b in zip(types[rows], batches[rows])])
        keys += rng.gumbel(size=keys.shape)
        top = np.argpartition(-keys, per_cell, axis=1)[:, :per_cell]
        top.sort(axis=1)
        indices[rows] = top
        rate = np.exp(np.take_along_axis(keys, top, axis=1) - 3)
        data[rows] = 1 + rng.poisson(np.minimum(rate, 50))
    indptr = np.arange(0, n_obs * per_cell + 1, per_cell, dtype=np.int64)
    X = sparse.csr_matrix((data.ravel(), indices.ravel(), indptr), (n_obs, n_vars))
    obs = pd.DataFrame(
        {
            "celltype": pd.Categorical([f"t{t}" for t in types]),
            "batch": pd.Categorical([f"b{b}" for b in batches]),
            "pair": pd.Categorical([f"p{b % 2}" for b in batches]),
            "group": pd.Categorical([f"g{g}" for g in rng.integers(2, size=n_obs)]),
            "sample": pd.Categorical([f"s{s}" for s in rng.integers(6, size=n_obs)]),
        },
        index=[f"c{i}" for i in range(n_obs)],
    )
    return anndata.AnnData(
        X, obs=obs, var=pd.DataFrame(index=[f"g{j}" for j in range(n_vars)])
    )


class PeakMemory:
    """``with PeakMemory() as m: ...`` then ``m.peak``: bytes above the start."""

    def __enter__(self):
        gc.collect()
        _trim()
        self.start = _memory()
        self._hwm = _reset_hwm()
        self._max, self._stop = self.start, threading.Event()
        if not self._hwm and not IS_WASM:
            self._thread = threading.Thread(target=self._sample, daemon=True)
            self._thread.start()
        return self

    def _sample(self):
        while not self._stop.wait(0.01):
            self._max = max(self._max, _memory())

    def __exit__(self, *exc):
        self._stop.set()
        end = _memory()
        if self._hwm:
            end = max(end, _status("VmHWM"))
        elif not IS_WASM:
            self._thread.join()
        self.peak = max(self._max, end) - self.start


def _memory() -> int:
    if IS_WASM:
        import pyodide_js

        return pyodide_js._module.HEAPU8.length  # grows only
    if Path("/proc/self/statm").exists():
        return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf(
            "SC_PAGE_SIZE"
        )
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def _status(field: str) -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(field + ":"):
            return int(line.split()[1]) * 1024
    raise KeyError(field)


def _reset_hwm() -> bool:
    try:  # Linux: VmHWM (peak RSS) := current RSS
        Path("/proc/self/clear_refs").write_text("5")
        return True
    except OSError:
        return False


def _trim():
    if sys.platform.startswith("linux"):
        import ctypes

        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except OSError:
            pass


def run(sizes, steps=None, backend=None, out=None):
    """Measure each of :data:`STEPS` (``steps``: these labels only) on each
    size ``(cells, genes, values per cell)``, printing a JSON line per step
    (and writing it to ``out``, a file). Returns the rows."""
    import sclab.tools.cluster._leiden as leiden
    from sclab import _estimate
    from sclab.session import Session

    leiden._spawn_executor = lambda: None  # leiden inline, as under Pyodide
    backend = backend or os.environ.get("BACKEND", "native")
    named = set(steps or ())
    replaced = {st for label, st, *_ in STEPS if label in named and label in VARIANTS}
    rows = []
    for n_obs, n_vars, per_cell in sizes:
        t0 = time.perf_counter()
        session = Session(make_counts(n_obs, n_vars, per_cell))
        print(
            f"# {n_obs}x{n_vars}x{per_cell}: data in {time.perf_counter() - t0:.0f} s",
            file=sys.stderr,
        )
        for label, step, params, has_backend, max_obs in STEPS:
            if max_obs is not None and session.adata.n_obs > max_obs:
                continue
            measure = label in named if steps else label not in VARIANTS
            if not measure and (label not in PREREQUISITES or step in replaced):
                continue
            st = session._step(step)
            session.panel_state(step, params)  # as a UI before Run (workflow defaults)
            extra = {"backend": backend} if has_backend else {}
            resolved = st.resolved_params({**st._control_params(), **extra})
            key, q, read = _estimate._model(st.name, resolved, session.adata)
            with PeakMemory() as mem:
                t0, c0 = time.perf_counter(), time.process_time()
                st.run(**extra)
                seconds, cpu = time.perf_counter() - t0, time.process_time() - c0
            status = next(  # Doublet Detection adds a Combine entry after its own
                e["status"] for e in reversed(session.history()) if e["step"] == step
            )
            if not measure:
                continue
            row = dict(
                label=label, key=key, size=[n_obs, n_vars, per_cell], backend=backend,
                status=status, peak_bytes=mem.peak, seconds=seconds, cpu_seconds=cpu,
                read=read, q=q, wasm=IS_WASM,
            )  # fmt: skip
            rows.append(row)
            line = json.dumps(row)
            print(line, flush=True)
            if out:
                with open(out, "a") as f:
                    f.write(line + "\n")
    return rows


def load(path) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line]
    return [r for r in rows if r["status"] == "success" and r["key"]]


def fit(path, write=True) -> dict:
    """Fit :data:`sclab._estimate.FORMS` on the rows of ``path`` (the native
    ones); rewrite ``src/sclab/_estimate_coef.py``. Returns the coefficients."""
    from scipy.optimize import nnls

    from sclab._estimate import FORMS

    rows = [r for r in load(path) if not r["wasm"]]
    coef = {}
    for key, forms in FORMS.items():
        sel = [r for r in rows if r["key"] == key]
        if not sel:
            continue
        fitted = []
        for form, target in zip(forms, ("peak_bytes", "cpu_seconds")):
            A = np.array([[r["q"][f] for f in form] for r in sel], float)
            y = np.array([max(r[target], 0) for r in sel], float)
            # relative errors (rows scaled by 1/y): small and large runs alike
            w = 1 / np.maximum(y, y.max() * 1e-3)
            scale = np.abs(A).max(axis=0)
            scale[scale == 0] = 1
            x, _ = nnls(A / scale * w[:, None], y * w)
            fitted.append({f: float(f"{c:.4g}") for f, c in zip(form, x / scale) if c})
        coef[key] = tuple(fitted)
    if write:
        target = Path(__file__).parents[1] / "src" / "sclab" / "_estimate_coef.py"
        lines = [
            '"""Coefficients of sclab._estimate\'s models: bytes and seconds per quantity.',
            "",
            "Written by benchmarks/step_resources.py fit (native, single-threaded).",
            '"""',
            "",
            "# fmt: off",
            "COEF: dict[str, tuple[dict[str, float], dict[str, float]]] = {",
            *[f"    {k!r}: ({m!r}, {s!r})," for k, (m, s) in coef.items()],
            "}",
            "",
        ]
        target.write_text("\n".join(lines))
    return coef


def check(path):
    """Measured vs predicted (current coefficients), one line per row."""
    from sclab._estimate import COEF

    print(
        f"{'step':34} {'size':>18} {'MB':>7} {'pred':>7} {'ratio':>5} {'s':>7} {'pred':>7}"
    )
    for r in load(path):
        mem, sec = COEF.get(r["key"], ({}, {}))
        pm = sum(c * r["q"][f] for f, c in mem.items())
        ps = sum(c * r["q"][f] for f, c in sec.items())
        size = "x".join(str(v) for v in r["size"])
        print(
            f"{r['key']:34} {size:>18} {r['peak_bytes'] / 1e6:7.0f} {pm / 1e6:7.0f} "
            f"{pm / max(r['peak_bytes'], 1):5.2f} {r['cpu_seconds']:7.1f} {ps:7.1f}"
        )


def _size(text: str) -> tuple[int, int, int]:
    return tuple(int(v) for v in text.split(":"))


if __name__ == "__main__":
    command, path, *rest = sys.argv[1:]
    if command == "measure":  # a fresh process per size
        for size in [_size(s) for s in rest] or SIZES:
            arg = ":".join(map(str, size))
            subprocess.run([sys.executable, __file__, "one", path, arg], check=False)
    elif command == "one":
        only = os.environ.get("STEPS")
        run([_size(rest[0])], steps=only.split(",") if only else None, out=path)
    elif command == "fit":
        for key, (mem, sec) in fit(path).items():
            print(key, mem, sec)
    elif command == "check":
        check(path)
    else:
        sys.exit(__doc__)
