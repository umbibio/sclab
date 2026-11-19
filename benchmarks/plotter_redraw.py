"""Plot redraw cost and the JS->kernel trace-delta echo, at N cells (default 200k).

    PYTHONPATH=src python benchmarks/plotter_redraw.py [n_cells] [--profile CASE]

Each case changes one control back and forth and reports the plotter's CPU
seconds for it (best of ``REPEATS``, env var; CPU, not wall time, as the
machine may be busy). ``--profile "2D color gene"`` profiles one case (``SORT``
env var: pstats order). The echo is simulated: plotly.js answers every Python
edit with the traces' "defaults", its arrays included as ``{dtype, bdata}``;
"echo kept MB" is how many array bytes the kernel then holds in the traces'
defaults, "echo s" the CPU seconds it spends on one echo.
"""

import base64
import cProfile
import os
import pstats
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "tests" / "sclab"))
from test_utils import simple_loop_adata  # noqa: E402

from sclab import SCLabDashboard  # noqa: E402

REPEATS = int(os.environ.get("REPEATS", 5))


def _typed(values) -> dict:
    values = np.ascontiguousarray(values)
    return dict(dtype=values.dtype.str[1:], bdata=base64.b64encode(values).decode())


def echo(g) -> tuple[int, float]:
    """Send what plotly.js sends after an edit: the traces' arrays, typed.

    Returns the array bytes the kernel then keeps in the traces' defaults, and
    the seconds it took to handle the message."""
    deltas = []
    for trace in g.data:
        delta = {"uid": trace.uid}
        for key in ("x", "y", "z", "customdata"):
            value = trace._props.get(key)
            if isinstance(value, np.ndarray) and value.dtype.kind in "iuf":
                delta[key] = _typed(value)
        marker = {
            k: _typed(v)
            for k, v in trace._props.get("marker", {}).items()
            if isinstance(v, np.ndarray)
        }
        if marker:
            delta["marker"] = marker
        deltas.append(delta)
    g._last_trace_edit_id += 1
    msg = dict(trace_deltas=deltas, trace_edit_id=g._last_trace_edit_id)
    t0 = time.process_time()
    g._js2py_traceDeltas = msg
    seconds = time.process_time() - t0
    return sum(_kept(t._prop_defaults) for t in g.data), seconds


def _kept(value) -> int:
    if isinstance(value, dict):
        if "bdata" in value:
            return len(value["bdata"]) * 3 // 4
        return sum(_kept(v) for v in value.values())
    if isinstance(value, np.ndarray):
        return value.nbytes
    return 0


def gene_plot(dash, gene):
    adata, meta = dash.dataset.adata, dash.dataset.metadata
    values = np.asarray(adata[:, gene].X.sum(axis=1)).ravel()
    metadata = meta.join(pd.DataFrame({gene: values}, index=adata.obs_names))
    dash.broker.publish(
        "dplt_plot_figure_request",
        metadata=metadata,
        colorby=gene,
        color_continuous_scale="Viridis",
    )


def cases(dash):
    """name: (value, start value, how to set it)"""
    c = dash.plotter.controls
    genes = list(dash.dataset.adata.var_names[:2])

    def setter(widget):
        return lambda v: setattr(widget, "value", v)

    return {
        "color obs categorical": ("quadrant", None, setter(c.color)),
        "color obs numeric": ("time", "poisson", setter(c.color)),
        "color gene": (*genes, lambda v: gene_plot(dash, v)),
        "marker size": (1.5, 1.0, setter(c.marker_size)),
        "size by": ("poisson", None, setter(c.sizeby)),
        "marker opacity": (0.7, 1.0, setter(c.marker_opacity)),
    }


def run(n_cells: int, profile: str | None = None):
    dash = SCLabDashboard(simple_loop_adata(n_obs=n_cells, n_vars=20))
    dash.broker.coalescing = False
    p, c = dash.plotter, dash.plotter.controls
    rows = []
    for ndims, key in (("2D", "Y_array2"), ("3D", "Y_array4")):
        c.data_key.value = key
        c.n_dimensions.value = ndims
        for name, (a, b, apply) in cases(dash).items():
            c.color.value = None
            apply(b)  # start state
            echo(p.g)
            best, kept, echo_s = np.inf, 0, 0.0
            for i in range(REPEATS):
                value = a if i % 2 == 0 else b
                if profile == f"{ndims} {name}" and i == REPEATS - 1:
                    prof = cProfile.Profile()
                    prof.runcall(apply, value)
                    order = os.environ.get("SORT", "cumulative")
                    pstats.Stats(prof).sort_stats(order).print_stats(40)
                    continue
                t0 = time.process_time()
                apply(value)
                best = min(best, time.process_time() - t0)
                kept, echo_s = echo(p.g)
            rows.append((f"{ndims} {name}", best, kept, echo_s))
    assert not dash.broker.exceptions_log, dash.broker.exceptions_log
    print(f"{n_cells:,} cells; redraw: best of {REPEATS}")
    print(f"{'case':<28}{'redraw s':>10}{'echo s':>9}{'echo kept MB':>14}")
    for name, best, kept, echo_s in rows:
        print(f"{name:<28}{best:>10.3f}{echo_s:>9.3f}{kept / 1e6:>14.2f}")


if __name__ == "__main__":
    args = sys.argv[1:]
    profile = None
    if "--profile" in args:
        i = args.index("--profile")
        profile = args[i + 1]
        del args[i : i + 2]
    run(int(args[0]) if args else 200_000, profile)
