"""plotly.js sends typed-array defaults back as dicts; the kernel holds ndarrays."""

import base64
import subprocess
import sys

import numpy as np
import plotly.express as px

from sclab.dataset.plotter._figure import FigureWidget


def _typed(values):
    return dict(
        dtype="f4", bdata=base64.b64encode(values.astype("f4").tobytes()).decode()
    )


def _widget(n=50):
    rng = np.random.default_rng(0)
    x, y, c, s = (rng.random(n).astype("f4") for _ in range(4))
    fig = px.scatter(x=x, y=y, color=c, size=s + 1)
    fig.update_traces(marker_line_width=2)
    return FigureWidget(fig), c, s


def _send(g, delta):
    g._last_trace_edit_id = 1
    g._js2py_traceDeltas = dict(trace_deltas=[delta], trace_edit_id=1)


def test_array_props_survive_trace_deltas():
    g, c, s = _widget()
    trace = g.data[0]
    _send(g, dict(uid=trace.uid, marker=dict(size=_typed(s), color=_typed(c))))

    # the edit finished (it raised before) and the arrays are untouched
    assert g._trace_edit_in_process is False
    assert isinstance(trace._props["marker"]["size"], np.ndarray)
    assert isinstance(trace._props["marker"]["color"], np.ndarray)


def test_other_overlapping_props_are_still_removed():
    g, c, s = _widget()
    trace = g.data[0]
    removed = []
    g.observe(lambda ch: removed.append(ch["new"]), "_py2js_removeTraceProps")
    _send(g, dict(uid=trace.uid, marker=dict(size=_typed(s), line=dict(width=2))))

    assert "line" not in trace._props["marker"]  # a default equal to the set value
    assert isinstance(trace._props["marker"]["size"], np.ndarray)
    assert any(m and m["remove_trace"] == 0 for m in removed)


def test_anndata_version_does_not_warn():
    code = (
        "import warnings;"
        # only anndata's: older plotly/matplotlib raise unrelated numpy/pyparsing ones
        "warnings.filterwarnings('error', message='.*(anndata|__version__).*');"
        "import sclab.scanpy.readwrite;"
        "from sclab.scanpy.logging import _versions_dependencies;"
        "assert dict(_versions_dependencies(['anndata']))"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
