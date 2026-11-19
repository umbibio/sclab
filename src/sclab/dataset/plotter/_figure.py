"""A ``go.FigureWidget`` that survives plotly.js' typed-array defaults."""

import numpy as np
import plotly.graph_objects as go
from traitlets import observe


class SharedArray(np.ndarray):
    """An array that ``copy.deepcopy`` shares while it is read-only.

    plotly deep-copies a trace's props when it adds or removes traces, and the
    deep copy of an object array copies every element: for the cell ids in
    customdata that was most of a redraw at 200k cells. plotly makes the arrays
    it keeps read-only, so they can be shared. Use ``values.view(SharedArray)``.
    """

    def __deepcopy__(self, memo):
        return super().__deepcopy__(memo) if self.flags.writeable else self


def _is_array(value) -> bool:
    """An array, or plotly.js' typed array: ``{dtype, bdata}`` (plotly.js 3) or
    ``{dtype, shape, value}`` (the widget's binary buffers)."""
    if isinstance(value, dict):
        return "dtype" in value and ("bdata" in value or "value" in value)
    return isinstance(value, np.ndarray)


def _without_arrays(input_data, delta_data):
    """Copy of ``delta_data`` without arrays, and without the keys whose
    ``input_data`` value is an array."""
    if isinstance(delta_data, dict):
        if not isinstance(input_data, dict):
            input_data = {}
        return {
            key: _without_arrays(input_data.get(key), value)
            for key, value in delta_data.items()
            if not (_is_array(input_data.get(key)) or _is_array(value))
        }
    if isinstance(input_data, list) and isinstance(delta_data, list):
        return [
            _without_arrays(inp, delta) for inp, delta in zip(input_data, delta_data)
        ] + delta_data[len(input_data) :]
    return delta_data


class FigureWidget(go.FigureWidget):
    """``go.FigureWidget`` that ignores the arrays in plotly.js' trace defaults.

    After each edit plotly.js sends each trace's defaults back ("trace deltas"),
    including every array it holds (x, y, marker.size, marker.color,
    customdata...) again: plotly.js compares them with the kernel's arrays by
    value and they never match. The kernel already holds these arrays, so they
    are dropped before plotly merges the deltas into the traces' defaults: at
    1M cells, tens of MB kept per redraw. Only arrays are dropped; nothing reads
    them back (selections arrive as restyles, clicks as point callbacks).

    They also broke the edit: ``BaseFigureWidget._remove_overlapping_props``
    recursed into the array's ``{dtype, bdata}`` dict while the kernel held an
    ``np.ndarray``, and plotly then evaluated ``not ndarray`` ("truth value of
    an array ... is ambiguous"). Known upstream, still on plotly.py main:
    plotly/plotly.py#4160.
    """

    @observe("_js2py_traceDeltas")
    def _handler_js2py_traceDeltas(self, change):
        msg = change["new"]
        if msg:
            props = {trace.uid: trace._props for trace in self.data}
            deltas = [
                _without_arrays(props.get(delta.get("uid")), delta)
                for delta in msg["trace_deltas"]
            ]
            change = {**change, "new": {**msg, "trace_deltas": deltas}}
        super()._handler_js2py_traceDeltas(change)

    @staticmethod
    def _remove_overlapping_props(input_data, delta_data, prop_path=()):
        return go.FigureWidget._remove_overlapping_props(
            input_data, _without_arrays(input_data, delta_data), prop_path
        )
