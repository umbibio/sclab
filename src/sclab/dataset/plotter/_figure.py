"""A ``go.FigureWidget`` that survives plotly.js' typed-array defaults."""

import numpy as np
import plotly.graph_objects as go


def _without_arrays(input_data, delta_data):
    """Copy of ``delta_data`` without the keys whose ``input_data`` value is an array."""
    if isinstance(input_data, dict) and isinstance(delta_data, dict):
        return {
            key: _without_arrays(input_data.get(key), value)
            for key, value in delta_data.items()
            if not isinstance(input_data.get(key), np.ndarray)
        }
    if isinstance(input_data, list) and isinstance(delta_data, list):
        return [
            _without_arrays(inp, delta) for inp, delta in zip(input_data, delta_data)
        ] + delta_data[len(input_data) :]
    return delta_data


class FigureWidget(go.FigureWidget):
    """``go.FigureWidget`` that tolerates numpy arrays in the trace defaults sync.

    After each edit plotly.js sends the trace defaults back and
    ``BaseFigureWidget._remove_overlapping_props`` recurses into any dict of them.
    Typed arrays (marker.size, marker.color, ...) come back as the dict
    ``{dtype, bdata}`` while the kernel holds an ``np.ndarray``, and plotly then
    evaluates ``not ndarray`` ("truth value of an array ... is ambiguous"), leaving
    the edit unfinished. Known upstream, still on plotly.py main: plotly/plotly.py#4160.

    Arrays are skipped (nothing to remove: they were never a default).
    """

    @staticmethod
    def _remove_overlapping_props(input_data, delta_data, prop_path=()):
        return go.FigureWidget._remove_overlapping_props(
            input_data, _without_arrays(input_data, delta_data), prop_path
        )
