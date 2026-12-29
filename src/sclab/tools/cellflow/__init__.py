"""CellFlow tools for pseudotime, density dynamics, and expression dynamics.

This module re-exports the main public functions for working with pseudotime-based
analyses in single-cell data, including:

- :func:`pseudotime` — compute pseudotime from a low-dimensional embedding.
- :func:`drawn_path` — each cell's position along a path drawn on a 2D plot.
- :func:`path_is_closed` — whether a drawn path is closed (periodic).
- :func:`principal_curve_order` — a periodic order of cells in any number of dims.
- :func:`fit_loop` — that order and its closed curve (a :class:`LoopFit`).
- :func:`fit_path` — an open order and its curve (a :class:`PathFit`).
- :func:`path_signal` — a representation along the drawn path, and its fit.
- :func:`pseudotime_curve` — the curve :func:`pseudotime` fitted.
- :func:`estimate_start` — where a periodic pseudotime starts: the total counts drop.
- :func:`apply_start` — set a periodic pseudotime's start and direction.
- :func:`density_dynamics` — detect density peaks/valleys along pseudotime.
- :func:`real_time` — convert pseudotime to real time via density normalization.
- :func:`expression_dynamics` — compute per-cell gene turnover from expression.
- :func:`periodic_genes` — detect periodic genes (cosinor or periodogram); its
  errors :class:`NotPeriodicError`, :class:`TooFewCellsPerBinError` and
  :class:`TooFewBinsError` (``ValueError`` subclasses with a stable ``code``);
  a layer that is not raw counts raises
  :class:`~sclab.utils.NotRawCountsError` (also exported here).
- :func:`gene_peaks` — genes with a single expression peak along pseudotime.
- :func:`piecewise_rescale` — rescale pseudotime to real time using known phase
  durations.
"""

from ...utils import NotRawCountsError
from . import utils
from ._density_dynamics import density_dynamics, real_time
from ._drawn_path import (
    LoopFit,
    PathFit,
    drawn_path,
    fit_loop,
    fit_path,
    path_is_closed,
    path_signal,
    principal_curve_order,
)
from ._expression_dynamics import expression_dynamics
from ._gene_peaks import gene_peaks
from ._pseudotime._pseudotime import (
    apply_start,
    estimate_start,
    pseudotime,
    pseudotime_curve,
)
from ._pseudotime._timeseries import piecewise_rescale
from .utils.periodic_genes import (
    NotPeriodicError,
    TooFewBinsError,
    TooFewCellsPerBinError,
    periodic_genes,
)

__all__ = [
    "apply_start",
    "estimate_start",
    "expression_dynamics",
    "density_dynamics",
    "drawn_path",
    "fit_loop",
    "fit_path",
    "gene_peaks",
    "LoopFit",
    "NotPeriodicError",
    "NotRawCountsError",
    "path_is_closed",
    "path_signal",
    "PathFit",
    "periodic_genes",
    "principal_curve_order",
    "piecewise_rescale",
    "pseudotime",
    "pseudotime_curve",
    "TooFewBinsError",
    "TooFewCellsPerBinError",
    "utils",
    "real_time",
    "utils",
]
