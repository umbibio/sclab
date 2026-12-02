"""The full barcode-rank (knee) curve of a file read with a barcode cap.

``sclab.io.read_adata(path, max_barcodes=N)`` keeps the totals of all the
barcodes of the file in ``adata.uns["sclab"]["top_barcodes"]``. The QC step's
plot (``barcode_rank`` against ``total_counts``) shows only the loaded cells;
:func:`knee_traces` draws the whole curve behind them and the cut-off.
"""

import numpy as np
import plotly.graph_objects as go
from anndata import AnnData

CURVE_POINTS = 2000  # per spacing (linear and logarithmic in the rank)


def top_barcodes(adata: AnnData | None) -> dict | None:
    """``adata.uns["sclab"]["top_barcodes"]`` if the data was read with a cap."""
    if adata is None:
        return None
    top = adata.uns.get("sclab", {}).get("top_barcodes")
    return top if top is not None and "totals" in top else None


def knee_traces(top: dict, log_x: bool, log_y: bool) -> list[go.Scatter]:
    """The curve of all the barcodes of the file and a vertical line at the cut-off.

    ``log_x`` and ``log_y`` are the plot's log axes (the plot draws log10 of
    the column). Returns the two traces, to be drawn first (below the cells).
    """
    totals = np.asarray(top["totals"], dtype=float)  # descending
    n = len(totals)
    # shortcut: a thinned curve (all ranks of a 2.7 M file would be ~20 MB of
    # JSON), linear and log-spaced so that both ends keep their detail; upgrade
    # to min/max per pixel column if the curve shows steps
    take = np.unique(
        np.concatenate(
            [
                np.linspace(0, n - 1, min(n, CURVE_POINTS)),
                np.geomspace(1, n, min(n, CURVE_POINTS)) - 1,
            ]
        ).astype(np.int64)
    )
    rank, y = take + 1.0, totals[take]
    keep = np.ones(len(rank), dtype=bool)
    if log_y:
        keep &= y > 0
    rank, y = rank[keep], y[keep]
    cut = float(top["max_barcodes"])
    if log_x:
        rank, cut = np.log10(rank), np.log10(cut)
    if log_y:
        y = np.log10(y)
    line = dict(color="rgba(120, 120, 120, 0.6)", width=1.5)
    n_file = int(top["n_barcodes_in_file"])
    curve = go.Scatter(
        x=rank.astype(np.float32),
        y=y.astype(np.float32),
        mode="lines",
        name=f"All {n_file:,} barcodes in the file",
        line=line,
        hoverinfo="skip",
        showlegend=False,
    )
    cutoff = go.Scatter(
        x=[cut, cut],
        y=[float(y.min()), float(y.max())] if len(y) else [0.0, 1.0],
        mode="lines",
        name=f"Cut-off: top {int(top['max_barcodes']):,} barcodes",
        line={**line, "dash": "dash", "color": "rgba(200, 60, 60, 0.8)"},
        hoverinfo="skip",
        showlegend=False,
    )
    return [curve, cutoff]
