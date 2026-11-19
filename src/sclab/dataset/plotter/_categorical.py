"""Plots with categorical metadata on an axis: violins and stacked bars.

Like :func:`~sclab.dataset.plotter._backends.make_frame`, :func:`category_frame`
computes what to draw (a dict); :func:`category_figure` draws it with plotly
and :func:`render_category_png` with matplotlib (pinned-view thumbnails, PNGs).

- category x number (either order): a violin per category; a categorical color
  column splits each category into side-by-side violins, one per group.
- category alone (1D): cells per category; a categorical color stacks the groups.
- category x category: stacked bars of the second category's proportions within
  each category of the first.

Violins are computed here, not by plotly.js: it estimates densities in the
browser from every value, which takes seconds at 100k cells and a minute at 1M.
Here each violin is a binned Gaussian KDE (Silverman's bandwidth, as plotly's)
of all its values, drawn as a filled outline plus a precomputed box.
"""

import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from pandas.api.types import is_any_real_numeric_dtype, is_bool_dtype
from scipy.ndimage import gaussian_filter1d

from ._backends import color_spec

KDE_POINTS = 256  # grid points of each violin's outline
SLOT = 0.8  # width of a category's violins, in category units


def is_category(series: pd.Series) -> bool:
    """Drawn as categories on an axis: categorical, boolean (and text) columns."""
    return not is_any_real_numeric_dtype(series)


def _labels(series: pd.Series, palette) -> tuple[pd.Categorical, dict]:
    """Each cell's label ("NA" for missing) and the labels' colors, as the scatter
    plots color the column (unused categories dropped)."""
    if not isinstance(series.dtype, pd.CategoricalDtype) and not is_bool_dtype(series):
        series = series.astype("category")  # text, nullable booleans
    spec = color_spec(series, palette=palette)
    return spec["values"], spec["colors"]


def _kde(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(grid, density) of a binned Gaussian KDE, max density 1; O(len(values))."""
    q1, q3 = np.percentile(values, [25, 75])
    spread = min(values.std(), (q3 - q1) / 1.349) or values.std()
    bandwidth = 1.059 * spread * values.size**-0.2
    if not bandwidth:  # a single value
        bandwidth = abs(values[0]) * 0.01 or 0.01
    lo, hi = values.min() - 2 * bandwidth, values.max() + 2 * bandwidth
    counts, edges = np.histogram(values, KDE_POINTS, (lo, hi))
    step = edges[1] - edges[0]
    density = gaussian_filter1d(counts.astype(float), bandwidth / step, mode="constant")
    return (edges[:-1] + edges[1:]) / 2, density / density.max()


def _box(values: np.ndarray) -> dict:
    """Quartiles and whiskers (within 1.5 IQR), as plotly's box plots."""
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    iqr = q3 - q1
    inside = values[(values >= q1 - 1.5 * iqr) & (values <= q3 + 1.5 * iqr)]
    return dict(
        q1=q1, median=median, q3=q3, lowerfence=inside.min(), upperfence=inside.max()
    )


def category_frame(df, col_x, col_y, colorby, palette=None, normalize=False) -> dict:
    """What to draw for ``df``'s columns ``col_x`` and ``col_y`` (None: 1D), at
    least one categorical; ``colorby`` groups only if categorical.

    ``normalize`` (1D with groups): each group's counts as fractions of the
    group's cells, drawn side by side instead of stacked.

    Returns ``{"kind": "violin", "horizontal", "categories", "violins", "width",
    ...}`` or ``{"kind": "bar", "table", ...}``, both with ``colors`` (of the
    groups, else the categories, as the scatter plots color them), ``grouped``
    (by a second category: show a legend), ``x_title``, ``y_title`` and
    ``ignored_color`` (colorby, if it does not group).
    """
    cat_x = is_category(df[col_x])
    cat_y = col_y is not None and is_category(df[col_y])
    x, x_colors = _labels(df[col_x], palette) if cat_x else (None, None)
    groups, g_colors = None, None
    groupable = col_y is None or not (cat_x and cat_y)
    if colorby and groupable and is_category(df[colorby]):
        groups, g_colors = _labels(df[colorby], palette)
    frame = {
        "ignored_color": colorby if colorby and groups is None else None,
        "normalize": False,
    }

    if col_y is None or (cat_x and cat_y):
        if col_y is None:  # cells per category, stacked by group
            segments, colors = (x, x_colors) if groups is None else (groups, g_colors)
            table = pd.crosstab(x, segments)
            y_title = "cells"
            if normalize and groups is not None:
                table = table / table.sum().replace(0, 1)
                y_title = f"fraction of cells in each {colorby} group"
                frame["normalize"] = True
        else:
            segments, colors = _labels(df[col_y], palette)
            table = pd.crosstab(x, segments, normalize="index")
            y_title = f"fraction of cells per {col_x}"
        table = table.loc[list(x_colors), list(colors)]
        table.index, table.columns = table.index.astype(str), table.columns.astype(str)
        grouped = col_y is not None or groups is not None
        frame.update(kind="bar", table=table, colors=colors, grouped=grouped)
        return {**frame, "x_title": col_x, "y_title": y_title}

    category, value = (col_x, col_y) if cat_x else (col_y, col_x)
    cats, colors = _labels(df[category], palette)
    positions = {c: i for i, c in enumerate(colors)}
    grouped = groups is not None
    slots = list(g_colors) if grouped else [None]
    if grouped:
        colors = g_colors
    else:
        groups = cats
    values = df[value].to_numpy(dtype=float, na_value=np.nan)
    finite = np.isfinite(values)
    parts = pd.Series(values[finite]).groupby(
        [np.asarray(cats)[finite], np.asarray(groups)[finite]]
    )
    width = SLOT / len(slots)
    violins = []
    for (cat, group), part in parts:
        v = part.to_numpy()
        slot = slots.index(group) if grouped else 0
        grid, density = _kde(v)
        violins.append(
            dict(
                group=group,
                position=positions[cat] + (slot - (len(slots) - 1) / 2) * width,
                grid=grid,
                half_width=density * width * 0.45,
                **_box(v),
            )
        )
    frame.update(
        kind="violin",
        horizontal=not cat_x,
        categories=list(positions),
        violins=violins,
        colors=colors,
        grouped=grouped,
        width=width,
        x_title=col_x,
        y_title=col_y,
    )
    return frame


def category_figure(frame: dict) -> go.Figure:
    """The frame drawn with plotly: one trace per group (or category)."""
    fig = go.Figure()
    if frame["kind"] == "bar":
        table = frame["table"]
        for segment in table.columns:
            fig.add_trace(
                go.Bar(
                    x=table.index,
                    y=table[segment].to_numpy(dtype=float),
                    name=segment,
                    marker_color=frame["colors"][segment],
                )
            )
        fig.update_layout(barmode="group" if frame["normalize"] else "stack")
        fig.update_xaxes(title_text=frame["x_title"], type="category")
        fig.update_yaxes(title_text=frame["y_title"])
        return fig

    horizontal = frame["horizontal"]
    for group, color in frame["colors"].items():
        violins = [v for v in frame["violins"] if v["group"] == group]
        if not violins:
            continue
        # outlines separated by gaps (NaN): fill="toself" fills each one
        gap = [np.nan]
        position = np.concatenate(
            [
                np.r_[
                    v["position"] + v["half_width"],
                    v["position"] - v["half_width"][::-1],
                    gap,
                ]
                for v in violins
            ]
        )
        value = np.concatenate(
            [np.r_[v["grid"], v["grid"][::-1], gap] for v in violins]
        )
        xy = (value, position) if horizontal else (position, value)
        fig.add_trace(
            go.Scatter(
                x=xy[0],
                y=xy[1],
                name=str(group),
                legendgroup=str(group),
                mode="lines",
                fill="toself",
                fillcolor=color,
                opacity=0.6,
                line=dict(color=color, width=1),
                hoveron="fills",
                hoverinfo="name",
            )
        )
        stats = {
            k: [v[k] for v in violins]
            for k in ("q1", "median", "q3", "lowerfence", "upperfence")
        }
        box_position = [v["position"] for v in violins]
        fig.add_trace(
            go.Box(
                **{"y" if horizontal else "x": box_position},
                **stats,
                orientation="h" if horizontal else "v",
                width=frame["width"] * 0.12,
                name=str(group),
                legendgroup=str(group),
                showlegend=False,
                fillcolor="white",
                line=dict(color="#444444", width=1),
            )
        )
    ticks = dict(
        tickmode="array",
        tickvals=list(range(len(frame["categories"]))),
        ticktext=[str(c) for c in frame["categories"]],
    )
    (fig.update_yaxes if horizontal else fig.update_xaxes)(**ticks, zeroline=False)
    fig.update_xaxes(title_text=frame["x_title"])
    fig.update_yaxes(title_text=frame["y_title"])
    return fig


def render_category_png(
    frame: dict, dpi: float = 100, minimal: bool = False, format: str = "png"
) -> bytes:
    """The frame (plus ``width``, ``height`` and ``title``) as a matplotlib image,
    as ``_backends.render_png`` draws the other plots.

    ``minimal`` (thumbnails): no ticks or labels, opaque fills, and at most 3:4 tall:
    an automatic plot height can be taller than wide, which squeezes the categories.
    """
    from matplotlib.figure import Figure

    width, height = frame["width"] or 900, frame["height"]
    if minimal:
        height = min(height, width * 0.75)
    fig = Figure(figsize=(width / 100, height / 100))
    ax = fig.add_subplot()
    horizontal = frame["kind"] == "violin" and frame["horizontal"]
    if frame["kind"] == "bar":
        table, bottom = frame["table"], np.zeros(len(frame["table"]))
        positions = np.arange(len(table))
        side = frame["normalize"]  # side by side, else stacked
        w = 0.8 / len(table.columns) if side else 0.8
        for i, segment in enumerate(table.columns):
            heights = table[segment].to_numpy(dtype=float)
            color = frame["colors"][segment]
            x = positions + (i - (len(table.columns) - 1) / 2) * w if side else positions
            ax.bar(x, heights, w, bottom=bottom, color=color, label=segment)
            if not side:
                bottom += heights
        ticks, labels = positions, table.index
    else:
        fill = ax.fill_between if horizontal else ax.fill_betweenx
        alpha = 1.0 if minimal else 0.6
        lines = ax.hlines if horizontal else ax.vlines
        labeled = set()
        for v in frame["violins"]:
            p, w, group = v["position"], v["half_width"], v["group"]
            label = "_nolegend_" if group in labeled else str(group)
            labeled.add(group)
            color = frame["colors"][group]
            fill(v["grid"], p - w, p + w, color=color, alpha=alpha, lw=0, label=label)
            lines(p, v["q1"], v["q3"], color="#444444", linewidth=3)
        ticks, labels = range(len(frame["categories"])), frame["categories"]
    (ax.set_yticks if horizontal else ax.set_xticks)(ticks, [str(c) for c in labels])
    ax.spines[["top", "right"]].set_visible(False)
    if minimal:
        ax.set_xticks([])
        ax.set_yticks([])
        fig.subplots_adjust(0.01, 0.01, 0.99, 0.99)
    else:
        ax.set_xlabel(frame["x_title"])
        ax.set_ylabel(frame["y_title"])
        ax.set_title(frame["title"] or "")
        if frame["grouped"]:
            ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
        fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format=format, dpi=dpi)
    return buffer.getvalue()
