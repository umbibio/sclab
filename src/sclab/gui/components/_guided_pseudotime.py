import hashlib
from collections.abc import Callable
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from numpy import floating
from numpy.typing import NDArray

from sclab._io import LOAD_FIRST, _lazy_store
from sclab.dataset.processor import ProcessorCore, schema
from sclab.dataset.processor._codegen import ADATA, Name, call, literal
from sclab.dataset.processor._selection_code import (
    SELECTION_KEYS,
    _mask_lines,
    selection_mask,
)
from sclab.dataset.processor.step import ProcessorStepBase
from sclab.dataset.processor.step._step import declare
from sclab.event._jobs import capture
from sclab.utils import layer_keys

if TYPE_CHECKING:
    from ipywidgets import Button

# TODO: remove self.drawn_path and self.drawn_path_residue from the class
#       and add them to the dataset as _drawn_path and _drawn_path_residue


# the buttons' labels tell whether a path is being drawn / a signal plot is open
START_DRAWING = "Start drawing"
PLOT_SIGNAL = "Plot signal"
PLOT_START = "Plot start"
PATH_CHUNK = 76  # characters of the path per line of the generated code
AUTO = "auto"  # the guide's path of "Automatic drawing"
# the start of a periodic pseudotime (see sclab.tools.cellflow.estimate_start)
AS_DRAWN, COUNTS_DROP, MANUAL = "As drawn", "Total counts drop", "Manual"
# the Order stage's methods
DRAW, AUTO_ORDER = "Draw", "Auto"
# Auto's methods (order_auto); _order resolves the Order stage to DRAW, POLAR
# or PRINCIPAL_CURVE
POLAR, PRINCIPAL_CURVE = "Polar", "Principal curve"
PRINCIPAL_CURVE_PATH = "principal_curve"  # drawn_path's path for Principal curve
# Principal curve's shapes (order_shape), and drawn_path's path for Open
CLOSED, OPEN = "Closed", "Open"
PRINCIPAL_CURVE_OPEN_PATH = "principal_curve_open"
NO_CELLS = "No cells selected"
STALE_PATH = "Embedding changed · redraw the path"
DIMS_REASON = {
    DRAW: "Draw needs exactly 2 components",
    POLAR: "Polar uses 2 components",
    PRINCIPAL_CURVE: "Principal curve needs 2+ components",
}
# the subsets' params (prefix + "_key" / "_values") and their labels
SUBSETS = {
    "cells": ("Subset by", "Categories"),
    "order_fit": ("Fit subset by", "Fit categories"),
    "root": ("Start at", "Start categories"),
}


def _categories(step, params, key: str = "cells_key") -> tuple:
    """The sorted values of the 'Subset by' column (``key``); none before one
    is chosen."""
    obs = step.parent.dataset.adata.obs
    column = params.get(key)
    if column is None or column not in obs.columns:
        return ()
    unique = obs[column].unique()  # sorting the unique values only
    return tuple(pd.Series(unique, dtype=unique.dtype).sort_values())


def _principal_curve(step, params) -> bool:
    auto = params["order_method"] == AUTO_ORDER
    return auto and params["order_auto"] == PRINCIPAL_CURVE


def _open_curve(step, params) -> bool:
    return _principal_curve(step, params) and params["order_shape"] == OPEN


def _fit_categories(step, params) -> tuple:
    return _categories(step, params, "order_fit_key")


def _root_categories(step, params) -> tuple:
    return _categories(step, params, "root_key")


def _is_open(params: dict) -> bool:
    """The Order stage is Principal curve of shape Open (a history from before
    ``order_shape``: Closed)."""
    return _order(params)[0] == PRINCIPAL_CURVE and params.get("order_shape") == OPEN


def _active(selection: dict | None) -> bool:
    """A recorded selection (see ``_selection_code``) that picks cells."""
    if not selection:
        return False
    # an empty "not" counts: selection_mask reports it
    return selection.get("not") is not None or any(
        selection.get(k) for k in ("filters", "shape", "mask")
    )


def _selection(selection: dict) -> dict:
    """The selection keys of a recorded selection (without ``n``)."""
    return {k: selection.get(k) for k in SELECTION_KEYS}


def _cells(adata, params: dict, prefix: str = "cells") -> NDArray | None:
    """The cells taking part (stage Cells): a mask of those whose
    ``cells_key`` is one of ``cells_values`` and which ``cells_selection``
    picks; None for all (neither given). ``prefix="order_fit"``: Principal
    curve's fit subset, ``prefix="root"``: Open's start cells (no selection),
    the same way."""
    key = params.get(f"{prefix}_key")
    selected = None
    if key is not None:
        values = params.get(f"{prefix}_values") or ()
        selected = adata.obs[key].isin(list(values)).to_numpy()
    if _active(selection := params.get(f"{prefix}_selection")):
        picked = selection_mask(adata, **_selection(selection))
        selected = picked if selected is None else selected & picked
    return selected


def _order(params: dict, adata=None) -> tuple[str, str | None, list]:
    """The Order stage's method (DRAW, POLAR or PRINCIPAL_CURVE: "Auto" is
    ``order_auto``'s, Polar without it, as a history from before it), embedding
    and components. A guide of "auto" (Automatic drawing) orders by Polar,
    unless Auto's Principal curve is chosen; without ``order_rep`` or
    ``order_dims`` (e.g. a history from before them), the guide's ``basis`` and
    ``dims`` (Principal curve: the first 10 columns of ``adata``'s embedding,
    all if fewer)."""
    guide = params.get("guide")
    guide = guide if isinstance(guide, dict) else {}
    method = params.get("order_method")
    if method == AUTO_ORDER:
        method = params.get("order_auto") or POLAR
    elif guide.get("path") == AUTO:
        method = POLAR
    rep, dims = params.get("order_rep"), params.get("order_dims")
    if rep is None:
        rep = guide.get("basis")
    if dims is None:
        dims = guide.get("dims", (0, 1))
        if method == PRINCIPAL_CURVE:
            from ...tools.cellflow._drawn_path import LOOP_DIMS

            n = LOOP_DIMS
            if adata is not None and rep in adata.obsm:
                n = min(n, adata.obsm[rep].shape[1])
            dims = list(range(n))
    return method or DRAW, rep, list(dims) if isinstance(dims, list | tuple) else dims


def _digest(*arrays) -> str | None:
    """A fingerprint of the contents of ``arrays`` (None: not hashable): a
    stage's cached result is reused only on the same inputs."""
    h = hashlib.blake2b(digest_size=16)
    for a in arrays:
        a = np.ascontiguousarray(a)
        if a.dtype.hasobject:
            return None
        h.update(f"{a.dtype}{a.shape}".encode())
        h.update(a.view(np.uint8).ravel())
    return h.hexdigest()


def _guide_problem(adata, guide, n: str = "2") -> str | None:
    """Why ``guide`` (see GuidedPseudotime) cannot be used on ``adata``, or
    None. ``n="2 or more"``: Principal curve's components, any number from 2."""
    if not isinstance(guide, dict) or not isinstance(guide.get("path"), str):
        return "The path must be a dict with 'path', 'basis' and 'dims'"
    basis, dims = guide.get("basis"), guide.get("dims", (0, 1))
    if (
        not isinstance(dims, (list, tuple))
        or len(dims) < 2
        or (n == "2" and len(dims) != 2)
    ):
        return f"The path needs {n} 'dims'"
    if basis is None:
        missing = [d for d in dims if not isinstance(d, str) or d not in adata.obs]
        if missing:
            return f"No obs column {missing[0]!r} to draw the path on"
    elif not isinstance(basis, str) or basis not in adata.obsm:
        return f"No representation {basis!r} to draw the path on"
    elif not all(
        isinstance(d, int) and 0 <= d < adata.obsm[basis].shape[1] for d in dims
    ):
        return f"'dims' must be {n} column positions of {basis!r}"
    return None if guide["path"] == AUTO else _path_problem(guide["path"])


@lru_cache(maxsize=4)  # validate runs on every refresh; smoothing takes ~0.1 s
def _path_problem(path: str) -> str | None:
    """Why the drawn ``path`` (SVG path data) cannot be smoothed, or None."""
    from ...tools.cellflow._drawn_path import smooth_path

    try:
        smoothed = smooth_path(path)
    except Exception as e:  # not SVG path data, or a path the spline cannot fit
        return f"Cannot use the path: {e}"
    return None if smoothed is not None else "The path needs at least 2 segments"


@lru_cache(maxsize=4)
def _path_closed(path: str) -> bool:
    from ...tools.cellflow._drawn_path import path_is_closed

    return path_is_closed(path)


class GuidedPseudotime(ProcessorStepBase):
    """Interactive pseudotime inference guided by a user-drawn path.

    Enables the user to draw a trajectory directly on the scatter plot by
    clicking "Start drawing" and tracing a path with the mouse. The drawn
    path is projected onto the selected cell embedding to assign a
    pseudotime value (0–1) to each cell. An SNR (signal-to-noise ratio)
    threshold filters embedding dimensions used for fitting.

    Workflow
    --------
    1. Select an embedding (``use_rep``) from the dropdown.
    2. Click **Start drawing** and draw a path on the scatter plot.
       Click again to finish drawing.
    3. (Optional) Click **Plot signal** to inspect the per-dimension fit.
    4. Click **Compute pseudotime** to run the pseudotime inference.
    5. For periodic (circular) trajectories, choose where the cycle starts
       (**Start**): "As drawn", "Total counts drop" (division: the steepest
       drop of the total counts, see
       :func:`sclab.tools.cellflow.estimate_start`; **Smoothing** is its
       fit's) or "Manual" (**Start offset** and **Reverse direction**, see
       :func:`sclab.tools.cellflow.apply_start`). **Plot start** shows the
       log total counts along the pseudotime, the fit and the chosen start,
       live; compute again to apply it.

    Alternatively, click **Automatic drawing** to infer a circular path
    automatically from the 2D layout.

    Results are stored in ``adata.obs[key_added]`` and the fitted path
    coordinates in ``adata.obsm["{key_added}_path"]``.

    The path is the ``guide`` param, which drawing sets: ``{"path": <SVG
    path data in the plot's coordinates, or "auto">, "basis": <obsm key, None
    for obs columns>, "dims": <the x and y columns>}``, the arguments of
    :func:`sclab.tools.cellflow.drawn_path`, which a run calls first (so the
    history replays it). Without a guide (a path drawn on a rotated plot, or
    a history from before sclab recorded it), a run uses the existing
    ``adata.obs["drawn_path"]``.

    A run goes through three stages, each reusing the last one's result
    while its inputs are the same (a run changing only Fit or Start does not
    redo Order; one changing only Start does not refit):

    - Cells (``cells_key``, ``cells_values``, ``cells_selection``): the cells
      taking part, those whose obs column ``cells_key`` is one of
      ``cells_values`` and which ``cells_selection`` picks (default: all). The
      others get NaN in ``obs[key_added]`` and NaN rows in
      ``obsm[key_added + "_path"]``. ``cells_selection`` is None or a recorded
      selection ``{"filters", "shape", "mask", "not", "n"}``, as Keep's without
      ``drop`` (see :mod:`sclab.dataset.processor._selection_code`), e.g.
      ``{"filters": {"total_counts": {"ge": 500}}}``, ``{"mask": id}`` with
      the id of ``Session.store_selection`` (recorded as ``{"id", "n_obs",
      "bits"}``, so the history replays from itself) or a ``shape`` (box or
      lasso): code-only selections are rebuilt in the generated code, a stored
      mask is read from the saved dashboard adata. With ``cells_key`` the
      subset is the intersection. An empty selection, a missing column or a
      stale mask are reasons (``validate``), as for Keep; the dashboard has no
      widget for it.
    - Order (``order_method``, ``order_auto``, ``order_rep``, ``order_dims``,
      ``residue_threshold``): "Draw" projects the cells on the guide's path,
      drawn on ``order_rep``'s columns ``order_dims`` (which must be the
      guide's ``basis`` and ``dims``); "Auto" orders them by ``order_auto``
      (default "Polar"; a guide of "auto" is Polar, unless Auto's "Principal
      curve" is chosen): "Polar" fits a closed path around them (the angle
      around their mean, in 2 components); "Principal curve" (``order_shape``
      "Closed", the default) orders them on a closed curve through the loop
      it finds among ``order_dims`` (2 or more; default the first 10,
      recorded), see :func:`sclab.tools.cellflow.fit_loop`, or ("Open") on
      an open curve in all of ``order_dims``, see
      :func:`sclab.tools.cellflow.fit_path`, fitted to the cells of its fit
      subset (``order_fit_key``, ``order_fit_values``, ``order_fit_selection``,
      as the cells subset; default: all), every cell taking part getting an order
      (``residue_threshold`` unused); the curve, for a preview, is in
      :meth:`panel_state` (``"loop_fit"``, ``"path_fit"``). Then Open's
      start (``root_key``, ``root_values``: "Start at"): the order is
      reversed if those cells' mean order is above 0.5 (default: none, the
      fit's direction); changing it does not redo the fit. Without
      ``order_rep`` / ``order_dims``, the guide's.
    - Fit (``use_rep``, Roughness, SNR, Key added, and ``n_dims`` as
      :func:`~sclab.tools.cellflow.pseudotime`'s: set by code, no widget),
      then Start.
    """

    parent: ProcessorCore
    name: str = "guided_pseudotime"
    description: str = "Guided Pseudotime"
    lazy_ok = True  # reads obs and obsm only (but see validate: Total counts drop)
    title = "Guided pseudotime"

    run_button_description = "Compute pseudotime"
    params = [
        # stage Cells: the cells taking part (default: all)
        schema.Choice("cells_key", "Subset by", schema.ObsColumns(), None),
        schema.Choice(
            "cells_values",
            "Categories",
            _categories,
            _categories,  # all, until some are left out
            multiple=True,
            rows=5,
            visible=lambda step, p: p["cells_key"] is not None,
        ),
        # the same as a recorded selection of Keep/Drop (no widgets: set by code)
        schema.Data(
            "cells_selection",
            "Cells selection",
            help="Cells taking part: {'filters', 'shape', 'mask', 'not', 'n'} as the"
            + " Keep step's, ANDed with Subset by",
        ),
        # stage Order: the cells' first order, from the drawn path ("guide")
        schema.Choice("order_method", "Order", [DRAW, AUTO_ORDER], DRAW),
        schema.Choice(
            "order_auto",
            "Auto method",
            [POLAR, PRINCIPAL_CURVE],
            POLAR,
            visible=lambda step, p: p["order_method"] == AUTO_ORDER,
            omit_hidden=True,
        ),
        schema.Choice(
            "order_shape",
            "Shape",
            [CLOSED, OPEN],
            CLOSED,
            help="Closed: a loop (cell cycle); open: a path with two ends",
            visible=_principal_curve,
            omit_hidden=True,
        ),
        schema.Choice(
            "order_rep",
            "Embedding",
            schema.ObsmKeys(),
            None,
            help="Where the path is drawn (Draw) or fitted (Auto);"
            + " none: the path's",
        ),
        schema.Data(
            "order_dims",
            "Components",
            help="The embedding's columns (positions): 2, or 2 or more for Principal"
            + " curve (Closed: the columns it searches for the loop; Open: the"
            + " columns it uses; default the first 10); none: the path's",
        ),
        # Principal curve's fit subset: the cells its curve is fitted to (default: all)
        schema.Choice(
            "order_fit_key",
            "Fit subset by",
            schema.ObsColumns(),
            None,
            visible=_principal_curve,
            omit_hidden=True,
        ),
        schema.Choice(
            "order_fit_values",
            "Fit categories",
            _fit_categories,
            _fit_categories,  # all, until some are left out
            multiple=True,
            rows=5,
            visible=lambda step, p: (
                _principal_curve(step, p) and p["order_fit_key"] is not None
            ),
            omit_hidden=True,
        ),
        schema.Data(
            "order_fit_selection",
            "Fit selection",
            help="Cells Principal curve fits to: as Cells selection, ANDed with"
            + " Fit subset by (Principal curve only)",
        ),
        # Open's start: the cells its order starts at (default: none)
        schema.Choice(
            "root_key",
            "Start at",
            schema.ObsColumns(),
            None,
            help="The cells where the open order starts: they set its direction",
            visible=_open_curve,
            omit_hidden=True,
        ),
        schema.Choice(
            "root_values",
            "Start categories",
            _root_categories,
            (),
            multiple=True,
            rows=5,
            visible=lambda step, p: _open_curve(step, p) and p["root_key"] is not None,
            omit_hidden=True,
        ),
        schema.Float(
            "residue_threshold", "Filter by distance", 1.0, min=0.001, max=1.0, log=True
        ),
        schema.Choice(
            "use_rep",
            "Use representation",
            schema.ObsmKeys(),
            schema.ObsmKeys(prefer="X_pca"),
        ),
        schema.Data(
            "n_dims",
            "Dimensions",
            help="Fit at most this many of its first columns; none: all of a PC"
            + " subset's, else 10",
        ),
        schema.Float("roughness", "Roughness", 0.0, min=0.0, max=3.0, step=0.05),
        schema.Float("min_snr", "SNR", 0.25, min=0.0, max=1.0, step=0.05),
        schema.Text("key_added", "Key added", "pseudotime"),
        schema.Data(
            "guide",
            "Path",
            help="The path drawn on the plot: {'path', 'basis', 'dims'}",
        ),
        schema.Choice(
            "start",
            "Start",
            [AS_DRAWN, COUNTS_DROP, MANUAL],
            AS_DRAWN,
            help="Where a closed path's pseudotime starts",
        ),
        schema.Float(
            "smoothing",
            "Smoothing",
            1e-4,
            min=1e-7,
            max=1e-2,
            step=0.25,
            log=True,
            visible=lambda step, p: p["start"] == COUNTS_DROP,
        ),
        schema.Float(
            "start_offset",
            "Start offset",
            0.0,
            min=0.0,
            max=0.999,
            step=0.001,
            visible=lambda step, p: p["start"] == MANUAL,
        ),
        schema.Bool(
            "flip",
            "Reverse direction",
            False,
            visible=lambda step, p: p["start"] == MANUAL,
        ),
    ]
    # previews for panel_state, recording no history
    actions = [
        schema.Action(
            "preview_order",
            "Preview order",
            help="Order the cells (stages Cells and Order) without fitting",
            enabled=lambda step, p: step._order_reason(p) is None,
            tooltip=lambda step, p: step._order_reason(p),
            style="info",
        ),
        schema.Action(
            "preview_fits",
            "Preview fits",
            help="Fit Use representation along the order, without a run",
            enabled=lambda step, p: step._fits_reason(p) is None,
            tooltip=lambda step, p: step._fits_reason(p),
            style="info",
        ),
    ]

    def __init__(self, parent: ProcessorCore) -> None:
        # the last Order and Fit: (inputs' key, outputs); see function
        self._stage_cache: dict[str, tuple] = {}
        self.loop_fit: dict | None = None  # the last Order's curve: see panel_state
        self.path_fit: dict | None = None  # the same, Open's
        self.polar_fit: dict | None = None  # the same, Polar's
        self.fit_preview: dict | None = None  # the last preview_fits: see panel_state
        # Session.run / run_action(progress=...) for the length of a run or
        # preview_order: Open's initialisations
        self._progress: Callable[[int, int], None] | None = None
        super().__init__(parent=parent)
        if not self._widgets:
            return
        for key in ("roughness", "min_snr", "smoothing"):  # a fit per change
            self.variable_controls[key].continuous_update = False
        self.run_button.button_style = ""

        self.start_drawing_button.on_click(self.guarded(self.toggle_drawing_callback))
        self.plot_signal.on_click(self.guarded(self.send_signal_plot))
        self.plot_start.on_click(self.guarded(self.send_start_plot))
        self.variable_controls["start"].observe(
            self.guarded(self._on_start_change), names="value", type="change"
        )
        for key in ("key_added", "start", "smoothing", "start_offset", "flip"):
            self.variable_controls[key].observe(
                self.guarded(self._redraw_start_plot), names="value", type="change"
            )
        self.plot_fitted_pseudotime_curve.on_click(
            self.guarded(self.send_fitted_pseudotime_plot)
        )
        self.variable_controls["use_rep"].observe(
            self._on_use_rep_change, names="value", type="change"
        )
        self.variable_controls["residue_threshold"].observe(
            self.guarded(self._assign_drawn_path_values), names="value", type="change"
        )
        for key in ("cells_key", "cells_values"):
            self.variable_controls[key].observe(
                self.guarded(self._on_cells_change), names="value", type="change"
            )

        self.variable_controls["roughness"].observe(
            self.close_signal_plot, names="value", type="change"
        )
        self.variable_controls["min_snr"].observe(
            self.close_signal_plot, names="value", type="change"
        )

    def make_controls(self):
        from ipywidgets import Button, HBox, Layout

        self.start_drawing_button = Button(
            description=START_DRAWING, button_style="primary"
        )

        self.auto_drawing_button = Button(
            description="Automatic drawing", button_style="primary"
        )
        # the text needs 143 px: not the CSS 130 px width, and not shrunk by the
        # HBox below (it wraps its buttons instead)
        self.auto_drawing_button.layout.width = "auto"
        self.auto_drawing_button.layout.flex = "0 0 auto"
        self.auto_drawing_button.on_click(
            self.guarded(self._automatic_periodic_path_drawing)
        )

        self.plot_signal = Button(
            description=PLOT_SIGNAL, button_style="info", disabled=True
        )

        self.plot_start = Button(description=PLOT_START, button_style="info")

        self.plot_fitted_pseudotime_curve = Button(
            description="Plot fitted pseudotime curve",
            button_style="info",
            disabled=True,
        )

        c = self.variable_controls
        self.controls_list = [
            c["cells_key"],
            c["cells_values"],
            HBox(
                [self.auto_drawing_button, self.start_drawing_button],
                layout=Layout(flex_flow="row wrap"),
            ),
            *(c[k] for k in ("residue_threshold", "use_rep", "roughness")),
            *(c[k] for k in ("min_snr", "key_added")),
            *(c[k] for k in ("start", "smoothing", "start_offset", "flip")),
            self.plot_signal,
            self.plot_start,
            self.run_button,
            *self.action_buttons.values(),
            self.status,
            self.plot_fitted_pseudotime_curve,
            self.output,
        ]
        super().make_controls()

    def _resolve(self, values: dict) -> dict:
        state = super()._resolve(values)
        # a multiple choice keeps only the values offered: a caller's others
        # (no widgets: all values are a caller's) are a reason, as for a choice
        for prefix, (_, label) in SUBSETS.items():
            name = f"{prefix}_values"
            kept, given = state[name]["value"], values.get(name)
            lost = [v for v in given or () if v not in kept]
            chosen = state[f"{prefix}_key"]["value"] is not None
            if not self._widgets and chosen and lost:
                state[name]["reason"] = f"{label} {lost[0]!r} not found"
        return state

    def _cells_problem(self, params: dict, prefix: str = "cells") -> str | None:
        """Why the cells subset (stage Cells; ``prefix="order_fit"``: Principal
        curve's fit subset; ``"root"``: Open's start) cannot be used, or None;
        also for a replay's params, which are not resolved."""
        adata = self.parent.dataset.adata
        obs, key = adata.obs, params.get(f"{prefix}_key")
        subset, categories = SUBSETS[prefix]
        if key is not None:
            if key not in obs:
                return f"{subset} {key!r} not found"
            values = params.get(f"{prefix}_values") or ()
            offered = set(obs[key].unique())
            if lost := [v for v in values if v not in offered]:
                return f"{categories} {lost[0]!r} not found"
        if prefix != "cells" and not _active(params.get(f"{prefix}_selection")):
            return None  # Principal curve counts the cells it fits to
        try:
            cells = _cells(adata, params, prefix)
        except (KeyError, ValueError) as e:  # as Session.selection_count
            lazy = isinstance(e, KeyError) and _lazy_store(adata) is not None
            return LOAD_FIRST if lazy else str(e.args[0])
        if prefix != "cells":
            return None
        return None if cells is None or cells.any() else NO_CELLS

    def _principal_curve_problem(self, params: dict) -> str | None:
        """Why Principal curve's fit subset cannot be used, or None: enough
        cells taking part in it."""
        from ...tools.cellflow._drawn_path import PRINCIPAL_CURVE_MIN_CELLS

        if problem := self._cells_problem(params, "order_fit"):
            return problem
        if _is_open(params) and (problem := self._cells_problem(params, "root")):
            return problem
        adata = self.parent.dataset.adata
        fit = np.ones(adata.n_obs, bool)
        for prefix in ("cells", "order_fit"):
            if (mask := _cells(adata, params, prefix)) is not None:
                fit &= mask
        if (n := int(fit.sum())) < PRINCIPAL_CURVE_MIN_CELLS:
            fit = params.get("order_fit_key") or _active(params.get("order_fit_selection"))
            where = " in the fit subset" if fit else ""
            return (
                f"Principal curve needs {PRINCIPAL_CURVE_MIN_CELLS}+ cells{where} (got {n})"
            )
        return None

    def _order_problem(self, params: dict) -> str | None:
        """Why the Order stage cannot run with ``params``, or None."""
        adata = self.parent.dataset.adata
        method, rep, dims = _order(params, adata)
        guide = params.get("guide")
        if method == DRAW and guide is None:  # the drawn_path already in the data
            if "drawn_path" not in adata.uns or "drawn_path" not in adata.obs:
                return "Draw a path first (Start drawing or Automatic drawing)"
            return None
        if method == DRAW and (problem := _guide_problem(adata, guide)) is not None:
            return problem
        if rep is None and guide is None:  # None: a guide's obs columns
            return "Choose an 'Embedding'"
        n_dims = len(dims) if isinstance(dims, list) else 0
        if n_dims < 2 or (method != PRINCIPAL_CURVE and n_dims != 2):
            return DIMS_REASON[method]
        n = "2 or more" if method == PRINCIPAL_CURVE else "2"
        problem = _guide_problem(adata, {"path": AUTO, "basis": rep, "dims": dims}, n)
        if problem is not None:
            return problem
        if method == PRINCIPAL_CURVE:
            return self._principal_curve_problem(params)
        if method == DRAW:
            drawn_on = [guide.get("basis"), list(guide.get("dims", (0, 1)))]
            if drawn_on != [rep, dims]:
                return STALE_PATH
        return None

    def _order_reason(self, params: dict) -> str | None:
        """Why stages Cells and Order (:meth:`preview_order`) cannot run with
        ``params``, or None: :meth:`validate`'s reasons not about Fit or
        Start."""
        if self._widgets and self.start_drawing_button.description != START_DRAWING:
            return "Finish drawing first"
        return self._cells_problem(params) or self._order_problem(params)

    def _fits_reason(self, params: dict) -> str | None:
        """Why :meth:`preview_fits` cannot run with ``params``, or None."""
        adata = self.parent.dataset.adata
        if "drawn_path" not in adata.obs or "drawn_path" not in adata.uns:
            return "Preview the order first"
        if params.get("use_rep") not in adata.obsm:
            return "Choose a 'Use representation'"
        return self._cells_problem(params)

    def validate(self, params: dict) -> str | None:
        adata = self.parent.dataset.adata
        if params.get("use_rep") not in adata.obsm:
            return "Choose a 'Use representation'"
        if problem := self._order_reason(params):
            return problem
        closed = self._closed(params)
        if params.get("start", AS_DRAWN) != AS_DRAWN and not closed:
            return "Path is open · set Start to 'As drawn'"
        if (  # it sums the counts layer, still in the store
            params.get("start") == COUNTS_DROP
            and "total_counts" not in adata.obs
            and _lazy_store(adata) is not None
        ):
            return LOAD_FIRST
        return None

    def panel_state(self, params: dict | None = None) -> dict:
        """The panel as plain data (see ``ProcessorStepBase.panel_state``), and
        ``"loop_fit"``: the last run's Principal curve (None if its Order was
        another), for a preview: ``{"rep", "columns" (order_dims: the curve's
        columns), "plane" and "dims" (the loop's plane and its refits' columns,
        among them), "centre" (len(columns)), "axes" (2 x len(columns): the
        ellipse is centre + cos(2 pi s) axes[0] + sin(2 pi s) axes[1]), "curve"
        (256 x len(columns), vertex i at order i / 256), "hole", "n_holes"}``
        (see :class:`sclab.tools.cellflow.LoopFit`); "centre", "axes" and "curve"
        are rounded to 4 significant digits. ``"path_fit"``: the same for
        Principal curve of shape Open (None otherwise): ``{"rep", "columns",
        "dims" (the fit's columns, all of them), "curve" (256 x len(columns),
        from start to end, vertex i at order i / 255; rounded the same way),
        "init" (the initialisation kept)}`` (see
        :class:`sclab.tools.cellflow.PathFit`). ``"polar_fit"``: the same for
        Polar (None otherwise): ``{"rep", "columns" (its 2 columns), "centre"
        (2: the cells' mean), "curve" (256 x 2, closed, vertex i at order
        i / 256), "zero_angle" ([1.0, 0.0]: order 0 is along +x from the
        centre), "direction" ("counterclockwise": the order grows with the
        angle)}``. All three come from the last Order, of a run or of the
        action ``preview_order``. ``"fit_preview"``: the last ``preview_fits``
        (None after a run or ``preview_order``, as a new order makes it
        stale): ``{"rep" (use_rep), "columns" (["Dim 1", ...]), "t" (101
        positions from 0 to 1), "curves" (101 x len(columns): the fitted
        curves at t), "snr" (len(columns)), "min_snr", "kept" (snr >=
        min_snr)}`` (see :func:`sclab.tools.cellflow.path_signal`). Its
        ``t``, ``curves`` and ``snr``, and Polar's ``centre`` and ``curve``,
        are rounded to 4 significant digits too."""
        r4 = np.vectorize(lambda v: float(f"{v:.4g}"))
        loop, path = self.loop_fit, self.path_fit
        polar, fits = self.polar_fit, self.fit_preview
        if loop is not None:  # display-only: 4 significant digits (the JSON is ~50 KB)
            loop = {**loop, **{k: r4(loop[k]).tolist() for k in ("centre", "axes", "curve")}}
        if path is not None:
            path = {**path, "curve": r4(path["curve"]).tolist()}
        if polar is not None:
            polar = {**polar, **{k: r4(polar[k]).tolist() for k in ("centre", "curve")}}
        if fits is not None:
            fits = {**fits, **{k: r4(fits[k]).tolist() for k in ("t", "curves", "snr")}}
        return {
            **super().panel_state(params),
            "loop_fit": loop,
            "path_fit": path,
            "polar_fit": polar,
            "fit_preview": fits,
        }

    def preview_order(self):
        """Stages Cells and Order with the panel's params, as a run does them
        (the same ``obs["drawn_path"]``, ``uns["drawn_path"]``, Order cache
        and :meth:`panel_state` curves), without Fit or Start; records no
        history."""
        # function's defaults for the params the panel omits (hidden ones)
        self._cells_and_order(**super().resolved_params(self._control_params()))
        self.refresh()  # the dashboard's Preview fits button: enabled now

    def preview_fits(self):
        """:func:`~sclab.tools.cellflow.path_signal` of the current order with
        the panel's ``use_rep``, Roughness and cells, at 101 positions, kept
        for :meth:`panel_state` (``"fit_preview"``); writes nothing to the
        data and records no history."""
        from ...tools.cellflow import path_signal

        params, adata = self._control_params(), self.parent.dataset.adata
        use_rep, min_snr = params["use_rep"], params["min_snr"]
        _, curve, snr = path_signal(
            adata, use_rep, params["roughness"], _cells(adata, params), n_points=101
        )
        self.fit_preview = {
            "rep": use_rep,
            "columns": list(curve.columns),
            "t": curve.index.to_numpy(),
            "curves": curve.to_numpy(),
            "snr": snr.to_numpy(),
            "min_snr": min_snr,
            "kept": (snr >= min_snr).tolist(),
        }

    def _closed(self, params: dict) -> bool:
        """Whether the Order stage's path is closed (periodic): Polar's and
        Principal curve's are, unless of shape Open."""
        method, guide = _order(params)[0], params.get("guide")
        if method == PRINCIPAL_CURVE:
            return params.get("order_shape") != OPEN
        if method == POLAR:
            return True
        if guide is not None:
            return _path_closed(guide["path"])
        drawn = self.parent.dataset.adata.uns.get("drawn_path")  # none: not drawn yet
        return bool(isinstance(drawn, dict) and drawn.get("path_is_closed"))

    def _on_use_rep_change(self, *_):
        if self._syncing:  # options updated: see _sync_params
            return
        self.update_buttons_state()
        self.close_signal_plot()

    def _sync_params(self):
        # new options (e.g. an obsm key added) briefly reset the dropdown's
        # value: act only on a change that remains
        before = self.variable_controls["use_rep"].value if self._widgets else None
        super()._sync_params()
        if self._widgets and self.variable_controls["use_rep"].value != before:
            self._on_use_rep_change()

    def update_buttons_state(self, *args, **kwargs):
        self.refresh()  # the Run button: see validate
        drawing = self.start_drawing_button.description != START_DRAWING
        if self.variable_controls["use_rep"].value is None or drawing:
            self.run_button.button_style = ""

            self.plot_signal.disabled = True
            self.plot_signal.button_style = ""

            self.plot_fitted_pseudotime_curve.disabled = True
            self.plot_fitted_pseudotime_curve.button_style = ""

            return

        self.run_button.button_style = "primary"

        self.plot_signal.disabled = False
        self.plot_signal.button_style = "info"

        self.plot_fitted_pseudotime_curve.disabled = False
        self.plot_fitted_pseudotime_curve.button_style = "info"

    def toggle_drawing_callback(self, _: "Button | None" = None):
        if self.start_drawing_button.description == START_DRAWING:
            self.start_drawing_button.disabled = False
            self.start_drawing_button.button_style = "warning"
            self.start_drawing_button.description = "Finish drawing"

            self.update_buttons_state()

            self.broker.publish("dplt_start_drawing_request")
            self.update_output("Draw a path on the figure")
        else:
            self.start_drawing_button.disabled = False
            self.start_drawing_button.button_style = "primary"
            self.start_drawing_button.description = START_DRAWING

            self.update_buttons_state()

            self.broker.publish("dplt_end_drawing_request")
            self.update_output(
                "Path drawn. Choose a 'Use representation', then click **Compute"
                + " pseudotime**."
            )

    def send_signal_plot(self, _: "Button | None" = None):
        import plotly.express as px
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        from ...tools.cellflow import path_signal

        if self.plot_signal.description == PLOT_SIGNAL:
            use_rep = self.variable_controls["use_rep"].value
            roughness = self.variable_controls["roughness"].value
            min_snr = self.variable_controls["min_snr"].value

            df, curve, SNR = path_signal(
                self.parent.dataset.adata, use_rep, roughness, self._panel_cells()
            )
            df["index"] = df.index
            x, Y = curve.index.values, curve.values

            max_dims = 16
            ndims = min(curve.shape[1], max_dims)

            rows = cols = int(np.ceil(np.sqrt(ndims)))
            titles = [f"Dim {i + 1}. SNR: {SNR.iloc[i]:.2f}" for i in range(ndims)]
            fig = make_subplots(
                rows=rows,
                cols=cols,
                shared_xaxes=True,
                shared_yaxes=False,
                x_title="Drawn path",
                y_title="Signal",
                subplot_titles=titles,
            )

            for i in range(ndims):
                row = i // cols + 1
                col = i % cols + 1
                snr = SNR.iloc[i]
                marker_color = "blue" if snr >= min_snr else "lightgray"
                line_color = "red" if snr >= min_snr else "gray"

                scatter = px.scatter(
                    df,
                    x="drawn_path",
                    y=f"Dim {i + 1}",
                    template="simple_white",
                    hover_name="index",
                )
                scatter.update_traces(marker=dict(size=5, color=marker_color))

                for trace in scatter.data:
                    fig.add_trace(trace, row=row, col=col)

                line = go.Scattergl(
                    x=x,
                    y=Y[:, i],
                    mode="lines",
                    line_color=line_color,
                )
                fig.add_trace(line, row=row, col=col)

            fig.update_layout(showlegend=False, title=f"{use_rep} signal plot")
            self.plot_signal.description = "Close signal plot"
            self.plot_signal.button_style = "warning"
            self.plot_start.description = PLOT_START  # it replaces the start plot
            self.plot_start.button_style = "info"

        else:
            fig = None
            self.plot_signal.description = PLOT_SIGNAL
            self.plot_signal.button_style = "info"

        self.broker.publish("dplt_plot_figure_request", figure=fig)

    def _periodic_pseudotime(self) -> bool:
        """The data has a periodic pseudotime under Key added."""
        adata = self.parent.dataset.adata
        key = self.variable_controls["key_added"].value
        uns = adata.uns.get(key)
        return key in adata.obs and isinstance(uns, dict) and bool(uns.get("periodic"))

    def _counts_layer(self) -> str | None:
        """The layer :func:`~sclab.tools.cellflow.estimate_start` sums without
        ``obs["total_counts"]``: the dataset's counts layer, if it exists."""
        layer = self.parent.dataset.counts_layer
        return layer if layer in layer_keys(self.parent.dataset.adata) else None

    def _start_figure(self):
        """Log total counts along the pseudotime (as computed), the fit of
        :func:`~sclab.tools.cellflow.estimate_start` and the chosen start."""
        import plotly.graph_objects as go

        from ...tools.cellflow import estimate_start
        from ...tools.cellflow._pseudotime._pseudotime import LOG_COUNTS

        c = self.variable_controls
        key, mode = c["key_added"].value, c["start"].value
        found = estimate_start(
            self.parent.dataset.adata,
            key,
            smoothing=c["smoothing"].value,
            layer=self._counts_layer(),
        )
        offset, flip = {
            AS_DRAWN: (0.0, False),
            COUNTS_DROP: (found.offset, found.flip),
            MANUAL: (c["start_offset"].value, c["flip"].value),
        }[mode]
        title = (
            f"Total counts drop at {found.position:.3f}"
            + f" (confidence {found.confidence:.2f})"
        )
        if found.low_confidence:
            title += "<br>Drop unclear: adjust smoothing or set the start manually"
        cells, curve = found.cells, found.curve
        fig = go.Figure(
            [
                go.Scattergl(
                    x=cells[key],
                    y=cells[LOG_COUNTS],
                    mode="markers",
                    marker=dict(size=4, color="lightgray"),
                    hovertext=cells.index,
                ),
                go.Scatter(
                    x=curve.index, y=curve[LOG_COUNTS], mode="lines", line_color="red"
                ),
            ]
        )
        arrow = "\u2190" if flip else "\u2192"  # the direction of the pseudotime
        fig.add_vline(
            x=(-offset) % 1 if flip else offset,  # where it is 0, on this axis
            line_dash="dash",
            annotation_text=f"{mode}: start {arrow}",
        )
        fig.update_layout(
            template="simple_white",
            showlegend=False,
            title=title,
            xaxis_title=f"{key} (as computed)",
            yaxis_title="log1p(total counts)",
        )
        return fig

    def send_start_plot(self, _: "Button | None" = None):
        """Open (or close) the start plot (see :meth:`_start_figure`)."""
        if self.plot_start.description != PLOT_START:
            fig = None
            self.plot_start.description = PLOT_START
            self.plot_start.button_style = "info"
        elif not self._periodic_pseudotime():
            self.update_output("Compute a pseudotime on a closed path first")
            return
        else:
            fig = self._start_figure()
            self.plot_start.description = "Close start plot"
            self.plot_start.button_style = "warning"
            self.plot_signal.description = PLOT_SIGNAL  # it replaces the signal plot
            self.plot_signal.button_style = "info"
        self.broker.publish("dplt_plot_figure_request", figure=fig)

    def _redraw_start_plot(self, *_):
        if self._syncing or self.plot_start.description == PLOT_START:
            return
        if not self._periodic_pseudotime():  # e.g. another Key added
            self.send_start_plot()  # closes it
            return
        self.broker.publish("dplt_plot_figure_request", figure=self._start_figure())

    def _on_start_change(self, change: dict):
        """From "Total counts drop" to "Manual": start from the detected start."""
        if self._syncing or (change["old"], change["new"]) != (COUNTS_DROP, MANUAL):
            return
        if not self._periodic_pseudotime():
            return
        from ...tools.cellflow import estimate_start

        c = self.variable_controls
        key = c["key_added"].value
        found = estimate_start(
            self.parent.dataset.adata,
            key,
            smoothing=c["smoothing"].value,
            layer=self._counts_layer(),
        )
        c["start_offset"].value, c["flip"].value = found.offset, found.flip

    def close_signal_plot(self, *args, **kwargs):
        if self.plot_signal.description == PLOT_SIGNAL:
            return  # no signal plot open: nothing to close or redraw

        self.plot_signal.description = PLOT_SIGNAL
        self.plot_signal.button_style = "info"
        self.broker.publish("dplt_plot_figure_request", figure=None)

    def resolved_params(self, params: dict) -> dict:
        resolved = super().resolved_params(params)
        # the Order the run uses (see _order): the same record from any caller
        method, rep, dims = _order(resolved, self.parent.dataset.adata)
        resolved.update(order_rep=rep, order_dims=dims)
        if method == DRAW:
            resolved["order_method"] = DRAW
        else:
            resolved.update(order_method=AUTO_ORDER, order_auto=method)
        resolved["periodic"] = self._closed(resolved)
        for key in ("cells_selection", "order_fit_selection", "n_dims"):
            if resolved.get(key) is None:  # not recorded: histories stay as before
                resolved.pop(key, None)
        if method != PRINCIPAL_CURVE:  # only Principal curve fits a subset
            resolved.pop("order_fit_selection", None)
        # recorded unless estimate_start's default (layer=None) sums it too
        layer = self._counts_layer()
        if resolved.get("start") == COUNTS_DROP and layer not in (None, "counts"):
            resolved["layer"] = layer
        return resolved

    def tool(self, params: dict) -> str:
        return "Python · sclab.tools.cellflow.pseudotime"

    def to_code(self, params: dict) -> str:
        has_cells = params.get("cells_key") is not None or _active(
            params.get("cells_selection")
        )
        subset = {"cells": Name("cells")} if has_cells else {}
        n_dims = params.get("n_dims")
        dimensions = {} if n_dims is None else {"n_dims": n_dims}
        code = call(
            "sclab.tools.cellflow.pseudotime",
            ADATA,
            use_rep=params["use_rep"],
            t_key="drawn_path",
            t_range=(0.0, 1.0),
            **dimensions,
            min_snr=params["min_snr"],
            periodic=params["periodic"],
            method="splines",
            roughness=params["roughness"],
            key_added=params["key_added"],
            **subset,
        ) + self._start_code(params)
        cells = []
        if subset:
            cells = ["# the cells taking part", self._subset_code(params, "cells")]
        guide = params.get("guide")
        method, rep, dims = _order(params)
        if method == PRINCIPAL_CURVE:
            fit, root, is_open = {}, {}, _is_open(params)
            if params.get("order_fit_key") is not None or _active(
                params.get("order_fit_selection")
            ):
                fit = {"fit_cells": Name("fit_cells")}
                cells += [
                    "# the cells Principal curve fits its curve to",
                    self._subset_code(params, "order_fit", "fit_cells"),
                ]
            if is_open and params.get("root_key") is not None:
                root = {"root_cells": Name("root_cells")}
                cells += [
                    "# the cells where the open order starts",
                    self._subset_code(params, "root", "root_cells"),
                ]
            drawn = call(
                "sclab.tools.cellflow.drawn_path",
                ADATA,
                PRINCIPAL_CURVE_OPEN_PATH if is_open else PRINCIPAL_CURVE_PATH,
                rep,
                dims=dims,
                **subset,
                **fit,
                **root,
            )
            order = "# the cells' order: Principal curve" + (" (open)" * is_open)
            return "\n".join([*cells, order, drawn, code])
        if method == DRAW and guide is None:
            return "\n".join(
                [
                    *cells,
                    '# needs adata.obs["drawn_path"], the path drawn in the dashboard:'
                    + " it\n# cannot be regenerated from code, save it with the data"
                    + " to rerun this",
                    code,
                ]
            )
        path = AUTO if method == POLAR else guide["path"]
        chunks = [path[i : i + PATH_CHUNK] for i in range(0, len(path), PATH_CHUNK)]
        drawn = call(
            "sclab.tools.cellflow.drawn_path",
            ADATA,
            Name("path"),
            rep,
            dims=dims,
            residue_threshold=params["residue_threshold"],
            **subset,
        )
        lines = ["path = (", *(f"    {literal(c)}" for c in chunks), ")"]
        return "\n".join([*cells, "# the path drawn on the plot", *lines, drawn, code])

    @staticmethod
    def _subset_code(params: dict, prefix: str, name: str = "cells") -> str:
        """The lines setting ``name``: the mask of a subset (see ``_cells``)."""
        key, selection = params.get(f"{prefix}_key"), params.get(f"{prefix}_selection")
        if key is not None:
            values = list(params.get(f"{prefix}_values") or ())
            column = f"adata.obs[{literal(key)}]"
            keyed = f"{column}.isin({literal(values)}).to_numpy()"
        if not _active(selection):
            return f"{name} = {keyed}"
        # np.array copies: it is modified in place, and pandas 3's asarray is read-only
        lines = [*_mask_lines(selection), f"{name} = np.array(mask, dtype=bool)"]
        if key is not None:
            lines.append(f"{name} &= {keyed}")
        return "\n".join(lines)

    @staticmethod
    def _start_code(params: dict) -> str:
        """The lines setting the start of the pseudotime, after it is computed."""
        start, key = params.get("start", AS_DRAWN), params["key_added"]
        if not params["periodic"] or start == AS_DRAWN:
            return ""  # no start recorded
        smoothing = params["smoothing"]
        code, confidence = "", Name('float("nan")')
        if start == MANUAL:
            offset, flip = params["start_offset"], params["flip"]
        else:
            layer = {"layer": params["layer"]} if "layer" in params else {}
            estimate = call(
                "sclab.tools.cellflow.estimate_start",
                ADATA,
                key,
                smoothing=smoothing,
                **layer,
            )
            code = f"start = {estimate}\n"
            offset, flip = Name("start.offset"), Name("start.flip")
            confidence = Name("start.confidence")
        # the step records the same start in uns[key]["params"]["start"]
        return "\n" + code + call(
            "sclab.tools.cellflow.apply_start",
            ADATA,
            key,
            offset=offset,
            flip=flip,
            mode=start,
            smoothing=smoothing,
            confidence=confidence,
        )

    @staticmethod
    def inputs(params: dict, adata) -> list[dict]:
        method, rep, _ = _order(params)
        guide = params.get("guide")
        drawn = "drawn_path" if method == DRAW and guide is None else None
        keys = ("cells_key", "order_fit_key", "root_key")
        counts = "total_counts" if params.get("start") == COUNTS_DROP else None
        return declare(
            obsm=[params.get("use_rep"), rep],
            obs=[*(params.get(k) for k in keys), drawn, counts],
            uns=drawn,  # Draw without a guide: the path drawn before
        )

    @staticmethod
    def outputs(params: dict, adata) -> list[dict]:
        key = params.get("key_added")
        if not key:
            return []
        location = {"obs": [key], "obsm": f"{key}_path"}
        title = f"Pseudotime ({key})"
        pseudotime = {"kind": "obs_columns", "location": location, "title": title}
        # not results: the Order stage's path and the fit's residues and params
        others = declare(
            obs=["drawn_path", f"{key}_path_residue"],
            obsm=[f"{key}_path_derivative"],
            uns=["drawn_path", key],
        )
        return [pseudotime, *others]

    def function(
        self,
        use_rep: str,
        roughness: float,
        min_snr: float,
        key_added: str,
        guide: dict | None = None,
        residue_threshold: float = 1.0,
        start: str = AS_DRAWN,
        smoothing: float = 1e-4,
        start_offset: float = 0.0,
        flip: bool = False,
        cells_key: str | None = None,
        cells_values: list | tuple = (),
        cells_selection: dict | None = None,
        order_method: str = DRAW,
        order_auto: str = POLAR,
        order_rep: str | None = None,
        order_dims: list[int] | None = None,
        order_fit_key: str | None = None,
        order_fit_values: list | tuple = (),
        order_fit_selection: dict | None = None,
        order_shape: str = CLOSED,
        root_key: str | None = None,
        root_values: list | tuple = (),
        n_dims: int | None = None,
        **kwargs,
    ):
        from ...tools.cellflow import apply_start, estimate_start

        adata = self.parent.dataset.adata
        if self._widgets:  # the run replaces what they show
            self.plot_signal.description = PLOT_SIGNAL
            self.plot_signal.button_style = "info"
            self.plot_start.description = PLOT_START
            self.plot_start.button_style = "info"

        cells = self._cells_and_order(
            guide=guide,
            residue_threshold=residue_threshold,
            cells_key=cells_key,
            cells_values=cells_values,
            cells_selection=cells_selection,
            order_method=order_method,
            order_auto=order_auto,
            order_rep=order_rep,
            order_dims=order_dims,
            order_fit_key=order_fit_key,
            order_fit_values=order_fit_values,
            order_fit_selection=order_fit_selection,
            order_shape=order_shape,
            root_key=root_key,
            root_values=root_values,
        )
        periodic = adata.uns["drawn_path"]["path_is_closed"]

        self.output.clear_output(wait=True)
        with capture(self.output):
            fit = dict(
                use_rep=use_rep,
                t_key="drawn_path",
                t_range=(0.0, 1.0),
                n_dims=n_dims,
                min_snr=min_snr,
                periodic=periodic,
                method="splines",
                roughness=roughness,
            )
            self._fit_stage(adata, fit, key_added, cells)
        confidence, message = float("nan"), ""
        if periodic and start == COUNTS_DROP:
            found = estimate_start(
                adata, key_added, smoothing=smoothing, layer=self._counts_layer()
            )
            start_offset, flip, confidence = found.offset, found.flip, found.confidence
            message = f"Start: total counts drop, confidence {confidence:.2f}"
            if found.low_confidence:
                message += ". Drop unclear: adjust smoothing or set the start manually"
        if periodic and start != AS_DRAWN:  # as the generated code
            apply_start(
                adata,
                key_added,
                start_offset,
                flip,
                mode=start,
                smoothing=smoothing,
                confidence=confidence,
            )

        self.parent.dataset.clear_selected_rows()
        self.broker.publish("ctrl_data_key_value_change_request", use_rep)
        self.broker.publish(
            "dset_metadata_change", self.parent.dataset.metadata, key_added
        )
        if not self._widgets:
            return

        self.send_fitted_pseudotime_plot()
        self.update_output(message)

    def _cells_and_order(
        self,
        guide,
        residue_threshold,
        cells_key,
        cells_values,
        order_method,
        order_auto,
        order_rep,
        order_dims,
        order_fit_key,
        order_fit_values,
        order_shape,
        root_key,
        root_values,
        cells_selection=None,
        order_fit_selection=None,
        **_,
    ) -> NDArray | None:
        """Stages Cells and Order of a run (and of :meth:`preview_order`): sets
        ``obs["drawn_path"]`` and ``uns["drawn_path"]`` (Draw without a
        guide: those already in the data) and the curves of
        :meth:`panel_state`, and clears ``fit_preview``. Returns the cells
        taking part (None: all)."""
        from ...tools.cellflow._drawn_path import _start_at

        adata = self.parent.dataset.adata
        self._register_selection(cells_selection)
        cells = _cells(
            adata,
            {
                "cells_key": cells_key,
                "cells_values": cells_values,
                "cells_selection": cells_selection,
            },
        )
        self.loop_fit = self.path_fit = self.polar_fit = self.fit_preview = None
        method, rep, dims = _order(
            {
                "guide": guide,
                "order_method": order_method,
                "order_auto": order_auto,
                "order_rep": order_rep,
                "order_dims": order_dims,
            },
            adata,
        )
        if method == PRINCIPAL_CURVE:
            self._register_selection(order_fit_selection)
            fit = {
                "order_fit_key": order_fit_key,
                "order_fit_values": order_fit_values,
                "order_fit_selection": order_fit_selection,
            }
            fit = _cells(adata, fit, "order_fit")
            is_open = order_shape == OPEN
            path = PRINCIPAL_CURVE_OPEN_PATH if is_open else PRINCIPAL_CURVE_PATH
            self._order_stage(adata, path, rep, dims, None, cells, fit)
            if is_open and root_key is not None:  # after Order: not refitted
                root = {"root_key": root_key, "root_values": root_values}
                root = _cells(adata, root, "root")
                position, flipped = _start_at(adata.obs["drawn_path"], root)
                adata.obs["drawn_path"] = position  # as drawn_path(root_cells=...)
                if flipped:
                    curve = self.path_fit["curve"][::-1]
                    self.path_fit = {**self.path_fit, "curve": curve}
        elif method == POLAR or guide is not None:  # else: obs["drawn_path"]
            path = AUTO if method == POLAR else guide["path"]
            self._order_stage(adata, path, rep, dims, residue_threshold, cells)
        return cells

    def _register_selection(self, selection: dict | None):
        """As a replay of Keep does (see ``ProcessorCore._recorded_selection_mask``):
        store the selection's shape and mask under their ids, for the code
        export, and warn if it matches other than its recorded ``n`` cells."""
        if _active(selection):
            self.parent._recorded_selection_mask(
                **_selection(selection), n=selection.get("n")
            )

    def _cached(self, stage: str, key: tuple):
        """The outputs of the last run of ``stage`` if its inputs were ``key``
        (ending in their digest: None, not hashable, is never cached)."""
        cached = self._stage_cache.get(stage)
        if key[-1] is None or cached is None or cached[0] != key:
            return None
        return cached[1]

    def _order_stage(self, adata, path, rep, dims, residue_threshold, cells, fit=None):
        """Order: ``obs["drawn_path"]`` and ``uns["drawn_path"]``, as
        :func:`~sclab.tools.cellflow.drawn_path` sets them; reused while its
        inputs are the same (e.g. a run changing only Fit or Start). ``fit``:
        Principal curve's fit subset (its ``residue_threshold``: None, unused),
        whose curve it keeps in ``loop_fit`` (Open: ``path_fit``; Polar's:
        ``polar_fit``; see :meth:`panel_state`)."""
        from ...tools.cellflow._drawn_path import _drawn_path

        coords = adata.obs[dims] if rep is None else adata.obsm[rep]
        mask = () if cells is None else cells
        digest = _digest(coords, mask, () if fit is None else fit)
        key = (path, rep, tuple(dims), residue_threshold, digest)
        if (cached := self._cached("order", key)) is not None:
            values, uns, self.loop_fit, self.path_fit, self.polar_fit = cached
            adata.obs["drawn_path"] = values
            adata.uns["drawn_path"] = dict(uns)
            return
        if path == PRINCIPAL_CURVE_PATH:
            loop = _drawn_path(adata, path, rep, dims, cells=cells, fit_cells=fit)[1]
            self.loop_fit = {
                "rep": rep,
                "columns": list(dims),  # the curve's: order_dims
                "plane": [dims[i] for i in loop.plane],
                "dims": [dims[i] for i in loop.dims],
                "centre": loop.centre.tolist(),
                "axes": loop.axes.tolist(),
                "curve": loop.curve.tolist(),
                "hole": loop.hole,
                "n_holes": loop.n_holes,
            }
        elif path == PRINCIPAL_CURVE_OPEN_PATH:
            jobs = self.broker.jobs
            progress = self._progress or (lambda i, n: jobs.progress(i / n))
            fitted = _drawn_path(
                adata, path, rep, dims, cells=cells, fit_cells=fit, progress=progress
            )[1]
            self.path_fit = {
                "rep": rep,
                "columns": list(dims),  # the curve's: order_dims
                "dims": [dims[i] for i in fitted.dims],
                "curve": fitted.curve.tolist(),
                "init": fitted.init,
            }
        else:
            polar = _drawn_path(adata, path, rep, dims, residue_threshold, cells)[1]
            if path == AUTO:
                self.polar_fit = {
                    "rep": rep,
                    "columns": list(dims),
                    "centre": polar.centre,
                    "curve": polar.curve,
                    # as periodic_parameter: arctan2(y, x) around the centre
                    "zero_angle": [1.0, 0.0],
                    "direction": "counterclockwise",
                }
        values = adata.obs["drawn_path"].to_numpy().copy()
        uns = dict(adata.uns["drawn_path"])
        fits = self.loop_fit, self.path_fit, self.polar_fit
        self._stage_cache["order"] = key, (values, uns, *fits)

    def _fit_stage(self, adata, fit: dict, key_added: str, cells):
        """Fit: :func:`~sclab.tools.cellflow.pseudotime` with ``fit`` (its
        arguments); reused while its inputs are the same (e.g. a run
        changing only Start, which applies to the pseudotime as computed)."""
        from copy import deepcopy

        from ...tools.cellflow import pseudotime

        X, t = adata.obsm[fit["use_rep"]], adata.obs["drawn_path"]
        key = (*fit.items(), _digest(X, t, () if cells is None else cells))
        obs = [key_added, f"{key_added}_path_residue"]
        obsm = [f"{key_added}_path", f"{key_added}_path_derivative"]
        if (cached := self._cached("fit", key)) is not None:
            for k, v in zip(obs + obsm, cached[:-1]):
                (adata.obs if k in obs else adata.obsm)[k] = v
            adata.uns[key_added] = deepcopy(cached[-1])
            return
        pseudotime(adata, key_added=key_added, cells=cells, **fit)
        outputs = (
            *(adata.obs[k].to_numpy().copy() for k in obs),
            *(adata.obsm[k] for k in obsm),  # replaced, not modified, by apply_start
            deepcopy(adata.uns[key_added]),
        )
        self._stage_cache["fit"] = key, outputs

    def send_fitted_pseudotime_plot(self, *args, **kwargs):
        from ...tools.cellflow import pseudotime_curve

        use_rep = self.variable_controls["use_rep"].value
        key_added = self.variable_controls["key_added"].value

        curve = pseudotime_curve(self.parent.dataset.adata, key_added)
        # named as the plotted data's columns, which the plotter picks the axes of
        data = curve.set_axis(self.parent.dataset.data.columns, axis=1)
        self.broker.publish(
            "dplt_add_data_as_line_trace_request",
            use_rep,
            data,
            name=key_added,
            line_color="red",
        )

    def _panel_cells(self) -> NDArray | None:
        """The cells taking part, as the panel's Subset by and Categories set
        them (None: all)."""
        c = self.variable_controls
        keys = ("cells_key", "cells_values", "cells_selection")
        params = {k: c[k].value for k in keys}
        adata = self.parent.dataset.adata
        if params["cells_key"] is not None and params["cells_key"] not in adata.obs:
            return None
        return _cells(adata, params)

    def _on_cells_change(self, *_):
        if self._syncing:
            return
        self.close_signal_plot()
        if hasattr(self, "drawn_path"):  # the drawing's preview, of these cells
            self._assign_drawn_path_values()

    def _assign_drawn_path_values(self, *args, **kwargs):
        from ...tools.cellflow._drawn_path import filter_by_residue

        dataset = self.parent.dataset
        residue_threshold = self.variable_controls["residue_threshold"].value
        position, residue = self.drawn_path, self.drawn_path_residue
        if (cells := self._panel_cells()) is not None:  # as drawn_path(cells=...)
            position, residue = position.where(cells), residue.where(cells)
        drawn_path = filter_by_residue(position, residue, residue_threshold)

        selected: NDArray = drawn_path.notna().values
        if selected.any():
            dataset.selected_rows = dataset.row_names[selected]
        else:
            dataset.selected_rows = None

        publish_change = "drawn_path" not in dataset._metadata
        dataset._metadata["drawn_path"] = drawn_path.clip(0, 1)
        if publish_change:
            self.broker.publish("dset_metadata_change", dataset.metadata)

    def _plot_guide(self, path: str) -> dict | None:
        """The guide (see the class doc) of ``path`` drawn on the plot now: on
        its x and y axes, or its first 2 columns for "auto". None where the
        plotted coordinates are not a basis's columns (a rotated plot)."""
        controls = self.parent.plotter.controls
        key = self.parent.dataset._selected_data_key
        if not key or controls.rotate_steps.value:
            return None
        columns = self.parent.dataset.data.columns
        if path == AUTO:
            dims = list(columns[:2])
        else:
            dims = [d.value for d in controls.selected_axes.children[:2]]
        if key == "metadata":  # obs columns
            return {"path": path, "basis": None, "dims": dims}
        dims = [int(columns.get_loc(d)) for d in dims]
        return {"path": path, "basis": key, "dims": dims}

    def _automatic_periodic_path_drawing(self, *args, **kwargs):
        import plotly.graph_objects as go

        from ...tools.cellflow._drawn_path import auto_path

        data_points_array = self.parent.plotter.data_for_plot.values[:, :2]
        cells = self._panel_cells()  # fitted around these, as the run's
        T, P = auto_path(data_points_array[slice(None) if cells is None else cells])

        X = data_points_array[:, 0] + 1j * data_points_array[:, 1]
        self._compute_drawn_path(T, X, P, path_is_closed=True)
        self.variable_controls["guide"].value = self._plot_guide(AUTO)
        self._assign_drawn_path_values()
        line = go.Scattergl(x=P.real, y=P.imag, mode="lines", line_color="black")
        self.broker.publish("dplt_add_trace_request", trace=line)

    def _compute_drawn_path(
        self,
        time_points: NDArray[floating],
        data_points: NDArray[floating],
        path_points: NDArray[floating],
        path_is_closed: bool,
    ):
        from ...tools.cellflow._drawn_path import project_on_path

        dataset = self.parent.dataset
        self.drawn_path, self.drawn_path_residue = project_on_path(
            time_points, data_points, path_points, dataset._metadata.index
        )

        dataset.adata.uns["drawn_path"] = dict(
            t_range=[0.0, 1.0],
            periodic=path_is_closed,
            path_is_closed=path_is_closed,
        )
        self.refresh()

    def dplt_soft_path_computed_callback(
        self,
        time_points: NDArray[floating],
        data_points: NDArray[floating],
        path_points: NDArray[floating],
        path_is_closed: bool,
        path: str | None = None,
    ):
        import plotly.graph_objects as go

        self._compute_drawn_path(time_points, data_points, path_points, path_is_closed)
        guide = None if path is None else self._plot_guide(path)
        self.variable_controls["guide"].value = guide
        self._assign_drawn_path_values()
        line = go.Scattergl(
            x=path_points.real, y=path_points.imag, mode="lines", line_color="black"
        )
        self.broker.publish("dplt_add_trace_request", trace=line)
