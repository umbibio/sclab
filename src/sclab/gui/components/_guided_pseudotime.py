from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from numpy import floating
from numpy.typing import NDArray

from sclab._io import LOAD_FIRST, _lazy_store
from sclab.dataset.processor import ProcessorCore, schema
from sclab.dataset.processor._codegen import ADATA, Name, call, literal
from sclab.dataset.processor.step import ProcessorStepBase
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


def _guide_problem(adata, guide) -> str | None:
    """Why ``guide`` (see GuidedPseudotime) cannot be used on ``adata``, or None."""
    if not isinstance(guide, dict) or not isinstance(guide.get("path"), str):
        return "The path must be a dict with 'path', 'basis' and 'dims'"
    basis, dims = guide.get("basis"), guide.get("dims", (0, 1))
    if not isinstance(dims, (list, tuple)) or len(dims) != 2:
        return "The path needs 2 'dims'"
    if basis is None:
        missing = [d for d in dims if not isinstance(d, str) or d not in adata.obs]
        if missing:
            return f"No obs column {missing[0]!r} to draw the path on"
    elif not isinstance(basis, str) or basis not in adata.obsm:
        return f"No representation {basis!r} to draw the path on"
    elif not all(
        isinstance(d, int) and 0 <= d < adata.obsm[basis].shape[1] for d in dims
    ):
        return f"'dims' must be 2 column positions of {basis!r}"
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
    """

    parent: ProcessorCore
    name: str = "guided_pseudotime"
    description: str = "Guided Pseudotime"
    lazy_ok = True  # reads obs and obsm only (but see validate: Total counts drop)
    title = "Guided pseudotime"

    run_button_description = "Compute pseudotime"
    params = [
        schema.Float(
            "residue_threshold", "Filter by distance", 1.0, min=0.001, max=1.0, log=True
        ),
        schema.Choice(
            "use_rep",
            "Use representation",
            schema.ObsmKeys(),
            schema.ObsmKeys(prefer="X_pca"),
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

    def __init__(self, parent: ProcessorCore) -> None:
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
            self.status,
            self.plot_fitted_pseudotime_curve,
            self.output,
        ]
        super().make_controls()

    def validate(self, params: dict) -> str | None:
        adata = self.parent.dataset.adata
        if params.get("use_rep") not in adata.obsm:
            return "Choose a 'Use representation'"
        if self._widgets and self.start_drawing_button.description != START_DRAWING:
            return "Finish drawing first"
        guide = params.get("guide")
        if guide is not None:
            if (problem := _guide_problem(adata, guide)) is not None:
                return problem
            closed = _path_closed(guide["path"])
        elif "drawn_path" not in adata.uns or "drawn_path" not in adata.obs:
            return "Draw a path first (Start drawing or Automatic drawing)"
        else:
            closed = adata.uns["drawn_path"]["path_is_closed"]
        if params.get("start", AS_DRAWN) != AS_DRAWN and not closed:
            return "The path is open: choose Start 'As drawn'"
        if (  # it sums the counts layer, still in the store
            params.get("start") == COUNTS_DROP
            and "total_counts" not in adata.obs
            and _lazy_store(adata) is not None
        ):
            return LOAD_FIRST
        return None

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

            df, curve, SNR = path_signal(self.parent.dataset.adata, use_rep, roughness)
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
        from ...tools.cellflow._drawn_path import path_is_closed

        resolved = super().resolved_params(params)
        guide = resolved.get("guide")
        if guide is not None:
            resolved["periodic"] = path_is_closed(guide["path"])
        else:
            uns = self.parent.dataset.adata.uns
            resolved["periodic"] = uns["drawn_path"]["path_is_closed"]
        # recorded unless estimate_start's default (layer=None) sums it too
        layer = self._counts_layer()
        if resolved.get("start") == COUNTS_DROP and layer not in (None, "counts"):
            resolved["layer"] = layer
        return resolved

    def tool(self, params: dict) -> str:
        return "Python · sclab.tools.cellflow.pseudotime"

    def to_code(self, params: dict) -> str:
        code = call(
            "sclab.tools.cellflow.pseudotime",
            ADATA,
            use_rep=params["use_rep"],
            t_key="drawn_path",
            t_range=(0.0, 1.0),
            min_snr=params["min_snr"],
            periodic=params["periodic"],
            method="splines",
            roughness=params["roughness"],
            key_added=params["key_added"],
        ) + self._start_code(params)
        guide = params.get("guide")
        if guide is None:
            return (
                '# needs adata.obs["drawn_path"], the path drawn in the dashboard: it\n'
                "# cannot be regenerated from code, save it with the data to rerun this\n"
                + code
            )
        path = guide["path"]
        chunks = [path[i : i + PATH_CHUNK] for i in range(0, len(path), PATH_CHUNK)]
        drawn = call(
            "sclab.tools.cellflow.drawn_path",
            ADATA,
            Name("path"),
            guide["basis"],
            dims=list(guide["dims"]),
            residue_threshold=params["residue_threshold"],
        )
        lines = ["path = (", *(f"    {literal(c)}" for c in chunks), ")"]
        return "\n".join(["# the path drawn on the plot", *lines, drawn, code])

    @staticmethod
    def _start_code(params: dict) -> str:
        """The lines setting the start of the pseudotime, after it is computed."""
        start, key = params.get("start", AS_DRAWN), params["key_added"]
        smoothing = params.get("smoothing", 1e-4)  # absent in older histories
        code, confidence = "", Name('float("nan")')
        if not params["periodic"] or start == AS_DRAWN:
            offset, flip = 0.0, False
        elif start == MANUAL:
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
    def outputs(params: dict, adata) -> list[dict]:
        key = params.get("key_added")
        location = {"obs": [key], "obsm": f"{key}_path"}
        title = f"Pseudotime ({key})"
        return [{"kind": "obs_columns", "location": location, "title": title}]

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
        **kwargs,
    ):
        from ...tools.cellflow import (
            apply_start,
            drawn_path,
            estimate_start,
            pseudotime,
        )

        adata = self.parent.dataset.adata
        if self._widgets:  # the run replaces what they show
            self.plot_signal.description = PLOT_SIGNAL
            self.plot_signal.button_style = "info"
            self.plot_start.description = PLOT_START
            self.plot_start.button_style = "info"

        if guide is not None:  # the positions the drawing previewed
            drawn_path(adata, residue_threshold=residue_threshold, **guide)
        periodic = adata.uns["drawn_path"]["path_is_closed"]

        self.output.clear_output(wait=True)
        with capture(self.output):
            pseudotime(
                adata=adata,
                use_rep=use_rep,
                t_key="drawn_path",
                t_range=(0.0, 1.0),
                min_snr=min_snr,
                periodic=periodic,
                method="splines",
                roughness=roughness,
                key_added=key_added,
            )
        confidence, message = float("nan"), ""
        if not periodic or start == AS_DRAWN:
            start_offset, flip = 0.0, False
        elif start == COUNTS_DROP:
            found = estimate_start(
                adata, key_added, smoothing=smoothing, layer=self._counts_layer()
            )
            start_offset, flip, confidence = found.offset, found.flip, found.confidence
            message = f"Start: total counts drop, confidence {confidence:.2f}"
            if found.low_confidence:
                message += ". Drop unclear: adjust smoothing or set the start manually"
        apply_start(  # 0, False: the pseudotime as computed, only recorded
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

    def _assign_drawn_path_values(self, *args, **kwargs):
        from ...tools.cellflow._drawn_path import filter_by_residue

        dataset = self.parent.dataset
        residue_threshold = self.variable_controls["residue_threshold"].value
        drawn_path = filter_by_residue(
            self.drawn_path, self.drawn_path_residue, residue_threshold
        )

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
        T, P = auto_path(data_points_array)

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
