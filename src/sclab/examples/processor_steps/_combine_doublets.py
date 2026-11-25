from ipywidgets import HTML, Button, Dropdown, SelectMultiple

from sclab.dataset.processor import Processor
from sclab.dataset.processor._codegen import ADATA, call
from sclab.dataset.processor.step import ProcessorStepBase
from sclab.tools.doublet_detection import combine_doublets
from sclab.tools.doublet_detection._combine import (
    DOUBLET_METHODS,
    RULES,
    available_doublet_calls,
)

KEY = "doublet"
LABEL = f"{KEY}_label"


class CombineDoublets(ProcessorStepBase):
    """The "Combine calls" area of the Doublet Detection step.

    A hidden step: not in the step list, its controls are shown below the
    Doublet Detection step's Run button (see :class:`DoubletDetection`), which
    also runs it after each successful detection run. It stays a step of its
    own, "Combine Doublet Calls", so that each combine is its own history
    entry and ``combine_doublets(...)`` call, and histories saved when it was
    a standalone step replay unchanged.

    Adds ``doublet_label`` (``"singlet"`` / ``"doublet"``) and
    ``doublet_n_calls`` (in how many of the selected methods the cell is a
    doublet) to ``adata.obs``: a cell is a doublet if any / more than half /
    all of the selected methods called it one.

    "Drop doublets" removes the cells with ``doublet_label == "doublet"``
    through the same ``filter_rows`` step as the "Drop Selected" button, so
    it is recorded in the step history and in the generated code.

    Its controls are disabled, with the reason shown, until a detection
    method has run (a ``{method}_label`` column exists).
    """

    parent: Processor
    name: str = "combine_doublets"
    description: str = "Combine Doublet Calls"
    run_button_description = "Combine"

    def __init__(self, parent: Processor) -> None:
        available = tuple(available_doublet_calls(parent.dataset.adata))
        variable_controls = dict(
            rule=Dropdown(options=RULES, value="any", description="Rule"),
            methods=SelectMultiple(
                options=available,
                value=available,
                rows=len(DOUBLET_METHODS),
                description="Methods",
            ),
        )
        self.drop_button = Button(description="Drop doublets", button_style="danger")
        super().__init__(
            parent=parent, fixed_params={}, variable_controls=variable_controls
        )
        self.drop_button.on_click(self.guarded(self._drop))

    def make_controls(self):
        # below the Combine button; the base adds the button to the locked controls
        at = self.controls_list.index(self.run_button) + 1
        self.controls_list.insert(at, self.drop_button)
        self.controls_list.insert(0, HTML("<b>Combine calls</b>"))
        super().make_controls()

    def sync_methods(self):
        """Methods options: those run. New ones are selected, the others kept."""
        control = self.variable_controls["methods"]
        available = tuple(available_doublet_calls(self.parent.dataset.adata))
        if available == control.options:
            return
        keep = {*control.value, *(m for m in available if m not in control.options)}
        with control.hold_sync():
            control.options = available
            control.value = tuple(m for m in available if m in keep)

    def validate(self, params: dict) -> str | None:
        obs = self.parent.dataset.adata.obs
        methods = params.get("methods") or ()
        if not available_doublet_calls(self.parent.dataset.adata):
            return "Run a detection method first"
        if not methods:
            return "Choose at least one method"
        if missing := [m for m in methods if f"{m}_label" not in obs]:
            return f"No doublet calls for {', '.join(missing)}"
        return None

    def _refresh(self, *_, **__):
        self.sync_methods()  # also after a reload or a dropped column
        super()._refresh()
        none_run = not self.variable_controls["methods"].options
        for control in self.variable_controls.values():
            self.broker.jobs.set_disabled(control, none_run)
        obs = self.parent.dataset.adata.obs
        n = int((obs[LABEL] == "doublet").sum()) if LABEL in obs else 0
        button = self.drop_button
        button.tooltip = (
            f"Remove the {n} cells called doublet"
            if n
            else f"No doublets: no {LABEL!r} column yet or no cell is called one"
        )
        self.broker.jobs.set_disabled(button, n == 0 or none_run)

    def _drop(self, *_):
        adata = self.parent.dataset.adata
        n = int((adata.obs[LABEL] == "doublet").sum())
        # as "Drop Selected" with a column filter, so it replays and emits code
        self.parent.steps["filter_rows"].run(
            filters={LABEL: {"isin": ["doublet"]}}, n=n, drop=True
        )

    def run_after_detection(self):
        """Combine with the current rule and methods; skipped if they are invalid.

        Called by the Doublet Detection step when its run ends, on the main
        thread and inside its batch: one render for both. :meth:`run` would be
        refused while the detection's background job ends, so this drives the
        run itself; it yields no work, combining inline.
        """
        self.sync_methods()  # its refresh, which adds the new method, is deferred
        if self.validate(self._control_params()) is None:
            for _ in self._run({}):
                pass

    def to_code(self, params: dict) -> str:
        return call(
            "sclab.tools.doublet_detection.combine_doublets",
            ADATA,
            methods=list(params["methods"]),
            rule=params["rule"],
            key_added=KEY,
        )

    def function(self, methods: tuple[str, ...], rule: str = "any"):
        combine_doublets(
            self.parent.dataset.adata, methods=list(methods), rule=rule, key_added=KEY
        )
        self.broker.publish("dset_metadata_change", self.parent.dataset.metadata, LABEL)
