from sclab.dataset.processor import ProcessorCore, schema
from sclab.dataset.processor._codegen import ADATA, call
from sclab.dataset.processor.step import ProcessorStepBase
from sclab.dataset.processor.step._step import declare
from sclab.tools.doublet_detection import combine_doublets
from sclab.tools.doublet_detection._combine import (
    DOUBLET_METHODS,
    RULES,
    available_doublet_calls,
)

KEY = "doublet"
LABEL = f"{KEY}_label"

# the methods whose calls are in adata.obs: options, and the default
CALLS = schema.Source(
    lambda step, params: tuple(available_doublet_calls(step.parent.dataset.adata)),
    "DoubletCalls",
)


def _any_calls(step, params: dict) -> bool:
    """A detection method was run: the controls are enabled."""
    return bool(available_doublet_calls(step.parent.dataset.adata))


def _n_doublets(step) -> int:
    obs = step.parent.dataset.adata.obs
    return int((obs[LABEL] == "doublet").sum()) if LABEL in obs else 0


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
    through the same ``filter_rows`` step as the "Drop selected" button, so
    it is recorded in the step history and in the generated code.

    Its controls are disabled, with the reason shown, until a detection
    method has run (a ``{method}_label`` column exists).
    """

    parent: ProcessorCore
    name: str = "combine_doublets"
    description: str = "Combine Doublet Calls"
    title = "Combine doublet calls"
    short_label = "Combine"
    hidden = True  # shown in the Doublet Detection panel
    lazy_ok = True  # combines obs columns (Drop doublets needs X loaded)
    run_button_description = "Combine"
    params = [
        schema.Choice("rule", "Rule", RULES, "any", enabled=_any_calls),
        # those run; new ones are selected, the others kept
        schema.Choice(
            "methods",
            "Methods",
            CALLS,
            CALLS,
            multiple=True,
            rows=len(DOUBLET_METHODS),
            select_new=True,
            enabled=_any_calls,
        ),
    ]
    actions = [
        schema.Action(
            "drop_doublets",
            "Drop doublets",
            enabled=lambda step, params: (
                _any_calls(step, params) and _n_doublets(step) > 0
            ),
            tooltip=lambda step, params: (
                f"Remove the {n} cells called doublet"
                if (n := _n_doublets(step))
                else f"No doublets: no {LABEL!r} column yet or no cell is called one"
            ),
            style="danger",
        )
    ]

    @property
    def drop_button(self):
        return self.action_buttons["drop_doublets"]

    def make_controls(self):
        from ipywidgets import HTML

        self.controls_list.insert(0, HTML("<b>Combine calls</b>"))
        super().make_controls()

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

    def drop_doublets(self):
        n = _n_doublets(self)
        # as "Drop selected" with a column filter, so it replays and emits code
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
        self._sync_params()  # its refresh, which adds the new method, is deferred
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

    @staticmethod
    def inputs(params: dict, adata) -> list[dict]:
        return declare(obs=[f"{m}_label" for m in params.get("methods") or ()])

    @staticmethod
    def outputs(params: dict, adata) -> list[dict]:
        location = {"obs": [LABEL, f"{KEY}_n_calls"]}
        title = f"Combined doublet calls ({params.get('rule', 'any')})"
        calls = {"kind": "obs_columns", "location": location, "title": title}
        return [calls, {"location": {"uns": KEY}}]  # its params

    def function(self, methods: tuple[str, ...], rule: str = "any"):
        combine_doublets(
            self.parent.dataset.adata, methods=list(methods), rule=rule, key_added=KEY
        )
        self.broker.publish("dset_metadata_change", self.parent.dataset.metadata, LABEL)
