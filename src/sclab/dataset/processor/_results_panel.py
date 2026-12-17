from ipywidgets import Box, Dropdown, Layout, Stack, VBox, link

from sclab.event import EventBroker, EventClient
from sclab.utils import LazyOutput, set_options_keep_value

from ._history import UNS_KEY

# Create a layout with a bottom border to act as the horizontal line
hr_layout = Layout(
    border="1px solid black",  # 1px width, solid style, black color
    margin="10px 0",  # Add margin for spacing above and below
    width="100%",  # Extend the line across the full width
)

# Create a Box widget with the styled layout
hr = Box(layout=hr_layout)


class _Results:
    namespace: str
    # optional show_when(*path): see ResultsPanel.show_when


class StepViews(VBox):
    """The views of one step's results (see :mod:`.viewers`), one at a time."""

    def __init__(self, step: str):
        self.namespace = step
        self.views: list = []  # (meta, view), as viewers.call gives them
        self.selector = Dropdown(description="View")
        # "table_output": the dashboard's Keep tables setting applies to it
        self.table_output = LazyOutput(self._render)
        self._syncing = False
        self.selector.observe(self._selected, "value")
        super().__init__([self.selector, self.table_output])

    def set_views(self, views: list) -> None:
        """Show ``views``; the last one (the latest run's) is selected."""
        self.views = views
        self._syncing = True  # render once, with the new options
        try:
            self.selector.options = [(m["label"], i) for i, (m, _) in enumerate(views)]
            self.selector.value = len(views) - 1 if views else None
        finally:
            self._syncing = False
        self.table_output.invalidate()

    def show_when(self, *path):
        self.table_output.show_when(*path)

    def _selected(self, change):
        if not self._syncing:
            self.table_output.invalidate()

    def _render(self) -> list[dict]:
        from .viewers import bundles

        if self.selector.value is None:
            return [{"text/markdown": "*No results to show.*"}]
        return bundles(self.views[self.selector.value][1])


class ResultsPanel(VBox, EventClient):
    available_results: Dropdown
    results_stack: Stack

    events: list[str] = [
        # "rslt_add_result",
        # "rslt_remove_result",
    ]

    def __init__(
        self,
        broker: EventBroker,
    ):
        EventClient.__init__(self, broker)

        self.available_results = Dropdown(options={}, description="Category")
        self.results_stack = Stack([])
        self._path = ()  # where this panel is shown, see show_when
        self._view_pages: dict[str, StepViews] = {}  # by step, see sync_views
        self._views_key = None

        link(
            (self.available_results, "value"),
            (self.results_stack, "selected_index"),
        )

        VBox.__init__(
            self,
            [
                self.available_results,
                hr,
                self.results_stack,
            ],
            # layout=Layout(
            #     width="100%",
            #     grid_template_columns="150px auto",
            #     grid_template_areas=""" "available-results selected-results_stack" """,
            #     border="0px solid black",
            # ),
        )

    def show_when(self, *path) -> None:
        """Results are shown while ``path`` shows this panel and they are selected."""
        self._path = path
        for results in self.results_stack.children:
            self._show_when(results)

    def _show_when(self, results: _Results) -> None:
        if self._path and hasattr(results, "show_when"):
            results.show_when(*self._path, (self.results_stack, results))

    def add_result(self, results: _Results):
        current_stack = list(self.results_stack.children)
        namespace = results.namespace

        options: dict[str, int] = self.available_results.options
        options = options.copy()
        idx = options.get(namespace, len(options))
        options[namespace] = idx

        if len(current_stack) < idx + 1:
            current_stack.append(results)
        else:
            current_stack[idx] = results

        self.results_stack.children = tuple(current_stack)
        self._show_when(results)
        set_options_keep_value(self.available_results, options)
        if self.available_results.value is None:
            self.available_results.value = idx

    def remove_result(self, name: str):
        options: dict[str, int] = self.available_results.options
        options = options.copy()
        idx = options.pop(name)

        current_stack = list(self.results_stack.children)
        current_stack.pop(idx)

        current_selection = self.results_stack.selected_index
        if (
            current_selection is not None
            and current_selection > 0
            and current_selection == idx
        ):
            idx = current_selection - 1
            self.results_stack.selected_index = idx

        self.results_stack.children = tuple(current_stack)
        set_options_keep_value(self.available_results, options)
        self.available_results.value = idx

    def sync_views(self, adata, steps: dict) -> None:
        """Show the steps' results views (see :mod:`.viewers`), one category
        per step. The viewers are called again only when the history or the
        results changed."""
        from .viewers import call, candidates

        pairs = candidates(adata, steps)
        history = adata.uns.get(UNS_KEY, {}).get("history")  # its JSON text
        key = (history, [(r["id"], r["history"], v.step, v.name) for r, v in pairs])
        if key == self._views_key:
            return
        self._views_key = key
        by_step: dict[str, list] = {step: [] for step in self._view_pages}
        for meta, view in call(adata, pairs):
            by_step.setdefault(meta["step"], []).append((meta, view))
        for step, views in by_step.items():
            if step not in self._view_pages:
                self._view_pages[step] = StepViews(step)
                self.add_result(self._view_pages[step])
            self._view_pages[step].set_views(views)
