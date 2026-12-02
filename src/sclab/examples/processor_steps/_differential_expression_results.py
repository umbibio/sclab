"""The results panel of the Differential Expression step (dashboard only)."""

from html import escape
from typing import Any

import itables
import pandas as pd
from ipywidgets import Button, Dropdown, HBox, VBox

from sclab.dataset import SCLabDataset
from sclab.utils import LazyOutput
from sclab.utils._widgets import Download

from ._differential_expression import XLSX, excel_bytes, is_de_result


class DifferentialExpressionResults(VBox):
    """Results panel for the tables of :func:`sclab.tools.de`.

    Lists the ``adata.uns`` entries holding ``{"params", "table"}``. For the
    selected analysis it shows the table filtered by contrast (and cell
    identity, if the analysis has one), its parameters, and exports it to
    Excel: one sheet per contrast plus a params sheet.
    """

    dataset: SCLabDataset
    result_selector: Dropdown
    contrast_selector: Dropdown
    identity_selector: Dropdown
    table_output: LazyOutput
    namespace: str = "differential_expression"

    def __init__(self, dataset: SCLabDataset):
        self.dataset = dataset
        self.result_selector = Dropdown(description="Analysis")
        self.contrast_selector = Dropdown(options=("all",), description="Contrast")
        self.identity_selector = Dropdown(options=("all",), description="Identity")
        self.export_button = Button(description="Export Excel", icon="download")
        self.export_button.on_click(self.export)
        self.download = Download()
        # tens of MB for all contrasts: built only while shown, see show_when
        self.table_output = LazyOutput(self._table)
        self._table_key = None
        self._syncing = False

        # _update_selectors first: _update_table then sees the new options
        self.result_selector.observe(self._update_selectors, "value")
        for selector in (
            self.result_selector,
            self.contrast_selector,
            self.identity_selector,
        ):
            selector.observe(self._update_table, "value")

        super().__init__(
            [
                self.result_selector,
                HBox([self.contrast_selector, self.identity_selector]),
                self.export_button,
                self.download,
                self.table_output,
            ]
        )

        self.sync_results_list()

    def sync_results_list(self, focus_result: str | None = None):
        uns: dict[str, Any] = self.dataset.adata.uns
        current_selection = self.result_selector.value
        new_options = tuple(k for k, v in uns.items() if is_de_result(v))

        if focus_result is not None and focus_result in new_options:
            current_selection = focus_result
        elif current_selection not in new_options:
            current_selection = None

        self.result_selector.options = new_options
        self.result_selector.value = current_selection
        self._update_selectors()

    def show_when(self, *path):
        self.table_output.show_when(*path)

    def _entry(self) -> dict | None:
        uns: dict[str, Any] = self.dataset.adata.uns
        return uns.get(self.result_selector.value)

    def _update_selectors(self, *args, **kwargs):
        entry = self._entry()
        table = entry["table"] if entry is not None else pd.DataFrame()
        has_identity = "cell_identity" in table
        self._syncing = True  # render once, with both selectors updated
        try:
            for selector, column in (
                (self.contrast_selector, "contrast"),
                (self.identity_selector, "cell_identity"),
            ):
                values = table[column].unique() if column in table else ()
                selector.options = ("all", *values)
                selector.value = "all"
        finally:
            self._syncing = False
        self.identity_selector.layout.display = None if has_identity else "none"
        self._update_table()

    def _update_table(self, *args, **kwargs):
        if self._syncing:
            return
        key = (
            self.result_selector.value,
            self.contrast_selector.value,
            self.identity_selector.value,
        )
        if key != self._table_key:
            self._table_key = key
            self.table_output.invalidate()

    def filtered_table(self) -> pd.DataFrame:
        """The selected analysis' table, as shown: gene first, filtered rows."""
        df: pd.DataFrame = self._entry()["table"]
        for column, value in (
            ("contrast", self.contrast_selector.value),
            ("cell_identity", self.identity_selector.value),
        ):
            if column in df and value != "all":
                df = df[df[column] == value].drop(columns=column)
        return df[["gene", *df.columns.drop("gene")]].reset_index(drop=True)

    def export(self, *_):
        """Save the selected analysis as an .xlsx file in the browser."""
        entry = self._entry()
        if entry is not None:
            name = f"{self.result_selector.value}.xlsx"
            self.download.save(excel_bytes(entry), name, type=XLSX)

    def _table(self) -> tuple[dict, ...]:
        entry = self._entry()
        if entry is None:
            return ()

        params = entry["params"]
        df = self.filtered_table()
        parts = [self.result_selector.value, self.contrast_selector.value]
        if self.identity_selector.value != "all":
            parts.append(self.identity_selector.value)
        title = " / ".join(parts)

        bundles = [{"text/markdown": f"## {title}"}]
        if params.get("method") == "logreg":
            bundles.append(
                {
                    "text/markdown": "*logreg gives no p-values: pval and padj are empty.*"
                }
            )

        # floats shown with 4 significant digits (compact or scientific)
        with pd.option_context("display.float_format", "{:.4g}".format):
            html = itables.to_html_datatable(
                df,
                buttons=[
                    "pageLength",
                    {
                        "extend": "colvis",
                        "collectionLayout": "fixed columns",
                        "popoverTitle": "Column visibility control",
                    },
                    "copyHtml5",
                    {"extend": "csvHtml5", "title": title.replace(" / ", "_")},
                ],
                style="width:100%",
                classes="display cell-border",
                stateSave=False,
            )
        bundles.append({"text/html": html})

        lines = "\n".join(f"{k}: {v}" for k, v in params.items())
        bundles.append(
            {
                "text/html": "<details><summary>Parameters</summary>"
                f"<pre>{escape(lines)}</pre></details>"
            }
        )
        return tuple(bundles)
