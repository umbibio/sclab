import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd
from anndata import AnnData
from numpy.typing import NDArray
from scipy.sparse import issparse

from .._io import LOAD_FIRST, _lazy_store
from ..event import EventClient
from ..event._broker import BrokerCore, EventBroker
from ..utils import layer_keys, looks_like_raw_counts, text_columns
from ..utils._checks import raw_counts_problem
from ._exceptions import InvalidRowSubset


_DEFAULT_COUNTS = object()  # counts_layer not given: "counts", if raw counts
COUNTS_NAMES = ("raw", "counts", "rawcounts", "raw_counts", "umi", "umis")
LOGNORM_NAMES = ("logcounts", "log1p", "lognorm", "normalized", "data")


def _looks_log_normalized(X) -> bool:
    """Non-negative, not all integers, and max below 20 (log1p of normalized
    counts stays well below it; raw or scaled data does not)."""
    data = X.data if issparse(X) else np.asarray(X)
    if data.size == 0 or data.min() < 0 or data.max() >= 20:
        return False
    return not looks_like_raw_counts(data)


def _counts_warning(layer: str, X) -> str | None:
    """The caveat for a counts layer used as is whose values (a sample, see
    :func:`sclab.utils._checks.raw_counts_problem`) are not raw counts."""
    if (problem := raw_counts_problem(X)) is None:
        return None
    return (
        f"Counts layer {layer!r} does not look like raw counts ({problem}): "
        "steps that need raw counts may give wrong results"
    )


def ensure_x_and_counts(
    adata: AnnData, counts_layer: str | None = "counts", *, trust: bool = True
) -> str | None:
    """Prepare a loaded ``adata`` in place, as the dashboard and ``Session`` do:
    fill a missing X and find the raw counts layer. Returns the counts layer to
    use: ``counts_layer`` (also if it is missing and nothing was found: steps
    that need raw counts then say so), another layer found for it, or None
    (``counts_layer`` is None, or names a layer that does not hold raw counts).

    The matrices are X (if not None) and the layers. With **one matrix** (X
    alone, or a single layer, which becomes X), X is copied to ``counts_layer``
    if it looks like raw counts (non-negative integers).

    With **several matrices**, a layer gets a role only when its name and its
    content agree (names are compared case-insensitively):

    - counts: named raw, counts, rawcounts, raw_counts, umi or umis, holding
      non-negative integers;
    - log-normalized: named logcounts, log1p, lognorm, normalized or data,
      holding non-negative values, not all integers, below 20.

    X has no name, so it never gets a role, whatever it holds (integer X and a
    "log1p" layer: no counts layer). Other names (e.g. the velocity layers
    spliced, unspliced and ambiguous) never get one either. A conflict (a
    "counts" layer holding floats) or two candidates leave the role unset.
    Then:

    - an existing ``counts_layer`` is used as is with ``trust`` (default: the
      caller or a stored setting named it, e.g. a float layer from CellBender
      or SoupX), with a warning if a sample of its values does not look like
      raw counts ("Counts layer 'x' does not look like raw counts
      (non-integer values, max 8.3): ..."); else only if it holds raw counts
      (else, as any conflict, it is not a counts layer); ``trust=False`` is
      for the default guess ("counts" when nothing was chosen);
    - otherwise, a single counts candidate is returned (not copied) for the
      caller to use as its counts layer;
    - otherwise there is none, and a warning names the layers and how to set
      one;
    - without X, X becomes a copy of the single log-normalized candidate,
      else of the single counts candidate, with a warning; if there is
      neither, ``ValueError`` ("Can't tell which matrix to analyze").

    ``counts_layer=None`` means "no raw counts": a missing X is still filled,
    but no counts layer is made, found or warned about. Raises ``ValueError``
    without X and layers. Generated code calls it after its load line.

    Examples
    --------
    >>> adata = sclab.io.read_adata("data.h5ad")
    >>> counts_layer = sclab.dataset.ensure_x_and_counts(adata, "counts")
    """
    names = layer_keys(adata)
    several = len(names) + (adata.X is not None) > 1
    candidates = {}  # the layers' roles, computed once and only when needed

    def candidate(role: str) -> str | None:
        if role not in candidates:
            known, looks = {
                "counts": (COUNTS_NAMES, looks_like_raw_counts),
                "lognorm": (LOGNORM_NAMES, _looks_log_normalized),
            }[role]
            found = [
                n for n in names if n.lower() in known and looks(adata.layers[n])
            ]
            candidates[role] = found[0] if len(found) == 1 else None
        return candidates[role]

    if adata.X is None:  # e.g. a file with only a "logcounts" layer
        if not names:
            raise ValueError("This file has no X and no layers: nothing to analyse")
        name = candidate("lognorm") or candidate("counts") if several else names[0]
        if name is None:
            raise ValueError(
                "Can't tell which matrix to analyze: set adata.X to one of the "
                f"layers {names}"
            )
        warnings.warn(f"This file has no X: using layer {name!r} as X", UserWarning)
        adata.X = adata.layers[name].copy()  # steps may change X

    if counts_layer is None:
        return None
    if counts_layer in names:
        if trust:
            if text := _counts_warning(counts_layer, adata.layers[counts_layer]):
                warnings.warn(text, UserWarning)
            return counts_layer
        if looks_like_raw_counts(adata.layers[counts_layer]):
            return counts_layer
    elif not several and looks_like_raw_counts(adata.X):
        adata.layers[counts_layer] = adata.X.copy()
        return counts_layer
    if several and (name := candidate("counts")) is not None:
        return name

    if not several:
        message = "X does not look like raw counts, so there is no counts layer"
    else:
        message = (
            f"No layer is clearly raw counts (layers: {names}), so there is no "
            "counts layer"
        )
    warnings.warn(
        f"{message}; steps that need raw counts are unavailable until you set "
        "one (the counts layer setting, set_counts_layer, or "
        "Session(..., counts_layer=...))",
        UserWarning,
    )
    return None if counts_layer in names else counts_layer


class DatasetCore(EventClient):
    """Wrapper around AnnData with event-driven updates, without widgets.

    Manages observation and variable metadata, row selection, and data
    representations (``obsm`` entries). Publishes events via the
    :class:`~sclab.event.EventBroker` whenever the data or selection changes
    so that the :class:`~sclab.dataset.plotter.Plotter` and
    :class:`~sclab.dataset.processor.Processor` can react automatically.
    :class:`SCLabDataset` adds the obs and var tables.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix to wrap.
    name : str, optional
        Display name used in exported table filenames. Default is
        ``"SCLabDataset"``.
    counts_layer : str or None, optional
        Name of the raw counts layer. An existing layer given here is used
        as is (also float "counts", e.g. from CellBender or SoupX), with a
        warning if it does not look like raw counts (see
        :attr:`counts_warning`); the default "counts" only if it holds raw
        counts (see ``trust_counts_layer``). If the layer does not exist it is created
        from ``adata.X`` when X is the only matrix and looks like raw
        counts, or another layer is used when its name and content say it is
        raw counts; otherwise there is none (steps that need raw counts say
        so) until one is set with :meth:`set_counts_layer`. None: no raw
        counts, even if X holds integers or a "counts" layer exists. A file
        without X gets a copy of a layer as X, with a warning. See
        :func:`ensure_x_and_counts` for the rules. Default is ``"counts"``.
    copy : bool, optional
        If True, work on a copy of ``adata``. Default is True.
    broker : BrokerCore or None, optional
        Shared event broker. A new one (without widgets) is created if None.
        Default is None.
    trust_counts_layer : bool or None, optional
        Use an existing ``counts_layer`` without checking that it holds raw
        counts. None (default): when ``counts_layer`` is given. ``Session``
        and the dashboard pass True for a stored setting, False for the
        default guess.

    Attributes
    ----------
    adata : AnnData
        The underlying annotated data matrix.
    selected_rows : pd.Index
        Index of currently selected observations.
    """

    adata: AnnData
    name: str
    _data_dict: dict[str, pd.DataFrame]
    _metadata: pd.DataFrame
    _selected_data_key: str | None = None
    events: list[str] = [
        "dset_data_dict_change",
        "dset_data_key_selection_change",
        "dset_metadata_change",
        "dset_selected_rows_change",
        "dset_total_rows_change",
        "dset_anndata_layers_change",
        "dset_anndata_neighbors_change",
        "dset_var_dataframe_change",
        "dset_total_vars_change",
        "dset_state_change",  # history or pinned views changed
        "dset_counts_layer_change",  # (old, new), see set_counts_layer
    ]
    preemptions: dict[str, list[str]] = {
        "dset_data_key_selection_change": [
            "ctrl_selected_axes_1_change",
            "ctrl_selected_axes_2_change",
            "ctrl_selected_axes_3_change",
            "ctrl_n_dimensions_change",
        ],
        "dset_metadata_change": [
            "dspr_selection_values_change",
        ],
        "dset_total_rows_change": [
            "dspr_selection_values_change",
        ],
    }
    _selected_rows: pd.Index | None = None
    _counts_checked: tuple = (None, None)  # ((layer, id(matrix)), warning)

    def __init__(
        self,
        adata: AnnData,
        name: str = "SCLabDataset",
        counts_layer: str | None = _DEFAULT_COUNTS,
        copy: bool = True,
        broker: EventBroker | None = None,
        *,
        trust_counts_layer: bool | None = None,
    ):
        if not isinstance(adata, AnnData):
            raise TypeError("adata must be an instance of AnnData")

        self.name = name

        if trust_counts_layer is None:
            trust_counts_layer = counts_layer is not _DEFAULT_COUNTS
        if counts_layer is _DEFAULT_COUNTS:
            counts_layer = "counts"
        # we keep the original counts layer to be able to reset it
        self.counts_layer = counts_layer
        self._trust_counts = trust_counts_layer

        self.load_adata(adata, copy=copy)

        if broker is None:
            broker = BrokerCore()

        super().__init__(broker)

    def load_adata(self, adata: AnnData, copy: bool = True):
        if _lazy_store(adata) is not None:  # read_adata(lazy=True): X not loaded
            if copy:  # a copy could not load X (see sclab.io.load_x)
                raise ValueError(
                    "copy=True needs X loaded: call sclab.io.load_x(adata) "
                    "first, or use copy=False"
                )
            self.adata = adata  # the counts layer is made once X is loaded
            return
        if copy:
            self.adata = adata.copy()
        else:
            self.adata = adata

        layer = ensure_x_and_counts(
            self.adata, self.counts_layer, trust=self._trust_counts
        )
        if getattr(self, "broker", None) is None:  # from __init__: no steps yet
            self.counts_layer = layer
        else:  # e.g. after Session.load_x
            self.set_counts_layer(layer)

    def set_counts_layer(self, layer: str | None):
        """Use the existing ``layer`` as the counts layer; steps update their
        defaults. None: no raw counts (steps that need them say so)."""
        old, self.counts_layer = self.counts_layer, layer
        self._trust_counts = True  # chosen, or checked by load_adata
        if layer != old:
            self.broker.publish("dset_counts_layer_change", old, layer)

    @property
    def counts_warning(self) -> str | None:
        """The text "Counts layer 'x' does not look like raw counts (...):
        steps that need raw counts may give wrong results" when a sample of
        the counts layer's values is not non-negative integers (a layer used
        as is: given, stored or set), else None (also before lazy data is
        loaded). Checked
        once per layer and matrix. Steps whose ``layer`` is the counts layer
        show it as their ``panel_state()["warning"]``."""
        layer = self.counts_layer
        if _lazy_store(self.adata) is not None or layer not in layer_keys(self.adata):
            return None
        X = self.adata.layers[layer]
        if self._counts_checked[0] != (key := (layer, id(X))):
            self._counts_checked = (key, _counts_warning(layer, X))
        return self._counts_checked[1]

    @property
    def data_dict(self) -> dict:
        """Read-only view of the available data.

        Contains a ``"metadata"`` entry (numeric columns of :attr:`metadata`)
        followed by one DataFrame per key of ``adata.obsm``. It is rebuilt on
        every access and cannot be assigned. To change it, edit
        ``dataset.adata.obsm`` directly and then call :meth:`update_data_dict`
        to notify subscribers.
        """
        return {
            "metadata": self.metadata.select_dtypes(include="number"),
            **self._data_dict,
        }

    @property
    def _data_dict(self):
        return self._validate_data_dict(self.adata.obsm._data)

    @property
    def _metadata(self):
        return self.adata.obs

    def update_data_dict(self):
        """Notify subscribers that ``adata.obsm`` changed.

        Call this after adding, removing or replacing embeddings in
        ``dataset.adata.obsm`` (e.g. from a notebook) so that the plotter and
        processor controls refresh their options. It only publishes
        ``dset_data_dict_change`` with the current :attr:`data_dict`; it does
        not modify any data.
        """
        self.broker.publish("dset_data_dict_change", self.data_dict)

    def _validate_data_dict(self, value: dict[str, pd.DataFrame | NDArray]) -> dict:
        assert isinstance(value, dict), "data_dict must be a dictionary"

        index = None
        tmp_dict = {}
        for key, val in value.items():
            assert isinstance(key, str), "data_dict keys must be strings"

            val = self._validate_data(key, val)

            if index is None:
                index = val.index
            else:
                # TODO: improve matching of index. We should accept index in different order
                assert val.index.equals(index), "all data must have the same index"

            tmp_dict[key] = val

        return tmp_dict

    @property
    def data(self) -> pd.DataFrame:
        if not self._selected_data_key:
            return pd.DataFrame(index=self.metadata.index)
        return self.data_dict[self._selected_data_key]

    def select_data_key(self, key: str):
        if key not in self.data_dict:
            raise ValueError(f"key '{key}' not found in data_dict")

        self._selected_data_key = key

        self.broker.publish("dset_data_key_selection_change", self.data)

    def reset_data_key(self):
        self._selected_data_key = None

        self.broker.publish("dset_data_key_selection_change", self.data)

    def _validate_data(
        self, dk: str, value: pd.DataFrame | NDArray | None
    ) -> pd.DataFrame:
        # only the index of the metadata is needed: self.metadata is O(cells) to build
        index = self._metadata.index
        if value is None:
            value = pd.DataFrame(index=index)

        elif isinstance(value, np.ndarray):
            assert value.ndim <= 2, "data array must be 1D or 2D"

            if len(index):
                assert value.shape[0] == len(index), (
                    "data must have same length as metadata"
                )
                value = pd.DataFrame(value, index=index)

            else:
                value = pd.DataFrame(value)
            value.columns = [f"{dk.upper()} {i + 1}" for i in range(value.shape[1])]

        elif isinstance(value, pd.DataFrame):
            if len(index):
                assert value.index.equals(index), (
                    "data must have same index as metadata"
                )

        else:
            raise TypeError("data must be a pandas DataFrame or numpy array")

        return value

    @property
    def metadata(self) -> pd.DataFrame:
        """Read-only filtered copy of ``adata.obs``.

        Keeps numeric, categorical, boolean and low-cardinality string columns
        and adds an ``is_selected`` column reflecting the current row
        selection. Because it is a derived copy it cannot be assigned, and
        editing it does not change the dataset. To change observation metadata,
        edit ``dataset.adata.obs`` directly.
        """
        # Retain only numerical, categorical and string columns.
        # If a column has object dtype (string) and there are no more than 10 unique values,
        # convert it to categorical.
        obs = self._metadata
        keep = obs.select_dtypes(include=["number", "category", "bool"]).columns
        metadata = obs.loc[
            :, obs.columns.isin(keep) | obs.columns.isin(text_columns(obs))
        ].copy()
        for col in text_columns(metadata):
            if metadata[col].nunique() <= 10:
                metadata[col] = metadata[col].astype("category")
            else:
                metadata.drop(col, axis=1, inplace=True)

        # is_selected may be a boolean column or a column of NaNs
        # if it is a boolean column, a selection has been defined (possible all False)
        # if it is a column of NaNs, no selection has been defined
        if self._selected_rows is not None:
            metadata["is_selected"] = metadata.index.isin(self._selected_rows)
        else:
            metadata["is_selected"] = pd.NA
            metadata["is_selected"] = metadata["is_selected"].astype("boolean")
        return metadata

    @property
    def row_names(self) -> pd.Index:
        return self.metadata.index

    @property
    def selected_rows(self) -> pd.Index:
        if self._selected_rows is None:
            index = pd.Index([], name="selected_rows")
        else:
            index = self._selected_rows
        return index

    @selected_rows.setter
    def selected_rows(self, value: pd.Index | None):
        if value is None:
            self._selected_rows = None
        else:
            row_names_dtype = self.metadata.index.dtype

            self._selected_rows = value.astype(row_names_dtype)
            self._selected_rows.name = "selected_rows"

        self.broker.publish("dset_selected_rows_change", value)

    @property
    def selected_rows_mask(self) -> NDArray[np.bool_]:
        return self.metadata.index.isin(self.selected_rows)

    @property
    def selected_rows_data(self) -> pd.DataFrame:
        return self.data.loc[self.selected_rows]

    @property
    def selected_rows_metadata(self) -> pd.DataFrame:
        return self.metadata.loc[self.selected_rows]

    def select_rows(self, index: pd.Index):
        assert isinstance(index, pd.Index), "index must be a pandas Index"
        assert index.isin(self.metadata.index).all(), "index contains invalid values"
        self.selected_rows = self.selected_rows.union(index)

    def deselect_rows(self, index: pd.Index):
        assert isinstance(index, pd.Index), "index must be a pandas Index"
        assert index.isin(self.metadata.index).all(), "index contains invalid values"
        self.selected_rows = self.selected_rows.difference(index)

    def clear_selected_rows(self):
        self.selected_rows = None

    def filter_rows(self, index: pd.Index | Sequence):
        if not isinstance(index, pd.Index):
            index = pd.Index(index)

        if not index.isin(self.metadata.index).all():
            raise InvalidRowSubset("index contains invalid values")
        if _lazy_store(self.adata) is not None:  # load_x needs the same cells
            raise ValueError(f"{LOAD_FIRST} to keep or drop cells")

        self.adata._inplace_subset_obs(index)

        self.broker.publish("dset_total_rows_change", self.metadata)

    def apply_label(self, index: pd.Index, column: str, label: str | bool):
        """Set ``label`` on the rows ``index`` of obs column ``column``.

        New columns are categorical. A bool column (numpy or nullable) takes
        ``True``/``False``; an empty label clears to NA (a numpy bool column
        becomes nullable ``boolean``) and any other label raises ``ValueError``.
        """
        is_bool = column in self._metadata.columns and (
            self._metadata[column].dtype == bool
            or isinstance(self._metadata[column].dtype, pd.BooleanDtype)
        )
        if is_bool:
            if isinstance(label, bool | np.bool_):
                label = bool(label)
            elif label is None or label == "":
                label = pd.NA
                self._metadata[column] = self._metadata[column].astype("boolean")
            else:
                raise ValueError(
                    f"column {column!r} is boolean: label must be True, False or empty"
                )
        else:
            if column in self._metadata.columns and not isinstance(
                self._metadata[column].dtype, pd.CategoricalDtype
            ):
                raise ValueError(
                    f"column {column!r} is {self._metadata[column].dtype}: labels go "
                    "into categorical or boolean columns, or a new column"
                )
            if column not in self._metadata.columns:
                dtype = pd.CategoricalDtype([label], ordered=False)
                self._metadata[column] = pd.Series(index=self.row_names, dtype=dtype)

            if label is None or label == "":
                label = np.nan
            elif label not in self._metadata[column].cat.categories:
                self._metadata[column] = self._metadata[column].cat.add_categories(
                    label
                )

        self._metadata.loc[index, column] = label

        self.broker.publish("dset_metadata_change", self.metadata, column)

    def ctrl_data_key_change_callback(self, new_value: str):
        if new_value is None:
            self.reset_data_key()
        else:
            self.select_data_key(new_value)

    def dplt_selected_points_change_callback(self, new_value: pd.Index):
        self.selected_rows = new_value

    def dspr_clear_selection_click_callback(self):
        self.clear_selected_rows()


class SCLabDataset(DatasetCore):
    """:class:`DatasetCore` with interactive obs and var tables (ipywidgets, itables).

    Parameters are those of :class:`DatasetCore`; without ``broker``, a new
    :class:`~sclab.event.EventBroker`.

    Attributes
    ----------
    obs_table : GridBox
        Interactive ipywidget displaying ``adata.obs``.
    var_table : GridBox
        Interactive ipywidget displaying ``adata.var``.
    """

    def __init__(
        self,
        adata: AnnData,
        name: str = "SCLabDataset",
        counts_layer: str | None = _DEFAULT_COUNTS,
        copy: bool = True,
        broker: EventBroker | None = None,
        *,
        trust_counts_layer: bool | None = None,
    ):
        import itables.options
        from ipywidgets import GridBox, Layout

        from ..utils import LazyOutput

        itables.options.maxBytes = "50MB"
        if broker is None:
            broker = EventBroker()
        super().__init__(
            adata,
            name,
            counts_layer,
            copy,
            broker,
            trust_counts_layer=trust_counts_layer,
        )

        # obs/var tables (7 MB for 16k cells) are built and sent only while their
        # tab is shown: SCLabDashboard ties them to its tabs with show_when()
        self._obs_df = self._var_df = None  # None: adata.obs / adata.var
        self.obs_table_output = LazyOutput(self._obs_table, layout=Layout(width="98%"))
        self.var_table_output = LazyOutput(self._var_table, layout=Layout(width="98%"))

        self.obs_table = GridBox(
            [
                self.obs_table_output,
            ],
            layout=Layout(
                width="100%",
                grid_template_columns="auto",
                grid_template_areas=""" "obs_table" """,
                border="0px solid black",
            ),
        )

        self.var_table = GridBox(
            [
                self.var_table_output,
            ],
            layout=Layout(
                width="100%",
                grid_template_columns="auto",
                grid_template_areas=""" "var_table" """,
                border="0px solid black",
            ),
        )

        def update_obs_table(incoming_change: pd.DataFrame | dict, *args, **kvargs):
            if isinstance(incoming_change, dict):
                self._obs_df = None
            elif isinstance(incoming_change, pd.DataFrame):
                self._obs_df = incoming_change
            else:
                raise TypeError("incoming_change must be a DataFrame or a dict")
            self.obs_table_output.invalidate()

        def update_var_table(incoming_change: pd.DataFrame | dict, *args, **kvargs):
            if isinstance(incoming_change, dict):
                self._var_df = None
            elif isinstance(incoming_change, pd.DataFrame):
                self._var_df = incoming_change
            else:
                raise TypeError("incoming_change must be a DataFrame or a dict")
            self.var_table_output.invalidate()

        update_obs_table = broker.coalesce(update_obs_table)
        update_var_table = broker.coalesce(update_var_table)
        broker.subscribe("dset_metadata_change", update_obs_table)
        broker.subscribe("dset_total_rows_change", update_obs_table)

        broker.subscribe("dset_var_dataframe_change", update_var_table)
        broker.subscribe("dset_total_vars_change", update_var_table)

    def _obs_table(self) -> list[dict]:
        return [
            {
                "text/html": self._table_html(
                    self.adata.obs if self._obs_df is None else self._obs_df,
                    "obs",
                    "cells",
                )
            }
        ]

    def _var_table(self) -> list[dict]:
        return [
            {
                "text/html": self._table_html(
                    self.adata.var if self._var_df is None else self._var_df,
                    "var",
                    "genes",
                )
            }
        ]

    def _table_html(self, df: pd.DataFrame, kind: str, what: str) -> str:
        import itables

        return itables.to_html_datatable(
            df.reset_index(),
            table_id=f"singlecell_dataset_{kind}_itable_{self.uuid}",
            layout={"top1": "searchBuilder"},
            buttons=[
                "pageLength",
                {
                    "extend": "colvis",
                    "collectionLayout": "fixed columns",
                    "popoverTitle": "Column visibility control",
                },
                "copyHtml5",
                {"extend": "csvHtml5", "title": f"{self.name}_{what}"},
            ],
            columnDefs=[
                {"visible": True, "targets": [0]},
                {"visible": False, "targets": "_all"},
            ],
            style="width:100%",
            classes="display cell-border",
            stateSave=False,
        )
