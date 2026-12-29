from .._lazy import lazy_attrs
from ._checks import NotRawCountsError, check_raw_counts, looks_like_raw_counts
from ._dtypes import (
    looks_categorical,
    numeric_to_categorical,
    text_columns,
    text_or_category_columns,
)
from ._gene_ids import gene_id_kind
from ._layers import (
    gene_values,
    layer_keys,
    layer_options,
    layer_scaled,
    set_x_name,
    unscaled_layer,
    x_label,
    x_name,
    x_scaled,
)
from ._obs_names import original_obs_names
from ._write_excel import write_excel

# widgets: imported on first use
_WIDGETS = ("CodeActions", "LazyOutput", "set_options_keep_value", "show_outputs")
__getattr__, __dir__ = lazy_attrs(
    __name__, {name: f"._widgets:{name}" for name in _WIDGETS}
)

__all__ = [
    "CodeActions",
    "LazyOutput",
    "NotRawCountsError",
    "check_raw_counts",
    "gene_id_kind",
    "gene_values",
    "layer_keys",
    "layer_options",
    "layer_scaled",
    "looks_categorical",
    "looks_like_raw_counts",
    "numeric_to_categorical",
    "original_obs_names",
    "set_options_keep_value",
    "set_x_name",
    "show_outputs",
    "text_columns",
    "text_or_category_columns",
    "unscaled_layer",
    "write_excel",
    "x_label",
    "x_name",
    "x_scaled",
]
