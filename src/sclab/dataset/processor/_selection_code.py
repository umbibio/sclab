"""Selection provenance of the Keep/Drop/Label steps: replay and code emission.

The dashboard's ``filter_rows`` (Keep/Drop) and ``apply_label`` (Label) steps
record how the cells were selected instead of their obs names. The selection
is the intersection of the active filter controls and the plot selection::

    {
        "filters": {                          # active filter controls, ANDed
            "batch": {"isin": ["b1"]},        # categorical / bool SelectMultiple
            "total_counts": {"between": [500, 5000]},  # range slider, inclusive
            "cluster": {"not_in": ["3", "7"]},   # the complement of isin
            "n_genes": {"ge": 200},              # one inclusive bound: >= 200
            "pct_mito": {"le": 10},              # one inclusive bound: <= 10
            "leiden": {"isna": True},            # missing values only
            "phase": {"notna": True},            # any value but missing
            "louvain": {"isin": ["1"], "na": True},  # isin, or missing
            "obsm:X_umap:0": {"between": [-2, 3]},  # obsm["X_umap"][:, 0]
        },                                       # one op per column
        "shape": {                            # box or lasso drawn on the plot
            "id": "sel1",                     # key in adata.uns["sclab"]["selections"]
            "type": "box",                    # or "lasso" with "polygon": [[x, y], ...]
            "basis": "X_umap",                # obsm key; absent: dims are obs columns
            "dims": [0, 1],                   # plotted obsm columns (or obs column names)
            "x": [1.2, 3.4], "y": [-2.0, 0.5],
        },
        "mask": "sel2",                       # instead of filters/shape, see below
                                              # (recorded as {"id", "n_obs", "bits"})
        "not": {"shape": {...}, "filters": {...}},  # AND NOT this selection
        "n": 123,                             # selected cells, checked on replay
        "drop": True,                         # filter_rows only: Drop instead of Keep
    }

``"not"`` holds a selection of the same shape (``filters``, ``shape``, ``mask``
and ``not`` only; at least one of them, else ``ValueError``), evaluated on the
same cells and negated: ``{"filters": A, "not": {"shape": S, "filters": B}}``
picks A and not (S and B), so a missing value, which passes no filter, is picked
by the negation. History shows it as ``not (lasso on UMAP \u00b7 leiden = 3)``.

A filter key ``"obsm:<key>:<dim>"`` names column ``dim`` (from 0) of
``adata.obsm[key]`` instead of an obs column (``obsm_filter_key``); it takes
``between``, ``ge`` and ``le`` only. A box on an embedding is then two such
filters (x and y), a range on one axis one filter.

Absent keys mean "not used". ``not_in``, ``ge`` and ``le`` are for other UIs
(the dashboard records ``isin`` and ``between``); a missing value never passes
``isin``, ``between``, ``ge`` or ``le``, and always passes ``not_in``.
``isna`` and ``notna`` take no value: the dict holds ``True`` and anything else
is a ``ValueError``. Missing is pandas' ``isna`` (NaN, None, ``pd.NA``); a
category named "NA" or "nan" is not missing. ``isin`` alone takes a modifier,
``"na"`` (a bool; False is as absent): True also selects the missing values, so
``{"isin": [], "na": True}`` is ``isna``. A UI
that lassos or boxes a plot should record the ``shape`` (it replays from the
data); only arbitrary selections need a ``mask`` (``Session.store_selection``).
When filters and shape do not reproduce the
selection exactly (cells picked by code, a plot selection on log, rank or
rotated axes, several lassos), the whole selection is recorded as a boolean
``mask`` instead. Shapes and masks are stored h5ad-safe in
``adata.uns["sclab"]["selections"][id]`` as ``{"type", "basis"?, "dims", "x"?,
"y"?}``, ``{"type": "lasso", "basis"?, "dims", "polygon": (n, 2) array}`` or
``{"type": "mask", "mask": bool array}``. Shape params also carry the geometry
inline, so a saved history replays without the uns entry. A recorded mask is
embedded too: ``{"id": "sel2", "n_obs": N, "bits": base64 of np.packbits(mask)}``
(see ``embed_mask``); on replay it is re-stored under its id if the data lacks
it, and ``ValueError`` if the data has another number of cells. A plain id
string (older histories, callers) is read from uns.

A step may take such a selection dict as a param (Guided Pseudotime's
``cells_selection`` and ``order_fit_selection``): ``{"filters", "shape",
"mask", "not", "n"}`` as above, without ``drop``; its stored mask id is embedded the
same way when the step is recorded.

Pre-0.5 entries with an ``index`` list of obs names replay as before.

``filter_rows_code`` and ``apply_label_code`` render an entry's params as
Python that needs ``import numpy as np``, ``import pandas as pd`` and
``import sclab``, and acts on a variable ``adata``. Box bounds and polygons of
up to ``MAX_INLINE_VERTICES`` vertices are inlined; longer lasso polygons and
masks live only in ``adata.uns`` of the dashboard, so the code reads them from
the adata the dashboard saved (``SELECTIONS_FILE``, to be edited by the user).
"""

import base64
import json
import textwrap

import numpy as np
import pandas as pd
from anndata import AnnData

from ._history import UNS_KEY

SELECTIONS_KEY = "selections"
SELECTIONS_FILE = "dashboard.h5ad"  # placeholder path in the emitted code
MAX_INLINE_VERTICES = 20  # longer lasso polygons are read from the saved adata
SELECTION_KEYS = ("filters", "shape", "mask", "not")


def check_negated(inner) -> dict:
    """``inner``, the value of a selection's ``"not"``; ``ValueError`` unless it
    is a selection with something in it."""
    ok = isinstance(inner, dict) and set(inner) <= set(SELECTION_KEYS)
    if not (ok and any(inner.values())):
        keys = ", ".join(SELECTION_KEYS)
        raise ValueError(f"not: takes a selection ({keys}), not {inner!r}")
    return inner


def negated_selection(kwargs: dict) -> dict | None:
    """The checked ``"not"`` of the ``**kwargs`` of a function taking a
    selection ("not" is a keyword, so it cannot be named in the signature)."""
    if unknown := set(kwargs) - {"not"}:
        raise TypeError(f"unexpected keyword arguments: {sorted(unknown)}")
    inner = kwargs.get("not")
    return None if inner is None else check_negated(inner)


def or_na(column: str, values: list) -> str:
    """The text of an ``isin`` filter that also selects missing values."""
    if not values:
        return f"{column} is NA"
    return f"{column} in {', '.join(map(str, values))} or NA"


def _describe_filter(column: str, f) -> str:
    def text(v):
        if isinstance(v, dict) and "len" in v:  # summarized in adata.uns
            return f"{v['len']} values"
        if isinstance(v, list | tuple):
            return ", ".join(map(text, v))
        return f"{v:.6g}" if isinstance(v, float) else str(v)

    match f:
        case {"isin": values, "na": True}:
            return or_na(column, [text(values)] if values else [])
        case {"isin": [value]}:
            return f"{column} = {text(value)}"
        case {"isin": values}:
            return f"{column} in {text(values)}"
        case {"not_in": values}:
            return f"{column} not in {text(values)}"
        case {"between": values}:
            return f"{column} in [{text(values)}]"
        case {"ge": value}:
            return f"{column} \u2265 {text(value)}"
        case {"le": value}:
            return f"{column} \u2264 {text(value)}"
        case {"isna": _}:
            return f"{column} is NA"
        case {"notna": _}:
            return f"{column} is not NA"
    return f"{column} {f}"  # a failed step's: History still shows it


def describe_selection(selection: dict) -> str:
    """One line of text for a selection, e.g.
    ``lasso on UMAP \u00b7 leiden = 3 \u00b7 not (picked cells)``."""
    parts = []
    if shape := selection.get("shape"):
        basis = shape.get("basis")
        where = (
            basis.removeprefix("X_").upper()
            if basis
            else ", ".join(map(str, shape.get("dims") or ()))
        )
        parts.append(f"{shape.get('type')} on {where}")
    filters = selection.get("filters") or {}
    parts += [_describe_filter(c, f) for c, f in filters.items()]
    if selection.get("mask"):
        parts.append("picked cells")
    if (inner := selection.get("not")) is not None:
        parts.append(f"not ({describe_selection(inner)})")
    return " \u00b7 ".join(parts)


def stored_selections(adata: AnnData) -> dict:
    return adata.uns.setdefault(UNS_KEY, {}).setdefault(SELECTIONS_KEY, {})


def store_selection(adata: AnnData, payload: dict, key: str | None = None) -> str:
    """Store a shape or mask in ``adata.uns`` under ``key`` or a new id."""
    selections = stored_selections(adata)
    i = len(selections) + 1
    while key is None and f"sel{i}" in selections:
        i += 1
    key = key or f"sel{i}"
    selections[key] = {
        k: np.asarray(v) if isinstance(v, list | tuple | np.ndarray) else v
        for k, v in payload.items()
        if k != "id"
    }
    return key


class MaskLengthError(ValueError):
    pass


def _check_length(mask: np.ndarray, n_obs: int):
    if mask.shape != (n_obs,):
        raise MaskLengthError(f"mask was made on {mask.size} cells, data has {n_obs}")


def embed_mask(adata: AnnData, mask):
    """The recorded form of a stored mask id; anything else (or an id that
    cannot be read) is returned as is, for the step to report."""
    if isinstance(mask, str) and mask in (selections := stored_selections(adata)):
        stored = np.asarray(selections[mask]["mask"], dtype=bool)
        if stored.shape == (adata.n_obs,):
            bits = base64.b64encode(np.packbits(stored).tobytes()).decode("ascii")
            return {"id": mask, "n_obs": adata.n_obs, "bits": bits}
    return mask


def _embed_selection(adata: AnnData, selection: dict) -> dict:
    """A copy of ``selection`` with its mask and those in its ``"not"`` embedded."""
    out = dict(selection)
    if "mask" in out:
        out["mask"] = embed_mask(adata, out["mask"])
    if isinstance(out.get("not"), dict):
        out["not"] = _embed_selection(adata, out["not"])
    return out


def embed_masks(adata: AnnData, params: dict) -> dict:
    """``params`` as recorded: a stored mask id embedded (see ``embed_mask``) in
    ``params["mask"]`` and in the ``"mask"`` of any param that is itself a
    selection dict (e.g. Guided Pseudotime's ``cells_selection``), also inside
    their ``"not"``. ``params`` and the dicts in it are not modified."""
    out = _embed_selection(adata, params)
    for key, value in params.items():
        if key != "not" and isinstance(value, dict) and {"mask", "not"} & set(value):
            out[key] = _embed_selection(adata, value)
    return out


def unpack_mask(mask: dict) -> np.ndarray:
    """Boolean array of a recorded ``{"id", "n_obs", "bits"}`` mask."""
    packed = np.frombuffer(base64.b64decode(mask["bits"]), dtype=np.uint8)
    return np.unpackbits(packed, count=mask["n_obs"]).astype(bool)


def shape_mask(adata: AnnData, shape: dict) -> np.ndarray:
    from ...tools._select import select_box, select_polygon

    basis, dims = shape.get("basis"), list(shape["dims"])
    if shape["type"] == "box":
        return select_box(adata, basis, x=shape.get("x"), y=shape.get("y"), dims=dims)
    return select_polygon(adata, basis, shape["polygon"], dims=dims)


OBSM_PREFIX = "obsm:"
NA_OPS = ("isna", "notna")


def obsm_filter_key(key: str) -> tuple[str, int] | None:
    """``(obsm key, dim)`` of a filter key ``"obsm:<key>:<dim>"``, None for an
    obs column. ``KeyError`` for an ``"obsm:"`` key of another form."""
    if not key.startswith(OBSM_PREFIX):
        return None
    basis, _, dim = key[len(OBSM_PREFIX) :].rpartition(":")
    if not basis or not dim.isdigit():
        raise KeyError(f"filter {key!r}: expected 'obsm:<key>:<dim>'")
    return basis, int(dim)


def filter_values(adata: AnnData, key: str):
    """The values a filter ``key`` compares: the obs column, or the obsm
    column as a Series on ``obs_names``. ``KeyError`` if it is not there."""
    if (found := obsm_filter_key(key)) is None:
        if key not in adata.obs:
            raise KeyError(f"column {key!r} not in adata.obs")
        return adata.obs[key]
    basis, dim = found
    if basis not in adata.obsm:
        raise KeyError(f"Embedding {basis!r} not found: run the earlier steps first")
    X = adata.obsm[basis]
    X = X.to_numpy() if hasattr(X, "to_numpy") else np.asarray(X)
    if dim >= X.shape[1]:
        raise KeyError(
            f"filter {key!r}: dim {dim} out of range, {basis!r} has "
            f"{X.shape[1]} dimensions (0 to {X.shape[1] - 1})"
        )
    return pd.Series(X[:, dim], index=adata.obs_names)


def _check_na(column: str, f: dict) -> None:
    """``ValueError`` for a value on ``isna`` / ``notna``, e.g. a ``False`` that
    would otherwise select the opposite of what it says, and for an ``na`` that
    is not a bool beside ``isin`` alone."""
    for op in NA_OPS:
        if op in f and f[op] is not True:
            raise ValueError(f"filter on {column!r}: {op} takes only true")
    if "na" in f and not (set(f) == {"isin", "na"} and isinstance(f["na"], bool)):
        raise ValueError(
            f"filter on {column!r}: na takes true or false, with isin only"
        )


def selection_mask(
    adata: AnnData,
    filters: dict | None = None,
    shape: dict | None = None,
    mask: str | dict | None = None,
    **negated,
) -> np.ndarray:
    """Boolean mask of the cells a recorded selection picks in ``adata``.

    ``mask``: a stored id, or the recorded ``{"id", "n_obs", "bits"}``.
    ``negated``: the selection's ``"not"``, if any."""
    inner = negated_selection(negated)
    selected = np.ones(adata.n_obs, dtype=bool)
    for column, f in (filters or {}).items():
        series = filter_values(adata, column)
        if obsm_filter_key(column) and ("isin" in f or "not_in" in f):
            raise ValueError(f"filter on {column!r}: use between, ge or le")
        _check_na(column, f)
        if "between" in f:
            series = series.between(*f["between"])
        elif "isin" in f:
            found = series.isin(f["isin"])
            series = found | series.isna() if f.get("na") else found
        elif "not_in" in f:
            series = ~series.isin(f["not_in"])
        elif "ge" in f:
            series = series >= f["ge"]
        elif "le" in f:
            series = series <= f["le"]
        elif "isna" in f:
            series = series.isna()
        elif "notna" in f:
            series = series.notna()
        else:
            raise ValueError(f"filter on {column!r}: no op in {sorted(f)}")
        selected &= series.to_numpy(dtype=bool, na_value=False)
    if shape:
        selected &= shape_mask(adata, shape)
    if mask:
        if isinstance(mask, dict):
            stored = unpack_mask(mask)
        elif mask in (selections := stored_selections(adata)):
            stored = np.asarray(selections[mask]["mask"], dtype=bool)
        else:
            raise KeyError(
                f"selection {mask!r} not in adata.uns['sclab']['selections']"
            )
        _check_length(stored, adata.n_obs)
        selected &= stored
    if inner is not None:
        selected &= ~selection_mask(adata, **inner)
    return selected


def _lit(value) -> str:
    """Python literal; strings in double quotes."""
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list | tuple):
        return ", ".join(map(_lit, value)).join("[]")
    return repr(value)


def _saved_selection(key: str, field: str) -> str:
    """Read a stored polygon / mask from the adata the dashboard saved."""
    return (
        f"sclab.io.read_adata({_lit(SELECTIONS_FILE)}).uns[{_lit(UNS_KEY)}]"
        f"[{_lit(SELECTIONS_KEY)}][{_lit(key)}][{_lit(field)}]"
    )


def _shape_lines(shape: dict, name: str = "polygon") -> tuple[list[str], str]:
    """Setup lines (polygon) and the expression selecting the shape's cells."""
    from ._codegen import ADATA, Name, call  # circular import

    dims = {} if list(shape["dims"]) == [0, 1] else {"dims": tuple(shape["dims"])}
    basis = shape.get("basis")
    if shape["type"] == "box":
        bounds = {k: tuple(shape[k]) for k in "xy" if k in shape}
        return [], call("sclab.tools.select_box", ADATA, basis, **bounds, **dims)
    polygon = shape["polygon"]
    if len(polygon) <= MAX_INLINE_VERTICES:  # the geometry is in the params
        lines = [f"{name} = [", *(f"    {_lit(list(v))}," for v in polygon), "]"]
    else:
        lines = [
            f"# lasso with {len(polygon)} vertices: its polygon is read from the adata",
            "# the dashboard saved (adata.write_h5ad); edit the path to where you put it",
            f"{name} = {_saved_selection(shape['id'], 'polygon')}",
        ]
    term = call("sclab.tools.select_polygon", ADATA, basis, Name(name), **dims)
    return lines, term


def _values_term(column: str) -> str:
    """The expression of ``filter_values``: ``adata.obs[column]``, or an obsm
    column as a Series on ``obs_names``."""
    if (found := obsm_filter_key(column)) is None:
        return f"adata.obs[{_lit(column)}]"
    basis, dim = found
    values = f"np.asarray(adata.obsm[{_lit(basis)}])[:, {dim}]"
    return f"pd.Series({values}, index=adata.obs_names)"


def _isin_term(
    column: str, values: list, negate: bool = False, na: bool = False
) -> str:
    """``adata.obs[column].isin([...])``, one value per line if it is long;
    ``na``: ``| adata.obs[column].isna()`` after it."""
    sign = "~" if negate else ""
    also = f" | adata.obs[{_lit(column)}].isna()" if na else ""
    term = f"{sign}adata.obs[{_lit(column)}].isin({_lit(values)}){also}"
    if len(term) + len("mask &= ") <= 88:
        return term
    items = "".join(f"        {_lit(v)},\n" for v in values)
    return f"{sign}adata.obs[{_lit(column)}].isin(\n    [\n{items}    ]\n){also}"


def _mask_terms(params: dict, prefix: str = "") -> tuple[list[str], list[str]]:
    """Setup lines and the terms to AND; ``prefix``: "not_" per level of
    ``"not"``, which also names each level's polygon."""
    setup, terms = [], []
    for column, f in (params.get("filters") or {}).items():
        values = _values_term(column)
        _check_na(column, f)
        if "between" in f:
            lo, hi = f["between"]
            terms.append(f"{values}.between({_lit(lo)}, {_lit(hi)})")
        elif "isin" in f:
            terms.append(_isin_term(column, list(f["isin"]), na=f.get("na")))
        elif "not_in" in f:
            terms.append(_isin_term(column, list(f["not_in"]), negate=True))
        elif "ge" in f:
            terms.append(f"{values} >= {_lit(f['ge'])}")
        elif "le" in f:
            terms.append(f"{values} <= {_lit(f['le'])}")
        elif "isna" in f:
            terms.append(f"{values}.isna()")
        elif "notna" in f:
            terms.append(f"{values}.notna()")
        else:
            raise ValueError(f"filter on {column!r}: no op in {sorted(f)}")
    if prefix:  # to be negated: plain bools, missing False, as selection_mask
        terms = [f"({t}).to_numpy(dtype=bool, na_value=False)" for t in terms]
    if params.get("shape"):
        setup, term = _shape_lines(params["shape"], f"{prefix}polygon")
        terms.append(term)
    if params.get("mask"):
        setup.append(
            "# boolean mask of cells picked in the dashboard: read from the saved adata"
        )
        mask = params["mask"]
        mask = mask["id"] if isinstance(mask, dict) else mask
        terms.append(_saved_selection(mask, "mask"))
    if (inner := params.get("not")) is not None:
        lines, inside = _mask_terms(check_negated(inner), f"{prefix}not_")
        setup += lines
        if len(inside) > 1:
            inside = ["\n& ".join(f"({t})" for t in inside)]
        terms.append("~(\n" + textwrap.indent(inside[0], "    ") + "\n)")
    return setup, terms


def _mask_lines(params: dict) -> list[str]:
    setup, terms = _mask_terms(params)
    lines = [*setup, f"mask = {terms[0]}"] + [f"mask &= {t}" for t in terms[1:]]
    # a nullable column compares to NA where missing, which adata[mask] refuses
    if any(
        not column.startswith("obsm:") and {"between", "ge", "le"} & set(f)
        for column, f in (params.get("filters") or {}).items()
    ):
        lines.append("mask = mask.to_numpy(dtype=bool, na_value=False)")
    return lines


def _legacy(step: str) -> str:
    return f"# {step}: cells recorded as a list of obs names (pre-0.5); no code"


def filter_rows_code(params: dict) -> str:
    """Code for a ``filter_rows`` (Keep/Drop) history entry."""
    if "index" in params:
        return _legacy("filter_rows")
    keep = "~mask" if params.get("drop") else "mask"
    return "\n".join([*_mask_lines(params), f"adata = adata[{keep}].copy()"])


def apply_label_code(params: dict) -> str:
    """Code for an ``apply_label`` (Label) history entry; mirrors ``apply_label``."""
    if "index" in params:
        return _legacy("apply_label")
    column, label = _lit(params["column"]), _lit(params["label"])
    empty = params["label"] in ("", None)  # False is a label (bool columns)
    obs = f"adata.obs[{column}]"
    lines = [
        *_mask_lines(params),
        f"if {column} not in adata.obs:",
        f"    adata.obs[{column}] = pd.Categorical("
        f"[None] * adata.n_obs, categories=[{label}])",
    ]
    if empty:  # a numpy bool column needs NA support to be cleared
        lines += [f"elif {obs}.dtype == bool:", f'    {obs} = {obs}.astype("boolean")']
    else:  # bool columns take True / False as is
        lines += [
            f"elif isinstance({obs}.dtype, pd.CategoricalDtype) "
            f"and {label} not in {obs}.cat.categories:",
            f"    {obs} = {obs}.cat.add_categories({label})",
        ]
    value = "np.nan" if empty else label
    lines.append(f"adata.obs.loc[mask, {column}] = {value}")
    return "\n".join(lines)
