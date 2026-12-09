# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]
### Added
- `sclab.tools.expression_trend(..., fit="spline", roughness=1, period=None, seed=0)`: the smoothing spline Guided Pseudotime fits (`cellflow`'s `NDBSpline(t_range, periodic=..., roughness=roughness)`: the cells averaged onto its default grid, `choose_grid_size`, each point the mean of the cells within one grid step, then a cubic smoothing spline with `lam = 1 / grid_size / 10**roughness` on x rescaled to [0, 1]; higher roughness, rougher curve), evaluated on `n_grid` points like LOESS (`fit = {"x", "y", "lo", "hi", "roughness", "grid_size", "lam"}`). The band is an approximate parametric bootstrap (200 refits with the same λ to the grid means + N(0, sem), sem of a one-cell or zero-sd window from the pooled within-window sd; pointwise `ci` percentiles; seeded; ignores the smoothing's bias and that windows overlap). No grid of 4 or more intervals without an empty one raises `ValueError` (use LOESS). `period` makes x cyclic: x modulo `period`, bins over `[0, period]` (quantile bins with their outer edges at 0 and `period`), the windows wrapping and the spline periodic; with `fit="loess"` it raises `ValueError("LOESS is not periodic; use fit='spline'")`. About 0.9 s for 100k cells (periodic 1.0 s; most of it `NDBSpline`'s grid choice and pre-smoothing); LOESS results unchanged. `fit_smoothing_spline` passes a 2-D `y` through (for a scipy whose `make_smoothing_spline` takes n-D `y`; on an older scipy the band's refits run one at a time: about 2.5 s, periodic 6 s).
- `sclab.tools.expression_by_group(adata, gene, groupby, ...)` and `sclab.tools.expression_trend(adata, gene, x_key, ...)`: one gene's expression as compact, JSON-friendly summaries (no per-cell values) for a violin plot by group (n, % expressing, mean, quartiles, Tukey whiskers, and a KDE violin of the expressing cells on a grid shared by all groups, zeros reported apart; optional sampled points) or a trend along a numeric obs column (quantile or equal-width bins with mean, sd, sem, quartiles, % expressing; optional local-linear LOESS with a pointwise confidence band). Both take a `layer`, a `mask` (boolean array or stored selection id) and work on a lazy AnnData; numpy/scipy/pandas only.
- Recorded column edits of `adata.obs` / `adata.var`, for other UIs (`Session.run(name, params)`; the dashboard has no widget for them): `drop_columns(axis, columns)`; `add_column(axis, column, dtype, value=None, categories=None, ordered=False)`, a new column with `value` in every row (None: NA) as `dtype` `"category"`, `"bool"` (`boolean`), `"int"` (`Int64`), `"float"` or `"string"` (categories default to `[value]`, `[]` for None); and `set_categories(axis, column, categories, ordered, rename=None)`, which renames categories (old to new; no merging), then makes `categories` the column's ordered list (new names are added, the ones left out removed and their cells set to NA). They are recorded in the history, replay, and generate pandas code (`adata.obs.drop(columns=...)`, `pd.Series(value, index=adata.obs_names, dtype=...)`, `.cat.rename_categories` / `.cat.set_categories`). An unknown column or category, an existing column to add, duplicate categories, a value not among the categories or not castable to the dtype, or an obs edit of the batch key ("clear the batch key first") raise `ValueError`; `Session.run` raises it before changing or recording anything.
- `write_web_zarr(adata, path, ...)` also takes a zarr v3 `Store` (or anything `zarr.open_group` accepts, e.g. a dict) as `path`, so a caller can hand each shard to its own uploader as it is written (a `Store` subclass whose `set` receives one object per shard, chunk or metadata document); str / Path behave as before and the objects are byte-identical. To a store it writes with zarr's `async.concurrency` 1: `set` calls are sequential, in a fixed order, and an exception from `set` propagates out. The docstring's Notes list the other store methods zarr calls (`delete_dir`, `clear`, `get`, `set_if_not_exists`, `list_dir`, `list_prefix`).
- Guided Pseudotime cell subsets from a recorded selection, for other UIs (`Session`; the dashboard has no widget): new optional params `cells_selection` (the cells taking part) and `order_fit_selection` (Principal curve's fit subset), each None or `{"filters", "shape", "mask", "n"}` as `filter_rows` takes it without `drop` (e.g. `{"filters": {"total_counts": {"ge": 500}}}`), so low-count cells can be left out without a Keep that changes the dataset. With `cells_key` / `order_fit_key` the subset is the intersection; those params work as before and a run without a selection records the same params, results and code as before. It applies to a run, the actions `preview_order` / `preview_fits`, the dashboard's drawn path and signal plot, and the panel's reasons: an empty selection is "No cells selected" (Principal curve's fit subset: "Principal curve needs 10+ cells in the fit subset (got 0)"), a missing column, an unknown or stale-length mask are reported as `selection_count` reports them. A stored mask id (`Session.store_selection`) is recorded as `{"id", "n_obs", "bits"}` so the history replays from itself; this embedding now happens where any step's params are recorded (for `mask` and any selection-dict param), not only in Keep / Drop. The generated code builds the mask with the Keep code's lines (filters and an inline box or lasso: no saved adata; a stored mask or long lasso: read from the saved `dashboard.h5ad`) and passes it as `cells=` / `fit_cells=`.
- Keep / Drop selected for other UIs (`Session.run("filter_rows", params)`): the selection `filters` take three more ops besides `isin` and `between`: `{"not_in": [...]}`, `{"ge": x}` and `{"le": x}` (one inclusive bound each; one op per column; a missing value passes only `not_in`), in replay and the generated code (`~adata.obs[c].isin([...])`, `adata.obs[c] >= x`); existing entries replay identically. A box or lasso on a plot is best recorded as a `shape` (replays from the data); for any other selection `Session.store_selection(mask) -> str` stores a bool array of `n_obs` (or the selected obs names; `ValueError` for another length or an unknown name) and returns the id to pass as `params["mask"]`. `Session.selection_count(filters=None, shape=None, mask=None, drop=False) -> {"selected", "kept", "reason"}` is the dry run; `reason` is None, "No cells left", "Load the data into memory first" (lazy data) or a missing column / selection. `Session.run("filter_rows", ...)` raises `ValueError(reason)` before changing or recording anything; a Keep/Drop that would leave 0 cells now raises "No cells left" in the dashboard and in a replay too (it used to leave an empty dataset). An unknown filter op raises `ValueError`; a missing filter column raises `KeyError("column 'x' not in adata.obs")`.
- Guided Pseudotime previews, recording no history: action `preview_order` ("Preview order") runs stages Cells and Order with the current params exactly as a run does (Open's Start at flip included), writing `obs["drawn_path"]` / `uns["drawn_path"]` and sharing the Order cache, so a run afterwards reuses it (same results, bit for bit); enabled while `validate`'s Cells and Order reasons pass (its tooltip is the reason otherwise). Action `preview_fits` ("Preview fits") calls `path_signal` with `use_rep`, Roughness and the cells taking part on the current order, writing nothing to the data; disabled with "Preview the order first" until `obs["drawn_path"]` exists (or "Choose a 'Use representation'", or a cells reason). New `panel_state()` keys: `"polar_fit"` (None unless the last Order, of a run or a preview, was Polar): `{"rep", "columns"` ([i, j]), `"centre"` (the cells' mean), `"curve"` (256 × 2, closed, vertex i at order i/256: the path Polar projects on), `"zero_angle": [1.0, 0.0], "direction": "counterclockwise"}` (as `periodic_parameter`'s `arctan2(y, x)` on centred coordinates); and `"fit_preview"` (the last `preview_fits`, None after a run or `preview_order`): `{"rep", "columns"` (["Dim 1", …]), `"t"` (101 positions from 0 to 1), `"curves"` (101 × n_columns), `"snr"`, `"min_snr"`, `"kept"` (snr >= min_snr)`}`; numbers rounded to 4 significant digits, as `loop_fit`. `Session.run_action(step, action, params=None, *, progress=None)` passes `progress(i, n)` as `Session.run` does (Principal curve Open's initialisations). `sclab.tools.cellflow.path_signal(..., n_points=200)` sets the number of positions the curves are evaluated at. The dashboard shows both buttons below Compute pseudotime.
- Progress while Guided Pseudotime's Principal curve Open runs: `Session.run(step, params, *, slot=None, progress=None)` calls `progress(i, n)` after each of the `n` initialisations (3, or 1 if fixed; `i` from 1; not called when the Order is reused; raise from it to cancel), e.g. "Fitting path · 2 of 3". `sclab.tools.cellflow.fit_path(..., progress=None)` takes the same callback; it changes no result, history entry or generated code. In the dashboard it moves the job's progress (`i / n`).
- Guided Pseudotime: Principal curve has an open shape. New param `order_shape`, labelled "Shape" (shown only for Auto + Principal curve): `"Closed"` (the default; the loop fit, unchanged, so a history without `order_shape` replays as Closed, bit for bit) or `"Open"`: an open curve in all of `order_dims` (unset: the first 10, or all if fewer, recorded), and the Fit is not periodic, as for an open drawn path (Start must be "As drawn"). The new params `root_key` / `root_values`, labelled "Start at" / "Start categories" (shown only for Open; default none), set the direction: the order is reversed if those cells' mean order is above 0.5. They are applied after the Order stage, so changing them does not refit it. Without them the direction is deterministic but arbitrary. Reasons: "Start at '<column>' not found", "Start categories '<value>' not found". `panel_state()["path_fit"]` (None unless the last Order was Open; `loop_fit` is then None) has `{"rep", "columns", "dims", "curve"` (256 × len(columns), from start to end, vertex i at order i/255, rounded to 4 significant digits), `"init"}` and is kept with the Order stage's cached result. Library: `sclab.tools.cellflow.fit_path(X, k=10, fit_mask=None, root_mask=None, init="auto", refinements=3)` returns a `PathFit` (frozen dataclass: `order` in [0, 1], `dims`, `curve` (256, k), `init`). With `init="auto"` it runs three initialisations, each followed by 3 open principal-curve rounds (non-periodic B-spline, grid 32, roughness 1, median smoothing; projection with extrapolation past the ends): the first diffusion component (alpha 1, 15 neighbours), the geodesic distance along 200 k-means centroids (6 neighbours, double sweep) and the centroids' robust first component (MinCovDet). It keeps the fit whose residuals are least bimodal (Sarle's bimodality coefficient, used only for this choice; no warnings). `drawn_path(adata, "principal_curve_open", basis, dims, cells=None, fit_cells=None, root_cells=None)` sets `obs["drawn_path"]` with it (the generated code calls this). On a U in 10 dims: 0.5-1.2 s for 3,000 cells, 3.7-6 s for 20,000.
- Guided Pseudotime: Order "Auto" has an `order_auto` choice, labelled "Auto method" (shown only for Auto): `"Polar"` (default; exactly what Auto was: the angle around the cells' mean, in 2 components, so a history with `order_method="Auto"` and no `order_auto` replays unchanged) or `"Principal curve"` (opt-in; the default `order_method` stays `"Draw"`). Principal curve finds the loop among `order_rep`'s columns `order_dims` (the columns it searches, 2 or more; unset: the first 10, or all if fewer, recorded in the history as a list): of all their pairs, the most ring-like by a ring "hole score" (sclab's own: a 24×24 histogram of the pair on at most 3,000 cells, smoothed, thresholded at occupancy levels from 0.1 to 8 cells per bin; the largest enclosed hole, `scipy.ndimage.binary_fill_holes`, averaged over the thresholds; exactly one hole preferred), then in that pair k-means centroids (200, seeded, k-means on at most 20,000 cells), a robust plane (MinCovDet) and a weighted soft-L1 ellipse, then 2 closed principal-curve refinements in the pair and the columns whose periodic fit explains at least 20% of their variance and 25% of the best column's. So a ring off the first columns, under a larger non-cyclic one, is found. Its fitted curve, for a preview, is in `panel_state()["loop_fit"]` (None until a run's Order is Principal curve): `{"rep", "columns"` (the `order_dims` searched, the curve's columns), `"plane"`, `"dims"` (the loop's pair and the refits' columns, as positions of `rep`), `"centre"`, `"axes"` (the ellipse `centre + cos(2πs)·axes[0] + sin(2πs)·axes[1]`), `"curve"` (256 × len(columns), vertex i at order i/256), `"hole"`, `"n_holes"}`; kept with the Order stage's cached result. Every cell taking part gets an order (no distance filter; `residue_threshold` is not used). New params, shown only for Auto + Principal curve: `order_fit_key` (an obs column, default None: fit to all the cells taking part) and `order_fit_values` (its categories; default all), the cells the plane and curve are fitted to. Reasons: "Polar uses 2 components", "Principal curve needs 2+ components", "'dims' must be 2 or more column positions of '<rep>'", "Fit subset by '<column>' not found", "Fit categories '<value>' not found", "Principal curve needs 10+ cells[ in the fit subset] (got N)". A guide of `"auto"` no longer overrides an explicit Auto + Principal curve. Library: `sclab.tools.cellflow.fit_loop(X, k=10, fit_mask=None, refinements=2)` returns a `LoopFit` (frozen dataclass: `order` in [0, 1), `plane`, `dims`, `centre` (k,), `axes` (2, k), `curve` (256, k), `hole`, `n_holes`), `principal_curve_order(X, k=10, fit_mask=None, refinements=2)` its `order`, and `drawn_path(adata, "principal_curve", basis, dims, cells=None, fit_cells=None)` sets `obs["drawn_path"]` with it (the generated code calls this). `panel_state()["loop_fit"]` rounds `centre`, `axes` and `curve` to 4 significant digits (display only, about half the JSON); the stored fit, cache, order, replay and generated code stay full precision.
- Doublet Detection with scDblFinder before the Cluster step: it uses `obs["leiden"]` when present (results unchanged) and otherwise scDblFinder's built-in fast clustering (`clusters_col=True`, for both backends) instead of failing with "Column leiden not found". The history records the choice as the param `clusters` (`"leiden"` or `True`), so a replay and the generated code repeat it even if a leiden column appears later; entries without it replay as `"leiden"`.
- `sclab._compat.Feature` has a new field `steps`: the names of the steps (as in `Session.steps()`) that need the feature (e.g. `FEATURES["pydeseq2"].steps == ("differential_expression",)`; `()` for features no step needs, such as `jscatter`), for a UI to tell which steps a missing package affects. A test checks every name is a registered step.
- 10x mtx folders with a file-name prefix, as GEO's `GSM123_matrix.mtx.gz`, `GSM123_features.tsv.gz`, `GSM123_barcodes.tsv.gz` (legacy: uncompressed `<prefix>genes.tsv`), are read by `sclab.io.read_adata` and found by the Workspace listing and `peek_shape`: the prefix before `matrix.mtx[.gz]` is detected (unprefixed folders: unchanged). New `sclab.io.mtx_missing(path) -> list[str]`: the expected file names, with the prefix, that are absent (`["GSM123_barcodes.tsv.gz"]`; empty: readable). A folder with files of several prefixes is not an mtx folder (`is_mtx_dir` False, `peek_shape` None); `mtx_missing` and `read_adata` raise `ValueError` naming the prefixes.
- Guided Pseudotime in stages (one step, one run): new params `cells_key` (an obs column, None: all cells, the default) and `cells_values` (its categories to keep; default all) for the cells taking part, and, for the first order, `order_method` (`"Draw"`, the default, or `"Auto"`), `order_rep` (an obsm key) and `order_dims` (its columns; 2 for now). Cells left out get NaN in `obs[key_added]` and NaN rows in `obsm[key_added + "_path"]`/`"_path_derivative"`, and take no part in the order nor the fit. Without `order_rep`/`order_dims` (e.g. older histories) they are the guide's `basis`/`dims`; a guide of `"auto"` orders by Auto; the history records the order used. Reasons: "No cells selected", "Embedding changed · redraw the path" (a guide drawn on other axes than `order_rep`/`order_dims`), "Draw needs exactly 2 components", "Auto uses 2 components for now", "Choose an 'Embedding'" (Auto without one), and "<label> '<value>' not found" for an unknown column or category. A run reuses the order while only Fit or Start change, and the fit while only Start changes (same results, bit for bit). `sclab.tools.cellflow.drawn_path`, `path_signal`, `pseudotime` and `estimate_start` take `cells=None`, a boolean mask of the cells taking part (`"auto"` fits its path around them only); the generated code passes it. Dashboard: Subset by and Categories controls; the drawing's preview and Plot signal use the subset. Defaults: results unchanged.
- `sclab.tools.cellflow.path_is_closed(path)` is public: whether a path drawn for Guided Pseudotime (SVG path data, or `"auto"`) is closed, i.e. its ends are closer than 5% of its length (`CLOSED_TOLERANCE`), so `pseudotime` treats it as periodic.
- `sclab.io.gene_values(store, gene, layer=None, *, var_names="gene_ids")` also finds a gene by the names `read_adata` gives the AnnData: a name not in the store's var index is looked up in its var column `var_names` (the one `read_adata(..., var_names=...)` promotes; default `"gene_ids"`, as there). Names in the index are found as before.
- `Session.unset(step, names, *, slot=None)` forgets the params' values set by `run` or `panel_state`, so they follow their defaults again (a value no longer offered blocks the run with "<label> '<value>' not found" until it is changed or unset). `KeyError` for a name that is not a param of the step.
- `sclab.tools.cellflow.path_signal(adata, use_rep, roughness=0.0)` and `sclab.tools.cellflow.pseudotime_curve(adata, key="pseudotime")`: the data of Guided Pseudotime's "Plot signal" (`(cells, curve, snr)`: each dimension of `use_rep` along the drawn path, the curves `pseudotime` would fit at 200 positions, and each dimension's SNR relative to the largest) and of "Plot fitted pseudotime curve" (`obsm[key + "_path"]` at the cells with a pseudotime, sorted by it), for another UI to plot. The dashboard's buttons call them; their plots are unchanged.
- `sclab.session.Session` takes an AnnData read with `sclab.io.read_adata(..., lazy=True)` (X and the layers still in the Zarr store). Steps that read X or the layers, or change the cells (QC, Preprocess, PCA, Integration, Doublet Detection, Differential Expression, Subsample Cells, Keep/Drop selected), have the `panel_state()` reason "Load the data into memory first" and `run()` refuses them; Neighbors, UMAP (when its graph's representation is in obsm), Cluster, Transfer Metadata, Guided Pseudotime, Attach Metadata and Combine Doublet Calls run. Gene Expression runs for X and the layers with a gene-major copy in the store, and `sclab.utils.gene_values(adata, gene, layer)` reads them from it. New `Session.load_x(progress=None)` loads X and the layers (as `sclab.io.load_x`, then the session is as one of an eagerly read AnnData) and `Session.bytes_to_load`, the memory they will take (None once loaded): the decoded stored size, with sparse `indices`/`indptr` counted at the int32/int64 they are cast to on reading, so it can exceed the stored size. The `progress` total of `load_x` and `sclab.io.read_adata` is the decoded stored bytes read, so progress still ends at total. `Session.estimate()` and `sclab.estimate()` take shapes and stored values from the store's metadata (same numbers as with X loaded). `sclab.utils.layer_keys` also lists the layers still in the store. Custom steps opt in with the class attribute `lazy_ok = True`. `Session(..., copy=True)` of such an AnnData raises `ValueError`. Eagerly read data: unchanged.
- Guided Pseudotime runs headless: its inputs are schema params (Filter by distance, Use representation, Roughness, SNR, Key added) plus `guide`, the path drawn on the plot: `{"path": <SVG path data in the plot's coordinates, or "auto">, "basis": <obsm key, or None for obs columns>, "dims": [x, y]}` (column positions, or obs column names). Drawing (Start drawing, Automatic drawing) sets it and the history records it, so a replay and the generated code recompute `obs["drawn_path"]` from it: `Session.run("Guided Pseudotime", {"use_rep": "X_pca", "guide": {"path": "auto", "basis": "X_umap", "dims": [0, 1]}})`. New `sclab.tools.cellflow.drawn_path(adata, path, basis, dims=(0, 1), residue_threshold=1.0)` sets `obs["drawn_path"]` and `uns["drawn_path"]` as drawing does (the smoothing and projection moved there from the plotter and the step, unchanged). A path drawn on a rotated plot has no guide: the run uses the existing `obs["drawn_path"]`, as before, and the code says so. Use representation offers the obsm keys (no longer the layers, which it could not use) and defaults to `X_pca`. Drawing, Plot signal, Plot fitted pseudotime curve and Plot start stay in the dashboard. Schema: `Float(..., log=True)` (a log slider) and `Data` (a JSON value set by an interaction, no control).
- Where a periodic (cell cycle) pseudotime starts: `sclab.tools.cellflow.estimate_start(adata, time_key="pseudotime", smoothing=1e-4, counts_key="total_counts", layer=None)` fits `log1p` of the total counts per cell (`obs[counts_key]`, else the sum of `layer`: `"counts"` if present, else X if it holds raw counts) along the pseudotime with a periodic smoothing spline (on 100 bins) and puts the start at its steepest drop (division); if the steepest rise is over 2x steeper than the steepest drop, the pseudotime runs backwards and it is flipped. It does not modify `adata` and returns `offset`, `flip`, `position` (the drop on the computed pseudotime), `confidence` (`1 - steepest rise / steepest drop`, in [0, 1]; below 0.6, `low_confidence`: the drop is unclear), `cells` (each cell's pseudotime and log total counts) and `curve` (the fit at 201 positions), the data of the dashboard's plot. `sclab.tools.cellflow.apply_start(adata, time_key, offset, flip, **record)` sets the start in place (`((-t if flip else t) - offset) % 1` of the pseudotime as computed: a start set before is replaced; with `flip`, `obsm[key + "_path_derivative"]` changes sign) and records `{"offset", "flip"}` and the other keyword arguments, verbatim, in `uns[key]["params"]["start"]`. Guided Pseudotime: new params Start ("As drawn", the default and the behaviour so far; "Total counts drop", with Smoothing; "Manual", with Start offset and Reverse direction), applied after computing the pseudotime of a closed path (an open path with another Start is a validate reason), recorded in the history, the generated code (`estimate_start` then `apply_start`, or `apply_start` with the manual values; it passes `mode`, `smoothing` and `confidence`, so its record equals the run's; "As drawn" adds no code) and `uns[key_added]["params"]["start"]` (`mode`, `smoothing`, `offset`, `flip`, `confidence`, NaN unless detected; none for "As drawn"). Without `obs["total_counts"]`, "Total counts drop" sums the dashboard's counts layer (recorded in the history and as `layer=counts_layer` in the generated code when it is not `"counts"`, which `estimate_start` sums by default); on an AnnData read with `read_adata(..., lazy=True)` before `load_x`, it has the reason "Load the data into memory first" ("As drawn" and "Manual" run). Dashboard: a "Plot start" button shows the log total counts of the cells along the pseudotime as computed, the fit and the chosen start, redrawn as Start, Smoothing, Start offset and Reverse direction change, with the confidence ("Drop unclear: adjust smoothing or set the start manually" when low); switching from "Total counts drop" to "Manual" starts from the detected offset and direction.
- Attach Metadata runs headless: its inputs are schema params (`path`, `target`, `on`, `key`, `columns`, `overwrite`; options follow the table and the dataset), so `Session.run("Attach Metadata", {"path": "uploads/meta.csv", "key": "sample"})` attaches a table as the dashboard does (same history, generated code and data). `path` is the table file, relative to the working directory: a web app writes the upload there first (e.g. into Pyodide's file system). `on` defaults to the first column, `columns` to the others. It records its columns in the results registry. An unreadable table is a validate reason ("Cannot use <path>: ..."). The file picker and the match preview stay in the dashboard; its panel looks as before.
- Gene Expression runs headless: it declares its params as a schema (Gene, Layer, Horizontal axis, Color scale), so `Session.steps()` lists it as available and `Session.run("Gene Expression", {"gene_input": ..., ...})` records the same history entry as the dashboard (a view: no data changed, no generated code). The values it plots are `sclab.utils.gene_values(adata, gene, layer)`, for another UI to draw. Its panel looks as before; the Horizontal axis no longer offers `is_selected`, which it listed only until the first change of the data. Schema: a `Text` param with `options` is typed with completion (a Combobox in the dashboard); a value not offered becomes the default.
- `sclab.tools.group_summary` works on an AnnData read with `sclab.io.read_adata(..., lazy=True)` before `load_x`: it reads only the requested genes from the store's gene-major copy of X or of `layer` (same output as with X loaded; `KeyError` for a layer without a copy). No new parameter.
- `sclab.io.gene_values(store, gene, layer=None)` reads a layer's gene-major copy (`layers/<name>/csc`); `sclab.io.write_web_zarr(adata, path, csc_layers=None)` writes one for the chosen layers (converted to CSR, so a dense layer reads back sparse). Default: the layer the Gene Expression step plots by default (the log-normalized layer kept when X is scaled), else none. Each copy costs more than its CSR matrix because of its small chunks: on synthetic data 1.6-2.1x for counts, 3.0-3.5x for log-normalized values.
- `sclab.io.read_adata(..., progress=None, lazy=False)`: `progress(bytes_read, bytes_total)` is called while X and the layers of a `.zarr` or `.h5ad` (also a URL, after the download) are read in pieces of about 32 MB, with the exact decoded size from the store metadata as the total; raise from it to cancel (nothing partial is returned). `lazy=True` (`.zarr` only) reads obs, var, obsm, uns and the rest but leaves `adata.X` None and the layers empty; `sclab.io.load_x(adata, progress=None)` loads them later, in place (cancelling leaves `adata` unchanged). Results are the same as an eager `read_adata`. Pyodide-safe: no threads, reads go through the same zarr/fetch store.
- `sclab.io.open_zarr(path_or_url)`: the zarr group of a local `.zarr` folder or an http(s) URL, opened read-only as `read_adata` opens it (natively fsspec/aiohttp for URLs; in Pyodide the fetch-based store, no threads or fsspec). The private `sclab._io._zarr_group` stays as an alias.
- Keep only the highly variable genes, to save memory: `sclab.preprocess.preprocess(..., subset_hvg=True)` subsets `adata` (X and every layer, the counts too) to the HVGs right after selecting them, before normalization, log1p and scaling; the kept genes get the same values as without it (per-cell totals and weighted library sizes are computed over all genes first). It needs HVG methods (`ValueError` otherwise) and records `{"n_dropped", "n_kept"}` in `adata.uns["sclab"]["subset_hvg"]`. Dashboard Preprocess step: "Keep only HVGs" checkbox (default off; recorded in the history, `subset_hvg=True` in the generated code; Run is blocked without HVG methods). `sclab.estimate("preprocess", {..., "subset_hvg": True})` models the smaller peak from `n_top_genes` (2000 per method if not set). Synthetic 20,000 cells × 20,000 genes (40M values), native: peak 336 MB keeping ≤4,000 HVGs vs 664 MB with all genes (predicted 312 / 658 MB); the Preprocess model was refit (`nnz_kept` term) with `benchmarks/step_resources.py` (new `preprocess_subset_hvg` variant, `STEPS=preprocess_subset_hvg`).
- Results registry: after a successful run, steps record what they produced and where in `adata.uns["sclab"]["results"]` (one JSON string, like the history; nothing moves): `id`, `step`, `kind` (`table`, `obs_columns`, `var_columns`, `embedding`, `graph`), `location` (e.g. `{"obsm": "X_2Dumap"}`, `{"uns": "differential_expression", "table": "table"}`), `title`, `history` (index of the history entry) and `created`. Differential Expression, Cluster, Doublet Detection, Combine Doublet Calls, Integration, Neighbors, UMAP, PCA, Transfer Metadata and QC record theirs; a re-run overwriting the same data replaces its record. `sclab.read_results(adata)` and `Session.results()` list them, leaving out results whose data was removed; data saved by older sclab get them rebuilt from the step history (written only when a step runs). Custom steps declare theirs with a static `outputs(params, adata)` method (developer guide "Custom steps").
- `sclab.tools.group_summary(adata, genes, groupby, layer=None)`: per group and gene, the number of cells, mean expression and fraction of cells with a nonzero value, as a long DataFrame (the numbers of a dot plot). Reads only the given genes; sparse data stay sparse.
- `sclab.tools.score_genes(adata, gene_list, ...)`: gene set scores (mean of the set minus the mean of control genes sampled from matching expression bins), a numpy/scipy port of `scanpy.tl.score_genes` (BSD-3-Clause) with the same parameters (`layer` in place of `use_raw`) and the same scores for the same `random_state`, without scanpy or numba. Cites Satija et al. (2015) and Scanpy.
- `sclab.tools.de(method="pseudobulk_deseq2")` and `sclab.tools.differential_expression.pseudobulk_pydeseq2`: pseudobulk DESeq2 (Wald test) with PyDESeq2, next to `pseudobulk_limma` and `pseudobulk_edger`, with the same pseudobulk samples (`sample_key` or pseudo-replicas), design and filterByExpr gene filter; the table adds `baseMean` and `lfcSE`, and `padj` is NaN for genes removed by DESeq2's independent filtering. New extra `de-deseq2` (`pydeseq2>=0.5.4`); also in the Differential Expression step. Cites DESeq2 (Love, Huber & Anders 2014) and PyDESeq2 (Muzellec et al. 2023).
- Barcode-rank plot of the QC step for a file read with a barcode cap: the curve of all the barcodes of the file (from `adata.uns["sclab"]["top_barcodes"]`, thinned to about 4,000 points) is drawn below the loaded cells, with a dashed vertical line at the cut-off. Plotly only (jscatter/static backends fall back to plotly for this plot); other plots are unchanged.
- `SCLabDashboard("file.h5")` applies the loader's default barcode cap (500,000) to a 10x `.h5` path and records it in the history and the generated load line; new `max_barcodes=` argument (None: the default cap, 0: no cap).
- `sclab.preprocess.subsample_obs(adata, n, groupby=None, random_state=0, copy=False)` keeps `n` randomly chosen cells (in place by default, original order, deterministic for a seed); with `groupby` each group of that obs column keeps cells in proportion to its size (largest-remainder rounding, exactly `n` in total, at least one per group when `n` is at least the number of groups). Dashboard and `Session`: a "Subsample Cells" step (Number of cells, Stratify by, Random seed) under Processing, recorded in the history and the generated code and replayed with it; not part of the Standard workflow.
- `sclab.tools.differential_expression.excel_bytes(result)` is public: a differential expression result (`adata.uns` entry) as .xlsx bytes, one sheet per contrast plus `params`; imports without ipywidgets. The old import from the dashboard step module keeps working.
- Resource estimates: `sclab.estimate(step, params, adata)` and `Session.estimate(step, params=None)` return `{"memory_bytes", "seconds_hint", "basis"}`, the rough peak extra memory and single-threaded time of a run from the data's shape (cells, genes, stored values, HVGs, representation width, neighbors, batches), for QC, Preprocess, PCA, Neighbors (k-NN and BBKNN), UMAP, Cluster, Integration (cca, harmony, rpca, cca_anchors, mcca, procrustes), Doublet Detection (scrublet) and Differential Expression (cell-level and pseudobulk); None for the others. Scaled for wasm under Pyodide. `Session.panel_state()` includes it as `"estimate"`. Models fitted by `benchmarks/step_resources.py` (also runnable under Pyodide). `sclab.SLOW_ABOVE_N_CELLS` (20,000): above it the exact k-NN gets slow in the browser.
- Workflows (`sclab.workflows`): TOML templates of an analysis listing steps in order, with optional conditions (`has_batches`, `has_counts`), per-step defaults and plot state. Built-ins "Standard", the default (Integration defaults to Seurat rPCA when the data has batches; turn it off with `workflow=""` or the picker's "(none)"), and "Transfer metadata". `SCLabDashboard(adata, workflow=...)` and a Workflow picker (with Import…) list the workflow's steps first and the rest under "More steps"; `Session(adata, workflow=...)`, `Session.set_workflow()`, `Session.steps()` (new `slots` field) and `run(..., slot=...)` for repeated steps. `Workflow` is editable data (`add_slot`, `remove_slot`, `move_slot`, `duplicate_slot`, `set_slot`, `validate`, `to_toml`, `to_dict`/`from_dict`). See the user guide page "Workflows".
- `Session.steps()` entries have `needs`, the pip/micropip distributions missing for an unavailable step (e.g. `["scrublet"]`), and `Session.refresh()` re-checks availability after installing packages, keeping the data and history.
- `Session.panel_state()` (and `Step.panel_state()`) has `needs`: the pip/micropip distributions missing for the chosen method, flavor or backend when a missing optional package makes it `unavailable`, e.g. `["pydeseq2"]` for Differential Expression with `method="pseudobulk_deseq2"`, `["pylimma"]`, `["edgepython"]`, or `["scrublet"]` for a Doublet Detection flavor; `[]` otherwise. Names come from the same registry as `steps()[].needs` (`sclab._compat.FEATURES`); a step's `unavailable()` reports them by returning a `sclab._compat.Missing` (a `str` with `needs`), as `sclab._compat.missing()` does.
- `Session.replay(entries, on_step=None)` replays history entries (as `history()` returns them) with their recorded params and returns the new entries; `on_step(i, n, entry)` is called before each step. `Processor.apply_step_history(on_step=None)` takes the same callback.
- `sclab.io.read_adata(path, max_barcodes=N)` loads only the N barcodes with the most counts from an unfiltered 10x `.h5` (v3 or legacy), streaming the file instead of reading the whole matrix: exactly N, ties at the cut-off broken by file order. The totals of all barcodes, the cut-off and the barcode count are kept in `adata.uns["sclab"]["top_barcodes"]` (for a knee plot). On a 2.7 M-barcode file, `max_barcodes=50_000` peaks at ~0.7 GB instead of ~1.8 GB. Other formats raise `ValueError`. Dashboard loader and Workspace "+ Load": a "Max barcodes" field for 10x `.h5` files (default 500,000; 0 = no cap) showing the file's barcode count; the cap is written to the history and to the generated script's load line.
- Headless use of the steps: `sclab.session.Session(adata, counts_layer=None, batch_key=None)` lists the steps (`steps()`), returns a step's panel as plain JSON (`panel_state(step, params)`), runs steps and their actions (`run()`, `run_action()`, e.g. "Drop doublets"), and returns the history and generated code (`history()`, `to_code()`), with no ipywidgets, plotly or IPython. Results, history and generated code are the same as the dashboard's. `panel_state()` reports `unavailable` (the step can't run here, e.g. a missing package) separately from the input checks; `step_schema()` adds `category`, `hidden` and `description`. Developer guide "Custom steps", section on headless use.
- `sclab.read_step_history(adata)` returns a dataset's step history.
- `import sclab` no longer imports ipywidgets, plotly, itables or IPython; they load when a dashboard is built.
- Steps can declare their parameters as a schema (`params = [Int(...), Choice(...), ...]` and `actions = [Action(...)]` from `sclab.dataset.processor.schema`) instead of building ipywidgets; the dashboard renders the controls from it, and `panel_state()` / `schema.step_schema()` return the same panel as plain JSON for other interfaces. Options and defaults can follow the dataset (layers, obs columns, obsm keys, batch key, counts layer). Steps also get `short_label`, `pipeline` and `order` (also through `register_sclab_method`). This is now the documented way to write custom steps (developer guide "Custom steps"); steps that build their own widgets keep working. UMAP, Cluster, QC, Preprocess, PCA, Neighbors, Integration, Transfer Metadata, Doublet Detection and Differential Expression use it; their panels look as before (DE: its results viewer stays in the dashboard; headless runs store the results in `adata.uns` as before). A param's label can follow the params (DE's "Override layer (<layer>)").
- N-batch CCA integration: `sclab.preprocess.mcca_integrate(adata, key)` (multiset CCA, Kettenring 1971, weighted by √eigenvalues, low-memory implicit whitening; works on sparse X) and `sclab.preprocess.procrustes_integrate(adata, key, reference_batch=None)` (pairwise CCA spaces aligned by orthogonal Procrustes, Schönemann 1966; with `reference_batch`, only pairs with a reference). Output in `obsm[f"{basis}_mcca"]` / `obsm[f"{basis}_procrustes"]`, parameters in `uns`. Dashboard Integration step: new flavors "mcca" and "procrustes" (on the highly variable genes of X, or on a chosen representation).
- Dashboard: Doublet Detection has an "Iterations" control for doubletdetection (`n_iters`, default 10, the library default), recorded in history and generated code.
- Public `sclab.io` module with `read_adata`, `write_web_zarr` and `gene_values`. Generated code loads data with `sclab.io.read_adata(...)`; the old `sclab._io` names keep working.
- Plot: "Normalize per group" also applies to category counts with a categorical Color: each group's counts become fractions of that group's cells, drawn as side-by-side bars (pinned views and generated code too).
- Docs: CPU-only install of the `scdblfinder-py` extra on Linux x86_64 (`xgboost-cpu` plus `pip install --no-deps pyscdblfinder`), which avoids the ~197 MB `nvidia-nccl-cu13` download that PyPI `xgboost` 3 requires. The Pyodide smoke test now also runs scDblFinder through pyscdblfinder.
- `sclab.io.read_adata` reads http(s) URLs (`.h5`, `.h5ad`, also gzip-compressed, downloaded to a temporary file; `.zarr` read in place) and local `.zarr` stores, so a generated script's load line is `read_adata(...)` for both formats, locally and from a URL. Natively a `.zarr` URL needs `fsspec` and `aiohttp`; in Pyodide, h5ad downloads go through JavaScript `fetch` into the in-memory file system and `.zarr` URLs through a small fetch-based zarr store, both needing JSPI.
- `sclab.io.write_web_zarr(adata, path)` writes a Zarr v3 store for serving over HTTP (consolidated metadata, zstd, ~64 MB shards, smallest index dtypes) with a gene-major CSC copy of X under `X/csc` that anndata ignores; `sclab.io.gene_values(store, gene)` reads one gene's column from it with a few small range requests.
- Dashboard: a full-screen button (top of the plot controls; hidden where the browser doesn't allow full screen, e.g. some VS Code or Colab setups) and drawers that collapse the steps column and the plot controls to a thin strip. Drawer state is saved with the dashboard settings.
- Plot height follows the window by default ("auto" toggle next to the height slider; moving the slider switches to manual; full screen fills the screen; minimum 400 px).
- Plot: categorical metadata columns can go on the axes. Category × number draws violins (one per category, split by a categorical Color, with a box inside); category alone draws cell counts per category (stacked by Color); category × category draws stacked proportions. A 1D histogram with a categorical Color overlays one histogram per group, with a "Normalize per group" option. Violins are computed in Python (binned KDE), so they stay fast at 1M cells (~1 s vs ~70 s for plotly's own violins). Pinned views, thumbnails and generated code support the new plots. A numeric Color is ignored on these plots, and box/lasso selection does nothing on them.
- `sclab.tools.doublet_detection.combine_doublets(adata, methods=None, rule="any"|"majority"|"all")` combines the calls of the doublet detection methods that were run into `obs["doublet_label"]` (singlet/doublet) and `obs["doublet_n_calls"]` (how many methods called each cell). Doublet scores and per-method calls are unchanged.
- Dashboard: the Doublet Detection step combines the calls below Run ("Combine calls": Rule, Methods, Combine, Drop doublets). Calls are combined automatically after each detection run with the current rule and methods; the controls stay disabled until a method has run. "Drop doublets" removes the combined doublets through the same row filter as "Drop selected", so it is recorded in history and generated code; each combine is recorded as its own `combine_doublets(...)` entry.
- `sclab.preprocess.add_metadata(adata, table, on=..., key=None, target="obs"|"var")` adds the columns of a metadata table (DataFrame, `.csv`, `.tsv`/`.txt`, or `.xlsx` with openpyxl) to `obs` or `var`. Rows match the index or an existing column (e.g. a per-sample table mapped through `obs["sample"]`); keys are compared as text. Duplicate keys or no match at all raise an error; unmatched cells/genes get missing values and one warning. Clashing column names get a `_1` suffix unless `overwrite=True`; text columns become categorical.
- Dashboard: "Attach Metadata" step (first in Processing) wraps `add_metadata`, with a file picker (files, URL, upload; uploads are saved under `uploads/`), a match preview, and generated code that reads the file by path.
- `add_metadata` and the Attach Metadata step read gzipped tables (`.csv.gz`, `.tsv.gz`, `.txt.gz`); the file picker lists them and uploads/downloads accept them. A name clash keeps the double extension (`meta-2.csv.gz`).
- Workspace: a "Save" button (`Workspace.save(name=None, path=None, overwrite=False, compression=None)`) writes the active dataset, with its history, views and settings, to an `.h5ad` file (default `<workspace_dir or cwd>/<name>.h5ad`). Optional gzip compression (off by default; readable by every HDF5 reader). It refuses to replace an existing file without "Overwrite" and never overwrites a dataset's source file. After saving, the dataset is read back from the saved file when reopened. Under Pyodide, Save downloads the file through the browser.
- Workspace: an "Unload" button (`Workspace.unload()`) closes the active dashboard but keeps the dataset listed; choose it again to reopen. It applies the same checks as switching datasets (refused while a step runs, edits written to `workspace_dir` or refused without one). Rename, Remove and Unload are disabled while no dataset is active.
- Seurat anchor integration: `sclab.preprocess.seurat_integrate(adata, key, method="rpca" | "cca")` and new Integration step flavors "rpca" and "cca_anchors". A port of Seurat 6.0.0's `RPCAIntegration` / `CCAIntegration` + `IntegrateEmbeddings` (MIT): finds, filters and scores anchors, then corrects the joint PCA (default `X_pca` → `X_pca_rpca` / `X_pca_cca_anchors`). Any number of batches, merged in Seurat's guide-tree order, or mapped onto one or more `reference_batch`es. Seurat v5 defaults (`dims=30`, `k_anchor=5`, `k_score=30`, `k_weight=100`, `k_filter=None`). Uses exact nearest neighbours and runs without scanpy, numba or R (also in Pyodide). With exact search on both sides it reproduces R Seurat to ~1e-9 relative (same anchors, scores and merge tree); against Seurat's approximate defaults (annoy, irlba) anchors overlap ≥ 99.8% and embeddings correlate ≥ 0.99999. The existing "cca" flavor (`cca_integrate`) is unchanged. A diagnostic `obs` column `{adjusted_basis}_anchor_score` sums the scores of the anchors each cell is part of (low or 0 = weak or no anchors, so its correction is extrapolated from neighbours; flags populations present in only one batch); the anchor table itself is not stored. The step refuses batches smaller than max(dims + 1, k_weight) cells (100 by default) before running, naming them. Peak memory at 20k cells × 3 batches × 2000 genes: rpca ~0.4 GB, cca ~0.5 GB.
- `adata.uns["sclab"]["X_scaled"]` records whether X was scaled (`False`, `True`, or the `group_by` column for per-group scaling), inferred from the step history for older datasets; helpers `x_scaled()`, `unscaled_layer()`, `layer_scaled()` in `sclab.utils`
- Warnings for cell-level DE on scaled data (step: a non-blocking note below Run; `sclab.tools.de`: `UserWarning`): fold changes are not meaningful on scaled data; with per-group scaling, wilcoxon/t-test scores and p-values are affected; logreg depends on the scaling
- User guide page "Reproducing an analysis": the History tab's generated script, and saving, loading and replaying a step history (`save_step_history()`, `load_step_history()`, `apply_step_history()`)
- Neighbors with Group By Batch (step and `sclab.preprocess.neighbors(batch_key=...)`) runs without bbknn, numba or scanpy: a port of bbknn 1.6.0 with exact per-batch kNN and trimming. `backend="auto"` still calls bbknn through scanpy when both are installed, so existing results don't change. The port matches bbknn's exact `cKDTree` search: identical neighbors, connectivities within 1e-5. It differs from bbknn's approximate default (pynndescent).
- JupyterLite demo (`jupyterlite/`): build config pinning Pyodide 314.0.7, a demo notebook with a synthetic dataset and the dashboard, and `build.sh` (`--wheel` bundles a locally built sclab until 0.5 is on PyPI)
- ALRA warns when its dense memory estimate exceeds 2 GB
- Neighbors and Cluster (steps, `sclab.preprocess.neighbors()` and new `sclab.tools.cluster.leiden()`) run without scanpy: `backend="auto" | "native" | "scanpy"`, `"auto"` = scanpy when installed (results unchanged). The port uses exact kNN (scikit-learn) and umap-learn's fuzzy simplicial set: distances identical to scanpy's exact path, connectivities within ~4e-6 (umap-learn ≥ 0.5.12); Leiden labels identical to scanpy's igraph flavor for the same graph and seed. Above 4096 cells scanpy uses approximate neighbors, the port stays exact. Group By Batch still needs bbknn
- UMAP (step and `sclab.tools.embedding.umap()`) runs without scanpy or umap-learn: a NumPy port of umap-learn's `simplicial_set_embedding` (same spectral initialization, epoch schedule and gradients; each epoch's updates applied as one vectorized step and numpy random numbers, so layouts are deterministic per seed but not identical to umap-learn's; trustworthiness and cluster separation match scanpy's). `"auto"` = scanpy when installed
- Cell-level DE (`sclab.tools.de()` wilcoxon, t-test, logreg and the dashboard step) runs without scanpy: a port of `scanpy.tl.rank_genes_groups` that keeps X sparse; results bit-identical to scanpy 1.12.5. `"auto"` = scanpy when installed. DE records the Welch / Wilcoxon / Mann-Whitney and Benjamini-Hochberg citations
- `pseudobulk_pylimma()` fits all genes at once (batched voom-weighted least squares replacing pylimma's per-gene loop, pylimma 0.2.0 and 0.3.0 only, scoped to sclab's call): ~1.5 s instead of ~20 s for 20k genes × 24 samples, results within ~1e-11 of pylimma. Genes with missing values, zero weights or near-singular fits still go through pylimma's own loop
- `regress_out` on a categorical key works without scanpy
- `preprocess(n_top_genes=...)` and an "N top genes" field in the Preprocess step (empty = method default, as before)
- scrublet doublet detection works without annoy, umap-learn or numba (e.g. in Pyodide with `micropip.install('scrublet', deps=False)`): exact neighbors are used when annoy is missing. With annoy installed nothing changes
- QC, Preprocess and PCA (steps and `sclab.preprocess.qc()` / `preprocess()` / `pca()`) run without scanpy: `backend="auto" | "native" | "scanpy"`, where `"auto"` uses scanpy when installed (results unchanged) and otherwise sclab's port of the scanpy 1.12 functions (identical results; seurat_v3 HVG with a batch key within ~1e-3 of scanpy 1.12.5). PCA stays exact (scikit-learn ARPACK on the sparse matrix, float32, scanpy's sign convention). Generated code names `backend="native"` when the port ran; the step's tool line says which ran
- `sclab.preprocess.highly_variable_genes(adata, methods=..., combine="union" | "intersection")`: several HVG flavors (seurat, cell_ranger, seurat_v3, seurat_v3_paper) combined, with one `highly_variable_<method>` column each. Preprocess step has "HVG methods" and "HVG combine" controls (default seurat ∪ seurat_v3_paper, as before). seurat_v3 flavors need `scikit-misc`
- `pseudobulk_edgepython()` runs without numba (e.g. in Pyodide): sclab swaps NumPy versions of the edgepython kernels it uses into edgepython 0.5.1 (results within ~1e-8 of numba; ~10–15× slower than compiled numba, ~40 s for 20k genes × 24 samples). With numba installed nothing changes; an unsupported edgepython version without numba raises `ImportError`
- `pseudobulk_pylimma(edger_preprocessing=True)` works without edgepython: sclab's own filterByExpr and TMM (identical results) are used when edgepython is not installed; the dashboard no longer turns edgeR preprocessing off then
- Dashboard steps show the tool behind them in a small grey line below Run (e.g. "Python · scanpy.pp.pca", "R · scDblFinder::scDblFinder"), following the method/flavor/backend controls
- Doublet Detection step: R / Python backend dropdown for scDblFinder, shown only when both backends are installed (default Python when installed, else R, as `backend="auto"`); the Python backend runs in the background. Generated code names `backend="python"` when it was used
- sclab installs and runs in Pyodide (WebAssembly): `import sclab` loads no scanpy, numba, R or other optional package, and the dashboard builds without them. Steps whose package is missing stay visible with Run disabled and the reason plus install command (e.g. "Needs scanpy: pip install 'sclab[scanpy]'"; a micropip command under Pyodide); a step that cannot be built shows a panel saying what to install. Under Pyodide steps run inline (no background jobs; the Settings checkbox is disabled)
- `sclab.optional_dependencies()`: table of optional features, whether their packages are installed and how to install them
- Pyodide smoke test (`tests/pyodide/`, node) and an optional CI job for it
- `scdblfinder(backend="auto" | "python" | "r")`: `"python"` runs pyscdblfinder (new `scdblfinder-py` extra: `pyscdblfinder`, `igraph`), with a port of scDblFinder's fast clustering for `clusters_col=True`; works without R, including in Pyodide. `"auto"` uses Python when pyscdblfinder is installed, even when R and scDblFinder are too (the scores of the two differ a little), and R otherwise. Options not ported (samples, known doublets, ...) raise `NotImplementedError` on the Python backend
- Warning when the installed R scDblFinder and R xgboost versions don't work together (scDblFinder < 1.24 with xgboost ≥ 3, or < 1.27.9 with xgboost ≥ 3.4): the classifier then fails silently and scores are the starting heuristic. Results are not changed
- Citation tracking: methods record the references they rely on (the method's paper plus tools such as scanpy, anndata, igraph, UMAP, scikit-learn) in `adata.uns["sclab"]["citations"]` and for the session; `sclab.active_citations(adata=None, format="text" | "bibtex" | "ris" | "dict")`, `sclab.citation(key)` and `sclab.known_citations()` return them. Dashboard History tab has a Citations panel with Copy and "Download .bib". Library functions gained numpydoc "References" sections
- Dataset loader (Workspace "+ Load" and `SCLabDashboard()` without data) with four sources: Files (browse the notebook's folder for `.h5ad`, 10x `.h5` and mtx folders, with size and shape, never above the notebook folder), URL (downloaded into `workspace_dir/downloads/` and re-downloaded by the generated script), Upload (saved to `workspace_dir/uploads/`; meant for small files, warns above ~200 MB) and Defined in notebook. In a Workspace, picked files are added without reading them and opened only if no dataset is active
- Dashboard Settings tab sections Data (counts layer, batch key), Steps (background steps on/off, random seed: empty = each step's default), Plots (theme, colorscale, categorical palette, plus the existing backend, 3D points, min. size, 3D full resolution) and Tables (keep tables loaded when hidden). Settings are saved in `adata.uns["sclab"]["settings"]` and restored when a dashboard is built; explicit `SCLabDashboard(...)` arguments take precedence. Changing a setting moves step controls that still hold the previous setting's value and leaves the others alone
- Dashboard steps check their inputs: Run is disabled with the reason shown below it while something required is missing (e.g. Integration without a GroupBy column of at least 2 batches, UMAP/Cluster without a neighbor graph, PCA on raw counts), and `step.run()` raises `ValueError` then. Errors from a run, a background job, a redraw after it or a control callback are shown in red below the step's Run button (details still in Logs), and Keep/Drop/Label errors below the selection actions
- Pinned views: thumbnails (drawn in the kernel, kept in memory only, redrawn when the data changes), PNG export (per pin, chosen dpi), "Code" with a plotly express snippet reproducing the pin, left/right reordering, gene-expression pins (gene, layer and colorscale; badges when missing), and snapshot-only pins of custom figures. "Min. size" is saved in pins
- `sclab.utils.LazyOutput`: an Output widget built only while shown
- Dashboard Differential Expression step rebuilt on `sclab.tools.de()`: method dropdown (wilcoxon, t-test, logreg, pseudobulk limma, pseudobulk edgeR; Python only), layer chosen per method with an "Override layer" checkbox, optional cell identity, and for pseudobulk a sample key or the number of pseudo-replicates. Run is disabled with the reason when a backend or a suitable layer is missing. New results viewer: analysis, contrast and identity pickers, gene-first sortable table, logreg note, collapsible parameters, and "Export Excel" (one sheet per contrast plus parameters)
- `sclab.tools.de()`: one entry point for `"wilcoxon"` (default), `"t-test"`, `"logreg"` (scanpy) and `"pseudobulk_limma"` / `"pseudobulk_edger"` (pure Python). Returns one long table (`contrast`, `cell_identity`, `gene`, `logFC`, `score`, `pval`, `padj`, `mean_cnd`, `mean_ref`, `pct_cnd`, `pct_ref`, plus method extras), also stored in `adata.uns[key_added]` with its params. Reference "rest" for all methods, per-identity contrasts with `cell_identity_key`, layer chosen per method (log-normalized `X` for scanpy methods, which refuse raw counts; `"counts"` for pseudobulk), and `sample_key` for real replicates
- `pseudobulk_edgepython()`: pseudobulk edgeR quasi-likelihood DE in pure Python (edgePython); matches R edgeR 4.4 to ~1e-5
- `sample_key` and `random_state` parameters on `aggregate_and_filter()`, `pseudobulk_pylimma()` and `pseudobulk_edgepython()`
- Dashboard steps PCA, Neighbors, UMAP, Cluster, Differential Expression and Doublet Detection (except scDblFinder) run in the background when clicked: the plot, tabs and notebook stay usable, a progress panel shows the step and elapsed time, and Cancel (at checkpoints) or Interrupt (stops Python-level loops, e.g. UMAP epochs) leave the data unchanged and record "cancelled" in the history. Data-changing controls and Workspace switch/merge are locked meanwhile; `step.run()` stays synchronous
- Dashboard "Emphasize values" (on by default): when coloring by a number, cells with zero/negative/missing values shrink (Settings "Min. size", default 0.3) and the rest grow with their percentile; "Size by" and selections take precedence. Works in plotly, jscatter and static plots
- Dashboard notice in 3D when opacity is below 1 (plotly then draws by trace order, not depth)
- Dashboard Settings tab: choose the 2D plot backend (`plotly`, `jscatter` or `static` matplotlib image) and the 3D point limit; also `SCLabDashboard(plot_backend=...)` / `plotter.backend`. 1D/3D always use plotly; path drawing, custom figures and extra traces fall back to plotly with a notice
- `jscatter` optional extra (`jupyter-scatter`) for the jscatter backend: color/size/opacity, selection, lasso (shape recorded), density contours; pinned views restore settings but not zoom
- Workspace "Merge..." dialog and `Workspace.merge()`: a preview (shared/dropped genes, Ensembl IDs vs symbols, counts-layer check, obs conflicts, per-dataset median counts/genes per cell) blocks unsafe merges; the merged dataset starts from raw counts with the label column as its batch key, originals stay unchanged, and "Show code" gives a script covering every parent, the merge and later steps
- `sclab.preprocess.merge_preview()`, `merge_datasets()` (optional `equalize_depth` binomial thinning of deeper datasets to the shallowest median depth) and `downsample_counts()`
- `sclab.Workspace`: several named datasets with a switcher and one active dashboard. File datasets are read only when activated; edited ones are written to `workspace_dir` when you switch away (switching away without one is refused), so history and pinned views survive
- `lazy` optional extra (`xarray`, `dask`): the Workspace lists `.h5ad` datasets with `anndata.experimental.read_lazy` when installed (falls back to a backed read)
- `SCLabDashboard.close()` closes the dashboard and all its widgets; `SCLabDashboard(source=...)` sets the generated script's load line
- Pinned plot views: a strip under the plot saves and restores plot settings plus zoom / 3D camera (one redraw), with badges for missing data or data changed since the pin; stored in `adata.uns["sclab"]["views"]`
- History tab can show, copy and download a Python script reproducing the applied steps (`SCLabDashboard.generate_code()`), including Keep/Drop/Label selections as filter expressions, box bounds and lasso polygons
- `sclab.tools.select_box()` / `select_polygon()` to select cells inside a box or polygon on an embedding or two obs columns
- `sclab.preprocess.neighbors()` and `sclab.tools.embedding.umap()` (used by the Neighbors/UMAP steps); `random_state` on `sclab.preprocess.pca()`
- Dashboard History tab listing applied steps; the history is also stored in `adata.uns["sclab"]["history"]` and shown when a dashboard is built from an AnnData that has one
- `pseudobulk_pylimma()`, a pure-Python limma-voom pseudobulk DE method (pylimma, optional edgePython TMM preprocessing) that matches R limma results
- `de` optional extra (`edgepython`, `pylimma`); `xlsxwriter` is now a core dependency
- `check_raw_counts()` / `looks_like_raw_counts()` input validators in `sclab.utils`
- `check_counts` parameter on `scrublet()`, `doubletdetection()` and `scdblfinder()` (default `True`) to reject non-count input
- `specificity` parameter on sctype `classify_cells()`: `"sctype"` (default, published ScType weights) or `"observed_range"` (previous dataset-dependent weights, kept for comparison)
- Doublet Detection step "Override layer" checkbox to use a layer other than the dataset's counts layer
- Expanded test suite, including headless dashboard/widget tests
- `max_distance` parameter on `transfer_metadata()` and `propagate_metadata()`: neighbors at distance `>= max_distance` are ignored and do not count toward `min_neighs`
- `counts_layer` parameter on `sclab.preprocess.pca()` (default `"counts"`), used to recompute highly variable genes on the reference batch
- `sclab.utils.layer_keys()`: layer names of an AnnData without the `None` key that anndata>=0.13 uses for `X`
- Dashboard "3D full resolution" checkbox (saved in pinned views)
- `check_counts` parameter on `pseudobulk_pylimma()`, `pseudobulk_limma()` and `pseudobulk_edger()` (default `True`) to reject non-count input

### Changed
- `cellflow`'s `NDBSpline.fit` (Guided Pseudotime's fit, `expression_trend(fit="spline")`) is much faster at 100k cells (0.8 s → 0.03-0.05 s; `expression_trend(fit="spline", period=1)` 0.9 s → 0.11 s): `smoothen_data` with `np.average` / `np.mean` and no `weights` sorts the cells once and sums each window with `np.add.reduceat` (window edges, `zero_weight` and the periodic wrap as before) instead of masking all cells per grid point, and `count_data_in_intervals` / `choose_grid_size` count with `np.searchsorted` on the sorted values (`choose_grid_size` sorts once for all its grid sizes). Results equal the old loop up to roundoff (window means within 1e-14 relative); other `fn`, `weights`, non-finite values and wrapped windows wider than the period keep the loop.
- Attach Metadata is much faster on large tables (1.7M rows, 35 MB .csv.gz, 50k cells: a panel refresh 11-38 s → 1-2 s once the table is read, a run 21-29 s → 3-7 s): it parses the table once per file version (size, mtime) instead of up to three times per refresh and run (the key column again only when it holds numbers, to keep their text, e.g. `"001"`), reads only the header for its column choices, and its run passes the parsed table to `add_metadata` (the history and generated code still record the path). New `AttachMetadata.clear_cache()` frees the parsed table, e.g. after a run in an app that no longer shows the panel (the next refresh reads it again). `add_metadata` makes categories from the matched rows only and `match_metadata` copies the table only when some keys are blank and hashes the keys once; results are identical. `read_table(path, on=None, **kwargs)` passes `kwargs` to `pandas.read_csv` / `read_excel` (e.g. `usecols`, `nrows`, `chunksize`).
- Guided Pseudotime reason messages are shorter.
- `scdblfinder(backend="python")` is much faster where numpy has no BLAS (Pyodide: 85% of the run was pyscdblfinder's default PCA, a Gram matrix `X.T @ X` and a full `eigh`): it passes pyscdblfinder a `processing=` function with the same log-normalization and PCA through scipy's BLAS (`syrk`, `gemm`) and only the top `dims` eigenvectors (`scipy.linalg.eigh(subset_by_index=...)`); the doublet scores are unchanged (equal to the last bit in the tests). New parameter `nthreads` (default 1, as pyscdblfinder and R; 0 or -1: all CPUs, which was 9x slower on a loaded 22-core machine; always 1 in Pyodide) for the xgboost threads, which do not change the scores.
- `scdblfinder(backend="python")` also computes pyscdblfinder's cxds score (its two big matrix products) through scipy's BLAS, with a vendored copy of `pyscdblfinder.cxds.cxds_score` (GPL-3; cites scds, Bais & Kostka 2020, and scDblFinder) installed in `pyscdblfinder.core` for the duration of the call only, and only for the pyscdblfinder version it was checked against (0.3.2; with another version pyscdblfinder runs its own, with a debug log message). The cxds values equal pyscdblfinder's to 1e-14 relative and the doublet scores are unchanged in the tests.
- Method and flavor dropdowns list every option, also those whose optional packages are not installed (Doublet Detection Flavor and scDblFinder Backend, Integration Flavor with scanorama; Differential Expression Method and Preprocess HVG methods already did); the default is the first installed option, else the first that can be installed on this platform (under Pyodide: not those needing R or listed in `_compat.NOT_IN_PYODIDE`, so Doublet Detection defaults to scDblFinder there; natively doubletdetection), else the first listed. Choosing one not installed gives the reason and `needs` (Run blocked; for the seurat_v3 HVG methods, still a warning and the fallback). Doublet Detection is built with no doublet package installed (it was a placeholder step needing scrublet); its Backend is shown for scDblFinder whenever chosen, defaulting to the first installed (Python, then R, also with both installed: the library's `backend="auto"` still prefers R, so the generated code names a Python backend). `panel_state()` gives such params `option_needs`: `{option value: the pip/micropip distributions choosing it would need}` (the identifiers of `needs`; `[]` when nothing to install), all options present; scDblFinder's are those of the chosen Backend. Schema: `Choice(..., unavailable=fn(step, params, value))` declares it.
- Guided Pseudotime (and `sclab.tools.cellflow.drawn_path`) projects the cells on the path faster: the 3 nearest path points come from a KD-tree instead of sorting every cell's distances to all path points, so the time no longer grows with the path's length (40k cells: 1.7 s to 0.14 s at 24 vertices, 15 s to 1 s at 200) and the distances are not held in memory by chunks. Same results, bit for bit; cells equidistant from path points (duplicated points) pick the lowest indices, which the unordered sort did not define.
- `sclab.io.read_adata` of a `.zarr` store with consolidated metadata (as `write_web_zarr` and `anndata.write_zarr` write them) fetches the arrays outside X and the layers of at most 1 MB (obs/var columns, uns tables and scalars...) all at once, concurrently, before anndata reads them one by one: over HTTP one round of requests instead of one round trip per array. In Pyodide under node, a lazy read of a store with 3 differential expression tables in uns: 79 sequential requests, 22.8 s before; 81 requests (one concurrent batch plus one) and 0.5 s after. Stores without consolidated metadata are read as before.
- Guided Pseudotime: a drawn path is closed (periodic) when its ends are closer than 5% of its length (was 1%), in `sclab.tools.cellflow.drawn_path` and in the dashboard: drawings whose ends are 1-5% of the length apart now count as closed, so their pseudotime is periodic.
- Gene Expression: the layer defaults to X before Preprocess (it was unset, with the reason "Choose a layer"), in the dashboard and headless; after Preprocess, the log-normalized unscaled data as before.
- Seurat rPCA integration (`seurat_integrate(method="rpca")`, Integration flavor "rpca") is much faster in Pyodide, with the same anchors, scores and corrected embedding bit for bit: the per-batch PCA forms the Gram matrix and runs its Lanczos products through scipy's BLAS (`syrk`, `symv`, as Seurat's `EigenGramPCA`) and the projections through `gemm`, since Pyodide's numpy has no BLAS (`Z.T @ Z` was ~99% of the run), and anchor scoring counts shared neighbors by sorting instead of `np.unique`/`np.isin` (also used by `method="cca"`). Synthetic 2 batches × 2,000 HVGs, anchors and correction: 393 s → 9.4 s at 5,000 cells and 666 s → 16 s at 10,000 in Pyodide; natively about the same or faster (10,000 cells: 10-12 s → 4-9 s single-threaded on a loaded machine). The wasm estimate of the rpca flavor has its own factors (memory 1.5, time 4).
- CCA integrations are much faster in Pyodide, same algorithms: the dense products of the CCA anchors (`seurat_integrate(method="cca")`, Integration flavor "cca_anchors"), of pairwise CCA on X (`cca`, `cca_integrate`, `procrustes_integrate`) and of MCCA (`mcca_integrate`) go through scipy's BLAS (`gemv`, `gemm`, reading the data in place), since Pyodide's numpy has no BLAS; sparse input still goes through scipy.sparse. Same anchors, scores and corrected embedding, and the same MCCA embedding, bit for bit on the tests' data; float64 CCA embeddings within 1e-13 (float32: within float32 rounding). Synthetic 2 batches × 2,000 HVGs, 5,000 cells in Pyodide: CCA anchors 12-16 s → 4.7-5.5 s, `cca` on X 25-57 s → 2.7-5.2 s, MCCA 161 s → 36-48 s; natively about the same.
- Resource estimates, refit against Pyodide runs of MCA D0 (38k and 10k cells) in the web app: Cluster wasm factors 0.8 (memory) and 1.0 (time) instead of 1.5 and 3 (predicted 2x and 3x too high), Wilcoxon 0.8 and 2.4, Harmony a new time model linear in cells x components (the batch-pair term predicted 5x too low at 10k) with wasm factors 1.25 and 2.1; all 38k points are now within 1.2x, the 10k memory ones (coarse measurements) within 2.5x. `sclab.estimate` has a model for `pseudobulk_deseq2` (memory from the values read, time from genes x samples x contrasts), fitted natively with `benchmarks/step_resources.py` (new `pseudobulk_deseq2` steps on 2 groups x 6 random samples and 8 cell types x 3 batches; `make_counts` adds obs "group" and "sample"), wasm factors 1.1 and 1.0 from the two Pyodide points; it does not include the 147-424 MB DESeq2 keeps after the run.
- `sclab.estimate` recalibrated on Pyodide runs (MCA D0, 37,947 cells × 9,857 genes, 15.1M values): the wasm memory factor is 1.6 for Preprocess (was 2.0) and 1.25 for QC (was 1.0), Preprocess with `subset_hvg` has its own factor (1.0), and the genes kept by a union of HVG methods are counted as `n_top_genes` plus 0.2 × that per further method (was `n_top_genes` × methods: the picks overlap), so the web app's estimates are within a factor of 1.3 of the measured peaks.
- sclab's native port of the scanpy preprocessing functions needs less memory, with the same results bit for bit: `calculate_qc_metrics`, `filter_cells` and `filter_genes` count values per cell/gene without boolean or int64 copies of the matrix, `highly_variable_genes` (seurat, seurat_v3) and `scale` sum by blocks instead of copying the data (as float64 and `expm1`), and the QC filters subset the counts once instead of twice. Preprocess on 20,000 cells × 20,000 genes (40M values) peaks at 664 MB natively (was 1,131 MB).
- Workflows are a guide, not a gate, and the dataset records only its history, never a workflow: `adata.uns["sclab"]["workflow"]` is no longer written. `workflow=None` (the default of `SCLabDashboard`, `Session` and `ProcessorCore`) always means the built-in Standard; `workflow=""` turns workflows off for that session only. Files saved with a stored workflow open with Standard (the stored one is ignored, without a warning) and lose the key at the next history write. History entries of a run that started from a workflow slot record its label as `slot_label` (the step's label if the slot has none), next to `slot`; both are provenance only, ignored by replay and carried through when it records the entry again.
- Differential Expression step: the Method dropdown shows "Wilcoxon", "t-test", "Logistic regression", "Pseudobulk limma" and "Pseudobulk edgeR"; the values in the history and generated code are unchanged. The Layer dropdown has a shorter label column, so long layer names fit.
- `Workflow.to_toml()` writes non-ASCII characters as they are (TOML is UTF-8) instead of `\uXXXX` escapes; only control characters, `"` and `\` are escaped. Workflow files are read as UTF-8 on every platform.
- Subsample Cells step: "Number of cells" defaults to 20,000 (was 10,000).
- Dashboard Preprocess step: without a workflow (`workflow=""`) no highly variable genes are selected by default ("HVG methods" is empty); select methods to compute them. The built-in Standard workflow (the default) selects seurat and seurat_v3_paper, as before. PCA "Genes mask" says so when there are no HVGs. The library defaults of `sclab.preprocess.preprocess` and `highly_variable_genes` are unchanged.
- Dashboard Preprocess step: without scikit-misc, the seurat_v3 HVG methods no longer block the Run button. The step falls back as `highly_variable_genes` does (seurat_v3 methods are dropped, and seurat runs if none remain), says so in the status line, and records the methods that ran in the history and generated code.
- Dashboard Integration step: a new "Genes" control (`mask_var`: "Highly variable genes" = `"highly_variable"`, "All genes" = None) chooses the genes of X that the anchor flavors (rpca, cca_anchors) and CCA on X (cca, mcca, procrustes with "Use representation" X) use. It defaults to the highly variable genes when the data has them, else all genes, so Integration no longer needs HVGs. With all genes, the status line warns that the run can be slow and memory-heavy. The value is recorded in the history and in the generated code (`mask_var=`); code generated from older histories states what ran then (cca on X: all genes; the other flavors: HVGs). "Use representation" now shows "X" instead of "X (HVGs)". Pairwise CCA on X now uses the HVGs by default when they exist; it used all genes before, which is still available as "All genes". The memory estimate counts the chosen genes.
- `sclab.tools.doublet_detection.scrublet` uses less memory: with the default z-score + arpack PCA, z-scoring and PCA run on the sparse matrix instead of scrublet's dense copies of the observed and simulated cells (same scores, calls and threshold up to rounding; other `scrub_doublets_kwargs` run scrublet unchanged). Peak memory over the input, one thread, exact neighbors: 6.2 → 3.9 GB on 38k cells × 30k genes (synthetic), 0.88 → 0.38 GB on 18.5k cells × 8.8k genes; same run time. On the synthetic data the peak is now scrublet's own (sparse) gene filtering.
- Dashboard wording: labels and buttons in sentence case without clipped abbreviations ("Min counts", "N components", "Use representation", "Color scale", "Plot variance ratio", "Drop selected"), one "Group by" for grouping controls, shorter status and error messages ("Cancelled. Data unchanged."), and American spelling throughout. Step titles in the accordion are sentence case through a new optional step attribute `title`; `steps["Doublet Detection"]`-style keys, history entries and generated code are unchanged. Short labels "Expression" and "DE". The step controls' label column is wider (130 px) so the new labels fit, checkbox labels use their full width, and the hide/full-screen buttons show just their icon. Integration's "Use representation" shows "X" selected by default.
- Plot: redraws that rebuild the traces (e.g. colouring by a categorical column) are faster, since cell ids are no longer deep-copied (deepcopy went from ~56% of a 200k-cell redraw to ~8%), and the kernel no longer keeps the per-cell arrays plotly.js echoes back after every edit (up to ~24 MB per redraw at 1M cells). The figure is unchanged.
- Dashboard: the Cluster step and doubletdetection's internal clustering run Leiden in a separate process, so the plot and widgets stay responsive while it runs (longest UI stall at 50k cells: 33 s → 0.3 s). Labels are identical; each run pays a one-off process start. Falls back to running inline in Pyodide or if the process can't start. The library functions are unchanged.
- QC and Preprocess use about half the peak memory (QC ~6x → ~3x the counts matrix, native Preprocess ~5x → ~3.5x) and QC runs about twice as fast: cells and genes are filtered in one pass on the counts only, X and layers are not copied when nothing is filtered, and the native seurat_v3 HVG no longer copies the data without a batch key. Results are identical.
- Minimum versions for the core dependencies, verified with a full test run at those versions: anndata>=0.11, scipy>=1.13, scikit-learn>=1.6, numpy>=1.26.4, pandas>=2.1.1, plotly>=5.10, ipywidgets>=8.0.2, itables>=2.1, matplotlib>=3.8, anywidget>=0.9, igraph>=0.10.8, xlsxwriter>=3.0.5, requests>=2.31, svgpathtools>=1.6.1, tqdm>=4.60; extras jupyter-scatter>=0.21, xarray/dask>=2023.1. No upper bounds. `write_excel` names the xlsxwriter engine explicitly.
- `seurat_integrate` (rpca and cca): when `k_weight` is larger than a batch or than the anchor cells of a merge, it is lowered to what fits, with one warning, instead of raising; the value used is recorded as `params["k_weight_used"]`. Results are unchanged when `k_weight` was valid. A batch now has to be larger only than `dims` and `max(k_anchor, k_score)` (previously a cryptic scikit-learn error). The dashboard Integration step no longer blocks small batches and shows the warning.
- Dashboard Doublet Detection (doubletdetection) uses scanpy's igraph Leiden backend (`flavor="igraph"`, `n_iterations=2`): about 4× faster, without the leidenalg FutureWarning, and it blocks the plot for much shorter stretches while it runs. Calls on synthetic data were identical; scores correlate at 0.999. Calling `sclab.tools.doublet_detection.doubletdetection()` directly is unchanged (phenograph by default).
- `cca_integrate_pair` no longer stores a second copy of each group's embedding in `uns[adjusted_basis][<group>]`; the `obsm` embedding and the `"<g1>-<g2>"` sigma entry are unchanged.
- `cca()` docstring: says it is modelled on Seurat's RunCCA and lists how it differs (per-batch feature scaling, sparse input centred only, no per-cell standardization).
- Plot: dot size is automatic, shrinking with the number of cells shown (scanpy's 120000/n rule, scaled to the plot area, 1–20 px). The "Marker size" slider is now a multiplier of that size (0.1–5, default 1). Pinned views from earlier versions are converted (old size ÷ 8 as the multiplier; height 600 becomes auto). Clicking a point now enlarges it to 3× area as intended.
- Plot: 3D is offered only when the data has at least 3 numeric columns. A bool Color on a 1D histogram gives True/False groups instead of numeric bins. Categorical colors are mapped by category code, about 1 s faster per column at 1M cells.
- Preprocess step: HVGs are optional. With no "HVG methods" selected it runs `preprocess(compute_hvg=False)` instead of refusing to run. HVG columns from an earlier run are left in place. Seurat integration flavors still need `highly_variable`.
- Differential Expression step: wilcoxon, t-test and logreg use log-normalized, unscaled data by default: X when Preprocess didn't scale, else the unscaled layer it keeps (e.g. `counts_normt_log1p`); "Override layer" names the layer used. Fold changes are now computed on log-normalized data. wilcoxon/t-test scores and p-values are unchanged when scaling was global and change when it was per group; logreg results change. Datasets without an unscaled layer keep using X (same numbers). Pseudobulk methods are unchanged.
- `sclab.tools.de()` with `layer=None` does the same for wilcoxon, t-test and logreg: it uses the unscaled layer when X is recorded as scaled (`sclab.utils.unscaled_layer()`), else X; `adata.uns[key_added]["params"]["layer"]` names the layer used. It falls back to scaled X with a warning when no unscaled layer exists. An explicit `layer=` is used as given. Pseudobulk methods still default to `"counts"`.
- R calls (scDblFinder, `pseudobulk_limma`, `pseudobulk_edger`, ALRA) no longer set `options(warn=-1)`, which silenced R warnings for the rest of the R session, including the user's own R code. R warnings raised inside sclab's calls now come back as one Python `UserWarning` per call (repeats counted), and R console output goes to the `sclab._r` logger at DEBUG instead of the notebook; `verbose=True` (scDblFinder) or `verbosity > 0` (limma, edgeR) shows it as before. Results are unchanged. With R xgboost ≥ 3 (e.g. scDblFinder 1.20.2, xgboost 3.2.1.1) scDblFinder now shows xgboost's previously hidden argument warnings. A user's `options(warn=2)` no longer turns warnings inside sclab's R calls into errors.
- Gene Expression step defaults to the same log-normalized, unscaled data once Preprocess has run
- Preprocess stores less: no `counts_log1p` layer (HVG selection and PCA's reference-batch mode compute log1p of the counts when needed) and no copy of X under its transformation name. With `scale=True` it keeps one unscaled layer (the data just before scaling, e.g. `counts_normt_log1p`, float32). Results are unchanged. 20k cells × 20k genes: 916 MiB of X + layers → 687 MiB with scaling, 458 MiB without. Layers already in a dataset are kept.
- What X holds is recorded in `adata.uns["sclab"]["X"]` (e.g. `"counts_normt_log1p_scale"`; `sclab.utils.x_name()`), kept in h5ad files; the Gene Expression and Differential Expression layer dropdowns now offer X, labelled "X (counts_normt_log1p_scale)"
- Replaying a Keep/Drop selection that matches a different number of cells than recorded now shows a `UserWarning` (step, matched and recorded counts); the replay continues
- History replay stops at the first step that fails (raises, records a failed status, or runs with different params than recorded) with a `RuntimeError` naming the step; earlier steps stay applied and calling `apply_step_history()` again resumes at the failed step. Previously it logged a warning and continued.
- CCA's "partial" and "full" solvers use the same sign convention as "randomized" (sklearn's `svd_flip`), so all three agree; about half of their components flip sign compared with earlier output (values unchanged). The default "randomized" output is unchanged.
- Under Pyodide, `sclab.optional_dependencies()` and install hints say scanpy, bbknn, doubletdetection, scanorama and R are not available there (with the reason and, where one exists, sclab's native port) instead of suggesting a `micropip.install` that would fail
- Replaying a history (`apply_step_history`) checks every step first and, if any can't run here (unknown or unavailable step, summarized params, or a missing package, including a step recorded with backend "scanpy" when scanpy is missing), raises one `ValueError` listing them all without applying anything. A recorded scanpy run is never switched to sclab's native port silently.
- `periodic_genes()` runs without scanpy (sclab's `normalize_total` port)
- CCA integration applies the cross-covariance implicitly instead of forming the cells × cells matrix (two groups of 10k cells: ~20–60 MB instead of ~1.5–2.7 GB on sparse input, 10–15× faster). Results match to ~1e-13 in float64. The "full" solver still forms the matrix.
- `expression_dynamics` selects genes on sparse X before densifying (same results, a fraction of the memory)
- Cluster step's generated code calls `sclab.tools.cluster.leiden(...)` instead of `sc.tl.leiden(...)` (same clusters)
- `preprocess(group_by=..., compute_hvg=True)` raises `ValueError` when a group is named like one of the HVG methods (its `highly_variable_<group>` column was silently overwritten)
- Native `scale(zero_center=True)` explains that zero-centering densifies sparse data and points to `zero_center=False`
- Under Pyodide, the Integration flavor scanorama is listed but disabled with the reason
- Scaling per group and weighted normalization per batch rebuild sparse X instead of assigning rows (assigning built index arrays of ~4 GB per 10k-cell group at 30k genes); results unchanged
- Randomized steps are seeded by default: `cca_integrate()` / `cca_integrate_pair()` (`random_state=0`, also passed to the partial ARPACK SVD), `aggregate_and_filter()`, `pseudobulk_pylimma()`, `pseudobulk_edgepython()` and the R `pseudobulk_edger()` / `pseudobulk_limma()` (new `random_state`, default 0). The Differential Expression step follows the Settings "Random seed". doubletdetection's default PhenoGraph clustering cannot be seeded (documented)
- sclab's citation uses its Zenodo DOI (10.5281/zenodo.23739925)
- **Breaking:** requires Python ≥ 3.12 (was 3.10–3.13); 3.14 supported. 3.15 not yet: h5py has no 3.15 wheels
- **Breaking:** `bbknn` is no longer a core dependency (extra `bbknn`, used by Neighbors "Group By Batch" when installed with scanpy); `igraph` is now core. New extras `doublets` (scrublet, doubletdetection) and `de-edger` (edgepython); `de` now installs only pylimma. `xlsxwriter` has no minimum version
- Doublet Detection is always listed in the dashboard (R is no longer started at import to check for scDblFinder); Integration offers scanorama only when scanorama and scanpy are installed
- **License:** sclab is now GPL-3.0-or-later (was BSD-3-Clause), so it can include GPL code such as the vendored Harmony (from harmonypy, GPL-3) and the scDblFinder fast-clustering port. `THIRD_PARTY_NOTICES.md` lists vendored code with origin and license; builds need `flit_core>=3.12`
- Dashboard obs/var tables and the differential expression table are built and sent only while their tab is open, and dropped from widget state when hidden (on 16k cells after DE: page reload 57 MB → 6 MB, DE step 79 MB → ~0 MB sent). Opening a tab now takes a moment while its table is sent
- Dashboard Integration "GroupBy" defaults to the dashboard's `batch_key`
- `SCLabDashboard(counts_layer=None, plot_backend=None)` defaults (resolved from stored settings, else `"counts"` / `"plotly"`); `batch_key=""` (and `Processor(batch_key="")`) now means no batch key instead of picking `"batch"`
- Changing a Workspace dataset's settings marks it modified
- **Breaking:** `pseudobulk_pylimma()` defaults to 3 pseudo-replicates per group (was 5), which changes default results
- `uv.lock` re-resolved to current releases (clears most Dependabot/OSV advisories: 268 → 79, all remaining in Python 3.10-only versions of pillow, filelock and tornado). Note: the locked rpy2-rinterface needs R ≥ 4.5
- Dashboard plots are faster and send less data: recolor, size and selection patch the existing traces (numpy arrays sent as binary); size/selection changes are near-instant and recolors 2–6× faster at 100k–1M cells
- Density contours use a binned Gaussian KDE: under 2 s at 1M cells instead of minutes, within a few percent of the previous contours
- 3D plots show a seeded random subsample of at most 200,000 cells by default (selected cells first, noted in the title); traces are split at 500,000 points and the camera is kept across redraws on the same embedding
- 3D plots no longer sort cells by a numeric color (depth decides what is in front); a numeric recolor sends only colors and sizes (6.1 MB → 1.6 MB at 200k cells)
- Plot traces no longer carry per-cell hover text; cell ids come from an index map (hover values are float32)
- **Breaking:** remove `batch_key` from `pseudobulk_edger()` and `pseudobulk_limma()`
- **Breaking:** `pseudobulk_pylimma()`, `pseudobulk_limma()` and `pseudobulk_edger()` default to `layer="counts"` (pass `layer="X"` to use `adata.X`; `layer=None` raises)
- **Breaking:** `pydeseq2` is no longer a core dependency (it was unused)
- R `pseudobulk_limma()` / `pseudobulk_edger()` drop the non-estimable `replica` term from the design when there is a single replica, as `pseudobulk_pylimma()` does
- Dashboard PCA step delegates to `sclab.preprocess.pca()`
- Support current anndata (0.13), plotly (6/7) and itables (2.9) releases while staying compatible with older ones; remove the `plotly<6.0` and `itables<2.4` pins
- Support pandas 3 (copy-on-write, default `str` dtype for text columns, microsecond datetimes) while staying compatible with pandas 2
- Gene Expression plots show all cells with the active selection highlighted, instead of only the selected cells
- Dashboard plot and obs/var tables redraw once per step or action instead of once per event (new `EventBroker.batch()`, `coalesce()` and `flush()`)
- Results panel "Category" dropdown selects the first result automatically
- **Breaking:** the dashboard QC and Preprocess steps call `sclab.preprocess.qc()` / `sclab.preprocess.preprocess()`; Preprocess with *Group by* + *Scale* now really scales per group (previously a silent no-op)
- **Breaking:** step history entries use `step` instead of `step_description` and record the parameters actually used (including counts layer / batch key), status, error, time, data shapes and package versions; failed runs are recorded (and skipped on replay); `step_history_hash` values change
- Dashboard steps pass an explicit `random_state` (recorded in the history); CCA integration is now deterministic (`random_state=0`)
- **Breaking:** Keep/Drop/Label act on the intersection of the selection filters and the plot selection (previously the last one used won), and record the filters / box or lasso shape / a mask in `adata.uns["sclab"]["selections"]` instead of obs-name lists; Keep with nothing selected does nothing (previously removed every cell); Drop preserves cell order
- The plot's Save button downloads the figure in the browser instead of writing an HTML file to the working directory
- Doublet Detection uses each flavor's library default seed (scDblFinder 31415, scrublet/doubletdetection 0), shown in history and generated code
- `pydeseq2` removed from `uv.lock`
- Main plot keeps a 400px minimum width; the dashboard scrolls horizontally instead of collapsing it
- **Breaking:** `periodic_genes()` is now a single entry point, exported from `sclab.tools.cellflow`, with `method="cosinor"` (default, F-test p-values, tolerates dropped bins) or `method="periodogram"` (the previous behavior; raises if time bins are dropped). All options after `time_key` are keyword-only; `tmin`/`tmax` default to `adata.uns[time_key]["t_range"]` or the data range, `period` to `tmax - tmin`; parameters are recorded in `adata.uns["periodic_genes"]`
- **Breaking:** `periodic_genes()` defaults to `layer="counts"` (pass `layer="X"` to use `adata.X`) and raises `ValueError` on non-count input
- **Breaking:** `SCLabDataset.data_dict` and `SCLabDataset.metadata` are read-only; edit `dataset.adata` and call `update_data_dict()` to refresh embeddings
- **Breaking:** `cca_integrate()` raises `ValueError` when `reference_batch` is given (CCA is symmetric; use Harmony for reference-based integration)
- sctype raises `ValueError` on raw-count input; its expressed-gene filter uses each gene's own minimum, so scaled data works
- The Doublet Detection step always uses the dataset's counts layer by default; the PCA step refuses raw counts in `adata.X`
- `density()` / `real_time()` record the `t_range` and `periodic` actually used in `uns[time_key]["density"]["params"]`
- `density_dynamics(mode="valleys")` with `derivative=0` keeps all density minima by default; `height` selects valleys with density at most `height * max(density)`
- Harmony cosine-normalizes cells without the extra max-division, matching R Harmony
- Transferred boolean metadata uses the nullable `boolean` dtype (cells without enough neighbors are `<NA>`)
- `load_adata_from_url()` raises `ValueError` (instead of `AssertionError`) for invalid URLs and unsupported file types
- ALRA uses a scoped rpy2 converter instead of the deprecated global `numpy2ri.activate()`
- `normalize_weighted` docstring no longer says it is driven by housekeeping genes: it divides by the sum of each cell's counts weighted by the Shannon entropy of the genes' count distributions, which stays close to total-count normalization (genes detected in more cells and with more counts weigh somewhat more); no behaviour change

### Fixed
- `sclab.tools.expression_trend(..., fit="loess")` returned NaN (with divide-by-zero warnings) when x had few distinct values or many ties (e.g. two levels, integer counts), because every cell in a window could get tricube weight 0. If fewer than 2 distinct x values get a positive weight, the window width `h` now grows to the next distinct distance (over all cells) until 2 do; with one distinct x overall the fit is the mean (band `sd / sqrt(n)`). Continuous x is unchanged except for windows of 2 cells (`n` below about 7), which now fit a line through the 2 nearest cells instead of copying the nearest one.
- `Session.run` and `Session.run_action` returned the last history entry a step appended instead of the step's own: `Session.run("Doublet Detection", ...)` returned the "Combine Doublet Calls" entry that follows the detection. They return the first new entry.
- A Keep/Drop or Label entry made with a stored mask (`params["mask"]`, from `Session.store_selection` or the dashboard's point picks) is self-contained: it is recorded as `"mask": {"id": "sel1", "n_obs": N, "bits": "<base64 of np.packbits(mask)>"}` (embedded where `filter_rows` / `apply_label` run, so the dashboard buttons and `Session.run` both get it), so a history replays onto a freshly opened source file that has no `adata.uns["sclab"]["selections"]` (it used to fail with "selection 'sel1' not in adata.uns"). On replay the mask is re-stored under its id (for the generated code, which still reads it from the saved dashboard adata) and used; `ValueError("mask was made on N cells, data has M")` if `n_obs` differs. A plain id string (older histories) works as before; `selection_count` takes both forms. `selection_count` of a stored mask whose length no longer matches the data returns that message as `reason` instead of raising a numpy broadcast error.
- `Dataset.apply_label` into an existing column that is neither categorical nor boolean (text, numeric) raises `ValueError("column 'x' is <dtype>: labels go into categorical or boolean columns, or a new column")` before changing anything, instead of an `AttributeError` from `.cat`.
- Guided Pseudotime Auto order (`auto_path`, Automatic drawing, `guide={"path": "auto", ...}`) failed with "Automatic drawing could not find a path through the data; draw it by hand" on a ring of cells not centred at the origin (UMAP, a subset of cells of a PCA, a synthetic ring): the cells were ordered by their angle around (0, 0). They are now ordered by the angle around their mean (the path is still fitted in the plot's coordinates); results for data centred at the origin, such as a PCA of all cells, are unchanged.
- Pyodide: `sclab.io.read_adata` of a 10x mtx folder aborted the interpreter (fatal "RuntimeError: unreachable"): `scipy.io.mmread` (fast_matrix_market) starts C++ threads by default, which wasm cannot run. In Pyodide `read_adata` now sets `scipy.io._fast_matrix_market.PARALLELISM = 1` before reading (skipped if scipy has no such attribute). The Pyodide smoke test reads a prefixed mtx folder.
- The smoothing of a hand-drawn Guided Pseudotime path (the dashboard's preview, `drawn_path`, the generated code) lost small curves and overshot straight runs: the spline was fitted over the drawn vertices, which are dense in curves and sparse on straight runs. The path is now resampled evenly along its length (400 points) before the fit, open or closed (periodic), with a smoothing (1e-7 on t in [0, 1]) that does not depend on the coordinates' scale (PCA or UMAP) and still averages out jitter at the scale of the vertices. On a line of 10 with 3 bumps of 0.15, drawn with 40 vertices, the fitted path now misses the bumps by 0.01 (was 0.10 to 0.15) and stays within 0.002 of the straight runs (was up to 0.24). Results change: pseudotimes computed from a drawn path differ slightly (a path drawn before is smoothed differently on replay).
- Pyodide: `sclab.io.read_adata` of a `.zarr` store with a float in `uns` (e.g. Guided Pseudotime's `params["min_snr"]`, written by `write_web_zarr` or `anndata.write_zarr`), eager or `lazy=True`, failed with "AttributeError: 'float' object has no attribute 'item'": zarr's `sync()` in Pyodide returns a 0-d float array's value through a JS promise, as a Python float (an int if integral), where anndata expects a NumPy scalar. sclab now reads zarr numeric scalars by the array's dtype in Pyodide (floats stay floats, `0.0` included); stores are unchanged, so existing ones read.
- Guided Pseudotime: a constant dimension of the representation (zero variance) made every signal-to-noise ratio NaN or inf, in `pseudotime()` and in "Plot signal" (`path_signal`). It now gets SNR 0 (so `min_snr` leaves it out) and the others are relative to the largest finite one; without a constant dimension the values are unchanged.
- Headless steps (`Session.panel_state`, `Session.run`): a value passed for a choice that is not one of its options became None silently (for a text with options, such as Gene Expression's gene, its default). It is now the reason "<label> '<value>' not found" (e.g. "Gene 'XYZ' not found", also as `"reason"` in the param's state), and `run` refuses it. Defaults and the values the dashboard's controls set are unchanged.
- Guided Pseudotime with `guide={"path": "auto", ...}` (or Automatic drawing) on data that are not one loop, e.g. separate clusters, failed with "zero-size array to reduction operation maximum": `sclab.tools.cellflow.drawn_path` now raises `ValueError("Automatic drawing could not find a path through the data; draw it by hand")`.
- Guided Pseudotime: Automatic drawing on a plot without 2 dimensions (e.g. before PCA, when the plot has no columns) failed with "not enough values to unpack (expected 2, got 0)"; it now says "Automatic drawing needs a plot of 2 dimensions (...); run PCA or choose the axes".
- A drawn path with a repeated point (a zero-length segment) failed in the smoothing spline ("x should be an ascending array"), also in `Session.panel_state`: repeated points are dropped (paths without them give the same result). A guide that cannot be used (malformed path data, fewer than 2 segments, wrong `dims` or `basis` types) is a validate reason, never an exception.
- Projecting the cells on a drawn path held cells × path points × 32 bytes at once (~1.1 GB for 20k cells and a 17-point path, more for "auto"): it now goes by chunks of cells, at most ~64 MB, with identical results.
- Attach Metadata: an `.xlsx` table without openpyxl gives the reason "Reading .xlsx needs openpyxl (pip install openpyxl)" (the micropip command under Pyodide) instead of "Cannot use <path>: Needs openpyxl: ...".
- `add_metadata` and the Attach Metadata preview use the singular for one: "1 key appears more than once", "1 of 3 genes has no row", "1 has no row".
- Gene Expression offered only "Oryel" as Color scale without plotly (the web app), so `colorscale="Viridis"` was recorded as null: the scales are now a list kept in sclab, the same as plotly's sequential scales (a test compares them when plotly is installed).
- PCA (and anything calling sklearn's `mean_variance_axis`) failed with `TypeError: Function call with ambiguous argument types` on data read from a `sclab.io.write_web_zarr` store, which keeps sparse `indices` in the smallest unsigned dtype (uint16, ...). `sclab.io.read_adata` (eager and `lazy=True` + `load_x`, `.zarr` and `.h5ad`) now casts the `indices`/`indptr` of sparse X, layers and raw.X to int32 (int64 when nnz or a dimension needs it); the store and `write_web_zarr` are unchanged, `gene_values` is unaffected.
- `sclab.io.write_web_zarr` wrote X in place of `raw.X`, so a store with a raw of a different number of genes could not be read.
- Integration step: with flavor rpca, harmony or cca_anchors and no "Use representation" (the default "X"), the reason said "Choose a 'Use representation' (run PCA first)" even when a representation such as `X_pca` existed. It now reads "harmony needs a representation: choose 'Use representation' (e.g. X_pca)", and says "run PCA first" only when the data has no `obsm` representation. Defaults are unchanged.
- A param set explicitly to a value equal to the step's own default was taken as untouched and replaced by the workflow's default: under Standard, `Session.run("Integration", {"flavor": "cca"})` on a fresh step ran rpca. Values passed to `Session.run`/`panel_state`/`estimate`/`run_action`, set in a step's `values` or picked in the dashboard are kept, also when equal to a default; only values never set follow the workflow and dataset defaults. In the dashboard, a choice no longer offered (e.g. the DE reference after a new "Group by") still falls back to its default.
- HVG flavors `seurat_v3` and `seurat_v3_paper` no longer fail without `scikit-misc` (e.g. in Pyodide): `highly_variable_genes` and `preprocess` drop them from the requested methods with a `UserWarning` naming them, and use `"seurat"` if none remain. Results with `scikit-misc` installed are unchanged.
- A step interrupted by a plain `KeyboardInterrupt` (e.g. `Session.run`, `Step.run`) is recorded in the history as `cancelled`, then the interrupt is re-raised; its data may be partly changed. Job cancellation ("Data unchanged") is as before.
- `read_adata(..., max_barcodes=N)` failed on 32-bit builds such as Pyodide (index arrays were int64 where numpy needs its native index type).
- Dashboard: QC and Preprocess no longer offer log1p layers when opened on processed data; Neighbors "Use rep." lists only embeddings (it could list layers, which the step rejects) and preselects `X_pca`; Integration "Use rep." offers "X" (the default, as before) plus the embeddings; PCA "Plot Variance Ratio" is enabled on reloaded data that has PCA results; Transfer Metadata keeps your choices when metadata changes; the PCA "Reference Batch" and Neighbors "Group By Batch" controls appear when a batch key is set later in a session (Group By Batch ticked, as when the dashboard opens with a batch key).
- Plot hover: the cell id no longer disappears ("-" or a literal `%{hovertext}`) after changing "Size by"; on gene plots the hover names the gene with its value instead of showing it under the Color column's name.
- `_rpca.rpca()` (reference PCA projection, not exported): projections are centred on the reference mean, an `obsm` basis no longer crashes, zero rows with `normalize=True` no longer give NaN, `uns` entries are merged instead of overwritten, `n_components` is checked against the reference size; uses scikit-learn PCA instead of scanpy. The old unexported `mcca_integrate` (explicit n×n blocks) is replaced by the public one.
- `cca(normalize=True)` (and `cca_integrate`): a cell whose canonical-variable row is all zeros stays zero instead of becoming NaN. All other rows are unchanged.
- Plot: an interactive plot with per-cell dot sizes or continuous colours no longer prints a `ValueError: The truth value of an array ... is ambiguous` traceback from plotly's FigureWidget on every redraw (plotly/plotly.py#4160), which flooded JupyterLab with "IOPub message rate exceeded" and "IOStream.flush timed out".
- No `FutureWarning` about `anndata.__version__` when sclab imports its bundled scanpy code.
- Workspace: after Save the dataset reads "saved" (not "modified") until it is edited again, and the label updates right away. The Save panel's path box uses the full width, with Overwrite, Compress and Save side by side.
- Static plot backend: the image no longer overflows its box by 4 px (which could show a horizontal scrollbar).
- Plot: entering full screen no longer switches the auto plot height off (the slider echoed a rounded value back as if moved by hand); auto heights now land on the slider's step.
- Plot: auto height fits the visible height of the scrolling notebook panel, so in JupyterLab the plot's bottom edge is visible when the dashboard is scrolled to its top.
- Plot: the static backend draws its image at the plot's width, filling the area when drawers are collapsed.
- Pinned views: thumbnails of violin/bar plots use the full width with opaque colors. The proportions plot's y title reads "fraction of cells per <column>".
- `sclab.preprocess.highly_variable_genes(batch_key=..., inplace=False)` without `n_top_genes` returns genes in `var` order instead of sorted by name, as scanpy does since 1.12.6. Values are unchanged; `inplace=True` results were already aligned.
- Selection filters no longer crash ("IntRangeSlider requires 2 elements") when an `obs` column changes kind, e.g. numeric to categorical.
- History replay (`processor.apply_step_history()`) runs each step with the backend it was recorded with: a history recorded with sclab's native ports (e.g. in the browser) no longer replays with scanpy where scanpy is installed. Interactive runs still use `"auto"`.
- Per-group scaling in Preprocess truncated integer X (normalization "none", no log1p, an integer counts layer); integer input is now converted to float first. Float input is unchanged.
- Functions that need a missing optional package (`doubletdetection()`, `scdblfinder()`, ALRA, the R pseudobulk methods, the jscatter plot backend) say which package and how to install it (pip or micropip) instead of raising a bare `ModuleNotFoundError`
- Weighted normalization per batch truncated integer counts to whole numbers; integer input is now converted to float first (float64 for 64-bit integers, float32 otherwise). Float input is unchanged.
- Neighbors with scanpy and umap-learn ≥ 0.6: scanpy failed for some metric / dataset-size combinations (umap-learn 0.6 rejects scanpy's non-contiguous float32 kNN distances); sclab now hands scanpy a float64 copy of the representation, only when umap-learn ≥ 0.6 is installed. Results with umap-learn < 0.6 are unchanged
- scrublet scores are reproducible: annoy built its index on all CPUs, which is not deterministic; sclab now builds it on one thread
- `scdblfinder()`: `dbr_sd` is passed to R as `dbr.sd`, `known_doublets_col` accepts a column name and keeps the column, `clusters_col=True` runs scDblFinder's own clustering, and known-doublet runs no longer return empty (NaN) class labels
- Pseudobulk DE with a cell identity key computed the "rest" cell percentages over all other identities instead of within the identity
- `aggregate_and_filter()` pandas 4 deprecation (tuple group keys)
- `import sclab` crashed when rpy2 is installed but cannot load R (e.g. rpy2-rinterface ≥3.6.7 with R < 4.5); the R-backed methods now report R as unavailable
- Dashboard
    - Displaying a dashboard or running Preprocess could hang the browser connection ("WebSocket ping timeout") on slower links: the obs/var and DE tables were captured into Output widgets, so the browser sent each multi-MB table back to the kernel. They are now set from the kernel (no upload)
    - Switching the 2D backend to static and back left the plotly plot empty
    - Background steps send about half as many keep-alive messages
    - A failing Integration, Preprocess, Transfer Metadata, Guided Pseudotime or Doublet Detection run was recorded as a success in a Jupyter kernel (the Output widget swallowed the exception), and its error appeared only in the Logs tab
    - 10x `.h5` and mtx datasets in a Workspace showed `?×?` until opened; their shape is now read from the file header
    - "No such comm" in the log when removing or switching a Workspace dataset (or closing a dashboard): the plot widget no longer syncs its frontend view count
    - Label failed on bool columns, and `False` was treated as an empty label; bool columns now take True/False (other labels raise)
    - Long category filters in generated selection code are wrapped instead of written on one line
    - The Workspace dataset label (modified, shape) now updates when the history or pinned views change, not only on top-bar actions
    - Renaming a Workspace dataset also renames the active dashboard and its cache file (refused if the target file exists)
    - A step's button turned green even when the redraw after it failed; it now turns red with the error
    - Cells with a missing category disappeared from categorical plots under pandas 3; they are drawn as "NA" again
    - Plots without per-cell sizes drew 1px points (since the plot speed-up in 0.5.0.dev6)
    - Garbage-collecting a dashboard could close widgets beyond its own and errored at interpreter shutdown
    - Callbacks crashing on dataset changes (differential expression, integration, neighbors, gene expression)
    - Selection filters wiped on every metadata change while the old selection stayed active; still-valid filters are now kept (ranges clipped to new bounds) and the selection is recomputed when a filter changes
    - PCA step with a reference batch failing when the `{counts}_log1p` layer is missing
    - With anndata>=0.13, `None` appearing as a layer option and the QC step crashing after Preprocess
    - With plotly>=6, the density contours slider failing (`'dict' object has no attribute 'min'`)
    - Plot overflowing its container on first render (plotly>=6) and not following container/window resizes (all plotly versions)
    - Extra plot redraw from Guided Pseudotime when no signal plot was open
    - Lasso selections never reaching Python
    - Redraws resetting marker opacity to 1 while the slider showed another value
- `Processor.apply_step_history()` failing with "Step history mismatch" when replaying a JSON-saved history onto a dashboard that already ran its first steps
    - Gene Expression "Plot Expression" failing while a selection is active
    - Box/lasso selection crashing while density contours are shown
    - Category dropdowns (Selection Criteria, Results) losing their value when options refresh
    - Plotter `dplt_add_vline_request` / `dplt_add_hline_request` events raising instead of adding lines
- `infer_dt_from_index()` assuming nanosecond datetimes (wrong `dt` with pandas 3's microsecond default)
- Text (`str` dtype) and plain `bool` metadata columns missing from the dashboard with pandas 3
- `scdblfinder()` removing `X` along with the layers of its working copy under anndata>=0.13
- `sclab.preprocess.pca()` reference-batch mode with `mask_var="highly_variable"` raising `KeyError` ("X_log1p") and using the PCA input layer as counts
- Embedded R scripts receiving literal newlines instead of `\n` escapes in `cat()` messages
    - Selection filters now AND together correctly when one of them matches no cells
    - Removing an `obs` column no longer breaks the selection controls
    - Gene search no longer strips "nan" from gene descriptions (e.g. "nanos")
    - PCA variance plot sized from the stored result
- Loading 10x `.h5` files from a URL (uploads share the same temp-dir reader)
- `periodic_genes()`: time binning when `tmin != 0`, dense and `csr_array` input, and gaps from dropped bins
- `density()` and `real_time()` ignoring explicit `t_range` / `periodic`
- `density_dynamics()`: valleys never found, caller's `find_peaks_kwargs` mutated, zero delta for a single periodic peak
- `transfer_metadata()` / `propagate_metadata()`: periodic values straddling the wrap boundary (circular mean instead of median), and boolean columns becoming all `True`
- `pca(layer=...)` projecting `adata.X` instead of the layer
- Harmony crashes with a list `key` plus `reference_batch` and with small datasets (< 45 cells)
- `pool_neighbors()`: `key_added` writing obsm/obs results to layers, and truncated neighbor graphs losing their last columns
- `cca()`: clear error when `n_components` exceeds the smaller group size
- sctype: neighbor pooling crash and NaN specificity weights
- Periodic `density_nd()` without `normalize=True` integrating to 1/3 (1-D) or 1/9 (2-D)
- `write_excel()`: `sort_ascending=False` ignored, per-column sort directions misaligned, crash on datetime columns

### Removed
- Guided Pseudotime's "Estimate pseudotime start" button (it changed the pseudotime without a history entry): use Start "Total counts drop"
- Dashboard DE results from the old `rank_genes_groups`-based step are no longer shown by the results viewer
- Unused `rotate_and_project_traces()` plotter helper and the unused `normalize` / `periodic` options of the plotter's internal density estimator

### Deprecated
- `sclab.tools.cellflow._pseudotime._pseudotime.estimate_periodic_pseudotime_start` (cell density trough) emits a `DeprecationWarning`; use `sclab.tools.cellflow.estimate_start` and `apply_start`
- R-backed `pseudobulk_limma()` and `pseudobulk_edger()` (rpy2) emit a `FutureWarning`; use `pseudobulk_pylimma()` / `pseudobulk_edgepython()` or `sclab.tools.de(method="pseudobulk_limma" | "pseudobulk_edger")`. They keep 5 pseudo-replicates by default

## [0.4.2] - 2026-07-13
### Added
- `call_differential_expression()` utility to call DE genes using robust Z-score thresholding on log-fold-change combined with p-value and expression-percentage filters
- Populate `sclab.tools` package `__init__.py` to expose `cellflow`, `differential_expression`, and `labeling` submodules

### Changed
- Relax R backend availability checks for edgeR, limma, and scDblFinder to no longer require `anndata2ri`
- `periodic_genes()` now normalizes total counts before computing log expression profiles and defaults to a boxcar window with constant detrending for power spectrum estimation

### Fixed
- Fix `cellflow` density plotting issues
    - Broken relative import in `density()` preventing density plots from rendering
    - Histogram bar width now scales with the actual time range instead of a fixed fraction
- Fix `_assign_numerical` in metadata transfer to avoid division-by-zero when weights sum to zero or effective sample size is 1

## [0.4.1] - 2026-03-19
### Added
- Comprehensive documentation site with MkDocs and ReadTheDocs integration
- Getting Started guide with installation, quick start, and optional R setup instructions
- API reference documentation for all public functions and classes using mkdocstrings
- User guide structure covering standard workflow, batch integration, doublet detection, differential expression, and pseudotime analysis
- Developer guide placeholders for custom steps and event system
- Material theme with dark mode, navigation tabs, search, and code highlighting

### Changed
- Update project documentation URL to https://sclab.readthedocs.io
- Add docs dependency group separate from dev dependencies
- Expand .gitignore to exclude MkDocs build output and data files

## [0.4.0] - 2026-03-06
### Added
- Reference-based PCA (`rpca()`) with multiple reference batch support and variance filtering
- `propagate_metadata()` function for filling missing metadata values using neighbor information
- Periodic gene detection utilities using power spectrum analysis and periodogram computation
- ALRA imputation implementation with R integration and scale correction
- Configurable statistics and dummy variable creation in `aggregate_and_filter()`
- Utility modules for embedding and imputation tools
- Expression dynamics analysis (`expression_dynamics()`) for computing gene turnover over pseudotime
- Per-cell metrics: number of activated/repressed genes and transcriptional flux
- Per-gene timing summaries: peak activation/repression and acceleration/deceleration onset
- Support for gene masking, custom layers, and periodic pseudotime trajectories
- Comprehensive test suite covering import validation for all major modules
- Functional tests for preprocessing workflows including group-wise operations and normalization methods
- Pseudotime computation tests for periodic and non-periodic trajectories
- End-to-end integration test for complete analysis workflow (QC → preprocessing → PCA → pseudotime → neighbors → clustering → UMAP)
- Test utility for generating synthetic single-cell data with circular trajectories
- Support for DoubletDetection and scDblFinder methods in addition to Scrublet
- Dynamic detection and registration of available doublet detection methods
- Dense matrix support for entropy-weighted normalization
- Tests for weighted normalization across sparse, dense, and batch modes

### Changed
- Refactor `transfer_metadata()` to use shared `_propagate_metadata()` helper function
- Improve metadata transfer with proper missing value handling using backfill strategy
- Enhance pseudobulk helper functions with `make_stats` and `make_dummies` parameters
- Update edgeR and limma model fitting to use factor types and `make.names()` for R compatibility
- Allow `None` values for `use_rep` parameter in integration step with automatic fallback to "X"
- Weighted normalization now uses all genes in entropy-based scaling instead of quantile filtering for improved robustness and stability
- Improve group-wise scaling implementation to avoid AnnData implicit modification warnings and future breaking changes
- Reorganize cellflow module structure with cleaner separation of pseudotime, density dynamics, and expression dynamics
- Improve Leiden clustering with igraph flavor, 2 iterations, and undirected graphs for better cluster quality
- Update EventClient to support optional broker initialization for more flexible usage patterns
- Use BoundedIntText for minimum neighbors parameter to enforce valid input constraints
- Renamed module: sclab.tools.cellflow.pseudotime -> sclab.tools.cellflow._pseudotime
    - Renamed submodules
    - Moved helper functions to sclab.tools.cellflow.pseudotime_tools
- Refactor `normalize_weighted()` to handle both sparse and dense matrices with separate code paths
- Improve batch-wise normalization to avoid zero division errors and AnnData implicit modification warnings
- Refactor test utility `simple_loop_adata()` into composable helper functions for better maintainability

### Fixed
- Group-wise highly variable gene detection now properly handles batch-specific analysis without batch_key parameter
- Design matrix construction in edgeR/limma with proper factor conversion before filtering
- Column naming in R design matrices for better compatibility across R versions
- Removed quantile filtering from weighted normalization to prevent zero scaling factors and infinite values
- Weighted normalization now uses all genes in entropy-based scaling for improved stability
- Replace deprecated `tableId` parameter with `table_id` in itables.show() calls
- Update Output widgets to use Layout instead of deprecated style parameter
- Fix import paths throughout codebase for reorganized cellflow module structure
- Zero division handling in entropy-weighted normalization
- Batch-wise operations to use index-based masking instead of view slicing

### Documentation
- Add comprehensive NumPy-style docstrings across all public APIs
- Include usage examples, parameter descriptions, and algorithm explanations

## [0.3.3] - 2025-10-17
### Added
- Standalone `preprocess()` function for complete preprocessing workflow with configurable normalization methods
- Standalone `pca()` function with reference batch support and zero-centering option
- Standalone `qc()` function for quality control with barcode ranking
- Limma-voom differential expression analysis via `pseudobulk_limma()` as alternative to edgeR
- Support for nth root selection in periodic pseudotime start estimation
- Quantile parameter (q) to `normalize_weighted()` method for entropy-based gene filtering
- Comprehensive nox test matrix covering Python 3.10-3.14 and multiple versions of numpy, scipy, anndata, and traitlets

### Changed
- Enable normalization by default in CCA integration for better batch correction
- CCA integration now uses `svd_solver="randomized"` by default for improved performance
- Reduce default replicas per group from 10 to 5 and disable bootstrap sampling by default in pseudobulk methods
- Refactor edgeR model fitting with improved design matrix handling
- Add explicit matrix copying in transfer_metadata to prevent unintended modifications
- Improve error messages for missing R dependencies

### Fixed
- Model fitting workflow in edgeR to ensure proper design matrix construction before filtering
- Column name handling in limma design matrices with `make.names()` for R compatibility

### Performance
- Implement parallel sparse matrix multiplication using joblib for improved CCA performance
- Add configurable n_jobs parameter with CPU count detection for optimal parallelization
- Introduce chunked processing for large sparse matrices to reduce memory usage

## [0.3.2] - 2025-09-15
### Added
- Group-wise highly variable gene detection for batch-aware feature selection
- Description labels to dropdown components for better user experience

### Changed
- Replace GridBox with VBox layout in ResultsPanel for cleaner vertical organization
- Change ToggleButtons to Dropdown for category selection in results interface
- Improved highly variable gene detection to handle batch-specific analysis
- Enable pts parameter in differential expression analysis by default

### Fixed
- Highly variable gene detection now properly handles grouped analysis
- ResultsPanel layout improvements for better widget alignment

## [0.3.1] - 2025-09-14
### Added
- TransferMetadata GUI component with dynamic controls for metadata transfer operations
- CCA integration wrapper function for multi-batch data integration workflows
- Zero-centering option to PCA step with improved variance handling
- Density plotting utilities with histogram and derivative visualization support

### Changed
- Enhanced processor layer/obsm dropdown handling for better data selection across layers and obsm keys
- Updated integration step to include CCA as default method option
- Improved PCA step with conditional zero-centering and enhanced projection handling
- Enhanced density dynamics plotting with integrated visualization functions

### Fixed
- Import dependencies in density dynamics module
- Processor control updates for layer and obsm key synchronization

### Removed
- Temporarily disabled URL and upload components in DataLoader interface
- Removed conditional registration requirements for integration methods

## [0.3.0] - 2025-08-21
### Added
- Density dynamics analysis module with periodic pseudotime estimation and real-time conversion
- GuidedPseudotime GUI component with interactive path drawing and automatic periodic detection
- Comprehensive preprocessing module with filtering, normalization, and integration utilities
- CCA integration for batch correction with sparse and dense matrix support
- Doublet detection using scrublet with configurable parameters
- Automated cell type labeling using scType methodology
- Uncertainty quantification for metadata transfer with error estimates
- Excel export utility with advanced formatting and conditional coloring
- Support for weighted normalization using entropy-based scaling
- Dimension range selection for neighbor computation with dynamic PCA range updates
- Reference batch support for harmony integration
- Group-wise scaling in preprocessing step
- Minimum counts filter to QC step
- Development version support in bumpversion configuration

### Changed
- Enhanced bumpversion configuration with flexible pre-release format and regex-based parsing
- Improved metadata transfer with enhanced weighting options (connectivity, distance, constant)
- Optimized PCA projection implementation and removed redundant operations
- Conditional method registration based on available optional dependencies

### Fixed
- Row filtering with in-place subset operation to maintain AnnData object instance
- Optimized transfer_metadata implementation with better memory usage

### Dependencies
- Added R integration optional dependencies
- Pinned itables version for compatibility
- Added conditional registration for harmonypy, scanorama, and scrublet

## [0.2.5] - 2025-04-18
### Dependencies
- Added `matplotlib` as a core dependency
- Added scanpy's optional dependencies for development group

### Fixed
- Upload data buttom at DataLoader

## [0.2.4] - 2025-04-10
### Added
- Dataset Integration component
- GeneExpression visualization component

### Fixed
- Create only one layer during preprocessing

## [0.2.3] - 2025-04-03
### Dependencies
- Relax dependency versions for `tqdm` and `requests`

## [0.2.2] - 2025-04-03
### Fixed
- Added required dependencies: `tqdm`, `requests`

## [0.2.1] - 2025-04-03
### Added
- Local environment variable detection in DataLoader to discover AnnData objects
- Extensible method registry system for organizing processor steps by category
- Decorator for registering methods with custom names and ordering

### Changed
- Moved processor step name and description to class attributes for simpler creation
- Added order attribute to processor steps to support sorting

### Fixed
- Fixed initialization sequence in SCLabDashboard's GridBox parent class

### Dependencies
- Removed scikit-misc from core dependencies (now part of scanpy extra)

## [0.2.0] - 2025-04-03
### Added
- URL-based AnnData loading functionality
- Interactive file upload UI with DataLoader component
- Support for loading h5ad files from both URLs and uploads
- Scanpy-compatible modules for proper file handling

### Changed
- Refactored SCLabDashboard to support multiple data loading methods
- Made copy parameter default to False when loading AnnData objects

### Fixed
- Added missing imports for BytesIO and URL parsing
- Improved error handling for file loading operations

### Dependencies
- Moved scanpy to optional dependencies
- Added scanpy[leiden] for differential expression functionality
- Added jupyterlab to dev dependency group

## [0.1.8] - 2025-02-10
### Fixed
- Resolved plotly version compatibility issue

## [0.1.7] - 2025-02-06
### Changed
- Improved CI/CD pipeline configuration for PyPI trusted publishing
- Updated GitHub Actions workflow structure

## [0.1.4] - 2025-02-06
### Added
- BSD 3-Clause License
- Updated package metadata

## [0.1.3] - 2025-02-05
### Fixed
- Relaxed dependency constraints
- Limited Python version compatibility
- Resolved type errors
- Added missing dependencies

## [0.1.2] - 2025-02-05
### Added
- Pre-commit hooks and ruff configuration
- CI/CD pipeline and testing infrastructure
- Import tests
- Improved project metadata

## [0.1.1] - 2025-02-05
### Fixed
- Resolved circular imports in dataset module
- Added version configuration system

## [0.1.0] - 2025-02-05
### Added
- Initial release of sclab
- Event system with broker and client
- Dataset module for single-cell data handling
- SCLabDashboard for integrated data analysis
- Example processor steps for single-cell analysis
- Comprehensive documentation in README
