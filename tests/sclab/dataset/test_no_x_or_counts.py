"""Data without X, or whose X is not raw counts: X is filled from a layer, and
the counts layer is made only from raw counts (else steps say they need one)."""

import re
import warnings

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from sclab import SCLabDashboard
from sclab.dataset import ensure_x_and_counts
from sclab.dataset._dataset import DatasetCore
from sclab.dataset.processor.step._step import NEEDS_COUNTS
from sclab.session import Session

from .test_codegen import assert_same_adata, exec_code

NO_COUNTS = "X does not look like raw counts, so there is no counts layer"
NO_COUNTS_LAYER = "No layer is clearly raw counts"
NOT_RAW = "Counts layer 'counts' does not look like raw counts"


def make_adata(X="log", **layers) -> AnnData:
    """60 cells x 30 genes; X and the layers "log" (log1p of counts), "raw"
    (counts) or None (X only)."""
    rng = np.random.default_rng(0)
    counts = rng.poisson(2.0, size=(60, 30)).astype(np.float32)
    obs = pd.DataFrame(
        {
            "grp": pd.Categorical(["a", "b"] * 30),
            "sample": pd.Categorical(["s1", "s2", "s3", "s4"] * 15),
            "batch": pd.Categorical(["b1", "b2"] * 30),
        },
        index=[f"c{i}" for i in range(60)],
    )
    var = pd.DataFrame(
        {"highly_variable": [True, False] * 15}, index=[f"g{i}" for i in range(30)]
    )
    values = {"log": np.log1p(counts), "raw": counts, None: None}
    layers = {k: values[v].copy() for k, v in layers.items()}
    return AnnData(X=values[X], obs=obs, var=var, layers=layers)


def reason(session: Session, step: str, params: dict | None = None) -> str | None:
    return session.panel_state(step, params)["reason"]


def assert_counts_steps_refused(session: Session):
    assert reason(session, "QC") == NEEDS_COUNTS
    assert reason(session, "Preprocess") == NEEDS_COUNTS
    with pytest.raises(ValueError, match=NEEDS_COUNTS):
        session.run("QC")
    if "Doublet Detection" in session.processor.steps:
        assert reason(session, "Doublet Detection").startswith(NEEDS_COUNTS)
    de = {"method": "pseudobulk_limma", "groupby": "grp", "sample_key": "sample"}
    state = session.panel_state("Differential Expression", de)
    if state["unavailable"] is None:  # pylimma installed
        assert state["reason"].startswith(NEEDS_COUNTS)
    pca = {"reference_batch": "b1", "mask_var": "highly_variable"}
    assert reason(session, "PCA", pca).startswith(NEEDS_COUNTS)
    session.unset("PCA", list(pca))  # panel_state keeps the values it is given
    assert reason(session, "PCA") is None  # PCA on X runs


def test_no_x_with_a_counts_like_layer():
    adata = make_adata(None, logcounts="log", umi="raw")
    with pytest.warns(UserWarning, match="has no X: using layer 'logcounts' as X"):
        session = Session(adata)
    X = session.adata.X
    np.testing.assert_array_equal(X, adata.layers["logcounts"])
    assert not np.shares_memory(X, session.adata.layers["logcounts"])  # steps change X
    assert session.dataset.counts_layer == "umi"  # used, not copied
    assert "counts" not in session.adata.layers
    assert reason(session, "QC") is None


def test_no_x_with_only_a_logcounts_layer():
    adata = make_adata(None, logcounts="log")
    with pytest.warns(UserWarning) as record:
        session = Session(adata, batch_key="batch")
    messages = [str(w.message) for w in record]
    assert any("has no X: using layer 'logcounts' as X" in m for m in messages)
    assert any(NO_COUNTS in m for m in messages)
    np.testing.assert_array_equal(session.adata.X, adata.layers["logcounts"])
    assert not np.shares_memory(session.adata.X, session.adata.layers["logcounts"])
    assert "counts" not in session.adata.layers
    assert_counts_steps_refused(session)


def test_no_x_and_no_layers_raises():
    with pytest.raises(ValueError, match="no X and no layers: nothing to analyse"):
        Session(make_adata(None))


def test_float_x_without_counts_layer_session_and_dashboard():
    with pytest.warns(UserWarning, match=NO_COUNTS):
        session = Session(make_adata(), batch_key="batch")
    assert list(session.adata.layers.keys()) in ([], [None])  # anndata 0.13: X
    assert_counts_steps_refused(session)
    assert session.run("PCA", {"n_comps": 5})["status"] == "success"

    with pytest.warns(UserWarning, match=NO_COUNTS):
        dash = SCLabDashboard(make_adata())
    assert "counts" not in dash.dataset.adata.layers
    qc = dash.processor.steps["QC"]
    assert qc.run_button.disabled and NEEDS_COUNTS in qc.status.value
    assert not dash.broker.exceptions_log


def test_setting_a_counts_layer_makes_the_steps_available():
    with pytest.warns(UserWarning, match=NO_COUNTS_LAYER):
        session = Session(make_adata(mine="raw"))  # an unknown name: no role
    assert reason(session, "QC") == NEEDS_COUNTS
    session.dataset.set_counts_layer("mine")
    assert reason(session, "QC") is None
    assert reason(session, "Preprocess") is None
    assert session.run("QC", {"min_counts": 1, "min_genes": 1})["status"] == "success"

    with pytest.warns(UserWarning, match=NO_COUNTS_LAYER):
        dash = SCLabDashboard(make_adata(mine="raw"))
    qc = dash.processor.steps["QC"]
    assert qc.run_button.disabled
    dash.counts_layer_dropdown.value = "mine"
    assert dash.dataset.counts_layer == "mine"
    assert not qc.run_button.disabled and qc.status.value == ""


def test_raw_x_still_gets_a_counts_copy():
    adata = make_adata("raw")
    session = Session(adata)  # no warning: as before
    np.testing.assert_array_equal(session.adata.layers["counts"], adata.X)
    assert session.adata.layers["counts"] is not session.adata.X


@pytest.mark.parametrize("suffix", [".zarr", ".h5ad"])
def test_lazy_data_without_x_follows_the_same_rule(tmp_path, suffix):
    from sclab.io import read_adata

    path = tmp_path / f"no_x{suffix}"
    adata = make_adata(None, logcounts="log")
    if suffix == ".zarr":
        pytest.importorskip("zarr")
        adata.write_zarr(path)
    else:
        adata.write_h5ad(path)
    session = Session(read_adata(path, lazy=True))
    assert session.adata.X is None  # nothing made before X is loaded
    with pytest.warns(UserWarning) as record:
        session.load_x()
    messages = [str(w.message) for w in record]
    assert any("using layer 'logcounts' as X" in m for m in messages)
    assert any(NO_COUNTS in m for m in messages)
    assert session.adata.X is not None and "counts" not in session.adata.layers
    assert reason(session, "QC") == NEEDS_COUNTS


# ---- layer roles with several matrices: name and content must agree ----------


@pytest.mark.parametrize(
    "layers, counts",
    [
        ({"log1p": "log"}, None),  # X has no name: integer X is not counts
        ({"counts": "raw"}, "counts"),
        ({"UMI": "raw"}, "UMI"),  # names: case-insensitive
        ({"foo": "raw"}, None),  # an unknown name
        ({"spliced": "raw"}, None),  # velocity layers are never counts
        ({"counts": "log"}, None),  # name and content disagree
        ({"raw": "raw", "umi": "raw"}, None),  # two candidates
    ],
)
def test_integer_x_with_layers(layers, counts):
    adata = make_adata("raw", **layers)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        found = ensure_x_and_counts(adata, "counts", trust=False)  # the default's
    messages = [str(w.message) for w in record]
    if counts is None:
        assert found != "counts" or "counts" not in adata.layers
        assert messages == [
            f"{NO_COUNTS_LAYER} (layers: {list(layers)}), so there is no counts "
            "layer; steps that need raw counts are unavailable until you set one "
            "(the counts layer setting, set_counts_layer, or "
            "Session(..., counts_layer=...))"
        ]
    else:
        assert found == counts and not messages
    assert set(adata.layers.keys()) - {None} == set(layers)  # nothing copied


def test_integer_x_and_log1p_session_has_no_counts():
    match = re.escape(f"{NO_COUNTS_LAYER} (layers: ['log1p'])")
    with pytest.warns(UserWarning, match=match):
        session = Session(make_adata("raw", log1p="log"))
    assert "counts" not in session.adata.layers
    assert reason(session, "QC") == NEEDS_COUNTS
    session.dataset.set_counts_layer(None)  # was "counts", missing: same reasons
    assert reason(session, "QC") == NEEDS_COUNTS


def test_float_counts_layer_is_not_counts():
    with pytest.warns(UserWarning, match=NO_COUNTS_LAYER):
        session = Session(make_adata(counts="log"))
    assert session.dataset.counts_layer is None  # the layer is kept, not used
    np.testing.assert_array_equal(session.adata.layers["counts"], session.adata.X)
    assert_counts_steps_refused(session)


def test_explicit_float_counts_layer_is_trusted(monkeypatch):
    """A counts layer passed explicitly is used as is (e.g. CellBender or
    SoupX floats), not scanned in full, with a warning; the default one is
    checked."""
    adata = make_adata(counts="log")
    expected = rf"{NOT_RAW} \(non-integer values, max [\d.]+\): steps that need"
    with pytest.warns(UserWarning, match=expected):
        assert ensure_x_and_counts(adata.copy(), "counts") == "counts"
    with pytest.warns(UserWarning, match=NOT_RAW):
        session = Session(adata.copy(), counts_layer="counts")
    with pytest.warns(UserWarning, match=NOT_RAW):
        assert DatasetCore(adata.copy(), counts_layer="counts").counts_layer == "counts"
    with pytest.warns(UserWarning, match=NOT_RAW):
        dash = SCLabDashboard(adata.copy(), counts_layer="counts")
    assert session.dataset.counts_layer == "counts"
    assert reason(session, "QC") is None
    assert dash.dataset.counts_layer == "counts"

    with pytest.warns(UserWarning, match=NO_COUNTS_LAYER):  # the default: checked
        assert ensure_x_and_counts(adata.copy(), "counts", trust=False) is None
    with pytest.warns(UserWarning, match=NO_COUNTS_LAYER):
        assert DatasetCore(adata.copy()).counts_layer is None
    with pytest.warns(UserWarning, match=NO_COUNTS_LAYER):
        assert SCLabDashboard(adata.copy()).dataset.counts_layer is None

    def scan(X):
        raise AssertionError("a trusted counts layer is not scanned")

    monkeypatch.setattr("sclab.dataset._dataset.looks_like_raw_counts", scan)
    with pytest.warns(UserWarning, match=NOT_RAW):  # from a sample
        assert ensure_x_and_counts(adata.copy(), "counts") == "counts"


def test_explicit_float_counts_layer_code_roundtrip():
    adata = make_adata(counts="log")
    with pytest.warns(UserWarning, match=NOT_RAW):
        session = Session(adata.copy(), counts_layer="counts")
    assert session.run("PCA", {"n_comps": 5})["status"] == "success"
    code = session.to_code()
    ensure = "sclab.dataset.ensure_x_and_counts(adata, counts_layer)"
    assert f'counts_layer = "counts"\n{ensure}' in code
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", NOT_RAW, UserWarning)  # as the session
        out = exec_code(code, adata.copy())
    assert_same_adata(session.adata, out)


def test_no_x_with_counts_and_logcounts():
    adata = make_adata(None, counts="raw", logcounts="log")
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        session = Session(adata)
    assert [str(w.message) for w in record] == [
        "This file has no X: using layer 'logcounts' as X"
    ]
    np.testing.assert_array_equal(session.adata.X, adata.layers["logcounts"])
    assert session.dataset.counts_layer == "counts"
    assert reason(session, "QC") is None


def test_no_x_with_velocity_layers_only_raises():
    adata = make_adata(None, spliced="raw", unspliced="raw")
    message = (
        "Can't tell which matrix to analyze: set adata.X to one of the layers "
        "['spliced', 'unspliced']"
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        Session(adata)


def test_no_x_with_counts_only_uses_them():
    adata = make_adata(None, umi="raw", spliced="raw")
    with pytest.warns(UserWarning, match="using layer 'umi' as X"):
        found = ensure_x_and_counts(adata, "counts")
    assert found == "umi" and "counts" not in adata.layers


def test_no_x_with_a_single_layer_is_unchanged():
    adata = make_adata(None, spliced="raw")
    with pytest.warns(UserWarning, match="using layer 'spliced' as X"):
        assert ensure_x_and_counts(adata, "counts") == "counts"
    np.testing.assert_array_equal(adata.layers["counts"], adata.layers["spliced"])


# ---- counts_layer=None: no raw counts ---------------------------------------


def test_counts_layer_none_fills_x_only():
    adata = make_adata(None, counts="raw")
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        assert ensure_x_and_counts(adata, None) is None
    assert [str(w.message) for w in record] == [
        "This file has no X: using layer 'counts' as X"
    ]
    assert set(adata.layers.keys()) - {None} == {"counts"}


def test_counts_layer_none_with_integer_x():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        session = Session(make_adata("raw", umi="raw", counts="raw"), counts_layer=None)
    assert session.dataset.counts_layer is None
    assert "counts" in session.adata.layers  # kept, not used
    assert reason(session, "QC") == NEEDS_COUNTS
    assert reason(session, "Preprocess") == NEEDS_COUNTS
    assert reason(session, "Doublet Detection").startswith(NEEDS_COUNTS)

    session.dataset.set_counts_layer("umi")
    assert reason(session, "QC") is None
    assert reason(session, "Preprocess") is None
    session.dataset.set_counts_layer(None)
    assert reason(session, "QC") == NEEDS_COUNTS
    assert reason(session, "Preprocess") == NEEDS_COUNTS


def test_counts_layer_none_code_roundtrip():
    adata = make_adata(counts="raw")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        session = Session(adata.copy(), counts_layer=None)
    assert session.run("PCA", {"n_comps": 5})["status"] == "success"
    code = session.to_code()
    ensure = "sclab.dataset.ensure_x_and_counts(adata, counts_layer)"
    assert f"counts_layer = None\n{ensure}" in code
    assert "counts_layer=counts_layer" in code
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = exec_code(code, adata.copy())
    assert_same_adata(session.adata, out)


def test_lazy_data_takes_the_found_counts_layer_on_load(tmp_path):
    from sclab.io import read_adata

    path = tmp_path / "no_x.h5ad"
    make_adata(None, logcounts="log", umi="raw").write_h5ad(path)
    session = Session(read_adata(path, lazy=True))
    assert session.dataset.counts_layer == "counts"
    with pytest.warns(UserWarning, match="using layer 'logcounts' as X"):
        session.load_x()
    assert session.dataset.counts_layer == "umi"
    assert reason(session, "QC") is None


def stored(adata: AnnData, counts_layer: str) -> AnnData:
    adata.uns["sclab"] = {"settings": {"counts_layer": counts_layer}}
    return adata


def test_stored_float_counts_layer_is_used_and_warns():
    """A counts layer from the saved settings is used as is, as a given one,
    with the warning, also on the panels of the steps that read it."""
    adata = stored(make_adata(counts="log"), "counts")
    with pytest.warns(UserWarning, match=NOT_RAW):
        session = Session(adata.copy())
    with pytest.warns(UserWarning, match=NOT_RAW):
        dash = SCLabDashboard(adata.copy())
    assert session.dataset.counts_layer == dash.dataset.counts_layer == "counts"
    warning = session.dataset.counts_warning
    assert warning.startswith(f"{NOT_RAW} (non-integer values")
    for step in ("QC", "Preprocess"):
        state = session.panel_state(step)
        assert state["reason"] is None and warning in state["warning"]
        dash_step = dash.processor.steps[step]
        dash_step._refresh()
        assert warning in dash_step._warning
    assert session.panel_state("QC", {"layer": "log"})["warning"] is None
    session.dataset.set_counts_layer(None)
    assert session.dataset.counts_warning is None


def test_counts_warning_is_checked_once_per_matrix(monkeypatch):
    adata = make_adata(counts="log")
    with pytest.warns(UserWarning, match=NOT_RAW):
        session = Session(adata, counts_layer="counts")
    calls = []
    monkeypatch.setattr(
        "sclab.dataset._dataset.raw_counts_problem", lambda X: calls.append(X) or "x"
    )
    for _ in range(3):
        session.panel_state("QC")
    assert len(calls) == 1
    session.adata.layers["counts"] = session.adata.layers["counts"].copy()
    session.panel_state("QC")
    assert len(calls) == 2


@pytest.mark.parametrize("explicit", [True, False])
def test_integer_counts_layers_do_not_warn(explicit):
    """Raw counts, also as floats (3.0), given or stored: no warning."""
    adata = make_adata(counts="raw")  # float32 integers
    int_adata = make_adata(counts="raw")
    int_adata.layers["counts"] = int_adata.layers["counts"].astype(np.int64)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        for a in (adata, int_adata):
            if explicit:
                session = Session(a, counts_layer="counts")
            else:
                session = Session(stored(a, "counts"))
            assert session.dataset.counts_warning is None
            assert session.panel_state("QC")["warning"] is None


def test_default_counts_guess_stays_cautious():
    """Nothing chosen (nor a valid stored setting): a float "counts" layer is
    not used, so there is nothing to warn about it."""
    for adata in (make_adata(counts="log"), stored(make_adata(counts="log"), "gone")):
        with pytest.warns(UserWarning, match=NO_COUNTS_LAYER) as record:
            session = Session(adata)
        assert not any(NOT_RAW in str(w.message) for w in record)
        assert session.dataset.counts_layer is None
        assert session.dataset.counts_warning is None


def test_lazy_data_warns_on_load(tmp_path):
    from sclab.io import read_adata

    path = tmp_path / "float_counts.h5ad"
    make_adata(counts="log").write_h5ad(path)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        session = Session(read_adata(path, lazy=True), counts_layer="counts")
        assert session.dataset.counts_warning is None  # not loaded: not checked
    with pytest.warns(UserWarning, match=NOT_RAW):
        session.load_x()
    assert session.dataset.counts_warning.startswith(NOT_RAW)
