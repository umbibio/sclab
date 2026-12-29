"""periodic_genes' numerical outputs, against those of sclab 0.5.0.dev107,
stored in tests/sclab/golden/periodic_genes_dev107.json.

In the cases on [0, 24] the bin centres equal the bin labels, so their values
(periodogram included) are those of 0.5.0.dev106. ``cosinor_unit`` (on [0, 1])
is where fitting the true centres instead of the rounded labels shows.

The data use only ``Generator.random`` (a stable stream across numpy versions).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from sclab.tools.cellflow import periodic_genes

GOLDEN = Path(__file__).parents[3] / "golden" / "periodic_genes_dev107.json"
PERIOD = 24.0
VAR = [
    "cosinor_intercept",
    "cosinor_amplitude",
    "cosinor_phase",
    "cosinor_peak_time",
    "cosinor_r_squared",
    "cosinor_pvalue",
    "cosinor_padj",
    "pct_power_below",
    "periodic",
]
VARM = ["profile", "cosinor_fit", "harmonic_amplitudes", "periodogram"]
CASES = {
    "cosinor_h1": dict(n=12),
    "cosinor_h2": dict(n=12, n_harmonics=2, alpha=0.01),
    "cosinor_gap": dict(n=12, gap=True),
    "periodogram": dict(n=12, method="periodogram"),
    "cosinor_unit": dict(n=12, span=1.0),
}


def golden_adata(gap: bool = False) -> AnnData:
    rng = np.random.default_rng(7)
    t = rng.random(2400) * PERIOD
    if gap:  # bins 4 and 5 (centers 8 and 10) dropped
        t = t[~((t > 7) & (t < 11))]
    cols = []
    for k, peak in enumerate([2.0, 7.0, 13.0, 19.0]):
        mu = 6 * (1 + 0.6 * np.cos(2 * np.pi * (t - peak) / PERIOD))
        if k == 3:  # a second harmonic
            mu = mu + 3 * (1 + np.cos(4 * np.pi * (t - peak) / PERIOD))
        cols.append(mu)
    cols += [np.full(t.size, 6.0) for _ in range(6)]
    mu = np.column_stack(cols)
    X = np.floor(mu * (0.5 + rng.random(mu.shape)))
    obs = pd.DataFrame({"t": t}, index=[f"c{i}" for i in range(t.size)])
    var = pd.DataFrame(index=[f"g{i}" for i in range(mu.shape[1])])
    adata = AnnData(X, obs=obs, var=var)
    adata.layers["counts"] = adata.X.copy()
    return adata


def run_case(name: str) -> AnnData:
    kwargs = dict(CASES[name])
    adata = golden_adata(kwargs.pop("gap", False))
    span = kwargs.pop("span", PERIOD)
    adata.obs["t"] *= span / PERIOD
    periodic_genes(adata, "t", tmin=0.0, tmax=span, **kwargs)
    return adata


def outputs(adata: AnnData) -> dict:
    out = {"var": {}, "varm": {}}
    for c in VAR:
        if c in adata.var:
            out["var"][c] = adata.var[c].tolist()
    for k in VARM:
        if k in adata.varm:
            df = adata.varm[k]
            out["varm"][k] = {
                "columns": [str(c) for c in df.columns],
                "values": df.values.tolist(),
            }
    return out


def write_golden():
    GOLDEN.write_text(json.dumps({n: outputs(run_case(n)) for n in CASES}) + "\n")


@pytest.mark.parametrize("name", list(CASES))
def test_outputs_unchanged(name):
    expected = json.loads(GOLDEN.read_text())[name]
    got = outputs(run_case(name))

    assert list(got["var"]) == list(expected["var"])
    assert list(got["varm"]) == list(expected["varm"])
    for c, values in expected["var"].items():
        np.testing.assert_allclose(got["var"][c], values, rtol=1e-9, err_msg=c)
    for k, frame in expected["varm"].items():
        assert got["varm"][k]["columns"] == frame["columns"], k
        np.testing.assert_allclose(
            got["varm"][k]["values"], frame["values"], rtol=1e-9, atol=1e-12, err_msg=k
        )


def test_cosinor_fits_the_true_bin_centers():
    """On [0, 1] the 2-decimal labels are off the centres of 40 bins by up to
    0.005: fitting the centres recovers a cosine's peak, the labels do not."""
    n, peak = 40, 0.3
    t = np.repeat(np.arange(n) / n, 30)  # every cell at its bin's centre
    y = np.round(1e5 * (1 + 0.5 * np.cos(2 * np.pi * (t - peak))))
    obs = pd.DataFrame({"t": t}, index=[f"c{i}" for i in range(t.size)])
    # the second gene keeps the totals constant, so normalization changes nothing
    adata = AnnData(np.column_stack([y, 2e5 - y]), obs=obs)
    periodic_genes(adata, "t", tmin=0.0, tmax=1.0, n=n, layer="X")

    profile = adata.varm["profile"].iloc[0]
    rounded = profile.index.astype(float).values
    design = np.column_stack(
        [np.ones(n), np.cos(2 * np.pi * rounded), np.sin(2 * np.pi * rounded)]
    )
    _, a, b = np.linalg.lstsq(design, profile.values, rcond=None)[0]
    rounded_error = abs(np.arctan2(b, a) / (2 * np.pi) % 1 - peak)

    error = abs(adata.var["cosinor_peak_time"].iloc[0] - peak)
    assert error < 1e-5 < 1e-3 < rounded_error
