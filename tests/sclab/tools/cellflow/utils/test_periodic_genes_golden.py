"""periodic_genes' numerical outputs, against those of sclab 0.5.0.dev106 (the
code before the bin bookkeeping, error types and full-curve peak were added),
stored in tests/sclab/golden/periodic_genes_dev106.json.

The data use only ``Generator.random`` (a stable stream across numpy versions).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from sclab.tools.cellflow import periodic_genes

GOLDEN = Path(__file__).parents[3] / "golden" / "periodic_genes_dev106.json"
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
    periodic_genes(adata, "t", tmin=0.0, tmax=PERIOD, **kwargs)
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
