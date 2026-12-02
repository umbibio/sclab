import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from sclab.preprocess import subsample_obs
from sclab.session import Session
from sclab.workflows import builtin

from ..dataset.test_codegen import exec_code, make_adata


def toy(sizes: dict[str, int]) -> AnnData:
    group = np.repeat(list(sizes), list(sizes.values()))
    obs = pd.DataFrame(
        {"g": pd.Categorical(group)}, index=[f"c{i}" for i in range(len(group))]
    )
    return AnnData(np.ones((len(group), 2), dtype="float32"), obs=obs)


def test_exact_count_and_original_order():
    adata = toy({"a": 50, "b": 50})
    subsample_obs(adata, 17)
    assert adata.n_obs == 17
    order = [int(n[1:]) for n in adata.obs_names]
    assert order == sorted(order)


def test_stratified_is_proportional_with_exact_total():
    adata = toy({"a": 600, "b": 300, "c": 100})
    subsample_obs(adata, 100, groupby="g")
    assert adata.obs["g"].value_counts().to_dict() == {"a": 60, "b": 30, "c": 10}

    adata = toy({"a": 7, "b": 7, "c": 7})  # remainders only
    subsample_obs(adata, 10, groupby="g")
    counts = adata.obs["g"].value_counts()
    assert counts.sum() == 10 and counts.max() - counts.min() <= 1


def test_every_group_keeps_a_cell():
    adata = toy({"a": 1000, "b": 1000, "rare": 2})
    subsample_obs(adata, 3, groupby="g")
    assert adata.obs["g"].value_counts().to_dict() == {"a": 1, "b": 1, "rare": 1}


def test_deterministic_and_seed_dependent():
    a, b, c = (toy({"a": 100, "b": 100}) for _ in range(3))
    subsample_obs(a, 30, groupby="g", random_state=1)
    subsample_obs(b, 30, groupby="g", random_state=1)
    subsample_obs(c, 30, groupby="g", random_state=2)
    assert a.obs_names.equals(b.obs_names) and not a.obs_names.equals(c.obs_names)


def test_noop_and_copy():
    adata = toy({"a": 10})
    assert subsample_obs(adata, 10) is None and adata.n_obs == 10
    assert subsample_obs(adata, 100, groupby="g") is None and adata.n_obs == 10

    out = subsample_obs(adata, 4, copy=True)
    assert out.n_obs == 4 and adata.n_obs == 10

    with pytest.raises(ValueError):
        subsample_obs(adata, 0)
    with pytest.raises(KeyError):
        subsample_obs(adata, 4, groupby="nope")


def test_missing_values_form_a_group():
    adata = toy({"a": 50, "b": 50})
    adata.obs["g"] = adata.obs["g"].astype(object)
    adata.obs.loc[adata.obs_names[:10], "g"] = None
    subsample_obs(adata, 20, groupby="g")
    assert adata.obs["g"].isna().sum() == 2


STEP = "Subsample Cells"
PARAMS = {"n": 120, "groupby": "grp", "random_state": 3}


def test_session_records_generates_code_and_replays():
    source = make_adata()
    session = Session(source.copy())
    entry = session.run(STEP, PARAMS)
    assert entry["status"] == "success"
    assert session.adata.n_obs == 120
    assert session.adata.obs["grp"].value_counts().min() >= 1

    code = session.to_code().replace('"', "'")
    assert (
        "sclab.preprocess.subsample_obs(adata, n=120, groupby='grp', random_state=3)"
        in code
    )
    assert exec_code(code, source.copy()).obs_names.equals(session.adata.obs_names)

    replayed = Session(source.copy())
    replayed.replay(session.history())
    assert replayed.adata.obs_names.equals(session.adata.obs_names)


def test_step_is_not_in_the_standard_workflow():
    assert "subsample" not in str(builtin("Standard").to_dict()).lower()


def test_dashboard_step_refreshes_and_replays(tmp_path):
    from sclab import SCLabDashboard

    from ..test_utils import run_step

    dash = SCLabDashboard(make_adata())
    run_step(dash, STEP, **PARAMS)
    assert dash.dataset.adata.n_obs == 120 == len(dash.dataset.metadata)
    assert dash.processor.step_history[-1]["params"] == PARAMS

    again = SCLabDashboard(make_adata())
    dash.processor.save_step_history(tmp_path / "h.json")
    again.processor.load_step_history(tmp_path / "h.json")
    again.processor.apply_step_history()
    assert again.dataset.adata.obs_names.equals(dash.dataset.adata.obs_names)


def test_default_number_of_cells():
    from sclab.examples.processor_steps import SubsampleCells

    assert SubsampleCells.params[0].default == 20000
