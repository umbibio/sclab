"""sclab.settings.use_r: R backends hidden, and R never started, unless enabled."""

import pandas as pd
import pytest

import sclab
from sclab._settings import R_OFF, Settings
from sclab.examples.processor_steps import _doublet_detection as dd
from sclab.session import Session

from .dataset.test_codegen import make_adata

DD = "Doublet Detection"


def scdblfinder_panel(session: Session, **params) -> dict:
    return session.panel_state(DD, {"flavor": "scDblFinder", **params})


@pytest.fixture
def python_backend(monkeypatch):
    """pyscdblfinder installed; R must not be checked unless a test allows it."""
    monkeypatch.setattr(dd, "_pyscdblfinder_available", lambda: True)
    monkeypatch.setattr(dd, "_r_available", lambda: pytest.fail("R was checked"))


def test_env_var_sets_the_default(monkeypatch):
    for value, on in [("1", True), ("true", True), ("0", False), ("", False)]:
        monkeypatch.setenv("SCLAB_USE_R", value)
        assert Settings().use_r is on
    monkeypatch.delenv("SCLAB_USE_R")
    assert Settings().use_r is False
    assert dd.settings is sclab.settings


def test_r_off_lists_no_r_backend(monkeypatch, python_backend):
    monkeypatch.setattr(sclab.settings, "use_r", False)
    session = Session(make_adata())
    state = scdblfinder_panel(session)
    backend = state["params"]["backend"]
    assert [v for _, v in backend["options"]] == ["python"]
    assert backend["value"] == "python" and backend["option_needs"] == {"python": []}
    assert "scDblFinder" in [v for _, v in state["params"]["flavor"]["options"]]
    assert state["unavailable"] is None and state["reason"] is None

    # asked for anyway: the reason says how to turn R on
    assert scdblfinder_panel(session, backend="r")["reason"] == R_OFF
    step = session.processor.steps[DD]
    assert step.unavailable({"flavor": "scDblFinder", "backend": "r"}) == R_OFF


def test_r_on_lists_r_python_stays_default_r_checked_once_when_chosen(
    monkeypatch, python_backend
):
    monkeypatch.setattr(sclab.settings, "use_r", True)
    session = Session(make_adata())  # R not checked: python_backend would fail
    backend = scdblfinder_panel(session)["params"]["backend"]
    assert [v for _, v in backend["options"]] == ["python", "r"]
    assert backend["value"] == "python"

    checks = []
    monkeypatch.setattr(dd, "_r_available", lambda: checks.append(1) or True)
    for _ in range(2):
        state = scdblfinder_panel(session, backend="r")
        assert state["unavailable"] is None and state["reason"] is None
        assert state["tool"] == "R · scDblFinder::scDblFinder"
    assert checks == [1]  # cached

    monkeypatch.setattr(dd, "_r_available", lambda: False)
    session.refresh()  # re-checks
    assert "Needs R" in scdblfinder_panel(session, backend="r")["unavailable"]

    monkeypatch.setattr(sclab.settings, "use_r", False)
    session.refresh()  # picks up the setting
    backend = scdblfinder_panel(session)["params"]["backend"]
    assert [v for _, v in backend["options"]] == ["python"]


def test_r_history_entry_is_refused_with_r_off(monkeypatch):
    def fake_scdblfinder(adata, key_added, backend, **_):
        assert backend == "r"
        adata.obs[f"{key_added}_label"] = pd.Categorical(["singlet"] * adata.n_obs)

    monkeypatch.setattr(dd, "scdblfinder", fake_scdblfinder)
    monkeypatch.setattr(dd, "_r_available", lambda: True)
    monkeypatch.setattr(sclab.settings, "use_r", True)
    adata = make_adata()
    session = Session(adata.copy())
    entry = session.run(DD, {"flavor": "scDblFinder", "backend": "r"})
    assert entry["status"] == "success" and entry["params"]["backend"] == "r"
    code = session.to_code()
    assert "scdblfinder(" in code

    monkeypatch.setattr(sclab.settings, "use_r", False)
    target = Session(adata.copy())
    with pytest.raises(ValueError, match="nothing was applied") as error:
        target.replay(session.history())
    assert R_OFF in str(error.value)
    assert target.history() == []
