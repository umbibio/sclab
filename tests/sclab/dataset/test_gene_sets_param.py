"""``schema.GeneSets``: a plugin step's list of gene sets."""

import json

import anndata
import numpy as np
import pandas as pd
import pytest

from sclab.session import Session, read_step_history
from sclab.dataset.processor import schema as s
from sclab.dataset.processor._codegen import ADATA, call
from sclab.dataset.processor.step import ProcessorStepBase

GENES = [f"g{i}" for i in range(6)]


def gene_set(id="a", genes=("g0", "g1"), kind="qc"):
    return {
        "id": id,
        "name": id,
        "kind": kind,
        "component": None,
        "genes": list(genes),
        "source": {"kind": "custom"},
    }


class CountSets(ProcessorStepBase):
    name = "count_sets"
    description = "Count Sets"
    params = [
        s.GeneSets("sets", "Gene sets", kind="qc", help="Sets"),
        s.GeneSets("one", "One set", multiple=False),
    ]

    def validate(self, params):
        return None if params["sets"] else "Choose the gene sets"

    def function(self, sets=None, one=None):
        adata = self.parent.dataset.adata
        for x in sets:
            adata.obs[x["id"]] = adata[:, x["genes"]].X.sum(axis=1)

    def to_code(self, params):
        return call("count_sets", ADATA, params["sets"])


def session():
    X = np.ones((4, 6), dtype=np.float32)
    var = pd.DataFrame(index=GENES)
    obs = pd.DataFrame(index=[f"c{i}" for i in range(4)])
    out = Session(anndata.AnnData(X, obs=obs, var=var))
    out.processor.add_steps(CountSets, "Plugins")
    return out


def test_export_description():
    sets, one = s.step_schema(CountSets)["params"]
    json.dumps(sets)
    assert sets == {
        "type": "GeneSets",
        "name": "sets",
        "label": "Gene sets",
        "help": "Sets",
        "visible": None,
        "enabled": None,
        "omit_hidden": False,
        "kind": "qc",
        "multiple": True,
        "default": None,
    }
    assert (one["kind"], one["multiple"]) == (None, False)


@pytest.mark.parametrize(
    "params, reason",
    [
        ({"sets": [{"id": "a"}]}, "missing"),
        ({"sets": [gene_set(kind="enrichment")]}, "is a 'enrichment' set, not 'qc'"),
        ({"sets": [gene_set(kind=None)]}, "'kind' must be one of"),
        ({"sets": {"a": ["g0"]}}, "must be a list of gene sets"),
        ({"sets": [{"id": "c", "sets": []}]}, "is a collection"),
        ({"sets": [gene_set()], "one": [["g0"], ["g1"]]}, "takes one gene set"),
    ],
)
def test_validation(params, reason):
    ses = session()
    assert reason in ses.panel_state("Count Sets", params)["reason"]
    with pytest.raises(ValueError, match=reason):
        ses.run("Count Sets")
    assert not ses.history()
    step = ses.processor.steps["Count Sets"]
    step.values = {}
    with pytest.raises(ValueError, match=reason):
        step.run(**params)  # given to run(), past the panel


def test_unset():
    ses = session()
    for value in (None, []):
        state = ses.panel_state("Count Sets", {"sets": value})
        assert state["reason"] == "Choose the gene sets"


def test_gene_ids_become_sets():
    ses = session()
    step = ses.processor.steps["Count Sets"]
    step.run(sets=pd.Index(["g0", "g1"]))
    expected = {**gene_set("set_1"), "name": "Set 1"}
    assert ses.history()[-1]["params"]["sets"] == [expected]
    mixed = [gene_set(), ("g2",)]
    entry = ses.run("Count Sets", {"sets": mixed, "one": ["g3"]})
    assert [x["id"] for x in entry["params"]["sets"]] == ["a", "set_2"]
    assert entry["params"]["one"][0]["kind"] == "qc"


def test_matched():
    sets = [gene_set("a", ["g0.1", "zz"]), gene_set("b", [])]
    assert s.GeneSets.matched(sets, GENES) == {"a": 1, "b": 0}
    assert s.GeneSets.matched(["g0", "g1"], GENES) == {"set_1": 2}
    assert s.GeneSets.matched(None, GENES) == {}


def test_run_and_replay_after_h5ad(tmp_path):
    ses = session()
    sets = [gene_set("a"), gene_set("b", ["g2"])]
    entry = ses.run("Count Sets", {"sets": sets})
    assert entry["status"] == "success" and entry["params"]["sets"] == sets
    assert '"genes": ["g2"]' in ses.to_code()
    ses.adata.write_h5ad(tmp_path / "a.h5ad")
    saved = Session(anndata.read_h5ad(tmp_path / "a.h5ad")).history()

    target = session()
    target.replay(saved)
    assert target.history()[-1]["params"]["sets"] == sets
    assert list(target.adata.obs["b"]) == [1.0] * 4
    assert target.to_code() == ses.to_code()


def test_long_gene_lists_are_summarized_in_adata():
    ses = session()
    genes = [f"g{i}" for i in range(6)] * 10  # more than UNS_LIST_LIMIT
    ses.run("Count Sets", {"sets": [gene_set("a", genes)]})
    assert ses.history()[-1]["params"]["sets"][0]["genes"] == genes
    # as any long list in a Data value: displayed, not replayed
    with pytest.raises(ValueError, match="summarized"):
        session().replay(read_step_history(ses.adata))
