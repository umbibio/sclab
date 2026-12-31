"""``schema.GeneSets``: a plugin step's list of gene sets."""

import json
from hashlib import sha256

import anndata
import numpy as np
import pandas as pd
import pytest

from sclab.session import Session, read_step_history
from sclab import Workspace, history_hash
from sclab._io import peek_sclab
from sclab._workspace import workspace_to_code
from sclab.dataset.processor import schema as s
from sclab.dataset.processor._codegen import ADATA, call
from sclab.dataset.processor._history import format_params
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


def session(adata=None):
    if adata is None:
        X = np.ones((4, 6), dtype=np.float32)
        var = pd.DataFrame(index=GENES)
        obs = pd.DataFrame(index=[f"c{i}" for i in range(4)])
        adata = anndata.AnnData(X, obs=obs, var=var)
    out = Session(adata)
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


def full(session, key="sets"):
    """The full sets of the last history entry."""
    return session.history()[-1]["params"][key]


def refs(session, key="sets"):
    """Their references."""
    return session.history(full_gene_sets=False)[-1]["params"][key]


def store(adata):
    return json.loads(adata.uns["sclab"]["gene_sets"])


def test_gene_ids_become_sets():
    ses = session()
    step = ses.processor.steps["Count Sets"]
    step.run(sets=pd.Index(["g0", "g1"]))
    assert full(ses) == [{**gene_set("set_1"), "name": "Set 1"}]
    mixed = [gene_set(), ("g2",)]
    ses.run("Count Sets", {"sets": mixed, "one": ["g3"]})
    assert [x["id"] for x in full(ses)] == ["a", "set_2"]
    assert full(ses, "one")[0]["kind"] == "qc"


def test_matched():
    sets = [gene_set("a", ["g0.1", "zz"]), gene_set("b", [])]
    assert s.GeneSets.matched(sets, GENES) == {"a": 1, "b": 0}
    assert s.GeneSets.matched(["g0", "g1"], GENES) == {"set_1": 2}
    assert s.GeneSets.matched(None, GENES) == {}


def test_uns_holds_references_history_gives_full_sets():
    ses = session()
    a, b = gene_set("a"), gene_set("b", ["g2"])
    entry = ses.run("Count Sets", {"sets": [a, b], "one": [a]})
    assert entry["params"]["sets"] == full(ses) == [a, b]
    canonical = json.dumps(a, sort_keys=True, separators=(",", ":"))
    sha = sha256(canonical.encode()).hexdigest()
    ref = {"ref": f"a@{sha[:8]}", "id": "a", "name": "a", "kind": "qc", "n": 2}
    assert refs(ses)[0] == {**ref, "sha": sha}
    assert refs(ses, "one") == refs(ses)[:1]
    for stored in (
        read_step_history(ses.adata, full_gene_sets=False),
        json.loads(ses.adata.uns["sclab"]["history"]),
    ):
        assert stored[-1]["params"]["sets"] == refs(ses)
    assert read_step_history(ses.adata)[-1]["params"]["sets"] == [a, b]
    names = [r["ref"] for r in refs(ses)]
    assert store(ses.adata) == dict(zip(names, [a, b]))  # a stored once
    assert '"genes": ["g2"]' in ses.to_code() and '"ref"' not in ses.to_code()
    # a reference is accepted back
    again = ses.run("Count Sets", {"sets": refs(ses)})
    assert again["params"]["sets"] == [a, b]


def test_history_view_shows_a_set_in_one_line():
    ses = session()
    ses.run("Count Sets", {"sets": [gene_set("a"), gene_set("b", ["g2"])]})
    a, b = (r["ref"] for r in refs(ses))
    text = f"sets=a (2 genes) · {a}, b (1 genes) · {b}"
    for value in (full(ses), refs(ses)):
        assert format_params({"sets": value}) == text


def test_edited_set_gets_another_ref_and_each_replays_its_version():
    ses = session()
    first, edited = gene_set("a"), gene_set("a", ["g0", "g1", "g2"])
    ses.run("Count Sets", {"sets": [first]})
    ses.run("Count Sets", {"sets": [edited]})
    old, new = (
        e["params"]["sets"][0]["ref"] for e in ses.history(full_gene_sets=False)
    )
    assert old != new and set(store(ses.adata)) == {old, new}
    target = session()
    seen = []
    target.replay(
        ses.history(), on_step=lambda i, n, e: seen.append(e["params"]["sets"])
    )
    assert seen == [[first], [edited]]
    assert target.history_hash() == ses.history_hash()

    # by reference, from the data's own store
    target = session()
    target.adata.uns["sclab"] = {"gene_sets": ses.adata.uns["sclab"]["gene_sets"]}
    target.replay(ses.history(full_gene_sets=False))
    assert target.history_hash() == ses.history_hash()
    assert list(target.adata.obs["a"]) == [3.0] * 4


def test_long_sets_replay_after_h5ad(tmp_path):
    ses = session()
    long = gene_set("a", GENES * 10)  # more than UNS_LIST_LIMIT genes
    many = [gene_set(f"s{i}", ["g0"]) for i in range(60)]  # and sets
    ses.run("Count Sets", {"sets": [long, *many]})
    ses.adata.write_h5ad(tmp_path / "a.h5ad")
    saved = anndata.read_h5ad(tmp_path / "a.h5ad")

    loaded = session(saved.copy())
    assert loaded.history() == ses.history()  # nothing summarized
    assert loaded.to_code().count('"g5"') == 10
    digest = history_hash(ses.history())
    assert digest == ses.history_hash() == loaded.history_hash()
    assert peek_sclab(tmp_path / "a.h5ad")["history_hash"] == digest
    target = session()
    target.replay(read_step_history(saved))
    assert target.history()[-1]["params"] == ses.history()[-1]["params"]
    assert target.to_code() == ses.to_code()


@pytest.mark.parametrize("damage", ["missing", "tampered"])
def test_replay_refuses_without_the_recorded_set(damage):
    ses = session()
    ses.run("Count Sets", {"sets": [gene_set("a")]})
    ses.run("Count Sets", {"sets": [gene_set("b", ["g2"])]})
    ref = refs(ses)[0]["ref"]
    stored = store(ses.adata)
    if damage == "missing":
        del stored[ref]
    else:
        stored[ref]["genes"] = ["g3"]
    target = session()
    target.adata.uns["sclab"] = {"gene_sets": json.dumps(stored)}
    with pytest.raises(ValueError, match=f"gene set '{ref}' is missing"):
        target.replay(ses.history(full_gene_sets=False))
    assert not target.history() and "a" not in target.adata.obs  # nothing applied
    with pytest.raises(ValueError, match="not stored in this data"):
        target.run("Count Sets", {"sets": refs(ses)})

    # a damaged file: its history keeps the reference, which does not replay
    damaged = ses.adata.copy()
    damaged.uns["sclab"]["gene_sets"] = json.dumps(stored)
    history = read_step_history(damaged)
    assert history[-1]["params"]["sets"] == refs(ses)
    with pytest.raises(ValueError, match="is missing"):
        session().replay(history)


def test_full_dict_history_replays():
    # as recorded before references (and as a saved history file holds)
    sets = [gene_set("a")]
    old = [{"step": "Count Sets", "params": {"sets": sets, "one": None}}]
    target = session()
    target.replay(old)
    assert full(target) == sets
    target.replay(old)  # already applied: the same, by reference or in full
    assert len(target.history()) == 1


def test_saved_history_file_replays_anywhere(tmp_path):
    ses = session()
    ses.run("Count Sets", {"sets": [gene_set("a")]})
    path = tmp_path / "history.json"
    ses.processor.save_step_history(path)
    target = session()
    target.processor.load_step_history(path)
    target.processor.apply_step_history()
    assert target.history_hash() == ses.history_hash()


def test_keep_subset_keeps_the_store():
    ses = session()
    ses.run("Count Sets", {"sets": [gene_set("a")]})
    before = store(ses.adata)
    ses.run("filter_rows", {"index": list(ses.adata.obs_names[:2])})
    assert ses.adata.n_obs == 2 and store(ses.adata) == before
    assert store(ses.adata[:1].copy()) == before


def test_workspace_code_inlines_the_sets(tmp_path):
    ses = session()
    ses.run("Gene Set Scores", {"sets": [gene_set("a")], "layer": "counts"})
    ses.adata.write_h5ad(tmp_path / "a.h5ad")
    other = session().adata
    ws = Workspace(
        {"mem": other, "file": tmp_path / "a.h5ad"}, workspace_dir=tmp_path / "ws"
    )
    assert ws.history("file")[-1]["params"]["sets"] == [gene_set("a")]
    code = workspace_to_code(ws, "file")  # its history and sets read from the file
    assert '"genes": ["g0", "g1"]' in code and "gene sets" not in code
