"""The QC plot of a file read with a barcode cap also draws the whole curve."""

import numpy as np
import pytest

from sclab import SCLabDashboard

from ...test_data_loader import _write_raw_h5
from ...test_utils import run_step

QC = dict(min_counts=0, min_genes=0, min_cells=0, max_rank=0)


@pytest.fixture
def dash(tmp_path):
    _write_raw_h5(tmp_path / "raw.h5")  # 9 barcodes, totals 5 0 9 3 3 7 1 3 0
    d = SCLabDashboard(str(tmp_path / "raw.h5"), max_barcodes=4)
    run_step(d, "QC", **QC)
    return d


def named(plotter, start):
    return [t for t in plotter.g.data if (t.name or "").startswith(start)]


def test_qc_plot_draws_the_curve_of_all_barcodes_and_the_cutoff(dash):
    plotter = dash.plotter
    ctrl = plotter.controls
    assert ctrl.selected_axes.children[0].value == "barcode_rank"
    assert ctrl.log_axes.children[1].value  # total_counts on a log axis
    (curve,) = named(plotter, "All 9 barcodes")
    (cutoff,) = named(plotter, "Cut-off: top 4")
    cells = [t for t in plotter.g.data if t not in (curve, cutoff)]
    assert cells and plotter.g.data[0] is curve  # below the cells
    assert len(cells) == len(plotter.g.data) - 2

    totals = np.array([9, 7, 5, 3, 3, 3, 1])  # the non-zero totals, descending
    np.testing.assert_allclose(curve.y[-len(totals) :], np.log10(totals), rtol=1e-6)
    assert max(curve.x) == 7  # the 7 non-zero barcodes of the file, not the loaded 4
    assert list(cutoff.x) == [4, 4]  # the cut-off: the loaded barcodes
    assert plotter.g.layout.xaxis.range[1] > 7  # the whole curve is in view


def test_qc_plot_is_unchanged_without_a_cap(dash):
    plotter = dash.plotter
    names = ("All", "Cut")
    with_curve = [t for t in plotter.g.data if not (t.name or "").startswith(names)]
    del dash.dataset.adata.uns["sclab"]["top_barcodes"]
    plotter.make_new_figure()
    assert not named(plotter, "All") and not named(plotter, "Cut-off")
    assert len(plotter.g.data) == len(with_curve)
    assert [t.type for t in plotter.g.data] == [t.type for t in with_curve]
    assert plotter.g.layout.xaxis.range[1] < 7
