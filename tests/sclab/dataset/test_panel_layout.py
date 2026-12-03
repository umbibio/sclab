"""Layout of the step controls: labels and buttons show their full text."""

from ipywidgets import Checkbox

from sclab import SCLabDashboard

from ..test_utils import simple_loop_adata
from .test_codegen import make_adata


def test_checkboxes_take_their_text_width():
    dash = SCLabDashboard(make_adata())
    checked = 0
    for name in ("Preprocess", "Differential Expression"):
        boxes = [
            c
            for c in dash.processor.steps[name].variable_controls.values()
            if isinstance(c, Checkbox)
        ]
        assert boxes, name
        for box in boxes:
            assert box.style.description_width != "130px", box.description
            assert not box.indent, box.description
            checked += 1
    assert checked >= 3


def test_automatic_drawing_button_is_not_fixed_below_its_text():
    dash = SCLabDashboard(simple_loop_adata(n_obs=120, n_vars=40))
    step = dash.processor.steps["Guided Pseudotime"]
    button = step.auto_drawing_button
    assert button.layout.width == "auto"
    assert button.layout.flex == "0 0 auto"  # not shrunk below its text
    row = next(c for c in step.controls_list if button in getattr(c, "children", ()))
    assert row.layout.flex_flow == "row wrap"  # wraps instead of shrinking
