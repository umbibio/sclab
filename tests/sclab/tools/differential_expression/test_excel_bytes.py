import io

import pandas as pd

from sclab.tools.differential_expression import excel_bytes

from ...test_imports import run_without_ui


def test_excel_bytes_one_sheet_per_contrast_and_params():
    table = pd.DataFrame(
        {
            "contrast": ["A_vs_rest", "A_vs_rest", "B_vs_rest"],
            "gene": ["g1", "g2", "g1"],
            "pct_cnd": [0.5, 0.25, 0.1],
            "pct_ref": [0.2, 0.2, 0.3],
        }
    )
    data = excel_bytes({"table": table, "params": {"method": "wilcoxon", "n": 3}})
    sheets = pd.read_excel(io.BytesIO(data), sheet_name=None)
    assert list(sheets) == ["A_vs_rest", "B_vs_rest", "params"]
    assert list(sheets["A_vs_rest"]["gene"]) == ["g1", "g2"]
    assert dict(zip(sheets["params"]["param"], sheets["params"]["value"])) == {
        "method": "wilcoxon",
        "n": "3",
    }

    from sclab.examples.processor_steps._differential_expression import (
        excel_bytes as old,
    )

    assert old is excel_bytes  # the old import path still works

    run_without_ui("from sclab.tools.differential_expression import excel_bytes")
