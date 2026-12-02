import re
import tempfile
from pathlib import Path

import pandas as pd

from sclab.utils import write_excel


def _sheet_name(name: str, taken: set[str]) -> str:
    """An Excel sheet name: no ``[]:*?/\\``, at most 31 characters, unique."""
    base = re.sub(r"[\[\]:*?/\\]", "_", str(name))[:31] or "sheet"
    out, i = base, 2
    while out.lower() in taken:
        out, i = f"{base[: 30 - len(str(i))]}~{i}", i + 1
    taken.add(out.lower())
    return out


def excel_bytes(entry: dict) -> bytes:
    """A differential expression result as an .xlsx file.

    One sheet per contrast, then a ``params`` sheet.

    Parameters
    ----------
    entry : dict
        A result as :func:`sclab.tools.differential_expression.differential_expression`
        stores it in ``adata.uns``: a dict with the keys ``"table"`` (a DataFrame
        with ``gene`` and ``contrast`` columns) and ``"params"``.

    Returns
    -------
    bytes
        The contents of the .xlsx file.
    """
    table: pd.DataFrame = entry["table"]
    taken = {"params"}
    sheets = {
        _sheet_name(contrast, taken): df.drop(columns="contrast").set_index("gene")
        for contrast, df in table.groupby("contrast", sort=False)
    }
    params = entry["params"]
    sheets["params"] = pd.DataFrame(
        {"value": [str(v) for v in params.values()]},
        index=pd.Index(list(params), name="param"),
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "de.xlsx"
        write_excel(
            sheets,
            path,
            column_formats={"pct_cnd": "percentage", "pct_ref": "percentage"},
        )
        return path.read_bytes()
