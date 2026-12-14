"""
Source Data workbooks for the journal: one .xlsx per figure, one tab per panel.

Each figure script calls `add_panel` with the exact table it plots, so the
values in the workbook cannot drift from the published panel. Workbooks are
written to `source_data/` beside this file and are not part of the repository.
"""
from pathlib import Path

import pandas as pd

SOURCE_DIR = Path(__file__).resolve().parent / "source_data"


def add_panel(figure, panel, table):
    """
    Write one panel's plotted values as a tab of that figure's workbook.

    Re-running a script replaces the panel's tab, so the workbook always holds
    the latest values. Tabs are kept in alphabetical order.

    Args:
        figure: Figure label as it should appear in the file name, e.g.
            "Fig. 1" or "Extended Data Fig. 9".
        panel: Panel letter(s), used as the tab name, e.g. "c,d".
        table: DataFrame of the plotted values, one row per data point.
    """
    SOURCE_DIR.mkdir(exist_ok=True)
    path = SOURCE_DIR / f"Source Data {figure}.xlsx"
    if path.exists():
        writer = pd.ExcelWriter(path, engine="openpyxl", mode="a",
                                if_sheet_exists="replace")
    else:
        writer = pd.ExcelWriter(path, engine="openpyxl", mode="w")
    with writer:
        table.to_excel(writer, sheet_name=panel, index=False)
        book = writer.book
        for index, title in enumerate(sorted(book.sheetnames)):
            book.move_sheet(title, offset=index - book.sheetnames.index(title))
