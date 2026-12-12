"""US macro factor research: which economic indicators matter, how to transform them, how many release-driven
daily factors the data support, and how those factors relate to the economy and to equities.

Edit the settings below, then press Run (about ten minutes). The reports (research_report_en.html and
research_report_zh.html) and the data files are written next to this script; the README lists them.
"""

# ---- Settings ------------------------------------------------------------------------------------------------
REFRESH_DATA = False     # True: download the latest ALFRED vintages, prices and benchmarks first (needs internet)
AS_OF = None             # None = today; "2026-12-11" rebuilds the study as it would have looked that day
DATA_FILE = None         # None = the ALFRED series in catalog.csv; or a Bloomberg-layout workbook, e.g. r"H:\econdata.xlsx"
DATA_SHEET = "Raw Data"  # the sheet of DATA_FILE that holds the data
SPX_COLUMN = "S&P 500"   # the column of DATA_FILE with the S&P 500: used as the outcome, not as an input
SPX_FILE = None          # optional CSV/XLSX with columns Date and SPX; None = the column above, else Yahoo Finance
LANGUAGES = ("en", "zh")  # reports to write
# --------------------------------------------------------------------------------------------------------------

import sys

sys.dont_write_bytecode = True
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.pipeline import run  # noqa: E402
from src.report import write  # noqa: E402


def main():
    results = run({"refresh": REFRESH_DATA, "as_of": AS_OF, "data_file": DATA_FILE, "data_sheet": DATA_SHEET,
                   "spx_column": SPX_COLUMN, "spx_file": SPX_FILE})
    write(results, LANGUAGES)
    print(f"Done in {results['elapsed'] / 60:.1f} minutes: {len(results['final'])} indicators, {len(results['selected'])} selected features, "
          f"{results['chosen']} global factors. Open research_report_en.html or research_report_zh.html")


if __name__ == "__main__":
    main()
