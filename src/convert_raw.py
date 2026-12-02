"""One-off: unzip the UCI download and convert the two Excel sheets into one fast file.

Reading the 45 MB .xlsx takes minutes; every notebook reads the converted file instead.
Run from the project root:  python src/convert_raw.py
"""
from pathlib import Path
import zipfile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
ZIP = RAW / "online_retail_II.zip"
XLSX = RAW / "online_retail_II.xlsx"

if not XLSX.exists():
    with zipfile.ZipFile(ZIP) as z:
        z.extract("online_retail_II.xlsx", RAW)

sheets = pd.read_excel(XLSX, sheet_name=None, dtype={"Invoice": str, "StockCode": str})
df = pd.concat(sheets.values(), ignore_index=True)
df = df.rename(columns={"Customer ID": "CustomerID"})
df["Description"] = df["Description"].astype("string")
print({name: len(s) for name, s in sheets.items()}, "total", len(df))
print(df.dtypes)

try:
    out = ROOT / "data" / "online_retail_II.parquet"
    df.to_parquet(out, index=False)
except ImportError:
    out = ROOT / "data" / "online_retail_II.csv.gz"
    df.to_csv(out, index=False)
print("wrote", out.name, round(out.stat().st_size / 1e6, 1), "MB")
