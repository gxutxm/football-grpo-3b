"""
Inspect every CSV in data/ so we can plan the multi-season football table.

Usage:
  python inspect_data.py > data_report.txt                 # every CSV under data/
  python inspect_data.py FILE1.csv FILE2.csv > data_report.txt   # only these files

Prints, for each file: shape, every column name, the first rows, and any column that
looks like a season, league or club, with its values and row counts. Paste data_report.txt
back into the chat.
"""

import glob
import os
import sys

import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

print("FOLDER TREE (data/): folder -> CSV files inside")
for root, dirs, files in sorted(os.walk("data")):
    csvs = sorted(x for x in files if x.endswith(".csv"))
    if csvs:
        print(f"  {root}: {csvs[:6]}{' ...' if len(csvs) > 6 else ''} ({len(csvs)} csv)")

targets = sys.argv[1:] or sorted(glob.glob("data/**/*.csv", recursive=True))
for f in targets:
    print("=" * 100)
    print(f)
    try:
        df = pd.read_csv(f, low_memory=False)
    except UnicodeDecodeError:
        df = pd.read_csv(f, low_memory=False, encoding="latin-1")
    print(f"shape: {df.shape}")
    print(f"columns ({len(df.columns)}): {list(df.columns)}")
    print("\nfirst 3 rows (first 15 columns):")
    print(df.iloc[:3, :15].to_string())

    for col in df.columns:
        lc = str(col).lower()
        if any(k in lc for k in ["season", "year", "comp", "league", "squad", "team", "club"]):
            vc = df[col].value_counts(dropna=False)
            print(f"\n[{col}] {df[col].nunique()} distinct values; top 12:")
            print(vc.head(12).to_string())

    num = df.select_dtypes("number")
    print(f"\nnumeric columns: {len(num.columns)}; columns with >20% missing: "
          f"{[c for c in df.columns if df[c].isna().mean() > 0.2]}")
print("=" * 100)
