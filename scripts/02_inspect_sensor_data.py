#!/usr/bin/env python3
"""Summarise every MmCows sensor table: columns, row count, first rows, value ranges.

Run after 01_unzip_core.sh (a small job, it only reads a little of each file):
  python3 -I scripts/02_inspect_sensor_data.py \
      > logs/02_inspect_sensor_data.txt

For large modalities (immu, ankle, uwb, pressure) only the first file per cow is read,
and only its first 200k rows, to keep it fast.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = (Path(__file__).resolve().parents[1] / "mmcows/sensor_data")
BIG = {"immu", "ankle", "uwb", "pressure", "ankle_accel", "head_direction",
       "uwb_distance", "visual_location", "neck_dev_temp"}
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)


def summarise(path: Path, nrows=None):
    try:
        df = pd.read_csv(path, nrows=nrows)
    except Exception as e:  # unreadable / non-csv
        print(f"   !! could not read: {e}")
        return
    print(f"   rows read: {len(df):,}{' (truncated)' if nrows and len(df) == nrows else ''}")
    print(f"   columns: {list(df.columns)}")
    print(df.head(3).to_string(index=False))
    num = df.select_dtypes("number")
    if not num.empty:
        print(num.describe().loc[["min", "mean", "max"]].round(3).to_string())
    print(f"   missing per column: {df.isna().sum().to_dict()}")


def main():
    if not ROOT.exists():
        sys.exit(f"{ROOT} not found - run 01_unzip_core.sh first")
    for group in ["main_data", "sub_data", "behavior_labels"]:
        gdir = ROOT / group
        if not gdir.exists():
            continue
        for mod in sorted(p for p in gdir.iterdir() if p.is_dir()):
            files = sorted(mod.rglob("*.csv"))
            subdirs = sorted({f.parent.name for f in files})
            print("=" * 100)
            print(f"{group}/{mod.name}: {len(files)} csv files; "
                  f"folders: {subdirs[:12]}{' ...' if len(subdirs) > 12 else ''}")
            if not files:
                print("   (no csv files) contents:", [p.name for p in mod.iterdir()][:10])
                continue
            print(f"   example files: {[str(f.relative_to(mod)) for f in files[:4]]}")
            big = mod.name in BIG
            print(f"-- {files[0].relative_to(ROOT)}")
            summarise(files[0], nrows=200_000 if big else None)


if __name__ == "__main__":
    main()
