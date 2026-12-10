"""Per-minute neck activity from the 10 Hz neck accelerometer (MmCows main_data/immu).

Activity = overall dynamic body acceleration (ODBA): for each axis, subtract a 2-second centred
rolling mean (the gravity/posture part) and sum the absolute remainders; averaged per minute.
Also stores the per-minute mean of each axis's static part, so neck posture can be explored later.

Usage:  python src/neck_activity.py C01 [C02 ...]
Writes data/processed/neck_activity/<cow>.csv.gz
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import mmcows as mc  # noqa: E402

OUT = ROOT / "data" / "processed" / "neck_activity"
AX = ["accel_x_mps2", "accel_y_mps2", "accel_z_mps2"]


def per_minute(cow: str) -> pd.DataFrame:
    tag = "T" + cow[1:]
    folder = mc.SENSOR / "main_data" / "immu" / tag
    parts = []
    for f in sorted(folder.glob(f"{tag}_*.csv")):
        d = pd.read_csv(f, usecols=["timestamp"] + AX, dtype={a: "float32" for a in AX})
        d = d.drop_duplicates("timestamp").sort_values("timestamp")
        static = d[AX].rolling(20, center=True, min_periods=10).mean()
        odba = (d[AX] - static).abs().sum(axis=1)
        m = pd.DataFrame({"minute": (d["timestamp"] // 60 * 60).astype("int64"), "odba": odba,
                          "static_x": static[AX[0]], "static_y": static[AX[1]],
                          "static_z": static[AX[2]]})
        g = m.groupby("minute")
        parts.append(pd.DataFrame({"odba_mean": g["odba"].mean(), "samples": g["odba"].size(),
                                   "static_x": g["static_x"].mean(), "static_y": g["static_y"].mean(),
                                   "static_z": g["static_z"].mean()}))
        print(f"  {f.name}: {len(d)} samples", flush=True)
    out = pd.concat(parts).groupby(level=0).mean().reset_index()  # day files may overlap at midnight
    out.insert(0, "cow", cow)
    return out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for cow in sys.argv[1:]:
        print(cow, flush=True)
        per_minute(cow).to_csv(OUT / f"{cow}.csv.gz", index=False)
