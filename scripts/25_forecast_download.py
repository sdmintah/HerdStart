#!/usr/bin/env python3
"""25a - Download the weather FORECASTS that were actually issued in July 2023 (needs internet).

Why: HerdStart's "tomorrow" (cooling plan, overheating risk) used tomorrow's REAL barn heat,
i.e. perfect hindsight. A farmer only has the forecast. Open-Meteo keeps old forecasts:
  previous-runs API  temperature_2m_previous_dayN = what was forecast N days before that hour
  (best-match model, same grid point as the farm). lead 0 = the latest run for that hour.
Farm location: Champaign County, IL (40.14 N, -88.20 E) - the app's default; the MmCows files
do not give the farm's exact position.

Needs internet. Tiny download (~100 kB), stdlib + pandas only.
  python -I scripts/25_forecast_download.py
Writes results/25_forecast_raw.json (exact API response, for provenance)
       results/25_forecasts_hourly.csv  date, hour, lead_days, temp_C, rh, wind_kmh
"""
import json
import urllib.request
from pathlib import Path

import pandas as pd

RES = (Path(__file__).resolve().parents[1] / "results")
LAT, LON = 40.14, -88.20
START, END = "2023-07-20", "2023-08-05"
VARS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m"]
LEADS = [0, 1, 2]


def main():
    hourly = ",".join(v if k == 0 else f"{v}_previous_day{k}" for v in VARS for k in LEADS)
    url = ("https://previous-runs-api.open-meteo.com/v1/forecast"
           f"?latitude={LAT}&longitude={LON}&hourly={hourly}&start_date={START}&end_date={END}"
           "&timezone=America%2FChicago")
    req = urllib.request.Request(url, headers={"User-Agent": "HerdStart demo app"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.load(r)
    (RES / "25_forecast_raw.json").write_text(json.dumps(data))
    h = data["hourly"]
    t = pd.to_datetime(h["time"])
    rows = []
    for k in LEADS:
        sfx = "" if k == 0 else f"_previous_day{k}"
        rows.append(pd.DataFrame({"date": t.strftime("%Y-%m-%d"), "hour": t.hour, "lead_days": k,
                                  "temp_C": h[f"temperature_2m{sfx}"],
                                  "rh": h[f"relative_humidity_2m{sfx}"],
                                  "wind_kmh": h[f"wind_speed_10m{sfx}"]}))
    f = pd.concat(rows, ignore_index=True)
    f.to_csv(RES / "25_forecasts_hourly.csv", index=False)
    print(f"model grid point {data.get('latitude')}, {data.get('longitude')} · {len(f)} rows")
    print(f.groupby("lead_days").temp_C.agg(["count", "mean", "max"]).round(1).to_string())
    print(f"wrote {RES / '25_forecasts_hourly.csv'}")


if __name__ == "__main__":
    main()
