#!/usr/bin/env python3
"""27a - Weekly US dairy product prices (USDA AMS National Dairy Products Sales Report, NDPSR).

Why: the milk price a farmer is paid (Class III / IV) is set each month by fixed federal
formulas from these weekly wholesale prices (cheese, butter, dry whey, nonfat dry milk).
A weekly series lets HerdStart forecast next week and the month's milk price (step 27b).

Source: USDA AMS public datamart (no login, no key), report 2993 = NDPSR, 2012 -> now:
  https://mpr.datamart.ams.usda.gov/services/v1.1/reports/2993/<section>
Each weekly report repeats the last ~5 weeks (revisions); we keep the LATEST published value
for each price week. Barrels use the moisture-adjusted weighted price (what the formula uses).
Run on a machine with internet access (just downloads, a few MB):
  python -I scripts/27_market_download.py
Writes results/27_ndpsr_raw/<section>.json (exact API replies) and
       results/27_ndpsr_weekly.csv (week, product, price_usd_lb, volume_lb)
"""
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

RES = (Path(__file__).resolve().parents[1] / "results")
RAW = RES / "27_ndpsr_raw"
BASE = "https://mpr.datamart.ams.usda.gov/services/v1.1/reports/2993/"
SECTIONS = {  # product: (section, price field, sales field)
    "butter": ("Butter Prices and Sales", "Butter_Price", "Butter_Sales"),
    "cheese_block": ("40 Pound Block Cheddar Cheese Prices and Sales", "cheese_40_Price",
                     "cheese_40_Sales"),
    "cheese_barrel": ("500 Pound Barrel Cheddar Cheese Prices, Sales, and Moisture Content",
                      "cheese_500_Wtd_Price", "cheese_500_Sales"),
    "whey": ("Dry Whey Prices and Sales", "whey_Price", "whey_Sales"),
    "nfdm": ("Nonfat Dry Milk Prices and Sales", "nonfat_milk_Price", "nonfat_milk_Sales"),
}


def get(section):
    url = BASE + urllib.parse.quote(section)
    req = urllib.request.Request(url, headers={"User-Agent": "HerdStart demo app"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.load(r)


def num(s):
    return pd.to_numeric(s.astype(str).str.replace(",", ""), errors="coerce")


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    out = []
    for prod, (sec, pf, vf) in SECTIONS.items():
        try:
            d = get(sec)
        except Exception as e:
            sys.exit(f"download failed for '{sec}': {e}")
        (RAW / f"{prod}.json").write_text(json.dumps(d))
        r = pd.DataFrame(d.get("results", []))
        if r.empty or pf not in r:
            sys.exit(f"'{sec}': no '{pf}' field; fields = {list(r.columns)}")
        r = pd.DataFrame({"week": pd.to_datetime(r["Week Ending Date"], errors="coerce"),
                          "pub": pd.to_datetime(r["published_date"], errors="coerce"),
                          "price_usd_lb": num(r[pf]), "volume_lb": num(r[vf])})
        r = (r.dropna(subset=["week", "price_usd_lb"]).sort_values("pub")
             .drop_duplicates("week", keep="last"))          # latest revision of each week
        r["product"] = prod
        out.append(r[["week", "product", "price_usd_lb", "volume_lb"]])
        print(f"{prod:13s} {len(r):4d} weeks  {r.week.min():%d %b %Y} -> {r.week.max():%d %b %Y}")
    df = pd.concat(out).sort_values(["week", "product"])
    df.to_csv(RES / "27_ndpsr_weekly.csv", index=False)
    print(f"wrote {RES / '27_ndpsr_weekly.csv'} ({len(df)} rows)")


if __name__ == "__main__":
    main()
