#!/usr/bin/env python3
"""25b - How good are HerdStart's "tomorrow" decisions when made from a REAL forecast?

Input  results/25_forecasts_hourly.csv (25a), results/03_minute_features.parquet (barn THI),
       results/11_weather_forecast_rule.csv (barn = outdoor THI + offset, r = 0.99),
       results/13_alert_log.csv (cow alerts; HOT = overheated, used for the risk model)
Forecast barn THI = NRC THI from forecast air temperature + humidity + the step-11 offset -
exactly how the app estimates barn heat without barn sensors.

Scores, for forecasts issued 1 day ahead (what the evening summary uses) and 2 days ahead:
 1. Barn heat per hour: mean error, bias; daily max THI error
 2. Day type (cool < 72 <= warm < 78 <= hot): forecast vs what happened
 3. Cooling plan: hours the plan says fans (THI >= 70) / soakers (>= 75) run vs the hours the
    barn really passed those lines - share of real hot hours planned (recall), share of planned
    hours that were really needed (precision), error in the first switch-on hour.
    (The barn switches fans on from the REAL barn THI anyway; the plan only drives pre-cooling
    and the morning message - so a wrong plan costs a wrong message, not missed cooling.)
 4. Overheating risk: chance a cow overheats = logistic(max barn THI), fitted on real days
    (cow-day overheated = a HOT alert in step 13's log - the app refits the same form on its own
    alert list, so its numbers differ slightly). Then: predicted overheated cows tomorrow from
    the forecast max vs from the real max, against what happened; day-level ranking.

Writes results/25_forecast_hourly_vs_actual.csv, 25_forecast_daily.csv, 25_forecast_eval.csv,
       25_forecast_barn_thi.csv (for the app: forecast barn THI by date, hour, lead),
       25_fig_forecast.png, 25_forecast_report.txt
Run: sbatch scripts/25_forecast_eval.sh  (after 25_forecast_download.py)
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression

RES = (Path(__file__).resolve().parents[1] / "results")
DAYS = pd.date_range("2023-07-22", "2023-08-03").strftime("%Y-%m-%d")   # full days
LINES = {"fans": 70.0, "soakers": 75.0}
N_SENS = 10
REPORT = []


def log(*p):
    s = " ".join(str(x) for x in p)
    print(s, flush=True)
    REPORT.append(s)


def nrc_thi(temp_c, rh):
    tf = temp_c * 1.8 + 32
    return tf - (0.55 - 0.0055 * rh) * (tf - 58)


def main():
    fc = pd.read_csv(RES / "25_forecasts_hourly.csv")
    off = float(pd.read_csv(RES / "11_weather_forecast_rule.csv").set_index("item")
                .value["mean barn - outdoor THI (hourly)"])
    fc["thi_fc"] = nrc_thi(fc.temp_C, fc.rh) + off
    fc[["date", "hour", "lead_days", "thi_fc"]].round(2).to_csv(RES / "25_forecast_barn_thi.csv",
                                                                 index=False)
    mf = pd.read_parquet(RES / "03_minute_features.parquet", columns=["date", "hour", "THI"])
    act = mf.groupby(["date", "hour"]).THI.mean().rename("thi_real").reset_index()
    act["date"] = act.date.astype(str).str[:10]
    x = fc.merge(act, on=["date", "hour"], how="inner")
    x = x[x.date.isin(DAYS)]
    x.round(2).to_csv(RES / "25_forecast_hourly_vs_actual.csv", index=False)
    log(f"barn offset {off:+.2f} THI · {x.date.nunique()} full days · leads {sorted(x.lead_days.unique())}")

    # ---- 1. hourly + daily max
    log("\n1. Barn heat from the forecast vs the real barn")
    rows = []
    for k, g in x.groupby("lead_days"):
        e = g.thi_fc - g.thi_real
        dmax = g.groupby("date").agg(fc=("thi_fc", "max"), real=("thi_real", "max"))
        rows.append(dict(lead_days=k, hourly_MAE=e.abs().mean(), hourly_bias=e.mean(),
                         r=stats.pearsonr(g.thi_fc, g.thi_real)[0],
                         daily_max_MAE=(dmax.fc - dmax.real).abs().mean(),
                         daily_max_bias=(dmax.fc - dmax.real).mean()))
    E = pd.DataFrame(rows)
    log(E.round(2).to_string(index=False))
    log("lead 0 = latest run (≈ same-day nowcast); lead 1 = issued the day before (what the "
        "evening summary would show); lead 2 = two days before")

    # ---- 2. day type
    def kind(v):
        return np.where(v >= 78, "hot", np.where(v >= 72, "warm", "cool"))
    daily = (x.groupby(["lead_days", "date"]).agg(fc_max=("thi_fc", "max"), real_max=("thi_real", "max"))
             .reset_index())
    daily["fc_kind"], daily["real_kind"] = kind(daily.fc_max), kind(daily.real_max)
    log("\n2. Day type called right (cool < 72 ≤ warm < 78 ≤ hot)")
    for k, g in daily.groupby("lead_days"):
        log(f"  lead {k}: {(g.fc_kind == g.real_kind).mean():.0%} of {len(g)} days · "
            + pd.crosstab(g.real_kind, g.fc_kind).to_string().replace("\n", " | "))

    # ---- 3. cooling plan
    log("\n3. Cooling plan from the forecast vs the hours the barn really needed cooling")
    cool = []
    for k, g in x.groupby("lead_days"):
        for name, line in LINES.items():
            plan, need = g.thi_fc >= line, g.thi_real >= line
            first_err = []
            for d, gd in g.groupby("date"):
                p_on = gd.hour[gd.thi_fc >= line]
                r_on = gd.hour[gd.thi_real >= line]
                if len(p_on) and len(r_on):
                    first_err.append(int(p_on.min()) - int(r_on.min()))
            cool.append(dict(lead_days=k, equipment=name, line=line,
                             real_hours=int(need.sum()), planned_hours=int(plan.sum()),
                             recall=(plan & need).sum() / max(need.sum(), 1),
                             precision=(plan & need).sum() / max(plan.sum(), 1),
                             first_on_err_h_median=float(np.median(first_err)) if first_err else np.nan))
    C = pd.DataFrame(cool)
    log(C.round(2).to_string(index=False))
    log("first_on_err > 0 = plan says later than really needed (fans still start on time from "
        "the live barn reading; only the pre-cooling / message is late)")

    # ---- 4. overheating risk
    log("\n4. Overheating risk tomorrow: forecast max vs real max")
    al = pd.read_csv(RES / "13_alert_log.csv")
    hot = al[al.code == "HOT"][["cow", "date"]].drop_duplicates()
    n_hot = hot.groupby("date").size().reindex(DAYS, fill_value=0)
    real_max = daily[daily.lead_days == 0].set_index("date").real_max.reindex(DAYS)
    cows = [f"C{i:02d}" for i in range(1, N_SENS + 1)]
    cd = pd.DataFrame([(c, d) for c in cows for d in DAYS], columns=["cow", "date"])
    cd["y"] = [int(((hot.cow == c) & (hot.date == d)).any()) for c, d in zip(cd.cow, cd.date)]
    cd["x"] = cd.date.map(real_max)
    risk = []
    if 0 < cd.y.sum() < len(cd):
        m = LogisticRegression().fit(cd[["x"]], cd.y)
        log(f"risk model (real max THI): logit = {m.intercept_[0]:.2f} + {m.coef_[0][0]:.3f} x THImax · "
            f"{int(cd.y.sum())} overheated cow-days of {len(cd)}")
        for k in sorted(daily.lead_days.unique()):
            fmax = daily[daily.lead_days == k].set_index("date").fc_max.reindex(DAYS)
            p_fc = m.predict_proba(fmax.to_frame("x"))[:, 1] * N_SENS
            p_re = m.predict_proba(real_max.to_frame("x"))[:, 1] * N_SENS
            ok = ~np.isnan(p_fc)
            rho_fc = stats.spearmanr(p_fc[ok], n_hot.values[ok])[0]
            rho_re = stats.spearmanr(p_re[ok], n_hot.values[ok])[0]
            risk.append(dict(lead_days=k, cows_MAE_from_forecast=np.mean(np.abs(p_fc[ok] - n_hot.values[ok])),
                             cows_MAE_from_real=np.mean(np.abs(p_re[ok] - n_hot.values[ok])),
                             rank_rho_forecast=rho_fc, rank_rho_real=rho_re))
        log(pd.DataFrame(risk).round(2).to_string(index=False))
        log("cows_MAE = error in 'how many of 10 cows overheat tomorrow'; rank_rho = does the "
            "risk put the worst days first (1 = perfect order)")
    else:
        log("no HOT alerts in step 13's log - risk part skipped")

    out = E.assign(part="barn heat").merge(C, on="lead_days", how="outer")
    out.round(3).to_csv(RES / "25_forecast_eval.csv", index=False)
    daily.round(2).to_csv(RES / "25_forecast_daily.csv", index=False)

    # ---- figure: real barn THI vs 1- and 2-day forecasts
    fig, ax = plt.subplots(figsize=(11, 3.6))
    g0 = x[x.lead_days == 0].sort_values(["date", "hour"])
    tt = pd.to_datetime(g0.date) + pd.to_timedelta(g0.hour, unit="h")
    ax.plot(tt, g0.thi_real, color="#0b0b0b", lw=1.6, label="real barn THI")
    for k, col in [(1, "#eb6834"), (2, "#2a78d6")]:
        g = x[x.lead_days == k].sort_values(["date", "hour"])
        ax.plot(pd.to_datetime(g.date) + pd.to_timedelta(g.hour, unit="h"), g.thi_fc, color=col,
                lw=1.1, label=f"forecast {k} day{'s' if k > 1 else ''} ahead")
    for line, lab in [(70, "fans"), (75, "soakers")]:
        ax.axhline(line, color="#898781", lw=0.7, ls="--")
        ax.text(tt.iloc[0], line + 0.3, lab, color="#52514e", fontsize=8)
    ax.set_ylabel("barn THI")
    ax.set_title("Barn heat: what the forecast said vs what happened (22 Jul – 3 Aug 2023)",
                 loc="left", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=False, ncol=3, fontsize=8.5, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RES / "25_fig_forecast.png", dpi=160)
    (RES / "25_forecast_report.txt").write_text("\n".join(REPORT) + "\n")
    print(f"\nreport: {RES / '25_forecast_report.txt'}")


if __name__ == "__main__":
    main()
