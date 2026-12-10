"""BarnPulse · Morning Herd Check v2 — Zero-Collar 14-Day Welfare Distillation & Decision Dashboard."""
from __future__ import annotations

import html
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from charts import (  # noqa: E402
    build_ablation_progression_chart,
    build_barn_floorplan_figure,
    build_benchmark_comparison_chart,
    build_camera_rumination_hourly_figure,
    build_camera_vs_wearable_chart,
    build_circadian_counterfactual_figure,
    build_cow_milk_trajectory_figure,
    build_forecast_48h_herd_figure,
    build_microclimate_outlook_figure,
    build_mobility_profile_chart,
    build_pathway_breakdown_figure,
    build_roi_pareto_chart,
    build_smoke_heat_attribution_figure,
    build_teacher_student_14d_figure,
    build_teacher_student_hourly_figure,
    build_uncollared_vision_hourly_figure,
)
from i18n import STRINGS, t  # noqa: E402
from ui_theme import badge, inject_theme_css, render_cow_card_html  # noqa: E402

APP_DATA_DIR = Path(os.environ.get("BARNPULSE_APP_DATA", str(Path(__file__).resolve().parents[1] / "work/app_data")))
PROCESSED_DIR = Path(os.environ.get("BARNPULSE_PROCESSED", str(Path(__file__).resolve().parents[1] / "work/processed")))

ALL_COWS = [f"C{i:02d}" for i in range(1, 17)]
WEARABLE_COWS = {f"C{i:02d}" for i in range(1, 11)}
ZERO_COLLAR_14D_KITS = {"welfare_camera_milk_14d", "welfare_camera_14d"}
KIT_OPTIONS = [
    "welfare_camera_milk_14d",
    "welfare_camera_14d",
    "milk_thi_ankle",
    "milk_thi",
    "full_rig",
    "camera_only_0725",
]
CHANNEL_OPTIONS = [
    ("cbt_c", "ch_cbt"),
    ("imu_rumination_min", "ch_rumination"),
    ("lying_min", "ch_lying"),
    ("stall_standing_min", "ch_stall_stand"),
    ("feed_headdown_min", "ch_feed_hd"),
    ("trough_visits", "ch_trough"),
    ("move_m", "ch_move"),
    ("neck_activity", "ch_neck"),
]
WELFARE_HEAD_OPTIONS = [
    ("composite_welfare", "whead_composite_welfare"),
    ("lameness", "whead_lameness"),
    ("activity_surge", "whead_activity_surge"),
    ("heat_strain", "whead_heat_strain"),
    ("rumination_drop", "whead_rumination_drop"),
    ("lethargy_milk", "whead_lethargy_milk"),
    ("rumination_min", "whead_rumination_min"),
]


@st.cache_data(show_spinner=False)
def load_core_tables() -> dict:
    """Load precomputed lightweight app_data tables once per session."""
    triage = pd.read_csv(APP_DATA_DIR / "triage_daily.csv")
    herd = pd.read_csv(APP_DATA_DIR / "herd_daily_panel.csv")
    cf = pd.read_csv(APP_DATA_DIR / "counterfactual_hourly.csv.gz")
    roi = pd.read_csv(APP_DATA_DIR / "sensor_roi_curves.csv")
    retro = pd.read_csv(APP_DATA_DIR / "retrospective_validation.csv")
    weather = pd.read_csv(APP_DATA_DIR / "weather_hourly_archive_and_forecast.csv")
    v16 = pd.read_csv(APP_DATA_DIR / "vision_16cows_0725.csv")
    vpos = pd.read_csv(APP_DATA_DIR / "vision_positions_0725.csv")
    vbench = pd.read_csv(APP_DATA_DIR / "vision_vs_wearable_benchmark.csv")
    cam_bio = pd.read_csv(APP_DATA_DIR / "camera_lameness_rumination_0725.csv")
    cam_rum_hr = pd.read_csv(APP_DATA_DIR / "camera_rumination_hourly_0725.csv")
    cam_proj3d = pd.read_csv(APP_DATA_DIR / "camera_proj3d_positions_0725.csv")
    wsd = pd.read_csv(APP_DATA_DIR / "welfare_student_daily.csv")
    wsh = pd.read_csv(APP_DATA_DIR / "welfare_student_hourly.csv.gz")
    wf48 = pd.read_csv(APP_DATA_DIR / "welfare_forecast_48h_herd.csv")
    exo_daily = pd.read_csv(APP_DATA_DIR / "exogenous_env_daily.csv")

    with open(APP_DATA_DIR / "benchmark_results.json", "r", encoding="utf-8") as f:
        bench_json = json.load(f)
    with open(APP_DATA_DIR / "external_weather_econ.json", "r", encoding="utf-8") as f:
        econ_json = json.load(f)
    with open(APP_DATA_DIR / "visual_proof_manifest.json", "r", encoding="utf-8") as f:
        proof_manifest = json.load(f)
    with open(APP_DATA_DIR / "camera_lameness_rumination_summary.json", "r", encoding="utf-8") as f:
        cam_summary = json.load(f)
    with open(APP_DATA_DIR / "welfare_distillation_summary.json", "r", encoding="utf-8") as f:
        wds_json = json.load(f)
    exo_fc_path = APP_DATA_DIR / "exogenous_forecast_48h.json"
    exo_fc_json = json.loads(exo_fc_path.read_text(encoding="utf-8")) if exo_fc_path.exists() else {}

    uwb_pos_path = PROCESSED_DIR / "barn_positions.csv"
    if uwb_pos_path.exists():
        uwb_pos = pd.read_csv(
            uwb_pos_path,
            usecols=[
                "cow",
                "date",
                "regime",
                "x_center_m",
                "y_center_m",
                "minutes",
                "lying_minutes",
                "standing_minutes",
            ],
        )
    else:
        uwb_pos = pd.DataFrame(
            columns=["cow", "date", "regime", "x_center_m", "y_center_m", "minutes", "lying_minutes", "standing_minutes"]
        )

    return {
        "triage": triage,
        "herd": herd,
        "cf": cf,
        "roi": roi,
        "retro": retro,
        "weather": weather,
        "v16": v16,
        "vpos": vpos,
        "vbench": vbench,
        "cam_bio": cam_bio,
        "cam_rum_hr": cam_rum_hr,
        "cam_proj3d": cam_proj3d,
        "wsd": wsd,
        "wsh": wsh,
        "wf48": wf48,
        "exo_daily": exo_daily,
        "bench_json": bench_json,
        "econ_json": econ_json,
        "proof_manifest": proof_manifest,
        "cam_summary": cam_summary,
        "wds_json": wds_json,
        "exo_fc_json": exo_fc_json,
        "uwb_pos": uwb_pos,
    }


def _set_scenario(date_str: str, kit_id: str | None = None, cow: str | None = None) -> None:
    st.session_state["selected_date"] = date_str
    if kit_id is not None:
        st.session_state["selected_kit"] = kit_id
    if cow is not None:
        st.session_state["selected_cow"] = cow


def _set_welfare_case(cow: str, date_str: str, head_key: str) -> None:
    st.session_state["selected_cow"] = cow
    st.session_state["selected_date"] = date_str
    st.session_state["welfare_head"] = head_key


def _jump_to_twin(cow: str) -> None:
    st.session_state["selected_cow"] = cow
    st.session_state["active_tab"] = "tab_twin"


def _resolve_active_date(selected_date: str, kit_id: str, lang: str) -> tuple[str, str | None]:
    """Resolve active date across 15-day Zero-Collar kits, 13-day wearable kits, and Jul 25 snapshot."""
    if kit_id in ZERO_COLLAR_14D_KITS:
        return selected_date, None
    if kit_id == "camera_only_0725":
        note = t(lang, "kit_blindspot_cam") if selected_date != "2023-07-25" else None
        return "2023-07-25", note
    if selected_date < "2023-07-22":
        return "2023-07-22", t(lang, "boundary_date_note", sel=selected_date, act="2023-07-22")
    if selected_date > "2023-08-03":
        return "2023-08-03", t(lang, "boundary_date_note", sel=selected_date, act="2023-08-03")
    return selected_date, None


def _kit_label(lang: str, kit_id: str) -> str:
    mapping = {
        "welfare_camera_milk_14d": t(lang, "kit_welfare_milk"),
        "welfare_camera_14d": t(lang, "kit_welfare_cam"),
        "full_rig": t(lang, "kit_full"),
        "milk_thi_ankle": t(lang, "kit_budget"),
        "milk_thi": t(lang, "kit_parlor"),
        "camera_only_0725": t(lang, "kit_cam"),
    }
    return mapping.get(kit_id, kit_id)


def _kit_blindspot(lang: str, kit_id: str) -> str:
    mapping = {
        "welfare_camera_milk_14d": t(lang, "kit_blindspot_welfare_milk"),
        "welfare_camera_14d": t(lang, "kit_blindspot_welfare_cam"),
        "full_rig": t(lang, "kit_blindspot_full"),
        "milk_thi_ankle": t(lang, "kit_blindspot_budget"),
        "milk_thi": t(lang, "kit_blindspot_parlor"),
        "camera_only_0725": t(lang, "kit_blindspot_cam"),
    }
    return mapping.get(kit_id, "")


def _conf_badge(lang: str, conf: str) -> tuple[str, str]:
    c = str(conf).lower()
    if c == "high":
        return t(lang, "conf_high"), "ok"
    if c == "medium":
        return t(lang, "conf_med"), "med"
    return t(lang, "conf_low"), "low"


def _lifecycle_pills(lang: str, row: pd.Series) -> list[tuple[str, str]]:
    pills: list[tuple[str, str]] = []
    if pd.notna(row.get("dim")):
        pills.append((t(lang, "dim_pill", dim=int(row["dim"])), "neutral"))
    repro = str(row.get("repro_status", "Open"))
    repro_lbl = t(lang, f"repro_{repro}") if f"repro_{repro}" in STRINGS[lang] else repro
    repro_kind = "dnb" if repro == "DNB" else ("ok" if repro == "Pregnant" else "neutral")
    pills.append((repro_lbl, repro_kind))
    g_code = str(row.get("guardrail_code", ""))
    if "DNB_HOOF_SAFETY" in g_code:
        pills.append((t(lang, "dnb_badge"), "dnb"))
    if "PREGNANT_NO_ESTRUS" in g_code:
        pills.append((t(lang, "pregnant_no_estrus_badge"), "ok"))
    if "LOCKUP_EVENT" in g_code or (pd.notna(row.get("lockup_event_today")) and str(row.get("lockup_event_today")).strip()):
        pills.append((t(lang, "lockup_badge"), "med"))
    return pills


def _missing_badge(lang: str, row: pd.Series, kit_id: str | None = None) -> str | None:
    if kit_id in ZERO_COLLAR_14D_KITS:
        return t(lang, "zero_collar_badge")
    cow = str(row["cow"])
    ms = str(row.get("missing_sensors", "none"))
    if cow not in WEARABLE_COWS:
        return t(lang, "missing_wearable_badge")
    if ms and ms != "none" and "warmup" in ms.lower():
        return t(lang, "late_start_badge")
    return None


def _interpolate_roi(roi_df: pd.DataFrame, herd_size: int) -> pd.DataFrame:
    """Interpolate sensor ROI metrics smoothly across all 9 kits at any herd size (50..1,500)."""
    rows = []
    for kit_id, grp in roi_df.groupby("kit_id", sort=False):
        g = grp.sort_values("herd_size")
        hs = g["herd_size"].to_numpy(dtype=float)
        row = {
            "kit_id": kit_id,
            "kit_label_en": g["kit_label_en"].iloc[0],
            "kit_label_es": g["kit_label_es"].iloc[0],
            "herd_size": herd_size,
            "weighted_syndrome_recall": float(g["weighted_syndrome_recall"].iloc[0]),
            "recall_milk_drop": float(g["recall_milk_drop"].iloc[0]),
            "recall_lameness_stall": float(g["recall_lameness_stall"].iloc[0]),
            "recall_social": float(g["recall_social"].iloc[0]),
            "jul25_camera_macro_f1": g["jul25_camera_macro_f1"].iloc[0],
            "is_best_net_value": bool(g["is_best_net_value"].iloc[0]),
        }
        for col in [
            "capex_per_cow_usd",
            "annualized_per_cow_yr_usd",
            "gross_benefit_per_cow_yr_usd",
            "net_benefit_per_cow_yr_usd",
            "roi_pct",
            "payback_months",
        ]:
            row[col] = float(np.interp(herd_size, hs, g[col].to_numpy(dtype=float)))
        row["total_capex_usd"] = round(row["capex_per_cow_usd"] * herd_size, 0)
        row["annualized_total_usd"] = round(row["annualized_per_cow_yr_usd"] * herd_size, 0)
        row["total_net_value_yr_usd"] = round(row["net_benefit_per_cow_yr_usd"] * herd_size, 0)
        row["best_case_only"] = kit_id == "camera_only_0725"
        if row["best_case_only"]:
            row["kit_label_en"] = "Cameras + 3D Snapshot (Jul 25 Only)"
            row["kit_label_es"] = "Cámaras + 3D (Solo Captura 25 Jul)"
            row["is_best_net_value"] = False
            for col in ["gross_benefit_per_cow_yr_usd", "net_benefit_per_cow_yr_usd", "roi_pct", "payback_months", "total_net_value_yr_usd"]:
                row[col] = float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def _render_card(lang: str, row: pd.Series, rank_display: int, card_prefix: str, kit_id: str) -> None:
    cow = str(row["cow"])
    score = float(row["attention_prob"])
    conf_lbl, conf_kind = _conf_badge(lang, row["confidence"])
    pills = _lifecycle_pills(lang, row)
    miss = _missing_badge(lang, row, kit_id)
    why = str(row[f"why_{lang}"])
    action = str(row[f"action_{lang}"])
    guardrail = None
    if bool(row.get("guardrail_triggered")) and pd.notna(row.get("guardrail_en")) and str(row.get("guardrail_en")).strip():
        guardrail = str(row[f"guardrail_{lang}"])

    labor = float(row.get("labor_min", 0.0))
    est_lbl = f"{labor:.1f} min" if labor > 0 else None

    smoke_v = row.get("smoke_attribution_pct", np.nan)
    wx_lbl = t(lang, "weather_share")
    if pd.notna(smoke_v) and float(smoke_v) >= 5.0:
        wx_lbl = (
            f"Heat+Smoke ({float(smoke_v):.0f}% Smoke)"
            if lang == "en"
            else f"Calor+Humo ({float(smoke_v):.0f}% Humo)"
        )

    st.markdown(
        render_cow_card_html(
            rank=rank_display,
            cow=cow,
            score=score,
            confidence_label=conf_lbl,
            confidence_kind=conf_kind,
            weather_pct=float(row["herd_weather_share_pct"]),
            cow_pct=float(row["individual_cow_share_pct"]),
            lifecycle_pills=pills,
            why_text=why,
            action_text=action,
            guardrail_text=guardrail,
            missing_note=miss,
            est_min_label=est_lbl,
            weather_label=wx_lbl,
            cow_label=t(lang, "cow_share"),
            score_label=t(lang, "score_label"),
        ),
        unsafe_allow_html=True,
    )
    st.button(
        t(lang, "inspect_cow_btn", cow=cow),
        key=f"{card_prefix}_inspect_{cow}",
        on_click=_jump_to_twin,
        args=(cow,),
        width="stretch",
    )


def render_tab_action_board(data: dict, lang: str, selected_date: str, kit_id: str, time_budget: int) -> None:
    triage = data["triage"]
    herd = data["herd"]
    weather = data["weather"]
    exo_daily = data["exo_daily"]
    wds = data["wds_json"]
    wf48 = data["wf48"]

    active_date, clamp_note = _resolve_active_date(selected_date, kit_id, lang)
    if clamp_note:
        st.info(clamp_note)

    st.markdown(t(lang, "pipeline_strip"))

    day_df = triage[(triage["date"] == active_date) & (triage["kit"] == kit_id)].sort_values("priority_rank").copy()

    # Slice optimal queue strictly within Morning Time Budget
    actionable = day_df[day_df["route_action"].isin(["PARLOR_CHECK", "PEN_WALK"])].copy()
    routed_idx, overflow_idx = [], []
    used_min = 0.0
    for idx, r in actionable.iterrows():
        l_min = float(r["labor_min"])
        if used_min + l_min <= float(time_budget) + 1e-9:
            routed_idx.append(idx)
            used_min += l_min
        else:
            overflow_idx.append(idx)

    routed_df = actionable.loc[routed_idx] if routed_idx else actionable.iloc[0:0]
    parlor_df = routed_df[routed_df["route_action"] == "PARLOR_CHECK"]
    pen_df = routed_df[routed_df["route_action"] == "PEN_WALK"]
    lower_df = pd.concat(
        [
            actionable.loc[overflow_idx] if overflow_idx else actionable.iloc[0:0],
            day_df[~day_df["route_action"].isin(["PARLOR_CHECK", "PEN_WALK"])],
        ],
        ignore_index=True,
    )

    # Microclimate, Wildfire Smoke (PM2.5 / AQI) & Live 48h Herd Vulnerability Banner
    st.subheader(t(lang, "microclimate_title"))
    live_mode = st.toggle(
        t(lang, "live_forecast_toggle"),
        value=False,
        key="live_forecast_toggle",
        help=t(lang, "live_forecast_note"),
    )

    exo_sub = exo_daily[exo_daily["date"] == active_date]
    exo_row = exo_sub.iloc[0] if not exo_sub.empty else exo_daily.iloc[-1]
    sh_map = {r["date"]: r for r in wds.get("smoke_vs_heat_daily_attribution", [])}
    sh_row = sh_map.get(active_date, {})

    herd_sub = herd[herd["date"] == active_date]
    if not herd_sub.empty:
        herd_row = herd_sub.iloc[0]
        in_thi_max = float(herd_row["thi_max"])
        cool_level = str(herd_row["cooling_action_level"])
        cool_text = str(herd_row[f"cooling_decision_{lang}"])
        cbt_rec = herd_row["herd_night_cbt_recovery_c"]
    else:
        in_thi_max = float(exo_row["indoor_thi_est_max"])
        cool_level = "ELEVATED_NIGHT_COOLING" if in_thi_max >= 75.0 else "NORMAL_THERMAL"
        cool_text = (
            f"Boundary Day Exogenous Thermal Guidance (Est. indoor THI max {in_thi_max:.1f}): maintain cross-ventilation fans & cool-hour 05:30 AM feed push."
            if lang == "en"
            else f"Guía Térmica Exógena (THI interior est. máx {in_thi_max:.1f}): sostener ventilación cruzada y arrime de alimento a las 05:30 AM."
        )
        cbt_rec = np.nan

    out_thi_max = float(exo_row["outdoor_thi_max"])
    pm25_max = float(exo_row["pm2_5_max"])
    aqi_max = int(round(float(exo_row["us_aqi_max"])))
    smoke_pct = float(sh_row.get("smoke_attribution_pct_mean", 0.0))
    heat_pct = float(sh_row.get("heat_attribution_pct_mean", 50.0))
    cow_pct = float(sh_row.get("individual_cow_share_pct_mean", 50.0))
    rum_mean = float(sh_row.get("student_rumination_min_mean", 344.0))

    fc_sum = wds.get("forecast_48h_summary", {})
    tier_cnts = fc_sum.get("risk_tier_counts", {})
    mod_cnt = int(tier_cnts.get("MODERATE", 0))
    low_cnt = int(tier_cnts.get("LOW", 0))
    aqi_rng = fc_sum.get("us_aqi_range", [18, 40])

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric(
        t(lang, "metric_thi_peak"),
        f"{in_thi_max:.1f} in / {out_thi_max:.1f} out",
    )
    c2.metric(
        t(lang, "metric_smoke_aqi"),
        f"{pm25_max:.1f} µg/m³ · AQI {aqi_max}",
        "Smoke >=35" if pm25_max >= 35.0 else "Clean Air",
        delta_color="off",
    )
    c3.metric(
        t(lang, "metric_smoke_heat_attr"),
        f"{smoke_pct:.0f}% / {heat_pct:.0f}% / {cow_pct:.0f}%",
    )
    if kit_id in ZERO_COLLAR_14D_KITS or pd.isna(cbt_rec):
        c4.metric(
            "14d Cam Rumination" if lang == "en" else "Rumia Cám 14d",
            f"{rum_mean:.0f} min/d",
        )
    else:
        c4.metric(t(lang, "metric_cbt_rec"), f"{float(cbt_rec):+.2f} °C")
    c5.metric(
        t(lang, "metric_fc48_risk"),
        f"{mod_cnt} Mod / {low_cnt} Low",
        f"48h AQI {aqi_rng[0]}–{aqi_rng[1]}",
        delta_color="off",
    )
    c6.metric(t(lang, "metric_time_used"), f"{used_min:.1f} / {time_budget} min")

    if pm25_max >= 35.0 or aqi_max >= 101:
        st.warning(
            f"**{t(lang, 'smoke_banner_label')}:** "
            + t(lang, "smoke_banner_text", pm25=pm25_max, aqi=aqi_max, smoke_pct=smoke_pct, heat_pct=heat_pct)
        )

    cool_cls = "cool-ok" if cool_level == "NORMAL_THERMAL" else ""
    st.markdown(
        f'<div class="bp-cooling-banner {cool_cls}">'
        f'<strong>{html.escape(t(lang, "cooling_decision_label"))}:</strong> {html.escape(cool_text)}'
        f"</div>",
        unsafe_allow_html=True,
    )

    with st.expander(t(lang, "smoke_forecast_expander"), expanded=(pm25_max >= 35.0)):
        sx1, sx2 = st.columns(2)
        with sx1:
            st.plotly_chart(
                build_smoke_heat_attribution_figure(wds.get("smoke_vs_heat_daily_attribution", []), active_date, lang),
                width="stretch",
            )
        with sx2:
            st.plotly_chart(build_forecast_48h_herd_figure(wf48, lang), width="stretch")

        st.markdown(f"**{t(lang, 'fc48_table_title')}**")
        if not wf48.empty:
            rec_col = f"recommended_check_{lang}"
            fc_agg = (
                wf48.groupby(["cow", "has_wearables", "repro_status"], as_index=False)
                .agg(
                    mean_risk=("forecast_composite_risk_score", "mean"),
                    max_risk=("forecast_composite_risk_score", "max"),
                    mod_hrs=("forecast_risk_tier", lambda s: int((s == "MODERATE").sum())),
                    check=(rec_col, "first"),
                )
                .sort_values("max_risk", ascending=False)
                .head(6)
            )
            fc_agg["has_wearables"] = fc_agg["has_wearables"].map(
                lambda v: ("Collared" if lang == "en" else "Con sensor") if int(v) == 1 else ("Tag-Free" if lang == "en" else "Sin collar")
            )
            fc_agg["mean_risk"] = fc_agg["mean_risk"].round(1)
            fc_agg["max_risk"] = fc_agg["max_risk"].round(1)
            fc_agg.columns = (
                ["Cow", "Cohort", "Repro", "48h Mean Risk", "48h Peak Risk", "Moderate Hrs", "Non-Diagnostic Check Guidance"]
                if lang == "en"
                else ["Vaca", "Cohorte", "Estado", "Riesgo Medio 48h", "Riesgo Pico 48h", "Hrs Moderadas", "Guía de Revisión No Diagnóstica"]
            )
            st.dataframe(fc_agg, hide_index=True, width="stretch")

        fig_wx = build_microclimate_outlook_figure(weather, active_date if active_date <= "2023-08-03" else "2023-08-03", live_mode, lang)
        st.plotly_chart(fig_wx, width="stretch")

    if overflow_idx:
        st.warning(t(lang, "budget_cut_note", n=len(overflow_idx), budget=time_budget))

    # Routed Queue Split into 2 Crisp Columns
    col_p, col_w = st.columns(2)
    with col_p:
        st.markdown(f"### {t(lang, 'parlor_col')}")
        if parlor_df.empty:
            st.info(t(lang, "empty_queue"))
        else:
            for _, row in parlor_df.iterrows():
                _render_card(lang, row, int(row["priority_rank"]), "parlor", kit_id)

    with col_w:
        st.markdown(f"### {t(lang, 'pen_col')}")
        if pen_df.empty:
            st.info(t(lang, "empty_queue"))
        else:
            for _, row in pen_df.iterrows():
                _render_card(lang, row, int(row["priority_rank"]), "pen", kit_id)

    with st.expander(t(lang, "lower_prio_expander", n=len(lower_df)), expanded=False):
        show_cols = ["priority_rank", "cow", "attention_prob", "route_action", "confidence", f"why_{lang}", f"action_{lang}"]
        tbl = lower_df[show_cols].copy()
        tbl["route_action"] = tbl["route_action"].map(lambda r: t(lang, f"route_{r}"))
        tbl.columns = [
            "#",
            t(lang, "col_cow"),
            t(lang, "col_score"),
            t(lang, "col_route"),
            t(lang, "col_conf"),
            t(lang, "col_why"),
            t(lang, "col_action"),
        ]
        st.dataframe(tbl, hide_index=True, width="stretch")


def render_tab_welfare_distillation(data: dict, lang: str, selected_date: str) -> None:
    """Dedicated Executive Tab: 14-Day Zero-Collar 'Barn-Basket' Welfare Camera Distillation."""
    st.subheader(t(lang, "welfare_tab_title"))
    st.caption(t(lang, "welfare_tab_intro"))

    wsd = data["wsd"]
    wsh = data["wsh"]
    wds = data["wds_json"]

    # Quick Case Jumps
    st.markdown(f"**{t(lang, 'welfare_case_jumps')}**")
    jb1, jb2, jb3, jb4 = st.columns(4)
    jb1.button(t(lang, "wcase_c08"), key="wc_c08", on_click=_set_welfare_case, args=("C08", "2023-08-03", "rumination_drop"), width="stretch")
    jb2.button(t(lang, "wcase_c09"), key="wc_c09", on_click=_set_welfare_case, args=("C09", "2023-07-29", "activity_surge"), width="stretch")
    jb3.button(t(lang, "wcase_c12"), key="wc_c12", on_click=_set_welfare_case, args=("C12", "2023-08-01", "lameness"), width="stretch")
    jb4.button(t(lang, "wcase_c16"), key="wc_c16", on_click=_set_welfare_case, args=("C16", "2023-07-29", "lethargy_milk"), width="stretch")

    c_sel1, c_sel2, c_sel3 = st.columns([1.0, 1.35, 1.15])
    with c_sel1:
        cow = st.selectbox(t(lang, "select_cow"), ALL_COWS, key="selected_cow")
    with c_sel2:
        head_key = st.selectbox(
            t(lang, "welfare_head_label"),
            options=[h[0] for h in WELFARE_HEAD_OPTIONS],
            format_func=lambda k: t(lang, dict(WELFARE_HEAD_OPTIONS)[k]),
            key="welfare_head",
        )
    with c_sel3:
        res_mode = st.radio(
            t(lang, "welfare_res_label"),
            options=["daily", "hourly"],
            format_func=lambda r: t(lang, "res_daily" if r == "daily" else "res_hourly"),
            horizontal=True,
            key="welfare_res",
        )

    if res_mode == "daily":
        st.plotly_chart(build_teacher_student_14d_figure(wsd, cow, head_key, selected_date, lang), width="stretch")
    else:
        st.plotly_chart(build_teacher_student_hourly_figure(wsh, cow, head_key, selected_date, lang), width="stretch")

    # Barn-Basket Routine-Shift Indicators & Lifecycle Safety Gate for (cow, selected_date)
    st.markdown(f"#### {t(lang, 'barn_basket_strip_title')} ({cow} · {selected_date})")
    w_row_df = wsd[(wsd["cow"] == cow) & (wsd["date"] == selected_date)]
    if w_row_df.empty:
        w_row_df = wsd[wsd["cow"] == cow].tail(1)
    wr = w_row_df.iloc[0]

    def _fval(col: str, fmt: str = ".2f", suffix: str = "") -> str:
        v = wr.get(col, np.nan)
        return f"{float(v):{fmt}}{suffix}" if pd.notna(v) else "Warmup"

    b1, b2, b3, b4 = st.columns(4)
    b1.metric(
        t(lang, "bb_entropy"),
        _fval("cam_markov_entropy", ".2f", " bits"),
        f"3d Δ {_fval('cam_markov_entropy_delta_3d', '+.2f')}",
        delta_color="off",
    )
    b2.metric(
        t(lang, "bb_slot_shift"),
        _fval("cam_slot_shift_m", ".2f", " m"),
    )
    b3.metric(
        t(lang, "bb_frag"),
        _fval("cam_bout_fragmentation_idx", ".3f"),
    )
    b4.metric(
        t(lang, "bb_cam_qual"),
        f"{float(wr.get('cam_obs_cov', 0))*100:.0f}% / {float(wr.get('cam_id_conf_mean', 0)):.2f}",
    )

    b5, b6, b7, b8 = st.columns(4)
    b5.metric(
        t(lang, "bb_trend3d"),
        _fval("student_composite_welfare_score_trend_3d", "+.1f", " pts"),
    )
    b6.metric(
        t(lang, "bb_streak"),
        f"{int(wr.get('alert_streak_days', 0))} d",
    )
    repro_tag = str(wr.get("repro_status", "Open"))
    b7.metric(
        t(lang, "bb_safe_estrus"),
        f"{float(wr.get('student_safe_estrus_score', 0)):.1f} / 100",
        f"Repro: {repro_tag}",
        delta_color="off",
    )
    b8.metric(
        t(lang, "bb_dnb_restless"),
        f"{float(wr.get('student_dnb_restless_score', 0)):.1f} / 100",
        "DNB_HOOF_SAFETY" if int(wr.get("dnb_flag", 0)) == 1 else "Normal Gate",
        delta_color="off",
    )

    # Triple-Proof Validation Scorecard & 4-Block Ablation
    st.markdown("---")
    st.markdown(f"#### {t(lang, 'triple_proof_title')}")
    st.markdown(f"**{t(lang, 'proof1_title')}**")
    p1_l, p1_r = st.columns([1.25, 1.0])
    with p1_l:
        st.plotly_chart(build_ablation_progression_chart(wds, lang), width="stretch")
    with p1_r:
        hr_l2co = wds.get("hourly_distillation_5fold_l2co", {})
        hr_rows = []
        for h_k, h_lbl in [
            ("lameness", "Hoof Comfort (0–100)" if lang == "en" else "Confort Podal"),
            ("activity_surge", "Activity Surge (0–100)" if lang == "en" else "Pico Actividad"),
            ("heat_strain", "Thermal Strain (0–100)" if lang == "en" else "Carga Térmica"),
            ("composite_welfare", "Composite Welfare" if lang == "en" else "Bienestar Comp."),
            ("rumination_min", "Rumination (min/hr)" if lang == "en" else "Rumia (min/h)"),
        ]:
            d_m = hr_l2co.get(h_k, {})
            if d_m:
                auroc_v = d_m.get("auroc", np.nan)
                hr_rows.append(
                    {
                        "Hourly Target (n=3,303)" if lang == "en" else "Objetivo Horario": h_lbl,
                        "Pearson r": f"{float(d_m.get('pearson_r', 0)):.3f}",
                        "AUROC": "Cont." if pd.isna(auroc_v) else f"{float(auroc_v):.3f}",
                        "MAE": f"{float(d_m.get('mae', 0)):.2f}",
                        "90% PI Cov": f"{float(d_m.get('cov_90', 0))*100:.1f}%",
                    }
                )
        st.dataframe(pd.DataFrame(hr_rows), hide_index=True, width="stretch")

    p2_col, p3_col = st.columns(2)
    with p2_col:
        st.markdown(f"**{t(lang, 'proof2_title')}**")
        p2 = wds.get("proof2_temporal_split_jul28_aug04", {}).get("welfare_camera_14d", {})
        p2_m = p2.get("metrics", {})
        tm1, tm2, tm3 = st.columns(3)
        tm1.metric("Week-2 Composite AUROC", f"{float(p2_m.get('composite_welfare', {}).get('auroc', 0)):.3f}", f"r = {float(p2_m.get('composite_welfare', {}).get('pearson_r', 0)):.3f}", delta_color="off")
        tm2.metric("Week-2 Hoof AUROC", f"{float(p2_m.get('lameness', {}).get('auroc', 0)):.3f}", f"90% Cov {float(p2_m.get('lameness', {}).get('cov_90', 0))*100:.1f}%", delta_color="off")
        tm3.metric("Week-2 Activity AUROC", f"{float(p2_m.get('activity_surge', {}).get('auroc', 0)):.3f}", f"Heat {float(p2_m.get('heat_strain', {}).get('auroc', 0)):.3f}", delta_color="off")

        cases = p2.get("case_checks", {})
        if cases:
            c_rows = []
            for ck, cv in cases.items():
                c_rows.append(
                    {
                        "Case": ck,
                        "Teacher Comp": round(float(cv.get("teacher_composite_welfare_score", 0)), 1),
                        "Student Comp": round(float(cv.get("student_composite", 0)), 1),
                        "Safe Cycling": round(float(cv.get("student_safe_estrus", 0)), 1),
                        "DNB Restless": round(float(cv.get("student_dnb_restless", 0)), 1),
                    }
                )
            st.dataframe(pd.DataFrame(c_rows), hide_index=True, width="stretch")

    with p3_col:
        st.markdown(f"**{t(lang, 'proof3_title')}**")
        p3 = wds.get("proof3_blinded_uncollared_c11_c16", {})
        p3_b = p3.get("blinded_post_study_validation", {})
        bm1, bm2, bm3 = st.columns(3)
        bm1.metric("C11–C16 <=45d AUROC", f"{float(p3_b.get('uncollared6_adv_45d_auroc_composite', 0)):.3f}", "Tag-Free Blinded", delta_color="off")
        bm2.metric("All-16 <=45d Max AUROC", f"{float(p3_b.get('all16_adv_45d_auroc_max_comp', 0)):.3f}", "Post-Study Log", delta_color="off")
        bm3.metric("Zero-Milk vs Milk Drop", f"{float(p3.get('lethargy_head_vs_milk_drop_auroc', 0)):.3f}", "n=90 Cow-Days", delta_color="off")

        u6 = p3_b.get("uncollared6_ranked", [])
        if u6:
            u6_df = pd.DataFrame(u6)[
                ["cow", "mean_composite", "max_lameness", "alert_days", "perch_ratio_mean", "slot_shift_mean", "adv_45d"]
            ].copy()
            u6_df["mean_composite"] = u6_df["mean_composite"].round(1)
            u6_df["max_lameness"] = u6_df["max_lameness"].round(1)
            u6_df["perch_ratio_mean"] = u6_df["perch_ratio_mean"].round(3)
            u6_df["slot_shift_mean"] = u6_df["slot_shift_mean"].round(2)
            u6_df.columns = ["Cow", "Mean Comp", "Max Hoof", "Alerts (d)", "Perch Ratio", "Slot Shift (m)", "<=45d Log"]
            st.dataframe(u6_df, hide_index=True, width="stretch")

    with st.expander(t(lang, "pub_figs_expander"), expanded=True):
        pf1, pf2 = st.columns(2)
        f1_path = APP_DATA_DIR / "fig_welfare_teacher_student_14d.png"
        f2_path = APP_DATA_DIR / "fig_smoke_weather_barn_basket.png"
        with pf1:
            if f1_path.exists():
                st.image(str(f1_path), width="stretch")
        with pf2:
            if f2_path.exists():
                st.image(str(f2_path), width="stretch")


def render_tab_digital_twin(data: dict, lang: str, selected_date: str, kit_id: str) -> None:
    st.subheader(t(lang, "twin_title"))

    active_date, clamp_note = _resolve_active_date(selected_date, kit_id, lang)
    if clamp_note:
        st.info(clamp_note)

    cow = st.selectbox(t(lang, "select_cow"), ALL_COWS, key="selected_cow")

    triage = data["triage"]
    row_sub = triage[(triage["cow"] == cow) & (triage["date"] == active_date) & (triage["kit"] == kit_id)]
    if row_sub.empty:
        fallback_dt = min(max(active_date, "2023-07-22"), "2023-08-03")
        row_sub = triage[(triage["cow"] == cow) & (triage["date"] == fallback_dt) & (triage["kit"] == "full_rig")]
    row = row_sub.iloc[0]

    # Lifecycle & Coverage Header
    pills_html = "".join(badge(lbl, kind) for lbl, kind in _lifecycle_pills(lang, row))
    conf_lbl, conf_kind = _conf_badge(lang, row["confidence"])
    pills_html += badge(f"{t(lang, 'score_label')}: {row['attention_prob']:.0f}/100", "high" if row["attention_prob"] >= 65 else "low")
    pills_html += badge(conf_lbl, conf_kind)
    miss = _missing_badge(lang, row, kit_id)
    if miss:
        pills_html += badge(miss, "med")
    st.markdown(f"<div class='bp-meta-row'>{pills_html}</div>", unsafe_allow_html=True)

    if pd.notna(row.get("historical_notes_summary")):
        rec_lbl = "Causal Herd Record" if lang == "en" else "Registro Causal del Hato"
        st.caption(f"{rec_lbl} (<= {active_date}): {row['historical_notes_summary']}")

    if cow not in WEARABLE_COWS and kit_id not in ZERO_COLLAR_14D_KITS:
        st.info(t(lang, "twin_no_wearable", cow=cow))

    # Row 1: 2D Barn Floorplan + Social/Posture Stats + 5-Pathway Breakdown
    left, right = st.columns([1.35, 1.0])
    with left:
        st.markdown(f"#### {t(lang, 'floorplan_title')}")
        uwb_dates = set(data["uwb_pos"]["date"].unique()) if not data["uwb_pos"].empty else set()
        can_uwb = cow in WEARABLE_COWS and active_date in uwb_dates
        can_vis = active_date == "2023-07-25"

        if can_vis and can_uwb:
            avail = ["proj3d", "uwb", "vision"]
            default_src = "proj3d" if (kit_id == "camera_only_0725" or kit_id in ZERO_COLLAR_14D_KITS) else "uwb"
            src_choice = st.radio(
                t(lang, "floorplan_source_toggle"),
                options=avail,
                index=avail.index(default_src),
                format_func=lambda s: t(
                    lang,
                    {
                        "proj3d": "floorplan_source_proj3d",
                        "uwb": "floorplan_source_uwb",
                        "vision": "floorplan_source_cam",
                    }[s],
                ),
                horizontal=True,
                key="floorplan_src",
            )
        elif can_vis:
            avail = ["proj3d", "vision"]
            src_choice = st.radio(
                t(lang, "floorplan_source_toggle"),
                options=avail,
                index=0,
                format_func=lambda s: t(
                    lang,
                    {"proj3d": "floorplan_source_proj3d", "vision": "floorplan_source_cam"}[s],
                ),
                horizontal=True,
                key="floorplan_src_vis",
            )
        elif can_uwb:
            src_choice = "uwb"
            st.caption(t(lang, "floorplan_source_uwb"))
        else:
            src_choice = None

        if src_choice == "proj3d":
            grid = data["cam_proj3d"][data["cam_proj3d"]["cow"] == cow]
            st.plotly_chart(build_barn_floorplan_figure(grid, "proj3d", cow, active_date, lang), width="stretch")
            st.caption(t(lang, "proj3d_accuracy_note"))
        elif src_choice == "vision":
            grid = data["vpos"][data["vpos"]["cow"] == cow]
            st.plotly_chart(build_barn_floorplan_figure(grid, "vision", cow, active_date, lang), width="stretch")
        elif src_choice == "uwb":
            regime = st.radio(
                t(lang, "floorplan_regime"),
                options=["all", "heat_thi_ge_72", "cool_thi_lt_72"],
                format_func=lambda r: t(
                    lang,
                    {"all": "regime_all", "heat_thi_ge_72": "regime_heat", "cool_thi_lt_72": "regime_cool"}[r],
                ),
                horizontal=True,
                key="uwb_regime",
            )
            uwb_df = data["uwb_pos"]
            grid = uwb_df[(uwb_df["cow"] == cow) & (uwb_df["date"] == active_date) & (uwb_df["regime"] == regime)]
            st.plotly_chart(build_barn_floorplan_figure(grid, "uwb", cow, active_date, lang), width="stretch")
        else:
            st.warning(t(lang, "floorplan_unavailable", cow=cow))
            st.button(
                t(lang, "scenario_0725"),
                key="jump_0725_for_cam",
                on_click=_set_scenario,
                args=("2023-07-25", None),
            )

    with right:
        st.markdown(f"#### {t(lang, 'pathways_title')}")
        st.plotly_chart(build_pathway_breakdown_figure(row, lang), width="stretch")
        if pd.notna(row.get("pred_next_milk_z")):
            pm1, pm2, pm3 = st.columns(3)
            pm1.metric(
                "24h Milk Shift Pred (z)" if lang == "en" else "Pred. Cambio Leche 24h (z)",
                f"{row['pred_next_milk_z']:+.2f}",
            )
            pm2.metric(
                "Drop Risk (>=1.5 SD)" if lang == "en" else "Riesgo Baja (>=1.5 DE)",
                f"{row['pred_next_milk_drop_prob']*100:.0f}%",
            )
            pm3.metric(
                "80% Conformal Range" if lang == "en" else "Rango Conformal 80%",
                f"[{row['pred_next_milk_lo80']:+.1f}, {row['pred_next_milk_hi80']:+.1f}]",
            )

        st.markdown(f"#### {t(lang, 'social_stats_title')}")
        v16_day = data["v16"][(data["v16"]["cow"] == cow) & (data["v16"]["row_type"] == "daily")]

        def _fmt_stat(val: float, unit: str) -> str:
            return f"{val:.1f} {unit}" if pd.notna(val) else "N/A"

        s1, s2 = st.columns(2)
        if cow in WEARABLE_COWS and pd.notna(row.get("stall_standing_min__value")):
            s1.metric(t(lang, "stall_standing"), _fmt_stat(row.get("stall_standing_min__value"), "min"))
            s2.metric(t(lang, "feed_headdown"), _fmt_stat(row.get("feed_headdown_min__value"), "min"))
            s1.metric(t(lang, "feed_headup"), _fmt_stat(row.get("feed_headup_idle_min__value"), "min"))
            s2.metric(t(lang, "nearest_neighbor"), _fmt_stat(row.get("nearest_neighbor_median_m__value"), "m"))
            s1.metric(t(lang, "bunk_crowding"), _fmt_stat(row.get("bunk_crowding_min__value"), "min"))
            s2.metric(t(lang, "bunk_displacements"), _fmt_stat(row.get("bunk_displacement_count__value"), "/d"))
        else:
            wsd_sub = data["wsd"][(data["wsd"]["cow"] == cow) & (data["wsd"]["date"] == active_date)]
            if not wsd_sub.empty:
                wr = wsd_sub.iloc[0]
                s1.metric(t(lang, "stall_standing") + " (14d Cam)", f"{float(wr['rate24_stall_perch_min']):.1f} min")
                s2.metric(t(lang, "feed_headdown") + " (14d Cam)", f"{float(wr['rate24_head_down_min']):.1f} min")
                s1.metric("24h Camera Lying" if lang == "en" else "Echada 24h Cám", f"{float(wr['rate24_lying_min']):.1f} min")
                s2.metric(t(lang, "bb_slot_shift"), f"{float(wr['cam_slot_shift_m']):.2f} m" if pd.notna(wr.get("cam_slot_shift_m")) else "Warmup")
            elif not v16_day.empty:
                vr = v16_day.iloc[0]
                s1.metric(t(lang, "stall_standing") + " (Jul 25 Cam)", f"{vr['stall_standing_min']:.1f} min")
                s2.metric(t(lang, "feed_headdown") + " (Jul 25 Cam)", f"{vr['feed_headdown_min']:.1f} min")

    # Row 2: Hourly Circadian Counterfactual & 80%/90%/95% Conformal Bands
    st.markdown(f"#### {t(lang, 'circadian_title')}")
    cf_date = min(max(active_date, "2023-07-22"), "2023-08-03")
    if cow in WEARABLE_COWS:
        ch_code = st.selectbox(
            t(lang, "channel_select"),
            options=[c[0] for c in CHANNEL_OPTIONS],
            format_func=lambda code: t(lang, dict(CHANNEL_OPTIONS)[code]),
            key="cf_channel",
        )
        ch_lbl = t(lang, dict(CHANNEL_OPTIONS)[ch_code])
        st.plotly_chart(
            build_circadian_counterfactual_figure(data["cf"], cow, cf_date, ch_code, ch_lbl, lang),
            width="stretch",
        )
    else:
        c_left, c_right = st.columns(2)
        with c_left:
            st.plotly_chart(build_cow_milk_trajectory_figure(triage, cow, cf_date, lang), width="stretch")
        with c_right:
            st.plotly_chart(build_uncollared_vision_hourly_figure(data["v16"], cow, lang), width="stretch")

    # Row 2B: 4-Camera Calibrated 3D Biomechanics & Cross-Modal Rumination (Jul 25 · All 16 Cows)
    st.markdown("---")
    st.markdown(f"#### {t(lang, 'cam_biomech_title')}")
    cam_bio = data["cam_bio"].copy()
    bio_ranked = cam_bio.sort_values("cam_mobility_risk_score", ascending=False).reset_index(drop=True)
    bio_ranked["rank_16"] = bio_ranked.index + 1
    bio_row_df = bio_ranked[bio_ranked["cow"] == cow]
    if not bio_row_df.empty:
        br = bio_row_df.iloc[0]
        pen_med_lbl = t(lang, "pen_median_lbl")
        med_perch = float(cam_bio["cam_stall_perch_min"].median())
        med_hesit = float(cam_bio["cam_lying_hesitation_sec"].median())
        med_walk = float(cam_bio["cam_walk_speed_mps"].median())
        med_arch = float(cam_bio["cam_back_arch_idx"].median())

        bio_l, bio_r = st.columns([1.05, 1.15])
        with bio_l:
            st.markdown(f"**{t(lang, 'cam_mobility_sub')}**")
            hk1, hk2 = st.columns(2)
            hk1.metric(t(lang, "cam_mobility_score"), f"{float(br['cam_mobility_risk_score']):.1f} / 100")
            hk2.metric(t(lang, "cam_mobility_rank"), f"#{int(br['rank_16'])} / {len(cam_bio)}")

            bk1, bk2 = st.columns(2)
            bk1.metric(
                t(lang, "cam_stall_perch"),
                f"{float(br['cam_stall_perch_min']):.1f} min",
                f"{pen_med_lbl}: {med_perch:.1f} min",
                delta_color="off",
            )
            bk2.metric(
                t(lang, "cam_lying_hesitation"),
                f"{float(br['cam_lying_hesitation_sec']):.0f} s",
                f"{pen_med_lbl}: {med_hesit:.0f} s",
                delta_color="off",
            )
            bk1.metric(
                t(lang, "cam_walk_speed"),
                f"{float(br['cam_walk_speed_mps']):.3f} m/s",
                f"{pen_med_lbl}: {med_walk:.3f} m/s",
                delta_color="off",
            )
            bk2.metric(
                t(lang, "cam_back_arch"),
                f"{float(br['cam_back_arch_idx']):.4f}",
                f"{pen_med_lbl}: {med_arch:.4f}",
                delta_color="off",
            )
            st.plotly_chart(build_mobility_profile_chart(cam_bio, cow, lang), width="stretch")

        with bio_r:
            st.markdown(f"**{t(lang, 'cam_rum_sub')}**")
            rk1, rk2 = st.columns(2)
            rum_24 = float(br["cam_rumination_24h_eq_min"])
            ci90_hw_hr = float(data["cam_summary"]["camera_rumination_student_oof_cv"]["conformal_90_halfwidth_hourly_min"])
            rk1.metric(
                t(lang, "cam_rum_24h_metric"),
                f"{rum_24:.0f} min/d",
                f"+/-{ci90_hw_hr:.1f} min/hr (90% CI)",
                delta_color="off",
            )
            if cow in WEARABLE_COWS and pd.notna(br.get("imu_rum_21h_min")):
                imu_lbl = f"{float(br['imu_rum_21h_min']):.0f} min"
            else:
                imu_lbl = "N/A (Camera-Only)" if lang == "en" else "N/D (Solo Cám.)"
            rk2.metric(t(lang, "imu_rum_21h_metric"), imu_lbl)
            st.plotly_chart(
                build_camera_rumination_hourly_figure(data["cam_rum_hr"], cow, cow in WEARABLE_COWS, lang),
                width="stretch",
            )
            st.info(t(lang, "nyquist_callout"))

    # Row 3: Jul 25 4-Camera Isometric Visual Proof Strip (All 12 Cards by default)
    st.markdown("---")
    st.markdown(f"#### {t(lang, 'proof_title')}")
    st.caption(t(lang, "proof_caption_note"))

    cards = data["proof_manifest"].get("cards", [])
    filter_only = st.checkbox(
        t(lang, "proof_filter_cow", cow=cow),
        value=False,
        key="filter_proof_cow",
    )
    if filter_only:
        cow_cards = [c for c in cards if any(fc.get("cow") == cow for fc in c.get("featured_cows", []))]
        display_cards = cow_cards if cow_cards else cards
        if not cow_cards:
            st.info(
                f"No snapshot explicitly filtered for {cow}; displaying all {len(cards)} cards."
                if lang == "en"
                else f"Sin filtro específico para {cow}; mostrando las {len(cards)} tarjetas."
            )
    else:
        display_cards = cards

    for i in range(0, len(display_cards), 2):
        cols = st.columns(2)
        for j in range(2):
            if i + j >= len(display_cards):
                break
            card = display_cards[i + j]
            img_path = APP_DATA_DIR / card["rel_path"]
            with cols[j]:
                if img_path.exists():
                    st.image(str(img_path), width="stretch")
                st.markdown(f"**{card[f'title_{lang}']}**")
                cows_w = "cows" if lang == "en" else "vacas"
                uncol_w = "Un-collared" if lang == "en" else "Sin collar"
                st.caption(
                    f"{card[f'caption_{lang}']} "
                    f"(THI {card['indoor_thi']:.1f} · {card['cows_detected_count']} {cows_w} · {uncol_w}: {', '.join(card['uncollared_detected'])})"
                )

    st.markdown(f"#### {t(lang, 'cam_vs_wearable_title')}")
    st.caption(t(lang, "cam_vs_wearable_note"))
    fold_name = "C11-C16_uncollared" if cow not in WEARABLE_COWS else "C01-C10_pooled"
    st.plotly_chart(build_camera_vs_wearable_chart(data["vbench"], fold=fold_name, lang=lang), width="stretch")


def render_tab_roi_and_benchmarks(data: dict, lang: str) -> None:
    st.subheader(t(lang, "roi_title"))

    herd_size = st.slider(
        t(lang, "herd_size_slider"),
        min_value=50,
        max_value=1500,
        value=300,
        step=50,
        key="herd_size_slider",
    )
    roi_interp = _interpolate_roi(data["roi"], herd_size)
    st.caption(t(lang, "milk_price_note"))

    # Highlight 4 anchor tiers including Zero-Collar 14-Day Camera + Milk (398% ROI) & Sensor-Free 14d
    by_id = roi_interp.set_index("kit_id")
    m1, m2, m3, m4 = st.columns(4)
    lbl_col = "kit_label_en" if lang == "en" else "kit_label_es"
    for col_box, kid in [
        (m1, "welfare_camera_milk_14d"),
        (m2, "welfare_camera_14d"),
        (m3, "milk_thi_ankle"),
        (m4, "milk_thi"),
    ]:
        if kid not in by_id.index:
            continue
        r = by_id.loc[kid]
        unit_lbl = "cow/yr" if lang == "en" else "vaca/año"
        roi_lbl = "N/A ($0)" if float(r["roi_pct"]) >= 999 else f"ROI {r['roi_pct']:.0f}% · {r['payback_months']:.1f}m"
        col_box.metric(
            str(r[lbl_col]),
            f"${r['net_benefit_per_cow_yr_usd']:+.0f}/{unit_lbl}",
            f"{roi_lbl} · ${r['annualized_per_cow_yr_usd']:.2f}/yr",
            delta_color="off",
        )
    st.caption(t(lang, "roi_cam_note"))

    st.markdown(f"#### {t(lang, 'roi_chart_title')}")
    st.plotly_chart(build_roi_pareto_chart(roi_interp, herd_size, lang), width="stretch")

    with st.expander(t(lang, "roi_table_title"), expanded=True):
        tbl_roi = roi_interp[
            [
                lbl_col,
                "total_capex_usd",
                "annualized_per_cow_yr_usd",
                "weighted_syndrome_recall",
                "net_benefit_per_cow_yr_usd",
                "total_net_value_yr_usd",
                "roi_pct",
                "payback_months",
            ]
        ].copy()
        tbl_roi["weighted_syndrome_recall"] = (tbl_roi["weighted_syndrome_recall"] * 100.0).round(1)
        tbl_roi["capex_usd"] = tbl_roi["total_capex_usd"].map(lambda v: f"${v:,.0f}")
        tbl_roi["ann_cost"] = tbl_roi["annualized_per_cow_yr_usd"].map(lambda v: f"${v:,.2f}")
        not_est = t(lang, "roi_not_estimated")
        tbl_roi["net_cow"] = tbl_roi["net_benefit_per_cow_yr_usd"].map(lambda v: not_est if pd.isna(v) else f"${v:+,.2f}")
        tbl_roi["net_herd"] = tbl_roi["total_net_value_yr_usd"].map(lambda v: not_est if pd.isna(v) else f"${v:+,.0f}")
        tbl_roi["roi_str"] = tbl_roi["roi_pct"].map(lambda v: not_est if pd.isna(v) else ("N/A ($0)" if v >= 999 else f"{v:.1f}%"))
        tbl_roi["payback_str"] = tbl_roi["payback_months"].map(lambda v: not_est if pd.isna(v) else f"{v:.1f} mo")
        show = tbl_roi[[lbl_col, "capex_usd", "ann_cost", "weighted_syndrome_recall", "net_cow", "net_herd", "roi_str", "payback_str"]]
        show.columns = (
            [
                "Sensor Kit",
                "Total CapEx",
                "Annualized $/cow",
                "Weighted Recall (%)",
                "Net $/cow/yr",
                f"Net $/yr ({herd_size} cows)",
                "ROI %",
                "Payback",
            ]
            if lang == "en"
            else [
                "Kit de Sensores",
                "CapEx Total",
                "Costo $/vaca/año",
                "Sensibilidad (%)",
                "Neto $/vaca/año",
                f"Neto $/año ({herd_size} vacas)",
                "ROI %",
                "Retorno",
            ]
        )
        st.dataframe(show, hide_index=True, width="stretch")

    st.markdown("---")
    st.markdown(f"#### {t(lang, 'bench_title')}")
    st.caption(t(lang, "bench_subtitle"))
    st.plotly_chart(build_benchmark_comparison_chart(data["bench_json"], lang), width="stretch")

    # Conformal Coverage summary (supports coverage_80/90/95 keys)
    cf_val = data["bench_json"].get("hourly_counterfactual_validation", {})
    if cf_val:
        cf_rows = []
        for ch, vals in cf_val.items():
            c80 = float(vals.get("coverage_80", vals.get("pi80_cov", np.nan)))
            c90 = float(vals.get("coverage_90", vals.get("pi90_cov", np.nan)))
            c95 = float(vals.get("coverage_95", vals.get("pi95_cov", np.nan)))
            cf_rows.append(
                {
                    "Channel" if lang == "en" else "Canal": ch,
                    "MAE": round(float(vals.get("mae", np.nan)), 3),
                    "80% PI Cov": f"{c80*100:.1f}%" if pd.notna(c80) else "N/A",
                    "90% PI Cov": f"{c90*100:.1f}%" if pd.notna(c90) else "N/A",
                    "95% PI Cov": f"{c95*100:.1f}%" if pd.notna(c95) else "N/A",
                }
            )
        st.dataframe(pd.DataFrame(cf_rows), hide_index=True, width="stretch")

    # 3-Tier Camera Progression vs Wearables across Collared OOF & Un-Collared Folds
    st.markdown("---")
    st.markdown(f"#### {t(lang, 'cam_vs_wearable_title')}")
    st.caption(t(lang, "cam_vs_wearable_note"))
    st.caption(t(lang, "proj3d_accuracy_note"))
    vc1, vc2 = st.columns(2)
    with vc1:
        st.plotly_chart(build_camera_vs_wearable_chart(data["vbench"], fold="C01-C10_pooled", lang=lang), width="stretch")
    with vc2:
        st.plotly_chart(build_camera_vs_wearable_chart(data["vbench"], fold="C11-C16_uncollared", lang=lang), width="stretch")

    vb = data["vbench"]
    vb_macro = vb[vb["behavior"] == "macro_avg_5class"].copy()
    vb_sub_folds = vb_macro[vb_macro["fold"].isin(["C01-C10_pooled", "C11-C16_uncollared"])][
        ["fold", "modality", "f1", "daily_mae_min", "coverage_pct"]
    ].copy()
    vb_sub_folds["f1"] = vb_sub_folds["f1"].map(lambda x: "N/A (0%)" if pd.isna(x) else f"{float(x)*100:.1f}%")
    vb_sub_folds["daily_mae_min"] = vb_sub_folds["daily_mae_min"].map(lambda x: "N/A" if pd.isna(x) else f"{float(x):.2f} min")
    vb_sub_folds["coverage_pct"] = vb_sub_folds["coverage_pct"].map(lambda x: f"{float(x):.1f}%")
    vb_sub_folds.columns = (
        ["Holdout Fold", "Modality", "5-Class Macro F1", "Daily Time-Budget MAE", "Coverage"]
        if lang == "en"
        else ["Cohorte", "Modalidad", "F1 Macro 5-Clases", "MAE Diario", "Cobertura"]
    )
    st.dataframe(vb_sub_folds, hide_index=True, width="stretch")

    # Blinded Post-Study Hoof-Care Validation & Cross-Modal Rumination Nyquist Ablation
    st.markdown("---")
    st.markdown(f"#### {t(lang, 'blinded_hoof_title')}")
    st.info(t(lang, "blinded_hoof_note"))

    cam_mob = data["cam_summary"].get("camera_mobility_blinded_validation", {})
    rum_oof = data["cam_summary"].get("camera_rumination_student_oof_cv", {})
    nyq = data["cam_summary"].get("frame_rate_1fps_vs_15s_ablation", {})
    imu_t = data["bench_json"].get("imu_rumination_teacher", {})

    bh_l, bh_r = st.columns([1.15, 1.0])
    with bh_l:
        st.markdown(
            "**1. Blinded Post-Study Hoof-Care Validation (Jul 25 Camera Mobility)**"
            if lang == "en"
            else "**1. Validación Cegada de Confort Podal Post-Estudio (25 Jul)**"
        )
        bm1, bm2, bm3 = st.columns(3)
        bm1.metric(
            "<=100d All-16 AUROC" if lang == "en" else "AUROC 16 Vacas <=100d",
            f"{float(cam_mob.get('heldout_post_study_hoof_auroc', 0)):.3f}",
            "9 pos / 7 neg",
            delta_color="off",
        )
        bm2.metric(
            "Top-5 Precision (<=100d)" if lang == "en" else "Precisión Top-5 <=100d",
            f"{float(cam_mob.get('top5_heldout_hoof_precision', 0))*100:.0f}%",
            str(cam_mob.get("top5_cows_100d_hits", "5/5")),
            delta_color="off",
        )
        bm3.metric(
            "<=100d Un-collared 6" if lang == "en" else "6 Sin Collar <=100d",
            f"{float(cam_mob.get('uncollared_6_cows_heldout_post_study_hoof_auroc', 0)):.3f}",
            "4 pos / 2 neg",
            delta_color="off",
        )
        all_h_16 = float(cam_mob.get("heldout_post_study_hoof_auroc_all_horizon", 0))
        all_h_6 = float(cam_mob.get("uncollared_6_cows_heldout_post_study_hoof_auroc_all_horizon", 0))
        st.caption(
            f"All-horizon sensitivity (`12 pos / 4 neg`): All-16 AUROC = {all_h_16:.3f}, Un-collared-6 AUROC = {all_h_6:.3f}."
            if lang == "en"
            else f"Sensibilidad todo horizonte (`12 pos / 4 neg`): AUROC 16 vacas = {all_h_16:.3f}, AUROC 6 sin collar = {all_h_6:.3f}."
        )
        top5_list = cam_mob.get("top_5_mobility_priority_cows", [])
        if top5_list:
            t5_df = pd.DataFrame(top5_list)[
                [
                    "cow",
                    "has_wearables",
                    "cam_mobility_risk_score",
                    "cam_stall_perch_min",
                    "cam_lying_hesitation_sec",
                    "cam_back_arch_idx",
                    "heldout_post_study_hoof_flag",
                ]
            ].copy()
            t5_df["has_wearables"] = t5_df["has_wearables"].map(
                lambda x: ("Wearable" if lang == "en" else "Sensor") if int(x) == 1 else ("Un-collared" if lang == "en" else "Sin collar")
            )
            t5_df["heldout_post_study_hoof_flag"] = t5_df["heldout_post_study_hoof_flag"].map(
                lambda x: ("Post-Aug4 Trim/Care" if lang == "en" else "Recorte >4 Ago") if int(x) == 1 else ("None" if lang == "en" else "Ninguno")
            )
            t5_df.columns = (
                ["Cow", "Sensors", "LOCO Score", "Perch (m)", "Hesit (s)", "Arch Idx", "<=100d Post-Hoc Log"]
                if lang == "en"
                else ["Vaca", "Sensores", "Puntaje LOCO", "Borde (m)", "Vacil. (s)", "Curv. 4K", "Registro <=100d"]
            )
            st.dataframe(t5_df, hide_index=True, width="stretch")

    with bh_r:
        st.markdown(
            "**2. Cross-Modal Rumination & 1 FPS vs. 15s Nyquist Ablation**"
            if lang == "en"
            else "**2. Rumia Multimodal y Ablación Nyquist 1 FPS vs. 15s**"
        )
        rm1, rm2, rm3 = st.columns(3)
        rm1.metric(
            "Camera Student OOF AUROC" if lang == "en" else "AUROC Estudiante Cám.",
            f"{float(rum_oof.get('minute_level_auroc_vs_10hz_imu', 0)):.3f}",
            f"MAE {float(rum_oof.get('hourly_mae_min_per_hr', 0)):.2f} min/h",
            delta_color="off",
        )
        lie_stand = float(imu_t.get("jul25_behavior_specificity", {}).get("lying_plus_standing_share_pct", 0))
        rm2.metric(
            "10 Hz IMU Teacher Mean" if lang == "en" else "Media Maestro IMU 10 Hz",
            f"{float(imu_t.get('daily_rumination_min_stats', {}).get('mean', 0)):.1f} min/d",
            f"{lie_stand:.1f}% " + ("Lie+Stand" if lang == "en" else "Ech.+Pie"),
            delta_color="off",
        )
        rm3.metric(
            "1 FPS vs 15s Crop Only" if lang == "en" else "Recorte 1 FPS vs 15s",
            f"{float(nyq.get('crop_only_auroc_1fps', 0)):.3f} vs {float(nyq.get('crop_only_auroc_15s', 0)):.3f}",
            f"Delta {float(nyq.get('auroc_gain_1fps_vs_15s', 0)):+.3f}",
            delta_color="off",
        )
        st.info(t(lang, "nyquist_callout"))

    st.markdown("---")
    st.markdown(f"#### {t(lang, 'retro_title')}")
    st.warning(t(lang, "retro_note"))
    base_retro_cols = [
        "cow",
        "has_wearables",
        "post_study_date",
        "post_study_event",
        "study_peak_date",
        "study_peak_attention_prob",
        "study_peak_pathway",
        "jul25_camera_attention_prob",
    ]
    for extra_c in ["welfare_14d_attention_prob", "welfare_milk_14d_attention_prob"]:
        if extra_c in data["retro"].columns:
            base_retro_cols.append(extra_c)
    retro_df = data["retro"][base_retro_cols].copy()
    retro_df = retro_df.rename(columns={"jul25_camera_attention_prob": t(lang, "retro_cam_col")})
    st.dataframe(retro_df, hide_index=True, width="stretch")

    st.markdown("---")
    st.markdown(f"#### {t(lang, 'limits_title')}")
    for item in t(lang, "limits_items"):
        st.markdown(f"- {item}")


def main() -> None:
    st.set_page_config(
        page_title="BarnPulse · Morning Herd Check v2",
        page_icon="🐄",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    if "lang" not in st.session_state:
        st.session_state["lang"] = "en"
    if "field_mode" not in st.session_state:
        st.session_state["field_mode"] = False
    if "active_tab" not in st.session_state:
        st.session_state["active_tab"] = "tab_board"
    if "selected_cow" not in st.session_state:
        st.session_state["selected_cow"] = "C12"
    if "welfare_head" not in st.session_state:
        st.session_state["welfare_head"] = "composite_welfare"
    if "welfare_res" not in st.session_state:
        st.session_state["welfare_res"] = "daily"

    data = load_core_tables()
    dates = sorted(data["wsd"]["date"].unique().tolist())
    if "selected_date" not in st.session_state or st.session_state["selected_date"] not in dates:
        st.session_state["selected_date"] = "2023-07-25" if "2023-07-25" in dates else dates[-1]
    if "selected_kit" not in st.session_state or st.session_state["selected_kit"] not in KIT_OPTIONS:
        st.session_state["selected_kit"] = "welfare_camera_milk_14d"

    lang = st.session_state["lang"]
    field_mode = st.session_state["field_mode"]
    inject_theme_css(field_mode=field_mode)

    # Sidebar
    with st.sidebar:
        st.header(t(lang, "sidebar_title"))
        lang = st.radio(
            t(lang, "lang_label"),
            options=["en", "es"],
            format_func=lambda code: "English" if code == "en" else "Español",
            horizontal=True,
            key="lang",
        )
        st.toggle(t(lang, "field_mode"), key="field_mode", help=t(lang, "field_mode_help"))

        st.markdown(f"**{t(lang, 'quick_scenarios')}**")
        st.button(t(lang, "scenario_0724_smoke"), key="btn_0724", on_click=_set_scenario, args=("2023-07-24", "welfare_camera_milk_14d"), width="stretch")
        st.button(t(lang, "scenario_0725"), key="btn_0725", on_click=_set_scenario, args=("2023-07-25", None), width="stretch")
        st.button(t(lang, "scenario_0727"), key="btn_0727", on_click=_set_scenario, args=("2023-07-27", None), width="stretch")
        st.button(t(lang, "scenario_0729"), key="btn_0729", on_click=_set_scenario, args=("2023-07-29", "welfare_camera_milk_14d"), width="stretch")
        st.button(t(lang, "scenario_0801_c12"), key="btn_0801", on_click=_set_scenario, args=("2023-08-01", "welfare_camera_14d", "C12"), width="stretch")
        st.button(t(lang, "scenario_0802"), key="btn_0802", on_click=_set_scenario, args=("2023-08-02", None, "C08"), width="stretch")
        st.button(t(lang, "scenario_0803"), key="btn_0803", on_click=_set_scenario, args=("2023-08-03", "full_rig", "C08"), width="stretch")

        selected_date = st.selectbox(t(lang, "date_label"), options=dates, key="selected_date")
        time_budget = st.slider(
            t(lang, "time_budget"),
            min_value=5,
            max_value=30,
            value=15,
            step=1,
            key="time_budget_slider",
            help=t(lang, "time_budget_help"),
        )
        kit_id = st.selectbox(
            t(lang, "kit_label"),
            options=KIT_OPTIONS,
            format_func=lambda k: _kit_label(lang, k),
            key="selected_kit",
        )
        st.caption(_kit_blindspot(lang, kit_id))

    # Top Hero Header
    st.markdown(
        f"""
        <div class="bp-hero">
          <h1>{html.escape(t(lang, "app_title"))}</h1>
          <p class="bp-hero-sub">{html.escape(t(lang, "app_subtitle"))} · {html.escape(selected_date)} · {html.escape(_kit_label(lang, kit_id))}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    active_tab = st.segmented_control(
        "View",
        options=["tab_board", "tab_welfare", "tab_twin", "tab_roi"],
        format_func=lambda k: t(lang, k),
        key="active_tab",
        label_visibility="collapsed",
        width="stretch",
    )
    if active_tab is None:
        active_tab = "tab_board"

    if active_tab == "tab_board":
        render_tab_action_board(data, lang, selected_date, kit_id, time_budget)
    elif active_tab == "tab_welfare":
        render_tab_welfare_distillation(data, lang, selected_date)
    elif active_tab == "tab_twin":
        render_tab_digital_twin(data, lang, selected_date, kit_id)
    else:
        render_tab_roi_and_benchmarks(data, lang)


if __name__ == "__main__":
    main()
