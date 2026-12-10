"""BarnPulse v2: Context-Aware INSIGHT -> DECISION Router with Causal Lifecycle Guardrails.

Guarantees:
- Uses ONLY lifecycle_context.csv strictly <= date (zero future post_study_outcomes.csv usage).
- ZERO clinical diagnosis claims in all English and Spanish strings (management inspections only).
- Routes every flagged cow into PARLOR_CHECK (1.5 min), PEN_WALK (4.0 min), or BARN_COOLING
  (pen-level), ranked by Expected Value of Attention per labor minute.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from counterfactual_model import DAILY_METRICS, PATHWAY_LABELS, PATHWAYS, WELFARE_CAMERA_KITS

LABOR_MINUTES = {
    "PARLOR_CHECK": 1.5,
    "PEN_WALK": 4.0,
    "BARN_COOLING": 0.5,
    "ROUTINE_MONITOR": 0.0,
}

BASE_STAKES_USD = {
    "udder_yield": 38.0,
    "hoof_mobility": 48.0,
    "thermal_stress": 34.0,
    "cycling_restlessness": 32.0,
    "social_displacement": 28.0,
}

# Safe non-diagnostic historical record sanitization
import re

_HIST_REGEX_REPLACE = [
    (r"\bPrior lame days\b", "Prior hoof-care records"),
    (r"\bPrior mastitis days\b", "Prior udder-care records"),
    (r"\bPrior ketosis\b", "Prior metabolic-check record"),
    (r"\bClinical Mastitis\b|\bMastitis\b", "Prior udder record"),
    (r"\bMetritis\b", "Prior post-fresh uterine record"),
    (r"\bKetosis\b", "Prior metabolic-check record"),
    (r"\bLameness\b|\bLame Trim\b|\bLame\b", "Prior hoof-care record"),
    (r"\bPneumonia\b", "Prior respiratory record"),
    (r"\bMilk Fever\b", "Prior fresh-cow mineral record"),
    (r"\bDA\b", "Prior displaced-abomasum record"),
    (r"\bSOLEFRCTRBLKRRKB\b", "Prior RR sole fracture & block"),
]


def _sanitize_history_note(text: object) -> str:
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = str(text).strip()
    for pat, safe in _HIST_REGEX_REPLACE:
        s = re.sub(pat, safe, s, flags=re.IGNORECASE)
    return s


def _is_truthy(val: object) -> bool:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return False
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, float, np.integer, np.floating)):
        return float(val) != 0.0
    s = str(val).strip().lower()
    return s in {"1", "true", "yes", "y", "dnb", "preg check", "lockup"}


_ONLY_LOW_ADVERSE = {"imu_rumination_min", "cam_rumination_24h_eq_min", "student_rumination_min", "cam_walk_speed_mps", "cam_bunk_trips_n"}
_ONLY_HIGH_ADVERSE = {"cam_lying_hesitation_sec", "cam_back_arch_idx", "cam_bout_p90_min", "cam_perch_ratio"}


def _top_metric_reasons(row: pd.Series, lang: str = "en", k: int = 3) -> list[str]:
    """Build plain-language metric shifts (observed vs counterfactual expected) without jargon."""
    items = []
    for m, spec in DAILY_METRICS.items():
        val = row.get(f"{m}__value", np.nan)
        base = row.get(f"{m}__base", np.nan)
        zi = row.get(f"{m}__zi", np.nan)
        if pd.isna(val) or pd.isna(base) or pd.isna(zi):
            continue
        zf = float(zi)
        if m in _ONLY_LOW_ADVERSE and zf > -1.15:
            continue
        if m in _ONLY_HIGH_ADVERSE and zf < 1.15:
            continue
        mag = abs(zf)
        if mag < 1.15:
            continue
        items.append((mag, m, spec, float(val), float(base), zf))
    items.sort(reverse=True)

    out = []
    for _, _, spec, val, base, _ in items[:k]:
        lbl = spec.label_en if lang == "en" else spec.label_es
        unit = f" {spec.unit}" if spec.unit else ""
        if lang == "en":
            dir_w = "up" if val > base else "down"
            out.append(f"{lbl} {dir_w}: {spec.fmt.format(val)}{unit} vs expected {spec.fmt.format(base)}{unit}")
        else:
            dir_w = "subió" if val > base else "bajó"
            out.append(f"{lbl} {dir_w}: {spec.fmt.format(val)}{unit} vs esperado {spec.fmt.format(base)}{unit}")
    return out


def _apply_guardrails_and_route(row: pd.Series, milk_price_usd: float = 0.46) -> dict:
    top_p = str(row.get("top_pathway", "none") or "none")
    sec_p = str(row.get("second_pathway", "none") or "none")
    kit = str(row.get("kit", "full_rig"))
    att = float(row.get("attention_prob", 0.0) or 0.0)
    flagged = bool(row.get("flagged", False))

    repro = str(row.get("repro_status", "Unknown") or "Unknown")
    dnb_flag = _is_truthy(row.get("dnb_flag", False)) or ("dnb" in repro.lower())
    sole_frac = _is_truthy(row.get("prior_sole_fracture_flag", False))
    prior_lame = int(row.get("prior_lame_count", 0) or 0)
    lockup_raw = row.get("lockup_event_today", "")
    lockup_flag = _is_truthy(row.get("lockup_flag_today", False))
    lockup_today = lockup_flag or (
        bool(lockup_raw) if isinstance(lockup_raw, (bool, np.bool_)) else (
            pd.notna(lockup_raw) and str(lockup_raw).strip().lower() not in {"", "0", "false", "none", "nan"}
        )
    )

    herd_share = float(row.get("herd_weather_share_pct", 50.0) or 50.0)
    indiv_share = float(row.get("individual_cow_share_pct", 50.0) or 50.0)
    milk_zi = row.get("milk_kg__zi", np.nan)
    imu_rum_zi = row.get("imu_rumination_min__zi", np.nan)
    cam_rum_zi = row.get("cam_rumination_24h_eq_min__zi", np.nan)
    st_rum_zi = row.get("student_rumination_min__zi", np.nan)
    st_rum_drop_sc = row.get("student_rumination_drop_score", np.nan)
    rum_drop_active = (
        (pd.notna(imu_rum_zi) and float(imu_rum_zi) <= -1.15)
        or (pd.notna(cam_rum_zi) and float(cam_rum_zi) <= -1.15)
        or (pd.notna(st_rum_zi) and float(st_rum_zi) <= -1.15)
        or (pd.notna(st_rum_drop_sc) and float(st_rum_drop_sc) >= 60.0)
    )
    cam_bio_active = (kit == "camera_only_0725" or kit in WELFARE_CAMERA_KITS) and (
        top_p == "hoof_mobility"
        or (pd.notna(row.get("cam_mobility_risk_score")) and float(row.get("cam_mobility_risk_score")) >= 60.0)
        or (pd.notna(row.get("cam_perch_ratio__zi")) and float(row.get("cam_perch_ratio__zi")) >= 1.15)
        or (pd.notna(row.get("cam_back_arch_idx__zi")) and float(row.get("cam_back_arch_idx__zi")) >= 1.15)
        or (pd.notna(row.get("cam_lying_hesitation_sec__zi")) and float(row.get("cam_lying_hesitation_sec__zi")) >= 1.15)
    )
    smoke_pct = float(row.get("smoke_attribution_pct", 0.0) or 0.0)
    heat_pct = float(row.get("heat_attribution_pct", 0.0) or 0.0)
    smoke_active = kit in WELFARE_CAMERA_KITS and smoke_pct >= 20.0
    next_drop_prob = float(row.get("pred_next_milk_drop_prob", 0.0) or 0.0)
    p_cyc = row.get("path_p_cycling_restlessness", np.nan)
    dnb_restless_sc = float(row.get("student_dnb_restless_score", 0.0) or 0.0)
    cycling_active = (
        (top_p == "cycling_restlessness")
        or (sec_p == "cycling_restlessness" and pd.notna(p_cyc) and float(p_cyc) <= 0.12)
        or (kit in WELFARE_CAMERA_KITS and dnb_restless_sc >= 45.0)
    )

    # ---- Causal lifecycle guardrails ----
    guardrail_codes = []
    guardrail_en_parts = []
    guardrail_es_parts = []

    if cycling_active and dnb_flag and (sole_frac or prior_lame > 0):
        guardrail_codes.append("DNB_HOOF_SAFETY")
        if sole_frac:
            guardrail_en_parts.append(
                "Restlessness spike — DO NOT BREED (Marked DNB; prior RR sole fracture). Pen Walk: inspect RR hoof footing & limit mounting risk."
            )
            guardrail_es_parts.append(
                "Pico de inquietud — NO INSEMINAR (Marcada DNB; antecedente de fractura plantar RR). Recorrido en corral: revisar apoyo de pezuña y limitar riesgo de monta."
            )
        else:
            guardrail_en_parts.append(
                "Restlessness spike — DO NOT BREED (Marked DNB; prior hoof record). Pen Walk: inspect footing & limit mounting risk."
            )
            guardrail_es_parts.append(
                "Pico de inquietud — NO INSEMINAR (Marcada DNB; antecedente podal). Recorrido en corral: revisar apoyo y limitar riesgo de monta."
            )
    elif cycling_active and dnb_flag:
        guardrail_codes.append("DNB_NO_BREED")
        guardrail_en_parts.append(
            "Marked DNB (Do Not Breed) — suppress breeding cue; focus check on comfort, bunk access & footing."
        )
        guardrail_es_parts.append(
            "Marcada DNB (No Inseminar) — suprimir aviso de inseminación; revisar confort, comedero y pezuñas."
        )
    elif cycling_active and ("preg" in repro.lower()):
        guardrail_codes.append("PREGNANT_NO_ESTRUS")
        guardrail_en_parts.append(
            "Already Pregnant — restlessness is NOT a breeding cue; check stall comfort, heat load, or pen disturbance."
        )
        guardrail_es_parts.append(
            "Ya está Preñada — la inquietud NO indica celo; revisar echadero, calor o disturbio en corral."
        )

    if lockup_today:
        guardrail_codes.append("LOCKUP_EVENT")
        guardrail_en_parts.append(
            "Scheduled herd lockup/repro check today — brief standing or feed interruption may reflect handling."
        )
        guardrail_es_parts.append(
            "Encierre programado para revisión reproductiva hoy — el aumento breve de pie puede deberse al manejo."
        )

    guardrail_code = "+".join(guardrail_codes) if guardrail_codes else "NONE"
    guardrail_en = " ".join(guardrail_en_parts) if guardrail_en_parts else ""
    guardrail_es = " ".join(guardrail_es_parts) if guardrail_es_parts else ""

    # ---- Route decision (PARLOR_CHECK / PEN_WALK / BARN_COOLING / ROUTINE_MONITOR) ----
    force_dnb_walk = "DNB_HOOF_SAFETY" in guardrail_codes and (
        flagged or att >= 45.0 or (kit in WELFARE_CAMERA_KITS and dnb_restless_sc >= 45.0)
    )
    is_actionable = flagged or force_dnb_walk

    if not is_actionable:
        route = "ROUTINE_MONITOR"
    elif force_dnb_walk:
        route = "PEN_WALK"
    elif herd_share >= 68.0 and indiv_share <= 32.0 and top_p == "thermal_stress" and att < 72.0:
        route = "BARN_COOLING"
    elif top_p == "udder_yield" or kit in {"milk_only", "milk_thi"}:
        if kit == "welfare_camera_14d":
            route = "BARN_COOLING" if herd_share >= 68.0 and indiv_share <= 32.0 else "PEN_WALK"
        elif herd_share >= 72.0 and (pd.isna(milk_zi) or float(milk_zi) > -1.4) and next_drop_prob < 0.45:
            route = "BARN_COOLING"
        else:
            route = "PARLOR_CHECK"
    else:
        route = "PEN_WALK"

    # ---- Plain-language Why + Action (EN / ES) ----
    pw_en, pw_es = PATHWAY_LABELS.get(top_p, ("General Pattern", "Patrón General"))
    reasons_en = _top_metric_reasons(row, lang="en", k=3)
    reasons_es = _top_metric_reasons(row, lang="es", k=3)

    if pd.notna(row.get("pred_next_milk_z")) and next_drop_prob >= 0.35:
        reasons_en.append(f"24h milk-drop outlook elevated ({next_drop_prob * 100:.0f}% risk)")
        reasons_es.append(f"riesgo elevado de caída láctea 24h ({next_drop_prob * 100:.0f}%)")

    reason_txt_en = "; ".join(reasons_en) if reasons_en else f"moderate shift across {pw_en.lower()} signals"
    reason_txt_es = "; ".join(reasons_es) if reasons_es else f"cambio moderado en señales de {pw_es.lower()}"

    why_en = f"[{pw_en} | {indiv_share:.0f}% individual / {herd_share:.0f}% barn weather] {reason_txt_en}."
    why_es = f"[{pw_es} | {indiv_share:.0f}% individual / {herd_share:.0f}% clima del establo] {reason_txt_es}."

    if smoke_active:
        why_en += f" Wildfire-smoke share {smoke_pct:.0f}% vs heat load {heat_pct:.0f}%."
        why_es += f" Carga de humo {smoke_pct:.0f}% vs carga térmica {heat_pct:.0f}%."

    miss = str(row.get("missing_sensors", "none"))
    if kit == "camera_only_0725" and miss != "none":
        why_en += f" (Camera-only snapshot — {miss}.)"
        why_es += f" (Solo cámaras en corral — {miss}.)"
    elif kit in WELFARE_CAMERA_KITS and miss != "none":
        why_en += f" (Zero-collar 14d camera student — {miss}.)"
        why_es += f" (Estudiante cámara 14d sin collar — {miss}.)"
    elif str(row.get("confidence", "")) == "low" and miss != "none":
        why_en += f" (Low coverage — missing: {miss}.)"
        why_es += f" (Cobertura baja — faltan: {miss}.)"

    if route == "PARLOR_CHECK":
        action_en = "Parlor check (1.5 min): strip fore-milk on all quarters, inspect udder symmetry, and verify milk-meter/liner attachment."
        action_es = "Revisión en sala de ordeño (1.5 min): despuntar cuartos, revisar ubre y verificar medidor/pezoneras."
        if rum_drop_active:
            action_en += " Pair with post-parlor Cud-Chewing & Bunk Check (rumination dip observed)."
            action_es += " Combinar al salir con Revisión de Rumia y Comedero (descenso de rumia observado)."
    elif route == "BARN_COOLING":
        action_en = "Whole-barn cooling check: extend night fan/soaker runtime, verify trough flow, and shift fresh feed push to cool hours."
        action_es = "Acción térmica de corral: extender ventiladores/aspersores nocturnos, revisar bebederos y acercar alimento en horas frescas."
        if smoke_active:
            action_en += " Monitor air-exchange & clean water flow during wildfire-smoke load."
            action_es += " Vigilar calidad de aire y agua limpia ante carga de humo."
        if rum_drop_active:
            action_en += " Add Cud-Chewing & Bunk Check: push fresh TMR during cool hours."
            action_es += " Agregar Revisión de Rumia y Comedero: acercar ración fresca en horas frescas."
    elif route == "PEN_WALK":
        if "DNB_HOOF_SAFETY" in guardrail_codes:
            action_en = guardrail_en
            action_es = guardrail_es
            if rum_drop_active:
                action_en += " Also perform Cud-Chewing & Bunk Check."
                action_es += " Realizar también Revisión de Rumia y Comedero."
        elif top_p == "hoof_mobility":
            if kit == "camera_only_0725" or kit in WELFARE_CAMERA_KITS or cam_bio_active:
                action_en = "Pen walk (4.0 min — Hoof & Mobility Comfort Check): inspect gait over 10+ strides, dorsal arch posture, stall perching/lying hesitation, hoof/block condition, and dry bedding."
                action_es = "Recorrido en corral (4.0 min — Revisión de Confort Podal y Movilidad): observar marcha (10+ pasos), postura dorsal, tiempo de pie en cubículo/vacilación al echarse, pezuñas/tacón y cama seca."
            else:
                action_en = "Pen walk (4.0 min — Hoof & Mobility Comfort Check): watch cow walk 10+ strides, inspect hoof comfort/block, and check stall bedding dryness."
                action_es = "Recorrido en corral (4.0 min — Revisión de Confort Podal y Movilidad): observar marcha, revisar pezuñas/tacón y verificar comodidad del echadero."
            if rum_drop_active:
                action_en += " Pair with Cud-Chewing & Bunk Check."
                action_es += " Combinar con Revisión de Rumia y Comedero."
        elif top_p == "cycling_restlessness":
            if "PREGNANT_NO_ESTRUS" in guardrail_codes:
                action_en = "Pen walk (4.0 min): cow is Pregnant — inspect stall comfort, airflow, and pen disturbance (do NOT inseminate)."
                action_es = "Recorrido en corral (4.0 min): vaca Preñada — revisar echadero, ventilación o disturbio (NO inseminar)."
            elif "DNB_NO_BREED" in guardrail_codes:
                action_en = "Pen walk (4.0 min): marked DNB — inspect comfort, bunk access, and footing (do NOT inseminate)."
                action_es = "Recorrido en corral (4.0 min): marcada DNB — revisar confort, comedero y pezuñas (NO inseminar)."
            else:
                action_en = "Pen walk (4.0 min): inspect tailhead chalk/mounting signs and confirm open-cow breeding status before any AI action."
                action_es = "Recorrido en corral (4.0 min): revisar signos de monta/celo y confirmar estado reproductivo antes de inseminar."
        elif top_p == "social_displacement":
            action_en = "Pen walk (4.0 min): observe feed-bunk crowding, headlock space, and ensure displaced cow reaches fresh TMR & water."
            action_es = "Recorrido en corral (4.0 min): revisar competencia en comedero y asegurar acceso libre a ración y agua."
            if rum_drop_active:
                action_en += " Pair with Cud-Chewing & Bunk Check."
                action_es += " Combinar con Revisión de Rumia y Comedero."
        elif rum_drop_active:
            action_en = "Pen walk (4.0 min — Cud-Chewing & Bunk Check): verify cud chewing, fresh TMR sorting/intake, clean water flow, and cooling-zone airflow."
            action_es = "Recorrido en corral (4.0 min — Revisión de Rumia y Comedero): verificar rumia activa, consumo de ración fresca, agua limpia y ventilación en zona fresca."
        else:
            action_en = "Pen walk (4.0 min): check cow under cooling zone, verify clean water access, and observe respiration & appetite."
            action_es = "Recorrido en corral (4.0 min): revisar confort bajo ventiladores/aspersores, acceso a agua y consumo."
    else:
        action_en = "Routine parlor/pen observation only — within expected circadian & THI uncertainty bounds."
        action_es = "Solo observación rutinaria — dentro de los límites esperados para ritmo circadiano y THI."

    # ---- Expected Value of Attention per Labor Minute ----
    stake = BASE_STAKES_USD.get(top_p, 30.0) * (milk_price_usd / 0.46)
    if "DNB_HOOF_SAFETY" in guardrail_codes:
        stake = max(stake, 58.0 * (milk_price_usd / 0.46))
    ev_usd = stake * (att / 100.0) if is_actionable else 0.0
    labor_min = LABOR_MINUTES[route]
    ev_per_min = (ev_usd / labor_min) if labor_min > 0 else 0.0

    return {
        "route_action": route,
        "labor_min": labor_min,
        "expected_value_usd": round(ev_usd, 2),
        "ev_per_min": round(ev_per_min, 2),
        "guardrail_triggered": guardrail_code != "NONE",
        "guardrail_code": guardrail_code,
        "guardrail_en": guardrail_en,
        "guardrail_es": guardrail_es,
        "why_en": why_en,
        "why_es": why_es,
        "action_en": action_en,
        "action_es": action_es,
    }


def route_triage_decisions(
    scored_df: pd.DataFrame,
    lifecycle_df: pd.DataFrame | None = None,
    milk_price_usd: float = 0.46,
) -> pd.DataFrame:
    """Attach strictly causal lifecycle context, guardrails, labor routing, and EN/ES explanations."""
    df = scored_df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")

    if lifecycle_df is not None and not lifecycle_df.empty:
        lc = lifecycle_df.copy()
        if "VALIDATION_ONLY_DO_NOT_USE_AS_FEATURE" in lc.columns:
            raise ValueError("Refusing to join post-study validation file inside decision_router!")
        lc["date"] = pd.to_datetime(lc["date"]).dt.strftime("%Y-%m-%d")
        lc = lc.drop_duplicates(["cow", "date"])
        # Only merge columns not already present or take lifecycle authoritative fields
        drop_dups = [c for c in lc.columns if c in df.columns and c not in {"cow", "date"}]
        if drop_dups:
            df = df.drop(columns=drop_dups)
        df = df.merge(lc, on=["cow", "date"], how="left")

    if "historical_notes_summary" in df.columns:
        df["historical_notes_summary"] = df["historical_notes_summary"].map(_sanitize_history_note)
    else:
        df["historical_notes_summary"] = ""

    for col, default in [
        ("repro_status", "Unknown"),
        ("dnb_flag", False),
        ("prior_sole_fracture_flag", False),
        ("prior_lame_count", 0),
        ("lockup_event_today", False),
    ]:
        if col not in df.columns:
            df[col] = default

    routed_rows = [_apply_guardrails_and_route(row, milk_price_usd=milk_price_usd) for _, row in df.iterrows()]
    routed_df = pd.DataFrame(routed_rows, index=df.index)
    df = df.drop(columns=[c for c in routed_df.columns if c in df.columns])
    out = pd.concat([df, routed_df], axis=1).copy()

    # Rank routed queue per (kit, date) by actionable status -> ev_per_min -> attention_prob
    out["_sort_act"] = (out["route_action"] != "ROUTINE_MONITOR").astype(int)
    out = out.sort_values(
        ["kit", "date", "_sort_act", "ev_per_min", "attention_prob"],
        ascending=[True, True, False, False, False],
    ).reset_index(drop=True)
    out["priority_rank"] = out.groupby(["kit", "date"]).cumcount() + 1
    out = out.drop(columns=["_sort_act"])
    return out


def build_herd_daily_panel(
    triage_full_rig: pd.DataFrame,
    daily_df: pd.DataFrame,
    hourly_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Create daily barn microclimate, weather-shift decomposition, and whole-barn cooling decision table."""
    d = daily_df.copy()
    d["date"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")

    base = d.groupby("date", as_index=False).agg(
        thi_mean=("thi_mean", "mean"),
        thi_max=("thi_max", "max"),
        thi_min_ge_68=("thi_min_ge_68", "mean"),
        thi_min_ge_72=("thi_min_ge_72", "mean"),
        herd_milk_mean_kg=("milk_kg", "mean"),
        herd_cbt_mean_c=("cbt_mean_c", "mean"),
        herd_lying_min=("lying_min", "mean"),
        herd_move_m=("move_m", "mean"),
        herd_trough_visits=("trough_visits", "mean"),
    )
    if "stall_standing_min" in d.columns:
        ss = d.groupby("date")["stall_standing_min"].mean().rename("herd_stall_standing_min")
        base = base.merge(ss, on="date", how="left")
    if "night_cbt_recovery_c" in d.columns:
        nc = d.groupby("date")["night_cbt_recovery_c"].mean().rename("herd_night_cbt_recovery_c")
        base = base.merge(nc, on="date", how="left")
    base["hours_thi_ge_68"] = np.round(base["thi_min_ge_68"] / 60.0, 2)
    base["hours_thi_ge_72"] = np.round(base["thi_min_ge_72"] / 60.0, 2)

    if hourly_df is not None and "thi_lag_5h" in hourly_df.columns:
        hdf = hourly_df.copy()
        if "date" not in hdf.columns:
            t = pd.to_datetime(hdf["time"], utc=True, errors="coerce").dt.tz_convert("America/Chicago")
            hdf["date"] = t.dt.strftime("%Y-%m-%d")
        l5 = hdf.groupby("date", as_index=False)["thi_lag_5h"].max().rename(columns={"thi_lag_5h": "thi_lag5_max"})
        base = base.merge(l5, on="date", how="left")

    tr = triage_full_rig.copy()
    tr["date"] = pd.to_datetime(tr["date"]).dt.strftime("%Y-%m-%d")
    tr_sum = tr.groupby("date", as_index=False).agg(
        herd_weather_share_pct=("herd_weather_share_pct", "mean"),
        n_flagged=("flagged", "sum"),
        n_parlor_check=("route_action", lambda s: int((s == "PARLOR_CHECK").sum())),
        n_pen_walk=("route_action", lambda s: int((s == "PEN_WALK").sum())),
        n_barn_cooling=("route_action", lambda s: int((s == "BARN_COOLING").sum())),
        lockup_event_today=(
            "lockup_flag_today" if "lockup_flag_today" in tr.columns else "lockup_event_today",
            lambda s: bool(any(
                _is_truthy(x) or (isinstance(x, str) and x.strip().lower() not in {"", "0", "false", "none", "nan"})
                for x in s
            )),
        ),
    )
    panel = base.merge(tr_sum, on="date", how="left")

    levels, dec_en, dec_es = [], [], []
    for _, r in panel.iterrows():
        tmax = float(r["thi_max"]) if pd.notna(r["thi_max"]) else 70.0
        h72 = float(r["hours_thi_ge_72"]) if pd.notna(r["hours_thi_ge_72"]) else 0.0
        ncov = float(r.get("herd_night_cbt_recovery_c", 0.0) or 0.0)
        if tmax >= 80.0 or h72 >= 14.0 or ncov >= 0.15:
            levels.append("PEAK_HEAT_PROTOCOL")
            dec_en.append(
                f"Peak Heat Cooling Protocol (THI max {tmax:.1f}, {h72:.1f}h >= 72): run fans & soakers overnight through 04:00, push 60% of TMR during cool evening/early-AM hours, and verify water-trough pressure."
            )
            dec_es.append(
                f"Protocolo de Calor Máximo (THI máx {tmax:.1f}, {h72:.1f}h >= 72): mantener ventiladores y aspersores nocturnos hasta las 04:00, acercar 60% de la ración en horas frescas y revisar flujo de bebederos."
            )
        elif tmax >= 74.0 or h72 >= 8.0:
            levels.append("ELEVATED_NIGHT_COOLING")
            dec_en.append(
                f"Elevated Night Cooling (THI max {tmax:.1f}, {h72:.1f}h >= 72): extend evening fan/soaker cycle 3h past sunset to restore overnight CBT recovery and schedule 05:30 AM fresh feed push."
            )
            dec_es.append(
                f"Enfriamiento Nocturno Extendido (THI máx {tmax:.1f}, {h72:.1f}h >= 72): extender ventilación/aspersión 3h tras el anochecer para recuperar T° corporal y acercar alimento a las 05:30 AM."
            )
        else:
            levels.append("NORMAL_THERMAL")
            dec_en.append(
                f"Normal Thermal Load (THI max {tmax:.1f}, {h72:.1f}h >= 72): standard fan schedule; focus morning labor on individual flagged cow checks."
            )
            dec_es.append(
                f"Carga Térmica Normal (THI máx {tmax:.1f}, {h72:.1f}h >= 72): ventilación estándar; enfocar el tiempo de la mañana en las vacas individuales priorizadas."
            )

    panel["cooling_action_level"] = levels
    panel["cooling_decision_en"] = dec_en
    panel["cooling_decision_es"] = dec_es
    return panel.sort_values("date").reset_index(drop=True)
