"""Interactive Plotly charts for BarnPulse (floorplan, counterfactuals, biomechanics, rumination, ROI, benchmarks)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Pen layout in metres from MmCows / src/mmcows.py
PEN_X = (-8.79, 10.42)
PEN_Y = (-6.46, 5.33)
FEED_LOCK_Y = -6.46
STALLS = {"x": (-4.0, 6.27), "y": (-2.375, 2.375)}
TROUGHS = [
    {"x": (9.82, 10.42), "y": (-0.9, 0.9)},
    {"x": (-9.09, -8.49), "y": (-0.9, 0.9)},
]


def build_microclimate_outlook_figure(
    weather_df: pd.DataFrame,
    target_date: str,
    use_live_forecast: bool,
    lang: str = "en",
) -> go.Figure:
    """Plot 48h hourly outdoor + indoor THI outlook (historical or live Open-Meteo)."""
    df = weather_df.copy()
    df["dt"] = pd.to_datetime(df["time"])

    if use_live_forecast and (df["source_mode"] == "live_forecast").any():
        sub = df[df["source_mode"] == "live_forecast"].sort_values("dt").head(48)
        title = (
            "Live 48h Open-Meteo Forecast (Arlington, WI -> Estimated Barn THI)"
            if lang == "en"
            else "Pronóstico en Vivo 48h Open-Meteo (Arlington, WI -> THI Estimado Establo)"
        )
    else:
        start_dt = pd.Timestamp(f"{target_date} 05:00:00")
        end_dt = start_dt + pd.Timedelta(hours=47)
        sub = df[(df["dt"] >= start_dt) & (df["dt"] <= end_dt)].sort_values("dt")
        title = (
            f"Next 48h Thermal Outlook from {target_date} 05:00 CDT"
            if lang == "en"
            else f"Pronóstico Térmico 48h desde {target_date} 05:00 CDT"
        )

    fig = go.Figure()
    if sub.empty:
        fig.update_layout(title=title, height=250)
        return fig

    fig.add_hrect(y0=68, y1=72, fillcolor="rgba(245, 158, 11, 0.10)", line_width=0)
    fig.add_hrect(y0=72, y1=95, fillcolor="rgba(220, 38, 38, 0.08)", line_width=0)
    fig.add_hline(y=68, line_dash="dot", line_color="#D97706", annotation_text="THI 68")
    fig.add_hline(y=72, line_dash="dash", line_color="#B91C1C", annotation_text="THI 72")

    fig.add_trace(
        go.Scatter(
            x=sub["dt"],
            y=sub["outdoor_thi"],
            mode="lines",
            name="Outdoor THI (Open-Meteo)" if lang == "en" else "THI Exterior (Open-Meteo)",
            line=dict(color="#0284C7", width=2, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sub["dt"],
            y=sub["indoor_thi_est"],
            mode="lines",
            name="Est. Indoor Barn THI" if lang == "en" else "THI Establo Estimado",
            line=dict(color="#B91C1C", width=2.5),
        )
    )
    if "indoor_thi_actual" in sub.columns and sub["indoor_thi_actual"].notna().any():
        act = sub.dropna(subset=["indoor_thi_actual"])
        fig.add_trace(
            go.Scatter(
                x=act["dt"],
                y=act["indoor_thi_actual"],
                mode="lines",
                name="Measured Barn THI" if lang == "en" else "THI Medido Establo",
                line=dict(color="#1B4332", width=2.2),
            )
        )

    y_min = max(48.0, float(min(sub["outdoor_thi"].min(), sub["indoor_thi_est"].min())) - 3.0)
    y_max = max(76.0, float(max(sub["outdoor_thi"].max(), sub["indoor_thi_est"].max())) + 3.0)
    fig.update_layout(
        title=dict(text=title, font=dict(size=14)),
        height=255,
        margin=dict(l=35, r=18, t=40, b=30),
        yaxis=dict(title="THI", range=[y_min, y_max]),
        xaxis=dict(title=""),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        template="plotly_white",
    )
    return fig


def build_barn_floorplan_figure(
    grid_df: pd.DataFrame,
    source_kind: str,
    cow: str,
    date_str: str,
    lang: str = "en",
) -> go.Figure:
    """Interactive 2D Plotly barn floorplan with 1m x 1m occupancy & stall-standing alerts."""
    fig = go.Figure()

    x_edges = np.arange(-10, 12, 1)
    y_edges = np.arange(-7, 7, 1)
    z_mat = np.zeros((len(y_edges) - 1, len(x_edges) - 1), dtype=float)
    hover_mat = np.empty((len(y_edges) - 1, len(x_edges) - 1), dtype=object)
    hover_mat[:] = "0.0 min"

    stall_alert_x, stall_alert_y, stall_alert_txt = [], [], []

    if not grid_df.empty:
        g = grid_df.copy()
        if source_kind in ("vision", "proj3d"):
            g["xc"] = g["xb"].astype(float) + 0.5
            g["yc"] = g["yb"].astype(float) + 0.5
            g["stand_stall_min"] = g["stall_standing_minutes"].astype(float)
        else:
            g["xc"] = g["x_center_m"].astype(float)
            g["yc"] = g["y_center_m"].astype(float)
            in_stall = (
                (g["xc"] >= STALLS["x"][0])
                & (g["xc"] <= STALLS["x"][1])
                & (g["yc"] >= STALLS["y"][0])
                & (g["yc"] <= STALLS["y"][1])
            )
            g["stand_stall_min"] = np.where(in_stall, g["standing_minutes"].astype(float), 0.0)

        for _, r in g.iterrows():
            ix = int(np.floor(r["xc"]) - x_edges[0])
            iy = int(np.floor(r["yc"]) - y_edges[0])
            if 0 <= ix < z_mat.shape[1] and 0 <= iy < z_mat.shape[0]:
                mins = float(r["minutes"])
                ly_m = float(r.get("lying_minutes", 0.0))
                ss_m = float(r["stand_stall_min"])
                z_mat[iy, ix] += mins
                hover_mat[iy, ix] = (
                    f"x={r['xc']:.1f}m, y={r['yc']:.1f}m<br>"
                    f"Total: {z_mat[iy, ix]:.1f} min<br>"
                    f"{'Lying' if lang == 'en' else 'Echada'}: {ly_m:.1f} min<br>"
                    f"{'Stall-standing' if lang == 'en' else 'De pie cubículo'}: {ss_m:.1f} min"
                )
                if ss_m >= 8.0:
                    stall_alert_x.append(r["xc"])
                    stall_alert_y.append(r["yc"])
                    stall_alert_txt.append(f"{ss_m:.1f} min")

    x_centers = x_edges[:-1] + 0.5
    y_centers = y_edges[:-1] + 0.5
    z_plot = np.where(z_mat > 0, z_mat, np.nan)

    fig.add_trace(
        go.Heatmap(
            x=x_centers,
            y=y_centers,
            z=z_plot,
            text=hover_mat,
            hovertemplate="%{text}<extra></extra>",
            colorscale="YlGnBu",
            colorbar=dict(title="min"),
            opacity=0.88,
            showscale=True,
        )
    )

    if stall_alert_x:
        fig.add_trace(
            go.Scatter(
                x=stall_alert_x,
                y=stall_alert_y,
                mode="markers",
                name="Stall-Standing Hotspot (>=8 min)" if lang == "en" else "Alerta De Pie en Cubículo (>=8 min)",
                marker=dict(
                    symbol="diamond",
                    size=11,
                    color="#DC2626",
                    line=dict(color="#FFFFFF", width=1.5),
                ),
                text=stall_alert_txt,
                hovertemplate=(
                    "Stall-standing: %{text}<extra></extra>"
                    if lang == "en"
                    else "De pie en cubículo: %{text}<extra></extra>"
                ),
            )
        )

    fig.add_shape(
        type="rect",
        x0=PEN_X[0], y0=PEN_Y[0], x1=PEN_X[1], y1=PEN_Y[1],
        line=dict(color="#0F172A", width=2.5),
        fillcolor="rgba(0,0,0,0)",
    )
    fig.add_shape(
        type="rect",
        x0=PEN_X[0], y0=FEED_LOCK_Y, x1=PEN_X[1], y1=FEED_LOCK_Y + 0.45,
        line=dict(color="#B45309", width=1.5),
        fillcolor="rgba(245, 158, 11, 0.18)",
    )
    fig.add_shape(
        type="rect",
        x0=STALLS["x"][0], y0=STALLS["y"][0], x1=STALLS["x"][1], y1=STALLS["y"][1],
        line=dict(color="#1B4332", width=2),
        fillcolor="rgba(27, 67, 50, 0.05)",
    )
    fig.add_shape(
        type="line",
        x0=STALLS["x"][0], y0=0.0, x1=STALLS["x"][1], y1=0.0,
        line=dict(color="#1B4332", width=1.2, dash="dot"),
    )
    for sx in np.linspace(STALLS["x"][0], STALLS["x"][1], 9)[1:-1]:
        fig.add_shape(
            type="line",
            x0=float(sx), y0=STALLS["y"][0], x1=float(sx), y1=STALLS["y"][1],
            line=dict(color="rgba(27, 67, 50, 0.35)", width=1),
        )
    for tr in TROUGHS:
        fig.add_shape(
            type="rect",
            x0=tr["x"][0], y0=tr["y"][0], x1=tr["x"][1], y1=tr["y"][1],
            line=dict(color="#0369A1", width=2),
            fillcolor="rgba(2, 132, 199, 0.28)",
        )

    feed_lbl = "FEED BUNK / LOCKS" if lang == "en" else "COMEDERO / TRAMPAS"
    stall_lbl = "RESTING STALLS" if lang == "en" else "CUBÍCULOS DE DESCANSO"
    water_lbl = "WATER" if lang == "en" else "AGUA"
    alley_lbl = "NORTH ALLEY" if lang == "en" else "PASILLO NORTE"

    fig.add_annotation(x=0.8, y=FEED_LOCK_Y - 0.35, text=feed_lbl, showarrow=False, font=dict(size=11, color="#92400E"))
    fig.add_annotation(x=1.1, y=2.75, text=stall_lbl, showarrow=False, font=dict(size=11, color="#1B4332"))
    fig.add_annotation(x=0.8, y=4.65, text=alley_lbl, showarrow=False, font=dict(size=11, color="#475569"))
    fig.add_annotation(x=-8.8, y=1.35, text=water_lbl, showarrow=False, font=dict(size=10, color="#075985"))
    fig.add_annotation(x=10.1, y=1.35, text=water_lbl, showarrow=False, font=dict(size=10, color="#075985"))

    src_map = {
        "proj3d": "Calibrated 4-Cam proj_mat 3D" if lang == "en" else "4 Cámaras 3D Calibrado (proj_mat)",
        "vision": "Ref 4-Cam 3D Fusion" if lang == "en" else "Fusión 3D Ref.",
        "uwb": "UWB",
    }
    src_lbl = src_map.get(source_kind, source_kind)
    fig.update_layout(
        title=dict(text=f"{cow} · {date_str} ({src_lbl})", font=dict(size=14)),
        height=390,
        margin=dict(l=35, r=20, t=42, b=35),
        xaxis=dict(title="X (m)", range=[-10.2, 11.4], showgrid=True, gridcolor="#E2E8F0"),
        yaxis=dict(title="Y (m)", range=[-7.3, 6.0], scaleanchor="x", scaleratio=1, showgrid=True, gridcolor="#E2E8F0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
        template="plotly_white",
    )
    return fig


def build_circadian_counterfactual_figure(
    cf_df: pd.DataFrame,
    cow: str,
    date_str: str,
    channel: str,
    channel_label: str,
    lang: str = "en",
) -> go.Figure:
    """Plot 48h hourly observed vs THI-adjusted counterfactual with 80%/90%/95% conformal bands."""
    target = pd.Timestamp(date_str)
    prev_day = (target - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    sub = cf_df[
        (cf_df["cow"] == cow)
        & (cf_df["channel"] == channel)
        & (cf_df["date"].isin([prev_day, date_str]))
    ].copy()
    sub["dt"] = pd.to_datetime(sub["time"])
    sub = sub.sort_values("dt")

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.70, 0.30],
    )

    if sub.empty or not sub["valid_obs"].any():
        fig.update_layout(height=360, title=f"{cow} · {channel_label}")
        return fig

    day_start = pd.Timestamp(f"{date_str} 00:00:00")
    day_end = pd.Timestamp(f"{date_str} 23:59:59")
    fig.add_vrect(x0=day_start, x1=day_end, fillcolor="rgba(27, 67, 50, 0.06)", line_width=0, row=1, col=1)
    fig.add_vrect(x0=day_start, x1=day_end, fillcolor="rgba(27, 67, 50, 0.06)", line_width=0, row=2, col=1)

    fig.add_trace(
        go.Scatter(
            x=pd.concat([sub["dt"], sub["dt"][::-1]]),
            y=pd.concat([sub["pi95_hi"], sub["pi95_lo"][::-1]]),
            fill="toself",
            fillcolor="rgba(2, 132, 199, 0.11)",
            line=dict(color="rgba(0,0,0,0)"),
            name="95% Conformal PI" if lang == "en" else "Banda Conformal 95%",
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    if "pi90_hi" in sub.columns and "pi90_lo" in sub.columns and sub["pi90_hi"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=pd.concat([sub["dt"], sub["dt"][::-1]]),
                y=pd.concat([sub["pi90_hi"], sub["pi90_lo"][::-1]]),
                fill="toself",
                fillcolor="rgba(2, 132, 199, 0.16)",
                line=dict(color="rgba(2, 132, 199, 0.35)", width=0.8, dash="dot"),
                name="90% Conformal PI" if lang == "en" else "Banda Conformal 90%",
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )
    fig.add_trace(
        go.Scatter(
            x=pd.concat([sub["dt"], sub["dt"][::-1]]),
            y=pd.concat([sub["pi80_hi"], sub["pi80_lo"][::-1]]),
            fill="toself",
            fillcolor="rgba(2, 132, 199, 0.22)",
            line=dict(color="rgba(0,0,0,0)"),
            name="80% Conformal PI" if lang == "en" else "Banda Conformal 80%",
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=sub["dt"],
            y=sub["y_hat_thermoneutral"],
            mode="lines",
            name="Thermoneutral Expected" if lang == "en" else "Esperado Termoneutro",
            line=dict(color="#64748B", width=1.6, dash="dot"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=sub["dt"],
            y=sub["y_hat"],
            mode="lines",
            name="Expected Given THI" if lang == "en" else "Esperado Dado THI",
            line=dict(color="#1B4332", width=2.0, dash="dash"),
        ),
        row=1,
        col=1,
    )
    obs = sub[sub["valid_obs"]]
    fig.add_trace(
        go.Scatter(
            x=obs["dt"],
            y=obs["y_obs"],
            mode="lines+markers",
            name="Observed" if lang == "en" else "Observado",
            line=dict(color="#0F172A", width=2.4),
            marker=dict(size=5),
        ),
        row=1,
        col=1,
    )
    breach = obs[(obs["y_obs"] > obs["pi95_hi"]) | (obs["y_obs"] < obs["pi95_lo"])]
    if not breach.empty:
        fig.add_trace(
            go.Scatter(
                x=breach["dt"],
                y=breach["y_obs"],
                mode="markers",
                name="Outside 95% PI" if lang == "en" else "Fuera de Banda 95%",
                marker=dict(color="#DC2626", size=9, symbol="circle-open", line=dict(width=2.2)),
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=sub["dt"],
            y=sub["thi"],
            mode="lines",
            name="Indoor THI" if lang == "en" else "THI Interior",
            line=dict(color="#D97706", width=2),
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=sub["dt"],
            y=sub["thi_lag_5h"],
            mode="lines",
            name="THI (5h Lag)" if lang == "en" else "THI (Rezago 5h)",
            line=dict(color="#991B1B", width=1.8, dash="dot"),
        ),
        row=2,
        col=1,
    )
    fig.add_hline(y=72, line_dash="dash", line_color="#991B1B", row=2, col=1)

    fig.update_yaxes(title_text=channel_label, row=1, col=1)
    fig.update_yaxes(title_text="THI", row=2, col=1)
    fig.update_layout(
        title=dict(text=f"{cow} · {channel_label} ({prev_day} -> {date_str})", font=dict(size=14)),
        height=415,
        margin=dict(l=45, r=18, t=42, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        template="plotly_white",
    )
    return fig


def build_mobility_profile_chart(cam_bio_df: pd.DataFrame, cow: str, lang: str = "en") -> go.Figure:
    """Plot LOCO biomechanical comfort z-scores & raw values vs 16-cow median for selected cow."""
    row = cam_bio_df[cam_bio_df["cow"] == cow].iloc[0]
    meds = cam_bio_df[
        ["cam_stall_perch_min", "cam_lying_hesitation_sec", "cam_walk_speed_mps", "cam_back_arch_idx", "cam_bout_p90_min"]
    ].median()

    items = [
        (
            "cam_stall_perch_min",
            "cam_stall_perch_min__loco_z",
            "Stall Perching" if lang == "en" else "De Pie Cubículo",
            lambda v, m: f"{v:.0f}m (med {m:.0f}m)",
        ),
        (
            "cam_lying_hesitation_sec",
            "cam_lying_hesitation_sec__loco_z",
            "Lying Hesitation" if lang == "en" else "Latencia Echarse",
            lambda v, m: f"{v:.0f}s (med {m:.0f}s)",
        ),
        (
            "cam_walk_speed_mps",
            "cam_walk_speed_mps__loco_z",
            "Alley Walk Slowness" if lang == "en" else "Lentitud Pasillo",
            lambda v, m: f"{v:.3f} m/s (med {m:.3f})",
        ),
        (
            "cam_back_arch_idx",
            "cam_back_arch_idx__loco_z",
            "4K Dorsal Back-Arch" if lang == "en" else "Curvatura Dorsal 4K",
            lambda v, m: f"{v:.4f} (med {m:.4f})",
        ),
        (
            "cam_bout_p90_min",
            "cam_bout_p90_min__loco_z",
            "Long Lying Bout P90" if lang == "en" else "Episodio Largo P90",
            lambda v, m: f"{v:.0f}m (med {m:.0f}m)",
        ),
    ]

    labels, zvals, texts, colors = [], [], [], []
    for raw_col, z_col, lbl, fmt in reversed(items):
        z = float(row[z_col])
        labels.append(lbl)
        zvals.append(z)
        texts.append(f"{z:+.2f}σ · {fmt(float(row[raw_col]), float(meds[raw_col]))}")
        colors.append("#B91C1C" if z >= 2.0 else ("#D97706" if z >= 1.0 else ("#2D6A4F" if z >= 0 else "#0284C7")))

    fig = go.Figure(
        go.Bar(
            x=zvals,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=texts,
            textposition="outside",
        )
    )
    fig.add_vline(x=0.0, line_color="#475569", line_width=1.2)
    fig.add_vline(x=1.5, line_dash="dot", line_color="#D97706", line_width=1.2)
    fig.update_layout(
        xaxis=dict(
            range=[-2.6, 6.8],
            title="LOCO Comfort Deviation (σ, + = higher check priority)" if lang == "en" else "Desviación Confort LOCO (σ, + = mayor prioridad)",
        ),
        height=265,
        margin=dict(l=140, r=20, t=12, b=34),
        template="plotly_white",
    )
    return fig


def build_camera_rumination_hourly_figure(
    cam_rum_df: pd.DataFrame,
    cow: str,
    has_wearables: bool,
    lang: str = "en",
) -> go.Figure:
    """Plot Jul 25 hourly cross-modal camera rumination proxy +/- 90% conformal CI vs 10 Hz IMU."""
    sub = cam_rum_df[cam_rum_df["cow"] == cow].sort_values("hour").copy()
    fig = go.Figure()
    if sub.empty:
        fig.update_layout(height=300)
        return fig

    fig.add_trace(
        go.Scatter(
            x=pd.concat([sub["hour"], sub["hour"][::-1]]),
            y=pd.concat([sub["cam_rumination_hi90_min"], sub["cam_rumination_lo90_min"][::-1]]),
            fill="toself",
            fillcolor="rgba(2, 132, 199, 0.16)",
            line=dict(color="rgba(0,0,0,0)"),
            name="90% Split-Conformal CI (+/-19.6 min/h)" if lang == "en" else "IC Conformal 90% (+/-19.6 min/h)",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sub["hour"],
            y=sub["cam_rumination_proxy_min"],
            mode="lines+markers",
            name="Camera Rumination Proxy" if lang == "en" else "Proxy Rumia por Cámaras",
            line=dict(color="#0284C7", width=2.5),
            marker=dict(size=5),
        )
    )
    if has_wearables and sub["imu_teacher_rum_min"].notna().any():
        obs = sub.dropna(subset=["imu_teacher_rum_min"])
        fig.add_trace(
            go.Scatter(
                x=obs["hour"],
                y=obs["imu_teacher_rum_min"],
                mode="lines+markers",
                name="10 Hz IMU Teacher (Observed)" if lang == "en" else "Maestro IMU 10 Hz (Observado)",
                line=dict(color="#1B4332", width=2.2, dash="dash"),
                marker=dict(size=5, symbol="diamond"),
            )
        )

    subtitle = (
        f"{cow} · Calibrated Camera Student vs. 10 Hz IMU Teacher"
        if has_wearables
        else (
            f"{cow} · Pure Camera Inference (No IMU Collar)"
            if lang == "en"
            else f"{cow} · Inferencia Pura por Cámaras (Sin Collar IMU)"
        )
    )
    fig.update_layout(
        title=dict(text=subtitle, font=dict(size=13.5)),
        xaxis_title="Hour (Jul 25 CDT)" if lang == "en" else "Hora (25 Jul CDT)",
        yaxis_title="min / hr",
        yaxis=dict(range=[0, 62]),
        height=300,
        margin=dict(l=40, r=15, t=42, b=34),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        template="plotly_white",
    )
    return fig


def build_uncollared_vision_hourly_figure(v16_df: pd.DataFrame, cow: str, lang: str = "en") -> go.Figure:
    """Plot Jul 25 4-camera hourly behavior breakdown for un-collared cows C11-C16."""
    sub = v16_df[(v16_df["cow"] == cow) & (v16_df["row_type"] == "hourly")].sort_values("hour")
    fig = go.Figure()
    if sub.empty:
        fig.update_layout(height=300)
        return fig

    series = [
        ("lying_min", "Lying" if lang == "en" else "Echada", "#1B4332"),
        ("stall_standing_min", "Stall-Standing" if lang == "en" else "De Pie Cubículo", "#DC2626"),
        ("feeding_min", "Feeding" if lang == "en" else "Comiendo", "#D97706"),
        ("drinking_min", "Drinking" if lang == "en" else "Bebiendo", "#0284C7"),
    ]
    for col, lbl, clr in series:
        fig.add_trace(go.Bar(x=sub["hour"], y=sub[col], name=lbl, marker_color=clr))

    fig.update_layout(
        barmode="stack",
        title=dict(
            text=(
                f"{cow} · Jul 25 Hourly Camera Behavior Budget (No Wearable Required)"
                if lang == "en"
                else f"{cow} · Presupuesto Horario por Cámaras 25 Jul (Sin Sensor Corporal)"
            ),
            font=dict(size=14),
        ),
        xaxis_title="Hour (CDT)" if lang == "en" else "Hora (CDT)",
        yaxis_title="min / h",
        height=320,
        margin=dict(l=40, r=15, t=40, b=35),
        template="plotly_white",
    )
    return fig


def build_cow_milk_trajectory_figure(triage_df: pd.DataFrame, cow: str, highlight_date: str, lang: str = "en") -> go.Figure:
    """Plot 13-day milk yield observed vs expected baseline for any cow (C01-C16)."""
    sub = triage_df[(triage_df["cow"] == cow) & (triage_df["kit"] == "milk_thi")].sort_values("date")
    fig = go.Figure()
    if sub.empty:
        fig.update_layout(height=250)
        return fig

    fig.add_trace(
        go.Scatter(
            x=sub["date"],
            y=sub["milk_kg__base"],
            mode="lines",
            name="Expected Milk (Causal)" if lang == "en" else "Leche Esperada (Causal)",
            line=dict(color="#1B4332", width=2, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sub["date"],
            y=sub["milk_kg__value"],
            mode="lines+markers",
            name="Observed Milk (kg/d)" if lang == "en" else "Leche Observada (kg/d)",
            line=dict(color="#0F172A", width=2.4),
        )
    )
    hi = sub[sub["date"] == highlight_date]
    if not hi.empty:
        fig.add_trace(
            go.Scatter(
                x=hi["date"],
                y=hi["milk_kg__value"],
                mode="markers",
                name=highlight_date,
                marker=dict(color="#DC2626", size=11),
            )
        )
    fig.update_layout(
        title=dict(
            text=f"{cow} · Daily Parlor Milk Yield vs. Expected" if lang == "en" else f"{cow} · Producción Diaria en Sala vs. Esperada",
            font=dict(size=14),
        ),
        yaxis_title="kg / d",
        height=320,
        margin=dict(l=40, r=15, t=38, b=28),
        template="plotly_white",
    )
    return fig


def build_pathway_breakdown_figure(row: pd.Series, lang: str = "en") -> go.Figure:
    """Horizontal bar chart of the 5 calibrated triage pathways for one cow-day."""
    pathways = [
        ("path_score_udder_yield", "Udder & Yield" if lang == "en" else "Ubre y Producción"),
        ("path_score_hoof_mobility", "Hoof & Stall Comfort" if lang == "en" else "Pezuña y Cubículo"),
        ("path_score_thermal_stress", "Thermal Recovery" if lang == "en" else "Recuperación Térmica"),
        ("path_score_cycling_restlessness", "Restlessness & Activity" if lang == "en" else "Inquietud y Actividad"),
        ("path_score_social_displacement", "Social & Bunk Access" if lang == "en" else "Comedero y Social"),
    ]
    labels, vals, colors, texts = [], [], [], []
    for col, lbl in reversed(pathways):
        v = row.get(col, np.nan)
        labels.append(lbl)
        if pd.isna(v):
            vals.append(0.0)
            colors.append("#CBD5E1")
            texts.append("N/A (no sensor)" if lang == "en" else "N/D (sin sensor)")
        else:
            fv = float(v)
            vals.append(fv)
            colors.append("#B91C1C" if fv >= 85 else ("#D97706" if fv >= 65 else "#2D6A4F"))
            texts.append(f"{fv:.1f}%")

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=texts,
            textposition="outside",
        )
    )
    fig.update_layout(
        xaxis=dict(range=[0, 118], title="Calibrated Signal Intensity (0-100)" if lang == "en" else "Intensidad Calibrada (0-100)"),
        height=245,
        margin=dict(l=145, r=25, t=12, b=32),
        template="plotly_white",
    )
    return fig


def build_roi_pareto_chart(roi_df: pd.DataFrame, herd_size: int, lang: str = "en") -> go.Figure:
    """Plot Annualized Cost/Cow vs Detection Recall sized/colored by Net Benefit."""
    avail = sorted(roi_df["herd_size"].unique().tolist())
    nearest = min(avail, key=lambda s: abs(s - herd_size))
    sub = roi_df[roi_df["herd_size"] == nearest].copy()
    lbl_col = "kit_label_en" if lang == "en" else "kit_label_es"

    fig = go.Figure()
    for _, r in sub.iterrows():
        kid = str(r["kit_id"])
        if kid == "welfare_camera_milk_14d":
            clr = "#7C3AED"
        elif kid == "welfare_camera_14d":
            clr = "#0D9488"
        elif bool(r["is_best_net_value"]):
            clr = "#1B4332"
        elif kid in ("milk_thi", "milk_thi_ankle"):
            clr = "#0284C7"
        else:
            clr = "#64748B"

        net_v = r["net_benefit_per_cow_yr_usd"]
        marker_sz = 15 if pd.isna(net_v) else max(13, min(30, 12 + float(net_v) / 7.5))
        net_str = ("Not est." if lang == "en" else "No est.") if pd.isna(net_v) else f"${float(net_v):+.2f}/cow/yr"
        roi_v = r.get("roi_pct", np.nan)
        roi_str = ("Not est." if lang == "en" else "No est.") if pd.isna(roi_v) else ("N/A ($0)" if float(roi_v) >= 999 else f"{float(roi_v):.1f}%")
        tpos = "bottom center" if kid in ("welfare_camera_14d", "milk_only") else "top center"

        fig.add_trace(
            go.Scatter(
                x=[r["annualized_per_cow_yr_usd"]],
                y=[r["weighted_syndrome_recall"] * 100.0],
                mode="markers+text",
                text=[r[lbl_col]],
                textposition=tpos,
                marker=dict(
                    size=marker_sz,
                    color=clr,
                    symbol="diamond" if kid in ("welfare_camera_14d", "welfare_camera_milk_14d") else "circle",
                    line=dict(color="#0F172A", width=1.6),
                ),
                name=r[lbl_col],
                hovertemplate=(
                    f"<b>{r[lbl_col]}</b><br>"
                    f"Annualized cost: ${r['annualized_per_cow_yr_usd']:.2f}/cow/yr<br>"
                    f"Weighted recall: {r['weighted_syndrome_recall']*100:.1f}%<br>"
                    f"Net value: {net_str} (ROI: {roi_str})<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title=dict(
            text=(
                f"9-Kit Welfare & Economics Frontier: Cost vs. Recall ({nearest}-Cow Herd)"
                if lang == "en"
                else f"Frontera Económica y de Bienestar (9 Kits · Hato de {nearest} Vacas)"
            ),
            font=dict(size=14),
        ),
        xaxis_title="Annualized Hardware + Compute Cost ($/cow/yr)" if lang == "en" else "Costo Anualizado ($/vaca/año)",
        yaxis_title="Weighted Syndrome Recall (%)" if lang == "en" else "Sensibilidad Ponderada (%)",
        yaxis=dict(range=[10, 102]),
        showlegend=False,
        height=390,
        margin=dict(l=45, r=25, t=45, b=40),
        template="plotly_white",
    )
    return fig


def build_benchmark_comparison_chart(bench_json: dict, lang: str = "en") -> go.Figure:
    """Grouped bar comparison of Simple Rule, watchlist_v1, Zero-Collar 14d, and BarnPulse v2 at matched ~10% FPR."""
    mod = bench_json["syndrome_injection_moderate_pct"]
    scenarios = [
        ("Milk drop only", "Milk Drop (-12%)" if lang == "en" else "Baja Leche (-12%)"),
        ("Lameness-like (+stall-stand)", "Hoof + Stall-Stand" if lang == "en" else "Pezuña + De Pie Cubículo"),
        ("Illness-like", "Fever + Intake Drop" if lang == "en" else "Fiebre + Baja Consumo"),
        ("Oestrus-like", "Restlessness / Cycling" if lang == "en" else "Inquietud / Actividad"),
        ("Social-displacement", "Bunk Displacement" if lang == "en" else "Desplazamiento Comedero"),
    ]
    models = [
        ("Simple Fixed Rule", "Simple Rule (2% FPR)" if lang == "en" else "Regla Fija Simple", "#94A3B8"),
        ("watchlist_v1 (All sensors)", "watchlist_v1 (All Sensors)", "#F59E0B"),
        ("BarnPulse v2 (welfare_camera_milk_14d)", "Zero-Collar Cam+Milk 14d (398% ROI)" if lang == "en" else "Cám Sin Collar+Leche 14d (398% ROI)", "#7C3AED"),
        ("BarnPulse v2 (milk_thi_ankle)", "BarnPulse v2 (Budget Ankle+THI)", "#0284C7"),
        ("BarnPulse v2 (full_rig)", "BarnPulse v2 (Full Rig)", "#1B4332"),
    ]
    models = [m for m in models if m[0] in mod]
    fig = go.Figure()
    x_labels = [lbl for _, lbl in scenarios]
    for m_key, m_lbl, clr in models:
        vals = [mod[m_key][s_key] for s_key, _ in scenarios]
        fig.add_trace(
            go.Bar(
                name=m_lbl,
                x=x_labels,
                y=vals,
                marker_color=clr,
                text=[f"{v:.0f}%" for v in vals],
                textposition="outside",
            )
        )
    fig.update_layout(
        barmode="group",
        yaxis=dict(title="Recall (%) @ ~10% FPR" if lang == "en" else "Sensibilidad (%) @ ~10% FPR", range=[0, 114]),
        height=370,
        margin=dict(l=45, r=15, t=25, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        template="plotly_white",
    )
    return fig


def build_camera_vs_wearable_chart(cam_bench_df: pd.DataFrame, fold: str = "C01-C10_pooled", lang: str = "en") -> go.Figure:
    """Grouped bar chart of 3-Tier Camera Progression vs. Wearables F1 on Jul 25."""
    sub = cam_bench_df[
        (cam_bench_df["fold"] == fold)
        & (cam_bench_df["behavior"].isin(["lying", "stall_standing", "feeding", "standing", "macro_avg_5class"]))
    ].copy()
    mods = [
        ("camera_raw_pred", "Cameras Raw 2D" if lang == "en" else "Cámaras 2D Crudo", "#94A3B8"),
        ("camera_proj3d_calibrated", "True Calibrated proj_mat 3D" if lang == "en" else "3D Calibrado proj_mat", "#0284C7"),
        ("camera_3d_fusion", "Hand-Annotated 3D Upper Bound" if lang == "en" else "Límite Sup. 3D Anotado", "#6366F1"),
        ("wearable_uwb_ankle", "Wearables (UWB + Ankle)" if lang == "en" else "Sensores (UWB + Tobillo)", "#1B4332"),
    ]
    beh_order = ["lying", "stall_standing", "feeding", "standing", "macro_avg_5class"]
    beh_labels = {
        "lying": "Lying" if lang == "en" else "Echada",
        "stall_standing": "Stall-Stand" if lang == "en" else "De Pie Cub.",
        "feeding": "Feeding" if lang == "en" else "Comiendo",
        "standing": "Standing" if lang == "en" else "De Pie",
        "macro_avg_5class": "5-Class Macro" if lang == "en" else "Macro 5-Clases",
    }
    fig = go.Figure()
    for m_key, m_lbl, clr in mods:
        m_sub = sub[sub["modality"] == m_key].set_index("behavior")
        ys = [
            float(m_sub.loc[b, "f1"]) * 100.0 if (b in m_sub.index and pd.notna(m_sub.loc[b, "f1"])) else 0.0
            for b in beh_order
        ]
        fig.add_trace(
            go.Bar(
                name=m_lbl,
                x=[beh_labels[b] for b in beh_order],
                y=ys,
                marker_color=clr,
                text=[f"{v:.1f}%" if v > 0 else "0%" for v in ys],
                textposition="outside",
            )
        )

    title_txt = (
        f"Jul 25 3-Tier Camera Progression vs. Wearables ({fold})"
        if lang == "en"
        else f"Progresión Cámaras 3 Niveles vs. Sensores 25 Jul ({fold})"
    )
    fig.update_layout(
        barmode="group",
        title=dict(text=title_txt, font=dict(size=14)),
        yaxis=dict(title="F1 (%)", range=[0, 116]),
        height=355,
        margin=dict(l=40, r=15, t=45, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        template="plotly_white",
    )
    return fig

# === WAVE 3 ZERO-COLLAR 14-DAY CHARTS ===

def build_smoke_heat_attribution_figure(
    smoke_heat_rows: list[dict],
    highlight_date: str,
    lang: str = "en",
) -> go.Figure:
    """15-Day Stacked Wildfire Smoke vs. Barn Heat vs. Individual Cow Attribution + PM2.5/THI."""
    df = pd.DataFrame(smoke_heat_rows)
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        row_heights=[0.58, 0.42],
        specs=[[{"secondary_y": False}], [{"secondary_y": True}]],
    )
    if df.empty:
        fig.update_layout(height=340)
        return fig

    df = df.sort_values("date")
    fig.add_trace(
        go.Bar(
            x=df["date"],
            y=df["smoke_attribution_pct_mean"],
            name="Wildfire Smoke %" if lang == "en" else "Humo Incendios %",
            marker_color="#EA580C",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=df["date"],
            y=df["heat_attribution_pct_mean"],
            name="Barn Heat (THI) %" if lang == "en" else "Calor Establo (THI) %",
            marker_color="#D97706",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=df["date"],
            y=df["individual_cow_share_pct_mean"],
            name="Individual Cow %" if lang == "en" else "Vaca Individual %",
            marker_color="#1B4332",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["pm2_5_max"],
            mode="lines+markers",
            name="PM2.5 Max (µg/m³)",
            line=dict(color="#EA580C", width=2.3),
            marker=dict(size=6),
        ),
        row=2,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["indoor_thi_est_max"],
            mode="lines+markers",
            name="Est. Indoor THI Max" if lang == "en" else "THI Interior Est. Máx",
            line=dict(color="#0284C7", width=2.1, dash="dash"),
            marker=dict(size=5),
        ),
        row=2,
        col=1,
        secondary_y=True,
    )
    fig.add_hline(y=35.0, line_dash="dot", line_color="#EA580C", row=2, col=1)
    if highlight_date in set(df["date"]):
        fig.add_vline(x=highlight_date, line_color="#0F172A", line_width=1.8, line_dash="dot")

    title_txt = (
        "15-Day Wildfire Smoke (Jul 24–25 PM2.5 > 50) vs. Barn Heat Attribution"
        if lang == "en"
        else "Atribución 15 Días: Humo Forestal (24–25 Jul PM2.5 > 50) vs. Calor THI"
    )
    fig.update_layout(
        barmode="stack",
        title=dict(text=title_txt, font=dict(size=13.5)),
        height=345,
        margin=dict(l=42, r=42, t=42, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        template="plotly_white",
    )
    fig.update_yaxes(title_text="% Share" if lang == "en" else "% Peso", range=[0, 102], row=1, col=1)
    fig.update_yaxes(title_text="PM2.5 (µg/m³)", row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="THI", row=2, col=1, secondary_y=True)
    return fig


def build_forecast_48h_herd_figure(fc_df: pd.DataFrame, lang: str = "en") -> go.Figure:
    """Plot 48h Arlington, WI weather + air quality + top vulnerable cows risk trajectories."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        row_heights=[0.58, 0.42],
        specs=[[{"secondary_y": False}], [{"secondary_y": True}]],
    )
    if fc_df.empty:
        fig.update_layout(height=345)
        return fig

    cow_means = fc_df.groupby("cow")["forecast_composite_risk_score"].mean().sort_values(ascending=False)
    top_cows = cow_means.head(4).index.tolist()
    palette = ["#B91C1C", "#7C3AED", "#0284C7", "#0D9488"]
    for cow_id, clr in zip(top_cows, palette):
        sub = fc_df[fc_df["cow"] == cow_id].sort_values("horizon_hr")
        tag = " (No Collar)" if int(sub["has_wearables"].iloc[0]) == 0 and lang == "en" else (" (Sin Collar)" if int(sub["has_wearables"].iloc[0]) == 0 else "")
        fig.add_trace(
            go.Scatter(
                x=sub["dt"],
                y=sub["forecast_composite_risk_score"],
                mode="lines",
                name=f"{cow_id}{tag}",
                line=dict(color=clr, width=2.2),
            ),
            row=1,
            col=1,
        )

    env = fc_df[fc_df["cow"] == fc_df["cow"].iloc[0]].sort_values("horizon_hr")
    fig.add_trace(
        go.Scatter(
            x=env["dt"],
            y=env["outdoor_thi"],
            mode="lines",
            name="Forecast THI" if lang == "en" else "THI Pronóstico",
            line=dict(color="#1B4332", width=2.0),
        ),
        row=2,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=env["dt"],
            y=env["us_aqi"],
            mode="lines",
            name="Forecast US AQI" if lang == "en" else "US AQI Pronóstico",
            line=dict(color="#EA580C", width=1.9, dash="dot"),
        ),
        row=2,
        col=1,
        secondary_y=True,
    )

    title_txt = (
        "Live 48h Herd Vulnerability Projection (Top 4 Cows + THI / US AQI)"
        if lang == "en"
        else "Proyección 48h en Vivo de Vulnerabilidad del Hato (Top 4 Vacas + THI / AQI)"
    )
    fig.update_layout(
        title=dict(text=title_txt, font=dict(size=13.5)),
        height=345,
        margin=dict(l=42, r=42, t=42, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        template="plotly_white",
    )
    fig.update_yaxes(title_text="Risk (0–100)" if lang == "en" else "Riesgo (0–100)", range=[0, 100], row=1, col=1)
    fig.update_yaxes(title_text="THI", row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="US AQI", row=2, col=1, secondary_y=True)
    return fig


def build_teacher_student_14d_figure(
    wsd_df: pd.DataFrame,
    cow: str,
    head_key: str,
    highlight_date: str,
    lang: str = "en",
) -> go.Figure:
    """15-Day Daily Stage 1 Multi-Sensor Teacher vs Stage 2 Zero-Collar Camera Student + 90% Conformal Band."""
    sub = wsd_df[wsd_df["cow"] == cow].sort_values("date").copy()
    fig = go.Figure()
    if sub.empty:
        fig.update_layout(height=355)
        return fig

    head_map = {
        "composite_welfare": (
            "student_composite_welfare_score",
            "student_composite_welfare_lo90",
            "student_composite_welfare_hi90",
            "teacher_composite_welfare_score",
            "student_composite_welfare_score_with_milk",
            "0–100",
        ),
        "lameness": (
            "student_lameness_score",
            "student_lameness_score_lo90",
            "student_lameness_score_hi90",
            "teacher_lameness_score",
            None,
            "0–100",
        ),
        "activity_surge": (
            "student_activity_surge_score",
            "student_activity_surge_score_lo90",
            "student_activity_surge_score_hi90",
            "teacher_activity_surge_score",
            None,
            "0–100",
        ),
        "heat_strain": (
            "student_heat_strain_score",
            "student_heat_strain_score_lo90",
            "student_heat_strain_score_hi90",
            "teacher_heat_strain_score",
            None,
            "0–100",
        ),
        "rumination_drop": (
            "student_rumination_drop_score",
            "student_rumination_drop_score_lo90",
            "student_rumination_drop_score_hi90",
            "teacher_rumination_drop_score",
            "student_rumination_drop_score_with_milk",
            "0–100",
        ),
        "lethargy_milk": (
            "student_lethargy_milk_score",
            "student_lethargy_milk_score_lo90",
            "student_lethargy_milk_score_hi90",
            "teacher_lethargy_milk_score",
            "student_lethargy_milk_score_with_milk",
            "0–100",
        ),
        "rumination_min": (
            "student_rumination_min",
            "student_rumination_min_lo90",
            "student_rumination_min_hi90",
            "teacher_rumination_24h_eq_min",
            None,
            "min / d",
        ),
    }
    s_col, lo_col, hi_col, t_col, milk_col, unit_lbl = head_map.get(head_key, head_map["composite_welfare"])

    # Wildfire smoke window (Jul 24-25) & Peak Heat (Jul 27) shading
    fig.add_vrect(
        x0="2023-07-24",
        x1="2023-07-25",
        fillcolor="rgba(234, 88, 12, 0.11)",
        line_width=0,
        annotation_text="Smoke AQI 114–126" if lang == "en" else "Humo AQI 114–126",
        annotation_position="top left",
    )
    fig.add_vrect(
        x0="2023-07-26",
        x1="2023-07-28",
        fillcolor="rgba(217, 119, 6, 0.09)",
        line_width=0,
        annotation_text="Peak Heat THI >80" if lang == "en" else "Calor THI >80",
        annotation_position="top right",
    )

    if lo_col in sub.columns and hi_col in sub.columns:
        valid_band = sub.dropna(subset=[lo_col, hi_col])
        if not valid_band.empty:
            fig.add_trace(
                go.Scatter(
                    x=pd.concat([valid_band["date"], valid_band["date"][::-1]]),
                    y=pd.concat([valid_band[hi_col], valid_band[lo_col][::-1]]),
                    fill="toself",
                    fillcolor="rgba(13, 148, 136, 0.17)",
                    line=dict(color="rgba(0,0,0,0)"),
                    name="Camera 90% Conformal Band" if lang == "en" else "Banda Conformal 90% Cámara",
                    hoverinfo="skip",
                )
            )

    fig.add_trace(
        go.Scatter(
            x=sub["date"],
            y=sub[s_col],
            mode="lines+markers",
            name="Stage 2 Camera Student (Zero-Collar)" if lang == "en" else "Estudiante Etapa 2 (Solo Cámaras)",
            line=dict(color="#0D9488", width=2.7),
            marker=dict(size=7),
        )
    )

    if milk_col and milk_col in sub.columns and sub[milk_col].notna().any():
        fig.add_trace(
            go.Scatter(
                x=sub["date"],
                y=sub[milk_col],
                mode="lines+markers",
                name="Stage 2 Camera + Parlor Milk (Zero-Collar)" if lang == "en" else "Estudiante Cám. + Leche Sala",
                line=dict(color="#7C3AED", width=2.3, dash="dot"),
                marker=dict(size=6, symbol="square"),
            )
        )

    if t_col in sub.columns and sub[t_col].notna().any():
        obs_t = sub.dropna(subset=[t_col])
        t_lbl = (
            "Stage 1 Sensor Teacher (Wearables/Parlor)"
            if lang == "en"
            else "Maestro Etapa 1 (Sensores/Sala)"
        )
        fig.add_trace(
            go.Scatter(
                x=obs_t["date"],
                y=obs_t[t_col],
                mode="lines+markers",
                name=t_lbl,
                line=dict(color="#1B4332", width=2.3, dash="dash"),
                marker=dict(size=7, symbol="diamond"),
            )
        )

    if highlight_date in set(sub["date"]):
        fig.add_vline(x=highlight_date, line_color="#DC2626", line_width=1.8, line_dash="dot")

    has_w = bool(int(sub["has_wearables"].iloc[0]) == 1)
    tag_note = (
        "Collared L2CO Out-of-Cow Eval" if has_w else "Un-Collared Tag-Free Blinded Cow"
    ) if lang == "en" else ("Evaluación L2CO Con Sensores" if has_w else "Vaca Sin Collar (Inferencia Cegada)")
    fig.update_layout(
        title=dict(text=f"{cow} · 15-Day Distillation Trajectory ({tag_note})", font=dict(size=14)),
        yaxis_title=unit_lbl,
        height=360,
        margin=dict(l=42, r=18, t=46, b=32),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        template="plotly_white",
    )
    return fig


def build_teacher_student_hourly_figure(
    wsh_df: pd.DataFrame,
    cow: str,
    head_key: str,
    highlight_date: str,
    lang: str = "en",
) -> go.Figure:
    """360-Hour Hourly Stage 2 Camera Student vs. Stage 1 Sensor Teacher Trajectory."""
    sub = wsh_df[wsh_df["cow"] == cow].sort_values(["date", "hour"]).copy()
    fig = go.Figure()
    if sub.empty:
        fig.update_layout(height=355)
        return fig

    sub["ts_str"] = sub["date"] + " " + sub["hour"].astype(int).map(lambda h: f"{h:02d}:00")
    hr_map = {
        "composite_welfare": ("student_composite_welfare_hr", "teacher_composite_welfare_score", "0–100"),
        "lameness": ("student_lameness_hr", "teacher_lameness_score", "0–100"),
        "activity_surge": ("student_activity_surge_hr", "teacher_activity_surge_score", "0–100"),
        "heat_strain": ("student_heat_strain_hr", "teacher_heat_strain_score", "0–100"),
        "rumination_drop": ("student_rumination_drop_hr", "teacher_rumination_drop_score", "0–100"),
        "lethargy_milk": ("student_composite_welfare_hr", "teacher_composite_welfare_score", "0–100"),
        "rumination_min": ("student_rumination_min_hr", "teacher_rumination_rate60_min", "min / hr"),
    }
    s_col, t_col, unit_lbl = hr_map.get(head_key, hr_map["composite_welfare"])

    hw90_map = {
        "composite_welfare": 25.29,
        "lameness": 32.20,
        "activity_surge": 24.33,
        "heat_strain": 35.71,
        "rumination_drop": 32.84,
        "lethargy_milk": 25.29,
    }
    if head_key == "rumination_min" and "student_rumination_hr_lo90" in sub.columns:
        vb = sub.dropna(subset=["student_rumination_hr_lo90", "student_rumination_hr_hi90"])
        if not vb.empty:
            fig.add_trace(
                go.Scatter(
                    x=pd.concat([vb["ts_str"], vb["ts_str"][::-1]]),
                    y=pd.concat([vb["student_rumination_hr_hi90"], vb["student_rumination_hr_lo90"][::-1]]),
                    fill="toself",
                    fillcolor="rgba(13, 148, 136, 0.16)",
                    line=dict(color="rgba(0,0,0,0)"),
                    name="Hourly 90% Conformal CI" if lang == "en" else "IC Conformal Horario 90%",
                    hoverinfo="skip",
                )
            )
    elif s_col in sub.columns and head_key in hw90_map:
        vb = sub.dropna(subset=[s_col]).copy()
        if not vb.empty:
            hw = hw90_map[head_key]
            lo_s = (vb[s_col] - hw).clip(lower=0.0)
            hi_s = (vb[s_col] + hw).clip(upper=100.0)
            fig.add_trace(
                go.Scatter(
                    x=pd.concat([vb["ts_str"], vb["ts_str"][::-1]]),
                    y=pd.concat([hi_s, lo_s[::-1]]),
                    fill="toself",
                    fillcolor="rgba(13, 148, 136, 0.14)",
                    line=dict(color="rgba(0,0,0,0)"),
                    name="Hourly 90% Conformal CI" if lang == "en" else "IC Conformal Horario 90%",
                    hoverinfo="skip",
                )
            )

    fig.add_trace(
        go.Scatter(
            x=sub["ts_str"],
            y=sub[s_col],
            mode="lines",
            name="Hourly Camera Student" if lang == "en" else "Estudiante Horario Cámaras",
            line=dict(color="#0D9488", width=1.9),
        )
    )

    if t_col in sub.columns and sub[t_col].notna().any():
        obs = sub[sub["teacher_valid_hour_flag"] == 1].dropna(subset=[t_col])
        if not obs.empty:
            fig.add_trace(
                go.Scatter(
                    x=obs["ts_str"],
                    y=obs[t_col],
                    mode="lines",
                    name="Hourly Sensor Teacher" if lang == "en" else "Maestro Horario Sensores",
                    line=dict(color="#1B4332", width=1.5, dash="dot"),
                )
            )

    hi_ts = f"{highlight_date} 12:00"
    if hi_ts in set(sub["ts_str"]):
        fig.add_vline(x=hi_ts, line_color="#DC2626", line_width=1.6, line_dash="dot")

    fig.update_layout(
        title=dict(
            text=(
                f"{cow} · 360-Hour Continuous Camera Distillation (Jul 21–Aug 04)"
                if lang == "en"
                else f"{cow} · Destilación Continua de 360 Horas por Cámaras (21 Jul–04 Ago)"
            ),
            font=dict(size=14),
        ),
        yaxis_title=unit_lbl,
        height=355,
        margin=dict(l=42, r=18, t=45, b=32),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        template="plotly_white",
    )
    return fig


def build_ablation_progression_chart(wds_json: dict, lang: str = "en") -> go.Figure:
    """Plot 4-Block Incremental Barn-Basket Ablation AUROC across 5-Fold L2CO (C01-C10)."""
    ab = wds_json.get("ablation_table_5fold_l2co", {})
    blocks = [
        ("A_raw_camera_only", "A · Raw Camera Only" if lang == "en" else "A · Solo Cámara Cruda", "#94A3B8"),
        ("B_plus_barn_basket", "B · + Barn-Basket Routines" if lang == "en" else "B · + Rutinas Barn-Basket", "#0284C7"),
        ("C_welfare_camera_14d", "C · + Smoke/THI & Priors (14d Cam)" if lang == "en" else "C · + Humo/THI y Ciclo (Cám 14d)", "#0D9488"),
        ("D_welfare_camera_milk_14d", "D · + Parlor Milk (398% ROI)" if lang == "en" else "D · + Leche Sala (398% ROI)", "#7C3AED"),
    ]
    heads = [
        ("composite_welfare", "Composite Welfare" if lang == "en" else "Bienestar Compuesto"),
        ("lameness", "Hoof Comfort" if lang == "en" else "Confort Podal"),
        ("activity_surge", "Activity Surge" if lang == "en" else "Pico Actividad"),
        ("rumination_drop", "Rumination Drop" if lang == "en" else "Baja Rumia"),
        ("lethargy_milk", "Bunk / Milk Drop" if lang == "en" else "Comedero / Leche"),
    ]
    fig = go.Figure()
    for b_key, b_lbl, clr in blocks:
        if b_key not in ab:
            continue
        ys = [float(ab[b_key].get(h_key, {}).get("auroc", 0.0)) for h_key, _ in heads]
        fig.add_trace(
            go.Bar(
                name=b_lbl,
                x=[lbl for _, lbl in heads],
                y=ys,
                marker_color=clr,
                text=[f"{v:.3f}" for v in ys],
                textposition="outside",
            )
        )
    fig.add_hline(y=0.5, line_dash="dot", line_color="#64748B")
    fig.update_layout(
        barmode="group",
        title=dict(
            text=(
                "5-Fold Out-of-Cow (L2CO) Feature-Block Ablation AUROC (C01–C10, n=150 Cow-Days)"
                if lang == "en"
                else "Ablación Incremental de 4 Bloques fuera de Muestra (L2CO C01–C10, n=150)"
            ),
            font=dict(size=14),
        ),
        yaxis=dict(title="AUROC", range=[0.35, 1.12]),
        height=355,
        margin=dict(l=42, r=18, t=46, b=34),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        template="plotly_white",
    )
    return fig
