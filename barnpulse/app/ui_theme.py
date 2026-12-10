"""High-contrast agricultural UI theme and card helpers for BarnPulse."""
from __future__ import annotations

import html
import streamlit as st

PALETTE = {
    "bg": "#F6F7F2",
    "surface": "#FFFFFF",
    "surface_alt": "#EDF2EB",
    "primary": "#1B4332",
    "primary_mid": "#2D6A4F",
    "accent": "#0369A1",
    "warn": "#B45309",
    "warn_bg": "#FEF3C7",
    "alert": "#991B1B",
    "alert_bg": "#FEE2E2",
    "ok": "#166534",
    "ok_bg": "#DCFCE7",
    "border": "#CBD5E1",
    "text": "#0F172A",
    "muted": "#475569",
}


def inject_theme_css(field_mode: bool = False) -> None:
    """Inject responsive barn-friendly CSS, scaling contrast and touch targets in Field Mode."""
    base_font = "1.10rem" if field_mode else "0.97rem"
    card_border = "2.5px solid #0F172A" if field_mode else "1px solid #CBD5E1"
    card_shadow = "0 4px 10px rgba(15, 23, 42, 0.14)" if field_mode else "0 2px 6px rgba(15, 23, 42, 0.06)"
    btn_pad = "0.68rem 1.05rem" if field_mode else "0.42rem 0.80rem"
    btn_font = "1.04rem" if field_mode else "0.90rem"
    bg_color = "#FFFFFF" if field_mode else PALETTE["bg"]

    css = f"""
    <style>
      .stApp {{
        background-color: {bg_color};
        color: {PALETTE["text"]};
        font-size: {base_font};
      }}
      [data-testid="stSidebar"] {{
        background-color: #EEF2EC;
        border-right: 1px solid #CBD5E1;
      }}
      .stButton > button, .stDownloadButton > button {{
        padding: {btn_pad};
        font-size: {btn_font};
        font-weight: 600;
        border-radius: 8px;
        border: {card_border};
      }}
      .bp-hero {{
        background: linear-gradient(135deg, #1B4332 0%, #2D6A4F 65%, #1E3A5F 100%);
        color: #FFFFFF;
        padding: 1.05rem 1.35rem;
        border-radius: 12px;
        margin-bottom: 0.9rem;
        border: { "2.5px solid #0F172A" if field_mode else "1px solid #1B4332" };
      }}
      .bp-hero h1 {{
        margin: 0 0 0.2rem 0;
        font-size: {"1.85rem" if field_mode else "1.60rem"};
        font-weight: 800;
        letter-spacing: -0.01em;
        color: #FFFFFF;
      }}
      .bp-hero-sub {{
        font-size: {"1.03rem" if field_mode else "0.92rem"};
        color: #E2E8F0;
        margin: 0;
      }}
      .bp-cooling-banner {{
        background: #EFF6FF;
        border: { "2.5px solid #0369A1" if field_mode else "1.5px solid #7DD3FC" };
        border-left: 7px solid #0369A1;
        border-radius: 10px;
        padding: 0.85rem 1.1rem;
        margin-bottom: 0.95rem;
      }}
      .bp-cooling-banner.cool-ok {{
        background: #F0FDF4;
        border-color: #166534;
        border-left-color: #166534;
      }}
      .bp-card {{
        background: #FFFFFF;
        border: {card_border};
        border-radius: 11px;
        padding: {"1.0rem 1.05rem" if field_mode else "0.82rem 0.95rem"};
        margin-bottom: 0.78rem;
        box-shadow: {card_shadow};
      }}
      .bp-card.prio-high {{ border-left: 7px solid #B91C1C; }}
      .bp-card.prio-med  {{ border-left: 7px solid #D97706; }}
      .bp-card.prio-low  {{ border-left: 7px solid #0369A1; }}
      .bp-card-head {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.4rem;
        margin-bottom: 0.45rem;
      }}
      .bp-cow-title {{
        font-size: {"1.28rem" if field_mode else "1.12rem"};
        font-weight: 800;
        color: #0F172A;
      }}
      .bp-badge {{
        display: inline-block;
        padding: 0.16rem 0.52rem;
        border-radius: 999px;
        font-size: {"0.86rem" if field_mode else "0.77rem"};
        font-weight: 700;
        line-height: 1.3;
        border: 1px solid rgba(15, 23, 42, 0.15);
      }}
      .bp-badge-high {{ background: #FEE2E2; color: #991B1B; }}
      .bp-badge-med  {{ background: #FEF3C7; color: #92400E; }}
      .bp-badge-low  {{ background: #E0F2FE; color: #075985; }}
      .bp-badge-ok   {{ background: #DCFCE7; color: #166534; }}
      .bp-badge-neutral {{ background: #F1F5F9; color: #334155; }}
      .bp-badge-dnb  {{ background: #7F1D1D; color: #FFFFFF; border-color: #450A0A; }}
      .bp-attr-wrap {{
        margin: 0.42rem 0 0.50rem 0;
      }}
      .bp-attr-labels {{
        display: flex;
        justify-content: space-between;
        font-size: {"0.86rem" if field_mode else "0.78rem"};
        font-weight: 600;
        color: #334155;
        margin-bottom: 0.18rem;
      }}
      .bp-attr-bar {{
        width: 100%;
        height: {"12px" if field_mode else "9px"};
        background: #E2E8F0;
        border-radius: 999px;
        overflow: hidden;
        display: flex;
      }}
      .bp-attr-weather {{ background: #0284C7; height: 100%; }}
      .bp-attr-cow     {{ background: #DC2626; height: 100%; }}
      .bp-why-box {{
        font-size: {"0.98rem" if field_mode else "0.89rem"};
        color: #1E293B;
        margin: 0.35rem 0;
        line-height: 1.4;
      }}
      .bp-action-box {{
        background: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-radius: 7px;
        padding: 0.45rem 0.62rem;
        margin-top: 0.35rem;
        font-size: {"0.97rem" if field_mode else "0.88rem"};
        font-weight: 700;
        color: #0F172A;
      }}
      .bp-guardrail-box {{
        background: #FEF2F2;
        border: 1.5px solid #DC2626;
        border-radius: 7px;
        padding: 0.44rem 0.62rem;
        margin-top: 0.35rem;
        font-size: {"0.95rem" if field_mode else "0.86rem"};
        font-weight: 700;
        color: #7F1D1D;
      }}
      .bp-meta-row {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.35rem;
        margin-top: 0.35rem;
      }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def badge(text: str, kind: str = "neutral") -> str:
    """Return an escaped HTML pill badge."""
    safe = html.escape(str(text))
    return f'<span class="bp-badge bp-badge-{kind}">{safe}</span>'


def render_cow_card_html(
    rank: int,
    cow: str,
    score: float,
    confidence_label: str,
    confidence_kind: str,
    weather_pct: float,
    cow_pct: float,
    lifecycle_pills: list[tuple[str, str]],
    why_text: str,
    action_text: str,
    guardrail_text: str | None = None,
    missing_note: str | None = None,
    est_min_label: str | None = None,
    weather_label: str = "Herd Weather",
    cow_label: str = "Individual Cow",
    score_label: str = "Score",
) -> str:
    """Render a self-contained HTML triage card for one cow."""
    prio_cls = "prio-high" if score >= 65 else ("prio-med" if score >= 35 else "prio-low")
    score_kind = "high" if score >= 65 else ("med" if score >= 35 else "low")

    w_pct = max(0.0, min(100.0, float(weather_pct)))
    c_pct = max(0.0, min(100.0, float(cow_pct)))
    total = w_pct + c_pct
    if total > 0:
        w_bar = 100.0 * w_pct / total
        c_bar = 100.0 * c_pct / total
    else:
        w_bar, c_bar = 50.0, 50.0

    pills_html = "".join(badge(lbl, kind) for lbl, kind in lifecycle_pills if lbl)
    if missing_note:
        pills_html += badge(missing_note, "med")
    if est_min_label:
        pills_html += badge(est_min_label, "neutral")

    guardrail_html = ""
    if guardrail_text:
        guardrail_html = f'<div class="bp-guardrail-box">{html.escape(guardrail_text)}</div>'

    return f"""
    <div class="bp-card {prio_cls}">
      <div class="bp-card-head">
        <div class="bp-cow-title">#{int(rank)} · {html.escape(cow)}</div>
        <div>
          {badge(f"{score_label}: {score:.0f}/100", score_kind)}
          {badge(confidence_label, confidence_kind)}
        </div>
      </div>
      <div class="bp-meta-row">{pills_html}</div>
      <div class="bp-attr-wrap">
        <div class="bp-attr-labels">
          <span>{html.escape(weather_label)}: {w_pct:.0f}%</span>
          <span>{html.escape(cow_label)}: {c_pct:.0f}%</span>
        </div>
        <div class="bp-attr-bar">
          <div class="bp-attr-weather" style="width:{w_bar:.1f}%"></div>
          <div class="bp-attr-cow" style="width:{c_bar:.1f}%"></div>
        </div>
      </div>
      <div class="bp-why-box">{html.escape(why_text)}</div>
      {guardrail_html}
      <div class="bp-action-box">{html.escape(action_text)}</div>
    </div>
    """
