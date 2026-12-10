#!/usr/bin/env python3
"""16 - HerdStart: a weather-app-style screen for the barn.

  Barn now (like "Current weather")  | Live barn cameras (like the map panel)
  Daily strip (like the 7-day cards): heat + milk at risk per day
  Hourly (chips Overview / Heat / Body temp / Resting / Water; Chart or List)
  Alert pop-up in the corner (like the "Add to device?" pop-up) + full alert list
  Alert colours: 🔴 urgent (cow in heat / timed AI) · 🟠 soon (overheated / very hot, feet) · 🟡 later · 🔵 breeding groups
    (click one to see those cows with their photos - results/19_cow_photos from step 19)
  Next 3 days: red-alert risk per day from the weather + how to prevent today's reds
  Cow profile: photo, breeding status (health records), heat sensitivity, lameness history,
    time at feed bunk / trough (team zone code, step 20)

Launch:  bash scripts/16_run_app.sh
Reads results/ (steps 03-05, 13, 14) and the outdoor weather files; writes only
results/16_feedback.csv and results/16_settings.json (farmer settings). Camera replay exists for 25 Jul 12:00-15:00 (step 14).
Previous version: scripts/old/16_app_v1.py
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BASE = Path(__file__).resolve().parents[1]
RES = BASE / "results"
WEATHER = BASE / "mmcows/sensor_data/main_data/weather"
FRAMES = RES / "14_replay_frames"
FEEDBACK = RES / "16_feedback.csv"
CAMERA_DAY = "2023-07-25"
PHOTOS = RES / "19_cow_photos"
TEAM_DAILY = BASE / "team_repo/CDA_2026-main/data/processed/mmcows_daily.csv"
HEALTH = BASE / "mmcows/sensor_data/sub_data/health_records"
THI0, THI_HOT = 68.0, 72.0
ICON = {"BARN": "🌡️", "HOT": "🔥", "REST": "🛏️", "WATER": "💧", "FEED": "🌾"}
WHAT = {"BARN": "Barn heat", "HOT": "Overheating", "REST": "Not resting", "WATER": "Water",
        "FEED": "Not eating"}

st.set_page_config(page_title="HerdStart", page_icon="🐄", layout="wide")

# ------------------------------------------------------------------ themes
THEMES = {
    "🌾 Farm": dict(bg="#f7f3ea", card="#fffdf8", line="#e6dccb", accent="#6b8f5e",
                   alert="#b8643c", warm="#c9a24a", ink="#3b3a30", mute="#857d6d",
                   chip="#ece4d4", font="Georgia,serif"),
    "🌤 Weather": dict(bg="linear-gradient(160deg,#2b2a4a,#3d3566)", card="rgba(255,255,255,.07)",
                      line="rgba(255,255,255,.10)", accent="#ffd23f", alert="#ff7a59",
                      warm="#ffb84d", ink="#f2f1fa", mute="#b9b6d3", chip="rgba(255,255,255,.10)",
                      font="'Segoe UI',Arial,sans-serif"),
    "☁️ Clean light": dict(bg="#ffffff", card="#f6f7f9", line="#e3e6ea", accent="#2e7d32",
                          alert="#d32f2f", warm="#f0a400", ink="#1f2328", mute="#6a737d",
                          chip="#eceff3", font="'Helvetica Neue',Arial,sans-serif"),
    "🌙 Dark": dict(bg="#121417", card="#1c2026", line="#2c323a", accent="#4caf50",
                   alert="#ff6b4a", warm="#ffb020", ink="#e8eaed", mute="#9aa0a6",
                   chip="#2a3038", font="'Helvetica Neue',Arial,sans-serif"),
}
for _k in ("theme", "fsize", "tabsize", "hour", "cow", "since", "day"):
    if _k in st.session_state:                 # widget lives on ⚙️ Settings only: keep its value
        st.session_state[_k] = st.session_state[_k]
T = THEMES[st.session_state.get("theme", "🌾 Farm")]
TEXT_SIZES = {"Small": 14, "Normal": 16, "Large": 18, "Extra large": 20}      # px per rem
TAB_LABELS = {"Small": .58, "Normal": .66, "Large": .8, "Icons only": 0}      # phone tab bar
FS = TEXT_SIZES.get(st.session_state.get("fsize", "Normal"), 16)
TL = TAB_LABELS.get(st.session_state.get("tabsize", "Small"), .58)


def _time_pick(where):
    """Hour of the day being viewed (replaces the old time slider) - lives in ⚙️ Settings."""
    if st.session_state.get("day") == TODAY:
        return
    hrs = sorted(int(x) for x in H.loc[H.date == st.session_state.day, "hour"].unique())
    if not hrs:
        return
    if st.session_state.get("hour") not in hrs:
        st.session_state.hour = 15 if 15 in hrs else hrs[-1]
    where.selectbox("🕒 Time of day", hrs, key="hour", format_func=lambda x: f"{x:02d}:00")


def _text_pick(where):
    """Text size for the whole app + size of the phone tab-bar labels (⚙️ / 🎨 menu)."""
    st.session_state.setdefault("fsize", "Normal")
    st.session_state.setdefault("tabsize", "Small")
    where.select_slider("Text size", list(TEXT_SIZES), key="fsize")
    where.radio("Tab labels", list(TAB_LABELS), key="tabsize", horizontal=True)


st.markdown(f"""<style>
html{{font-size:{FS}px}}
details.tip{{margin:0 0 6px}}
details.tip summary{{list-style:none;display:inline-flex;align-items:center;justify-content:center;
  width:22px;height:22px;border-radius:50%;border:1.5px solid {T['mute']};color:{T['mute']};
  font:italic 700 .78rem Georgia,serif;cursor:pointer;user-select:none}}
details.tip summary::-webkit-details-marker{{display:none}}
details.tip[open] summary{{background:{T['accent']};border-color:{T['accent']};color:#fff}}
details.tip div{{font-size:.82rem;color:{T['mute']};background:{T['chip']};border-radius:10px;
  padding:8px 10px;margin-top:5px;line-height:1.4}}
.stApp{{background:{T['bg']};color:{T['ink']}}}
.stApp p,.stApp label,.stApp span,.stApp li,.stMarkdown{{color:{T['ink']}}}
.block-container{{padding-top:1rem;max-width:1450px}}
h1,h2,h3,h4{{color:{T['ink']} !important;font-family:{T['font']}}}
.card{{background:{T['card']};border:1px solid {T['line']};border-radius:16px;padding:16px 20px;
      margin-bottom:10px}}
.label{{color:{T['mute']} !important;font-size:.85rem;margin:0}}
.hero{{font-size:4rem;font-weight:700;line-height:1;margin:6px 0 0;font-family:{T['font']}}}
.cond{{font-size:1.4rem;font-weight:600;margin:4px 0 12px}}
.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px 18px}}
.grid div{{font-size:.82rem;color:{T['mute']}}}
.grid b{{display:block;font-size:1.15rem;color:{T['ink']}}}
.day{{background:{T['card']};border:1px solid {T['line']};border-radius:14px;padding:10px 12px;
     text-align:center;min-height:128px}}
.day.sel{{border:2px solid {T['accent']}}}
.day .d{{font-size:.85rem;color:{T['mute']}}}
.day .i{{font-size:1.9rem;margin:2px 0}}
.day .hi{{font-weight:700;font-size:1.05rem}}
.day .kg{{font-size:.8rem;color:{T['alert']}}}
.note{{background:{T['card']};border-top:1px solid {T['line']};padding:8px 12px;
      border-radius:0 0 12px 12px;font-size:.92rem}}
.alert{{background:{T['card']};border:1px solid {T['line']};border-left:6px solid {T['alert']};
       border-radius:12px;padding:9px 13px;margin:7px 0}}
.alert.barn{{border-left-color:{T['warm']}}}
.popup{{position:fixed;right:24px;bottom:24px;width:340px;z-index:999;background:{T['card']};
       backdrop-filter:blur(8px);border:1px solid {T['line']};border-left:6px solid {T['alert']};
       border-radius:16px;padding:14px 18px;box-shadow:0 8px 24px rgba(0,0,0,.25);color:{T['ink']}}}
.popup .t{{font-size:.8rem;color:{T['mute']}}}
div.stButton>button{{border-radius:20px;border:1px solid {T['line']};background:{T['chip']};
                    color:{T['ink']}}}
div.stButton>button:hover{{border-color:{T['accent']};color:{T['accent']}}}
div.stButton>button[data-testid="baseButton-primary"],div.stButton>button[kind="primary"]{{
  background:{T['accent']};border-color:{T['accent']};color:#fff;font-weight:600}}
div.stButton>button[data-testid="baseButton-primary"] p{{color:#fff !important}}
div[role="radiogroup"] label{{background:{T['chip']};border-radius:20px;padding:4px 14px;margin-right:6px}}
div[data-testid="stExpander"]{{background:{T['card']};border-radius:14px}}
button[title="View fullscreen"],button[data-testid="StyledFullScreenButton"]{{display:none !important}}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data
def csv(name):
    f = RES / name
    return pd.read_csv(f) if f.exists() else None


def num(x):
    try:
        return float(str(x).split()[0])
    except ValueError:
        return np.nan


@st.cache_data(ttl=30)
def load():
    return dict(thi=csv("05_daily_thi.csv"), model=csv("13_milk_heat_model.csv"),
                sens=csv("13_cow_milk_sensitivity.csv"), peak=csv("13_peak_window.csv"),
                wear_alerts=csv("13_alert_log.csv"), cam_alerts=csv("14_camera_alerts.csv"),
                replay=csv("14_replay_index.csv"))


@st.cache_data
def hourly_barn():
    """Per date x hour: barn THI/temp/RH + how the 10 sensor cows are doing."""
    mf = pd.read_parquet(RES / "03_minute_features.parquet",
                         columns=["cow", "minute", "date", "hour", "THI", "pen_temp", "pen_rh",
                                  "cbt_C", "ankle_lying"])
    pr = pd.read_parquet(RES / "04_minute_predictions.parquet",
                         columns=["cow", "minute", "pred_behavior"])
    df = mf.merge(pr, on=["cow", "minute"], how="left")
    df["cbt"] = df.cbt_C.where(df.cbt_C.between(37.5, 42))
    df["drinking"] = (df.pred_behavior == "drinking").astype(float)
    df["standing"] = (df.pred_behavior == "standing").astype(float)
    h = df.groupby(["date", "hour"]).agg(THI=("THI", "mean"), barn_C=("pen_temp", "mean"),
                                         rh=("pen_rh", "mean"), body_C=("cbt", "mean"),
                                         lying_pct=("ankle_lying", "mean"),
                                         water_pct=("drinking", "mean"),
                                         standing_pct=("standing", "mean")).reset_index()
    for c in ["lying_pct", "water_pct", "standing_pct"]:
        h[c] *= 100
    return h


@st.cache_data
def outdoor():
    rows = []
    for f in sorted(WEATHER.glob("*.xlsx")):
        date = pd.to_datetime(f.stem, format="%m_%d_%Y")
        w = pd.read_excel(f)
        w["dt"] = date + pd.to_timedelta(w.Time.astype(str))
        w["out_C"] = (w.Temperature.map(num) - 32) / 1.8
        w["wind_kmh"] = w.Speed.map(num) * 1.609
        rows.append(w[["dt", "out_C", "wind_kmh"]])
    w = pd.concat(rows)
    w["date"], w["hour"] = w.dt.dt.strftime("%Y-%m-%d"), w.dt.dt.hour
    return w.groupby(["date", "hour"])[["out_C", "wind_kmh"]].mean().reset_index()


@st.cache_data
def hourly_cow():
    """Per date x hour x cow, + 'her normal' = her mean at that hour on PREVIOUS days."""
    mf = pd.read_parquet(RES / "03_minute_features.parquet",
                         columns=["cow", "minute", "date", "hour", "cbt_C", "ankle_lying"])
    pr = pd.read_parquet(RES / "04_minute_predictions.parquet",
                         columns=["cow", "minute", "pred_behavior"])
    df = mf.merge(pr, on=["cow", "minute"], how="left")
    df["cbt"] = df.cbt_C.where(df.cbt_C.between(37.5, 42))
    for b in ["drinking", "feeding", "standing"]:
        df[b] = (df.pred_behavior == b).astype(float)
    h = df.groupby(["cow", "date", "hour"]).agg(
        body_C=("cbt", "mean"), lying_pct=("ankle_lying", "mean"), water_pct=("drinking", "mean"),
        feeding_pct=("feeding", "mean"), standing_pct=("standing", "mean")).reset_index()
    h["src"] = "sensors"
    # camera-only cows (C11-C16) on the camera afternoon
    cs = RES / "14_camera_status.parquet"
    if cs.exists():
        c = pd.read_parquet(cs)
        t = pd.to_datetime(c.ts, unit="s", utc=True).dt.tz_convert("America/Chicago")
        c["date"], c["hour"] = t.dt.strftime("%Y-%m-%d"), t.dt.hour
        for b, col in [("lying", "lying_pct"), ("drinking", "water_pct"),
                       ("feeding", "feeding_pct"), ("standing", "standing_pct")]:
            c[col] = (c.behavior == b).astype(float)
        cc = c.groupby(["cow", "date", "hour"])[["lying_pct", "water_pct", "feeding_pct",
                                                 "standing_pct"]].mean().reset_index()
        cc = cc[~cc.cow.isin(h.cow.unique())]
        cc["body_C"], cc["src"] = np.nan, "camera"
        h = pd.concat([h, cc], ignore_index=True)
    for col in ["lying_pct", "water_pct", "feeding_pct", "standing_pct"]:
        h[col] *= 100
    h = h.sort_values(["cow", "hour", "date"])
    for col in ["body_C", "lying_pct", "water_pct", "feeding_pct"]:
        h[f"{col}_normal"] = (h.groupby(["cow", "hour"])[col]
                              .transform(lambda x: x.shift(1).expanding(min_periods=2).mean()))
        h[f"{col}_sd"] = (h.groupby(["cow", "hour"])[col]
                          .transform(lambda x: x.shift(1).expanding(min_periods=2).std()))
    return h


@st.cache_data
def cow_milk():
    m = csv("05_milk_all16.csv").sort_values(["cow", "date"])
    m["milk_normal"] = m.groupby("cow").milk_kg.transform(
        lambda x: x.shift(1).rolling(7, min_periods=3).mean())
    return m


@st.cache_data
def detections():
    """Camera boxes per frame (for highlighting one cow)."""
    import zipfile
    rows = []
    with zipfile.ZipFile(BASE / "mmcows/pred_labels.zip") as z:
        for name in z.namelist():
            if not name.endswith(".txt"):
                continue
            ts = int(name.split("/")[-1].split("_")[0])
            if not (1690304380 <= ts <= 1690315200):
                continue
            cam = int(name.split("/")[-2].split("_")[1])
            for line in z.read(name).decode().splitlines():
                p_ = line.split()
                if len(p_) >= 6:
                    rows.append((ts, cam, f"C{int(float(p_[0])):02d}", *map(float, p_[1:5])))
    return pd.DataFrame(rows, columns=["ts", "cam", "cow", "xc", "yc", "w", "h"])


D = load()
if any(D[k] is None for k in ["thi", "model", "sens", "peak", "wear_alerts"]):
    st.error("Results missing - run the pipeline first: bash scripts/15_submit_pipeline.sh")
    st.stop()
H = hourly_barn().merge(outdoor(), on=["date", "hour"], how="left")
slope = float(D["model"].kg_per_THI.iloc[0])
n_cows = len(D["sens"])
pk = D["peak"].iloc[0]
thi = D["thi"].set_index("date")
days_all = list(thi.index)
days = [d for d in thi.index if thi.loc[d, "n_min_thi"] >= 0.9 * 1440]
st.session_state.setdefault("day", "2023-07-27" if "2023-07-27" in days else
                            CAMERA_DAY if CAMERA_DAY in days else days[0])


# ------------------------------------------------------------------ farmer settings
import json

CFG_FILE = RES / "16_settings.json"
DEFAULTS = dict(cbt_thr=39.2, cbt_min=45, rest_pct=50, water_h=6, thi_hot=72.0,
                z_amber=1.0, z_red=2.0, quiet_from=22, quiet_to=5, muted=[],
                technical=False, fans="Auto", fans_thi=70.0, soakers="Auto", soakers_thi=75.0,
                use_sig=True, sig_alpha=0.05, sig_win=2, herd_adj=True, n_base=7,
                persist_h=2, severe_c=39.5, watch_z=1.5, lying_buzz=False, remind_h=3,
                default_panel="📹 Camera", recheck_days=60, notify_mode="Herd %", herd_pct=20,
                severe_always=True, summary_h=6, gate="Door 5", gate_auto=True, gate_h=5,
                auto_ok={}, cool_ask=False, fever_h=3, outbreak_pct=20, faults={},
                location="Champaign County, IL", my_vet="", my_vet_phone="",
                farm_lat=40.14, farm_lon=-88.20, nws_live=True, emerg={},
                auto_vet=True, vet_min=3, auto_heat=True, auto_dry=True, last_seen=None,
                labor_rate=18.0, open_day_cost=4.0, cool_kg=1.5)
if "cfg" not in st.session_state:
    cfg_ = dict(DEFAULTS)
    try:
        cfg_.update(json.loads(CFG_FILE.read_text()))
    except Exception:
        pass
    st.session_state.cfg = cfg_
# settings added after a session started (or missing from an old settings file) get defaults
st.session_state.cfg = {**DEFAULTS, **st.session_state.cfg}
if not st.session_state.cfg.get("price_unit_fixed"):
    _c = st.session_state.cfg
    if _c.get("mkt_unit") == "litre":            # old box said $/cwt but showed litres
        for _k in ("my_milk_price", "my_feed_cost"):
            if 0 < float(_c.get(_k, 0) or 0) < 2:
                _c[_k] = float(_c[_k]) * 44.0
    _c["price_unit_fixed"] = True
CFG = st.session_state.cfg

# ---- ← Back: every change of tab / page / day / opened item is remembered, newest last
NAV_KEYS = ("ptab", "page", "day", "ask_open", "panel", "plan_sel", "cow_sel", "home_sec", "ins_sel")


def _nav_now():
    return {k: st.session_state.get(k) for k in NAV_KEYS}


st.session_state.setdefault("page", "🏠 Overview")
_nav_hist = st.session_state.setdefault("nav_hist", [])
if st.session_state.pop("_nav_back", False):
    pass
elif "_nav_last" in st.session_state and (
        any(st.session_state["_nav_last"].get(k) is not None
            and st.session_state["_nav_last"].get(k) != v for k, v in _nav_now().items())
        or any(_nav_now().get(k) and not st.session_state["_nav_last"].get(k)
               for k in ("ask_open", "plan_sel", "cow_sel", "home_sec", "ins_sel"))):
    _nav_hist.append(st.session_state["_nav_last"])
    del _nav_hist[:-20]
st.session_state["_nav_last"] = _nav_now()


def nav_back():
    if st.session_state.get("nav_hist"):
        prev = st.session_state.nav_hist.pop()
        st.session_state.update({k: v for k, v in prev.items() if v is not None})
        for k, v in prev.items():
            if v is None and k in ("ask_open", "plan_sel", "cow_sel", "home_sec", "ins_sel"):
                st.session_state[k] = False if k == "ask_open" else None
        st.session_state["_nav_back"] = True


def at_home():
    """True on the front screen (Home, nothing opened) - no ← there."""
    ss = st.session_state
    if ss.get("page", "🏠 Overview") != "🏠 Overview" or ss.get("home_sec") or ss.get("ask_open"):
        return False
    return ss.get("ptab") in (None, "🏠\nHome")


def page_back():
    """← from Settings / Rules / Sensors: one step back, and never stuck on the same page."""
    cur_ = st.session_state.get("page")
    nav_back()
    if st.session_state.get("page") == cur_:
        st.session_state["page"] = "🏠 Overview"


def tip(text, *_, **__):
    """ⓘ button: the explanation stays hidden until the farmer taps it."""
    import html as _h
    import re as _re
    t = _h.escape(str(text)).replace("$", "&#36;").replace("\n", "<br>")
    t = _re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = _re.sub(r"`(.+?)`", r"<code>\1</code>", t)
    st.markdown(f"<details class='tip'><summary title='What is this?'>i</summary>"
                f"<div>{t}</div></details>", unsafe_allow_html=True)
THI_HOT = float(CFG["thi_hot"])

# ---- 📦 which data this farm has: every feature switches on/off from this list
DATA_SOURCES = {
    "milk": "🥛 Milking parlor records (daily kg per cow)",
    "health": "📋 Health & breeding records",
    "barn": "🌡️ Barn temperature/humidity sensors",
    "bolus": "💊 Body-temperature boluses (optional wearable)",
    "collar": "🦒 Neck collars (optional wearable)",
    "ankle": "🦶 Ankle / leg tags (optional wearable)",
    "uwb": "📍 Location tags (optional wearable)",
    "camera": "📹 Barn cameras",
    # assumed / planned - not in the MmCows data, so they unlock no real numbers in this demo
    "rfid": "🏷️ RFID ear tags (official US dairy EID since Nov 2024)",
    "thermal": "🌡️📷 Thermal cameras (planned - not in this dataset)",
}
PLANNED = {"rfid", "thermal"}
REAL_SOURCES = [k for k in DATA_SOURCES if k not in PLANNED]
CAMERA_FIRST = ["camera", "barn", "milk", "health"]
PRESETS = {"📷 Camera-first (recommended): cameras + barn + parlor + records": CAMERA_FIRST,
           "Everything (this farm, incl. wearables)": REAL_SOURCES,
           "📷 Camera + weather": ["camera"],
           "📷 Camera + RFID + milk": ["camera", "rfid", "milk"],
           "📷 Camera + RFID + thermal + milk (pitch)": ["camera", "rfid", "thermal", "milk"],
           "Milk only": ["milk"],
           "Milk + records": ["milk", "health"],
           "Milk + cameras": ["milk", "camera"],
           "Milk + records + cameras": ["milk", "health", "camera"],
           "Wearables, no cameras": ["milk", "health", "barn", "bolus", "collar", "ankle", "uwb"]}
SRC = set(CFG.get("sources", CAMERA_FIRST))


def has(*keys):
    """True if the farm has ANY of these data sources."""
    return any(k in SRC for k in keys)


# feature -> data it needs (any of) ; [] = always (free weather forecast)
FEATURES = [
    ("🌤️ Heat forecast, 3-day overheating risk, cooling To-do, daily summary", []),
    ("🥛 Milk per cow vs her usual + 🥛 milk-drop alerts", ["milk"]),
    ("📈 Tomorrow's pen milk from the weather (heat → milk loss)", ["milk"]),
    ("🌡️ Measured barn heat (otherwise estimated from the weather, r = 0.99)", ["barn"]),
    ("🥵 Overheating alerts per cow (body temperature)", ["bolus"]),
    ("🛏️ Lying / resting alerts", ["ankle"]),
    ("🚶 Walking: 💕 heat signs (breeding) and 🦶 feet signs", ["uwb"]),
    ("🌾💧 Time at feed bunk and water trough", ["uwb", "camera"]),
    ("🧠 Behaviour per minute (eating, drinking, lying, standing)", ["collar", "camera"]),
    ("🦶 Lameness watch", ["ankle"]),
    ("💕 Breeding groups, timed AI, preg checks, lactation groups", ["health"]),
    ("📹 Live camera, follow a cow, camera alerts", ["camera"]),
    ("🌅 Morning watchlist (each cow vs her last week)", ["uwb", "ankle", "camera"]),
    ("📡 Sensors page per cow", ["bolus", "collar", "ankle", "uwb", "camera"]),
    ("🏷️ Camera cow-ID anchored by RFID readers at the parlour / feed gates (no per-farm ID "
     "model to train) · planned", ["rfid"]),
    ("🤒 Fever / overheating per cow from eye-udder skin temperature · planned, needs "
     "validation (thermal tracks core temperature only moderately)", ["thermal"]),
]


if not has("barn"):
    # no barn sensors: barn THI = outdoor THI (NRC formula) + the mean barn-outdoor offset
    # learned in step 11 (barn vs outdoor r = 0.99) - exactly what the forecast page does
    try:
        _wr = pd.read_csv(RES / "11_weather_forecast_rule.csv").set_index("item").value
        _off = float(_wr.get("mean barn - outdoor THI (hourly)", 0.8))
    except Exception:
        _off = 0.8
    _tf = H.out_C * 1.8 + 32
    _est = _tf - (0.55 - 0.0055 * H.rh) * (_tf - 58) + _off
    H["THI"] = _est.fillna(H.THI)
    _g = H.groupby("date").THI
    thi = thi.assign(thi_max=_g.max().reindex(thi.index).fillna(thi.thi_max),
                     thi_mean=_g.mean().reindex(thi.index).fillna(thi.thi_mean),
                     thi_min=_g.min().reindex(thi.index).fillna(thi.thi_min))


def data_popover(col, inline=False):
    box = (st.expander(f"📦 Data ({len(SRC - PLANNED)}/{len(REAL_SOURCES)}{' +🧪' if SRC & PLANNED else ''})") if inline else
           col.popover(f"📦 Data ({len(SRC - PLANNED)}/{len(REAL_SOURCES)}{' +🧪' if SRC & PLANNED else ''})", use_container_width=True))
    with box:
        st.markdown("**What data does this farm have?** HerdStart shows only what it can "
                    "support.")
        pre = st.selectbox("Quick pick", ["—"] + list(PRESETS), key="src_preset")
        if pre != "—" and st.button(f"Use '{pre}'", use_container_width=True):
            save_cfg({"sources": PRESETS[pre]}); st.rerun()
        pick = [k for k, lab in DATA_SOURCES.items()
                if st.checkbox(lab, k in SRC, key=f"src_{k}")]
        if set(pick) != SRC and st.button("💾 Apply", type="primary", use_container_width=True):
            save_cfg({"sources": pick}); st.rerun()
        st.markdown("**What you get**")
        for f_, need_ in FEATURES:
            if not need_ or has(*need_):
                st.markdown(f"{'🧪' if set(need_) <= PLANNED and need_ else '✅'} {f_}")
        if SRC & PLANNED:
            tip("🧪 = assumed hardware, not in the MmCows data: shown for the pitch, "
                       "no real numbers behind it in this demo.")
        locked = [(f_, need_) for f_, need_ in FEATURES if need_ and not has(*need_)]
        if locked:
            st.markdown("**Add data to unlock**")
            for f_, need_ in locked:
                st.markdown(f"🔒 {f_} <span class='label'>← add "
                            + " or ".join(DATA_SOURCES[k].split(" (")[0] for k in need_)
                            + "</span>", unsafe_allow_html=True)


def save_cfg(new):
    st.session_state.cfg = {**st.session_state.cfg, **new}
    try:
        CFG_FILE.write_text(json.dumps(st.session_state.cfg, indent=1))
    except Exception:
        pass


FC_FILE = RES / "25_forecast_barn_thi.csv"      # step 25: forecasts really issued in 2023


@st.cache_data
def _fc_table():
    try:
        return pd.read_csv(FC_FILE)
    except Exception:
        return None


def fc_thi(d, lead=1):
    """Barn THI per hour for day d as FORECAST lead days before (Open-Meteo previous runs,
    step 25), or None when step 25 has not been run - then tomorrow falls back to the real
    barn reading (hindsight, labelled as such)."""
    t = _fc_table()
    if t is None:
        return None
    g = t[(t.date == d) & (t.lead_days == lead)]
    return g.set_index("hour").thi_fc if len(g) else None


def fc_label():
    return "forecast issued the day before" if _fc_table() is not None else \
        "real barn reading (run step 25 for real forecasts)"


def cooling_plan(d):
    """Automatic fans/soakers the forecast says will run on day d: [(label, start, end)].
    Uses the forecast issued the day before (step 25) when available."""
    f_ = fc_thi(d)
    t_ = f_.dropna() if f_ is not None else H[H.date == d].set_index("hour").THI.dropna()
    plan = []
    for name, label in [("fans", "Fans"), ("soakers", "Soakers")]:
        up = t_[t_ >= float(CFG[f"{name}_thi"])]
        if CFG[name] == "Auto" and len(up):
            plan.append((label, int(up.index.min()), int(up.index.max()) + 1))
    return plan


def cooling_ok(d):
    """Farmer's answer for day d's automatic cooling: 'yes', 'no' or None (not asked yet =
    runs as planned)."""
    return CFG.get("auto_ok", {}).get(str(d))


def in_quiet(hr):
    a, b = int(CFG["quiet_from"]), int(CFG["quiet_to"])
    return (hr >= a or hr < b) if a > b else (a <= hr < b)


@st.cache_data
def minute_core():
    mf = pd.read_parquet(RES / "03_minute_features.parquet",
                         columns=["cow", "minute", "date", "hour", "cbt_C", "ankle_lying"])
    pr = pd.read_parquet(RES / "04_minute_predictions.parquet",
                         columns=["cow", "minute", "pred_behavior"])
    df = mf.merge(pr, on=["cow", "minute"], how="left")
    df["cbt"] = df.cbt_C.where(df.cbt_C.between(37.5, 42))
    df["drink"] = (df.pred_behavior == "drinking").astype(float)
    df["hr"] = df.minute // 3600
    return df[["cow", "hr", "date", "hour", "cbt", "ankle_lying", "drink"]]


@st.cache_data(show_spinner="Updating alerts…")
def live_alerts(cbt_thr, cbt_min, rest_pct, water_h, thi_hot):
    """Same rules as step 13, but with the farmer's own settings (past-only baselines)."""
    df = minute_core()
    df = df.assign(hot=(df.cbt >= cbt_thr).astype(float).where(df.cbt.notna()))
    h = df.groupby(["cow", "hr"]).agg(date=("date", "first"), hour=("hour", "first"),
                                     cbt=("cbt", "mean"), hot_min=("hot", "sum"),
                                     lying_min=("ankle_lying", "sum"), drink=("drink", "sum"),
                                     n=("hour", "size")).reset_index()
    h = h[h.n >= 45].sort_values(["cow", "hr"])
    g = h.groupby("cow")
    h["lying_4h"] = g.lying_min.transform(lambda x: x.rolling(4, min_periods=3).sum())
    wh = int(water_h)
    h["drink_w"] = g.drink.transform(lambda x: x.rolling(wh, min_periods=max(1, wh - 1)).sum())
    for col in ["cbt", "lying_4h"]:
        h[f"{col}_base"] = h.groupby(["cow", "hour"])[col].transform(
            lambda x: x.shift(1).expanding(min_periods=3).mean())
    sens = D["sens"].set_index("cow").kg_per_THI
    thi_m = thi.thi_mean
    risk = lambda c, d: max(0.0, -sens.get(c, slope)) * max(0.0, thi_m.get(d, THI0) - THI0)
    ev = []
    rules = [
        ("HOT", (h.hot_min >= cbt_min) & (h.cbt - h.cbt_base >= 0.3),
         lambda r: f"Body temp ≥ {cbt_thr:.1f} °C for {r.hot_min:.0f} min of the hour "
                   f"({r.cbt - r.cbt_base:+.1f} vs her normal)",
         "Move her to the coolest stalls / soak; check she can reach water"),
        ("REST", h.hour.between(10, 19) & (h.lying_4h_base >= 60)
         & (h.lying_4h < rest_pct / 100 * h.lying_4h_base),
         lambda r: f"Lay down {r.lying_4h:.0f} min in last 4 h (normal {r.lying_4h_base:.0f})",
         "Check stalls are cool & free; look for lameness or bullying"),
        ("WATER", h.hour.between(8, 19) & (h.drink_w == 0),
         lambda r: f"No drinking seen in the last {wh} h", "Check her trough / access to water"),
    ]
    for code, mask, why, act in rules:
        for r in h[mask.fillna(False)].itertuples():
            ev.append(dict(hr=r.hr, date=r.date, hour=int(r.hour), cow=r.cow, code=code,
                           reason=why(r), action=act, kg_at_risk=risk(r.cow, r.date)))
    hb = H.groupby(["date", "hour"]).THI.mean().reset_index()
    for d_, gd in hb.groupby("date"):
        hot_ = gd[gd.THI >= thi_hot]
        if len(hot_) and thi_m.get(d_, 0) >= thi_hot:
            f_, l_ = hot_.iloc[0], hot_.iloc[-1]
            ev.append(dict(hr=-1, date=d_, hour=int(f_.hour), cow="BARN", code="BARN",
                           reason=f"Barn THI {f_.THI:.0f} - heat until ~{int(l_.hour) + 1}:00",
                           action="Start fans + soakers now; check all water troughs",
                           kg_at_risk=sum(max(0.0, -v) * max(0.0, thi_m.get(d_, THI0) - THI0)
                                          for v in sens.values)))
    la = pd.DataFrame(ev)
    if la.empty:
        return pd.DataFrame(columns=["date", "hour", "cow", "code", "reason", "action",
                                     "kg_at_risk", "time"])
    la = la.sort_values(["cow", "code", "date", "hour"])
    keep, last = [], {}
    for r in la.itertuples():
        t_ = pd.Timestamp(r.date).value // 3_600_000_000_000 + r.hour
        k_ = (r.cow, r.code)
        keep.append(k_ not in last or t_ - last[k_] >= 6)
        if keep[-1]:
            last[k_] = t_
    la = la[keep].drop(columns="hr")
    la["time"] = la.date.str[5:] + " " + la.hour.map(lambda x: f"{x:02d}:00")
    return la.sort_values(["date", "hour"]).reset_index(drop=True)


# ------------------------------------------------------------------ significance testing
# For each cow x time window (e.g. 12-14 h) x variable: is today outside HER normal range?
#   baseline  = same window on her previous <= n_base days (past only): mean, SD, n
#   herd adj. = subtract the herd's median shift that window (weather/management effect)
#   test      = one-sided prediction-interval t-test:
#               t = dir * (x - mean) / (SD * sqrt(1 + 1/n)),  df = n - 1
#   many tests per day -> Benjamini-Hochberg FDR; alarm needs q < alpha AND a practical size
# variable: (column, label, unit, worrying direction, minimum practical change, SD floor, code)
STAT_VARS = {
    "body_C": ("Body temperature", "°C", +1, 0.3, 0.05, "HOT"),
    "lying_min": ("Lying", "min", -1, 15.0, 5.0, "REST"),
    "feeding_min": ("Feeding", "min", -1, 10.0, 4.0, "FEED"),
    "drinking_min": ("Drinking", "min", -1, 3.0, 1.0, "WATER"),
}


@st.cache_data
def minute_stats():
    mf = pd.read_parquet(RES / "03_minute_features.parquet",
                         columns=["cow", "minute", "date", "hour", "cbt_C", "ankle_lying"])
    pr = pd.read_parquet(RES / "04_minute_predictions.parquet",
                         columns=["cow", "minute", "pred_behavior"])
    df = mf.merge(pr, on=["cow", "minute"], how="left")
    df["body_C"] = df.cbt_C.where(df.cbt_C.between(37.5, 42))
    df["feeding"] = (df.pred_behavior == "feeding").astype(float).where(df.pred_behavior.notna())
    df["drinking"] = (df.pred_behavior == "drinking").astype(float).where(df.pred_behavior.notna())
    return df[["cow", "date", "hour", "body_C", "ankle_lying", "feeding", "drinking"]]


@st.cache_data(show_spinner="Running significance tests…")
def sig_tests(win_h, n_base, herd_adj, alpha):
    from scipy import stats as sps
    df = minute_stats()
    df = df[df.date.isin(days)].assign(win=df.hour // win_h)
    w = df.groupby(["cow", "date", "win"]).agg(
        body_C=("body_C", "mean"), lying_min=("ankle_lying", "sum"),
        feeding_min=("feeding", "sum"), drinking_min=("drinking", "sum"),
        n=("hour", "size")).reset_index()
    w = w[w.n >= 0.8 * win_h * 60].sort_values(["cow", "win", "date"])
    out = []
    for var, (label, unit, dirn, eff, floor, code) in STAT_VARS.items():
        x = w[["cow", "date", "win", var]].dropna().copy()
        g = x.groupby(["cow", "win"])[var]
        x["base_mean"] = g.transform(lambda v: v.shift(1).rolling(n_base, min_periods=4).mean())
        x["base_sd"] = g.transform(lambda v: v.shift(1).rolling(n_base, min_periods=4).std())
        x["base_n"] = g.transform(lambda v: v.shift(1).rolling(n_base, min_periods=1).count())
        x["dev"] = x[var] - x.base_mean
        herd = x.groupby(["date", "win"]).dev.transform("median") if herd_adj else 0.0
        x["herd_shift"] = herd
        x["dev_adj"] = x.dev - x.herd_shift
        sd = np.maximum(x.base_sd, floor)
        x["t"] = dirn * x.dev_adj / (sd * np.sqrt(1 + 1 / x.base_n))
        ok = x.base_n >= 4
        x.loc[ok, "p"] = sps.t.sf(x.loc[ok, "t"], x.loc[ok, "base_n"] - 1)
        x["var"], x["label"], x["unit"], x["dirn"], x["eff"], x["code"] = \
            var, label, unit, dirn, eff, code
        x = x.rename(columns={var: "value"})
        out.append(x[ok])
    r = pd.concat(out, ignore_index=True)
    # Benjamini-Hochberg FDR within each day x window (all cows x variables) - so a live
    # alert only depends on data available when that window closes
    r["q"] = np.nan
    for d_, idx in r.groupby(["date", "win"]).groups.items():
        pv = r.loc[idx, "p"].values
        o = np.argsort(pv)
        m = len(pv)
        qv = np.minimum.accumulate((pv[o] * m / np.arange(1, m + 1))[::-1])[::-1]
        q_ = np.empty(m); q_[o] = np.minimum(qv, 1)
        r.loc[idx, "q"] = q_
    r["practical"] = r.dirn * r.dev_adj >= r.eff
    r["alarm"] = (r.q < alpha) & r.practical
    r["win_from"], r["win_to"] = r.win * win_h, r.win * win_h + win_h
    return r


def sig_sentence(r):
    rng = f"{int(r.win_from):02d}–{int(r.win_to):02d} h"
    fmt = ".2f" if r["var"] == "body_C" else ".0f"
    base = f"{r.base_mean:{fmt}} ± {r.base_sd:{fmt}} {r.unit} ({int(r.base_n)} days)"
    adj = (f", herd shifted {r.herd_shift:+{fmt}}" if CFG["herd_adj"] and abs(r.herd_shift) > 0
           else "")
    verdict = ("⚠️ significant" if r.alarm else
               "within her normal variation" if r.q >= CFG["sig_alpha"] else
               "statistically unusual but too small to matter")
    return (f"{rng}: {r.label.lower()} {r.value:{fmt}} {r.unit} vs her normal {base}{adj} "
            f"→ p = {r.p:.3f}, q = {r.q:.3f} · {verdict}")


_SIG_SRC = {"body_C": "bolus", "lying_min": "ankle", "feeding_min": "uwb", "drinking_min": "uwb"}
SIG = sig_tests(int(CFG["sig_win"]), int(CFG["n_base"]), bool(CFG["herd_adj"]),
                float(CFG["sig_alpha"]))
SIG = SIG[SIG["var"].map(lambda v: has(_SIG_SRC.get(v, "x")))]


def sig_alerts():
    a = SIG[SIG.alarm].copy()
    if a.empty:
        return pd.DataFrame(columns=["date", "hour", "cow", "code", "reason", "action",
                                     "kg_at_risk", "time"])
    acts = {"HOT": "Cool her first: soakers / coolest stalls",
            "REST": "Check stalls are cool & free; look for lameness or bullying",
            "FEED": "Check feed bunk and her appetite", "WATER": "Check her trough / access"}
    a["hour"] = np.minimum(a.win_to, 24).astype(int) - 1      # issued when the window closes
    a["reason"] = a.apply(sig_sentence, axis=1)
    a["action"] = a.code.map(acts)
    a["kg_at_risk"] = np.nan
    a["time"] = a.date.str[5:] + " " + a.hour.map(lambda x: f"{x:02d}:59")
    return a[["date", "hour", "cow", "code", "reason", "action", "kg_at_risk", "time"]]


LA_rules = live_alerts(float(CFG["cbt_thr"]), int(CFG["cbt_min"]), int(CFG["rest_pct"]),
                       int(CFG["water_h"]), float(CFG["thi_hot"]))
# ------------------------------------------------------------------ alert lifecycle
# Most out-of-range hours fix themselves (data: 92 % of body-temp episodes and 100 % of
# lying episodes were over within 2 h, with no one intervening). So:
#   👀 WATCH    first hour outside her usual range - shown in the list, no phone buzz
#   🔔 CHECK    still outside after `persist_h` hours, or body temp >= `severe_c` -> buzz
#   ✅ RESOLVED back inside her range -> closes itself ("no action needed")
# Lying alone never buzzes unless the farmer switches that on.
LEVEL_ICON = {"WATCH": "👀", "CHECK": "🔔", "RESOLVED": "✅"}
LEVEL_TXT = {"WATCH": "Watching", "CHECK": "Check now", "RESOLVED": "Back to normal"}
LEVEL_ORDER = {"WATCH": 0, "CHECK": 1, "RESOLVED": 2}


@st.cache_data(show_spinner="Updating alerts…")
def episode_events(persist_h, severe_c, watch_z, lying_buzz, remind_h=3):
    h = hourly_cow()
    h = h[h.src == "sensors"].sort_values(["cow", "date", "hour"]).copy()
    bsd = np.maximum(h.body_C_sd.fillna(0.15), 0.15)
    lsd = np.maximum(h.lying_pct_sd.fillna(8.0), 8.0)
    h["b_out"] = h.body_C > h.body_C_normal + watch_z * bsd
    h["l_out"] = h.hour.between(10, 19) & (h.lying_pct < h.lying_pct_normal - watch_z * lsd)
    h["body_C_spread"], h["lying_pct_spread"] = bsd, lsd   # for severity = how many spreads off
    ev = []
    for (cw, d_), g in h.groupby(["cow", "date"]):
        g = g.reset_index(drop=True)
        for flag, col, code in [("b_out", "body_C", "HOT"), ("l_out", "lying_pct", "REST")]:
            run = []
            rows = list(g.itertuples())
            for i, r in enumerate(rows + [None]):
                cont = (r is not None and getattr(r, flag) and
                        (not run or r.hour == run[-1].hour + 1))
                if cont:
                    run.append(r)
                    continue
                if run:
                    ep = f"{cw}-{d_}-{code}-{run[0].hour}"
                    v0, n0 = getattr(run[0], col), getattr(run[0], col + "_normal")
                    if code == "HOT":
                        why = f"Body temp {v0:.1f} °C (her usual {n0:.1f})"
                    else:
                        why = f"Lying {v0:.0f}% of the hour (her usual {n0:.0f}%)"
                    sev0 = abs(v0 - n0) / getattr(run[0], col + "_spread")
                    ev.append(dict(date=d_, hour=run[0].hour, cow=cw, code=code, level="WATCH",
                                   ep_id=ep, reason=why, sev=sev0,
                                   action="No need to go yet - HerdStart is watching her"))
                    checked = False
                    last_v = last_h = ref_v = ref_h = None
                    severe_sent = False
                    act_hot = "Cool her first: soakers / coolest stalls; check water"
                    for k_, rr in enumerate(run):
                        v = getattr(rr, col)
                        if code != "HOT":
                            continue
                        note = None
                        if not checked and (k_ + 1 >= persist_h or v >= severe_c):
                            note = ("first", f"Body temp {v:.1f} °C - very high"
                                    if v >= severe_c and k_ + 1 < persist_h
                                    else f"Body temp above her usual for {k_ + 1} h (now {v:.1f} °C)")
                        elif checked and v >= severe_c and not severe_sent:
                            note = ("worse", f"⬆️ Now very high: {v:.1f} °C "
                                             f"(was {ref_v:.1f} at {ref_h:02d}:00)")
                        elif checked and v >= ref_v + 0.3:
                            note = ("worse", f"⬆️ Getting worse: {v:.1f} °C "
                                             f"(was {ref_v:.1f} at {ref_h:02d}:00)")
                        elif checked and rr.hour - last_h >= remind_h:
                            note = ("again", f"Still above her usual after {k_ + 1} h "
                                             f"(now {v:.1f} °C)")
                        if note:
                            ev.append(dict(date=d_, hour=rr.hour, cow=cw, code=code, level="CHECK",
                                           ep_id=ep, reason=note[1], sev=9.0, kind=note[0],
                                           action=act_hot))
                            checked, last_v, last_h = True, v, rr.hour
                            if note[0] in ("first", "worse"):   # 'worse' is measured from these
                                ref_v, ref_h = v, rr.hour
                            severe_sent = severe_sent or v >= severe_c
                    for k_, rr in enumerate(run):
                        v = getattr(rr, col)
                        if code == "REST" and lying_buzz and k_ + 1 >= persist_h:
                            ev.append(dict(date=d_, hour=rr.hour, cow=cw, code=code, level="CHECK",
                                           sev=9.0, kind="first", ep_id=ep, reason=f"Lying little for {k_ + 1} h (now {v:.0f}%)",
                                           action="Check stalls are cool & free; look at her feet"))
                            checked = True
                            break
                    end = run[-1].hour + 1
                    if end <= 23 and r is not None:   # she is back inside her range
                        ev.append(dict(date=d_, hour=end, cow=cw, code=code, level="RESOLVED",
                                       ep_id=ep, sev=0.0,
                                       reason=f"Back to normal at {end:02d}:00 after {len(run)} h",
                                       action="Nothing to do" if not checked else
                                       "Recovered - note it if this keeps happening"))
                run = [r] if (r is not None and getattr(r, flag)) else []
    e = pd.DataFrame(ev)
    if e.empty:
        return pd.DataFrame(columns=["date", "hour", "cow", "code", "level", "ep_id", "reason",
                                     "action", "kg_at_risk", "time", "sev"])
    e["kg_at_risk"] = np.nan
    e["time"] = e.date.str[5:] + " " + e.hour.map(lambda x: f"{x:02d}:00")
    return e.sort_values(["date", "hour"]).reset_index(drop=True)


EV = episode_events(int(CFG["persist_h"]), float(CFG["severe_c"]), float(CFG["watch_z"]),
                    bool(CFG["lying_buzz"]), int(CFG.get("remind_h", 3)))
_barn = LA_rules[LA_rules.code == "BARN"].assign(level="CHECK", sev=9.0)
_barn["ep_id"] = "BARN-" + _barn.date
EV_ALL = EV            # trained models (3-day risk, timing) learn from the full study herd
EV = EV[EV.code.map(lambda c_: {"HOT": has("bolus"), "REST": has("ankle")}.get(c_, True))]
LA = pd.concat([_barn, EV], ignore_index=True).sort_values(["date", "hour"]).reset_index(drop=True)
LA_shown = LA[~LA.cow.isin(CFG["muted"])]
LA_check = LA_shown[LA_shown.level == "CHECK"]      # the ones that buzz the phone


def episode_status(a):
    """Latest state of every episode up to now (one row per episode)."""
    if a.empty:
        return a.assign(lvl=pd.Series(dtype=int))
    a = a.assign(lvl=a.level.map(LEVEL_ORDER))
    return a.sort_values(["hour", "lvl"]).groupby("ep_id").tail(1)


# ------------------------------------------------------------------ pen milk model (v2)
# next-day PEN milk change vs each cow's previous-week normal = a * (3-day mean THI) + b
# Chosen by leave-one-day-out testing: 3-day heat beat yesterday's THI (fair error ~6.5 vs
# 10 kg). Per-cow prediction did not beat "no change", so only the pen total is predicted.
@st.cache_data
def pen_milk_model():
    mk = csv("05_milk_all16.csv")[["cow", "date", "milk_kg"]].sort_values(["cow", "date"])
    mk["normal"] = mk.groupby("cow").milk_kg.transform(
        lambda x: x.shift(1).rolling(7, min_periods=3).mean())
    pen = mk.groupby("date").agg(milk=("milk_kg", "sum"), normal=("normal", "sum"),
                                 n=("normal", "count"))
    pen["dev"] = (pen.milk - pen.normal).where(pen.n == pen.n.max())
    t3 = thi.thi_mean.reindex(pen.index).rolling(3, min_periods=1).mean()
    dd = pd.DataFrame({"x": t3, "y": pen.dev.shift(-1)}).dropna()
    a, b = np.polyfit(dd.x, dd.y, 1)
    res = []
    for i in dd.index:                       # leave-one-day-out residuals = honest error
        tr = dd.drop(i)
        ai, bi = np.polyfit(tr.x, tr.y, 1)
        res.append(dd.loc[i, "y"] - (ai * dd.loc[i, "x"] + bi))
    res = np.array(res)
    return dict(a=a, b=b, mae=float(np.abs(res).mean()), sd=float(res.std(ddof=1)), n=len(dd))


PM = pen_milk_model()


def thi3(d):
    i = days_all.index(d)
    return float(thi.thi_mean.iloc[max(0, i - 2):i + 1].mean())


def pen_change(d=None, t3=None):
    """Predicted change in tomorrow's pen milk (kg, + = more) and its 80% half-range."""
    x = thi3(d) if t3 is None else t3
    return PM["a"] * x + PM["b"], 1.28 * PM["sd"]


def kg_at_risk(d):
    return max(0.0, -pen_change(d)[0])


def condition(x):
    if x < THI0:
        return "Comfortable", "🟢"
    if x < THI_HOT:
        return "Warm – mild stress", "🟡"
    if x < 78:
        return "Hot – cows stressed", "🟠"
    return ("Very hot – cooling running" if CFG.get("fans") == "Auto" else
            "Very hot – turn the cooling on"), "🔴"


def alerts_for(day):
    a = LA[LA.date == day].copy()
    a["hhmm"] = a.time.str[-5:]
    if has("camera") and day == CAMERA_DAY and D["cam_alerts"] is not None and len(D["cam_alerts"]):
        c = D["cam_alerts"].copy()
        c["hhmm"] = c.time.str[:5]
        c["hour"] = c.hhmm.str[:2].astype(int)
        c["kg_at_risk"] = np.nan
        c["level"], c["sev"] = "WATCH", 1.0
        c["ep_id"] = "CAM-" + c.cow + "-" + c.ts.astype(str)
        a = pd.concat([a, c], ignore_index=True)  # camera signs: watched, never buzz alone
    a = a[~a.cow.isin(CFG["muted"])]
    a["quiet"] = a.hour.map(in_quiet).astype(bool)   # bool even when there are no alerts
    return a.sort_values("hhmm")


# ------------------------------------------------------------------ alert colours + photos
CATS = {"red": ("🔴", "Urgent", "#d64545"),
        "orange": ("🟠", "Soon", "#e8862a"),
        "yellow": ("🟡", "Later", "#d4a800"),
        "blue": ("🔵", "Breeding", "#3a7bd5")}
CAT_ORDER = ["red", "orange", "yellow", "blue"]


@st.cache_data(ttl=60)
def _photo_b64(c):
    import base64
    f = PHOTOS / f"{c}.jpg"
    return base64.b64encode(f.read_bytes()).decode() if f.exists() else None


def avatar(c, ring, size=56):
    """Round profile picture with a coloured ring (falls back to her number in a circle)."""
    s = (f"width:{size}px;height:{size}px;border-radius:50%;border:4px solid {ring};"
         "object-fit:cover;flex:none")
    b = _photo_b64(c)
    if b:
        return f"<img src='data:image/jpeg;base64,{b}' style='{s}'>"
    return (f"<div style='{s};display:flex;align-items:center;justify-content:center;"
            f"background:{T['chip']};font-weight:700;font-size:{size * .34:.0f}px'>{c[1:]}</div>")


# ------------------------------------------------------------------ breeding (🔵)
@st.cache_data
def repro_events():
    """Breeding-related events from the health records (bred, preg check, abortion, calving)."""
    rows = []
    for f in sorted(HEALTH.glob("C*.csv")):
        h = pd.read_csv(f, encoding="utf-8-sig").fillna("")
        h["dt"] = pd.to_datetime(h.Date, format="%Y-%m-%d %I %p", errors="coerce")
        h["cow"] = f.stem
        rows.append(h[["cow", "dt", "Event", "Description"]])
    e = pd.concat(rows).dropna(subset=["dt"])
    ev_, de = e.Event.astype(str), e.Description.astype(str)
    e["kind"] = np.select(
        [ev_.str.contains("Bred", case=False),
         ev_.str.contains("Preg", case=False) & de.str.strip().str.startswith("Open"),
         ev_.str.contains("Preg", case=False),
         ev_.str.contains("Abort", case=False),
         ev_.str.contains("Fresh", case=False),
         ev_.str.strip().str.fullmatch("Heat", case=False)],
        ["bred", "open", "preg", "abort", "fresh", "heat"], "")
    return e[e.kind != ""].sort_values("dt").reset_index(drop=True)


REPRO = repro_events()
if not has("health"):
    REPRO = REPRO.iloc[0:0]


@st.cache_data
def prev_lactations():
    out = {}
    for f in sorted(HEALTH.glob("C*.csv")):
        h = pd.read_csv(f, encoding="utf-8-sig").fillna("")
        n = h.Description.astype(str).str.extract(r"(\d+) previous lactation", expand=False)
        out[f.stem] = int(n.dropna().astype(int).sum()) if n.notna().any() else 0
    return out


PREV_LACT = prev_lactations()


@st.cache_data
def activity_spikes():
    """Daily walking distance vs her own previous week (heat makes cows walk ~2x more).
    In the 14 days all sensor cows were pregnant: walking never reached 1.5x her usual on any
    of their ~100 cow-days, so a 1.5x rule did not false-alarm here."""
    mf = pd.read_parquet(RES / "03_minute_features.parquet", columns=["cow", "date", "uwb_move_cm"])
    g = mf.groupby(["cow", "date"]).uwb_move_cm
    # scale to a full day by the minutes actually recorded; days with < 12 h of data are
    # dropped (a half day looks like 'walking much less' for every cow)
    d = pd.DataFrame({"walk_m": g.mean() * 1440 / 100, "n_min": g.count()}).reset_index()
    d = d[d.n_min >= 720].sort_values(["cow", "date"])
    d["usual"] = d.groupby("cow").walk_m.transform(
        lambda x: x.shift(1).rolling(7, min_periods=3).median())
    d["ratio"] = d.walk_m / d.usual
    # remove a herd-wide change that day (weather, routine): her ratio / herd median ratio
    d["ratio_adj"] = d.ratio / d.groupby("date").ratio.transform("median")
    return d


def walk_data():
    sp = activity_spikes()
    return sp if has("uwb") else sp.iloc[0:0]


WALK_HIGH, WALK_LOW = 1.5, 0.7      # x her usual: heat sign / walking-problem sign


def walk_status(c, d):
    """(kind, text) for her walking today vs her own usual: 'high' (possible heat if open),
    'low' (possible walking problem), 'ok', or None (no walking sensor / no usual yet)."""
    sp = walk_data()
    r = sp[(sp.cow == c) & (sp.date == d)]
    if r.empty or pd.isna(r.ratio.iloc[0]):
        return None, None
    r = r.iloc[0]
    base = f"🚶 Walked {r.walk_m / 1000:.1f} km (usual {r.usual / 1000:.1f})"
    if r.ratio >= WALK_HIGH:
        return "high", base + f" · {r.ratio:.1f}× - much more than usual"
    if r.ratio_adj <= WALK_LOW:
        return "low", base + f" · {r.ratio_adj:.2f}× - much less than usual"
    return "ok", base + " · normal"


def repro_status(c, d):
    """Her breeding state on day d from records up to that day; 'blue' = (title, why, action);
    'urgent' = in heat now / timed-AI day (the breeding window is hours - missing it costs a
    21-day cycle)."""
    return {"urgent": False, **_repro_status(c, d)}


STAGES = [  # breeding groups by cycle stage: key, label, group job
    ("now", "💕 Breed today", "Breed each one today - the window is ~12 h"),
    ("soon", "🗓️ Heat expected (21-day cycle)", "Watch this group for heat at every walk"),
    ("return", "🔁 Bred 18–24 d ago - watch for return", "Heat now = not pregnant: re-breed"),
    ("loss", "⚠️ Pregnant but showing heat", "Vet recheck - she may have lost the pregnancy"),
    ("check", "🩺 Pregnancy check / recheck due", "Book ONE vet visit for the whole group"),
    ("bred", "💉 Bred - waiting", "Nothing yet"),
    ("open", "🔓 Open - ready to breed", "Start a synch program (e.g. Ovsynch) as a group"),
    ("vwp", "🍼 Fresh - waiting period", "Not yet: under 60 days since calving"),
    ("preg", "🤰 Pregnant", "Nothing - next check per vet"),
    ("dnb", "⛔ Do not breed", "Farm decision"),
    ("unknown", "❓ No / out-of-date breeding records", "Update her records in the herd software"),
]


def breeding_stage(c, d):
    rs = repro_status(c, d)
    t = rs["blue"][0] if rs["blue"] else ""
    if rs["urgent"]:
        return "now", rs
    if "Heat expected" in t:
        return "soon", rs
    if "return to heat" in t:
        return "return", rs
    if "pregnancy loss" in t:
        return "loss", rs
    if "Pregnancy check" in t or "Pregnancy recheck" in t:
        return "check", rs
    if rs["state"] in ("pregnant", "bred", "unknown"):
        return {"pregnant": "preg", "bred": "bred", "unknown": "unknown"}[rs["state"]], rs
    if "do not breed" in rs["txt"]:
        return "dnb", rs
    import re
    m = re.search(r"Calved (\d+) d", rs["txt"])
    return ("vwp" if m and int(m.group(1)) < 60 else "open"), rs


def lactation_no(c, d):
    """Lactation number on day d = calvings so far + 'N previous lactations' (imported)."""
    e = REPRO[(REPRO.cow == c) & (REPRO.dt <= pd.Timestamp(d)) & (REPRO.kind == "fresh")]
    return len(e) + PREV_LACT.get(c, 0)


def dim_calving(c, d):
    """Her last calving from the parlor's days-in-milk (milk records) - fills the gap when
    nobody entered the calving in the herd software. NaT if unknown."""
    m = cow_milk()
    if "DIM" not in m:
        return pd.NaT
    r = m[(m.cow == c) & (m.date == d)]
    if len(r) and pd.notna(r.DIM.iloc[0]):
        return (pd.Timestamp(d) - pd.Timedelta(days=int(r.DIM.iloc[0]))).normalize()
    return pd.NaT


def _repro_status(c, d):
    """Her breeding state on day d from records up to that day; 'blue' = (title, why, action)."""
    e_all = REPRO[(REPRO.cow == c) & (REPRO.dt < pd.Timestamp(d) + pd.Timedelta(days=1))]
    e = e_all[e_all.kind != "heat"]                  # recorded heats only anchor the cycle
    if e.empty:
        return dict(state="unknown", txt="No breeding records", blue=None)
    last = e.iloc[-1]
    since = (pd.Timestamp(d) - last["dt"].normalize()).days
    if last.kind == "preg":
        # how far along: the vet's 'NN DAYS' on the latest check that has it + days since then
        pg = e[e.kind == "preg"]
        num = pg.Description.astype(str).str.extract(r"(\d+)\s*DAYS", expand=False).dropna()
        along, dp = "", None
        if len(num):
            j = num.index[-1]
            dp = int(num.loc[j]) + (pd.Timestamp(d) - pg.loc[j, "dt"].normalize()).days
            along = f" ~{dp} days"
        when = "checked today" if since == 0 else f"last check {since} d ago"
        # a pregnancy lasts ~283 d: past ~300 d since breeding with no calving recorded means
        # the records are incomplete (e.g. Cow 9: pregnant Nov 2021, never recorded calving)
        bred_at = e[e.kind == "bred"].dt.max()
        conceived = bred_at if pd.notna(bred_at) else last["dt"]
        if (pd.Timestamp(d) - conceived.normalize()).days > 300:
            cv = dim_calving(c, d) if has("milk") else pd.NaT
            if pd.notna(cv) and cv > last["dt"]:
                dc = (pd.Timestamp(d) - cv).days
                return dict(state="open", txt=f"🔓 Open – calved ~{cv:%d %b %Y} ({dc} days in "
                            "milk, from the parlor), no breeding since",
                            blue=("💉 No breeding since calving",
                                  f"The parlor counts {dc} days in milk, so she calved ~{cv:%d %b};"
                                  " no breeding recorded since", "Start a synch program"))
            return dict(state="unknown", txt=f"❓ Records out of date (pregnant on "
                        f"{last['dt']:%d %b %Y}, no calving recorded since)",
                        blue=("📝 Update her breeding records", f"Last record: pregnant "
                              f"{since} d ago - she must have calved since",
                              "Enter her last calving / breeding in the herd software"))
        blue = None
        # 1) heat signs in a pregnant cow = the main sign she may have lost the pregnancy
        sp = walk_data()
        hit = sp[(sp.cow == c) & (sp.date == d) & (sp.ratio >= WALK_HIGH)]
        if len(hit):
            blue = ("⚠️ Possible pregnancy loss", f"Pregnant{along} ({when}) but walking "
                    f"{hit.ratio.iloc[0]:.1f}× her usual today - a heat sign",
                    "Watch for standing heat; ask the vet to recheck her pregnancy")
        # 2) pregnancy not confirmed for a long time -> recheck (most losses are early, but
        #    farms reconfirm at ~60-90 days and again at dry-off)
        elif since >= int(CFG.get("recheck_days", 60)):
            blue = ("🩺 Pregnancy recheck due", f"Pregnant{along}, last confirmed {since} d ago",
                    "Add her to the next vet check")
        if dp is None:                                # no vet day count: days since breeding
            dp = (pd.Timestamp(d) - conceived.normalize()).days if pd.notna(bred_at) else None
        return dict(state="pregnant", txt=f"🤰 Pregnant{along} ({when})", blue=blue, dpreg=dp)
    if last.kind == "bred":
        blue = None
        if since == 0 and "protocol" in str(last.Description).lower():
            import re
            prot = re.search(r"protocol - ([\w/]+)", str(last.Description))
            blue = ("💉 Timed AI today", f"Breeding day of her {prot.group(1) if prot else 'synch'}"
                    " program", "Breed her today at the scheduled time - the window is hours")
            return dict(state="bred", txt="💉 Timed AI today", blue=blue, urgent=True)
        if since == 0:
            blue = ("Bred today", "Insemination recorded today",
                    "Note it - watch for a return to heat 18–24 days from now")
        elif 18 <= since <= 24:
            blue = ("Watch for return to heat", f"Bred {since} days ago - heat now means she "
                    "did not conceive", "Watch for mounting / restlessness; re-breed if in heat")
        elif 28 <= since <= 35:
            blue = ("Pregnancy check due", f"Bred {since} days ago, not checked yet",
                    "Book the vet / ultrasound this week")
        return dict(state="bred", txt=f"💉 Bred {since} d ago", blue=blue)
    if "DNB" in str(last.Description).upper():
        return dict(state="open", txt="⛔ Open – do not breed (farm decision)", blue=None)
    txt = {"open": "Open (not pregnant)", "abort": f"Open – aborted {since} d ago",
           "fresh": f"Calved {since} d ago"}[last.kind]
    # 21-day cycle anchor: last breeding / heat / abortion SINCE her last calving (a calving
    # date alone does not tell when she cycles, so no 'heat expected' guess from it)
    calved = e[e.kind == "fresh"].dt.max()
    anc = e_all[e_all.kind.isin(["bred", "abort", "heat"])]
    if pd.notna(calved):
        anc = anc[anc.dt > calved]
    ref = anc.dt.max() if len(anc) else pd.NaT
    ds = (pd.Timestamp(d) - ref.normalize()).days if pd.notna(ref) else None
    if last.kind == "fresh" and since >= 60 and ds is None:
        txt = f"Open – {since} d since calving, not bred yet"
    blue = None
    sp = walk_data()
    hit = sp[(sp.cow == c) & (sp.date == d) & (sp.ratio >= 1.5)]
    if len(hit):
        blue = ("💕 In heat now", f"Walking {hit.ratio.iloc[0]:.1f}× her usual today",
                "Confirm standing to be mounted; breed about 12 h after the first signs")
        return dict(state="open", txt="🔓 " + txt, blue=blue, urgent=True)
    elif ds is not None and ds >= 18 \
            and (ds % 21 <= 3 or ds % 21 >= 18):
        blue = ("Heat expected around now", f"{txt}; {ds} days since last breeding/heat "
                "(21-day cycle)", "Watch for mounting; breed about 12 h after the first signs")
    return dict(state="open", txt="🔓 " + txt, blue=blue)


# ------------------------------------------------------------------ next 3 days: red-alert risk
# Fair test (leave-one-day-out, 10 cows x 13 days): the day's max barn THI predicts whether a cow
# gets a red (🔔 check) alert that day - so a weather forecast gives red risk 3 days ahead.
# It does NOT say WHICH cow: cows that went red before were not more likely to go red again.
@st.cache_data
def red_risk_model(red_keys):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    red = set(red_keys)
    hc = hourly_cow()
    have = hc[(hc.src == "sensors") & hc.body_C.notna() & hc.date.isin(days)] \
        .groupby(["cow", "date"]).size()
    have = have[have >= 18].reset_index()[["cow", "date"]]
    have["y"] = [int((c, d) in red) for c, d in zip(have.cow, have.date)]
    have["x"] = have.date.map(thi.thi_max)
    X, y = have[["x"]].to_numpy(), have.y.to_numpy()
    if y.sum() == 0 or y.sum() == len(y):
        return None
    p = np.zeros(len(y))
    for d_ in have.date.unique():                         # honest error: leave one day out
        te = (have.date == d_).to_numpy()
        if y[~te].min() == y[~te].max():
            p[te] = y[~te].mean()
        else:
            p[te] = LogisticRegression().fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
    m = LogisticRegression().fit(X, y)
    bins = have.assign(b=pd.cut(have.x, [0, 74, 78, 99], labels=["≤74", "74–78", ">78"])) \
        .groupby("b", observed=False).y.mean()
    return dict(coef=float(m.coef_[0][0]), icpt=float(m.intercept_[0]),
                auc=float(roc_auc_score(y, p)), n=len(y), n_red=int(y.sum()),
                n_cows=int(have.cow.nunique()), bins={str(k): float(v) for k, v in bins.items()})


def red_risk(thi_max):
    """Chance that a given cow gets a red alert on a day with this max barn THI."""
    if RISK is None or pd.isna(thi_max):
        return np.nan
    return float(1 / (1 + np.exp(-(RISK["icpt"] + RISK["coef"] * thi_max))))


@st.cache_data
def red_timing(ev):
    """When reds start, and how many yellows (watch) turn red - overall and on hot days."""
    hot = ev[ev.code == "HOT"]
    first = hot[hot.level == "CHECK"].groupby("ep_id").hour.min()
    w = hot[hot.level == "WATCH"].copy()
    w["red"] = w.ep_id.isin(first.index)
    w["hotday"] = w.date.map(thi.thi_max) > 78
    q = first.quantile([.25, .5, .75]) if len(first) else pd.Series([14, 16, 19], [.25, .5, .75])
    return dict(q25=int(q[.25]), q50=int(q[.5]), q75=int(q[.75]),
                esc=float(w.red.mean()) if len(w) else np.nan,
                esc_hot=float(w[w.hotday].red.mean()) if w.hotday.any() else np.nan,
                esc_cool=float(w[~w.hotday].red.mean()) if (~w.hotday).any() else np.nan)


@st.cache_data
def heat_lag():
    """Hours by which herd body temperature follows barn THI (best correlation, 0-8 h)."""
    s = H.sort_values(["date", "hour"])[["THI", "body_C"]].dropna()
    cors = {k: s.THI.shift(k).corr(s.body_C) for k in range(0, 9)}
    return int(max(cors, key=cors.get))


_red = EV_ALL[(EV_ALL.level == "CHECK") & (EV_ALL.code == "HOT")][["cow", "date"]].drop_duplicates()
RISK = red_risk_model(tuple(map(tuple, _red.to_numpy())))
TIMING = red_timing(EV_ALL)
LAG = heat_lag()


def risk_level(p):
    if pd.isna(p):
        return "grey"
    return "red" if p >= .35 else "orange" if p >= .15 else "yellow" if p >= .05 else "green"


def risk_strip(cards, n_herd):
    """cards = [(label, thi_max, note)] -> day cards like a 7-day forecast."""
    dot = {"red": "🔴", "orange": "🟠", "yellow": "🟡", "green": "🟢", "grey": "⚪"}
    cols = st.columns(len(cards))
    for col, (lab, tmax, note) in zip(cols, cards):
        p = red_risk(tmax)
        lv = risk_level(p)
        if pd.isna(p):
            body = "<div class='kg'>no weather</div>"
        else:
            n_ = p * n_herd
            body = (f"<div class='hi'>THI max {tmax:.0f}</div><div class='kg'>"
                    + ("Low red risk" if lv == "green" else
                       f"≈ {n_:.0f} of {n_herd} cows may overheat" if n_ >= 0.5 else
                       f"{p:.0%} chance per cow")
                    + "</div>")
        col.markdown(f"<div class='day'><div class='d'>{lab}</div><div class='i'>{dot[lv]}</div>"
                     f"{body}<div class='label'>{note}</div></div>", unsafe_allow_html=True)


def prevent_card(thi_by_hour, tmax):
    """'How to stop today's reds' - timing from today's barn heat and the 14-day data."""
    p = red_risk(tmax)
    hot = thi_by_hour[thi_by_hour >= THI_HOT]
    if pd.isna(p) or p < 0.05 or hot.empty:
        st.markdown("<div class='card'><p class='label'>Prevent today's 🔴</p>🟢 Low red risk "
                    "today - normal routine.</div>", unsafe_allow_html=True)
        return
    start, peak = int(hot.index.min()), int(thi_by_hour.idxmax())
    on = max(start - 1, 0)
    t = TIMING
    esc = (f" On days like this (THI max > 78) {t['esc_hot']:.0%} of 🟡 turned 🥵, vs "
           f"{t['esc_cool']:.0%} on milder days." if tmax > 78 and pd.notna(t["esc_hot"])
           and pd.notna(t["esc_cool"]) else
           f" {t['esc']:.0%} of 🟡 turned 🥵 in the 14 days." if pd.notna(t["esc"]) else "")
    st.markdown(f"""<div class='card' style='border-left:6px solid {CATS.get(risk_level(p), CATS["yellow"])[2]}'>
<p class='label'>Prevent today's 🥵 · risk {p:.0%} per cow</p>
1. 🌀 <b>Fans + soakers on by {on:02d}:00</b> - the barn passes THI {THI_HOT:.0f} at {start:02d}:00.
Body temperature follows barn heat by about <b>{LAG} h</b>, so heat at {peak:02d}:00 shows up
in the cows around {min(peak + LAG, 23):02d}:00 - cooling has to start hours before.<br>
2. 💧 Troughs full and flowing before {start:02d}:00 - drinking jumps with heat.<br>
3. 🟡 Every 🥵 starts as a 🟡 first.{esc} When a cow turns 🟡: soaker, shade and water for
her right away.<br>
4. 🚶 Walk the barn at <b>{max(t['q50'] - 1, 0):02d}:00</b> - new 🥵 typically start around
{t['q50']:02d}:00 (half between {t['q25']:02d}:00 and {t['q75']:02d}:00).<br>
5. 🌾 Push up feed in the cooler early morning and evening.
</div>""", unsafe_allow_html=True)


TODO_GROUPS = [("red", "🔴 Urgent"), ("orange", "🟠 Soon"), ("yellow", "🟡 Later"),
               ("blue", "🔵 Breeding")]


def todo_items(thi_by_hour, tmax, now_h, with_cows=True):
    """Today's jobs as (urgency, hour or None, text). Barn jobs come from today's heat and the
    14-day timing; cow jobs from the 🔴🟠🟡🔵 alert lists."""
    out = []
    p = red_risk(tmax)
    hot = thi_by_hour[thi_by_hour >= THI_HOT]
    if with_cows:
        red_ = CI[CI.cat == "red"]
        brd = red_[red_.title.str.startswith(("💕", "💉"))]
        if len(brd):                                     # breeding first: window is hours
            out.append(("red", None, "Breed today: " + "; ".join(
                f"Cow {r.cow[1:]} ({r.title.split(' ', 1)[1].replace(' today', '')})"
                for r in brd.itertuples())
                + " - " + brd.action.iloc[0][:1].lower() + brd.action.iloc[0][1:]))
        hot_ = CI[(CI.cat == "orange") & CI.title.str.startswith("🥵")].cow.dropna().unique()
        if len(hot_):
            out.append(("orange", None, "Cool " + ", ".join(f"Cow {c[1:]}" for c in sorted(hot_))
                        + " - soaker, shade, fresh water (overheated)"))
    if len(hot) and pd.notna(p) and p >= 0.05:
        start, end = int(hot.index.min()), int(hot.index.max())
        on = max(start - 1, 0)
        auto_ = (CFG.get("fans") == "Auto" and CFG.get("soakers") == "Auto"
                 and cooling_ok(day) != "no")
        if auto_:
            pass                                         # done by the barn - see 🤖 card
        elif on <= now_h <= end:
            out.append(("orange", None, f"Fans + soakers ON - barn is hot until ~{min(end + 1, 24):02d}:00"))
        elif now_h < on:
            out.append(("orange", on, f"Fans + soakers on - the barn passes THI {THI_HOT:.0f} at "
                                      f"{start:02d}:00 and body temp lags ~{LAG} h"))
        if now_h < start:
            out.append(("orange", start, "Troughs full and flowing - drinking jumps with heat"))
        walk = max(TIMING["q50"] - 1, 0)
        if now_h <= walk:
            out.append(("yellow", walk, f"Walk the barn - new 🥵 usually start around "
                                        f"{TIMING['q50']:02d}:00"))
        if now_h < 20:
            out.append(("yellow", 20, "Push up feed in the cooler evening"))
    if with_cows:
        for r in CI[CI.cat == "orange"].itertuples():
            if pd.isna(r.cow) or r.title.startswith("🥵"):
                continue                                 # barn / overheated: grouped above
            out.append(("orange", None, f"Cow {r.cow[1:]}: {r.action} "
                                        f"({r.title[:1].lower() + r.title[1:]})"))
        ye = sorted(CI[CI.cat == "yellow"].cow.dropna().unique())
        if ye:
            out.append(("yellow", None, "Keep an eye on " + ", ".join(f"Cow {c[1:]}" for c in ye)
                        + " - HerdStart is watching; cool her if she overheats"))
        # breeding is managed in groups: one job per group, not per cow
        for t_, g in CI[CI.cat == "blue"].groupby("title", sort=False):
            out.append(("blue", None, f"{t_} ({len(g)}): " + ", ".join(
                f"Cow {c[1:]}" for c in g.cow) + " - " + g.action.iloc[0]))
    return out


def todo_card(thi_by_hour, tmax, now_h, with_cows=True, key="todo"):
    items = todo_items(thi_by_hour, tmax, now_h, with_cows)
    with st.container(border=True):
        n_open = sum(1 for i, it in enumerate(items)
                     if not st.session_state.get(f"{key}{day}{i}{it[2][:20]}", False))
        p = red_risk(tmax)
        st.markdown(f"**✅ To-do** <span class='label'>· {n_open} open · "
                    f"red risk today {0 if pd.isna(p) else p:.0%} per cow</span>",
                    unsafe_allow_html=True)
        if not items:
            tip("🟢 Nothing extra today - normal routine.")
            return
        for urg, lab in TODO_GROUPS:
            grp = [(i, it) for i, it in enumerate(items) if it[0] == urg]
            if not grp:
                continue
            grp.sort(key=lambda x: (99 if x[1][1] is None else x[1][1]))
            st.markdown(f"<p style='margin:6px 0 0;font-weight:700;color:{CATS[urg][2]}'>"
                        f"{lab}</p>", unsafe_allow_html=True)
            for i, (_, h_, txt) in grp:
                st.checkbox((f"**{h_:02d}:00** · " if h_ is not None else "") + txt,
                            key=f"{key}{day}{i}{txt[:20]}")
        with st.expander("Why these times?"):
            t = TIMING
            tip(f"Body temperature follows barn heat by about {LAG} h, so cooling must "
                       f"start before the barn gets hot. Every 🥵 starts as a 🟡: on days above "
                       f"THI 78, {t['esc_hot']:.0%} of 🟡 turned 🥵 vs {t['esc_cool']:.0%} on "
                       f"milder days. New 🥵 typically start around {t['q50']:02d}:00 (half "
                       f"between {t['q25']:02d}:00 and {t['q75']:02d}:00). Standard practice, "
                       "timed by the 14-day data - the data cannot prove cooling prevents reds.")



# ------------------------------------------------------------------ ⚡ actions (replaces the to-do list)
ACT_LOG = RES / "16_actions.csv"
ACT_COLS = ["date", "hour", "key", "what", "cows"]


def act_log():
    try:
        return pd.read_csv(ACT_LOG, dtype=str)
    except Exception:
        return pd.DataFrame(columns=ACT_COLS)


def act_done(key, d=None):
    """The logged action for this job today, or None."""
    a = act_log()
    a = a[(a.date == str(d or day)) & (a.key == key)]
    return None if a.empty else a.iloc[-1]


def do_act(key, what, cows, effect=None):
    """Tap = do it: log what was done (and send it to the barn / vet / herd software in a real
    install). effect() runs side effects such as switching the fans on."""
    a = act_log()
    a = pd.concat([a, pd.DataFrame([dict(date=str(day), hour=f"{hour:02d}", key=key, what=what,
                                         cows=" ".join(cows))])], ignore_index=True)
    try:
        a.to_csv(ACT_LOG, index=False)
    except Exception:
        pass
    if effect:
        effect()


def undo_act(key):
    a = act_log()
    try:
        a[~((a.date == str(day)) & (a.key == key))].to_csv(ACT_LOG, index=False)
    except Exception:
        pass


def gate_holds(d=None):
    """Cows held at the sort gate today by a tap (the auto breeding hold is in auto_actions)."""
    a = act_log()
    a = a[(a.date == str(d or day)) & a.what.str.startswith("🚪")]
    return sorted({c for x in a.cows.dropna() for c in x.split()})


def action_items():
    """Today's jobs as things the farmer can DO with one tap: dict(urg, key, title, why, cows,
    buttons=[(label, done-text, effect)])."""
    gate = CFG.get("gate", "Door 5")
    G = ("🚪 Hold at " + gate, f"🚪 Held at {gate} after milking", None)
    out = []

    def add(urg, key, title, why, cows, buttons):
        out.append(dict(urg=urg, key=key, title=title, why=why, cows=list(cows), buttons=buttons))

    for h_, k, why, src in emergencies(day, hour):
        add("red", f"emerg{k}", f"🚨 {EMERG[k][0]} · {h_:02d}:00", f"{why} → {EMERG[k][1]}", [],
            [("✅ People & animals safe", f"✅ Safe after {EMERG[k][0]}", None)])
    for r in CI[(CI.cat == "red") & CI.title.str.startswith("🦠")].itertuples():
        add("red", "outbreak", r.title, r.reason + " → " + r.action, [],
            [("📞 Call the vet now", "📞 Vet called about the outbreak", None),
             ])
    fe = fault_events(day, hour)
    for r in CI[(CI.cat == "red") & CI.title.str.startswith("🔧")].itertuples():
        note = ""
        if fe:
            h_, dev, _ = fe[0]
            who, stat = tech_for(dev, day, h_)
            note = f" · 📲 {who} ({stat}) was texted automatically at {h_:02d}:00"
        add("red", f"fault{r.title[2:14]}", r.title, r.reason + " → " + r.action + note, [],
            [("🔧 Fixed", "🔧 Fixed", None), ("📞 Call the technician", "📞 Technician called", None)])
    red_ = CI[(CI.cat == "red") & CI.title.str.startswith(("💕", "💉"))]
    if len(red_):
        add("red", "breed", "💕 Breed today: " + _cows(sorted(red_.cow.unique())),
            "; ".join(f"Cow {r.cow[1:]}: {r.title.split(' ', 1)[1]}" for r in red_.itertuples())
            + f" - the window is about 12 h. {gate} sorts her to the breeding pen by itself; "
            "the camera sees the insemination, so the record updates itself.",
            red_.cow.unique(), [("📞 Call the AI technician", "📞 AI technician called", None)])
    hot_ = CI[(CI.cat == "orange") & CI.title.str.startswith("🥵")]
    if len(hot_):
        vh = hot_[hot_.title.str.startswith("🥵 Very hot")].cow.unique()
        add("yellow", "cool", "🥵 Being cooled automatically: " + _cows(sorted(hot_.cow.unique())),
            (f"{_cows(sorted(vh))} very hot - extra soaker cycle already started. " if len(vh)
             else "") + "Soakers and fans are on - nothing to do. If one is still hot "
            f"{int(CFG.get('fever_h', 3))} h after cooling started she becomes 🤒 and you get a message.",
            hot_.cow.unique(), [])
    hot_hrs = hd.THI[hd.THI >= THI_HOT] if "THI" in hd else pd.Series(dtype=float)
    manual = not (CFG.get("fans") == "Auto" and CFG.get("soakers") == "Auto"
                  and cooling_ok(day) != "no")
    if manual and len(hot_hrs) and int(hot_hrs.index.max()) >= hour:
        add("orange", "barn", f"🌡️ Barn hot until ~{int(hot_hrs.index.max()) + 1:02d}:00",
            f"Barn THI up to {hot_hrs.max():.0f} - cooling is on manual",
            [], [("🌀 Turn fans + soakers ON", "🌀 Fans + soakers switched on",
                  lambda: save_cfg({"fans": "On", "soakers": "On"}))])
    for r in CI[(CI.cat == "orange") & ~CI.title.str.startswith("🥵") & CI.cow.notna()].itertuples():
        b = [("🩺 Book the vet", "🩺 Vet visit requested", None)]
        if r.title.startswith("🤒"):
            b = [("📞 Call the vet", "📞 Vet called", None)]
        elif r.title.startswith(("🦶", "🐢")):
            b = [("🦶 Hoof trimmer: book", "🦶 Hoof trimmer booked", None)]
        add("orange", f"cow{r.cow}{r.title[:2]}", f"{r.title} · Cow {r.cow[1:]}",
            f"{r.reason} → {r.action} · 🚪 {gate} sorts her to the sick pen by itself", [r.cow],
            b + [("✔ Checked - she's fine", "✔ Checked - fine", None)])
    for t_, g in CI[CI.cat == "blue"].groupby("title", sort=False):
        b = []                              # the gate sorts them; nothing to tap
        if "check" in t_.lower() or "loss" in t_.lower():
            b = [("📞 Book ONE vet visit", "📞 Vet visit booked for the group", None)]
        elif "Open" in t_ or "ready" in t_:
            b = [("📞 Ask the vet to start Ovsynch", "📞 Vet asked to start Ovsynch", None)]
        elif "records" in t_.lower():
            continue                      # no data-entry jobs: HerdStart never asks you to log
        add("blue", f"grp{t_[:12]}", f"{t_} ({len(g)})", g.action.iloc[0], g.cow, b)
    ye = sorted(CI[CI.cat == "yellow"].cow.dropna().unique())
    if ye:
        add("yellow", "watch", f"👀 Watching {len(ye)} cow{'s' if len(ye) > 1 else ''}: "
            + _cows(ye[:6]) + (f" +{len(ye) - 6} more" if len(ye) > 6 else ""),
            "Nothing to do - HerdStart tells you if one of them overheats", ye, [])
    return out


def action_center():
    """⚡ Do it now: each job is a card with the button that does it; done jobs fold away."""
    items = action_items()
    open_ = [i for i in items if i["buttons"] and act_done(i["key"]) is None]
    done_ = [(i, act_done(i["key"])) for i in items if act_done(i["key"]) is not None]
    with st.container(border=True):
        st.markdown(f"**⚡ Do it now** <span class='label'>· {len(open_)} to do · "
                    f"{len(done_)} done · one tap does the job</span>", unsafe_allow_html=True)
        if not items:
            tip("🟢 Nothing needs you today - the barn runs by itself (see 🤖 on the left).")
        for it in sorted(open_ + [i for i in items if not i["buttons"]],
                         key=lambda x: ["red", "orange", "blue", "yellow"].index(x["urg"])):
            st.markdown(f"<div class='alert' style='border-left-color:{CATS[it['urg']][2]};"
                        f"margin-bottom:4px'>{it['title']}<br>"
                        f"<span class='label'>{it['why']}</span></div>", unsafe_allow_html=True)
            if it["buttons"]:
                cols = st.columns(len(it["buttons"]))
                for k_, (col, (lab, what, eff)) in enumerate(zip(cols, it["buttons"])):
                    col.button(lab, key=f"act{day}{it['key']}{k_}", use_container_width=True,
                               type="primary" if k_ == 0 and it["urg"] == "red" else "secondary",
                               on_click=do_act, args=(it["key"], what, it["cows"], eff))
        held = gate_holds()
        if held:
            st.markdown(f"<p class='label'>🚪 At {CFG.get('gate', 'Door 5')} after the next "
                        f"milking: {_cows(held)}</p>", unsafe_allow_html=True)
        if done_:
            with st.expander(f"✅ Done today ({len(done_)})"):
                for it, r in done_:
                    a, b = st.columns([5, 1])
                    a.markdown(f"**{r.hour}:00** · {r.what} - {it['title']}")
                    b.button("↩️", key=f"undo{day}{it['key']}", help="Undo",
                             on_click=undo_act, args=(it["key"],))
        tip("Demo: a tap is logged in results/16_actions.csv; in a real install it goes "
                   "to the gate / barn controller / herd software / vet.")


def risk_caption():
    if RISK is None:
        return
    b = RISK["bins"]
    tip(f"Red risk comes from the day's max barn THI. In the 14 days: "
               f"{b.get('≤74', 0):.0%} of cows went 🥵 on days ≤74, {b.get('74–78', 0):.0%} at "
               f"74–78, {b.get('>78', 0):.0%} above 78 ({RISK['n_red']} red cow-days of "
               f"{RISK['n']}). Fair test (leave-one-day-out) AUC {RISK['auc']:.2f}. It tells you "
               "WHICH DAYS, not which cows - past red cows were not more likely to go red again.")


# ------------------------------------------------------------------ forecast (days with no data)
TODAY = "TODAY"


def thi_from(temp_c, rh):
    """NRC (1971) THI from air temperature (degC) and relative humidity (%)."""
    tf = np.asarray(temp_c) * 1.8 + 32
    return tf - (0.55 - 0.0055 * np.asarray(rh)) * (tf - 58)


@st.cache_data(ttl=1800)
def fetch_forecast(lat, lon):
    """Hourly forecast for today + the next 3 days from Open-Meteo (free, no key).
    Sends only lat/lon."""
    import json
    import urllib.request
    url = ("https://api.open-meteo.com/v1/forecast?latitude=%.3f&longitude=%.3f"
           "&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m"
           "&forecast_days=4&timezone=auto" % (lat, lon))
    with urllib.request.urlopen(url, timeout=6) as r:
        h = json.load(r)["hourly"]
    t = pd.to_datetime(h["time"])
    return pd.DataFrame({"date": t.strftime("%Y-%m-%d"), "hour": t.hour,
                         "out_C": h["temperature_2m"], "rh": h["relative_humidity_2m"],
                         "wind_kmh": h["wind_speed_10m"]})


def forecast_page():
    wr = csv("11_weather_forecast_rule.csv")
    offset = (float(wr.set_index("item").value.get("mean barn - outdoor THI (hourly)", 0.8))
              if wr is not None else 0.8)
    lo_seen, hi_seen = float(thi.thi_min.min()), float(thi.thi_max.max())
    st.markdown(f"<p class='label'>📅 Today · {pd.Timestamp.now():%a %d %b %Y} · forecast mode — "
                "no barn sensors needed</p>", unsafe_allow_html=True)
    src = st.radio("Weather source", ["Live forecast (Open-Meteo)", "Type it in"],
                   horizontal=True, label_visibility="collapsed")
    fc, fca = None, None
    if src.startswith("Live"):
        a, b, _ = st.columns([1, 1, 3])
        lat = a.number_input("Latitude", value=40.11, format="%.2f")
        lon = b.number_input("Longitude", value=-88.24, format="%.2f")
        try:
            fca = fetch_forecast(lat, lon)
            fc = fca[fca.date == fca.date.min()].copy()
        except Exception as e:
            st.warning(f"Could not reach the forecast service ({type(e).__name__}) - "
                       "type the weather in instead.")
    if fc is None:
        a, b, c, _ = st.columns([1, 1, 1, 2])
        tmax = a.number_input("Max temp today (°C)", value=-2.0, step=1.0)
        tmin = b.number_input("Min temp tonight (°C)", value=-6.0, step=1.0)
        rh = c.number_input("Humidity (%)", value=86.0, step=1.0, min_value=0.0, max_value=100.0)
        hrs = np.arange(24)  # simple daily curve: coolest 03:00, warmest 15:00
        temp = tmin + (tmax - tmin) * (1 - np.cos(2 * np.pi * (hrs - 3) / 24)) / 2
        fc = pd.DataFrame({"hour": hrs, "out_C": temp, "rh": rh, "wind_kmh": np.nan})
    fc["THI_out"] = thi_from(fc.out_C, fc.rh)
    fc["THI"] = fc.THI_out + offset
    now_h = min(pd.Timestamp.now().hour, int(fc.hour.max()))
    n = fc.set_index("hour").loc[now_h]
    day_mean, day_max = fc.THI.mean(), fc.THI.max()
    chg, rng_ = pen_change(t3=day_mean)          # forecast day: assume similar previous days
    kg_cow = max(0.0, -chg) / n_cows
    hot_hours = fc[fc.THI >= THI_HOT].hour

    cond, dot = condition(n.THI)
    if n.THI < lo_seen:
        cond, dot = ("Cold – no heat stress", "🔵") if n.out_C < 5 else ("Cool – no heat stress", "🟢")
    left, right = st.columns([5, 6])
    with left:
        st.markdown(f"""<div class='card'>
<p class='label'>Barn now (estimated from the weather) · {now_h:02d}:00</p>
<div style='display:flex;align-items:center;gap:18px'>
  <div style='font-size:3.4rem'>{'🔥' if n.THI >= THI_HOT else '🌤️' if n.THI >= THI0 else '❄️' if n.out_C < 5 else '🌙'}</div>
  <div><p class='hero'>{n.THI:.0f}<span style='font-size:1.1rem'> THI</span></p></div>
</div>
<p class='cond'>{dot} {cond}</p>
<div class='grid'>
  <div>Outside<b>{n.out_C:.0f}°C</b></div>
  <div>Humidity<b>{n.rh:.0f}%</b></div>
  <div>Wind<b>{'—' if pd.isna(n.wind_kmh) else f'{n.wind_kmh:.0f} km/h'}</b></div>
  <div>Milk tomorrow<b>{chg:+.0f} kg <span class='label'>±{rng_:.0f}</span></b></div>
</div></div>""", unsafe_allow_html=True)
    with right:
        if day_max < lo_seen:
            st.info(f"❄️ **Outside what HerdStart learned from.** Today's barn THI (max "
                    f"{day_max:.0f}) is below anything in the summer data ({lo_seen:.0f}–"
                    f"{hi_seen:.0f}). **No heat risk — 0 kg milk at risk from heat.** Cold "
                    "stress is not modelled: check water isn't frozen, bedding is dry and "
                    "calves are protected.")
        elif day_max > hi_seen:
            st.warning(f"🔥 Hotter than anything HerdStart learned from (max {day_max:.0f} vs "
                       f"{hi_seen:.0f}). Expect at least the milk loss shown; cool early.")
        if len(hot_hours):
            st.markdown(f"<div class='card'><p class='label'>Do today</p>🌀 Fans + soakers "
                        f"<b>{hot_hours.min():02d}:00 → {min(hot_hours.max() + 2, 24):02d}:00</b>"
                        f" · 🚶 Check barn at <b>{int(pk.recommended_check_hour):02d}:00</b><br>"
                        f"Expected loss tomorrow ≈ <b>{kg_cow:.1f} kg/cow</b> "
                        f"({kg_cow * n_cows:.0f} kg for {n_cows} cows)</div>",
                        unsafe_allow_html=True)
        elif day_max >= lo_seen:
            st.success("🟢 No heat stress expected today — normal routine. "
                       "Live cow alerts need the barn cameras/sensors connected.")
        tip("Cow-level alerts (not resting, overheating, water) need live camera or "
                   "sensor data; the forecast only covers barn heat and milk at risk.")
    st.markdown("#### 📆 Red-alert risk · today + next 3 days")
    cards = [("Today", float(fc.THI.max()), "forecast")]
    if fca is not None:
        fca = fca.assign(THI=thi_from(fca.out_C, fca.rh) + offset)
        for d_, g in list(fca.groupby("date"))[1:4]:
            cards.append((pd.Timestamp(d_).strftime("%a %d"), float(g.THI.max()), "forecast"))
    ra, rb = st.columns([3, 2])
    with ra:
        risk_strip(cards, n_cows)
        risk_caption()
    with rb, st.expander("✅ To-do"):
        todo_card(fc.set_index("hour").THI, float(fc.THI.max()), now_h, with_cows=False,
                  key="todofc")
    fig = go.Figure()
    fig.add_scatter(x=fc.hour, y=fc.THI, name="Barn THI (est.)", mode="lines+markers",
                    line=dict(color=T["alert"], width=3, shape="spline"))
    fig.add_scatter(x=fc.hour, y=fc.out_C, name="Outside °C", yaxis="y2",
                    line=dict(color=T["warm"], width=2, dash="dot"))
    fig.add_hline(y=THI_HOT, line_dash="dot", line_color=T["mute"],
                  annotation_text="heat stress (72)")
    fig.update_layout(height=300, margin=dict(t=20, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font_color=T["ink"],
                      legend=dict(orientation="h", y=1.15),
                      xaxis=dict(title="hour", tickvals=list(range(0, 24, 2)),
                                 gridcolor=T["line"]),
                      yaxis=dict(title="THI", gridcolor=T["line"]),
                      yaxis2=dict(overlaying="y", side="right", title="°C", showgrid=False))
    st.markdown("#### Hourly forecast")
    st.plotly_chart(fig, use_container_width=True)


# ------------------------------------------------------------------ header
HERD = "HERD"
ALL_COWS = sorted(cow_milk().cow.unique())
st.session_state.setdefault("cow", HERD)


def _cow_pick(where, **kw):
    where.selectbox("Cow", [HERD] + ALL_COWS, key="cow", **kw,
                    format_func=lambda c: "🐄 Whole herd" if c == HERD else f"Cow {c[1:]}")


def autopilot_settings(where):
    """🤖 Presets: routine jobs HerdStart does (or schedules) by itself."""
    where.markdown("**🤖 Autopilot presets**")
    where.toggle("🌀🚿 Fans & soakers run themselves", value=not CFG.get("cool_ask", False),
                 key="ap_cool", on_change=lambda: save_cfg({"cool_ask": not st.session_state.ap_cool}))
    where.toggle(f"🚪 {CFG.get('gate', 'Door 5')} holds cows to breed",
                 value=bool(CFG.get("gate_auto", True)), key="ap_gate",
                 on_change=lambda: save_cfg({"gate_auto": st.session_state.ap_gate}))
    where.toggle(f"🩺 One vet visit when {int(CFG.get('vet_min', 3))}+ cows need a check",
                 value=bool(CFG.get("auto_vet", True)), key="ap_vet",
                 on_change=lambda: save_cfg({"auto_vet": st.session_state.ap_vet}))
    where.toggle("💕 Heat calendar (21-day cycle)", value=bool(CFG.get("auto_heat", True)),
                 key="ap_heat", on_change=lambda: save_cfg({"auto_heat": st.session_state.ap_heat}))
    where.toggle("🧺 Dry-off & calving reminders", value=bool(CFG.get("auto_dry", True)),
                 key="ap_dry", on_change=lambda: save_cfg({"auto_dry": st.session_state.ap_dry}))


def _shift_day(k):
    d_ = st.session_state.get("day")
    if d_ in days:
        i = min(max(days.index(d_) + k, 0), len(days) - 1)
        st.session_state.day = days[i]
    elif d_ == TODAY and k < 0:
        st.session_state.day = days[-1]


def _day_row(c_prev, c_day, c_next):
    c_prev.button("◀", key="day_prev", use_container_width=True, help="Day before",
                  on_click=_shift_day, args=(-1,))
    _day_pick(c_day, label_visibility="collapsed")
    c_next.button("▶", key="day_next", use_container_width=True, help="Next day",
                  on_click=_shift_day, args=(1,))


def go_settings():
    st.session_state.update(page="⚙️ Settings", ask_open=False)


def _day_pick(where, **kw):
    where.selectbox("Day", [TODAY] + days, key="day",
                    format_func=lambda d: "📅 Today"
                    if d == TODAY else pd.Timestamp(d).strftime("%a %-d %b"), **kw)


# phone: one narrow column, columns never stack, thumb-sized buttons, tab bar at the bottom
st.markdown(f"""<style>
.block-container{{max-width:440px !important;padding:0.6rem 0.8rem 6.5rem !important}}
[data-testid="stHorizontalBlock"]{{flex-wrap:nowrap !important;gap:.4rem !important}}
[data-testid="column"]{{min-width:0 !important;width:auto !important;flex:1 1 0 !important}}
.stButton>button,.stLinkButton>a{{min-height:44px}}
.hero{{font-size:3rem !important}}
div.element-container:has(#ptabs) + div[data-testid="stHorizontalBlock"]{{position:fixed;
  bottom:0;left:50%;transform:translateX(-50%);width:min(440px,100%);z-index:999;
  background:{T['card']};border-top:1px solid {T['line']};padding:6px 60px 14px 8px;margin:0}}
div.element-container:has(#pmenu) + div{{position:fixed;bottom:14px;z-index:1000;
  right:max(56px, calc(50% - 164px));width:44px !important;min-width:0 !important}}
div.element-container:has(#pmenu) + div button{{padding:0 !important;width:44px !important;
  min-height:44px;font-size:1.25rem}}
div.element-container:has(#phead) + div[data-testid="stHorizontalBlock"] > div[data-testid="column"]{{
  flex:0 0 40px !important;min-width:40px !important}}
div.element-container:has(#phead) + div[data-testid="stHorizontalBlock"] > div[data-testid="column"]:nth-child(3){{
  flex:1 1 auto !important}}
div.element-container:has(#phead) + div[data-testid="stHorizontalBlock"] > div[data-testid="column"]:nth-child(5){{
  flex:0 0 58px !important}}
div.element-container:has(#phead) + div[data-testid="stHorizontalBlock"] button,
div.element-container:has(#phead) + div[data-testid="stHorizontalBlock"] [data-testid="stPopover"] button{{
  border:0 !important;background:transparent !important;box-shadow:none !important;
  font-size:1.3rem !important;padding:0 !important;min-height:36px !important}}
div.element-container:has(#phead) + div[data-testid="stHorizontalBlock"] [data-testid="stPopover"] button svg{{
  display:none}}
div.element-container:has(#phead) + div[data-testid="stHorizontalBlock"] button{{
  min-height:34px !important;padding:0 2px !important;font-size:.85rem}}
div.element-container:has(#phead) + div[data-testid="stHorizontalBlock"] div[data-baseweb="select"] > div{{
  min-height:34px !important;font-size:.85rem}}
div.element-container:has(#psettings) + div{{position:fixed;bottom:14px;z-index:1000;
  right:max(8px, calc(50% - 212px));width:44px !important;min-width:0 !important}}
div.element-container:has(#psettings) + div button{{padding:0 !important;width:44px !important}}
div[data-baseweb="popover"] div[data-testid="stPopoverBody"]{{max-width:min(320px,92vw) !important;
  min-width:0 !important}}
/* on a computer screen, draw the phone: fixed-size frame, the page scrolls INSIDE it */
@media (min-width:600px) {{
  .stApp{{background:#2b2b2b}}
  header[data-testid="stHeader"]{{background:transparent}}
  section.main{{position:fixed;left:calc(50% - 220px);
top:calc((100vh - min(900px,calc(100vh - 32px))) / 2);
width:440px;height:min(900px,calc(100vh - 32px));overflow-y:auto !important;
background:{T['bg']};border:12px solid #111;border-radius:44px;box-sizing:border-box;
scrollbar-width:none}}
  section.main::-webkit-scrollbar{{display:none}}
  div.element-container:has(#ptabs) + div[data-testid="stHorizontalBlock"]{{
bottom:calc((100vh - min(900px,calc(100vh - 32px))) / 2 + 12px);width:416px;
border-radius:0 0 32px 32px}}
  div.element-container:has(#psettings) + div{{
bottom:calc((100vh - min(900px,calc(100vh - 32px))) / 2 + 26px);right:calc(50% - 200px)}}
  div.element-container:has(#pmenu) + div{{
bottom:calc((100vh - min(900px,calc(100vh - 32px))) / 2 + 26px);right:calc(50% - 152px)}}
}}
div.element-container:has(#psettings) + div button{{min-height:44px;font-size:1.25rem}}
div.element-container:has(#ptabs) + div[data-testid="stHorizontalBlock"] button,
div.element-container:has(#ptabs) + div[data-testid="stHorizontalBlock"] button p{{
  font-size:{TL or 1.25}rem;padding:2px 0;line-height:1.15;white-space:pre-line}}
</style>""", unsafe_allow_html=True)
# ---- design layer: same look as the phone mockup / film (fonts, cards, buttons, bar)
_DISPLAY = "'Fraunces',Georgia,serif" if T["font"].startswith("Georgia") else T["font"]
st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Inter:wght@400;500;600;700&display=swap');
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button,
.stMarkdown, [data-baseweb="select"] *{{font-family:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif !important}}
.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp h5,.hero{{font-family:{_DISPLAY} !important;letter-spacing:-.01em}}
#MainMenu, footer, header[data-testid="stHeader"], [data-testid="stToolbar"],
[data-testid="stDecoration"], [data-testid="stStatusWidget"]{{display:none !important}}
.block-container{{padding-top:.5rem !important}}
/* buttons: rounded, card-coloured, bold */
.stButton>button, .stLinkButton>a, [data-testid="stPopover"] button{{border-radius:12px !important;
  border:1px solid {T['line']} !important;background:{T['card']} !important;color:{T['ink']} !important;
  font-weight:600 !important;box-shadow:none !important}}
.stButton>button[kind="primary"], .stLinkButton>a[kind="primary"]{{background:{T['accent']} !important;
  border-color:{T['accent']} !important;color:#fff !important}}
.stButton>button p{{font-weight:600 !important}}
.stButton>button:hover{{border-color:{T['accent']} !important}}
/* cards, folds, popovers, inputs */
.card, .alert{{border-radius:16px !important;border:1px solid {T['line']} !important;background:{T['card']} !important}}
[data-testid="stExpander"] details{{border-radius:14px !important;border:1px solid {T['line']} !important;
  background:{T['card']} !important}}
[data-testid="stExpander"] summary p{{font-weight:700 !important}}
div[data-testid="stPopoverBody"]{{border-radius:16px !important;border:1px solid {T['line']} !important}}
[data-baseweb="select"] > div, .stTextInput input, .stNumberInput input{{border-radius:10px !important}}
.label{{color:{T['mute']} !important}}
/* bottom bar: white strip, green pill for the open tab */
div.element-container:has(#ptabs) + div[data-testid="stHorizontalBlock"] button{{background:transparent !important;
  border:1px solid transparent !important;color:{T['mute']} !important}}
div.element-container:has(#ptabs) + div[data-testid="stHorizontalBlock"] button[kind="primary"]{{
  background:{T['accent']} !important;color:#fff !important}}
div.element-container:has(#ptabs) + div[data-testid="stHorizontalBlock"]{{box-shadow:0 -6px 18px rgba(0,0,0,.05)}}
/* home tiles */
div.element-container:has(.hometiles) + div[data-testid="stHorizontalBlock"] button{{border-radius:14px !important;
  background:{T['card']} !important}}
</style>""", unsafe_allow_html=True)
st.markdown("<span id='phead'></span>", unsafe_allow_html=True)
hm, hb, hs, hc, h4 = st.columns([0.5, 0.5, 2.2, 0.5, 0.6])
hc.button("📹", key="live_btn", help="Live video of the barn",
          on_click=lambda: st.session_state.update(ptab="📹\nCam", page="🏠 Overview",
                                                   ask_open=False, home_sec=None, cam_autoplay=True))
with hm.popover("☰", help="Menu"):
    for lab_, tab_, pg_ in [("⚡ All jobs", "⚡\nDo it", None), ("🌡️ Barn", "🌡️\nBarn", None),
                            ("💕 Breeding", "💕\nBreed", None), ("💲 Market", "💲\nMarket", None),
                            ("📹 Camera", "📹\nCam", None), ("🤖 Rules", None, "🤖 Rules"),
                            ("📡 Sensors", None, "📡 Sensors"),
                            ("🩺 Vet view", "🩺\nVet view", None),
                            ("🛡️ Insurance", "🛡️\nInsurance", None),
                            ("ℹ️ About the numbers", "ℹ️\nAbout", None),
                            ("💬 Ask HerdStart", None, "ASK")]:
        st.button(lab_, key=f"menu{lab_}", use_container_width=True,
                  on_click=lambda t=tab_, p=pg_: st.session_state.update(
                      **({"ask_open": True, "page": "🏠 Overview"} if p == "ASK" else
                         {"page": p} if p else {"ptab": t, "page": "🏠 Overview",
                                                "ask_open": False,
                                                **({"cam_autoplay": True} if t == "📹\nCam" else {})})))
if st.session_state.get("nav_hist") and not at_home():
    hb.button("←", key="nav_back_btn", use_container_width=True, help="Back",
              on_click=page_back if st.session_state.get("page") != "🏠 Overview" else nav_back)
sys_ph = hs.empty()         # 🌀 🚿 📹 what is running, filled once the barn state is known
bell_ph = h4.empty()
st.markdown("<span id='psettings'></span>", unsafe_allow_html=True)  # pinned to tab bar
st.button("⚙️", key="gear_btn", use_container_width=True, help="Settings",
          on_click=go_settings)
day = st.session_state.day
if day == TODAY:
    forecast_page()
    st.stop()
hd = H[H.date == day].set_index("hour")
default_hr = 15 if 15 in hd.index else int(hd.index.max())
_h = st.session_state.get("hour")
hour = int(_h) if _h in hd.index else default_hr          # picked in ⚙️ Settings

# ------------------------------------------------------------------ 🚨 weather / fire emergencies
# Extreme cases only - these override quiet hours and every other setting.
EMERG = {
    "tornado": ("🌪️ TORNADO WARNING",
                "Get people to shelter now - not in the barn. Only if it is safe: open gates so "
                "cows can scatter. Afterwards: injured cows, downed power lines, broken waterers."),
    "wind": ("🌪️ DAMAGING WINDS",
             "Tornado-strength gusts. Get people to shelter - not in the barn. Afterwards: check "
             "roofs, gates, power lines and waterers."),
    "flood": ("🌊 FLASH FLOOD / EXTREME RAIN",
              "Move cows and feed to higher ground. Check power, pumps and manure storage. "
              "Never drive through flood water."),
    "fire": ("🔥 FIRE",
             "Call 911. People out first. Cut barn power if safe. Open doors and gates so cows "
             "can get out - then close them: cows run back into a burning barn."),
}
# National Weather Service events that count as extreme (nothing milder buzzes)
NWS_EXTREME = {"Tornado Warning": "tornado", "Tornado Emergency": "tornado",
               "Extreme Wind Warning": "wind", "Flash Flood Warning": "flood",
               "Flash Flood Emergency": "flood", "Fire Warning": "fire",
               "Evacuation Immediate": "fire"}


def _num(v):
    import re as _re
    m = _re.search(r"-?[\d.]+", str(v))
    return float(m.group()) if m else np.nan


@st.cache_data
def weather_extremes(d):
    """From the farm weather station: >= 1 in of rain in an hour (or >= 2 in/h rate) = flash
    flood risk; gust >= 58 mph (US 'severe' wind) = damaging wind. [(hour, kind, why)]"""
    f = WEATHER / f"{pd.Timestamp(d):%m_%d_%Y}.xlsx"
    if not f.exists():
        return []
    w = pd.read_excel(f)
    w["h"] = pd.to_timedelta(w.Time.astype(str)).dt.components.hours
    w["rate"], w["acc"], w["gust"] = (w["Precip. Rate."].map(_num), w["Precip. Accum."].map(_num),
                                      w.Gust.map(_num))
    hr = w.groupby("h").agg(rate=("rate", "max"), acc=("acc", "max"), gust=("gust", "max"))
    hr["rain_1h"] = hr.acc.diff().fillna(hr.acc)
    out = []
    r = hr[(hr.rain_1h >= 1.0) | (hr.rate >= 2.0)]
    if len(r):
        out.append((int(r.index[0]), "flood", f"{r.rain_1h.iloc[0]:.1f} in of rain in an hour "
                                              "at the farm weather station"))
    g = hr[hr.gust >= 58]
    if len(g):
        out.append((int(g.index[0]), "wind", f"wind gust {g.gust.iloc[0]:.0f} mph at the farm"))
    return out


@st.cache_data
def barn_fire_check(d):
    """Barn THI sensors, minute by minute: one sensor >= 10 °C hotter than the others, a rise
    of >= 5 °C in 10 min, or >= 45 °C. In the 14 days the worst was 6.3 °C / 1.6 °C / 32 °C,
    so this never fires on normal heat. [(hour, 'fire', why)]"""
    t0 = pd.Timestamp(d).tz_localize("America/Chicago").timestamp()
    parts = []
    for f in sorted((BASE / "mmcows/sensor_data/main_data/thi").glob("S0*.csv")):
        x = pd.read_csv(f, usecols=["timestamp", "temperature_C"])
        x = x[(x.timestamp >= t0) & (x.timestamp < t0 + 86400)]
        parts.append(x.assign(s=f.stem))
    if not parts:
        return []
    b = pd.concat(parts)
    b["m"] = ((b.timestamp - t0) // 60).astype(int)
    p_ = b.groupby(["m", "s"]).temperature_C.mean().unstack()
    hot = (p_.sub(p_.median(axis=1), axis=0) >= 10) | (p_.diff(10) >= 5) | (p_ >= 45)
    hit = hot.any(axis=1)
    if not hit.any():
        return []
    m0 = int(hit[hit].index[0])
    s_ = hot.loc[m0][hot.loc[m0]].index[0]
    return [(m0 // 60, "fire", f"barn sensor {s_} jumped to {p_.loc[m0, s_]:.0f} °C - "
                               "much hotter than the rest of the barn")]


@st.cache_data(ttl=300, show_spinner=False)
def nws_live(lat, lon):
    """LIVE extreme warnings from the US National Weather Service for the farm's location
    (api.weather.gov, free). Returns [(kind, headline)] - empty if offline."""
    import json as _j
    import urllib.request as _u
    try:
        req = _u.Request(f"https://api.weather.gov/alerts/active?point={lat:.3f},{lon:.3f}",
                         headers={"User-Agent": "HerdStart demo app", "Accept": "application/geo+json"})
        with _u.urlopen(req, timeout=4) as r_:
            feats = _j.load(r_).get("features", [])
    except Exception:
        return []
    out = []
    for f in feats:
        pr = f.get("properties", {})
        k = NWS_EXTREME.get(pr.get("event", ""))
        if k:
            out.append((k, pr.get("headline") or pr.get("event")))
    return out


def emergencies(d, upto=23):
    """Extreme events on day d up to hour upto: [(hour, kind, why, source)]."""
    out = [(h_, k, w_, "farm weather station") for h_, k, w_ in weather_extremes(d)]
    if has("barn"):
        out += [(h_, k, w_, "barn sensors") for h_, k, w_ in barn_fire_check(d)]
    dm = CFG.get("emerg", {}).get(str(d))             # demo switch in 🌀 Barn controls
    if dm:
        out.append((int(dm[1]), dm[0], "demo - simulated", "🧪 demo"))
    return sorted(e for e in out if e[0] <= upto)


def emergency_banner():
    """Red banner on every page: today's extreme events + LIVE NWS warnings."""
    live = nws_live(float(CFG.get("farm_lat", 40.14)), float(CFG.get("farm_lon", -88.2))) \
        if CFG.get("nws_live", True) else []
    evs = [(f"{h_:02d}:00", k, f"{why} · {src}") for h_, k, why, src in emergencies(day, hour)]
    evs += [("LIVE now", k, f"{hl} · National Weather Service") for k, hl in live]
    for when, k, why in evs:
        title, act = EMERG[k]
        ok = act_done(f"emerg{k}")
        st.markdown(f"<div style='background:#c62828;color:#fff;border-radius:14px;"
                    f"padding:12px 16px;margin:6px 0'><div style='font-size:1.25rem;"
                    f"font-weight:800;color:#fff'>🚨 {title} <span style='font-size:.85rem;"
                    f"font-weight:600;color:#fff'>· {when}</span></div><div style='color:#fff;"
                    f"font-size:.85rem;opacity:.9'>{why}</div><div style='color:#fff;"
                    f"margin-top:6px;font-weight:600'>➡️ {act}</div>"
                    + (f"<div style='color:#fff;margin-top:6px'>✅ Marked safe at {ok.hour}:00</div>"
                       if ok is not None else "") + "</div>", unsafe_allow_html=True)
        a, b = st.columns(2)
        a.link_button("📞 Call 911", "tel:911", use_container_width=True)
        if ok is None:
            b.button("✅ People & animals safe", key=f"emok{k}{when}", use_container_width=True,
                     on_click=do_act, args=(f"emerg{k}", f"✅ Safe after {title}", []))


now = hd.loc[hour]
emergency_banner()
al = alerts_for(day)
al_now = al[al.hour <= hour]
cow = st.session_state.cow
HC = hourly_cow()
ST = episode_status(al_now)                       # current state of each episode
need = ST[(ST.level == "CHECK") & (ST.code != "BARN")].cow.unique().tolist()
watching = sorted(set(ST[(ST.level == "WATCH") & (ST.code != "BARN")].cow) - set(need))
try:
    HSI_TOP = set(pd.read_csv(RES / "06_hsi_ranking.csv").query("rank <= 3").cow)
except Exception:
    HSI_TOP = set()


def triage(st_, al_):
    """Split today's episodes into what the farmer should see and what can stay hidden.
    returns (patterns: DataFrame per cow, top_watch: DataFrame, n_more_watch, n_fixed)"""
    cows_ = st_[st_.code != "BARN"]
    if cows_.empty:
        return pd.DataFrame(columns=["cow", "n_ep"]), cows_, 0, 0
    n_ep = cows_.groupby("cow").ep_id.nunique().rename("n_ep")
    start = al_.groupby("ep_id").hour.min()
    w = cows_[cows_.level == "WATCH"].copy()
    w["dur"] = hour - w.ep_id.map(start) + 1
    w["repeats"] = w.cow.map(n_ep)
    w["score"] = (w.sev.fillna(1.0) + 0.5 * w.dur + 0.7 * (w.repeats - 1)
                  + 0.5 * w.cow.isin(HSI_TOP))
    checked = set(cows_[cows_.level == "CHECK"].cow)
    pats = n_ep[(n_ep >= 3) & ~n_ep.index.isin(checked)].reset_index()
    w = w[~w.cow.isin(checked) & ~w.cow.isin(pats.cow)]
    w = w.sort_values("score", ascending=False).drop_duplicates("cow")
    top = w.head(3)
    return pats, top, max(0, len(w) - len(top)), int((cows_.level == "RESOLVED").sum())


PATS, TOPW, N_MORE, N_FIXED = triage(ST, al_now)
LAME = csv("17_lameness_watch.csv") if has("ankle") else None


def fever_events(d, upto=23):
    """🤒 Cows still hot `fever_h` hours after their 🟠 alert started - the barn is already
    being cooled, so heat alone does not explain it: possible fever / sickness."""
    if not has("bolus"):
        return []
    a = LA_shown[(LA_shown.date == d) & (LA_shown.code == "HOT") & (LA_shown.cow != "BARN")]
    out, fh = [], int(CFG.get("fever_h", 3))
    for ep, g in a.groupby("ep_id"):
        ck = g[g.level == "CHECK"].hour
        if ck.empty:
            continue
        res = g[g.level == "RESOLVED"].hour
        start = int(ck.min())
        end = int(res.min()) if len(res) else 24
        if end - start >= fh and start + fh <= upto:
            out.append((start + fh, g.cow.iloc[0], f"still hot {fh} h after cooling started"))
    out.sort()
    seen, uniq = set(), []
    for e in out:
        if e[1] not in seen:
            seen.add(e[1]); uniq.append(e)
    return uniq


def sick_events(d, upto=23):
    """Real sickness signs on day d: [(hour, cow, sign)]. Milk / feet signs arrive with the
    morning records (07:00)."""
    out = [(h_, c, "🤒 " + t) for h_, c, t in fever_events(d, upto)]
    milk_ = []
    if upto >= 7:
        if has("milk"):            # a milk drop ALONE is only watched; with another sign it counts
            mk_ = cow_milk()
            mk_ = mk_[(mk_.date == d) & mk_.milk_normal.notna()]
            for r in mk_[mk_.milk_kg < 0.85 * mk_.milk_normal].itertuples():
                milk_.append((7, r.cow, f"🥛 milk {r.milk_kg / r.milk_normal - 1:+.0%} vs her usual"))
        if LAME is not None and len(LAME):
            for r in LAME[LAME.date == d].itertuples():
                out.append((7, r.cow, f"🦶 lying more / walking less {int(r.streak)} days"))
        for c in ALL_COWS:
            if walk_status(c, d)[0] == "low":
                out.append((7, c, "🐢 walking much less than usual"))
    other = {e[1] for e in out}
    out += [e for e in milk_ if e[1] in other]
    return sorted([e for e in out if e[1] not in CFG["muted"]])


def outbreak_check(d, upto=23):
    """🦠 Many cows sick within 48 h (yesterday + today) -> (hour it crossed, cows) or None.
    Threshold: outbreak_pct % of the herd, at least 3 cows."""
    i = days_all.index(d)
    prev = {e[1] for e in sick_events(days_all[i - 1])} if i > 0 else set()
    need = max(3, int(np.ceil(float(CFG.get("outbreak_pct", 20)) / 100 * len(ALL_COWS))))
    cows_ = set(prev)
    if len(cows_) >= need:
        return 0, sorted(cows_)
    for h_, c, _ in sick_events(d, upto):
        cows_.add(c)
        if len(cows_) >= need:
            return h_, sorted(cows_)
    return None


def fault_events(d, upto=23):
    """🔧 Equipment that did not do what HerdStart told it: [(hour, device, text)].
    Real rule: nobody visited the water trough for 3 daytime hours in a row (UWB / camera).
    Demo: faults simulated in 🌀 Barn controls (no real controller connected)."""
    out = []
    f = CFG.get("faults", {}).get(str(d))
    if f and int(f[1]) <= upto:
        dev = f[0]
        txt = {"gate": f"{CFG.get('gate', 'Door 5')} did not open - breeding cows are NOT being held",
               "fans": "fans did not start - barn is not being cooled",
               "soakers": "soakers did not start - no water on the cows",
               "water": "water trough not flowing"}[dev]
        out.append((int(f[1]), dev, txt))
    if has("uwb", "camera") and "water_pct" in H:
        w = H[(H.date == d) & H.hour.between(6, min(21, upto))].set_index("hour").water_pct
        run = 0
        for h_, v in w.items():
            run = run + 1 if (pd.notna(v) and v == 0) else 0
            if run == 3:
                out.append((h_, "water", "no cow at the water trough for 3 h - check it flows"))
                break
    return out


CONTACT_GROUPS = ["👷 Team", "🩺 Vet", "🔧 Technicians", "🥛 Milk buyer", "🌾 Suppliers"]
DAYSETS = {"Every day": range(7), "Mon–Fri": range(5), "Mon–Sat": range(6)}


def contact_defaults():
    """Example roles with typical hours - the farmer types names and numbers once."""
    return [
        dict(group="👷 Team", role="Herd manager", name="", phone="", days="Every day",
             from_h=6, to_h=18, on_call=True),
        dict(group="👷 Team", role="Milker - morning shift", name="", phone="", days="Every day",
             from_h=4, to_h=12, on_call=False),
        dict(group="👷 Team", role="Milker - evening shift", name="", phone="", days="Every day",
             from_h=12, to_h=20, on_call=False),
        dict(group="🩺 Vet", role="Herd vet", name=CFG.get("my_vet", ""),
             phone=CFG.get("my_vet_phone", ""), days="Mon–Fri", from_h=8, to_h=17, on_call=True),
        dict(group="🔧 Technicians", role="AI technician", name="", phone="", days="Mon–Sat",
             from_h=6, to_h=14, on_call=False),
        dict(group="🔧 Technicians", role="Hoof trimmer", name="", phone="", days="Mon–Fri",
             from_h=7, to_h=16, on_call=False),
        dict(group="🔧 Technicians", role="Milking-system / equipment tech", name="", phone="",
             days="Every day", from_h=7, to_h=19, on_call=True),
        dict(group="🔧 Technicians", role="Electrician", name="", phone="", days="Mon–Fri",
             from_h=7, to_h=17, on_call=True),
        dict(group="🥛 Milk buyer", role="Milk co-op / buyer", name="", phone="", days="Mon–Fri",
             from_h=8, to_h=17, on_call=False),
        dict(group="🥛 Milk buyer", role="Milk hauler", name="", phone="", days="Every day",
             from_h=5, to_h=21, on_call=False),
        dict(group="🌾 Suppliers", role="Feed supplier", name="", phone="", days="Mon–Sat",
             from_h=7, to_h=17, on_call=False)]


def availability(c_, d, h):
    """(dot, text) for a contact at day d, hour h."""
    wd = pd.Timestamp(d).weekday()
    days_ = DAYSETS.get(c_.get("days", "Every day"), range(7))
    def _h(v, dflt):
        try:
            return int(float(v))
        except (TypeError, ValueError):
            return dflt
    fh, th = _h(c_.get("from_h"), 0), _h(c_.get("to_h"), 24)
    c_["from_h"], c_["to_h"] = fh, th
    if wd in days_ and fh <= h < th:
        return "🟢", f"Available now · until {th:02d}:00"
    if c_.get("on_call"):
        return "🟠", "On call - emergencies only"
    for k in range(1, 8):
        nd = (wd + (1 if h >= fh else 0) + k - 1) % 7
        if nd in days_:
            when = "today" if (k == 1 and h < fh and wd in days_) else \
                ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][nd]
            return "⚪", f"Back {when} {fh:02d}:00"
    return "⚪", "Not available"


def tech_for(dev, d, h):
    """The technician HerdStart texts by itself when equipment fails: (who, status text)."""
    rows = CFG.get("contacts") or contact_defaults()
    techs = [r for r in rows if r.get("group") == "🔧 Technicians"]
    want = "electric" if dev == "power" else "equipment"
    pick = next((r for r in techs if want in str(r.get("role", "")).lower()),
                techs[0] if techs else None)
    if pick is None:
        return "your technician", "add one in 📞 Contacts"
    dot, txt = availability(pick, d, int(h))
    who = pick.get("name") or pick.get("role", "technician")
    return who, {"🟢": "available now", "🟠": "on call"}.get(dot, txt.lower())


def category_items():
    """Every cow that needs mentioning right now, sorted into 🔴 🟠 🟡 🔵 (one colour per cow
    among red/orange/yellow - the most urgent wins; breeding is separate)."""
    items = []

    def add(cat, c, title, reason, action, hhmm=None):
        items.append(dict(cat=cat, cow=c, title=title, reason=reason, action=action, hhmm=hhmm))

    st_ = ST.sort_values("hour", ascending=False)
    # 🔴 Urgent = can't wait: a cow in heat / timed-AI day (window is hours) or a cow whose
    # body temp reached the 'very high' line. A cow that is just overheated = 🟠 Soon (cooling
    # the barn / her is routine and most episodes settle within 2 h).
    for c in ALL_COWS:
        rs = repro_status(c, day)
        if rs["urgent"]:
            add("red", c, rs["blue"][0], rs["blue"][1], rs["blue"][2])
    very = set(al_now[(al_now.level == "CHECK") &
                      al_now.reason.astype(str).str.contains("very high")].ep_id)
    for r in st_[(st_.level == "CHECK") & (st_.code != "BARN")].to_dict("records"):
        sev_ = r["ep_id"] in very and r["code"] == "HOT"
        add("orange", r["cow"],
            ("🥵 Very hot" if sev_ else "🥵 " + WHAT.get(r["code"], r["code"])) +
            (" · 🔕 held for the morning" if r.get("quiet") else ""),
            r["reason"], ("Extra soaker cycle started automatically - check her within the hour"
                          if sev_ and CFG.get("soakers") != "Off" else r["action"]),
            r.get("hhmm"))
    fev = {c: t for _, c, t in fever_events(day, hour)}
    for it_ in items:
        if it_["cow"] in fev and it_["title"].startswith("🥵"):
            it_["title"] = "🤒 Possible fever"
            it_["reason"] = f"{fev[it_['cow']][:1].upper() + fev[it_['cow']][1:]} - {it_['reason']}"
            it_["action"] = "Take her temperature, check appetite and udder; call the vet if it stays up"
    ob = outbreak_check(day, hour)
    if ob:
        add("red", None, f"🦠 Possible outbreak - {len(ob[1])} cows sick in 48 h",
            "Sick: " + _cows(ob[1]), "Call your vet today; keep sick cows apart; extra hygiene")
    for h_, dev, txt in fault_events(day, hour):
        add("red", None, f"🔧 {txt[:1].upper() + txt[1:]}", f"Since {h_:02d}:00",
            "Check it now or call the technician", f"{h_:02d}:00")
    taken = {i["cow"] for i in items if i["cat"] == "red"} | \
        {i["cow"] for i in items if i["cat"] == "orange"}
    for r in st_[(st_.code == "BARN") & (st_.level == "CHECK")].head(1).to_dict("records"):
        add("orange", None, "Whole barn hot", r["reason"], r["action"], r.get("hhmm"))
    for r in PATS.to_dict("records"):
        if r["cow"] not in taken:
            add("yellow", r["cow"], "Repeat pattern", f"Out of her usual range {int(r['n_ep'])} "
                "times today - each fixed itself", "One look at her on the evening walk")
    for r in TOPW.to_dict("records"):
        if r["cow"] not in taken:
            add("yellow", r["cow"], WHAT.get(r["code"], r["code"]) + " · may overheat next",
                r["reason"], "Soaker / shade early so she doesn't overheat", r.get("hhmm"))
    if LAME is not None and len(LAME):
        for r in LAME[LAME.date == day].to_dict("records"):
            if r["cow"] not in taken:
                add("orange", r["cow"], "🦶 Possible lameness",
                    f"Lying more / walking less than her own last week for {int(r['streak'])} "
                    "days in a row", "Watch her walk to milking; check her feet")
    if has("milk"):
        mk_ = cow_milk()
        mk_ = mk_[(mk_.date == day) & mk_.milk_normal.notna()]
        for r in mk_.itertuples():
            ratio_ = r.milk_kg / r.milk_normal
            if ratio_ < 0.90 and r.cow not in taken:
                add("yellow", r.cow, "🥛 Milk drop",
                    f"{r.milk_kg:.0f} kg today vs her usual {r.milk_normal:.0f} kg "
                    f"({ratio_ - 1:+.0%})", "Watched - a call only together with a fever, "
                    "low walking or lameness")
    for c in ALL_COWS:
        k_, t_ = walk_status(c, day)
        if k_ == "low" and c not in taken:
            add("orange", c, "🐢 Walking much less", t_[2:],
                "Watch her walk to milking; check her feet and legs")
    taken = {i["cow"] for i in items}
    for r in st_[(st_.level == "WATCH") & (st_.code != "BARN")].to_dict("records"):
        if r["cow"] not in taken:
            add("yellow", r["cow"], WHAT.get(r["code"], r["code"]), r["reason"],
                r.get("action") if isinstance(r.get("action"), str) else
                "No need to go yet - HerdStart is watching her", r.get("hhmm"))
    for c in ALL_COWS:
        rs = repro_status(c, day)
        if rs["blue"] and not rs["urgent"]:
            add("blue", c, *rs["blue"])
    out = pd.DataFrame(items, columns=["cat", "cow", "title", "reason", "action", "hhmm"])
    return out[~out.cow.isin(CFG["muted"])]


CI = category_items()


def cow_cat(c):
    for k in ["red", "orange", "yellow"]:
        if ((CI.cat == k) & (CI.cow == c)).any():
            return k
    return None


def render_cat(col, key):
    icon, label, color = CATS[key]
    sub = CI[CI.cat == key]
    who_ = sub.cow.fillna("BARN")
    n = who_.nunique()
    with col.popover(f"{icon} {n} · {label}", use_container_width=True, disabled=n == 0):
        st.markdown(f"**{icon} {label}** · {pd.Timestamp(day):%a %d %b} until {hour:02d}:00")
        for who, g in sub.groupby(who_, sort=False):
            lines = "".join(
                f"<div style='margin-top:4px'><b>{r.title}</b>"
                f"{' · since ' + r.hhmm if isinstance(r.hhmm, str) else ''}<br>"
                f"<span class='label'>{r.reason}</span><br>➡️ {r.action}</div>"
                for r in g.itertuples())
            pic = ("<div style='font-size:2.4rem;width:56px;text-align:center'>🌡️</div>"
                   if who == "BARN" else avatar(who, color))
            name = "Whole barn" if who == "BARN" else f"Cow {who[1:]}"
            st.markdown(f"<div class='alert' style='border-left-color:{color};display:flex;"
                        f"gap:12px;align-items:flex-start'>{pic}<div><b style='font-size:1.05rem'>"
                        f"{name}</b>{lines}</div></div>", unsafe_allow_html=True)
            if who != "BARN":
                st.button(f"🐄 Open Cow {who[1:]}", key=f"cat{key}{who}",
                          on_click=lambda c_=who: st.session_state.update(cow=c_))



@st.cache_data
def team_zones():
    """Daily minutes at feed bunk / water / stalls per cow (team zone code, step 20),
    with her usual = mean of her previous <= 7 days."""
    if not TEAM_DAILY.exists():
        return None
    z = pd.read_csv(TEAM_DAILY)
    z["date"] = pd.to_datetime(z.date).dt.strftime("%Y-%m-%d")
    z = z.dropna(subset=["feed_min"]).sort_values(["cow", "date"])
    for c in ["feed_min", "water_min", "stalls_min"]:
        z[c + "_usual"] = z.groupby("cow")[c].transform(
            lambda x: x.shift(1).rolling(7, min_periods=3).mean())
    return z


# ---- timeline: last 3 days (what happened) · today (now) · next 3 days (what's coming)
@st.cache_data
def pen_milk_vs_usual():
    m = cow_milk().dropna(subset=["milk_normal"])
    g = m.groupby("date")
    full = g.size() == g.size().max()
    return (g.milk_kg.sum() - g.milk_normal.sum())[full]


SENS_COWS = set(hourly_cow().query("src == 'sensors'").cow)
N_SENS = len(SENS_COWS)
DOT = {"red": "🔴", "orange": "🟠", "yellow": "🟡", "green": "🟢", "grey": "⚪"}


def timeline_strip():
    """One short row per day: date + status only. 🟢 All good, else colour + red cows / total
    (past = happened, today = so far, coming = expected from the weather)."""
    i = days_all.index(day)
    past, future = days_all[max(0, i - 3):i], days_all[i + 1:i + 4]
    chk = LA_check[LA_check.code != "BARN"]
    cards = [("past", d) for d in past] + [("now", day)] + [("next", d) for d in future]
    ok = "🟢 All good"
    for kind, d in cards:
        t = thi.loc[d]
        p = red_risk(t.thi_max)
        if kind == "next":
            if cow != HERD and cow not in SENS_COWS:
                main = "—"
            elif cow == HERD:
                n_ = round(p * N_SENS) if pd.notna(p) else 0
                main = ok if n_ == 0 or risk_level(p) == "green" else \
                    f"{DOT[risk_level(p)]} {n_}/{N_SENS}"
            else:
                main = ok if risk_level(p) == "green" else f"{DOT[risk_level(p)]} {p:.0%}"
        else:
            cc = chk[(chk.date == d) & ((chk.hour <= hour) if kind == "now" else True)]
            who_ = [c for c in ALL_COWS if c not in CFG["muted"]] if cow == HERD else [cow]
            n_brd = sum(repro_status(c, d)["urgent"] for c in who_)
            if cow == HERD:
                n_red = cc.cow.nunique()
                main = f"🥵 {n_red}/{N_SENS}" if n_red else ""
            else:
                n_red = int((cc.cow == cow).sum())
                main = f"🥵 {n_red}×" if n_red else ""
            if not has("bolus"):          # no body temp: show what the farm CAN see
                mk_ = cow_milk()
                mk_ = mk_[(mk_.date == d) & (mk_.milk_kg < 0.85 * mk_.milk_normal)]
                if cow != HERD:
                    mk_ = mk_[mk_.cow == cow]
                main = f"🥛 {len(mk_)} milk drop{'s' if len(mk_) > 1 else ''}" \
                    if has("milk") and len(mk_) else ""
            main = " · ".join(x for x in [f"💕 {n_brd} to breed" if n_brd else "", main] if x) or ok
        sel = kind == "now"
        when = "Today" if sel else f"{pd.Timestamp(d):%a %d}"
        c1, c2 = st.columns([6, 1])
        c1.markdown(
            f"<div class='alert' style='margin:2px 0;padding:7px 14px;border-left-color:"
            f"{T['accent'] if sel else T['line']};{'font-weight:700;' if sel else ''}"
            f"display:flex;justify-content:space-between;align-items:center'>"
            f"<span>{when}</span><span style='font-size:1.05rem'>{main}</span></div>",
            unsafe_allow_html=True)
        if not sel:
            c2.button("View", key=f"tl{d}", use_container_width=True,
                      on_click=lambda d=d: st.session_state.update(day=d))


# ---- 🌅 morning watchlist (team "Morning Herd Check" idea, made past-only)
# Yesterday vs HER OWN previous <= 7 days: robust z = (value - median) / max(1.4826*MAD, floor);
# the herd's median z that day is removed (a hot day that moves everyone flags no one);
# score = strongest signal in the worrying direction. Uses only days before -> works live.
WL = {  # metric: (floor, direction: -1 low is bad, +1 high is bad, 0 both, words, unit, fmt)
    "milk_kg": (1.0, -1, "milk", "kg", ".1f"),
    "cbt_mean": (0.1, +1, "body temp", "°C", ".2f"),
    "cbt_hot_min": (15, +1, "time ≥39.5 °C", "min", ".0f"),
    "lying_h": (0.5, 0, "lying time", "h", ".1f"),
    "lying_bouts": (2, 0, "lying bouts", "", ".0f"),
    "feed_min": (15, -1, "time feeding", "min", ".0f"),
    "drink_min": (5, 0, "time at water", "min", ".0f"),
    "move_m": (100, 0, "walking", "m", ".0f"),
}


@st.cache_data
def watch_daily():
    mf = pd.read_parquet(RES / "03_minute_features.parquet",
                         columns=["cow", "minute", "date", "cbt_C", "ankle_lying", "uwb_move_cm"])
    pr = pd.read_parquet(RES / "04_minute_predictions.parquet",
                         columns=["cow", "minute", "pred_behavior"])
    df = mf[mf.date.isin(days)].merge(pr, on=["cow", "minute"], how="left")
    df["cbt"] = df.cbt_C.where(df.cbt_C.between(37.5, 42))
    df = df.sort_values(["cow", "minute"])
    df["bout"] = (df.ankle_lying.fillna(0).diff() == 1) & (df.cow == df.cow.shift())
    g = df.groupby(["cow", "date"])
    d = pd.DataFrame({
        "cbt_mean": g.cbt.mean(), "cbt_hot_min": g.cbt.agg(lambda x: (x >= 39.5).sum()),
        "cbt_cov": g.cbt.count() / 1440, "lying_h": g.ankle_lying.sum() / 60,
        "lying_bouts": g.bout.sum(), "lying_cov": g.ankle_lying.count() / 1440,
        "feed_min": g.pred_behavior.agg(lambda x: (x == "feeding").sum()),
        "drink_min": g.pred_behavior.agg(lambda x: (x == "drinking").sum()),
        "move_m": g.uwb_move_cm.sum() / 100, "uwb_cov": g.uwb_move_cm.count() / 1440,
    }).reset_index()
    for c in ["cbt_mean", "cbt_hot_min"]:
        d.loc[d.cbt_cov < 0.5, c] = np.nan
    for c in ["lying_h", "lying_bouts"]:
        d.loc[d.lying_cov < 0.5, c] = np.nan
    d.loc[d.uwb_cov < 0.5, "move_m"] = np.nan
    tz = team_zones()                  # team's validated zones, if step 20 has run
    if tz is not None:
        d = d.merge(tz[["cow", "date", "feed_min", "water_min"]].rename(
            columns={"feed_min": "zfeed", "water_min": "zwater"}), on=["cow", "date"], how="left")
        d["feed_min"] = d.zfeed.fillna(d.feed_min)
        d["drink_min"] = d.zwater.fillna(d.drink_min)
        d = d.drop(columns=["zfeed", "zwater"])
    mk = cow_milk()[["cow", "date", "milk_kg"]]
    d = mk[mk.date.isin(days)].merge(d, on=["cow", "date"], how="left")
    d = d.sort_values(["cow", "date"]).reset_index(drop=True)
    con = pd.DataFrame(index=d.index)
    for m, (floor, sign, *_rest) in WL.items():
        grp = d.groupby("cow")[m]
        med = grp.transform(lambda x: x.shift(1).rolling(7, min_periods=3).median())
        mad = grp.transform(lambda x: x.shift(1).rolling(7, min_periods=3)
                            .apply(lambda v: np.nanmedian(np.abs(v - np.nanmedian(v))), raw=True))
        z = ((d[m] - med) / np.maximum(1.4826 * mad, floor)).clip(-6, 6)
        z = z - z.groupby(d.date).transform("median")
        d[m + "_usual"], d[m + "_z"] = med, z
        con[m] = z.abs() if sign == 0 else sign * z
    d["score"] = con.clip(lower=0).max(axis=1, skipna=True)
    d["driver"] = con.fillna(-99).idxmax(axis=1).where(d.score > 0)
    d["n_strong"] = (con >= 2).sum(axis=1)
    d["n_meas"] = con.notna().sum(axis=1)
    d["reasons"] = [
        [m for m in con.columns[np.argsort(-con.loc[i].fillna(-9).to_numpy())] if con.loc[i, m] >= 2][:3]
        for i in d.index]
    return d


def watchlist_section():
    i = days.index(day) if day in days else -1
    if i <= 0:
        return
    yd = days[i - 1]
    w = watch_daily()
    w = w[(w.date == yd) & (w.score >= 2) & ~w.cow.isin(CFG["muted"])]
    w = w.sort_values(["n_strong", "score"], ascending=False)
    if cow != HERD:
        w = w[w.cow == cow]
    st.markdown(f"**🌅 Morning watchlist** · from yesterday ({pd.Timestamp(yd):%a %d %b})")
    if w.empty:
        tip("Nobody stood out yesterday compared with her own previous week."
                   if cow == HERD else f"Cow {cow[1:]} was not unusual yesterday.")
        return

    def line(r, m):
        _, _, words, unit, fmt = WL[m]
        v, u = r[m], r[m + "_usual"]
        arrow = "⬆️" if r[m + "_z"] > 0 else "⬇️"
        return f"{arrow} {words} {v:{fmt}} {unit} (her usual {u:{fmt}})"

    def show(rows):
        cols = st.columns(min(len(rows), 2))
        for k, r in enumerate(rows.to_dict("records")):
            col = cols[k % len(cols)]
            ring = CATS["orange"][2] if r["n_strong"] >= 2 or r["score"] >= 3 else CATS["yellow"][2]
            why = "<br>".join(line(r, m) for m in (r["reasons"] or [r["driver"]]))
            conf = ("camera/milk only" if r["n_meas"] <= 1 else
                    "full data" if r["n_meas"] >= 7 else f"partial data ({r['n_meas']}/8)")
            col.markdown(
                f"<div class='alert' style='border-left-color:{ring};display:flex;gap:10px;"
                f"align-items:flex-start'>{avatar(r['cow'], ring, 52)}<div><b>Cow {r['cow'][1:]}"
                f"</b> <span class='label'>· {int(r['n_strong'])} signal"
                f"{'s' if r['n_strong'] != 1 else ''} · {conf}</span><br>{why}</div></div>",
                unsafe_allow_html=True)
            col.button(f"🐄 Open Cow {r['cow'][1:]}", key=f"wl{r['cow']}",
                       on_click=lambda c_=r["cow"]: st.session_state.update(cow=c_))

    top = w.head(4)
    show(top)
    if len(w) > 4:
        with st.expander(f"+ {len(w) - 4} more cows on the watchlist"):
            show(w.iloc[4:])
    tip("Each cow vs her own previous week (past days only), with the herd's shift that day "
               "removed so a hot day doesn't flag everyone. Listed if a signal is ≥2 spreads from "
               "her usual; 2+ signals = stronger. 'Worth a look', not a diagnosis.")


if cow != HERD:
    al = al[(al.cow == cow) | (al.code == "BARN")]
    al_now = al[al.hour <= hour]
    ST = episode_status(al_now)
    PATS, TOPW, N_MORE, N_FIXED = triage(ST, al_now)


def _feedback_buttons(r, k):
    b1, b2, b3 = st.columns(3)
    if b1.button("✅ Done", key=f"d{day}{k}", use_container_width=True):
        pd.DataFrame([{"day": day, **r, "outcome": "done"}]).to_csv(
            FEEDBACK, mode="a", header=not FEEDBACK.exists(), index=False)
        st.toast("Logged")
    if b2.button("👍 Fine", key=f"n{day}{k}", use_container_width=True,
                 help="Nothing wrong - helps tune the alerts"):
        pd.DataFrame([{"day": day, **r, "outcome": "nothing wrong"}]).to_csv(
            FEEDBACK, mode="a", header=not FEEDBACK.exists(), index=False)
        st.toast("Logged — helps tune alerts")
    if r["code"] != "BARN":
        b3.button("🐄 Open", key=f"o{day}{k}", use_container_width=True,
                  on_click=lambda c_=r["cow"]: st.session_state.update(cow=c_))


def _card(r, k, buttons=False):
    who = "Whole barn" if r["code"] == "BARN" else f"Cow {r['cow'][1:]}"
    started = al_now[al_now.ep_id == r["ep_id"]].hhmm.min()
    dim = "opacity:.6;" if r["level"] == "RESOLVED" else ""
    st.markdown(f"<div class='alert {'barn' if r['code'] == 'BARN' else ''}' style='{dim}'>"
                f"<b>{LEVEL_ICON[r['level']]} {LEVEL_TXT[r['level']]} · {who} — "
                f"{WHAT.get(r['code'], r['code'])}</b><span class='label'> · since {started}</span>"
                f"{' <span class=label>🔕 quiet hours - held for the morning</span>' if r.get('quiet') and r['level'] == 'CHECK' else ''}"
                f"<br>{r['reason']}<br>➡️ {r['action']}</div>", unsafe_allow_html=True)
    if buttons:
        _feedback_buttons(r, k)


# ---- 📋 daily summary + 📳 phone notifications (grouped by % of herd for big herds)
def _cows(n):
    return ", ".join(f"Cow {c[1:]}" for c in sorted(n))


GATE_STAGES = {"now": "breed", "loss": "vet recheck", "check": "pregnancy check",
               "open": "start synch"}            # breeding groups that need hands on them today


def auto_actions(d, upto):
    """What the barn did BY ITSELF on day d up to hour upto: [(hour, icon, why, did)].
    Fans / soakers switch at their THI line (Auto mode, off 2 THI below the line so they don't flap);
    a very hot cow gets an extra soaker cycle; cows that need breeding work are held at the
    sort gate after morning milking."""
    out = []
    thi_ = H[H.date == d].set_index("hour").THI.sort_index()
    for name, label, icon in [("fans", "Fans", "🌀"), ("soakers", "Soakers", "🚿")]:
        if CFG[name] != "Auto" or cooling_ok(d) == "no":
            continue                                     # manual, or farmer said no for today
        thr, on = float(CFG[f"{name}_thi"]), False
        for h_, v in thi_.items():
            if h_ > upto or pd.isna(v):
                continue
            if not on and v >= thr:
                out.append((h_, icon, f"Barn THI reached {v:.0f} (line {thr:.0f})",
                            f"{label} turned on")); on = True
            elif on and v < thr - 2:
                out.append((h_, icon, f"Barn THI back down to {v:.0f}",
                            f"{label} turned off")); on = False
    if CFG.get("soakers") != "Off" and has("bolus"):
        a = LA_shown[(LA_shown.date == d) & (LA_shown.hour <= upto) & (LA_shown.level == "CHECK")
                     & (LA_shown.code == "HOT") & ~LA_shown.cow.isin(CFG["muted"])]
        a = a[a.reason.astype(str).str.contains("very high")].sort_values("hour")
        for r in a.drop_duplicates("cow").itertuples():
            out.append((int(r.hour), "🥵", f"Cow {r.cow[1:]} very hot ({r.reason})",
                        "Extra soaker cycle started, you got one message"))
    gh = int(CFG.get("gate_h", 5))
    if CFG.get("gate_auto", True) and has("health") and upto >= gh:
        grp = {}
        for c in ALL_COWS:
            if c not in CFG["muted"]:
                k_ = breeding_stage(c, d)[0]
                if k_ in GATE_STAGES:
                    grp.setdefault(k_, []).append(c)
        n = sum(len(v) for v in grp.values())
        if n:
            why = ", ".join(f"{len(v)} {GATE_STAGES[k_]}" for k_, v in grp.items())
            cows_ = sorted(c for v in grp.values() for c in v)
            out.append((gh, "🚪", f"{n} cow{'s' if n > 1 else ''} need breeding attention "
                                  f"({why})",
                        f"{CFG.get('gate', 'Door 5')} opened after milking to keep them: "
                        + _cows(cows_)))
    f = CFG.get("faults", {}).get(str(d))           # demo fault: the command did not work
    if f:
        ic_ = {"gate": "🚪", "fans": "🌀", "soakers": "🚿"}.get(f[0])
        out = [(h_, ic, why, did + " - ❌ did NOT respond") if ic == ic_ and h_ >= int(f[1])
               else (h_, ic, why, did) for h_, ic, why, did in out]
    for h_, dev, txt in fault_events(d, upto):        # equipment failed -> technician texted
        who, stat = tech_for(dev, d, h_)
        out.append((h_, "📲", txt, f"{who} ({stat}) texted automatically"))
    return sorted(out, key=lambda x: x[0])



def day_counts(d, upto=23):
    """Cows that went 🔴 (buzz-level) and cows only watched 🟡 on day d up to hour `upto`."""
    a = LA_shown[(LA_shown.date == d) & (LA_shown.cow != "BARN") & (LA_shown.hour <= upto)]
    red = set(a[a.level == "CHECK"].cow)
    return red, set(a[a.level == "WATCH"].cow) - red


def next_day_outlook(d):
    """Tomorrow's 🔴 risk from its max barn THI (the 3-day model) + pen milk change."""
    i = days_all.index(d)
    out = []
    if i + 1 < len(days_all):
        f_ = fc_thi(days_all[i + 1])
        p = red_risk(float(f_.max()) if f_ is not None and len(f_) else
                     float(thi.iloc[i + 1].thi_max))
        if pd.notna(p):
            n_ = round(p * N_SENS)
            lv = risk_level(p)
            out.append("Tomorrow " + ("🟢 low 🥵 risk" if lv == "green" or n_ == 0 else
                                      f"{DOT[lv]} ≈ {n_} of {N_SENS} cows may overheat"))
    ch, _ = pen_change(d)
    if has("milk"):
        out.append("pen milk tomorrow about usual" if abs(ch) < 0.5 else
               f"pen milk tomorrow ≈ {ch:+.0f} kg vs usual")
    return " · ".join(out)


def herd_pct():
    """(% healthy, healthy, monitored) right now - same rule as the Herd health card."""
    cows_ = [c for c in ALL_COWS if c not in CFG["muted"]]
    ill = CI[CI.cat.isin(["red", "orange", "yellow"]) & CI.cow.isin(cows_)
             & ~CI.title.str.startswith(("💕", "💉", "🤰", "🩺", "🔁", "❓", "📝"))].cow.nunique()
    n = len(cows_)
    return (100 * (n - ill) / n if n else 100.0), n - ill, n


def summary_lines(d, h, n_todo=None):
    """The daily brief for day d up to hour h: one headline, then Needs you / Done for you /
    Herd / Tomorrow. Shown on the To-do and Days tabs."""
    red, watch = day_counts(d, h)
    hd_ = H[(H.date == d) & (H.hour <= h)]
    tmax = float(hd_.THI.max()) if len(hd_) else np.nan
    auto = auto_actions(d, h)
    items = action_items() if d == day else []
    todo = [i for i in items if i["buttons"] and act_done(i["key"]) is None]
    n_done = sum(1 for i in items if act_done(i["key"]) is not None)
    # headline: what kind of day, what HerdStart did, what is left for you
    kind_ = ("Hot day" if tmax >= 78 else "Warm day" if tmax >= THI_HOT else "Cool day") \
        if pd.notna(tmax) else "Today"
    head = f"<b>{kind_}</b>" + (f" (barn THI up to {tmax:.0f})" if pd.notna(tmax) else "")
    head += (f" - {len(red)} of {N_SENS} cows overheated" if red and has("bolus", "ankle")
             else " - no cow overheated" if has("bolus", "ankle") else "")
    head += (f". HerdStart did {len(auto)} thing(s) by itself" if auto else "")
    head += (f"; <b>{len(todo)} need{'s' if len(todo) == 1 else ''} you</b>." if todo
             else "; <b>nothing needs you</b>." if d == day else ".")
    lines = [head]
    if todo:
        lines.append("👉 <b>Needs you:</b> " + " · ".join(
            i["title"] for i in sorted(todo, key=lambda x: ["red", "orange", "blue",
                                                             "yellow"].index(x["urg"]))[:4])
            + (f" <span class='label'>(+{len(todo) - 4} more below)</span>" if len(todo) > 4
               else ""))
    sub = "<div style='padding:2px 0 2px 22px;font-size:.93rem'>"
    if auto or n_done or d == day:
        rows_ = [f"{sub}<span class='label'>{h_:02d}:00</span> {ic} {why} → <b>{did}</b></div>"
                 for h_, ic, why, did in auto]
        if d == day:
            for name, label in [("fans", "Fans"), ("soakers", "Soakers")]:
                thr = float(CFG[f"{name}_thi"])
                up = hd.THI[(hd.index > h) & (hd.THI >= thr)] if "THI" in hd else []
                if CFG[name] == "Auto" and cooling_ok(d) != "no" and not equipment_state(name)[0] \
                        and len(up):
                    rows_.append(f"{sub}<span class='label'>~{int(up.index.min()):02d}:00</span> ⏭️ "
                                 f"next: {label.lower()} will turn on (THI forecast {thr:.0f}+)</div>")
        if n_done:
            rows_.append(f"{sub}✅ and you did {n_done} job(s) from ⚡ Do it now</div>")
        lines.append(f"🤖 <b>Done automatically ({len(auto)})</b>"
                     + ("".join(rows_) if rows_ else
                        " - nothing needed yet, all equipment on its normal setting"))
    if d == day:
        pct_, ok_, n_ = herd_pct()
        herd = [f"{pct_:.0f}% healthy ({ok_}/{n_})"]
        if watch and has("bolus", "ankle"):
            herd.append(f"🟡 {len(watch)} watched, settled by themselves")
        nm = int(CI.title.str.startswith("🥛").sum())
        if nm:
            herd.append(f"🥛 {nm} milk drop(s)")
        if has("health"):
            nb = sum(1 for c in ALL_COWS if c not in CFG["muted"]
                     and breeding_stage(c, d)[0] in GATE_STAGES)
            if nb:
                herd.append(f"💕 {nb} need breeding work")
        lines.append("🐄 <b>Herd:</b> " + " · ".join(herd))
    i = days_all.index(d)
    tm = next_day_outlook(d)
    if i + 1 < len(days_all) and cooling_plan(days_all[i + 1]):
        d2 = days_all[i + 1]
        dec = cooling_ok(d2)
        tm += (f"<br>{sub}🌀 Hot - automatic cooling planned: " + " · ".join(
            f"{lb.lower()} {a_:02d}:00–{b_:02d}:00" for lb, a_, b_ in cooling_plan(d2))
            + (" · ✅ <b>approved</b>" if dec == "yes" else
               " · ⛔ <b>denied</b> - you switch it yourself" if dec == "no" else
               " · <b>approve or deny below</b> (no answer = it runs)") + "</div>")
    lines.append("📆 <b>Tomorrow:</b> " + tm.replace("Tomorrow ", ""))
    return lines


def summary_data(d, h):
    """Everything the daily brief shows, as data (the card below draws it)."""
    red, watch = day_counts(d, h)
    hd_ = H[(H.date == d) & (H.hour <= h)]
    tmax = float(hd_.THI.max()) if len(hd_) else np.nan
    items = action_items() if d == day else []
    order = ["red", "orange", "blue", "yellow"]
    todo = sorted([i for i in items if i["buttons"] and act_done(i["key"]) is None],
                  key=lambda x: order.index(x["urg"]))
    nxt = []
    if d == day:
        for name, label in [("fans", "Fans"), ("soakers", "Soakers")]:
            thr = float(CFG[f"{name}_thi"])
            up = hd.THI[(hd.index > h) & (hd.THI >= thr)] if "THI" in hd else []
            if CFG[name] == "Auto" and cooling_ok(d) != "no" and not equipment_state(name)[0] \
                    and len(up):
                nxt.append((int(up.index.min()), f"{label} will turn on", f"THI forecast {thr:.0f}+"))
    herd = []
    if d == day:
        pct_, ok_, n_ = herd_pct()
        if watch and has("bolus", "ankle"):
            herd.append(f"🟡 {len(watch)} watched, settled by themselves")
        nm = int(CI.title.str.startswith("🥛").sum())
        if nm:
            herd.append(f"🥛 {nm} milk drop{'s' if nm > 1 else ''}")
        if has("health"):
            nb = sum(1 for c in ALL_COWS if c not in CFG["muted"]
                     and breeding_stage(c, d)[0] in GATE_STAGES)
            if nb:
                herd.append(f"💕 {nb} need breeding work")
    else:
        pct_, ok_, n_ = np.nan, 0, 0
    i = days_all.index(d)
    d2 = days_all[i + 1] if i + 1 < len(days_all) else None
    return dict(red=red, tmax=tmax, auto=auto_actions(d, h), todo=todo,
                n_done=sum(1 for i_ in items if act_done(i_["key"]) is not None), next=nxt,
                pct=pct_, ok=ok_, n=n_, herd=herd, tomorrow=next_day_outlook(d).replace(
                    "Tomorrow ", ""), d2=d2, plan=cooling_plan(d2) if d2 else [],
                dec=cooling_ok(d2) if d2 else None)


def day_calendar():
    """Fare-calendar style day picker: each day shows its hottest barn THI and how many cows
    needed a check - tap a day to open it (like airlines show a price under each date)."""
    st.markdown(f"""<style>
div.element-container:has(.calrow) + div[data-testid="stHorizontalBlock"] button,
div.element-container:has(.calrow) + div[data-testid="stHorizontalBlock"] button p{{
  white-space:pre-line;line-height:1.15;font-size:.72rem;padding:3px 0;min-height:58px}}
.calhead{{display:grid;grid-template-columns:repeat(7,1fr);text-align:center;
  font-size:.72rem;color:{T['mute']};font-weight:700;margin:2px 0}}
</style>""", unsafe_allow_html=True)
    ds = [pd.Timestamp(d) for d in days]
    first = min(ds) - pd.Timedelta(days=min(ds).weekday())          # Monday of first week
    last = max(ds) + pd.Timedelta(days=6 - max(ds).weekday())
    span = (f"{min(ds):%B %Y}" if min(ds).month == max(ds).month
            else f"{min(ds):%b} – {max(ds):%b %Y}")
    st.markdown(f"##### 📅 Pick a day · {span}")
    st.markdown("<div class='calhead'>" + "".join(f"<span>{w}</span>" for w in "MTWTFSS")
                + "</div>", unsafe_allow_html=True)
    have = {pd.Timestamp(d): d for d in days}
    week = first
    while week <= last:
        st.markdown("<span class='calrow'></span>", unsafe_allow_html=True)
        for c_, k_ in zip(st.columns(7), range(7)):
            t_ = week + pd.Timedelta(days=k_)
            d = have.get(t_)
            if d is None:
                c_.markdown(f"<div style='text-align:center;color:{T['mute']};opacity:.45;"
                            f"font-size:.72rem;padding-top:6px'>{t_.day}</div>",
                            unsafe_allow_html=True)
                continue
            tmax = float(thi.loc[d, "thi_max"])
            heat = "🔥" if tmax >= THI_HOT else "🌤️" if tmax >= THI0 else "🌙"
            n_red = len(day_counts(d)[0])
            dot = "🟢" if n_red == 0 else "🟡" if n_red <= 2 else "🔴"
            c_.button(f"{t_.day}\n{heat}{tmax:.0f}\n{dot}{n_red}", key=f"cal{d}",
                      use_container_width=True,
                      type="primary" if d == st.session_state.day else "secondary",
                      help=f"{t_:%a %d %b} · hottest barn THI {tmax:.0f} · "
                           f"{n_red} cow(s) needed a check",
                      on_click=lambda d=d: st.session_state.update(day=d))
        week += pd.Timedelta(days=7)
    st.button("📅 Today (forecast)", key="calTODAY", use_container_width=True,
              on_click=lambda: st.session_state.update(day=TODAY))
    tip(f"Top: date · middle: hottest barn THI (🔥 ≥ {THI_HOT:.0f}, 🌤️ ≥ {THI0:.0f}) · "
               "bottom: cows that needed a check (🟢 0 · 🟡 1–2 · 🔴 3+).")


def summary_card(n_todo=None):
    S = summary_data(day, hour)
    ink, mute, line, card, chip = T["ink"], T["mute"], T["line"], T["card"], T["chip"]
    tmax = S["tmax"]
    if pd.isna(tmax):
        icon, kind_ = "🌤️", "Today"
    else:
        icon, kind_ = (("🔥", "Hot day") if tmax >= 78 else ("☀️", "Warm day") if tmax >= THI_HOT
                       else ("🌤️", "Cool day"))
    sub = [f"barn THI up to {tmax:.0f}"] if pd.notna(tmax) else []
    if has("bolus", "ankle"):
        sub.append(f"{len(S['red'])} of {N_SENS} cows overheated" if S["red"]
                   else "no cow overheated")
    hcol = ("#3fa45b" if S["pct"] >= 90 else CATS["orange"][2] if S["pct"] >= 75
            else CATS["red"][2]) if pd.notna(S["pct"]) else mute
    ntodo = len(S["todo"])

    def stat(num, lab, col):
        return (f"<div class='sm-stat'><div class='sm-num' style='color:{col}'>{num}</div>"
                f"<div class='sm-lab'>{lab}</div></div>")

    stats = (stat(len(S["auto"]), "done by HerdStart", T["accent"])
             + stat(ntodo, "need you" if ntodo != 1 else "needs you",
                    CATS[S["todo"][0]["urg"]][2] if ntodo else "#3fa45b")
             + (stat(f"{S['pct']:.0f}%", f"healthy · {S['ok']}/{S['n']}", hcol)
                if pd.notna(S["pct"]) else ""))
    chips = "".join(f"<span class='sm-chip'>{c}</span>" for c in S["herd"])
    # 👉 needs you
    if S["todo"]:
        need = "".join(f"<div class='sm-need' style='border-left-color:{CATS[t['urg']][2]}'>"
                       f"{t['title']}</div>" for t in S["todo"][:5])
        if ntodo > 5:
            need += f"<div class='sm-lab'>+{ntodo - 5} more in ⚡ Do it now</div>"
    else:
        need = "<div class='sm-ok'>✓ Nothing right now - HerdStart has it covered</div>"
    if S["n_done"]:
        need += f"<div class='sm-lab' style='margin-top:6px'>✅ you did {S['n_done']} job(s) today</div>"
    # 🤖 timeline
    def _short(ic, why, did):                          # gate: short bold line, cows below
        if "❌" in did:
            return (f"{did.split(' turned')[0].split(' opened')[0]} did NOT respond ❌",
                    why + " · see ⚡ Do it now")
        if ic == "🚪" and ": " in did:
            head, cows_ = did.split(": ", 1)
            n_ = len(cows_.split(","))
            return (f"{head.split(' opened')[0]} held {n_} cow{'s' if n_ > 1 else ''} after "
                    "milking", f"{cows_} · {why.split('(', 1)[-1].rstrip(')')}")
        return did, why

    ev = [(f"{h_:02d}:00", ic, *_short(ic, why, did), False) for h_, ic, why, did in S["auto"]] + \
         [(f"~{h_:02d}:00", "⏭️", did, why, True) for h_, did, why in S["next"]]
    tl = "".join(f"<div class='sm-ev{' sm-next' if nx else ''}'><span class='sm-t'>{t_}</span>"
                 f"<span class='sm-dot'>{ic}</span><div><b>{did}</b>"
                 f"<div class='sm-lab'>{why}</div></div></div>" for t_, ic, did, why, nx in ev) \
        or "<div class='sm-lab'>Nothing needed yet - equipment on its normal setting.</div>"
    # 📆 tomorrow
    tom = ""
    if S["d2"] is not None:
        plan = "".join(f"<span class='sm-chip'>{'🌀' if lb == 'Fans' else '🚿'} {lb} "
                       f"{a_:02d}–{b_:02d} h</span>" for lb, a_, b_ in S["plan"])
        badge = ""
        if S["plan"]:
            badge = ("<span class='sm-badge' style='background:#3fa45b'>✅ approved</span>"
                     if S["dec"] == "yes" else
                     f"<span class='sm-badge' style='background:{CATS['red'][2]}'>⛔ denied - "
                     "you switch it</span>" if S["dec"] == "no" else
                     (f"<span class='sm-badge' style='background:{CATS['orange'][2]}'>"
                      "waiting for your OK</span>" if CFG.get("cool_ask") else
                      "<span class='sm-badge' style='background:#3fa45b'>🤖 runs by itself</span>"))
        tom = (f"<div class='sm-tom'><div class='sm-h'>📆 Tomorrow · "
               f"{pd.Timestamp(S['d2']):%a %d %b}</div><div>{S['tomorrow']}</div>"
               + (f"<div style='margin-top:6px'>Automatic cooling: {plan} {badge}</div>"
                  if S["plan"] else "")
               + f"<div class='sm-lab' style='margin-top:4px'>From the {fc_label()}</div></div>")
    st.markdown(f"""<style>
.sm{{background:{card};border:1px solid {line};border-radius:18px;padding:16px 18px;margin:2px 0 8px}}
.sm-top{{display:flex;align-items:center;gap:14px;flex-wrap:wrap}}
.sm-icon{{font-size:2.6rem;line-height:1}}
.sm-kind{{font-size:1.45rem;font-weight:700;font-family:{T['font']};color:{ink}}}
.sm-sub,.sm-lab{{color:{mute};font-size:.84rem}}
.sm-stats{{display:flex;gap:10px;margin:12px 0 4px;flex-wrap:wrap}}
.sm-stat{{flex:1 1 110px;background:{chip};border-radius:12px;padding:8px 12px}}
.sm-num{{font-size:1.7rem;font-weight:700;line-height:1.1}}
.sm-chip{{display:inline-block;background:{chip};border-radius:999px;padding:2px 10px;
  margin:4px 6px 0 0;font-size:.84rem;color:{ink}}}
.sm-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:14px;
  margin-top:12px}}
.sm-box{{border-top:1px solid {line};padding-top:10px;min-width:0}}
.sm-h{{font-size:.78rem;letter-spacing:.06em;text-transform:uppercase;font-weight:700;
  color:{mute};margin-bottom:6px}}
.sm-need{{border-left:4px solid;padding:3px 0 3px 9px;margin:4px 0;color:{ink}}}
.sm-ok{{color:#3fa45b;font-weight:600}}
.sm-ev{{display:grid;grid-template-columns:48px 24px 1fr;gap:4px;padding:4px 0}}
.sm-t{{color:{mute};font-size:.84rem;font-variant-numeric:tabular-nums;padding-top:1px}}
.sm-dot{{text-align:center}}
.sm-next{{opacity:.6}}
.sm-tom{{border-top:1px solid {line};margin-top:12px;padding-top:10px}}
.sm-badge{{display:inline-block;color:#fff;border-radius:999px;padding:2px 10px;
  font-size:.8rem;font-weight:600;margin-left:4px}}
</style>
<div class='sm'>
 <div class='sm-top'><div class='sm-icon'>{icon}</div><div>
  <div class='sm-lab'>📋 TODAY IN ONE LOOK · {pd.Timestamp(day):%a %d %b} until {hour:02d}:00
   · 📱 sent at {int(CFG['summary_h']):02d}:00</div>
  <div class='sm-kind'>{kind_}</div><div class='sm-sub'>{' · '.join(sub)}</div></div></div>
 <div class='sm-stats'>{stats}</div>
 <div>{chips}</div>
 <div class='sm-grid'>
  <div class='sm-box'><div class='sm-h'>👉 Needs you</div>{need}</div>
  <div class='sm-box'><div class='sm-h'>🤖 Done automatically</div>{tl}</div>
 </div>
 {tom}
</div>""", unsafe_allow_html=True)
    cooling_buttons()

def phone_plan(d, upto=23, mode=None):
    """What buzzes the phone on day d: [(hour, kind, text, held_for_quiet)].
    Only things a person must do: 💕 breeding, 🤒 sickness, 🦠 outbreak, 🔧 equipment fault
    (+ one morning summary). Heat / cooling is automatic and never buzzes - it is in the
    summary. mode='Every cow' returns what the OLD rule (one buzz per alert) would have sent,
    to show the time saved."""
    sh = int(CFG["summary_h"])
    out = []
    i = days_all.index(d)
    prev = days_all[i - 1] if i > 0 else None
    if mode == "Every cow":                            # old behaviour, for comparison only
        a = LA_shown[(LA_shown.date == d) & (LA_shown.hour <= upto)]
        out = [(r.hour, "cow", r.reason, False) for r in a[a.level == "CHECK"].itertuples()]
        return out + ([(sh, "summary", "", False)] if sh <= upto else [])
    for h_, k, why, src in emergencies(d, upto):        # 🚨 always buzzes, even at night
        out.append((h_, "emergency", f"🚨 {EMERG[k][0]} - {EMERG[k][1].split('.')[0]}", False))
    if sh <= upto:
        sk_y = {e[1] for e in sick_events(prev)} if prev else set()
        txt = ("📋 Morning summary · Yesterday: "
               + (f"🤒 {len(sk_y)} cow(s) showed sickness signs" if sk_y else "🟢 no sick cows")
               + (f" · 🤖 HerdStart did {len(auto_actions(prev, 23))} thing(s) by itself"
                  if prev and auto_actions(prev, 23) else "")
               + (" · Today 🌀 cooling runs by itself: " + ", ".join(
                   f"{lb.lower()} from {a_:02d}:00" for lb, a_, _ in cooling_plan(d))
                  + (" (paused by you - switch it yourself)" if cooling_ok(d) == "no" else "")
                  if cooling_plan(d) else "")
               + " · {held}")
        out.append((sh, "summary", txt, False))
    brd = [c for c in ALL_COWS if c not in CFG["muted"] and repro_status(c, d)["urgent"]]
    if brd and sh <= upto:      # breeding can't wait: own message, never held
        out.append((sh, "breed", "💕 Breed today: " + "; ".join(
            f"Cow {c[1:]} ({repro_status(c, d)['blue'][0].split(' ', 1)[1].replace(' today', '')})"
            for c in brd) + " - the window is hours", False))
    ob = outbreak_check(d, upto)
    ob_cows = set(ob[1]) if ob else set()
    # sickness: one buzz per batch of new sick cows at the same hour
    sick = sick_events(d, upto)
    for h_ in sorted({e[0] for e in sick}):
        new = [e for e in sick if e[0] == h_]
        out.append((h_, "sick", "🤒 Check " + "; ".join(f"Cow {c[1:]} ({t[2:]})" for _, c, t in new)
                    + " - see ⚡ Do it now / 📞 Vet", in_quiet(h_) and not
                    any(t.startswith("🤒") for _, _, t in new)))
    if ob:
        out.append((max(ob[0], 0), "outbreak", f"🦠 Possible outbreak - {len(ob[1])} cows sick in "
                    f"48 h ({_cows(ob[1])}). Call your vet; keep sick cows apart", False))
    for h_, dev, txt in fault_events(d, upto):
        out.append((h_, "fault", f"🔧 {txt}", False))     # broken equipment: never held
    if CFG.get("cool_ask") and upto >= 18 and i + 1 < len(days_all):
        plan = cooling_plan(days_all[i + 1])
        if plan and cooling_ok(days_all[i + 1]) is None:
            out.append((18, "plan", "📅 Tomorrow is hot - automatic " + ", ".join(
                f"{lb.lower()} {a_:02d}:00–{b_:02d}:00" for lb, a_, b_ in plan)
                + ". Approve or deny in HerdStart", False))
    return _fill_held(out, sh)


def _fill_held(out, sh):
    """Put the number of night messages held until morning into the summary text."""
    n = sum(1 for o in out if o[3] and o[0] < sh)
    out = [(h_, k_, t_.replace(" · {held}", f" · {n} night alert(s) held for you" if n else ""),
            q_) if k_ == "summary" else (h_, k_, t_, q_) for h_, k_, t_, q_ in out]
    return sorted(out, key=lambda x: x[0])


def render_bell():
    """🔔 top-right. Opens on 'Important': check-now, repeat patterns, top 3 watched."""
    checks = ST[ST.level == "CHECK"].sort_values("hour", ascending=False)
    plan = phone_plan(day, hour)
    n_buzz = sum(1 for p_ in plan if not p_[3])
    pop = bell_ph.popover(f"🔔 {n_buzz}" if n_buzz else "🔔", use_container_width=True)
    with pop:
        scope = "" if cow == HERD else f" · Cow {cow[1:]} + barn"
        st.markdown(f"**Notifications** · {pd.Timestamp(day):%a %d %b} until {hour:02d}:00{scope}")
        every = len(phone_plan(day, hour, "Every cow"))
        mode_txt = ("only 🚨 emergencies (tornado, flash flood, fire), breeding, sickness, "
                    "outbreak and broken equipment buzz - "
                    "heat is handled automatically and goes in the summary")
        with st.expander(f"📳 Sent to your phone today: {n_buzz}"
                         + (f" (the old way: {every})" if every > len(plan) else ""),
                         expanded=True):
            if not plan:
                tip("Nothing sent yet today.")
            for h_, kind, txt, held in plan:
                st.markdown(f"<div style='margin:3px 0'><b>{h_:02d}:00</b> · {txt}"
                            f"{' <span class=label>🔕 held for the morning</span>' if held else ''}"
                            "</div>", unsafe_allow_html=True)
            tip(f"Setting: {mode_txt}. Change it in ⚙️ Settings → phone.")
        show_all = st.toggle("Show everything", key="bell_all",
                             help="Off: only what may need you. On: every episode today.")
        k = 0
        if not show_all:
            if checks.empty and PATS.empty and TOPW.empty:
                tip("Nothing needs you right now.")
            for r in checks.to_dict("records"):
                _card(r, k, buttons=True); k += 1
            for r in PATS.to_dict("records"):
                st.markdown(f"<div class='alert barn'><b>🔁 Pattern · Cow {r['cow'][1:]}</b><br>"
                            f"Out of her usual range {int(r['n_ep'])} times today - each fixed "
                            "itself.<br>➡️ Take one look at her on the evening walk</div>",
                            unsafe_allow_html=True)
                st.button("🐄 Open", key=f"pat{day}{r['cow']}",
                          on_click=lambda c_=r["cow"]: st.session_state.update(cow=c_))
            if len(TOPW):
                st.markdown("<p class='label'>👀 Most likely to need you next</p>",
                            unsafe_allow_html=True)
                for r in TOPW.to_dict("records"):
                    _card(r, k); k += 1
            rest = []
            if N_MORE:
                rest.append(f"{N_MORE} more being watched")
            if N_FIXED:
                rest.append(f"{N_FIXED} fixed themselves")
            if rest:
                tip("+ " + " · ".join(rest) + " (turn on 'Show everything')")
        else:
            order = ST.assign(rank=ST.level.map({"CHECK": 0, "WATCH": 1, "RESOLVED": 2})) \
                      .sort_values(["rank", "hour"], ascending=[True, False])
            for r in order.to_dict("records"):
                _card(r, k, buttons=r["level"] == "CHECK"); k += 1
            if order.empty:
                tip("Nothing so far today.")

render_bell()


# ================================================================== 📡 SENSORS PAGE
SD = BASE / "mmcows/sensor_data"
TZ = "America/Chicago"
# key, label, unit, format, device, what it tells you
SENS = [
    ("body_C", "Body temperature", "°C", ".2f", "Rumen bolus",
     "Core temperature. ≥ 39.2 °C for long = heat strain"),
    ("neck_temp", "Collar temperature", "°C", ".1f", "Neck collar",
     "Device temperature - follows the air around her"),
    ("activity", "Movement", "m/s²", ".2f", "Collar accelerometer",
     "How much she is moving (shaking of the collar)"),
    ("mag_uT", "Magnetic field", "µT", ".1f", "Collar magnetometer",
     "Compass sensor - changes when she turns"),
    ("pitch", "Head angle", "°", ".0f", "Collar orientation",
     "Head down (eating / drinking) vs head up"),
    ("roll", "Neck roll", "°", ".0f", "Collar orientation", "Tilt of the neck sideways"),
    ("yaw", "Facing direction", "°", ".0f", "Collar orientation", "Which way she is facing"),
    ("neck_height_cm", "Neck height", "cm", ".0f", "Collar air-pressure sensor",
     "Vs her usual standing height - drops when she lies down"),
    ("pressure_hPa", "Air pressure", "hPa", ".1f", "Collar air-pressure sensor",
     "Raw reading behind neck height"),
    ("moved_m", "Walking", "m/min", ".1f", "UWB location tag", "Distance moved per minute"),
    ("x_m", "Position east-west", "m", ".1f", "UWB location tag", "Where she is in the pen"),
    ("y_m", "Position north-south", "m", ".1f", "UWB location tag", "Where she is in the pen"),
    ("anchors", "Location anchors heard", "", ".1f", "UWB radio",
     "Fewer anchors = less precise position"),
    ("los_pct", "Clear line to anchors", "%", ".0f", "UWB radio", "Signal quality"),
    ("rssi", "Radio signal", "dBm", ".0f", "UWB radio", "Signal strength"),
    ("lying", "Lying", "% of time", ".0f", "Ankle tag", "From the angle of her leg"),
    ("ank_x", "Leg tilt X", "g", ".2f", "Ankle accelerometer", "Raw leg orientation"),
    ("ank_y", "Leg tilt Y", "g", ".2f", "Ankle accelerometer", "Raw leg orientation"),
    ("ank_z", "Leg tilt Z", "g", ".2f", "Ankle accelerometer", "Raw leg orientation"),
    ("cam_gap_m", "Camera vs tag position", "m", ".1f", "Cameras (25 Jul)",
     "Distance between the camera's 3D position and the UWB tag - both systems agree if small"),
]
DEV_SRC = {"🌡️ Inside": "bolus", "🦒 Neck collar": "collar", "📍 Location": "uwb",
           "🦶 Ankle": "ankle", "📹 Camera": "camera"}
GROUPS = {"Rumen bolus": "🌡️ Inside", "Neck collar": "🦒 Neck collar",
          "Collar accelerometer": "🦒 Neck collar", "Collar magnetometer": "🦒 Neck collar",
          "Collar orientation": "🦒 Neck collar", "Collar air-pressure sensor": "🦒 Neck collar",
          "UWB location tag": "📍 Location", "UWB radio": "📍 Location",
          "Ankle tag": "🦶 Ankle", "Ankle accelerometer": "🦶 Ankle",
          "Cameras (25 Jul)": "📹 Camera"}


def day_bounds(d):
    t0 = pd.Timestamp(d).tz_localize(TZ)
    return int(t0.timestamp()), int((t0 + pd.Timedelta(days=1)).timestamp())


@st.cache_data(max_entries=60, show_spinner="Reading her sensors…")
def cow_minutes(cow, d):
    """Every sensor on one cow for one day, averaged per minute."""
    tag, md = "T" + cow[1:], pd.Timestamp(d).strftime("%m%d")
    t0, t1 = day_bounds(d)

    def rd(path, cols):
        if not path.exists():
            return None
        x = pd.read_csv(path, usecols=cols)
        x = x[(x.timestamp >= t0) & (x.timestamp < t1)].copy()
        x["minute"] = (x.timestamp // 60 * 60).astype("int64")
        return x if len(x) else None

    parts = []
    x = rd(SD / f"main_data/immu/{tag}/{tag}_{md}.csv",
           ["timestamp", "accel_x_mps2", "accel_y_mps2", "accel_z_mps2", "mag_x_uT", "mag_y_uT",
            "mag_z_uT"])
    if x is not None:
        x["acc"] = np.sqrt(x.accel_x_mps2**2 + x.accel_y_mps2**2 + x.accel_z_mps2**2)
        x["mag"] = np.sqrt(x.mag_x_uT**2 + x.mag_y_uT**2 + x.mag_z_uT**2)
        parts.append(x.groupby("minute").agg(activity=("acc", "std"), mag_uT=("mag", "mean")))
    x = rd(SD / f"sub_data/head_direction/{tag}/{tag}_{md}.csv",
           ["timestamp", "roll", "pitch", "yaw"])
    if x is not None:
        x["ys"], x["yc"] = np.sin(np.radians(x.yaw)), np.cos(np.radians(x.yaw))
        g = x.groupby("minute")
        hdm = g[["roll", "pitch"]].mean()
        hdm["yaw"] = np.degrees(np.arctan2(g.ys.mean(), g.yc.mean())) % 360
        parts.append(hdm)
    x = rd(SD / f"main_data/pressure/{tag}/{tag}_{md}.csv",
           ["timestamp", "pressure_Pa", "elevation_m"])
    if x is not None:
        g = x.groupby("minute")
        pm = pd.DataFrame({"pressure_hPa": g.pressure_Pa.mean() / 100,
                           "elev": g.elevation_m.mean()})
        # 'standing height' = her upper-quantile neck elevation over the day
        pm["neck_height_cm"] = (pm.elev - pm.elev.quantile(0.8)) * 100
        parts.append(pm.drop(columns="elev"))
    x = rd(SD / f"main_data/uwb/{tag}/{tag}_{md}.csv",
           ["timestamp", "coord_x_cm", "coord_y_cm"])
    if x is not None:
        x = x.sort_values("timestamp")
        x["step"] = np.hypot(x.coord_x_cm.diff(), x.coord_y_cm.diff()).where(
            x.timestamp.diff() <= 60) / 100
        g = x.groupby("minute")
        parts.append(pd.DataFrame({"x_m": g.coord_x_cm.mean() / 100,
                                   "y_m": g.coord_y_cm.mean() / 100,
                                   "moved_m": g.step.sum(min_count=1),
                                   "_ux": g.coord_x_cm.mean(), "_uy": g.coord_y_cm.mean()}))
    x = rd(SD / f"sub_data/uwb_distance/{tag}/{tag}_{md}.csv",
           ["timestamp", "anchor_id", "LOS_probability", "RSSI_dBm"])
    if x is not None:
        per = x.groupby(["minute", "timestamp"]).anchor_id.nunique().groupby("minute").mean()
        g = x.groupby("minute")
        parts.append(pd.DataFrame({"anchors": per, "los_pct": g.LOS_probability.mean(),
                                   "rssi": g.RSSI_dBm.mean()}))
    x = rd(SD / f"main_data/ankle/{cow}/{cow}_{md}.csv", ["timestamp", "lying"])
    if x is not None:
        parts.append(x.groupby("minute").lying.mean().mul(100).to_frame())
    x = rd(SD / f"sub_data/ankle_accel/{cow}.csv", ["timestamp", "accel_x", "accel_y", "accel_z"])
    if x is not None:
        parts.append(x.groupby("minute")[["accel_x", "accel_y", "accel_z"]].mean()
                     .rename(columns={"accel_x": "ank_x", "accel_y": "ank_y", "accel_z": "ank_z"}))
    x = rd(SD / f"main_data/cbt/{cow}.csv", ["timestamp", "temperature_C"])
    if x is not None:
        x = x[x.temperature_C.between(37.5, 42)]
        parts.append(x.groupby("minute").temperature_C.mean().rename("body_C").to_frame())
    x = rd(SD / f"sub_data/neck_dev_temp/{tag}.csv", ["timestamp", "temperature_C"])
    if x is not None:
        parts.append(x.groupby("minute").temperature_C.mean().rename("neck_temp").to_frame())
    x = rd(SD / f"sub_data/visual_location/{cow}/{cow}_{md}.csv",
           ["timestamp", "loc_x_cm", "loc_y_cm"])
    if x is not None:
        parts.append(x.groupby("minute")[["loc_x_cm", "loc_y_cm"]].mean())
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, axis=1)
    if {"loc_x_cm", "_ux"} <= set(df.columns):
        df["cam_gap_m"] = np.hypot(df.loc_x_cm - df._ux, df.loc_y_cm - df._uy) / 100
    df = df.drop(columns=[c for c in ["_ux", "_uy", "loc_x_cm", "loc_y_cm"] if c in df])
    df.index.name = "minute"
    df = df.reset_index()
    df["hour"] = pd.to_datetime(df.minute, unit="s", utc=True).dt.tz_convert(TZ).dt.hour
    return df


@st.cache_data(max_entries=60)
def barn_sensors(d):
    t0, t1 = day_bounds(d)
    out = {}
    for i in range(1, 7):
        f = SD / f"main_data/thi/S{i:02d}.csv"
        if f.exists():
            x = pd.read_csv(f)
            x = x[(x.timestamp >= t0) & (x.timestamp < t1)]
            x["hour"] = pd.to_datetime(x.timestamp, unit="s", utc=True).dt.tz_convert(TZ).dt.hour
            out[f"S{i:02d}"] = x.groupby("hour").THI.mean()
    return pd.DataFrame(out)


def status(now_v, norm_v, sd):
    if pd.isna(now_v) or pd.isna(norm_v) or not sd or pd.isna(sd):
        return "⚪", np.nan
    z = (now_v - norm_v) / sd
    return ("🔴" if abs(z) >= CFG["z_red"] else "🟠" if abs(z) >= CFG["z_amber"] else "🟢"), z


GAUGE_SD = 3.0      # bar spans her normal ± 3 spreads


def gauge(z, left="low", right="high", mid="normal", note="", bare=False):
    """Bar 🔴🟠🟢🟠🔴: green middle = normal, orange = unusual (>= z_amber spreads),
    red = very unusual (>= z_red); a ▼ triangle marks the reading at that time."""
    G, O, R = "#3fa45b", "#e8862a", "#d64545"
    ka = 50 * float(CFG["z_amber"]) / GAUGE_SD          # % from centre where orange starts
    kr = 50 * float(CFG["z_red"]) / GAUGE_SD            # % from centre where red starts
    stops = [(R, 0), (R, 50 - kr - 3), (O, 50 - kr + 3), (O, 50 - ka - 3), (G, 50 - ka + 3),
             (G, 50 + ka - 3), (O, 50 + ka + 3), (O, 50 + kr - 3), (R, 50 + kr + 3), (R, 100)]
    grad = "linear-gradient(90deg," + ",".join(f"{c} {max(0, min(100, q)):.1f}%"
                                               for c, q in stops) + ")"
    if pd.isna(z):
        return (f"<div style='height:12px;border-radius:6px;background:{T['line']};margin:14px 0 2px'>"
                f"</div><div class='label' style='font-size:.72rem;text-align:center'>"
                "no normal yet</div>")
    pos = float(np.clip(50 + z / GAUGE_SD * 50, 1, 99))
    return (f"<div style='position:relative;height:12px;border-radius:6px;background:{grad};"
            f"margin:16px 0 2px'>"
            f"<div style='position:absolute;left:calc({pos:.1f}% - 8px);top:-13px;width:0;height:0;"
            f"border-left:8px solid transparent;border-right:8px solid transparent;"
            f"border-top:12px solid {T['ink']}'></div>"
            f"<div style='position:absolute;left:calc({pos:.1f}% - 1px);top:0;width:2px;"
            f"height:12px;background:{T['ink']}'></div></div>"
            + ("" if bare else
            f"<div style='display:flex;justify-content:space-between;font-size:.7rem;"
            f"color:{T['mute']}'><span>{left}</span><span>{mid}{note}</span><span>{right}</span>"
            f"</div>"))


GAUGE_LEGEND = ("<p class='label' style='margin:2px 0 8px'>▼ = reading at the selected time · "
                "🟢 normal · 🟠 unusual · 🔴 very unusual (left = lower, right = higher)</p>")


TECHNICAL = {"anchors", "los_pct", "rssi", "ank_x", "ank_y", "ank_z", "pressure_hPa",
             "mag_uT", "roll", "yaw"}


def equipment_state(name):
    mode, thr = CFG[name], float(CFG[f"{name}_thi"])
    if mode == "On":
        return True, "on (manual)"
    if mode == "Off":
        return False, "off (manual)"
    on = now.THI >= thr
    return on, f"{'on' if on else 'off'} (auto: barn THI {now.THI:.0f} {'≥' if on else '<'} {thr:.0f})"


def _sys_icons():
    """Top bar: what is running right now - 🌀 fans, 🚿 soakers, 📹 live camera."""
    try:
        f_on, s_on = equipment_state("fans")[0], equipment_state("soakers")[0]
    except Exception:
        f_on = s_on = False

    def ic(e, lab_, on):
        return (f"<span title='{lab_}: {'on' if on else 'off'}' style='opacity:{1 if on else .3};"
                f"margin:0 7px;font-size:1.25rem;position:relative'>{e}<i style='position:absolute;"
                f"right:-6px;top:-2px;width:7px;height:7px;border-radius:50%;background:"
                f"{'#3fa45b' if on else 'transparent'}'></i></span>")
    door_bad = any(f[1] == "gate" for f in fault_events(day, hour))
    door = ic("🚪", "Sort gate", True).replace("#3fa45b", CATS["red"][2]) if door_bad else \
        ic("🚪", "Sort gate", True)
    sys_ph.markdown(f"<div style='text-align:center;line-height:36px'>{ic('🌀', 'Fans', f_on)}"
                    f"{ic('🚿', 'Soakers', s_on)}{door}</div>", unsafe_allow_html=True)


_sys_icons()


def controls_panel():
    c1 = c2 = st
    with c1.expander("⚙️ Adjust alerts & sensors", expanded=False):
        with st.form("cfg_form"):
            st.markdown("**When should HerdStart alert you?**")
            a, b = st.columns(2)
            cbt_thr = a.slider("🔥 Body temp above (°C)", 38.6, 40.0, float(CFG["cbt_thr"]), 0.1)
            cbt_min = b.slider("…for at least (min of the hour)", 15, 60, int(CFG["cbt_min"]), 5)
            rest_pct = a.slider("🛏️ Lying less than (% of her normal, last 4 h)", 20, 90,
                                int(CFG["rest_pct"]), 5)
            water_h = b.slider("💧 No drinking for (hours)", 3, 10, int(CFG["water_h"]))
            thi_hot = a.slider("🌡️ Hot-day barn alert at THI", 68.0, 80.0, float(CFG["thi_hot"]), 0.5)
            st.markdown("**Sensor dots** (how different from her normal before it shows)")
            z = b.select_slider("🟠 / 🔴 sensitivity", ["Relaxed", "Normal", "Strict"],
                                value={1.5: "Relaxed", 1.0: "Normal", 0.7: "Strict"}.get(
                                    float(CFG["z_amber"]), "Normal"))
            st.markdown("**Phone**")
            q1, q2, q3 = st.columns(3)
            qf = q1.number_input("Quiet from (h)", 0, 23, int(CFG["quiet_from"]))
            qt = q2.number_input("Quiet until (h)", 0, 23, int(CFG["quiet_to"]))
            tech = q3.checkbox("Show technical sensors", bool(CFG["technical"]),
                               help="Radio signal, raw leg tilt, air pressure, compass, roll, yaw")
            muted = st.multiselect("🔇 Mute cows (e.g. under treatment)", ALL_COWS,
                                   default=CFG["muted"], format_func=lambda c: f"Cow {c[1:]}")
            st.markdown("**📳 When should my phone buzz?**")
            v1, v2, v3, v4, v5 = st.columns(5)
            persist_h = v1.select_slider("Only if it lasts at least", [1, 2, 3, 4],
                                         value=int(CFG["persist_h"]),
                                         format_func=lambda x: f"{x} h")
            severe_c = v2.slider("…or body temp reaches (°C)", 39.2, 40.5,
                                 float(CFG["severe_c"]), 0.1)
            watch_z = v3.select_slider("Start watching when she is", [1.0, 1.5, 2.0],
                                       value=float(CFG["watch_z"]),
                                       format_func={1.0: "a bit off", 1.5: "clearly off",
                                                    2.0: "very off"}.get)
            remind_h = v5.select_slider("Remind me while it lasts, every", [2, 3, 4, 6],
                                        value=int(CFG.get("remind_h", 3)),
                                        format_func=lambda x: f"{x} h",
                                        help="Also buzzes at once if she gets 0.3 °C hotter "
                                             "than at the last alert.")
            lying_buzz = v4.toggle("Buzz for lying alone", bool(CFG["lying_buzz"]),
                                   help="Off by default: in this data every lying episode "
                                        "was over within 2 h on its own.")
            st.markdown("**📳 What buzzes your phone** - only 💕 breeding, 🤒 sickness, 🦠 outbreak, "
                        "🔧 broken equipment. Heat and cooling are automatic (summary only).")
            w1, w2, w3, w4 = st.columns(4)
            notify_mode, herd_pct = CFG["notify_mode"], int(CFG["herd_pct"])
            severe_always = bool(CFG["severe_always"])
            fever_h = w1.select_slider("🤒 Sick if still hot after cooling for", [2, 3, 4, 5],
                                       value=int(CFG.get("fever_h", 3)), format_func=lambda x: f"{x} h")
            outbreak_pct = w2.select_slider("🦠 Outbreak when sick within 48 h", [10, 20, 30],
                                            value=int(CFG.get("outbreak_pct", 20)),
                                            format_func=lambda x: f"{x}% (≥ {max(3, int(np.ceil(x / 100 * len(ALL_COWS))))} cows)")
            cool_ask = w3.toggle("Ask me before automatic cooling", bool(CFG.get("cool_ask", False)),
                                 help="Off (default): fans and soakers just run - no phone time.")
            summary_h = w4.number_input("📋 Daily summary at (h)", 0, 23, int(CFG["summary_h"]))
            # statistical test is built in (Sensors page 'Needs attention'): fixed settings
            use_sig, sig_alpha = bool(CFG["use_sig"]), float(CFG["sig_alpha"])
            sig_win, herd_adj = int(CFG["sig_win"]), bool(CFG["herd_adj"])
            s1, s2 = st.columns(2)
            if s1.form_submit_button("💾 Save settings", use_container_width=True):
                za, zr = {"Relaxed": (1.5, 2.5), "Normal": (1.0, 2.0), "Strict": (0.7, 1.5)}[z]
                save_cfg(dict(cbt_thr=cbt_thr, cbt_min=cbt_min, rest_pct=rest_pct,
                              water_h=water_h, thi_hot=thi_hot, z_amber=za, z_red=zr,
                              quiet_from=int(qf), quiet_to=int(qt), technical=tech,
                              muted=muted, use_sig=use_sig, sig_alpha=float(sig_alpha),
                              sig_win=int(sig_win), herd_adj=herd_adj,
                              persist_h=int(persist_h), severe_c=float(severe_c),
                              watch_z=float(watch_z), lying_buzz=bool(lying_buzz),
                              remind_h=int(remind_h), notify_mode=notify_mode,
                              herd_pct=int(herd_pct), severe_always=bool(severe_always),
                              summary_h=int(summary_h), fever_h=int(fever_h),
                              outbreak_pct=int(outbreak_pct), cool_ask=bool(cool_ask)))
                st.rerun()
            if s2.form_submit_button("↺ Reset to defaults", use_container_width=True):
                save_cfg({k: v for k, v in DEFAULTS.items()
                          if k not in ("fans", "fans_thi", "soakers", "soakers_thi")})
                st.rerun()
        n_day = sum(1 for p_ in phone_plan(day) if not p_[3])
        n_all = sum(1 for p_ in phone_plan(day, mode="Every cow") if not p_[3])
        n_w = int(((LA_shown.date == day) & (LA_shown.level == "WATCH")
                   & (LA_shown.cow != "BARN")).sum())
        tip(f"With these settings on {pd.Timestamp(day):%a %d %b}: {n_day} phone buzz(es) "
                   f"incl. the summary ({n_all} if every cow buzzed), {n_w} quiet 'watching' note(s). Longer wait = fewer trips, later "
                   "warning.")
    with c2.expander("🌀 Barn controls", expanded=False):
        for name, label in [("fans", "Fans"), ("soakers", "Soakers")]:
            a, b = st.columns([1.2, 1])
            mode = a.radio(label, ["Auto", "On", "Off"], horizontal=True,
                           index=["Auto", "On", "Off"].index(CFG[name]), key=f"eq_{name}")
            thr = b.number_input(f"Auto on at THI", 60.0, 85.0, float(CFG[f"{name}_thi"]), 0.5,
                                 key=f"eqt_{name}", disabled=mode != "Auto")
            if mode != CFG[name] or thr != float(CFG[f"{name}_thi"]):
                save_cfg({name: mode, f"{name}_thi": thr})
            on, txt = equipment_state(name)
            st.markdown(f"{'🟢' if on else '⚪'} **{label} {txt}**")
        a, b, c_ = st.columns([1.2, 1, 1])
        g_auto = a.toggle("🚪 Hold breeding cows at the sort gate",
                          bool(CFG.get("gate_auto", True)), key="eq_gate")
        g_name = b.text_input("Gate", str(CFG.get("gate", "Door 5")), key="eqg_name")
        g_h = c_.number_input("After milking at", 0, 23, int(CFG.get("gate_h", 5)), key="eqg_h")
        if (g_auto, g_name, g_h) != (CFG.get("gate_auto", True), CFG.get("gate", "Door 5"),
                                     int(CFG.get("gate_h", 5))):
            save_cfg({"gate_auto": g_auto, "gate": g_name, "gate_h": int(g_h)})
        st.markdown("**🧪 Demo: weather / fire emergency**")
        e1, e2 = st.columns([1.4, 1])
        EK = {"none": "No emergency", "tornado": "🌪️ Tornado warning",
              "flood": "🌊 Flash flood / extreme rain", "fire": "🔥 Barn fire"}
        ce = CFG.get("emerg", {}).get(str(day), ["none", hour])
        ek = e1.selectbox("Emergency", list(EK), index=list(EK).index(ce[0]), format_func=EK.get,
                          key="eq_emerg")
        eh = e2.number_input("at (h)", 0, 23, int(ce[1]), key="eq_emerg_h")
        if [ek, int(eh)] != [ce[0], int(ce[1])]:
            em = dict(CFG.get("emerg", {}))
            if ek == "none":
                em.pop(str(day), None)
            else:
                em[str(day)] = [ek, int(eh)]
            save_cfg({"emerg": em})
            st.rerun()
        st.markdown("**🧪 Demo: break something** (no real controller is connected)")
        f1, f2 = st.columns([1.4, 1])
        DEV = {"none": "Nothing broken", "gate": f"{CFG.get('gate', 'Door 5')} won't open",
               "fans": "Fans won't start", "soakers": "Soakers won't start",
               "water": "Water trough stopped"}
        cur = CFG.get("faults", {}).get(str(day), ["none", hour])
        dev = f1.selectbox("Fault", list(DEV), index=list(DEV).index(cur[0]),
                           format_func=DEV.get, key="eq_fault")
        fh_ = f2.number_input("from (h)", 0, 23, int(cur[1]), key="eq_fault_h")
        if [dev, int(fh_)] != [cur[0], int(cur[1])]:
            fl = dict(CFG.get("faults", {}))
            if dev == "none":
                fl.pop(str(day), None)
            else:
                fl[str(day)] = [dev, int(fh_)]
            save_cfg({"faults": fl})
            st.rerun()
        tip("Demo: shows what HerdStart would send to the barn controller - "
                   "not connected to real equipment.")


def significance_section():
    st.markdown("#### 🔬 Is it really unusual? (statistical test)")
    today = SIG[SIG.date == day]
    if cow != HERD:
        mine = today[today.cow == cow].sort_values(["win", "var"])
        if mine.empty:
            st.info("Not enough history yet for a test (needs ≥ 4 previous days with data).")
            return
        cur_w = hour // int(CFG["sig_win"])
        show = mine[mine.win <= cur_w].copy()
        show["When"] = show.apply(lambda r: f"{int(r.win_from):02d}–{int(r.win_to):02d} h", axis=1)
        show["What"] = show.label
        show["Today"] = show.apply(lambda r: f"{r.value:{'.2f' if r['var'] == 'body_C' else '.0f'}} {r.unit}", axis=1)
        show["Her normal"] = show.apply(lambda r: f"{r.base_mean:{'.2f' if r['var'] == 'body_C' else '.0f'}} ± {r.base_sd:{'.2f' if r['var'] == 'body_C' else '.0f'}}", axis=1)
        show["p"] = show.p.round(3)
        show["q (FDR)"] = show.q.round(3)
        show["Verdict"] = np.where(show.alarm, "⚠️ significant",
                                   np.where(show.q < CFG["sig_alpha"], "small change",
                                            "✅ normal variation"))
        show = show.sort_values(["alarm", "q"], ascending=[False, True])
        st.dataframe(show[["When", "What", "Today", "Her normal", "p", "q (FDR)", "Verdict"]],
                     hide_index=True, use_container_width=True, height=260)
        for r in show[show.alarm].head(3).itertuples():
            st.markdown(f"- {sig_sentence(SIG.loc[r.Index])}")
    else:
        al_ = today[today.alarm & (today.win_to <= hour + 1)].sort_values("q")
        st.markdown(f"<p class='label'>{len(al_)} significant change(s) so far today "
                    f"(FDR {CFG['sig_alpha']:.0%}, {CFG['sig_win']}-h windows"
                    f"{', herd-wide change removed' if CFG['herd_adj'] else ''}).</p>",
                    unsafe_allow_html=True)
        for r in al_.head(8).itertuples():
            st.markdown(f"- **Cow {r.cow[1:]}** — {sig_sentence(SIG.loc[r.Index])}")
    # self-check: on comfortable days the test should rarely fire
    cool = SIG[SIG.date.map(lambda d_: thi.loc[d_, "thi_mean"] < THI0 + 2)]
    rules_rest = (LA_rules.code == "REST").sum()
    with st.expander("How trustworthy is the test?"):
        if len(cool):
            fp = cool.groupby("label").apply(lambda g: (g.p < 0.05).mean(), include_groups=False)
            st.markdown("On comfortable days (mean THI < 70) the share of tests with p < 0.05 "
                        "should be about **5 %** if the test is well calibrated:")
            st.dataframe(fp.rename("share p<0.05").map(lambda v: f"{v:.1%}").to_frame(),
                         use_container_width=True)
        n_sig = int(SIG.alarm.sum())
        st.markdown(f"- Over all days: **{n_sig}** significant alarms with the test vs "
                    f"**{len(LA_rules[LA_rules.code != 'BARN'])}** alerts from the fixed limits "
                    f"(of which {rules_rest} 'not resting').")
        tip("Method: each cow is compared with herself in the same time window on her "
                   "previous days (prediction-interval t-test, one-sided), optionally after "
                   "removing the herd's shift that window; Benjamini–Hochberg FDR across all "
                   "cows × variables in each window; an alarm also needs a practically "
                   "meaningful change (≥0.3 °C, ≥15 min lying, ≥10 min feeding, ≥3 min "
                   "drinking per window).")


# ---- 🔌 more sensors: import any farm system's export (robotic milker, collars, scales...)
EXTRA = RES / "16_extra_sensors.csv"          # long table: source, cow, date, metric, value
SOURCES = {
    "🤖 Robotic milking": "milk per visit, visits, conductivity, fat / protein, rumination",
    "📟 Collar / activity system (e.g. Dairymaster MooMonitor+)": "activity, rumination, "
                                                                   "feeding time, heat score",
    "🦶 Pedometer / leg tag": "steps, lying time",
    "⚖️ Walk-over scale": "body weight",
    "🧼 Parlour / wash system": "wash temperature, cycle time - checks the equipment, not cows",
    "➕ Other": "any CSV with a date column and number columns",
}
EQUIP = "EQUIPMENT"                            # rows not tied to a cow (wash system, tank...)


def extra_data():
    try:
        e = pd.read_csv(EXTRA, dtype={"cow": str, "date": str})
        return e if len(e) else None
    except Exception:
        return None


def _cow_id(v):
    """'7', 'C7', 'cow 07', 7.0 -> 'C07' (HerdStart IDs)."""
    import re
    m = re.search(r"(\d+)", str(v))
    return f"C{int(m.group(1)):02d}" if m else None


def import_extra(df, source, cow_col, time_col, metrics):
    """Daily value per cow per metric (sum for counts like steps / visits, else mean)."""
    t = pd.to_datetime(df[time_col], errors="coerce")
    base = pd.DataFrame({"date": t.dt.strftime("%Y-%m-%d"),
                         "cow": df[cow_col].map(_cow_id) if cow_col else EQUIP})
    rows = []
    for m in metrics:
        x = base.assign(value=pd.to_numeric(df[m], errors="coerce")).dropna()
        how = "sum" if any(k in m.lower() for k in ("step", "visit", "count", "kg_total")) else "mean"
        x = x.groupby(["cow", "date"]).value.agg(how).reset_index()
        rows.append(x.assign(source=source, metric=m))
    new = pd.concat(rows, ignore_index=True)[["source", "cow", "date", "metric", "value"]]
    old = extra_data()
    if old is not None:      # replace this source's metrics, keep everything else
        old = old[~((old.source == source) & old.metric.isin(metrics))]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(EXTRA, index=False)
    return new


def extra_readings(c, d):
    """Each connected metric for cow c on day d vs her own previous 7 days -> (row, z)."""
    e = extra_data()
    if e is None:
        return []
    out = []
    for (src, m), g in e[e.cow == c].groupby(["source", "metric"], sort=False):
        g = g.sort_values("date")
        now_ = g[g.date == d]
        if now_.empty:
            continue
        prev = g[g.date < d].tail(7).value
        v = float(now_.value.iloc[0])
        if len(prev) >= 3:
            mu = prev.mean()
            sd = max(prev.std(), 0.05 * abs(mu), 1e-9)
            z = (v - mu) / sd
        else:
            mu, z = np.nan, np.nan
        out.append((src, m, v, mu, z))
    return out


def connect_sensors_panel():
    with st.expander("🔌 Connect more sensors (robotic milker, collars, scales, wash system…)"):
        tip("HerdStart works with what the farm already has. Export a CSV from the other "
                   "system (most have 'export to Excel/CSV'), pick the columns, and each reading "
                   "appears on the cow's Sensors page as a bar vs her own last week.")
        a, b = st.columns([2, 3])
        src = a.selectbox("System", list(SOURCES), key="x_src")
        b.markdown(f"<p class='label' style='margin-top:30px'>Typical readings: "
                   f"{SOURCES[src]}</p>", unsafe_allow_html=True)
        up = st.file_uploader("CSV export", type=["csv"], key="x_file")
        if up is not None:
            try:
                df = pd.read_csv(up)
            except Exception as ex:
                st.error(f"Could not read that file: {ex}")
                df = None
            if df is not None and len(df):
                cols = list(df.columns)
                guess = lambda keys: next((i for i, c_ in enumerate(cols)
                                           if any(k in c_.lower() for k in keys)), 0)
                x1, x2 = st.columns(2)
                cow_opts = ["(no cow column - equipment)"] + cols
                cc = x1.selectbox("Cow ID column", cow_opts,
                                  index=1 + guess(["cow", "animal", "id", "tag"]))
                tc = x2.selectbox("Date / time column", cols,
                                  index=guess(["date", "time", "day", "timestamp"]))
                num = [c_ for c_ in cols if c_ not in (cc, tc)
                       and pd.to_numeric(df[c_], errors="coerce").notna().mean() > 0.8]
                ms = st.multiselect("Readings to add", num, default=num[:6])
                st.dataframe(df.head(5), use_container_width=True, hide_index=True)
                if st.button("➕ Connect", type="primary", disabled=not ms):
                    cow_col = None if cc.startswith("(") else cc
                    new = import_extra(df, src, cow_col, tc, ms)
                    known = set(new[new.source == src].cow) & set(ALL_COWS)
                    st.success(f"Connected {len(ms)} reading(s) from {src} - "
                               f"{len(known)} of the herd's cows matched.")
        if st.button("Try it with a sample: this farm's real daily milk records",
                     key="x_sample", help="Loads the dataset's daily milk yield per cow as if "
                                          "it came from a milk meter, to show how it works."):
            mk = csv("05_milk_all16.csv")[["cow", "date", "milk_kg"]]
            import_extra(mk.rename(columns={"milk_kg": "milk_kg_meter"}), "🤖 Robotic milking",
                         "cow", "date", ["milk_kg_meter"])
            st.success("Sample connected - open any cow to see 'Connected systems'.")
        e = extra_data()
        if e is not None:
            st.markdown("**Connected now**")
            for (src_, m_), g in e.groupby(["source", "metric"]):
                r1, r2 = st.columns([5, 1])
                n_c = g.cow.nunique()
                r1.markdown(f"{src_} · <b>{m_}</b> <span class='label'>· "
                            f"{'equipment' if (g.cow == EQUIP).all() else f'{n_c} cows'} · "
                            f"{g.date.min()} → {g.date.max()}</span>", unsafe_allow_html=True)
                if r2.button("Remove", key=f"xrm{src_}{m_}"):
                    keep = e[~((e.source == src_) & (e.metric == m_))]
                    keep.to_csv(EXTRA, index=False)
                    st.rerun()


def daily_card_list(c):
    """Daily totals for her: walking (heat / feet) + connected systems ->
    [(device, label, value, bar, note, |z|)]."""
    sp = walk_data()
    w = sp[(sp.cow == c) & (sp.date == day)]
    cards = []
    if len(w) and pd.notna(w.ratio.iloc[0]):
        r = w.iloc[0]
        # 0.7x her usual -> very unusual (low side); 1.5x -> very unusual (high side)
        z = ((r.ratio_adj - 1) / ((1 - WALK_LOW) / float(CFG["z_red"])) if r.ratio < 1 else
             (r.ratio - 1) / ((WALK_HIGH - 1) / float(CFG["z_red"])))
        k_, _ = walk_status(c, day)
        what = {"high": "Much more than usual: in an open cow = likely heat 🔵",
                "low": "Much less than usual: possible feet / leg problem 🦶",
                "ok": "Walking about as usual today"}[k_]
        cards.append(("UWB location tag", "🚶 Walking today", f"{r.walk_m / 1000:.1f} km",
                      gauge(z, "less · feet?", "more · heat?", f"usual {r.usual / 1000:.1f} km"),
                      what, abs(z)))
    for src, m, v, mu, z in extra_readings(c, day):
        cards.append((src, m.replace("_", " "), f"{v:,.1f}",
                      gauge(z, "low", "high", "no normal yet" if pd.isna(mu) else
                            f"usual {mu:,.1f}"), "Connected system · vs her previous 7 days",
                      abs(z) if pd.notna(z) else 0))
    return cards


def sensors_page():
    st.markdown("### 📡 What every sensor is reading")
    tip("Alert settings, barn controls and connecting more sensors are in ⚙️ Settings.")
    # ---- herd board
    if cow == HERD:
        # only flagged cows: 🔔 check now + 🔁 repeat patterns; everyone else is one search away
        cur = HC[(HC.date == day) & (HC.hour == hour)].set_index("cow")
        pat_cows = list(PATS.cow) if len(PATS) else []
        show = [c for c in need] + [c for c in pat_cows if c not in need]
        f1, f2 = st.columns([3, 2])
        f1.markdown(f"<p class='label' style='margin-top:8px'>Showing only cows that need you "
                    f"({len(show)} of {len(ALL_COWS)}). Every other cow is fine or being watched "
                    "quietly.</p>", unsafe_allow_html=True)
        f2.selectbox("Find any cow", ALL_COWS, index=None, key="find_cow",
                     placeholder="🔍 Find any cow…", label_visibility="collapsed",
                     format_func=lambda c: f"Cow {c[1:]}",
                     on_change=lambda: (st.session_state.update(cow=st.session_state.find_cow)
                                        if st.session_state.find_cow else None))
        if not show:
            st.markdown("<div class='card' style='text-align:center'>✅ <b>No cow needs you right "
                        "now.</b><br><span class='label'>Use 🔍 to look at any cow.</span></div>",
                        unsafe_allow_html=True)
        cols = st.columns(4)
        for i_, c_ in enumerate(show):
            r_ = cur.loc[c_] if c_ in cur.index else None
            why = ("🔔 Check now" if c_ in need else
                   f"🔁 Out of range {int(PATS.set_index('cow').n_ep[c_])}× today")
            line = ("no live data (milk only)" if r_ is None else
                    f"{'%.1f °C · ' % r_.body_C if pd.notna(r_.body_C) else ''}"
                    f"{r_.lying_pct:.0f}% lying · {r_.water_pct:.0f}% water")
            with cols[i_ % 4]:
                st.markdown(f"<div class='card' style='padding:10px 14px'>"
                            f"<b>Cow {c_[1:]}</b> · {why}<br><span class='label'>{line}</span>"
                            f"</div>", unsafe_allow_html=True)
                st.button("Open sensors", key=f"open{c_}", use_container_width=True,
                          on_click=lambda c_=c_: st.session_state.update(cow=c_))
    else:
        cm = cow_minutes(cow, day)
        prev = [d for d in days if d < day][-3:]
        norm = pd.concat([cow_minutes(cow, d) for d in prev], ignore_index=True) if prev else pd.DataFrame()
        flagged = ST[(ST.cow == cow) & (ST.level == "CHECK")]
        head = (f"🟠 Cow {cow[1:]} needs attention: " + "; ".join(flagged.reason.tail(2))
                if len(flagged) else f"🟢 Cow {cow[1:]} — no alerts so far today")
        st.markdown(f"<div class='card'><b>{head}</b><br><span class='label'>"
                    f"{pd.Timestamp(day):%a %d %b} {hour:02d}:00 · each reading vs her own "
                    f"normal at this hour on the previous {len(prev)} day(s) · "
                    "🟢 normal 🟠 unusual 🔴 very unusual</span></div>", unsafe_allow_html=True)
        st.button("← All cows", on_click=lambda: st.session_state.update(cow=HERD))
        if cm.empty:
            st.info(f"Cow {cow[1:]} has no wearable sensors (milk records only)"
                    + (" — camera data is on the Overview page." if day == CAMERA_DAY else "."))
        else:
            now_h = cm[cm.hour == hour]
            nrm_h = norm[norm.hour == hour] if len(norm) else norm
            # built-in statistical test (her same time window on previous days, herd-wide
            # change removed, false-discovery control): body temp, lying, feeding, drinking
            sg = SIG[(SIG.date == day) & (SIG.cow == cow) & (SIG.win_to <= hour + 1)]
            sg = sg.sort_values("win").groupby("var").tail(1)
            alarm = dict(zip(sg["var"], sg.alarm))
            TESTED = {"body_C": "body_C", "lying": "lying_min"}
            # only readings about HER can need attention; position, collar temperature (air),
            # head angle etc. describe where she is / the barn -> always under 'Looks normal'
            ATTN_KEYS = {"activity", "moved_m", "neck_height_cm"}
            attn, fine = [], []
            for key, label, unit, fmt, dev, what in SENS:
                if not has(DEV_SRC.get(GROUPS[dev], "x")):
                    continue
                if key not in cm or cm[key].notna().sum() == 0:
                    continue
                if key in TECHNICAL and not CFG["technical"]:
                    continue
                v = now_h[key].mean() if len(now_h) else np.nan
                nv = nrm_h[key].mean() if len(nrm_h) and key in nrm_h else np.nan
                sd = nrm_h[key].std() if len(nrm_h) and key in nrm_h else np.nan
                dot_, z = status(v, nv, sd)
                vt = "—" if pd.isna(v) else f"{v:{fmt}} {unit}"
                nt = "" if pd.isna(nv) else f"normal {nv:{fmt}}"
                if key in TESTED and TESTED[key] in alarm:
                    need_ = bool(alarm[TESTED[key]])           # the test decides
                    note = ("✔ confirmed: more than her normal day-to-day ups and downs"
                            if need_ else what)
                else:
                    need_ = pd.notna(z) and abs(z) >= CFG["z_red"] and key in ATTN_KEYS
                    note = what
                card = (dev, f"{dot_} {label}", vt, gauge(z, "low", "high", nt or "normal"),
                        note, abs(z) if pd.notna(z) else 0, GROUPS[dev])
                (attn if need_ else fine).append(card)
            for r in sg[sg.alarm & sg["var"].isin(["feeding_min", "drinking_min"])].itertuples():
                z = (r.value - r.base_mean) / r.base_sd if r.base_sd else np.nan
                attn.append(("Camera / location", f"🔴 {r.label}", f"{r.value:.0f} {r.unit}",
                             gauge(z, "low", "high", f"normal {r.base_mean:.0f}"),
                             f"✔ confirmed · {int(r.win_from):02d}–{int(r.win_to):02d} h vs her "
                             "previous days", 9, "x"))
            for c_ in daily_card_list(cow):
                (attn if c_[5] >= CFG["z_red"] else fine).append(c_ + ("📅 Today's totals",))

            LAB_ROW = "<div style='display:flex;justify-content:space-between;font-size:.7rem;"

            def cards(lst):
                """Tile = what it measures + number + bar; device, labels and meaning on click."""
                cols = st.columns(3)
                for i_, (dev, label, vt, bar, what, *_r) in enumerate(lst):
                    c_ = cols[i_ % 3]
                    bare = bar.split(LAB_ROW)[0] if LAB_ROW in bar else bar
                    c_.markdown(
                        f"<div class='card' style='padding:8px 12px;margin-bottom:4px;"
                        f"text-align:center'><span class='label'>{label}</span>"
                        f"<p style='font-size:1.4rem;font-weight:700;margin:2px 0'>{vt}</p>"
                        f"{bare}</div>", unsafe_allow_html=True)
                    with c_.popover("Details", use_container_width=True):
                        st.markdown(f"**{label} · {vt}**  \n<span class='label'>Sensor: {dev}"
                                    f"</span>", unsafe_allow_html=True)
                        st.markdown(bar + f"<p style='margin-top:8px'>{what}</p>",
                                    unsafe_allow_html=True)
                        st.markdown(GAUGE_LEGEND, unsafe_allow_html=True)

            if attn:
                st.markdown(f"#### ⚠️ Needs attention ({len(attn)})")
                cards(sorted(attn, key=lambda c_: -c_[5]))
            else:
                st.markdown("<div class='card' style='text-align:center'>✅ <b>Every sensor "
                            f"looks normal for Cow {cow[1:]} right now.</b></div>",
                            unsafe_allow_html=True)
            st.markdown(f"<div style='margin-top:28px'></div>", unsafe_allow_html=True)
            st.markdown(f"#### ✅ Looks normal ({len(fine)}) <span class='label'>· scroll for "
                        "details</span>", unsafe_allow_html=True)
            for grp in dict.fromkeys(c_[6] for c_ in fine):
                st.markdown(f"<p class='label' style='margin:8px 0 2px;font-weight:700'>{grp}</p>",
                            unsafe_allow_html=True)
                cards([c_ for c_ in fine if c_[6] == grp])
            tip("Needs attention = very different from her own normal at this hour, or "
                       "confirmed by the built-in test (body temp, lying, feeding, drinking are "
                       "checked against her previous days, with the herd's shift removed and "
                       "false alarms controlled). Small ups and downs stay under 'Looks normal'.")
    # ---- barn sensors
    if not has("barn"):
        return
    st.markdown("#### 🏠 Barn sensors")
    bs = barn_sensors(day)
    if bs.empty or hour not in bs.index:
        tip("No barn sensor readings at this time.")
        return
    row = bs.loc[hour]
    avg = row.mean()
    tiles = list(row.items()) + [("Barn avg", avg)]
    per = 3
    for k0 in range(0, len(tiles), per):
        for c_, (name, val) in zip(st.columns(per), tiles[k0:k0 + per]):
            z = (avg - 62) / 3.5 if name == "Barn avg" else (val - avg) / 0.7
            c_.markdown(f"<div class='card' style='padding:8px 12px;text-align:center;"
                        f"margin-bottom:4px'><span class='label'>{name}</span><br>"
                        f"<b style='font-size:1.5rem'>{val:.0f}</b>{gauge(z, bare=True)}</div>",
                        unsafe_allow_html=True)
            with c_.popover("Details", use_container_width=True):
                ser = bs.mean(axis=1) if name == "Barn avg" else bs[name]
                st.markdown(f"**{name} · THI {val:.1f}** at {hour:02d}:00")
                if name == "Barn avg":
                    sp = row.max() - row.min()
                    st.markdown(f"- Spread between sensors now: **{sp:.1f} THI**"
                                + (" - uneven cooling, check fans" if sp > 2 else " - even")
                                + f"\n- Bar: barn THI vs comfortable (62); hot from THI {THI_HOT:.0f}"
                                f"\n- Hottest sensor now: **{row.idxmax()}** ({row.max():.1f}) · "
                                f"coolest **{row.idxmin()}** ({row.min():.1f})")
                else:
                    d_ = val - avg
                    st.markdown(f"- vs barn average: **{d_:+.1f} THI** "
                                f"({'hotter' if d_ > 0.7 else 'cooler' if d_ < -0.7 else 'about the same'})"
                                f"\n- Bar: this sensor vs the barn average (middle = same)")
                st.markdown(f"- Today: min **{ser.min():.1f}** at {int(ser.idxmin()):02d}:00 · "
                            f"max **{ser.max():.1f}** at {int(ser.idxmax()):02d}:00")
                st.line_chart(pd.DataFrame({name: ser, "Barn avg": bs.mean(axis=1)})
                              if name != "Barn avg" else ser.rename(name), height=160)
                st.markdown(GAUGE_LEGEND, unsafe_allow_html=True)
                tip("Sensor positions in the barn are not given in the dataset, so a "
                           "hot sensor can't yet be tied to a spot.")


WHO = {"barn": ("🏠 Barn does it", "#3fa45b"), "gate": ("🎯 Gate & parlor", "#2a78d6"),
       "watch": ("👀 Watches, then calls you", "#e0a020"), "you": ("🔴 Calls you now", "#d64545")}


def _rnum(label, key, lo, hi, step, cast=float):
    """Inline editor for one rule threshold - saved to the farm settings at once."""
    st.number_input(label, min_value=cast(lo), max_value=cast(hi), step=cast(step),
                    value=min(max(cast(CFG.get(key, lo)), cast(lo)), cast(hi)), key=f"rl_{key}",
                    on_change=lambda: save_cfg({key: cast(st.session_state[f"rl_{key}"])}))


def _tog(label, key, invert=False):
    v = bool(CFG.get(key, True))
    st.toggle(label, value=(not v) if invert else v, key=f"rt_{key}",
              on_change=lambda: save_cfg({key: (not st.session_state[f"rt_{key}"]) if invert
                                          else st.session_state[f"rt_{key}"]}))


def _rule_card(who, icon, when, then):
    lab_, col = WHO[who]
    st.markdown(f"<div class='alert' style='border-left-color:{col};margin:8px 0 2px'>"
                f"<b>{icon} When</b> {when}<br><b>➡️ Then</b> {then}</div>",
                unsafe_allow_html=True)


def rules_page():
    """🤖 Rules: every decision HerdStart takes, as WHEN -> THEN -> WHO. Edit a number and it
    applies at once. This is the autopilot - set once, then the barn runs without the app."""
    st.markdown("### 🤖 Rules · what HerdStart does without you")
    tip("Each rule combines what the cameras and barn sensors see with the farm's records. "
        "Change a number and it is saved at once. Nothing here needs logging: once set, the "
        "barn runs even if nobody opens the app for a month.")
    gate = CFG.get("gate", "Door 5")
    st.markdown(f"#### {WHO['barn'][0]}")
    _rule_card("barn", "🌀", "barn THI reaches the fan line", "fans on (off again 2 below)")
    _rnum("Fan line (THI)", "fans_thi", 60, 85, 1)
    _rule_card("barn", "🚿", "barn THI reaches the soaker line", "soakers on")
    _rnum("Soaker line (THI)", "soakers_thi", 60, 90, 1)
    _rule_card("barn", "🥵", "one cow's body temperature reaches the 'very high' line",
               "extra soaker cycle + one message")
    _rnum("Very high (°C)", "severe_c", 39.0, 41.5, 0.1)
    _tog("Ask me before automatic cooling", "cool_ask")
    st.markdown(f"#### {WHO['gate'][0]}")
    _rule_card("gate", "🚪", "a cow needs breeding work (in heat, timed AI, synch start, "
               "pregnancy check)", f"{gate} holds her after milking for the vet / AI technician")
    _tog(f"{gate} holds cows to breed", "gate_auto")
    _rnum("Gate opens at (hour after morning milking)", "gate_h", 0, 23, 1, int)
    _rule_card("gate", "🩺", "several cows need a pregnancy check or synch start",
               "they are grouped into ONE vet visit and held at the gate that day")
    _tog("Group vet checks into one visit", "auto_vet")
    _rnum("…when at least this many cows", "vet_min", 1, 10, 1, int)
    _rule_card("gate", "🧺", "a pregnant cow reaches day 223 / day 262",
               "sorted to the dry-off pen / the close-up pen as she leaves the parlor")
    _tog("Dry-off & close-up moves", "auto_dry")
    st.markdown(f"#### {WHO['watch'][0]}")
    _rule_card("watch", "🌡️", "body temperature stays above the heat line",
               "she is cooled with the barn and watched: still hot after the wait = 🤒 possible "
               "fever → message + vet notes. Hot but eating and lying normally = no call")
    _rnum("Heat line (°C)", "cbt_thr", 38.5, 40.5, 0.1)
    _rnum("Wait after cooling started (h)", "fever_h", 1, 12, 1, int)
    _rule_card("watch", "🥛", "milk drops below 85% of her usual",
               "watched only - it becomes a call together with a fever, low walking or "
               "lameness")
    _rule_card("watch", "🦶", "walking or lying drops well below her usual",
               "added to the hoof-trimmer list at the next gate pass; a call only if it lasts")
    _rule_card("watch", "🤰", "a pregnancy has not been confirmed for a while",
               "added to the next grouped vet visit")
    _rnum("Recheck after (days)", "recheck_days", 30, 120, 5, int)
    _tog("Heat calendar (21-day cycle)", "auto_heat")
    st.markdown(f"#### {WHO['you'][0]}")
    _rule_card("you", "💕", "a cow is in heat or it is her timed-AI day",
               "your phone buzzes - the window is ~12 h")
    _rule_card("you", "🦠", "many cows sick within 48 h", "outbreak call: vet + keep them apart")
    _rnum("Outbreak: % of the herd", "outbreak_pct", 5, 50, 5, int)
    _rule_card("you", "🔧", "equipment fails (gate did not open, no trough visits for 3 h)",
               "your phone buzzes with the fix / technician button")
    _rule_card("you", "🚨", "tornado, flash flood or barn fire",
               "buzzes always, even in quiet hours")
    _rnum("Quiet hours from", "quiet_from", 0, 23, 1, int)
    _rnum("…to", "quiet_to", 0, 23, 1, int)


def settings_page():
    """⚙️ Settings: everything you set once, in one place."""
    st.button("← Back", key="set_back", on_click=page_back)
    st.markdown("### ⚙️ Settings")
    a1, a2 = st.columns(2)
    a1.button("🤖 Rules: what HerdStart does without you", key="set_rules",
              use_container_width=True, on_click=lambda: st.session_state.update(page="🤖 Rules"))
    a2.button("📡 What every sensor is reading", key="set_sens", use_container_width=True,
              on_click=lambda: st.session_state.update(page="📡 Sensors"))
    with st.expander("🕒 Day, time & cow", expanded=True):
        _day_pick(st)
        _time_pick(st)
        _cow_pick(st)
    with st.expander("🎨 Look & text size"):
        st.selectbox("Colours", list(THEMES), key="theme")
        _text_pick(st)
    with st.expander("🤖 Autopilot presets"):
        autopilot_settings(st)
    with st.expander("💚 Money estimates (Home rating)"):
        _rnum("Your labour cost ($/h)", "labor_rate", 0, 100, 1)
        _rnum("Cost of a day a cow stays open ($)", "open_day_cost", 0, 20, 0.5)
        _rnum("Milk kept by cooling on a hot day (kg/cow)", "cool_kg", 0, 5, 0.25)
    data_popover(None, inline=True)              # its own "📦 Data" expander
    controls_panel()
    connect_sensors_panel()


page = st.session_state.get("page", "🏠 Overview")
if page == "⚙️ Settings":
    settings_page()
    st.stop()
if page == "🤖 Rules":
    st.button("← Back", key="rules_back", use_container_width=True, on_click=page_back)
    rules_page()
    st.stop()
if page == "📡 Sensors":
    st.button("← Back", key="sens_back", use_container_width=True, on_click=page_back)
    sensors_page()
    st.stop()

# ------------------------------------------------------------------ row 1: barn now | cameras
# ------------------------------------------------------------------ 📞 vet / who to call
# Real contacts, looked up 14 Nov 2026 from the organisations' own web pages. Phone numbers
# change - the farmer should confirm once and save their own herd vet at the top.
VET_DIR = [
    dict(match=["champaign", "urbana", "61802", "61801", "61820", "61821", "61822"],
         name="University of Illinois Veterinary Teaching Hospital - Large Animal Clinic",
         for_="🤒 Sick cows · 🚑 emergencies · farm calls (food-animal ambulatory)",
         phones=[("Emergency (24 h)", "217-333-2000"),
                 ("Appointments / farm visits", "217-333-2001")],
         addr="1008 W. Hazelwood Dr., Urbana, IL 61802",
         src="https://vetmed.illinois.edu/hospital/veterinary-teaching-hospital/your-appointment/"),
    dict(match=["il", "illinois"],
         name="University of Illinois Veterinary Diagnostic Laboratory",
         for_="🧪 Samples / tests to confirm what is going round (outbreaks)",
         phones=[("Client services", "217-333-1620"), ("Specimen receiving", "217-244-7630")],
         addr="2001 S. Lincoln Ave., Urbana, IL 61802",
         src="https://vdl.vetmed.illinois.edu/contact-us"),
    dict(match=["il", "illinois"],
         name="Illinois Department of Agriculture - Bureau of Animal Health & Welfare",
         for_="🦠 Report a suspected reportable / contagious disease",
         phones=[("Office hours", "217-782-4944"),
                 ("After hours / weekends (IEMA duty officer)", "800-782-7860")],
         addr="State Fairgrounds, Springfield, IL",
         src="https://agr.illinois.gov/animals/animalhealth/reportable-diseases.html"),
    dict(match=["il", "illinois"],
         name="USDA APHIS Veterinary Services - Illinois District Office",
         for_="🦠 Foreign / federal animal-disease concerns",
         phones=[("District office", "217-547-6030")],
         addr="Springfield, IL",
         src="https://agr.illinois.gov/animals/animalhealth/reportable-diseases.html"),
]


def _digits(n):
    d = "".join(ch for ch in str(n) if ch.isdigit())
    return d[1:] if len(d) == 11 and d.startswith("1") else d   # US numbers -> 10 digits


def _tel(n):
    return "tel:+1" + _digits(n)


def _sms(n, body=""):
    """Text-message link; the phone's own messages app opens with the number filled in."""
    import urllib.parse as _u
    return "sms:+1" + _digits(n) + (f"?&body={_u.quote(body)}" if body else "")


def vet_case_notes():
    """What to tell the vet - built from today's alerts so the call takes 2 minutes."""
    lines = [f"Farm: {CFG.get('location', '')} · {len(ALL_COWS)} cows (pen 4a) · "
             f"{pd.Timestamp(day):%a %d %b %Y} {hour:02d}:00"]
    ob = outbreak_check(day, hour)
    if ob:
        lines.append(f"POSSIBLE OUTBREAK: {len(ob[1])} cows with sickness signs in 48 h: "
                     + ", ".join(f"Cow {c[1:]}" for c in ob[1]))
    sick = {}
    for _, c, t in sick_events(day, hour):
        sick.setdefault(c, []).append(t[2:])
    for r in CI[CI.title.str.startswith(("🤒", "🦶", "🐢")) & CI.cow.notna()].itertuples():
        if r.cow not in sick:
            sick[r.cow] = [r.title[2:].lower()]
    hc_ = HC[(HC.date == day) & (HC.hour <= hour)] if "body_C" in HC else HC.iloc[0:0]
    mk_ = cow_milk()
    for c, signs in sorted(sick.items()):
        signs = [t for t in dict.fromkeys(signs) if not t.startswith("milk")] or ["milk drop"]
        bits = [f"Cow {c[1:]}: " + "; ".join(signs)]
        bt = hc_[hc_.cow == c].body_C.dropna() if len(hc_) else []
        if len(bt) and has("bolus"):
            bits.append(f"body temp max today {bt.max():.1f} °C")
        m_ = mk_[(mk_.cow == c) & (mk_.date == day)]
        if len(m_) and has("milk") and pd.notna(m_.milk_normal.iloc[0]):
            bits.append(f"milk {m_.milk_kg.iloc[0]:.0f} kg (usual {m_.milk_normal.iloc[0]:.0f})")
        if has("health"):
            bits.append(f"lactation {lactation_no(c, day)}, {breeding_stage(c, day)[1]['txt']}")
        lines.append(" · ".join(bits))
    if len(lines) == 1:
        lines.append("No sick cows flagged today.")
    return "\n".join(lines)


# ------------------------------------------------------------------ 💲 market / prices
# Public US dairy prices for the study months ($ per cwt = 100 lb = 45.36 kg ≈ 44 L of milk).
# Checked 14 Nov 2026 from the sources below. Feed cost = all-milk price - DMC margin
# (derived; USDA publishes the margin, the feed-cost figure here is that subtraction).
MARKET = {  # month: all-milk, Class III, Class IV, DMC margin over feed
    "2023-06": dict(all_milk=17.90, class3=14.91, class4=18.26, margin=3.65),
    "2023-07": dict(all_milk=17.40, class3=13.77, class4=18.26, margin=3.52),
    "2023-08": dict(all_milk=19.70, class3=17.19, class4=18.91, margin=6.46),
}
MARKET_SRC = [
    ("Class III / IV prices - USDA AMS announcements (AMS 3355)",
     "https://esmis.nal.usda.gov/sites/default/release-files/v979w3618/7h14c616z/c534h428p/AMS_3355.PDF"),
    ("July 2023 DMC margin $3.52, all-milk $17.40 - Hoard's Dairyman",
     "https://hoards.com/article-34015-margins-for-dmc-plunge-to-a-record-low.html"),
    ("August 2023 DMC margin $6.46, all-milk $19.70 - Progressive Dairy",
     "https://agproud.com/articles/58413-august-2023-dmc-margin-rises-to-646"),
    ("June 2023 DMC margin $3.65 - NMPF", "https://www.nmpf.org/?p=17537"),
]
MARKET_LIVE = [
    ("USDA AMS Dairy Market News (daily / weekly prices)", "https://www.ams.usda.gov/market-news/dairy"),
    ("USDA FSA Dairy Margin Coverage (enrol, margins)",
     "https://www.fsa.usda.gov/resources/programs/dairy-margin-coverage-program"),
    ("FAO food price monitoring (FPMA) - local market prices worldwide", "https://fpma.fao.org/"),
]
KG_PER_CWT, L_PER_CWT = 45.36, 44.0


def market_month(d):
    m = str(d)[:7]
    return m if m in MARKET else max(k for k in MARKET if k <= m) if any(k <= m for k in MARKET) \
        else min(MARKET)


@st.cache_data
def _mkt_tables():
    try:
        w = pd.read_csv(RES / "27_market_weekly.csv", parse_dates=["week"]).set_index("week")
        f = pd.read_csv(RES / "27_market_forecast.csv", parse_dates=["week"])
        return w, f
    except Exception:
        return None, None


def market_week_panel(k_, u_):
    """📈 Next week + this month's milk check, from step 27 (weekly USDA prices)."""
    w, F = _mkt_tables()
    st.markdown("**📈 Next week & this month's milk check**")
    if w is None:
        tip("Run step 27 (weekly USDA dairy prices) to see next week's forecast here.")
        return
    t = pd.Timestamp(day)
    past = w[w.index <= t]
    if past.empty:
        tip("No weekly prices before this day.")
        return
    wk = past.index.max()

    def best(tgt):   # model with the lower 2023 test error
        g = F[(F.target == tgt) & (F.week >= "2023-01-01")].dropna(subset=["forecast", "actual"])
        e = g.assign(err=(g.actual - g.forecast).abs()).groupby("model").err.mean()
        m = e.idxmin() if len(e) else "same as this week"
        return m, float(e.get(m, np.nan)), float(e.get("same as this week", np.nan))

    rows, cards = [], ""
    for tgt, lab in [("class3", "Class III (cheese milk)"), ("class4", "Class IV (butter / powder)")]:
        m, err, base = best(tgt)
        nxt = F[(F.target == tgt) & (F.model == m) & (F.week > wk)].sort_values("week").head(1)
        now_v = float(past[tgt].iloc[-1])
        if nxt.empty:          # last week of the data: forecast = this week (+ momentum if any)
            fv, lo, hi = now_v, np.nan, np.nan
        else:
            fv, lo, hi = (float(nxt.forecast.iloc[0]), float(nxt.low.iloc[0]),
                          float(nxt.high.iloc[0]))
        arrow = "↗️" if fv - now_v > 0.15 else "↘️" if fv - now_v < -0.15 else "➡️"
        rng = f" (8 in 10: ${lo * k_:.2f}–${hi * k_:.2f})" if pd.notna(lo) else ""
        cards += (f"<div>{lab}<b>{arrow} ${fv * k_:.2f}/{u_}</b><span class='label'>this week "
                  f"${now_v * k_:.2f}{rng}</span></div>")
        rows.append((lab, m, err, base))
    # month outlook: weeks so far this month + this week's level for the rest
    mon = w[w.index.to_period("M") == t.to_period("M")]
    so_far = mon[mon.index <= wk]
    n_weeks = max(len(mon), 4)
    est = (so_far.class3.sum() + past.class3.iloc[-1] * (n_weeks - len(so_far))) / n_weeks \
        if len(so_far) else float(past.class3.iloc[-1])
    P = MARKET[market_month(day)]
    feed = float(CFG.get("my_feed_cost", 0.0)) or (P["all_milk"] - P["margin"])
    cheq = est + (P["all_milk"] - P["class3"])        # Class III + this month's all-milk premium
    st.markdown(f"<div class='card'><p class='label'>Week of {wk:%d %b %Y} · USDA weekly dairy "
                f"product prices → federal order formulas</p><div class='grid'>{cards}"
                f"<div>{t:%B} Class III so far<b>≈ ${est * k_:.2f}/{u_}</b><span class='label'>"
                f"{len(so_far)} of ~{n_weeks} weeks reported</span></div>"
                f"<div>Milk check outlook<b>≈ ${cheq * k_:.2f}/{u_}</b><span class='label'>"
                f"≈ ${(cheq - feed) * k_:.2f} left after feed</span></div></div>"
                f"<p class='label' style='margin-top:8px'>💡 "
                + ("Margin likely under $9.50/cwt → Dairy Margin Coverage would pay this month."
                   if cheq - feed < 9.5 else "Margin looks healthy this month.")
                + "</p></div>", unsafe_allow_html=True)
    with st.expander("How good is this forecast? (tested on 2023 weeks it never saw)"):
        for lab, m, err, base in rows:
            st.markdown(f"- **{lab}**: '{m}' · average miss **${err:.2f}/cwt** a week "
                        f"(same-as-this-week: ${base:.2f})")
        tip("Weekly dairy prices move almost randomly, so 'same as this week' is hard to "
                   "beat - the range shows how far next week usually lands. Milk check outlook "
                   "= Class III so far + this month's gap between all-milk and Class III; your "
                   "own cheque also depends on components and premiums.")


def market_panel():
    """💲 Is my milk paying for the feed? Prices, today's milk in $, heat and milk drops in $."""
    m = market_month(day)
    P = MARKET[m]
    st.markdown("#### 💲 Market & money")
    with st.container(border=True):
        a, b, c_ = st.columns([1.2, 1.2, 1])
        unit = c_.radio("Show per", ["cwt", "litre"], horizontal=True, key="mkt_unit",
                        index=0 if CFG.get("mkt_unit", "cwt") == "cwt" else 1)
        k_ = 1.0 if unit == "cwt" else 1 / L_PER_CWT
        u_ = "cwt" if unit == "cwt" else "L"
        st_ = 0.25 if unit == "cwt" else 0.01
        my_p = a.number_input(f"🥛 My milk price ($/{u_}, 0 = US all-milk "
                              f"{P['all_milk'] * k_:.2f})", 0.0, 60.0 * k_,
                              round(float(CFG.get("my_milk_price", 0.0)) * k_, 3), st_,
                              key=f"mkt_myp_{unit}") / k_
        my_f = b.number_input(f"🌾 My feed cost ($/{u_} of milk, 0 = US "
                              f"{(P['all_milk'] - P['margin']) * k_:.2f})", 0.0, 60.0 * k_,
                              round(float(CFG.get("my_feed_cost", 0.0)) * k_, 3), st_,
                              key=f"mkt_myf_{unit}") / k_
        if (round(my_p, 3), round(my_f, 3), unit) != (
                round(float(CFG.get("my_milk_price", 0.0)), 3),
                round(float(CFG.get("my_feed_cost", 0.0)), 3), CFG.get("mkt_unit", "cwt")):
            save_cfg({"my_milk_price": my_p, "my_feed_cost": my_f, "mkt_unit": unit})
    price = my_p or P["all_milk"]
    feed = my_f or (P["all_milk"] - P["margin"])
    margin = price - feed
    src_ = "your prices" if (my_p or my_f) else f"US average, {pd.Timestamp(m + '-01'):%B %Y}"

    # 1. is milk paying for the feed?
    col = "#3fa45b" if margin >= 9.5 else CATS["orange"][2] if margin >= 5 else CATS["red"][2]
    verdict = ("✅ Milk pays well over feed" if margin >= 9.5 else
               "🟠 Thin - feed eats most of the milk cheque" if margin >= 5 else
               "🔴 Very tight - one of the lowest margins on record" if not (my_p or my_f)
               else "🔴 Very tight")
    dmc = max(0.0, 9.50 - margin) if not (my_p or my_f) else None
    st.markdown(f"<div class='card'><p class='label'>Is my milk paying for the feed? · {src_}</p>"
                f"<div style='display:flex;align-items:baseline;gap:12px;flex-wrap:wrap'>"
                f"<p class='hero' style='color:{col}'>${margin * k_:.2f}</p><b>left per {u_} after "
                f"feed</b></div><p class='cond'>{verdict}</p><div class='grid'>"
                f"<div>Milk price<b>${price * k_:.2f}/{u_}</b></div>"
                f"<div>Feed cost<b>${feed * k_:.2f}/{u_}</b></div>"
                f"<div>Class III (cheese)<b>${P['class3'] * k_:.2f}/{u_}</b></div>"
                f"<div>Class IV (butter / powder)<b>${P['class4'] * k_:.2f}/{u_}</b></div></div>"
                + (f"<p class='label' style='margin-top:8px'>💡 Decision: with Dairy Margin "
                   f"Coverage at the top $9.50 level, this month pays about <b>${dmc:.2f}/cwt</b> "
                   f"(9.50 − {margin:.2f}) on covered milk - check enrolment.</p>" if dmc else "")
                + "</div>", unsafe_allow_html=True)

    # 2. this herd in dollars today
    if has("milk"):
        mk = cow_milk()
        today_ = mk[mk.date == day]
        kg = float(today_.milk_kg.sum())
        cwt = kg / KG_PER_CWT
        n_cows = today_.cow.nunique() or 1
        ch, half = pen_change(day)
        drops = today_[today_.milk_normal.notna() & (today_.milk_kg < 0.90 * today_.milk_normal)]
        lost = float((drops.milk_normal - drops.milk_kg).sum())
        st.markdown(
            f"<div class='card'><p class='label'>This herd in dollars · {pd.Timestamp(day):%a %d %b}"
            f"</p><div class='grid'>"
            f"<div>Milk today<b>{kg:,.0f} kg · ${cwt * price:,.0f}</b></div>"
            f"<div>Left after feed<b>${cwt * margin:,.0f} · ${cwt * margin / n_cows:.2f}/cow</b></div>"
            f"<div>Heat effect tomorrow<b>{ch:+.0f} kg · {'+' if ch >= 0 else '−'}"
            f"${abs(ch) / KG_PER_CWT * price:,.0f}</b></div>"
            f"<div>Milk drops today<b>{len(drops)} cow(s) · −${lost / KG_PER_CWT * price:,.0f}</b></div>"
            f"</div><p class='label' style='margin-top:8px'>Tomorrow ±{half:.0f} kg (8 in 10 days) · "
            f"{n_cows} cows · per cow per year at this margin ≈ "
            f"${cwt * margin / n_cows * 305:,.0f} (305-day lactation)</p></div>",
            unsafe_allow_html=True)
    else:
        st.info("Add 🥛 milk records in 📦 Data to see this herd in dollars.")

    market_week_panel(k_, u_)

    # 3. trend
    t = pd.DataFrame(MARKET).T.rename(columns={"all_milk": "All-milk", "class3": "Class III",
                                               "class4": "Class IV", "margin": "Margin over feed"})
    t.index = [f"{pd.Timestamp(i + '-01'):%b %Y}" for i in t.index]
    st.markdown(f"**Price trend ($/{u_})**")
    st.dataframe((t * k_).round(2), use_container_width=True)
    with st.expander("Where these prices come from · live prices"):
        for lab, url in MARKET_SRC:
            st.markdown(f"- [{lab}]({url})")
        st.markdown("**Live and local prices**")
        for lab, url in MARKET_LIVE:
            st.markdown(f"- [{lab}]({url})")
        tip("US monthly averages. A farm's own milk cheque differs (co-op premiums, "
                   "components, hauling) - enter your own price above. Feed cost = all-milk "
                   "price − USDA's published margin. Smallholders outside the US: use your "
                   "buyer's price per litre and the FAO link for local market prices.")


# ------------------------------------------------------------------ 💬 Ask HerdStart (Claude)
# Text, a photo, or a voice note (turned into text in the browser - Claude has no audio input)
# -> a short, practical answer that streams in, grounded in this app's current herd data.
# Needs: pip install anthropic streamlit-mic-recorder (scripts/26_chat_setup.sh) and an
# Anthropic credential in the environment (ANTHROPIC_API_KEY or an `ant auth login` profile).
CHAT_MODEL = "claude-opus-5-5"
CHAT_SYSTEM = """You are HerdStart's barn assistant for a dairy farmer. The farmer is busy, often working alone, and may be reading on a phone with dirty hands. Their time is the scarcest thing on the farm.

How to answer:
- Start with the one thing to do now, in one short sentence. Then at most 4 short lines of why or how. Plain words, no jargon, no headings.
- Use the herd snapshot in each message (alerts, jobs, barn heat, breeding, prices, vet contacts). Name cows as "Cow 07". Never invent a number that is not in the snapshot or the photo; if you don't know, say so.
- If something can be done with a button in the app, say which one (for example "⚡ Do it now → 🔧 Fixed it", "📞 Vet tab").
- Photos: say what you see that matters (body condition, posture, feet and legs, udder, wounds, manure, feed, water, equipment) and what to check next. You are not a vet and a photo is not a diagnosis.
- Urgent signs (a down cow, heavy bleeding, bloat, a calving that is stuck, fire, a person hurt): say "Call now" first, with the vet or 911 number from the snapshot.
- If the question is unclear, ask one short question back.
- Latency-sensitive: begin your visible answer immediately."""


def herd_snapshot():
    """Plain-text picture of the farm right now, sent with each question."""
    L = [f"Farm: {CFG.get('location', '')} · {len(ALL_COWS)} dairy cows in one pen",
         f"Time: {pd.Timestamp(day):%a %d %b %Y} {hour:02d}:00 · barn THI {now.THI:.0f} "
         f"({condition(now.THI)[0]}) · outside {now.out_C:.0f} °C",
         "Data this farm has: " + ", ".join(DATA_SOURCES[k].split(" (")[0] for k in sorted(SRC))]
    pct_, ok_, n_ = herd_pct()
    L.append(f"Herd health: {pct_:.0f}% ({ok_} of {n_} cows with no health alert)")
    if cow != HERD:
        L.append(f"Farmer is looking at Cow {cow[1:]}: " + " · ".join(cow_profile(cow)))
    for h_, k, why, src in emergencies(day, hour):
        L.append(f"EMERGENCY {h_:02d}:00: {EMERG[k][0]} - {why}")
    L.append("Alerts now:")
    for r in CI.head(40).itertuples():
        who = f"Cow {r.cow[1:]}" if isinstance(r.cow, str) else "Barn"
        L.append(f"- [{CATS[r.cat][1]}] {who}: {r.title} - {r.reason} -> {r.action}")
    todo = [i for i in action_items() if i["buttons"] and act_done(i["key"]) is None]
    L.append("Open jobs in ⚡ Do it now: " + ("; ".join(i["title"] for i in todo) or "none"))
    auto = auto_actions(day, hour)
    if auto:
        L.append("Done automatically today: " + "; ".join(f"{h_:02d}:00 {did}" for h_, _, _, did in auto))
    L.append("Tomorrow: " + next_day_outlook(day))
    P = MARKET[market_month(day)]
    L.append(f"Prices ({market_month(day)}, US): milk ${P['all_milk']:.2f}/cwt, margin over feed "
             f"${P['margin']:.2f}/cwt")
    vets = ([f"herd vet {CFG.get('my_vet') or ''} {CFG.get('my_vet_phone') or ''}".strip()]
            if CFG.get("my_vet_phone") else [])
    toks = {t.strip(" ,.").lower() for t in str(CFG.get("location", "")).replace(",", " ").split()}
    vets += [f"{v['name']}: " + ", ".join(f"{lab} {num}" for lab, num in v["phones"])
             for v in VET_DIR if toks & set(v["match"])]
    L.append("Who to call: " + ("; ".join(vets) or "no vet saved") + "; emergencies 911")
    return "\n".join(L)


def _photo_block(raw):
    """Phone photo -> JPEG <= 1568 px (what Claude reads well, small upload) as an image block."""
    import base64
    import io
    from PIL import Image
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    im.thumbnail((1568, 1568))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.standard_b64encode(buf.getvalue()).decode()}}


def _ask_stream(history):
    """Yield the answer text as it arrives (for st.write_stream)."""
    try:
        import anthropic
    except ImportError:
        yield ("The assistant isn't installed yet. Run "
               "`bash scripts/26_chat_setup.sh`, then restart the app.")
        return
    try:
        client = anthropic.Anthropic()
        with client.beta.messages.stream(
                model=CHAT_MODEL, max_tokens=4000, messages=history,
                system=[{"type": "text", "text": CHAT_SYSTEM,
                         "cache_control": {"type": "ephemeral"}}],   # frozen prefix
                output_config={"effort": "low"},          # chat: fast, short answers
                betas=["server-side-fallback-2026-07-01"], fallbacks="default") as stream:
            for text in stream.text_stream:
                yield text
            final = stream.get_final_message()
        if final.stop_reason == "refusal":
            yield "\n\n_I can't help with that one - please ask your vet._"
        elif final.stop_reason == "max_tokens":
            yield "…"
    except anthropic.AuthenticationError:
        yield ("No Anthropic credential found. Set `ANTHROPIC_API_KEY` (or run `ant auth login`) "
               "before starting the app.")
    except anthropic.RateLimitError:
        yield "Too many questions at once - try again in a minute."
    except anthropic.APIStatusError as e:
        yield f"The assistant had a problem ({e.status_code}). Try again."
    except anthropic.APIConnectionError:
        yield "No internet connection to the assistant right now."
    except Exception as e:      # missing credentials raise before any request
        yield f"The assistant isn't set up: {e}"


def ask_panel():
    ss = st.session_state
    ss.setdefault("chat", [])            # [{"role", "content", "show", "img"}]
    ss.setdefault("chat_n", 0)           # bumps widget keys to clear photo / voice after a send
    st.markdown("#### 💬 Ask HerdStart")
    tip("Type, talk or show a photo - answers use today's herd data. Photos and words "
               "are sent to Anthropic's Claude to answer; voice is turned into text by your "
               "browser. Not a vet: urgent signs → call your vet.")
    if ss.chat and st.button("🧹 New conversation", key=f"askclr{ss.chat_n}"):
        ss.chat = []
        st.rerun()
    for m in ss.chat:
        with st.chat_message(m["role"], avatar="🧑‍🌾" if m["role"] == "user" else "🐄"):
            if m.get("img"):
                st.image(m["img"], width=220)
            st.markdown(m["show"])
    q, photo, voice = None, None, None
    k = ss.chat_n
    c1, c2, c3 = st.columns(3)
    for col, t_ in zip((c1, c2, c3), ["What needs me today?", "Is the heat costing me milk?",
                                       "Who should I breed this week?"]):
        if col.button(t_, key=f"askq{k}{t_}", use_container_width=True):
            q = t_
    with st.expander("📷 Photo (take or upload)"):
        cam = st.camera_input("Take a photo", key=f"askcam{k}", label_visibility="collapsed")
        up = st.file_uploader("or upload", type=["jpg", "jpeg", "png", "webp"],
                              key=f"askup{k}")
        photo = (cam or up).getvalue() if (cam or up) else None
    try:
        from streamlit_mic_recorder import speech_to_text
        v1, v2 = st.columns([1, 3])
        with v1:
            voice = speech_to_text(language="en-US", start_prompt="🎤 Talk", stop_prompt="⏹ Send",
                                   just_once=True, use_container_width=True, key=f"askstt{k}")
        v2.caption("Tap 🎤, speak, tap ⏹ - your voice note is sent as text.")
    except ImportError:
        tip("🎤 Voice notes: run `bash scripts/26_chat_setup.sh` to turn them on.")
    with st.form(f"askform{k}", clear_on_submit=True):
        a, b = st.columns([5, 1])
        typed = a.text_input("Message", placeholder="Ask about a cow, the barn, a photo…",
                             label_visibility="collapsed")
        sent = b.form_submit_button("Send", use_container_width=True, type="primary")
    if sent and (typed.strip() or photo):
        q = typed.strip() or "What do you see in this photo, and what should I check?"
    if voice:
        q = voice
    if not q:
        return
    content = [{"type": "text", "text": f"<herd_snapshot>\n{herd_snapshot()}\n</herd_snapshot>"}]
    if photo:
        content.append(_photo_block(photo))
    content.append({"type": "text", "text": q})
    ss.chat.append({"role": "user", "content": content, "img": photo,
                    "show": ("🎤 " if voice else "") + q})
    with st.chat_message("user", avatar="🧑‍🌾"):
        if photo:
            st.image(photo, width=220)
        st.markdown(("🎤 " if voice else "") + q)
    history = [{"role": m["role"], "content": m["content"]} for m in ss.chat]
    with st.chat_message("assistant", avatar="🐄"):
        reply = st.write_stream(_ask_stream(history))
    reply = reply if isinstance(reply, str) else "".join(map(str, reply))
    ss.chat.append({"role": "assistant", "content": reply or "…", "show": reply or "…"})
    ss.chat_n += 1                     # clears the photo / voice widgets for the next question


def vet_view_page():
    """🩺 What the herd vet sees - a page they open when it suits them (no daily texts).
    The vet is messaged only when the farmer books a visit, or for a real emergency."""
    D0 = pd.Timestamp(day).normalize()
    st.markdown(f"### 🩺 Vet view · {D0:%a %d %b}")
    st.markdown(f"<span class='label'>{CFG.get('location', '')} · "
                f"{len([c for c in ALL_COWS if c not in CFG['muted']])} cows · opened by the vet "
                "when it suits them</span>", unsafe_allow_html=True)
    # cows that need the vet (visit list) vs cows only watched
    visit, watch = {}, []
    ev = plan_ahead(day)
    for r in ev[ev.kind.isin(["synch", "check"]) & (ev.date <= D0 + pd.Timedelta(days=7))].itertuples():
        visit.setdefault(r.cow, []).append(f"{PLAN_KINDS[r.kind][0]} {PLAN_KINDS[r.kind][1]}"
                                           f" · {r.date:%a %d}")
    for r in CI[CI.cow.notna() & CI.cat.isin(["red", "orange"])
                & ~CI.title.str.startswith(("💕", "💉"))].itertuples():
        visit.setdefault(r.cow, []).append(f"{r.title} · {r.reason}")
    for c in [c for c in ALL_COWS if c not in CFG["muted"]]:
        if breeding_stage(c, day)[0] == "loss":
            visit.setdefault(c, []).append("⚠️ Possible pregnancy loss - recheck")
    for r in CI[CI.cow.notna() & (CI.cat == "yellow")].itertuples():
        if r.cow not in visit:
            watch.append(f"Cow {r.cow[1:]}: {r.title}")
    n = len(visit)
    st.markdown(f"<div class='card' style='padding:10px 14px'><div class='big' style='font-size:1.15rem;"
                f"font-weight:800'>{n} cow{'' if n == 1 else 's'} for your next visit</div>"
                f"<span class='label'>{len(watch)} more watched by HerdStart - no action needed"
                f"</span></div>", unsafe_allow_html=True)
    for c, why in sorted(visit.items()):
        v = cow_vitals(c)
        rs = repro_status(c, day)
        early = [f"{ic} {name}: {what}" for ic, name, lv, what, _ in
                 prevention_checks(c, v, rs, estrous_txt(c, rs, v)) if lv in ("early", "act")]
        vit = " · ".join(x for x in [
            f"🌡️ {v['body_C']:.1f} °C (max {v['body_max']:.1f})" if pd.notna(v["body_C"]) else "",
            f"🥛 {v['milk']:.0f} kg (usual {v['milk_n']:.0f})" if pd.notna(v["milk"]) and
            pd.notna(v["milk_n"]) else "",
            f"🔁 lactation {lactation_no(c, day)}"] if x)
        with st.expander(f"Cow {c[1:]} · " + why[0][:60]):
            st.markdown("<br>".join(why), unsafe_allow_html=True)
            st.markdown(f"<span class='label'>{vit}</span>", unsafe_allow_html=True)
            st.markdown(f"<span class='label'>{rs.get('txt', '')}</span>", unsafe_allow_html=True)
            if early:
                st.markdown("**Early signs:** " + " · ".join(early))
    if watch:
        with st.expander(f"👀 Watched only ({len(watch)})"):
            st.markdown("<br>".join(watch), unsafe_allow_html=True)
    with st.expander("📋 Case notes (copy into your records)"):
        st.code(vet_case_notes(), language=None)
    tip("The vet is not sent daily messages. They get ONE text when the farmer books a visit "
        "(with this page's link), and an immediate call only for an emergency such as an "
        "outbreak or a very sick cow. Everything else waits here until they look.")


def rooms_panel():
    """🏘️ Rooms: where each cow is this hour, pen by pen, with the live camera one tap away.
    Estimated from how she spent the hour (lying = stalls, feeding = bunk, drinking = trough)."""
    st.markdown(f"### 🏘️ Rooms · {int(hour):02d}:00")
    me = HC[(HC.date == day) & (HC.hour == hour)].set_index("cow")
    rooms = {"🛏️ Stalls": [], "🌾 Feed bunk": [], "💧 Water trough": [], "❔ No location": []}
    for c in [c for c in ALL_COWS if c not in CFG["muted"]]:
        if c not in me.index:
            rooms["❔ No location"].append(c)
            continue
        r = me.loc[c]
        v = {"🛏️ Stalls": r.get("lying_pct"), "🌾 Feed bunk": r.get("feeding_pct"),
             "💧 Water trough": r.get("water_pct")}
        v = {k: x for k, x in v.items() if pd.notna(x)}
        rooms[max(v, key=v.get) if v else "❔ No location"].append(c)
    held = gate_holds()
    if held:
        rooms = {f"🚪 {CFG.get('gate', 'Door 5')} pen (held)": list(held), **rooms}
    for name, cs in rooms.items():
        if not cs:
            continue
        a, b = st.columns([4, 1])
        a.markdown(f"<div class='card' style='padding:8px 12px'>{name} <span class='label' "
                   f"style='display:inline'>· {len(cs)} cow{'' if len(cs) == 1 else 's'}</span>"
                   f"<br>{' '.join(c[1:] for c in sorted(cs))}</div>", unsafe_allow_html=True)
        b.button("📹", key=f"room{name}", use_container_width=True, help="Live video",
                 on_click=lambda: st.session_state.update(ptab="📹\nCam", cam_autoplay=True))
    tip("Where each cow spent most of this hour, from the cameras and location/leg tags: "
        "lying → stalls, feeding → feed bunk, drinking → water trough. 📹 opens the barn camera "
        "(this dataset has camera video for Tue 25 Jul, 12:00-15:00).")


def team_panel():
    """👷 Team: who is at work today and who is on now."""
    rows = CFG.get("contacts") or contact_defaults()
    wd = pd.Timestamp(day).weekday()
    team = [r for r in rows if r.get("group") == "👷 Team"]
    st.markdown(f"### 👷 Team · {pd.Timestamp(day):%a %d %b}")
    on_today = [r for r in team if wd in DAYSETS.get(r.get("days", "Every day"), range(7))]
    for r in on_today:
        dot, txt = availability(r, day, int(hour))
        st.markdown(f"<div class='card' style='padding:8px 12px;margin:4px 0'>{dot} {r.get('role', '')}"
                    f" · {r.get('name') or '<span class=label>add a name</span>'}<br><span class='label' "
                    f"style='margin:0'>shift {int(r.get('from_h', 0)):02d}–{int(r.get('to_h', 24)):02d}"
                    f" · {txt}</span></div>", unsafe_allow_html=True)
    off = [r for r in team if r not in on_today]
    if off:
        st.markdown("<span class='label'>Off today: " + ", ".join(r.get("role", "") for r in off)
                    + "</span>", unsafe_allow_html=True)
    st.button("📞 All contacts", key="team_contacts", use_container_width=True,
              on_click=lambda: st.session_state.update(ptab="📞\nCall"))
    tip("Shifts come from 📞 Contacts → ✏️ Edit contacts and hours.")


def about_panel():
    """ℹ️ About the numbers: where they come from and how sure they are."""
    st.markdown("### ℹ️ About the numbers")
    st.markdown(
        f"- 🥛 **Milk tomorrow** = predicted change in the pen's total against each cow's own "
        f"previous week, from the last 3 days of heat (±{1.28 * PM['sd']:.0f} kg covers 8 in 10 "
        f"days; tested error {PM['mae']:.1f} kg on days the model had not seen).\n"
        "- 🐄 **Behaviour** (lying, feeding, drinking, walking) from the camera and leg-tag models, "
        "tested on cows the models had not seen.\n"
        "- 🛡️ **Prevention checks and alerts** flag early signs against each cow's own normal; "
        "they are not a diagnosis.\n"
        "- 💚 **Money** figures are estimates with stated assumptions (⚙️ Settings → 💚).\n"
        "- 📊 **Data:** MmCows - 16 dairy cows, 14 days (Vu et al., NeurIPS 2024, CC BY-NC-SA 4.0).")


def insurance_table(win=7):
    """Each cow over the last `win` days: what a livestock insurer looks at. One row per cow."""
    D0 = pd.Timestamp(day)
    wdays = [d for d in days_all if D0 - pd.Timedelta(days=win - 1) <= pd.Timestamp(d) <= D0]
    m = cow_milk()
    mw = m[m.date.isin(wdays)]
    herd_avg = mw.groupby("cow").milk_kg.mean()
    lp = csv("17_lameness_cow_profile.csv")
    lp = lp.set_index("cow") if lp is not None else None
    try:
        hsi = pd.read_csv(RES / "06_hsi_ranking.csv").set_index("cow")
    except Exception:
        hsi = None
    rows = []
    for c in [c for c in ALL_COWS if c not in CFG["muted"]]:
        mm = mw[mw.cow == c].milk_kg
        n_days = int(mm.notna().sum())
        avg = float(mm.mean()) if n_days else np.nan
        cv = float(mm.std() / mm.mean()) if n_days >= 3 and mm.mean() else np.nan
        pctl = float((herd_avg < avg).sum() / max(len(herd_avg) - 1, 1)) if pd.notna(avg) else np.nan
        la = LA_shown[(LA_shown.cow == c) & LA_shown.date.isin(wdays) & (LA_shown.level == "CHECK")]
        heat_ = la[la.code.isin(["HOT", "BARN"])]
        ill_ = la[~la.code.isin(["HOT", "BARN"])]               # heat waves hit the whole herd
        n_alerts = int(ill_.ep_id.nunique()) if len(ill_) else 0
        n_heat = int(heat_.ep_id.nunique()) if len(heat_) else 0
        lame_now = bool(LAME is not None and len(LAME) and
                        ((LAME.cow == c) & LAME.date.isin(wdays)).any())
        lame_hist = int(lp.loc[c, "lame_dx_total"]) if lp is not None and c in lp.index and \
            pd.notna(lp.loc[c, "lame_dx_total"]) else None
        lame_days = float(lp.loc[c, "days_before"]) if lp is not None and c in lp.index and \
            "days_before" in lp and pd.notna(lp.loc[c, "days_before"]) else np.nan
        lame_recent = bool(pd.notna(lame_days) and lame_days <= 60)
        hw = HC[(HC.cow == c) & HC.date.isin(wdays)]
        t_mean = float(hw.body_C.mean()) if "body_C" in hw and hw.body_C.notna().any() else np.nan
        t_max = float(hw.body_C.max()) if "body_C" in hw and hw.body_C.notna().any() else np.nan
        rs = repro_status(c, day)
        dim = m[(m.cow == c) & (m.date == day)].DIM if "DIM" in m else pd.Series(dtype=float)
        rows.append(dict(cow=c, n_days=n_days, milk_avg=avg, milk_cv=cv, milk_pctl=pctl,
                         n_alerts=n_alerts, n_heat=n_heat, lame_now=lame_now, lame_hist=lame_hist,
                         lame_days=lame_days, lame_recent=lame_recent,
                         t_mean=t_mean, t_max=t_max, state=rs.get("state"),
                         dpreg=rs.get("dpreg"), repro_txt=rs.get("txt", ""),
                         lact=lactation_no(c, day),
                         dim=float(dim.iloc[0]) if len(dim) and pd.notna(dim.iloc[0]) else np.nan,
                         hsi_rank=int(hsi.loc[c, "rank"]) if hsi is not None and c in hsi.index else None,
                         sensors=bool(hw.body_C.notna().any()) if "body_C" in hw else False))
    df = pd.DataFrame(rows)
    # insurability = RISK, like the verdict: few illness alerts 40, sensor-monitored 20,
    # steady milk 15, no recent lameness 15, milk level 10
    df["score"] = (40 * (1 - df.n_alerts.clip(upper=4) / 4) + 20 * df.sensors.astype(float)
                   + 15 * (1 - (df.milk_cv.fillna(0.2) / 0.2).clip(upper=1))
                   + 15 * (~df.lame_recent) + 10 * df.milk_pctl.fillna(0)).round(0)

    def verdict(r):
        why = []
        if r.n_days < win:
            return "pause", [f"only {r.n_days} of {win} days of records"]
        if r.lame_now:
            why.append("lameness flagged this week")
        if r.n_alerts >= 3:
            why.append(f"{r.n_alerts} health alerts this week")
        if r.state == "unknown":
            why.append("breeding records out of date")
        if why:
            return "pause", why
        rv = [x for x in [f"{r.n_alerts} health alerts" if r.n_alerts == 2 else "",
                          f"milk varies ±{100 * r.milk_cv:.0f}%" if pd.notna(r.milk_cv)
                          and r.milk_cv > 0.12 else "",
                          f"lame {int(r.lame_days)} days before" if r.lame_recent else "",
                          "limited health monitoring (milk + records only)" if not r.sensors else ""]
              if x]
        if rv:
            return "review", rv
        return "good", []
    vv = df.apply(verdict, axis=1)
    df["verdict"] = [v[0] for v in vv]
    df["why"] = ["; ".join(v[1]) for v in vv]
    return df.sort_values(["verdict", "score"], key=lambda s_: s_.map({"good": 0, "review": 1, "pause": 2})
                          if s_.name == "verdict" else -s_).reset_index(drop=True), wdays


def insurance_panel():
    """🛡️ Insurance: cow circles by verdict; tap a cow for the details an insurer asks for."""
    df, wdays = insurance_table()
    COL = {"good": "#3fa45b", "review": "#d29a1a", "pause": CATS["red"][2]}
    sel = st.session_state.get("ins_sel")
    if sel and sel in set(df.cow):
        st.button("← Back", key="ins_back", on_click=nav_back)
        r = df[df.cow == sel].iloc[0]
        col = COL[r.verdict]
        preg = (f"pregnant, day {int(r.dpreg)} (due ~{pd.Timestamp(day) + pd.Timedelta(days=GESTATION - int(r.dpreg)):%d %b %Y})"
                if r.state == "pregnant" and r.dpreg is not None and pd.notna(r.dpreg)
                else {"open": "open", "bred": "bred, not yet confirmed"}.get(r.state, "records out of date"))
        facts = [
            ("🥛 Milk, 7-day average", f"{r.milk_avg:.1f} kg/day" if pd.notna(r.milk_avg) else "—"),
            ("📈 Milk steadiness", f"±{100 * r.milk_cv:.0f}% day to day" if pd.notna(r.milk_cv) else "—"),
            ("🏅 Herd position", f"#{int((df.milk_avg > r.milk_avg).sum()) + 1} of {len(df)}"
             if pd.notna(r.milk_avg) else "—"),
            ("🩺 Health alerts, 7 days", f"{r.n_alerts}" + (f" · + {r.n_heat} heat" if r.n_heat else "")),
            ("🌡️ Body temp, 7 days", f"{r.t_mean:.1f} °C avg · max {r.t_max:.1f}" if pd.notna(r.t_mean)
             else "no bolus"),
            ("🦶 Lameness", ("flagged this week" if r.lame_now else "none this week")
             + (f" · last {int(r.lame_days)} d before" if pd.notna(r.lame_days) else "")
             + (f" · ×{r.lame_hist} ever" if r.lame_hist else "")),
            ("🤰 Reproduction", preg),
            ("🔁 Lactation · days in milk", f"{r.lact} · {int(r.dim)}" if pd.notna(r.dim) else f"{r.lact} · —"),
            ("🔥 Heat sensitivity", f"#{r.hsi_rank} of 10 (1 = most sensitive)" if r.hsi_rank else "—"),
            ("📋 Records", f"{r.n_days} of {len(wdays)} days"
             + (" · sensor-monitored" if r.sensors else " · milk and records only"))]
        rows_ = "".join(f"<div style='display:flex;justify-content:space-between;gap:8px;padding:3px 6px;"
                        f"border-radius:6px;background:{T['chip'] if i % 2 == 0 else 'transparent'}'>"
                        f"<span>{k}</span><span style='text-align:right'>{v_}</span></div>"
                        for i, (k, v_) in enumerate(facts))
        verdict = {"good": "✅ Good to insure", "review": "🟡 Review", "pause": "⏸ Not now"}[r.verdict]
        st.markdown(
            f"<div class='card' style='padding:12px;border-left:5px solid {col}'>"
            f"<div style='display:flex;align-items:center;gap:10px'>{avatar(r.cow, col, 54)}"
            f"<div style='flex:1'><div style='font-size:1.15rem'>Cow {r.cow[1:]}</div>"
            f"<div class='label' style='margin:0'>{verdict} · {r.why or 'healthy and productive all week'}"
            f"</div></div><div style='text-align:center'><div style='font-size:1.6rem;color:{col}'>"
            f"{int(r.score)}</div><div class='label' style='margin:0;font-size:.66rem'>insurability</div>"
            f"</div></div><div style='font-size:.82rem;margin-top:8px'>{rows_}</div></div>",
            unsafe_allow_html=True)
        with st.expander("📄 Summary for the insurer (copy)"):
            st.code(f"HerdStart · {pd.Timestamp(wdays[0]):%d %b} – {pd.Timestamp(wdays[-1]):%d %b %Y}\n"
                    f"Cow {r.cow[1:]} | {verdict} | score {int(r.score)} | milk {r.milk_avg:.1f} kg/d "
                    f"(±{100 * (r.milk_cv if pd.notna(r.milk_cv) else 0):.0f}%) | health alerts "
                    f"{r.n_alerts} | lameness {'yes' if r.lame_now else 'no'} | {preg} | "
                    f"lactation {r.lact}", language=None)
        return
    st.markdown("### 🛡️ Insurance")
    cnt = df.verdict.value_counts()
    opts = {f"✅ Good ({cnt.get('good', 0)})": "good", f"🟡 Review ({cnt.get('review', 0)})": "review",
            f"⏸ Not now ({cnt.get('pause', 0)})": "pause"}
    show = st.radio("Show", list(opts), horizontal=True, key="ins_show", label_visibility="collapsed")
    want = opts[show]
    sub = df[df.verdict == want]
    col = COL[want]
    st.markdown(f"""<style>
div.element-container:has(.insrow) + div[data-testid="stHorizontalBlock"] > div[data-testid="column"]{{position:relative}}
div.element-container:has(.insrow) + div[data-testid="stHorizontalBlock"] > div[data-testid="column"] .stButton{{
  position:absolute;inset:0;z-index:3;margin:0}}
div.element-container:has(.insrow) + div[data-testid="stHorizontalBlock"] > div[data-testid="column"] .stButton button{{
  width:100%;height:100%;opacity:0;cursor:pointer}}
</style>""", unsafe_allow_html=True)
    cows_ = list(sub.cow)
    for i in range(0, len(cows_), 4):
        st.markdown("<span class='insrow'></span>", unsafe_allow_html=True)
        for c_col, c in zip(st.columns(4), cows_[i:i + 4]):
            r = sub[sub.cow == c].iloc[0]
            c_col.markdown(f"<div class='cowcard' style='background:{T['card']};border:1px solid {T['line']};"
                           f"border-radius:14px;padding:8px 2px 6px;text-align:center'>{avatar(c, col, 48)}"
                           f"<div style='font-size:.82rem;margin-top:3px'>Cow {c[1:]}</div>"
                           f"<div style='font-size:.76rem;color:{col}'>{int(r.score)}</div></div>",
                           unsafe_allow_html=True)
            c_col.button(f"Open Cow {c[1:]}", key=f"ins{c}", use_container_width=True,
                         on_click=lambda c=c: st.session_state.update(ins_sel=c))
    if not cows_:
        st.markdown("<span class='label'>No cows in this group.</span>", unsafe_allow_html=True)
    tip("Judged on the last 7 days. Tap a cow for the details an insurer asks for. Health alerts "
        "are illness signs; heat-stress alerts are not counted, because a heat wave hits the whole "
        "herd. ✅ = a full week, sensor-monitored, at most 1 health alert, no lameness in 60 days, "
        "milk within ±12%. 🟡 = 2 alerts, milk varying more, recent lameness or milk-and-records-only "
        "monitoring. ⏸ = lameness this week, 3+ alerts or out-of-date records. Number = "
        "insurability (risk) score: few illness alerts 40 + sensor-monitored 20 + steady milk 15 + "
        "no recent lameness 15 + milk level 10. A guide, not an underwriting decision.")


def contacts_panel():
    """📞 Who to call - team, vet, technicians, milk buyer, suppliers - and who is free now."""
    rows = CFG.get("contacts") or contact_defaults()
    av = [(r, *availability(r, day, int(hour))) for r in rows]
    n_free = sum(1 for _, d_, _ in av if d_ == "🟢")
    st.markdown(f"#### 📞 Contacts · <span style='color:#3fa45b'>{n_free} available now</span>"
                f" <span class='label'>({pd.Timestamp(day):%a} {int(hour):02d}:00)</span>",
                unsafe_allow_html=True)
    st.markdown(f"<div class='alert' style='border-left-color:{CATS['red'][2]};margin:4px 0'>"
                f"<b>🚨 Emergency (fire, injury): 911</b></div>", unsafe_allow_html=True)
    for g in CONTACT_GROUPS:
        gr = [x for x in av if x[0].get("group") == g]
        if not gr:
            continue
        gr.sort(key=lambda x: {"🟢": 0, "🟠": 1, "⚪": 2}[x[1]])
        st.markdown(f"**{g}**")
        for i, (r, dot, txt) in enumerate(gr):
            a, b, c3 = st.columns([2.6, 1, 1])
            who = r.get("name") or "<span class='label'>add a name</span>"
            a.markdown(f"{dot} <b>{r.get('role', '')}</b> · {who}<br><span class='label' "
                       f"style='margin:0'>{txt} · {r.get('days', '')} "
                       f"{int(r.get('from_h', 0)):02d}–{int(r.get('to_h', 24)):02d}</span>",
                       unsafe_allow_html=True)
            if r.get("phone"):
                b.link_button("📞 Call", _tel(str(r["phone"])), use_container_width=True,
                              type="primary" if dot == "🟢" else "secondary")
                c3.link_button("💬 Text", _sms(str(r["phone"]), f"HerdStart · {r.get('role', '')}: "),
                               use_container_width=True)
            else:
                b.markdown("<span class='label'>no number</span>", unsafe_allow_html=True)
    with st.expander("✏️ Edit contacts and hours"):
        df = pd.DataFrame(rows)[["group", "role", "name", "phone", "days", "from_h", "to_h",
                                 "on_call"]]
        ed = st.data_editor(
            df, num_rows="dynamic", use_container_width=True, hide_index=True, key="contacts_ed",
            column_config={
                "group": st.column_config.SelectboxColumn("Group", options=CONTACT_GROUPS),
                "days": st.column_config.SelectboxColumn("Days", options=list(DAYSETS)),
                "from_h": st.column_config.NumberColumn("From", min_value=0, max_value=23),
                "to_h": st.column_config.NumberColumn("To", min_value=1, max_value=24),
                "on_call": st.column_config.CheckboxColumn("On call")})
        if st.button("💾 Save contacts", key="contacts_save"):
            save_cfg({"contacts": ed.fillna("").to_dict("records")})
            st.rerun()
    tip("Availability uses each person's days and hours; 🟠 = reachable after hours for "
        "emergencies. The example roles have typical hours - type the real names, numbers and "
        "hours once under ✏️.")
    st.button("🩺 Open the vet view (what your vet sees)", key="to_vetview",
              use_container_width=True,
              on_click=lambda: st.session_state.update(ptab="🩺\nVet view"))
    with st.expander("🩺 Vet: case notes and local clinics"):
        vet_panel()


def vet_panel():
    with st.container(border=True):
        a, b, c_ = st.columns([1.3, 1.3, 1])
        loc = a.text_input("📍 Farm location (town, county or ZIP)", CFG.get("location", ""),
                           key="vet_loc")
        mv = b.text_input("🩺 Your herd vet (name)", CFG.get("my_vet", ""), key="vet_name")
        mp = c_.text_input("Phone", CFG.get("my_vet_phone", ""), key="vet_phone")
        if (loc, mv, mp) != (CFG.get("location", ""), CFG.get("my_vet", ""),
                             CFG.get("my_vet_phone", "")):
            save_cfg({"location": loc, "my_vet": mv, "my_vet_phone": mp})
        la, lo, nw = st.columns([1, 1, 1.6])
        lat_ = la.number_input("Latitude", -90.0, 90.0, float(CFG.get("farm_lat", 40.14)), 0.01,
                               key="farm_lat_in", format="%.2f")
        lon_ = lo.number_input("Longitude", -180.0, 180.0, float(CFG.get("farm_lon", -88.2)), 0.01,
                               key="farm_lon_in", format="%.2f")
        nws_ = nw.toggle("🚨 Live tornado / flood / fire warnings (US National Weather Service)",
                         bool(CFG.get("nws_live", True)), key="nws_in")
        if (lat_, lon_, nws_) != (float(CFG.get("farm_lat", 40.14)), float(CFG.get("farm_lon", -88.2)),
                                  bool(CFG.get("nws_live", True))):
            save_cfg({"farm_lat": lat_, "farm_lon": lon_, "nws_live": nws_})
        if mv or mp:
            x, y = st.columns([3, 1])
            x.markdown(f"**⭐ {mv or 'Your herd vet'}** · {mp or 'add a phone number'}")
            if mp:
                y.link_button("📞 Call", _tel(mp), use_container_width=True)
    # what to say - ready before the call
    st.markdown("**📋 What to tell the vet** (built from today's alerts - copy with the icon)")
    st.code(vet_case_notes(), language=None)
    # directory for this location
    toks = {t.strip(" ,.").lower() for t in loc.replace(",", " ").split()}
    rows = [v for v in VET_DIR if toks & set(v["match"])]
    st.markdown(f"**Near {loc or 'you'}**")
    if not rows:
        st.info("No checked contacts for this location yet. Use the search below and save your "
                "herd vet above.")
    for v in rows:
        with st.container(border=True):
            st.markdown(f"**{v['name']}**  \n{v['for_']}  \n<span class='label'>📍 {v['addr']} · "
                        f"[source]({v['src']})</span>", unsafe_allow_html=True)
            cols = st.columns(len(v["phones"]))
            for col, (lab, num) in zip(cols, v["phones"]):
                col.link_button(f"📞 {num} · {lab}", _tel(num), use_container_width=True)
    q = (loc or "my location").replace(" ", "+")
    st.link_button("🔎 Find more large-animal / dairy vets near this location",
                   f"https://www.google.com/maps/search/large+animal+veterinarian+near+{q}")
    tip("Who to call: a sick cow → your herd vet · 🦠 several sick at once → your vet "
               "first, who decides on samples (diagnostic lab) and state reporting · numbers "
               "checked 14 Nov 2026 from the official pages linked; confirm once and save your own.")


GESTATION = 283   # days, Holstein average
PREG_PHASES = [   # (last day, key, label, colour) - thirds of ~283 d, like human trimesters,
    (94, "t1", "1st third", "#3fa45b"),      # plus the dairy dates that need a job
    (188, "t2", "2nd third", "#2a78d6"),
    (222, "t3", "3rd third", "#8a5cd6"),
    (261, "dry", "Dry-off due / dry", "#e0a020"),   # dry off ~60 d before calving
    (GESTATION, "close", "Due within 3 weeks", "#eb6834"),   # close-up pen, calving watch
    (10 ** 6, "over", "Overdue", "#d64545")]


def preg_phase(dp):
    for last, k, lab_, col in PREG_PHASES:
        if dp <= last:
            return k, lab_, col
    return PREG_PHASES[-1][1:]


def pregnancy_board(cows_, title=True, legend=True):
    """Pregnant cows coloured by how far along they are, with the due date - like trimesters."""
    rows = []
    for c in cows_:
        rs = repro_status(c, day)
        if rs.get("state") == "pregnant" and rs.get("dpreg") is not None:
            rows.append((c, int(rs["dpreg"])))
    if not rows:
        return
    rows.sort(key=lambda r: -r[1])
    if title:
        st.markdown("##### 🤰 Pregnant cows · how far along")
    leg = "".join(f"<span style='display:inline-flex;align-items:center;gap:4px;margin:0 10px 2px 0;"
                  f"font-size:.78rem'><i style='width:11px;height:11px;border-radius:50%;"
                  f"background:{col};display:inline-block'></i>{lab_}</span>"
                  for _, _, lab_, col in PREG_PHASES)
    if legend:
        st.markdown(f"<div style='display:flex;flex-wrap:wrap'>{leg}</div>", unsafe_allow_html=True)
    seg = "".join(f"<i style='position:absolute;top:0;bottom:0;left:{100 * a / GESTATION:.1f}%;"
                  f"width:{100 * (min(b, GESTATION) - a) / GESTATION:.1f}%;background:{col};"
                  f"opacity:.28'></i>"
                  for (a, (b, _, _, col)) in zip([0] + [p_[0] for p_ in PREG_PHASES[:-1]],
                                                 PREG_PHASES) if a < GESTATION)
    for c, dp in rows:
        k, lab_, col = preg_phase(dp)
        due = pd.Timestamp(day) + pd.Timedelta(days=GESTATION - dp)
        left = GESTATION - dp
        when = (f"due ~{due:%d %b} · in {left} d" if left > 0
                else f"due ~{due:%d %b} · {-left} d overdue")
        job = {"dry": " · 🧺 dry her off / keep dry", "close": " · 🏠 close-up pen, watch calving",
               "over": " · 📞 ask the vet"}.get(k, "")
        pos = min(dp, GESTATION) / GESTATION * 100
        st.markdown(
            f"<div style='display:flex;gap:10px;align-items:center;margin:6px 0'>"
            f"{avatar(c, col, 34)}<div style='flex:1;min-width:0'>"
            f"<div style='font-size:.9rem'><b>Cow {c[1:]}</b> <span style='background:{col};"
            f"color:#fff;border-radius:999px;padding:0 8px;font-size:.74rem;font-weight:700'>"
            f"{lab_}</span> <span class='label' style='display:inline'>day {dp} · {when}{job}"
            f"</span></div><div style='position:relative;height:8px;border-radius:4px;"
            f"background:#8882;overflow:hidden;margin-top:4px'>{seg}<i style='position:absolute;"
            f"top:0;bottom:0;left:0;width:{pos:.1f}%;background:{col}'></i></div></div></div>",
            unsafe_allow_html=True)
    tip(f"Day of pregnancy from the vet's last 'NN DAYS' check + days since (else days "
               f"since breeding). Due date = {GESTATION} days. Dry-off ~60 days before calving; "
               "close-up pen the last 3 weeks.")


def _anchors(c, d):
    """Her last calving, and the last breeding / heat / abortion since that calving."""
    e = REPRO[(REPRO.cow == c) & (REPRO.dt < pd.Timestamp(d) + pd.Timedelta(days=1))]
    calved = e[e.kind == "fresh"].dt.max()
    cv = dim_calving(c, d) if has("milk") else pd.NaT       # calving the records missed
    if pd.notna(cv) and (pd.isna(calved) or cv > calved + pd.Timedelta(days=30)):
        calved = cv
    anc = e[e.kind.isin(["bred", "abort", "heat"])]
    if pd.notna(calved):
        anc = anc[anc.dt > calved]
    bred = anc[anc.kind == "bred"].dt.max() if len(anc) else pd.NaT
    ref = anc.dt.max() if len(anc) else pd.NaT
    return calved, ref, bred


PLAN_KINDS = {  # kind: (icon, what, who does it)
    "heat": ("💕", "Heat expected - breed ~12 h after first signs", "AI tech"),
    "return": ("🔁", "Watch for return to heat", "you"),
    "check": ("🩺", "Pregnancy check", "vet"),
    "ready": ("✅", "Waiting period over - ready to breed", "you"),
    "synch": ("💉", "No heat seen - start a synch program", "vet"),
    "dry": ("🧺", "Dry off (60 d before calving)", "you"),
    "close": ("🏠", "Move to close-up pen (3 weeks to calving)", "you"),
    "calve": ("🐮", "Due to calve", "you"),
}


def plan_ahead(d0, horizon=21, long=90):
    """Breeding and pregnancy jobs coming up, from the farm's records (21-day cycle, days
    pregnant, waiting period after calving). One row per cow and job with its date."""
    D0 = pd.Timestamp(d0).normalize()
    ev = []
    if not has("health"):                     # the plan is built from the herd records
        return pd.DataFrame(columns=["date", "cow", "kind"])

    def add(dt, c, kind, lim):
        dt = pd.Timestamp(dt).normalize()
        if 0 <= (dt - D0).days <= lim:
            ev.append(dict(date=dt, cow=c, kind=kind))

    for c in [c for c in ALL_COWS if c not in CFG["muted"]]:
        rs = repro_status(c, d0)
        calved, ref, bred = _anchors(c, d0)
        if rs["state"] == "pregnant" and rs.get("dpreg") is not None:
            if CFG.get("auto_dry", True):
                dp = int(rs["dpreg"])
                for n_, k_ in [(223, "dry"), (262, "close"), (GESTATION, "calve")]:
                    add(D0 + pd.Timedelta(days=n_ - dp), c, k_, long)
        elif rs["state"] == "bred" and pd.notna(bred):
            add(bred + pd.Timedelta(days=21), c, "return", horizon)
            chk = bred + pd.Timedelta(days=28)
            add(max(chk, D0) if (D0 - bred).days <= 35 else chk, c, "check", horizon)
        elif rs["state"] == "open" and "do not breed" not in rs["txt"]:
            if pd.notna(ref):
                k = max(1, -(-(D0 - ref.normalize()).days // 21))
                for j in range(k, k + 2):
                    add(ref + pd.Timedelta(days=21 * j), c, "heat", horizon)
            elif pd.notna(calved):
                vwp = calved + pd.Timedelta(days=50)
                if vwp >= D0:
                    add(vwp, c, "ready", horizon)
                else:
                    add(D0, c, "synch", horizon)
        if "Pregnancy recheck" in ((rs.get("blue") or ("",))[0]):
            add(D0, c, "check", horizon)
    df = pd.DataFrame(ev, columns=["date", "cow", "kind"])
    if not CFG.get("auto_heat", True):
        df = df[~df.kind.isin(["heat", "return"])]
    return df.drop_duplicates().sort_values(["date", "kind", "cow"]).reset_index(drop=True)


def _cows_txt(cs):
    cs = sorted(cs)
    return ", ".join(f"Cow {c[1:]}" for c in cs[:6]) + (f" +{len(cs) - 6}" if len(cs) > 6 else "")


def _plan_lines(ev):
    out = []
    for (dt, k), g in ev.groupby(["date", "kind"], sort=True):
        ic, what, _ = PLAN_KINDS[k]
        out.append(f"<div style='display:grid;grid-template-columns:62px 1fr;gap:6px;"
                   f"padding:3px 0'><span class='label' style='margin:0'>{dt:%a %d}</span>"
                   f"<span>{ic} <b>{what}</b> · {_cows_txt(g.cow)}</span></div>")
    return "".join(out)


def _ids(cs):
    cs = sorted(set(cs))
    return " ".join(c[1:] for c in cs[:8]) + (f" +{len(cs) - 8}" if len(cs) > 8 else "")


def day_history(d):
    """What happened on a past day: [(icon, text)]."""
    out = []
    for h_, ic, why, did in auto_actions(d, 23):
        out.append((ic, f"{h_:02d}:00 {did.lower()}"))
    red, watch_ = day_counts(d)
    if red:
        out.append(("🔔", f"checked: Cow {_ids(red)}"))
    if watch_:
        out.append(("👀", f"watched: Cow {_ids(watch_)}"))
    rec = REPRO[REPRO.dt.dt.normalize() == pd.Timestamp(d)]
    for k, g in rec.groupby("kind"):
        out.append((KIND_LAB.get(k, k).split(" ")[0], f"{KIND_LAB.get(k, k).split(' ', 1)[-1].lower()}"
                    f": Cow {_ids(g.cow)}"))
    if has("milk"):
        m = cow_milk()
        kg = float(m[m.date == d].milk_kg.sum())
        if kg:
            out.append(("🥛", f"{kg:,.0f} kg milk"))
    return out


def plan_calendar(ev, D0):
    """Calendar: past days (what happened) and the next 3 weeks (what is planned)."""
    st.markdown(f"""<style>
div.element-container:has(.plancal) + div[data-testid="stHorizontalBlock"] button,
div.element-container:has(.plancal) + div[data-testid="stHorizontalBlock"] button p{{
  white-space:pre-line;line-height:1.15;font-size:.68rem;padding:2px 0;min-height:48px}}
</style>""", unsafe_allow_html=True)
    start = max(pd.Timestamp(days_all[0]), D0 - pd.Timedelta(days=13))
    end = D0 + pd.Timedelta(days=20)
    first = start - pd.Timedelta(days=start.weekday())
    st.markdown(f"<div style='display:grid;grid-template-columns:repeat(7,1fr);text-align:center;"
                f"font-size:.68rem;color:{T['mute']}'>"
                + "".join(f"<span>{w}</span>" for w in "MTWTFSS") + "</div>", unsafe_allow_html=True)
    have = set(pd.Timestamp(x) for x in days_all)
    wk = first
    while wk <= end:
        st.markdown("<span class='plancal'></span>", unsafe_allow_html=True)
        for c_, k_ in zip(st.columns(7), range(7)):
            t_ = wk + pd.Timedelta(days=k_)
            past = t_ < D0
            if t_ < start or t_ > end or (past and t_ not in have):
                c_.markdown(f"<div style='text-align:center;color:{T['mute']};opacity:.35;"
                            f"font-size:.68rem;padding-top:8px'>{t_.day}</div>",
                            unsafe_allow_html=True)
                continue
            if past:
                nred = len(day_counts(f"{t_:%Y-%m-%d}")[0])
                icons = f"🔔{nred}" if nred else "✓"
            else:
                g = ev[ev.date == t_]
                icons = "".join(f"{PLAN_KINDS[k][0]}{n}" for k, n in g.kind.value_counts().items())
            sel = st.session_state.get("plan_sel") == f"{t_:%Y-%m-%d}"
            c_.button(f"{'📍' if t_ == D0 else ''}{t_.day}\n{icons or '·'}", key=f"pcal{t_:%m%d}",
                      use_container_width=True, type="primary" if sel else "secondary",
                      on_click=lambda t_=t_: st.session_state.update(plan_sel=f"{t_:%Y-%m-%d}"))
        wk += pd.Timedelta(days=7)
    sel = st.session_state.get("plan_sel")
    if sel:
        t_ = pd.Timestamp(sel)
        if t_ < D0:
            rows = day_history(sel)
            title = f"{t_:%a %d %b} · what happened"
        else:
            g = ev[ev.date == t_]
            rows = [(PLAN_KINDS[k][0], f"{PLAN_KINDS[k][1].split(' - ')[0].lower()}: Cow {_ids(gg.cow)}")
                    for k, gg in g.groupby("kind")]
            title = f"{t_:%a %d %b} · {'today' if t_ == D0 else 'planned'}"
        body = "".join(f"<div style='padding:2px 0'>{ic} {tx}</div>" for ic, tx in rows) or \
            "<div class='label' style='margin:0'>nothing</div>"
        st.markdown(f"<div class='card' style='padding:8px 12px;margin:6px 0'><div class='label' "
                    f"style='margin:0 0 3px'>{title}</div>{body}</div>", unsafe_allow_html=True)
        st.button("✕ Close", key="plan_close", on_click=lambda: st.session_state.update(plan_sel=None))


def plan_panel(n_todo=0):
    """📋 Plan: the calendar first (tap a past day to see what happened), then today, the next
    7 days and what is coming, in one short card."""
    D0 = pd.Timestamp(day).normalize()
    if not has("health"):
        st.markdown("<div class='card'>📋 The plan needs the herd records. Turn on Health & "
                    "breeding records in ⚙️ Settings → 📦 Data.</div>", unsafe_allow_html=True)
        st.button("⚙️ Open Settings", key="plan_set", use_container_width=True, on_click=go_settings)
        return
    ev = plan_ahead(day)
    st.markdown(f"#### 📅 {D0:%B %Y}")
    plan_calendar(ev, D0)
    # one card: today / next 7 days / coming up
    cows_ = [c for c in ALL_COWS if c not in CFG["muted"]]
    stg = {c: breeding_stage(c, day)[0] for c in cows_}
    today_rows = [f"{lab_.split(' ', 1)[0]} {lab_.split(' ', 1)[1].lower()} · Cow {_ids(cs)}"
                  for k, lab_, _ in STAGES for cs in [[c for c in cows_ if stg[c] == k]]
                  if cs and k in ("now", "loss", "check", "soon", "return")]
    today_rows += [f"{PLAN_KINDS[k][0]} {PLAN_KINDS[k][1].split(' - ')[0].lower()} · Cow {_ids(g.cow)}"
                   for k, g in ev[ev.date == D0].groupby("kind")]
    nxt = ev[(ev.date > D0) & (ev.date <= D0 + pd.Timedelta(days=7))]
    next_rows = [f"<span class='label' style='display:inline'>{dt:%a %d}</span> {PLAN_KINDS[k][0]} "
                 f"{PLAN_KINDS[k][1].split(' - ')[0].lower()} · Cow {_ids(g.cow)}"
                 for (dt, k), g in nxt.groupby(["date", "kind"])]
    chk = ev[ev.kind.isin(["check", "synch"]) & (ev.date <= D0 + pd.Timedelta(days=7))]
    if CFG.get("auto_vet", True) and chk.cow.nunique() >= int(CFG.get("vet_min", 3)):
        next_rows.insert(0, f"🩺 one vet visit · {chk.cow.nunique()} cows")
    heats = ev[(ev.kind == "heat") & (ev.date <= D0 + pd.Timedelta(days=7))]
    if len(heats):
        next_rows.insert(0, f"💕 AI technician · {', '.join(f'{d:%a %d}' for d in sorted(heats.date.unique()))}")
    up = ev[(ev.date > D0 + pd.Timedelta(days=7)) & ev.kind.isin(["dry", "close", "calve", "heat"])]
    up_rows = [f"<span class='label' style='display:inline'>{dt:%d %b}</span> {PLAN_KINDS[k][0]} "
               f"{PLAN_KINDS[k][1].split(' (')[0].split(' - ')[0].lower()} · Cow {_ids(g.cow)}"
               for (dt, k), g in up.groupby(["date", "kind"])][:6]

    def grp(title, rows, empty):
        body = "".join(f"<div style='padding:2px 0'>{x}</div>" for x in rows) or \
            f"<div class='label' style='margin:0'>{empty}</div>"
        return (f"<div style='margin:4px 0 8px'><div class='label' style='margin:0 0 2px;"
                f"font-size:.72rem;letter-spacing:.06em'>{title}</div>{body}</div>")
    st.markdown("<div class='card' style='padding:10px 14px'>"
                + grp(f"📍 TODAY · {D0:%a %d}", today_rows, "nothing today")
                + grp("⏭️ NEXT 7 DAYS", next_rows, "nothing planned")
                + grp("🔭 COMING UP", up_rows, "nothing in the next 3 months")
                + "</div>", unsafe_allow_html=True)
    tip("Tap a day: past days show what happened (🔔 = cows checked), future days what is "
        "planned. Dates come from the farm's records: 21-day heat cycle, pregnancy check 28-35 "
        "days after breeding, 50-day wait after calving, days pregnant.")


def breeding_panel():
    """Breeding is managed in groups (by cycle stage / synch program, or by lactation), so
    cows are shown as groups with ONE job per group."""
    by = st.radio("Group by", ["Cycle stage", "Lactation"], horizontal=True, key="brd_by",
                  label_visibility="collapsed")
    cows_ = [c for c in ALL_COWS if c not in CFG["muted"]]
    info = {c: (*breeding_stage(c, day), lactation_no(c, day)) for c in cows_}
    lab = dict((k, l) for k, l, _ in STAGES)

    def chips(cs, show_stage=False):
        out = []
        for c in cs[:12]:
            st_, rs, ln = info[c]
            sub = lab[st_].split(" ", 1)[0] + " " if show_stage else ""
            ring = (preg_phase(int(rs["dpreg"]))[2] if rs.get("state") == "pregnant"
                    and rs.get("dpreg") is not None else CATS["blue"][2])
            out.append(f"<span style='display:inline-flex;align-items:center;gap:4px;"
                       f"margin:2px 8px 2px 0'>{avatar(c, ring, 30)}{sub}"
                       f"Cow {c[1:]}</span>")
        more = f" <span class='label'>+{len(cs) - 12} more</span>" if len(cs) > 12 else ""
        return "".join(out) + more

    if by == "Cycle stage":
        for k, l, job in STAGES:
            cs = [c for c in cows_ if info[c][0] == k]
            if not cs:
                continue
            col = CATS["red"][2] if k == "now" else CATS["blue"][2]
            why = "" if len(cs) > 1 else f" · {info[cs[0]][1]['txt']}"
            st.markdown(f"<div class='alert' style='border-left-color:{col};margin:3px 0'>"
                        f"<b>{l} · {len(cs)}</b> <span class='label'>➡️ {job}{why}</span><br>"
                        f"{chips(cs)}</div>", unsafe_allow_html=True)
    else:
        grp = {}
        for c in cows_:
            ln = info[c][2]
            grp.setdefault("1st lactation" if ln <= 1 else "2nd lactation" if ln == 2
                           else "3rd+ lactation", []).append(c)
        for g in ["1st lactation", "2nd lactation", "3rd+ lactation"]:
            cs = grp.get(g, [])
            if not cs:
                continue
            cnt = pd.Series([info[c][0] for c in cs]).value_counts()
            summ = " · ".join(f"{lab[k].split(' ', 1)[0]} {cnt[k]}" for k, _, _ in STAGES
                              if k in cnt)
            st.markdown(f"<div class='alert' style='border-left-color:{CATS['blue'][2]};"
                        f"margin:3px 0'><b>{g} · {len(cs)} cows</b> <span class='label'>"
                        f"{summ}</span><br>{chips(cs, True)}</div>", unsafe_allow_html=True)
    n_preg = sum(1 for c in cows_ if repro_status(c, day).get("state") == "pregnant")
    if n_preg:
        with st.expander(f"🤰 Pregnant cows · how far along ({n_preg})"):
            pregnancy_board(cows_, title=False)
    tip("From the farm's health records (breedings, preg checks, calvings, synch "
               "programs) + walking: a cow walking ≥ 1.5× her usual while open is flagged in "
               "heat. 💕 Breed today is 🔴 Urgent - the window is ~12 h and a miss costs 21 days.")


def herd_health_card():
    """Herd health % = cows with no 🔴/🟠 health issue right now / cows in the herd (muted cows
    under treatment left out; breeding items are not ill health)."""
    cows_ = [c for c in ALL_COWS if c not in CFG["muted"]]
    ill = CI[CI.cat.isin(["red", "orange"]) & CI.cow.notna()
             & ~CI.title.str.startswith(("💕", "💉", "🦠", "🔧"))]
    ill = ill[ill.cow.isin(cows_)].drop_duplicates("cow")
    n, k = len(cows_), ill.cow.nunique()
    pct = 100 * (n - k) / n if n else 100
    col = "#3fa45b" if pct >= 90 else CATS["orange"][2] if pct >= 75 else CATS["red"][2]
    why = {}
    for t in ill.title:
        lab = ("🥵 overheated" if t.startswith("🥵") else "🤒 possible fever" if t.startswith("🤒")
               else "🦶 feet / walking"
               if t.startswith(("🦶", "🐢")) else "🥛 milk drop" if t.startswith("🥛")
               else "other")
        why[lab] = why.get(lab, 0) + 1
    det = " · ".join(f"{v} {k_}" for k_, v in why.items()) or "no cow has a health issue"
    muted = len(ALL_COWS) - n
    # lowest point so far today: cows inside an 🟠/🔴 episode (alert sent, not yet back to normal)
    a = LA_shown[(LA_shown.date == day) & (LA_shown.cow.isin(cows_)) & (LA_shown.hour <= hour)]
    ck = a[a.level == "CHECK"].groupby("ep_id").agg(cow=("cow", "first"), s=("hour", "min"))
    ck["e"] = ck.index.map(a[a.level == "RESOLVED"].groupby("ep_id").hour.min()).fillna(99)
    low = None
    for h_ in range(hour + 1):
        k_h = ck[(ck.s <= h_) & (ck.e > h_)].cow.nunique()
        p_h = 100 * (n - max(k_h, 0)) / n if n else 100
        if low is None or p_h < low[0]:
            low = (p_h, h_)
    low_txt = (f" · lowest today {low[0]:.0f}% at {low[1]:02d}:00"
               if low and low[0] < pct - 0.5 else "")
    st.markdown(f"<div class='card'><p class='label'>Herd health · {pd.Timestamp(day):%a %d %b} "
                f"{hour:02d}:00</p><div style='display:flex;align-items:baseline;gap:12px'>"
                f"<p class='hero' style='color:{col}'>{pct:.0f}%</p><b>{n - k} of {n} cows "
                f"healthy</b></div><div style='height:10px;border-radius:5px;background:"
                f"{T['line']};margin:6px 0'><div style='width:{pct:.0f}%;height:10px;"
                f"border-radius:5px;background:{col}'></div></div><span class='label'>{det}{low_txt}"
                f"{f' · {muted} muted (under treatment) not counted' if muted else ''}</span>"
                "</div>", unsafe_allow_html=True)


def cooling_buttons():
    """Approve / deny tomorrow's automatic cooling (shown under the daily summary)."""
    i = days_all.index(day)
    if i + 1 >= len(days_all) or not cooling_plan(days_all[i + 1]):
        return
    d2 = days_all[i + 1]
    dec = cooling_ok(d2)
    if not CFG.get("cool_ask") and dec is None:
        return                                   # automatic: nothing to tap

    def _set(v):
        ok_ = dict(CFG.get("auto_ok", {}))
        if v is None:
            ok_.pop(str(d2), None)
        else:
            ok_[str(d2)] = v
        save_cfg({"auto_ok": ok_})

    b1, b2 = st.columns(2)
    if dec is None:
        b1.button("✅ Approve tomorrow's cooling", key=f"ok_yes{d2}", on_click=_set, args=("yes",),
                  use_container_width=True)
        b2.button("⛔ Deny", key=f"ok_no{d2}", on_click=_set, args=("no",),
                  use_container_width=True)
    else:
        b1.button("↩️ Change my answer", key=f"ok_undo{d2}", on_click=_set, args=(None,),
                  use_container_width=True)


CAMS_FILE = RES / "16_cameras.json"
CAM_AREAS = ["Feed bunk", "Water trough", "Stalls", "Alley", "Parlour / robot", "Calving pen",
             "Heifer / dry cow pen", "Other"]


def extra_cameras():
    try:
        return json.loads(CAMS_FILE.read_text())
    except Exception:
        return []


def add_camera_button():
    """➕ Add camera: name, area, stream address. Saved for the on-farm vision box, which reads
    each stream, finds cows (same model as the 4 barn cameras) and feeds HerdStart."""
    cams = extra_cameras()
    a, b = st.columns([4, 1.4])
    if cams:
        a.markdown("<p class='label' style='margin:6px 0'>Added: " + " · ".join(
            f"📷 {c_['name']} ({c_['area']})" for c_ in cams) + " - live once the farm vision box "
            "reads the stream</p>", unsafe_allow_html=True)
    with b.popover("➕ Add camera", use_container_width=True):
        with st.form("add_cam", clear_on_submit=True):
            nm = st.text_input("Name", placeholder="e.g. Parlour exit")
            ar = st.selectbox("Where is it?", CAM_AREAS)
            url = st.text_input("Stream address", placeholder="rtsp://192.168.1.20/stream1",
                                help="Most farm IP cameras give an RTSP address. It stays on "
                                     "this computer.")
            if st.form_submit_button("➕ Add", type="primary", use_container_width=True) and nm:
                cams.append(dict(name=nm.strip(), area=ar, url=url.strip()))
                CAMS_FILE.write_text(json.dumps(cams, indent=1))
                st.rerun()
        for k_, c_ in enumerate(cams):
            st.markdown(f"📷 **{c_['name']}** · {c_['area']}<br><span class='label'>"
                        f"{c_['url'] or 'no address yet'}</span>", unsafe_allow_html=True)
            if st.button(f"✕ Remove {c_['name']}", key=f"camrm{k_}"):
                CAMS_FILE.write_text(json.dumps([x for j_, x in enumerate(cams) if j_ != k_],
                                                indent=1))
                st.rerun()
        tip("Tip: a camera at the parlour exit or the water trough sees every cow every "
                   "day - good for walking (feet) and body-condition checks.")


def _job_cards(items, pre):
    for it in items:
        st.markdown(f"<div class='alert' style='border-left-color:{CATS[it['urg']][2]};"
                    f"margin-bottom:4px'>{it['title']}<br>"
                    f"<span class='label'>{it['why']}</span></div>", unsafe_allow_html=True)
        if it["buttons"]:
            cols = st.columns(len(it["buttons"]))
            for k_, (col, (lab, what, eff)) in enumerate(zip(cols, it["buttons"])):
                col.button(lab, key=f"{pre}{day}{it['key']}{k_}", use_container_width=True,
                           type="primary" if k_ == 0 and it["urg"] == "red" else "secondary",
                           on_click=do_act, args=(it["key"], what, it["cows"], eff))


def gate_queue():
    """🎯 What the gate / parlor will do for single cows, from the plan and today's checks."""
    gate = CFG.get("gate", "Door 5")
    D0 = pd.Timestamp(day).normalize()
    out = []
    held = gate_holds()
    if held:
        out.append(("next milking", "🚪", f"Held at {gate} for breeding work: {_cows(held)}"))
    ev = plan_ahead(day)
    nxt = ev[ev.date <= D0 + pd.Timedelta(days=7)]
    for (dt, k), g in nxt.groupby(["date", "kind"]):
        when = "today" if dt == D0 else f"{dt:%a %d}"
        cs = _cows_txt(g.cow)
        if k in ("synch", "check") and CFG.get("auto_vet", True):
            out.append((when, "🩺", f"Held at {gate} for the vet visit: {cs}"))
        elif k == "heat":
            out.append((when, "💕", f"Held for breeding if in heat (confirmed on camera / "
                                    f"walking): {cs}"))
        elif k == "dry":
            out.append((when, "🧺", f"Sorted to the dry-off pen after milking: {cs}"))
        elif k == "close":
            out.append((when, "🏠", f"Sorted to the close-up pen: {cs}"))
    sick = CI[CI.cat.isin(["orange"]) & CI.cow.notna() & CI.title.str.startswith(("🦶", "🐢"))]
    if len(sick):
        out.append(("next milking", "🦶", f"Foot bath + hoof-trimmer list: "
                                          f"{_cows(sorted(sick.cow.unique()))}"))
    return out


def checkup_card():
    """Like a doctor's visit: what happened since you last looked, what resolved by itself,
    what is due - whether you last looked yesterday or a month ago."""
    now_ = pd.Timestamp(day) + pd.Timedelta(hours=int(hour))
    since = st.radio("Since", ["your last look", "7 days", "30 days"], horizontal=True,
                     key="since", label_visibility="collapsed")
    start = None
    if since == "your last look" and st.session_state.seen_prev:
        try:
            start = pd.to_datetime(st.session_state.seen_prev, format="%Y-%m-%d %H")
        except Exception:
            start = None
    if since == "7 days":
        start = now_ - pd.Timedelta(days=7)
    elif since == "30 days":
        start = now_ - pd.Timedelta(days=30)
    if start is None or start >= now_:
        start = now_ - pd.Timedelta(days=1)
    n_auto = 0
    for d in days_all:
        t_d = pd.Timestamp(d)
        if t_d.normalize() < start.normalize() or t_d > now_:
            continue
        for a_ in auto_actions(d, 23 if d != day else int(hour)):
            ts = t_d + pd.Timedelta(hours=int(a_[0]))
            n_auto += start <= ts <= now_
    la = LA_shown[LA_shown.cow != "BARN"].copy()
    la["ts"] = pd.to_datetime(la.date) + pd.to_timedelta(la.hour, unit="h")
    la = la[(la.ts >= start) & (la.ts <= now_)]
    ck = set(la[la.level == "CHECK"].ep_id)
    res = set(la[la.level == "RESOLVED"].ep_id) & ck
    rec = REPRO[(REPRO.dt >= start.normalize()) & (REPRO.dt <= now_)].kind.value_counts()
    rtxt = " · ".join(f"{n} {w}" for k, w in [("bred", "breedings"), ("preg", "pregnancy "
                      "checks"), ("fresh", "calvings"), ("abort", "pregnancy losses")]
                      for n in [int(rec.get(k, 0))] if n)
    due = plan_ahead(day)
    due = due[due.date <= pd.Timestamp(day) + pd.Timedelta(days=7)].kind.value_counts()
    dtxt = " · ".join(f"{PLAN_KINDS[k][0]} {n}" for k, n in due.items()) or "nothing"
    st.markdown(
        f"<div class='card' style='padding:12px 16px'><b>Since {start:%a %d %b %H:00}</b>"
        f"<div style='margin-top:6px'>🤖 <b>{n_auto}</b> things done by the barn</div>"
        f"<div>🔔 <b>{len(ck)}</b> cow alerts · <b>{len(res)}</b> settled by themselves</div>"
        + (f"<div>📋 Records: {rtxt}</div>" if rtxt else "")
        + f"<div>📅 Due in the next 7 days: {dtxt}</div></div>", unsafe_allow_html=True)


def daily_value():
    """Today in money and time: milk income, what is left after feed, and a cautious estimate
    of what HerdStart saved. Every assumption is listed and can be changed in ⚙️ Settings."""
    pct, healthy, n = herd_pct()
    stars = 5 if pct >= 95 else 4 if pct >= 90 else 3 if pct >= 80 else 2 if pct >= 70 else 1
    mood_ = {5: "Great day", 4: "Good day", 3: "OK day", 2: "Tough day", 1: "Hard day"}[stars]
    P = MARKET[market_month(day)]
    price = float(CFG.get("my_milk_price", 0.0)) or P["all_milk"]          # $/cwt
    feed = float(CFG.get("my_feed_cost", 0.0)) or (P["all_milk"] - P["margin"])
    kg = np.nan
    if has("milk"):
        m = cow_milk()
        kg = float(m[(m.date == day) & ~m.cow.isin(CFG["muted"])].milk_kg.sum()) or np.nan
    income = kg / KG_PER_CWT * price if pd.notna(kg) else np.nan
    left = kg / KG_PER_CWT * (price - feed) if pd.notna(kg) else np.nan
    # ---- saved (estimates)
    saved = []
    autos = auto_actions(day, hour)
    rate = float(CFG.get("labor_rate", 18.0))
    n_old = sum(1 for p_ in phone_plan(day, hour, mode="Every cow") if not p_[3])
    n_new = sum(1 for p_ in phone_plan(day, hour) if not p_[3])
    mins = 10 * len(autos) + 5 * max(n_old - n_new, 0)
    if mins:
        saved.append(("⏱", f"{mins / 60:.1f} h of your time", mins / 60 * rate,
                      f"{len(autos)} automatic jobs × 10 min + {max(n_old - n_new, 0)} needless "
                      f"buzzes avoided × 5 min, at ${rate:.0f}/h"))
    hd_ = H[(H.date == day) & (H.hour <= hour)]
    hot = hd_.THI.max() >= float(CFG["fans_thi"]) if len(hd_) else False
    if hot and any(a_[1] in ("🌀", "🚿") for a_ in autos):
        ck = float(CFG.get("cool_kg", 1.5))
        saved.append(("🌀", f"{n * ck:.0f} kg milk kept by cooling on time",
                      n * ck / KG_PER_CWT * price,
                      f"{n} cows × {ck:g} kg/cow on a hot day when fans and soakers run on time"))
    brd = [c for c in CI[CI.title.str.startswith(("💕", "💉"))].cow.dropna().unique()]
    if brd:
        oc = float(CFG.get("open_day_cost", 4.0))
        saved.append(("💕", f"{len(brd)} heat{'s' if len(brd) > 1 else ''} caught on time",
                      len(brd) * 21 * oc, f"each one saves a 21-day cycle × ${oc:g}/day open"))
    sick = {e[1] for e in sick_events(day, hour)}
    if sick:
        saved.append(("🩺", f"{len(sick)} sick cow{'s' if len(sick) > 1 else ''} caught early",
                      np.nan, "found the same day - value depends on the case, not counted"))
    total = float(np.nansum([x[2] for x in saved])) if saved else 0.0
    return dict(pct=pct, healthy=healthy, n=n, stars=stars, mood=mood_, kg=kg, income=income,
                left=left, price=price, feed=feed, saved=saved, total=total,
                hours=mins / 60)


def value_section(V):
    st.markdown(f"**{'★' * V['stars']}{'☆' * (5 - V['stars'])} {V['mood']}** · "
                f"{V['healthy']} of {V['n']} cows healthy ({V['pct']:.0f}%)")
    if pd.notna(V["kg"]):
        st.markdown(f"🥛 **{V['kg']:,.0f} kg** milk today ≈ **${V['income']:,.0f}** · "
                    f"left after feed ≈ **${V['left']:,.0f}**")
    st.markdown(f"💚 **HerdStart saved you ≈ ${V['total']:,.0f}** today")
    for ic, what, usd, how in V["saved"]:
        st.markdown(f"{ic} {what}" + (f" · **≈ ${usd:,.0f}**" if pd.notna(usd) else "")
                    + f"<br><span class='label'>{how}</span>", unsafe_allow_html=True)
    tip(f"Estimates, not accounts. Milk ${V['price']:.2f}/cwt and feed ${V['feed']:.2f}/cwt "
        "(your own prices if set in 💲 Market, else the USDA month). Savings use: labour "
        f"${float(CFG.get('labor_rate', 18)):g}/h, ${float(CFG.get('open_day_cost', 4)):g} per "
        f"day a cow stays open, {float(CFG.get('cool_kg', 1.5)):g} kg/cow kept by cooling on a "
        "hot day (published cooling trials report roughly 1-3 kg). Change them in ⚙️ Settings.")


def home_panel():
    """🏠 Home fits one phone screen: the answer, today's jobs, and four tiles. A tile opens
    its list in place (← goes back), so the farmer never has to scroll."""
    now_ = pd.Timestamp(day) + pd.Timedelta(hours=int(hour))
    if "seen_prev" not in st.session_state:
        st.session_state.seen_prev = CFG.get("last_seen")
    save_cfg({"last_seen": f"{now_:%Y-%m-%d %H}"})
    items = action_items()
    need = [i for i in items if i["buttons"] and i["urg"] in ("red", "orange")
            and act_done(i["key"]) is None]
    watch = [i for i in items if i["urg"] == "yellow"]
    autos = auto_actions(day, hour)
    gq = gate_queue()
    due = plan_ahead(day)
    due = due[due.date <= pd.Timestamp(day) + pd.Timedelta(days=7)]
    sec = st.session_state.get("home_sec")
    if sec:
        st.button("← Home", key="home_back", on_click=nav_back)
        if sec == "need":
            st.markdown(f"**🔴 Needs you · {len(need)}**")
            if need:
                _job_cards(need, "home")
            else:
                st.markdown("Nothing.")
        elif sec == "watch":
            st.markdown(f"**👀 Watching · {len(watch)}**")
            if watch:
                _job_cards(watch, "hw")
            else:
                st.markdown("No cow is being watched.")
            tip(f"A watched cow only becomes a call if she gets worse: still hot "
                f"{int(CFG.get('fever_h', 3))} h after cooling started, above "
                f"{float(CFG.get('severe_c', 39.5)):.1f} °C, or a fever together with low milk "
                "or low walking. Change these in 🤖 Rules.")
        elif sec == "auto":
            st.markdown(f"**🤖 Done by the barn today · {len(autos)}**")
            for h_, ic, why, did in autos:
                st.markdown(f"**{h_:02d}:00** {ic} {did} <span class='label'>· {why}</span>",
                            unsafe_allow_html=True)
        elif sec == "gate":
            st.markdown(f"**🎯 At the gate & parlor · {len(gq)}**")
            for when, ic, txt in gq:
                st.markdown(f"<b>{when}</b> · {ic} {txt}", unsafe_allow_html=True)
            tip("Single cows get their job where they already are: sorted by the gate to the "
                "right pen, or checked while standing in the parlor. Nobody rounds them up.")
        elif sec == "check":
            st.markdown("**📋 Check-up · since your last look**")
            checkup_card()
            st.button("📋 Open the plan", key="home_plan", use_container_width=True,
                      on_click=lambda: st.session_state.update(ptab="📋\nPlan", panel="📋 Plan",
                                                               home_sec=None))
        return
    n = len(need)
    V = daily_value()
    cond, cdot = condition(now.THI)
    hcol = "#3fa45b" if V["pct"] >= 90 else CATS["orange"][2] if V["pct"] >= 75 else CATS["red"][2]
    head = ("🟢 Nothing needs you" if n == 0 else
            f"🔴 {n} thing{'s' if n > 1 else ''} need{'' if n > 1 else 's'} you")

    def w(icon, val, lab_, col=None):
        return (f"<div style='background:{T['chip']};border-radius:14px;padding:8px 6px;text-align:center;"
                f"min-width:0'><div style='font-size:1.15rem'>{icon}</div><div style='font-size:1.15rem;"
                f"font-weight:600;color:{col or T['ink']};line-height:1.15'>{val}</div><div "
                f"class='label' style='font-size:.68rem;margin:0'>{lab_}</div></div>")
    barn_t = f"{now.barn_C:.0f}°" if has("barn") and pd.notna(now.barn_C) else "—"
    st.markdown(
        f"<div class='card' style='padding:10px 12px;margin-bottom:6px'>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;gap:8px'>"
        f"<span style='font-size:1.02rem;color:{'#3fa45b' if n == 0 else CATS['red'][2]}'>{head}</span>"
        f"<span class='label' style='margin:0'>{cdot} {cond.split(' –')[0]}</span></div>"
        f"<div style='display:grid;grid-template-columns:repeat(3,1fr);gap:6px;margin-top:8px'>"
        + w("🌡️", barn_t, f"barn · THI {now.THI:.0f}")
        + w("💧", f"{now.rh:.0f}%", "humidity")
        + w("⛅", f"{now.out_C:.0f}°", f"outside · {now.wind_kmh:.0f} km/h")
        + w("💚", f"{V['pct']:.0f}%", "herd healthy", hcol)
        + w("🥛", f"${V['income']:,.0f}" if pd.notna(V["income"]) else "—", "milk today")
        + w("💰", f"${V['total']:,.0f}", "saved today", "#3fa45b")
        + f"</div><div style='font-size:.8rem;margin-top:6px'>{'★' * V['stars']}{'☆' * (5 - V['stars'])}"
          f" <span class='label' style='display:inline'>{V['mood']}</span></div></div>",
        unsafe_allow_html=True)
    if need:
        _job_cards(need[:1], "home")
        if n > 1:
            st.button(f"+ {n - 1} more", key="home_more", use_container_width=True,
                      on_click=lambda: st.session_state.update(home_sec="need"))
    # app icons, like a phone home screen
    st.markdown(f"""<style>
div.element-container:has(.appgrid) + div[data-testid="stHorizontalBlock"] button{{
  min-height:78px !important;border-radius:18px !important;padding:4px 2px !important;
  background:{T['card']} !important}}
div.element-container:has(.appgrid) + div[data-testid="stHorizontalBlock"] button p{{
  white-space:pre-line;line-height:1.2;font-size:.72rem !important;font-weight:500 !important}}
div.element-container:has(.appgrid) + div[data-testid="stHorizontalBlock"] button p::first-line{{
  font-size:1.75rem}}
</style>""", unsafe_allow_html=True)
    nw = len(watch)
    apps = [("🐄", "Cows", {"ptab": "🐄\nCows"}), ("📋", "Plan", {"ptab": "📋\nPlan"}),
            ("👀", f"Watching{f' {nw}' if nw else ''}", {"home_sec": "watch"}),
            ("💕", "Breeding", {"ptab": "💕\nBreed"}),
            ("🏘️", "Rooms", {"ptab": "🏘️\nRooms"}), ("👷", "Team", {"ptab": "👷\nTeam"}),
            ("🩺", "Vet", {"ptab": "🩺\nVet view"}), ("💲", "Market", {"ptab": "💲\nMarket"}),
            ("🤖", f"Barn {len(autos)}", {"home_sec": "auto"}),
            ("🎯", f"Gate {len(gq)}", {"home_sec": "gate"}),
            ("⚙️", "Settings", {"page": "⚙️ Settings"}),
            ("🛡️", "Insurance", {"ptab": "🛡️\nInsurance"})]
    for i in range(0, len(apps), 4):
        st.markdown("<span class='appgrid'></span>", unsafe_allow_html=True)
        for col, (ic, lab_, go_) in zip(st.columns(4), apps[i:i + 4]):
            col.button(f"{ic}\n{lab_}", key=f"app{lab_.split()[0]}", use_container_width=True,
                       on_click=lambda g=go_: st.session_state.update(**g, ins_sel=None))


def _cow_state(c, rs):
    r_ = CI[CI.cow == c]
    worst = next((k for k in ["red", "orange", "yellow"] if (r_.cat == k).any()), None)
    if worst:
        t_ = r_[r_.cat == worst].title.iloc[0].split(" · ")[0]
        return CATS[worst][2], (t_[:22] + "…") if len(t_) > 23 else t_
    if rs.get("state") == "pregnant" and rs.get("dpreg") is not None:
        k, lab_, col = preg_phase(int(rs["dpreg"]))
        return col, f"🤰 day {int(rs['dpreg'])}"
    if rs.get("state") == "open":
        return CATS["blue"][2], "🔓 open"
    return "#9a9a9a", "—"


def cows_panel():
    """🐄 One profile per cow: what the cameras and barn saw, her pregnancy, her history."""
    sel = st.session_state.get("cow_sel")
    if sel:
        return cow_detail(sel)
    st.markdown("### 🐄 Cows")
    cows_ = [c for c in ALL_COWS if c not in CFG["muted"]]
    st.button("📟 Parlor / sort-gate screen", key="parlor_go", use_container_width=True,
              help="Big-print card for each cow as she walks in (demo: steps through the herd)",
              on_click=lambda: st.session_state.update(cow_sel=cows_[0], station=True))
    # each cow tile IS the button: an invisible button is stretched over the whole tile
    st.markdown(f"""<style>
div.element-container:has(.cowrow) + div[data-testid="stHorizontalBlock"] > div[data-testid="column"]{{
  position:relative}}
div.element-container:has(.cowrow) + div[data-testid="stHorizontalBlock"] > div[data-testid="column"] .stButton{{
  position:absolute;inset:0;z-index:3;margin:0}}
div.element-container:has(.cowrow) + div[data-testid="stHorizontalBlock"] > div[data-testid="column"] .stButton button{{
  width:100%;height:100%;opacity:0;cursor:pointer}}
div.element-container:has(.cowrow) + div[data-testid="stHorizontalBlock"] > div[data-testid="column"]:hover .cowcard{{
  border-color:{T['accent']}}}
.cowcard{{background:{T['card']};border:1px solid {T['line']};border-radius:14px;padding:8px 2px 6px;
  text-align:center;transition:border-color .15s}}
</style>""", unsafe_allow_html=True)
    for i in range(0, len(cows_), 4):
        st.markdown("<span class='cowrow'></span>", unsafe_allow_html=True)
        for col, c in zip(st.columns(4), cows_[i:i + 4]):
            rs = repro_status(c, day)
            ring, lab_ = _cow_state(c, rs)
            pts, _, pcol, _ = health_points(c, cow_vitals(c))
            col.markdown(f"<div class='cowcard'>{avatar(c, ring, 48)}"
                         f"<div style='font-weight:700;font-size:.82rem;margin-top:3px'>Cow {c[1:]}</div>"
                         f"<div class='label' style='font-size:.68rem;margin:0;white-space:nowrap;"
                         f"overflow:hidden;text-overflow:ellipsis'>{lab_}</div>"
                         f"<div style='font-size:.76rem;font-weight:800;color:{pcol}'>♥ {pts}</div>"
                         f"</div>", unsafe_allow_html=True)
            col.button(f"Open Cow {c[1:]}", key=f"cowtile{c}", use_container_width=True,
                       on_click=lambda c=c: st.session_state.update(cow_sel=c))
    tip("Ring colour: 🔴/🟠/🟡 = a health check now; otherwise her stage of pregnancy (green, "
        "blue, purple thirds; amber dry-off; orange close-up) or blue = open. ♥ = health points "
        "out of 100. Tap a cow for her full profile.")


KIND_LAB = {"bred": "💉 Bred", "preg": "🤰 Pregnancy check: pregnant", "open": "🔓 Check: open",
            "abort": "⚠️ Pregnancy lost", "fresh": "🐮 Calved", "heat": "💕 Heat seen"}


def cow_vitals(c):
    """Today (up to the selected hour) vs her own usual, from every source the farm has."""
    me = HC[(HC.cow == c) & (HC.date == day) & (HC.hour <= hour)]
    v = {}

    def avg(col):
        x = me[col].dropna() if col in me else pd.Series(dtype=float)
        return float(x.mean()) if len(x) else np.nan
    for col in ["body_C", "lying_pct", "feeding_pct", "water_pct"]:
        v[col], v[col + "_n"] = avg(col), avg(col + "_normal")
    v["body_max"] = (float(me.body_C.max()) if "body_C" in me and me.body_C.notna().any()
                     else np.nan)
    m = cow_milk()
    mm = m[(m.cow == c) & (m.date <= day)].sort_values("date")
    t = mm[mm.date == day]
    v["milk"] = float(t.milk_kg.iloc[0]) if len(t) else np.nan
    v["milk_n"] = float(t.milk_normal.iloc[0]) if len(t) and pd.notna(t.milk_normal.iloc[0]) \
        else np.nan
    v["milk7"] = mm.milk_kg.tail(7).tolist()
    v["walk"] = walk_status(c, day)
    v["lame"] = bool(LAME is not None and len(LAME)
                     and ((LAME.cow == c) & (LAME.date == day)).any())
    return v


def health_points(c, v):
    """0-100, starting at 100; every point taken off is listed (nothing hidden)."""
    pts, why = 100, []

    def off(n, t):
        nonlocal pts
        pts -= n
        why.append(f"−{n} {t}")
    r_ = CI[(CI.cow == c) & ~CI.title.str.startswith(("💕", "💉", "🤰", "🩺", "🔁", "❓", "📝"))
           & (CI.cat != "blue")]                   # breeding is not ill health
    for k, n in [("red", 40), ("orange", 25), ("yellow", 10)]:
        if (r_.cat == k).any():
            off(n, r_[r_.cat == k].title.iloc[0])
            break
    if pd.notna(v["body_max"]) and v["body_max"] >= float(CFG["severe_c"]):
        off(15, f"body temperature reached {v['body_max']:.1f} °C")
    elif pd.notna(v["body_C"]) and v["body_C"] >= float(CFG["cbt_thr"]):
        off(8, f"body temperature {v['body_C']:.1f} °C")
    if pd.notna(v["milk"]) and pd.notna(v["milk_n"]) and v["milk_n"] > 0:
        r = v["milk"] / v["milk_n"]
        if r < 0.85:
            off(15, f"milk {r - 1:+.0%}")
        elif r < 0.90:
            off(8, f"milk {r - 1:+.0%}")
    if pd.notna(v["lying_pct"]) and pd.notna(v["lying_pct_n"]) \
            and v["lying_pct"] < v["lying_pct_n"] - 15:
        off(8, "resting less than usual")
    if pd.notna(v["feeding_pct"]) and pd.notna(v["feeding_pct_n"]) and v["feeding_pct_n"] > 0 \
            and v["feeding_pct"] < 0.7 * v["feeding_pct_n"]:
        off(8, "eating less than usual")
    if v["lame"]:
        off(15, "possible lameness")
    elif v["walk"][0] == "low":
        off(10, "walking much less")
    pts = max(0, pts)
    lab_ = "Good" if pts >= 85 else "Fair" if pts >= 70 else "Needs a look"
    col = "#3fa45b" if pts >= 85 else CATS["orange"][2] if pts >= 70 else CATS["red"][2]
    return pts, lab_, col, why


def cow_mood(v):
    """A plain-words estimate from lying, eating, walking and temperature vs HER usual."""
    hot = pd.notna(v["body_C"]) and v["body_C"] >= float(CFG["cbt_thr"])
    dl = v["lying_pct"] - v["lying_pct_n"]
    dfe = v["feeding_pct"] - v["feeding_pct_n"]
    if hot:
        return "🥵 Heat-stressed", "body temperature above her heat line"
    if v["walk"][0] == "high" or (pd.notna(dl) and dl < -15):
        return "😣 Restless", "lying less / walking more than her usual"
    if pd.notna(dfe) and dfe < -8 and pd.notna(dl) and dl > 10:
        return "😴 Dull", "lying more and eating less than her usual"
    if all(pd.isna(x) for x in (dl, dfe)) and v["walk"][0] is None:
        return "", "no camera or leg-tag data for her today, so no mood estimate"
    return "😌 Calm", "lying, eating and walking close to her usual"


def _spark(vals):
    vals = [x for x in vals if pd.notna(x)]
    if len(vals) < 2:
        return ""
    lo, hi = min(vals), max(vals)
    bars = "▁▂▃▄▅▆▇█"
    return "".join(bars[int((x - lo) / (hi - lo + 1e-9) * 7)] for x in vals)


def estrous_txt(c, rs, v):
    if rs.get("state") == "pregnant":
        return "Not cycling - pregnant"
    if v["walk"][0] == "high":
        return "💕 Possible heat now - " + v["walk"][1][2:]
    ev = plan_ahead(day)
    e = ev[(ev.cow == c) & ev.kind.isin(["heat", "return", "ready", "synch"])]
    if len(e):
        r = e.iloc[0]
        return f"{PLAN_KINDS[r.kind][0]} {PLAN_KINDS[r.kind][1]} · {r.date:%a %d %b}"
    return rs.get("txt", "—")


def key_moments(c):
    out = []
    a_ = LA_shown[(LA_shown.cow == c) & (LA_shown.date == day) & (LA_shown.hour <= hour)]
    for r in a_.sort_values("hour").itertuples():
        ic = {"CHECK": "🔔", "WATCH": "👀", "RESOLVED": "✅"}.get(r.level)
        if ic:
            what = WHAT.get(r.code, r.code)
            out.append((int(r.hour), f"{ic} {what}" + ("" if r.level == "RESOLVED" else
                                                       f" · {r.reason}") +
                        (" - back to normal" if r.level == "RESOLVED" else "")))
    return out


def _say(text, key):
    """🔊 Read aloud only what needs doing with her (browser speech; nothing is sent)."""
    import json as _j
    import streamlit.components.v1 as components
    components.html(
        "<button id='b' style='font:600 14px system-ui;padding:8px 14px;border-radius:10px;"
        "border:1px solid #bbb;background:#fff;cursor:pointer'>🔊 What to do with her</button>"
        f"<script>var t={_j.dumps(text)};document.getElementById('b').onclick=function(){{"
        "try{speechSynthesis.cancel();var u=new SpeechSynthesisUtterance(t);u.rate=1;"
        "speechSynthesis.speak(u);}catch(e){}};</script>", height=48)


LEVEL = {"ok": ("🟢", "#3fa45b"), "early": ("🟡", "#e0a020"), "act": ("🔴", "#d64545"),
         "na": ("⚪", "#9a9a9a")}


def prevention_checks(c, v, rs, est):
    """🛡️ One line per condition: is there an EARLY sign, and the small job that prevents it
    becoming a sick cow. (icon, condition, level, what we see, what to do)."""
    out = []
    dl = v["lying_pct"] - v["lying_pct_n"]
    rf = v["feeding_pct"] / v["feeding_pct_n"] if pd.notna(v["feeding_pct"]) and \
        pd.notna(v["feeding_pct_n"]) and v["feeding_pct_n"] > 0 else np.nan
    # 🦶 lameness
    if v["lame"]:
        out.append(("🦶", "Lameness", "act", "lying more / walking less for days",
                    "hoof trimmer: book · foot bath at this exit"))
    elif v["walk"][0] == "low" or (pd.notna(dl) and dl < -15):
        out.append(("🦶", "Lameness", "early", "resting less than her usual" if pd.notna(dl) and
                    dl < -15 else "walking less than her usual", "check her feet now, while she stands"))
    elif pd.notna(dl) or v["walk"][0]:
        out.append(("🦶", "Lameness", "ok", "resting and walking normally", ""))
    else:
        out.append(("🦶", "Lameness", "na", "no leg-tag or camera data today", ""))
    # 💕 estrous
    if v["walk"][0] == "high" and rs.get("state") != "pregnant":
        out.append(("💕", "Heat (estrous)", "act", "walking much more than usual",
                    "breed ~12 h after first signs · gate sorts her"))
    elif rs.get("state") == "pregnant":
        out.append(("💕", "Heat (estrous)", "ok", "pregnant - not cycling", ""))
    else:
        out.append(("💕", "Heat (estrous)", "early" if "synch" in est.lower() or "heat" in est.lower()
                    else "ok", est.split(" ", 1)[-1], "gate sorts her for the vet / AI technician"
                    if "synch" in est.lower() or "heat" in est.lower() else ""))
    # 🧪 udder / mastitis (no conductivity or cell-count sensor in this data)
    r = v["milk"] / v["milk_n"] if pd.notna(v["milk"]) and pd.notna(v["milk_n"]) and \
        v["milk_n"] > 0 else np.nan
    hot = pd.notna(v["body_C"]) and v["body_C"] >= float(CFG["cbt_thr"])
    if pd.notna(r) and r < 0.90 and hot:
        out.append(("🧪", "Udder (mastitis)", "act", f"milk {r - 1:+.0%} and running a temperature",
                    "strip-test this milking · call the vet if clots"))
    elif pd.notna(r) and r < 0.85:
        out.append(("🧪", "Udder (mastitis)", "early", f"milk {r - 1:+.0%} vs her usual",
                    "strip-test this milking"))
    elif pd.notna(r):
        out.append(("🧪", "Udder (mastitis)", "ok", "milk normal", ""))
    else:
        out.append(("🧪", "Udder (mastitis)", "na", "no milk record today", ""))
    # 🥵 heat stress
    if pd.notna(v["body_max"]) and v["body_max"] >= float(CFG["severe_c"]):
        out.append(("🥵", "Heat stress", "act", f"reached {v['body_max']:.1f} °C",
                    "extra soak (barn does it) · shade + water"))
    elif pd.notna(v["body_max"]) and v["body_max"] >= float(CFG["cbt_thr"]):
        out.append(("🥵", "Heat stress", "early", f"above the heat line today (max "
                    f"{v['body_max']:.1f} °C)", "extra cooling - the barn does it"))
    elif pd.notna(v["body_C"]):
        out.append(("🥵", "Heat stress", "ok", f"{v['body_C']:.1f} °C", ""))
    # 🌾 eating
    if pd.notna(rf) and rf < 0.7:
        out.append(("🌾", "Eating", "early", f"eating {rf - 1:+.0%} vs her usual",
                    "check feed access; a call if it lasts or with a temperature"))
    elif pd.notna(rf):
        out.append(("🌾", "Eating", "ok", "eating normally", ""))
    # 🤰 calving
    if rs.get("state") == "pregnant" and rs.get("dpreg") is not None:
        k, lab_, _ = preg_phase(int(rs["dpreg"]))
        lv = {"dry": "early", "close": "act", "over": "act"}.get(k, "ok")
        out.append(("🤰", "Calving", lv, f"day {int(rs['dpreg'])} · {lab_}",
                    {"dry": "dry her off / keep dry", "close": "close-up pen · calving watch",
                     "over": "ask the vet"}.get(k, "")))
    return out


def prevention_html(chk):
    rows = "".join(
        f"<div style='display:grid;grid-template-columns:22px 1fr;gap:6px;padding:4px 0;"
        f"border-bottom:1px solid {T['line']}'><span>{LEVEL[lv][0]}</span><div><b>{ic} {name}</b>"
        f" <span class='label' style='display:inline'>· {what}</span>"
        + (f"<br><span style='color:{LEVEL[lv][1]};font-weight:700'>➡️ {todo}</span>" if todo else "")
        + "</div></div>" for ic, name, lv, what, todo in chk)
    return (f"<div class='card' style='padding:8px 12px;margin:6px 0'><b>🛡️ Prevention checks</b>"
            f"<span class='label' style='display:inline'> · 🟢 fine · 🟡 early sign · 🔴 act now"
            f"</span>{rows}</div>")


def cow_scores(c, v, rs, pts, mood, est):
    """0-100 per attribute (None = no data): the radar on her card. Simple, stated rules."""
    m = cow_milk()
    today = m[(m.date == day) & ~m.cow.isin(CFG["muted"])].set_index("cow").milk_kg
    mlk = (100 * (today < today.get(c, np.nan)).sum() / max(len(today) - 1, 1)
           if c in today.index and pd.notna(today.get(c)) else None)
    st_ = rs.get("state")
    frt = {"pregnant": 90, "bred": 70}.get(st_)
    if frt is None:
        e = est.lower()
        frt = (10 if "do not breed" in rs.get("txt", "").lower() else 60 if "heat" in e or
               "ready" in e else 45 if "lost" in rs.get("txt", "").lower() or "abort" in
               rs.get("txt", "").lower() else 40 if st_ == "open" else 30)
    rf = (v["feeding_pct"] / v["feeding_pct_n"] if pd.notna(v["feeding_pct"]) and
          pd.notna(v["feeding_pct_n"]) and v["feeding_pct_n"] > 0 else np.nan)
    rl = (v["lying_pct"] / v["lying_pct_n"] if pd.notna(v["lying_pct"]) and
          pd.notna(v["lying_pct_n"]) and v["lying_pct_n"] > 0 else np.nan)
    htl = None
    try:
        r = pd.read_csv(RES / "06_hsi_ranking.csv").set_index("cow")
        if c in r.index:
            htl = 100 * (int(r.loc[c, "rank"]) - 1) / max(len(r) - 1, 1)  # rank 1 = most sensitive
    except Exception:
        pass
    return {"MLK": mlk, "HLT": float(pts), "FRT": float(frt),
            "RST": None if pd.isna(rl) else 100 * min(rl, 1.0),
            "FED": None if pd.isna(rf) else 100 * min(rf, 1.0), "HTL": htl}


def _radar_svg(sc):
    """Hexagon radar like a player card."""
    import math
    keys = ["MLK", "HLT", "FRT", "RST", "FED", "HTL"]
    R, cx, cy = 62, 80, 78
    pt = lambda i, r: (cx + r * math.sin(2 * math.pi * i / 6), cy - r * math.cos(2 * math.pi * i / 6))
    grid = "".join(f"<polygon points='{' '.join(f'{x:.1f},{y:.1f}' for x, y in (pt(i, R * f) for i in range(6)))}'"
                   f" fill='none' stroke='{T['line']}' stroke-width='1'/>" for f in (1, .66, .33))
    spokes = "".join(f"<line x1='{cx}' y1='{cy}' x2='{pt(i, R)[0]:.1f}' y2='{pt(i, R)[1]:.1f}' "
                     f"stroke='{T['line']}'/>" for i in range(6))
    vals = [(sc[k] or 0) / 100 for k in keys]
    shape = " ".join(f"{pt(i, R * max(vv, .04))[0]:.1f},{pt(i, R * max(vv, .04))[1]:.1f}"
                     for i, vv in enumerate(vals))
    labs = "".join(f"<text x='{pt(i, R + 13)[0]:.1f}' y='{pt(i, R + 13)[1] + 4:.1f}' "
                   f"text-anchor='middle' font-size='10' fill='{T['mute'] if sc[k] is None else T['ink']}'>"
                   f"{k}</text>" for i, k in enumerate(keys))
    return (f"<svg viewBox='0 0 160 160' style='width:150px;max-width:100%'>{grid}{spokes}"
            f"<polygon points='{shape}' fill='{T['accent']}' fill-opacity='.35' stroke='{T['accent']}' "
            f"stroke-width='2'/>{labs}</svg>")


def player_card_html(c, v, rs, pts, pcol, mood, chk, est, ring):
    """Her profile as a player card: number, photo, radar, attributes, stats, badges."""
    sc = cow_scores(c, v, rs, pts, mood, est)
    G, A, Rr = "#3fa45b", "#d29a1a", CATS["red"][2]
    col = lambda x, good, ok: T["mute"] if x is None or (isinstance(x, float) and pd.isna(x)) \
        else (G if x >= good else A if x >= ok else Rr)

    def row(name, val, color=None):
        return (f"<div style='display:flex;justify-content:space-between;gap:8px;padding:2px 6px;"
                f"border-radius:6px'><span>{name}</span><span style='color:{color or T['ink']};"
                f"font-variant-numeric:tabular-nums'>{val}</span></div>")

    def group(title, rows):
        return (f"<div style='margin:0 0 8px'><div style='font-size:.78rem;color:{T['mute']};"
                f"letter-spacing:.06em;margin-bottom:2px'>{title}</div>"
                + "".join(f"<div style='background:{T['chip'] if i % 2 == 0 else 'transparent'};"
                          f"border-radius:6px'>{r}</div>" for i, r in enumerate(rows)) + "</div>")
    m = cow_milk()
    today = m[(m.date == day) & ~m.cow.isin(CFG["muted"])].sort_values("milk_kg", ascending=False)
    rank = (list(today.cow).index(c) + 1) if c in set(today.cow) else None
    dim = today.set_index("cow").DIM.get(c) if "DIM" in today else None
    r_ = v["milk"] / v["milk_n"] if pd.notna(v["milk"]) and pd.notna(v["milk_n"]) and v["milk_n"] else np.nan
    pct = lambda a, b: "—" if pd.isna(a) or pd.isna(b) or not b else f"{100 * a / b:.0f}%"
    lv = {name: lvl for _, name, lvl, _, _ in chk}
    LC = {"ok": G, "early": A, "act": Rr, "na": T["mute"]}
    health = [row("Health points", f"{pts}", pcol),
              row("Body temp", f"{v['body_C']:.1f} °C" if pd.notna(v["body_C"]) else "—",
                  LC.get(lv.get("Heat stress", "na"))),
              row("Udder (milk vs usual)", pct(v["milk"], v["milk_n"]),
                  LC.get(lv.get("Udder (mastitis)", "na"))),
              row("Feet", {"ok": "sound", "early": "early sign", "act": "lame", "na": "—"}
                  .get(lv.get("Lameness", "na")), LC.get(lv.get("Lameness", "na")))]
    prod = [row("Milk today", f"{v['milk']:.0f} kg" if pd.notna(v["milk"]) else "—",
                col(r_ * 100 if pd.notna(r_) else None, 95, 85)),
            row("Her usual", f"{v['milk_n']:.0f} kg" if pd.notna(v["milk_n"]) else "—"),
            row("Herd rank", f"#{rank} of {len(today)}" if rank else "—"),
            row("Days in milk", f"{int(dim)}" if dim is not None and pd.notna(dim) else "—")]
    st_ = rs.get("state", "—")
    fert = [row("Status", {"pregnant": "🤰 pregnant", "bred": "💉 bred", "open": "🔓 open"}
                .get(st_, "❓ unknown")),
            row("Day pregnant", f"{int(rs['dpreg'])}" if rs.get("dpreg") is not None else "—"),
            row("Next", est.split(" ", 1)[-1][:34]),
            row("Lactation", f"{lactation_no(c, day)}")]
    beh = [row("Resting", pct(v["lying_pct"], v["lying_pct_n"]),
               col(100 * v["lying_pct"] / v["lying_pct_n"] if pd.notna(v["lying_pct"]) and
                   pd.notna(v["lying_pct_n"]) and v["lying_pct_n"] else None, 85, 70)),
           row("Eating", pct(v["feeding_pct"], v["feeding_pct_n"]),
               col(100 * v["feeding_pct"] / v["feeding_pct_n"] if pd.notna(v["feeding_pct"]) and
                   pd.notna(v["feeding_pct_n"]) and v["feeding_pct_n"] else None, 85, 70)),
           row("Drinking", pct(v["water_pct"], v["water_pct_n"])),
           row("Walking", {"high": "more", "low": "less", "ok": "normal"}.get(v["walk"][0], "—"),
               {"low": A, "high": A, "ok": G}.get(v["walk"][0]))]
    # badges, like skill cards
    bad = []
    if sc["MLK"] is not None and sc["MLK"] >= 75:
        bad.append(("🥛", "Top milker"))
    if sc["HTL"] is not None:
        bad.append(("🔥", "Heat-sensitive") if sc["HTL"] <= 25 else ("🧊", "Heat-tolerant")
                   if sc["HTL"] >= 75 else ("🌤️", "Copes with heat"))
    if st_ == "pregnant":
        bad.append(("🤰", "In calf"))
    elif "heat" in est.lower() or "synch" in est.lower():
        bad.append(("💕", "Breeding due"))
    if mood.startswith("😌"):
        bad.append(("😌", "Calm"))
    if lv.get("Lameness") == "ok":
        bad.append(("🦶", "Sound feet"))
    if any(x in ("early", "act") for x in lv.values()):
        bad.append(("⚠️", "Early sign"))
    badges = "".join(f"<div style='background:#1f2a22;color:#fff;border-radius:10px;padding:6px 4px;"
                     f"text-align:center;min-width:0'><div style='font-size:1.4rem'>{e}</div>"
                     f"<div style='font-size:.62rem;color:#e6c36a'>S{i + 1:02d}</div>"
                     f"<div style='font-size:.68rem'>{t}</div></div>" for i, (e, t) in enumerate(bad[:6]))
    attrs = "".join(f"<div style='display:flex;justify-content:space-between'><span class='label' "
                    f"style='margin:0'>{k}</span><span>{val}</span></div>" for k, val in [
                        ("Health", f"♥ {pts}"), ("Mood", mood or "—"),
                        ("Status", {"pregnant": "pregnant", "open": "open", "bred": "bred"}.get(st_, "—")),
                        ("Heat rank", f"#{int(round(1 + sc['HTL'] / 100 * 9))} of 10" if sc["HTL"] is not None else "—")])
    return (
        f"<div style='background:{T['card']};border:1px solid {T['line']};border-radius:18px;padding:12px'>"
        f"<div style='display:flex;align-items:center;gap:10px'>"
        f"<span style='font-family:\"Fraunces\",Georgia,serif;font-size:3.2rem;line-height:.9;"
        f"color:{T['mute']}'>{c[1:]}</span><div style='min-width:0'><div style='font-size:1.15rem'>"
        f"Cow {c[1:]}</div><div class='label' style='margin:0'>lactation {lactation_no(c, day)}"
        f"{f' · day {int(dim)} in milk' if dim is not None and pd.notna(dim) else ''}</div></div>"
        f"<div style='margin-left:auto'>{avatar(c, ring, 58)}</div></div>"
        f"<div style='display:grid;grid-template-columns:1fr 150px;gap:8px;align-items:center;margin-top:6px'>"
        f"<div style='font-size:.8rem;display:grid;gap:3px'>{attrs}</div>{_radar_svg(sc)}</div>"
        f"<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:4px 14px;"
        f"font-size:.82rem;margin-top:8px'>"
        f"<div>{group('🩺 HEALTH', health)}{group('💕 FERTILITY', fert)}</div>"
        f"<div>{group('🥛 PRODUCTION', prod)}{group('🐄 BEHAVIOUR', beh)}</div></div>"
        + (f"<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(64px,1fr));gap:6px;"
           f"margin-top:4px'>{badges}</div>" if badges else "") + "</div>")


def day_heatmap_html(c):
    """Her day as a heatmap: hours across, behaviours down (share of each hour), temperature vs
    her own normal. Darker = more."""
    me = HC[(HC.cow == c) & (HC.date == day)].set_index("hour")
    if me.empty:
        return ""
    rows = [("🛏️", "lying", "lying_pct", "#3fa45b"), ("🌾", "eating", "feeding_pct", "#2a78d6"),
            ("💧", "drinking", "water_pct", "#00a0b4")]
    def cellc(colr, a):
        return f"background:{colr};opacity:{.08 + .92 * a:.2f}"
    out = []
    for ic, name, col_, colr in rows:
        if col_ not in me or me[col_].isna().all():
            continue
        cells = "".join(
            f"<i title='{h:02d}:00 · {name} {me.at[h, col_]:.0f}%' style='{cellc(colr, min(1, me.at[h, col_] / 100))}'></i>"
            if h in me.index and pd.notna(me.at[h, col_]) else "<i style='background:transparent'></i>"
            for h in range(24))
        out.append(f"<span>{ic}</span><div class='hm'>{cells}</div>")
    if "body_C" in me and me.body_C.notna().any():
        cells = ""
        for h in range(24):
            if h in me.index and pd.notna(me.at[h, "body_C"]):
                d = me.at[h, "body_C"] - (me.at[h, "body_C_normal"] if pd.notna(me.at[h, "body_C_normal"]) else me.body_C.mean())
                colr = "#d64545" if d > 0 else "#2a78d6"
                cells += f"<i title='{h:02d}:00 · {me.at[h, 'body_C']:.1f} °C ({d:+.1f})' style='{cellc(colr, min(1, abs(d) / 0.8))}'></i>"
            else:
                cells += "<i style='background:transparent'></i>"
        out.append(f"<span>🌡️</span><div class='hm'>{cells}</div>")
    if not out:
        return ""
    ticks = "".join(f"<b>{h if h % 6 == 0 else ''}</b>" for h in range(24))
    return (f"<style>.hmw{{display:grid;grid-template-columns:22px 1fr;gap:3px 6px;align-items:center;"
            f"font-size:.8rem}}.hm{{display:grid;grid-template-columns:repeat(24,1fr);gap:2px}}"
            f".hm i{{display:block;height:16px;border-radius:3px}}.hm b{{font-size:.6rem;color:{T['mute']};"
            f"font-weight:400}}</style><div class='card' style='padding:8px 12px;margin:6px 0'>"
            f"<div class='label' style='margin:0 0 4px;letter-spacing:.06em'>🗓️ HER DAY · "
            f"{pd.Timestamp(day):%a %d %b}</div><div class='hmw'>" + "".join(out)
            + f"<span></span><div class='hm'>{ticks}</div></div><div class='label' style='margin:4px 0 0;"
            f"font-size:.7rem'>darker = more of the hour · 🌡️ red warmer / blue cooler than her "
            f"normal</div></div>")


def cow_detail(c):
    st.button("← Back to all cows", key="cow_back", on_click=nav_back)
    rs = repro_status(c, day)
    ring, lab_ = _cow_state(c, rs)
    v = cow_vitals(c)
    pts, plab, pcol, why = health_points(c, v)
    mood, mwhy = cow_mood(v)
    est = estrous_txt(c, rs, v)
    km = key_moments(c)
    gate_jobs = [f"{ic} {t}" for _, ic, t in gate_queue() if f"Cow {c[1:]}" in t]
    chk = prevention_checks(c, v, rs, est)
    acts = [f"{r.title}: {r.action}" for r in CI[CI.cow == c].itertuples()]
    # ---- her card, like a player card
    st.markdown(player_card_html(c, v, rs, pts, pcol, mood, chk, est, ring), unsafe_allow_html=True)
    st.markdown(day_heatmap_html(c), unsafe_allow_html=True)
    tip("Health points start at 100; " + ("; ".join(why) if why else "nothing taken off today")
        + f". Mood: {mwhy}. Radar (0-100): MLK = her place in today's herd milk, HLT = health "
        "points, FRT = fertility status (pregnant 90, bred 70, heat due 60, open 40), RST / FED = "
        "resting / eating vs her own usual, HTL = heat tolerance from the heat-sensitivity ranking "
        "(rank 1 = most sensitive). Grey = no data. Green / amber / red = fine / watch / act.")
    # ---- spoken / station summary
    temp_s = (f"temperature {v['body_C']:.1f} degrees" if pd.notna(v["body_C"]) else "")
    milk_s = (f"milk {v['milk']:.0f} kilos" + (f", usual {v['milk_n']:.0f}"
                                                  if pd.notna(v["milk_n"]) else "")
              if pd.notna(v["milk"]) else "")
    import re as _re

    def _plain(x):                                    # speakable: no emoji / symbols
        return _re.sub(r"[^\w\s,.;:'()%+\-/°]", "", x).replace("°C", " degrees").strip(" ·:")
    todo_say = [_plain(r.action) for r in CI[CI.cow == c].itertuples()] + \
        [_plain(t.split(" ", 1)[-1]) for t in gate_jobs]
    todo_say += [_plain(t) for _, _, lv, _, t in chk
                 if lv in ("early", "act") and t and "barn does it" not in t]
    todo_say = [x for x in dict.fromkeys(todo_say) if x]
    said = (f"Cow {int(c[1:])}. " + ("To do: " + ". ".join(todo_say) + "." if todo_say
                                     else "Nothing to do. Let her through."))
    c1, c2 = st.columns([1, 1])
    with c1:
        _say(said, f"say{c}")
    station = c2.toggle("📟 Parlor / gate card", key="station",
                        help="Big-print card for a screen at the milking parlor or sort gate")
    if station:
        todo = acts + gate_jobs + [f"{ic} {t}" for ic, _, lv, _, t in chk
                                   if lv in ("early", "act") and t and "barn does it" not in t]
        st.markdown(
            f"<div class='card' style='padding:18px 20px;border:3px solid {pcol}'>"
            f"<div style='display:flex;justify-content:space-between;align-items:center'>"
            f"<span style='font-size:2.6rem;font-weight:900'>COW {c[1:]}</span>"
            f"<span style='font-size:2.2rem;font-weight:900;color:{pcol}'>{pts}</span></div>"
            f"<div style='font-size:1.2rem;margin:4px 0'>{(mood + ' · ') if mood else ''}{lab_}</div>"
            f"<div style='font-size:1.05rem'>🌡️ {('%.1f °C' % v['body_C']) if pd.notna(v['body_C']) else '—'}"
            f" · 🥛 {('%.0f kg' % v['milk']) if pd.notna(v['milk']) else '—'} · {est}</div>"
            f"<div style='font-size:1.25rem;font-weight:800;margin-top:10px'>"
            f"{'➡️ ' + '<br>➡️ '.join(todo) if todo else '✅ Nothing to do - let her through'}"
            f"</div></div>", unsafe_allow_html=True)
        st.markdown(prevention_html(chk), unsafe_allow_html=True)
        order = [x for x in ALL_COWS if x not in CFG["muted"]]
        nxt = order[(order.index(c) + 1) % len(order)] if c in order else order[0]
        st.button(f"✅ Done · next cow (Cow {nxt[1:]}) ▶", key="parlor_next", type="primary",
                  use_container_width=True,
                  on_click=lambda: st.session_state.update(cow_sel=nxt, station=True))
        tip("In a real install the camera or RFID reader at the door says which cow is "
            "walking in, and her card pops up by itself. Here, ▶ steps through the herd.")
        return
    # ---- now
    r_ = CI[CI.cow == c]
    for r in r_.itertuples():
        st.markdown(f"<div class='alert' style='border-left-color:{CATS[r.cat][2]};"
                    f"margin:4px 0'><b>{r.title}</b><br><span class='label'>{r.reason} → "
                    f"{r.action}</span></div>", unsafe_allow_html=True)
    if not len(r_):
        st.markdown("✅ Nothing to do for her right now.")
    st.markdown(prevention_html(chk), unsafe_allow_html=True)
    tip("Prevention, not treatment: each line looks for the EARLY sign (resting or eating less, "
        "a milk dip, running warm) and gives the small job that stops it becoming a sick cow. "
        "Mastitis: this farm has no milk-conductivity or cell-count sensor, so a milk dip is the "
        "only early hint - connect the parlor's conductivity readings in ⚙️ Settings for earlier "
        "warning.")
    # ---- key moments today
    st.markdown(f"**⏱ Key moments today** · until {hour:02d}:00")
    km_all = km + ([(7, f"🥛 Milked {v['milk']:.0f} kg" + (f" (usual {v['milk_n']:.0f})"
                                                           if pd.notna(v["milk_n"]) else ""))]
                   if pd.notna(v["milk"]) and hour >= 7 else [])
    for h_, t in sorted(km_all):
        st.markdown(f"<span class='label'>{h_:02d}:00</span> · {t}", unsafe_allow_html=True)
    if not km_all:
        st.markdown("<span class='label'>Nothing happened - a quiet day.</span>",
                    unsafe_allow_html=True)
    if gate_jobs:
        st.markdown("**🎯 At the gate & parlor**<br>" + "<br>".join(gate_jobs),
                    unsafe_allow_html=True)
    # ---- breeding & pregnancy
    st.markdown(f"**💕 Breeding** · {rs.get('txt', '—')}")
    if rs.get("state") == "pregnant" and rs.get("dpreg") is not None:
        pregnancy_board([c], title=False, legend=False)
    rec = REPRO[(REPRO.cow == c) & (REPRO.dt <= pd.Timestamp(day) + pd.Timedelta(days=1))]
    with st.expander(f"📋 Breeding records ({len(rec)})"):
        for r in rec.sort_values("dt", ascending=False).head(10).itertuples():
            st.markdown(f"<span class='label'>{r.dt:%d %b %Y}</span> · "
                        f"{KIND_LAB.get(r.kind, r.kind)} <span class='label'>· "
                        f"{str(r.Description)[:60]}</span>", unsafe_allow_html=True)
    # ---- history
    d0 = pd.Timestamp(day)
    h7 = LA_shown[(LA_shown.cow == c) & (LA_shown.level == "CHECK")].copy()
    h7 = h7[(pd.to_datetime(h7.date) <= d0) & (pd.to_datetime(h7.date) > d0 - pd.Timedelta(days=7))]
    h7 = h7.drop_duplicates("ep_id")
    with st.expander(f"🗓️ Last 7 days · {len(h7)} alert{'' if len(h7) == 1 else 's'}"):
        for r in h7.itertuples():
            st.markdown(f"<span class='label'>{pd.Timestamp(r.date):%a %d} {int(r.hour):02d}:00"
                        f"</span> · {WHAT.get(r.code, r.code)} · {r.reason}",
                        unsafe_allow_html=True)
    with st.expander("ℹ️ About her"):
        st.markdown("<br>".join(cow_profile(c)), unsafe_allow_html=True)
    seen = [lab for k, lab in [("camera", "📷 cameras"), ("barn", "🌡️ barn sensors"),
                               ("milk", "🥛 parlor"), ("health", "📋 herd records"),
                               ("bolus", "💊 bolus"), ("collar", "🦒 collar"),
                               ("ankle", "🦶 leg tag"), ("uwb", "📍 location tag")] if has(k)]
    tip("Seen by: " + ", ".join(seen))
    st.button("📡 All her readings", key="cow_sens", use_container_width=True,
              on_click=lambda: st.session_state.update(cow=c, page="📡 Sensors"))


PTABS = ["🏠\nHome", "📋\nPlan", "🐄\nCows", "📞\nCall"]
EXTRA_TABS = ["🏘️\nRooms", "👷\nTeam", "ℹ️\nAbout", "🛡️\nInsurance"]          # the bottom bar
ALL_PTABS = PTABS + EXTRA_TABS + [t_ for t_, need in [("⚡\nDo it", None), ("🌡️\nBarn", None),
                                         ("💕\nBreed", "health"), ("💲\nMarket", "milk"),
                                         ("📹\nCam", "camera"), ("🩺\nVet view", None)]
                     if need is None or has(need)]
st.session_state.setdefault("ptab", PTABS[0])
if st.session_state.ptab not in ALL_PTABS:
    st.session_state.ptab = PTABS[0]
PTAB = st.session_state.ptab.split("\n")[1]
ASK_OPEN = st.session_state.get("ask_open", False)
SHOW_LEFT = PTAB == "Barn" and not ASK_OPEN
panel = {"Home": "🏠 Home", "Cows": "🐄 Cows", "Plan": "📋 Plan", "Do it": "✅ To-do",
         "Barn": None, "Breed": "💕 Breeding", "Call": "📞 Contacts", "Market": "💲 Market",
         "Cam": "📹 Camera", "Vet view": "🩺 Vet view", "Rooms": "🏘️ Rooms", "Team": "👷 Team",
         "About": "ℹ️ About", "Insurance": "🛡️ Insurance"}[PTAB]
if ASK_OPEN:
    panel = "💬 Ask"
left, right = st.container(), st.container()
n_todo = sum(1 for it in action_items() if it["buttons"] and act_done(it["key"]) is None)
n_need = sum(1 for it in action_items() if it["buttons"] and it["urg"] in ("red", "orange")
             and act_done(it["key"]) is None)
st.markdown("<span id='ptabs'></span>", unsafe_allow_html=True)   # bottom tab bar (CSS above)
for tc, name in zip(st.columns(len(PTABS)), PTABS):
    lab_ = (name.split("\n")[0] if not TL or name == "📞\nCall" else name) + (
        f" ({n_need})" if name.endswith("Home") and n_need else "")
    tc.button(lab_, key=f"ptab{name}", use_container_width=True,
              type="primary" if name == st.session_state.ptab else "secondary",
              on_click=lambda n=name: st.session_state.update(ptab=n, ask_open=False,
                                                              home_sec=None, cow_sel=None,
                                                              ins_sel=None))
cam_ok = False
def cow_profile(c):
    """Short facts for her profile: breeding, heat sensitivity, lameness history, barn zones."""
    rs = repro_status(c, day)
    out = [rs["txt"]]
    k_, t_ = walk_status(c, day)
    if k_ == "high":
        out.append(t_ + (" - she is pregnant: a heat sign may mean pregnancy loss ⚠️ - ask "
                         "the vet to recheck" if rs["state"] == "pregnant" else
                         " - possible heat 🔵"))
    elif k_ == "low":
        out.append(t_ + " - possible walking problem 🦶")
    elif k_ == "ok":
        out.append(t_)
    try:
        r = pd.read_csv(RES / "06_hsi_ranking.csv").set_index("cow")
        if c in r.index:
            out.append(f"🌡️ Heat sensitivity #{int(r.loc[c, 'rank'])} of {len(r)}")
    except Exception:
        pass
    lp = csv("17_lameness_cow_profile.csv")
    if lp is not None and c in set(lp.cow):
        x = lp.set_index("cow").loc[c]
        if x.lame_dx_total > 0:
            when = (f", last {int(x.days_before)} d before the study" if pd.notna(x.days_before)
                    else f", next {int(x.days_after)} d after" if pd.notna(x.days_after) else "")
            out.append(f"🦶 Lameness on record ×{int(x.lame_dx_total)}{when}")
    z = team_zones()
    if z is not None:
        zz = z[(z.cow == c) & (z.date == day)]
        if len(zz):
            q = zz.iloc[0]
            u = lambda k: "" if pd.isna(q[k + "_usual"]) else f" (usual {q[k + '_usual']:.0f})"
            out.append(f"🌾 Feed bunk {q.feed_min:.0f} min{u('feed_min')} · 💧 Trough "
                       f"{q.water_min:.0f} min{u('water_min')}")
    return out


def cow_card():
    me = HC[(HC.cow == cow) & (HC.date == day)].set_index("hour")
    m = cow_milk()
    mm = m[(m.cow == cow) & (m.date == day)]
    milk_txt = "—"
    if len(mm):
        r_ = mm.iloc[0]
        d_ = r_.milk_kg - r_.milk_normal if pd.notna(r_.milk_normal) else np.nan
        milk_txt = f"{r_.milk_kg:.0f} kg" + ("" if pd.isna(d_) else f" ({d_:+.1f})")
    cat_ = cow_cat(cow)
    COND = {"red": "Urgent - needs you now", "orange": "Check her soon",
            "yellow": "Later - keep an eye on her"}
    cond, dot = (COND[cat_], CATS[cat_][0]) if cat_ else ("Doing fine", "🟢")
    if hour in me.index:
        r = me.loc[hour]

        def vs(v, n, fmt, unit="", need=None):
            if pd.isna(v) or (need and not has(*need)):
                return "—"
            out = f"{v:{fmt}}{unit}"
            return out if pd.isna(n) else out + f" <span class='label'>(normal {n:{fmt}})</span>"
        src = "collar · ankle · bolus · camera" if r.src == "sensors" else "camera only"
        grid = (f"<div>Body temp<b>{vs(r.body_C, r.body_C_normal, '.1f', '°C', ['bolus'])}</b></div>"
                f"<div>Lying this hour<b>{vs(r.lying_pct, r.lying_pct_normal, '.0f', '%', ['ankle', 'camera'])}</b></div>"
                f"<div>At water<b>{vs(r.water_pct, r.water_pct_normal, '.0f', '%', ['uwb', 'camera'])}</b></div>"
                f"<div>Feeding<b>{vs(r.feeding_pct, r.feeding_pct_normal, '.0f', '%', ['collar', 'uwb', 'camera'])}</b></div>"
                f"<div>Milk that day<b>{milk_txt if has('milk') else '—'}</b></div>"
                f"<div>Barn THI<b>{now.THI:.0f}</b></div>"
                f"<div style='grid-column:span 2'>Tracked by<b>{src}</b></div>")
        big = (f"{r.body_C:.1f}<span style='font-size:1.1rem'> °C</span>" if pd.notna(r.body_C) and has("bolus")
               else f"{r.lying_pct:.0f}<span style='font-size:1.1rem'>% lying</span>")
    else:
        grid = (f"<div>Milk that day<b>{milk_txt}</b></div><div>Barn THI<b>{now.THI:.0f}</b></div>"
                "<div style='grid-column:span 2'>No sensor/camera data for her at this time"
                "<b>milk records only</b></div>")
        big = (f"{mm.milk_kg.iloc[0]:.0f}<span style='font-size:1.1rem'> kg milk</span>"
               if len(mm) else "—")
    border = CATS[cat_][2] if cat_ else T['accent']
    st.markdown(f"""<div class='card' style='border-left:8px solid {border}'>
<p class='label'>Cow {cow[1:]} · {pd.Timestamp(day):%a %d %b} {hour:02d}:00</p>
<div style='display:flex;align-items:center;gap:18px'>
  {avatar(cow, border, 92)}<div><p class='hero'>{big}</p></div></div>
<p class='cond'>{dot} {cond}</p>
<div class='grid'>{grid}</div>
<p class='label' style='margin-top:10px'>{' · '.join(cow_profile(cow))}</p></div>""",
                unsafe_allow_html=True)
    mine_ = CI[CI.cow == cow]
    for r in mine_.itertuples():
        st.markdown(f"<div class='alert' style='border-left-color:{CATS[r.cat][2]}'>"
                    f"<b>{CATS[r.cat][0]} {r.title}</b><br>{r.reason}<br>➡️ {r.action}</div>",
                    unsafe_allow_html=True)
    st.button("← Back to whole herd", on_click=lambda: st.session_state.update(cow=HERD))


if SHOW_LEFT:
 with left:
  if cow != HERD:
    cow_card()
  else:
    herd_health_card()
    cond, dot = condition(now.THI)
    icon = "🔥" if now.THI >= THI_HOT else "🌤️" if now.THI >= THI0 else "🌙"
    st.markdown(f"""<div class='card'>
<p class='label'>Barn now{"" if has("barn") else " (estimated from the weather)"} · {pd.Timestamp(day):%a %d %b} {hour:02d}:00</p>
<div style='display:flex;align-items:center;gap:18px'>
  <div style='font-size:3.4rem'>{icon}</div>
  <div><p class='hero'>{now.THI:.0f}<span style='font-size:1.1rem'> THI</span></p></div>
</div>
<p class='cond'>{dot} {cond}</p>
<div class='grid'>
  <div>Outside<b>{now.out_C:.0f}°C</b></div>
  <div>Barn<b>{f"{now.barn_C:.0f}°C" if has("barn") else "—"}</b></div>
  <div>Humidity<b>{now.rh:.0f}%</b></div>
  <div>Wind<b>{now.wind_kmh:.0f} km/h</b></div>
  <div>Cows lying<b>{f"{now.lying_pct:.0f}%" if has("ankle", "camera") else "—"}</b></div>
  <div>At water<b>{f"{now.water_pct:.0f}%" if has("uwb", "camera") else "—"}</b></div>
  <div>Body temp<b>{f"{now.body_C:.1f}°C" if has("bolus") else "—"}</b></div>
  <div>Milk tomorrow<b>{(("≈ usual" if abs(pen_change(day)[0]) < 0.5 else f"{pen_change(day)[0]:+.0f} kg") + f" <span class='label'>±{pen_change(day)[1]:.0f}</span>") if has("milk") else "—"}</b></div>
</div></div>""", unsafe_allow_html=True)

if panel == "📹 Camera":
  with right:
    rp = D["replay"]
    cam_ok = rp is not None and FRAMES.exists()      # the recorded video plays from any day
    al_cam = al if day == CAMERA_DAY else alerts_for(CAMERA_DAY)
    if cam_ok and day != CAMERA_DAY:
        st.markdown(f"<div class='note'>📹 Replay of {pd.Timestamp(CAMERA_DAY):%a %d %b}, "
                    "12:00–15:00: the barn video recorded in this dataset</div>",
                    unsafe_allow_html=True)
    if cam_ok:                                    # camera focus picker (above the video)
        VIEWS = (["🎯 Follow her"] if cow != HERD else []) + \
                ["▦ All 4", "Cam 1", "Cam 2", "Cam 3", "Cam 4"]
        if st.session_state.get("cam_view") not in VIEWS:
            st.session_state.cam_view = VIEWS[0]
        vc1, vc2 = st.columns([5, 1.2])
        vc1.radio("Camera", VIEWS, key="cam_view", horizontal=True,
                  label_visibility="collapsed",
                  help="Follow her = the camera that sees her best, frame by frame")
        if st.session_state.cam_view == "🎯 Follow her":
            vc2.toggle("🔍 Zoom", key="cam_zoom", value=True)
    add_camera_button()
    img_ph, note_ph = st.empty(), st.empty()

    def show_frame(k):
        r = rp.iloc[k]
        recent = al_cam[(al_cam.hhmm <= r.time[:5]) & (al_cam.code != "BARN")
                        & (al_cam.level == "CHECK")]
        msg = f"Last alert at {recent.hhmm.max()}" if len(recent) else "No cow alerts so far today"
        view = st.session_state.get("cam_view", "▦ All 4")
        if cow == HERD and view == "▦ All 4":
            img_ph.image(str(FRAMES / r.file), use_column_width=True)
        else:
            from PIL import Image, ImageDraw
            im = Image.open(FRAMES / r.file).convert("RGB")
            tw, th = im.width // 2, im.height // 2
            mine = pd.DataFrame(columns=["cam", "xc", "yc", "w", "h"])
            circ = {}                                  # cam -> (cx, cy, rad) in mosaic pixels
            if cow != HERD:
                dd = detections()
                mine = dd[(dd.cow == cow) & (dd.ts == r.ts)]
                g = ImageDraw.Draw(im)
                for b_ in mine.itertuples():
                    ox, oy = (b_.cam - 1) % 2 * tw, (b_.cam - 1) // 2 * th
                    x0, y0 = ox + (b_.xc - b_.w / 2) * tw, oy + (b_.yc - b_.h / 2) * th
                    x1, y1 = ox + (b_.xc + b_.w / 2) * tw, oy + (b_.yc + b_.h / 2) * th
                    # yellow CIRCLE around the cow in focus (every other annotation is a box)
                    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                    rad = max(x1 - x0, y1 - y0) / 2 * 1.25 + 8
                    g.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=(255, 215, 0),
                              width=6)
                    circ[b_.cam] = (cx, cy, rad)
            cams = sorted(mine.cam.unique())
            cam_ = None
            fs = st.session_state
            if view == "🎯 Follow her":
                # STEADY follow: stay on the same camera while she is still well seen there,
                # hold the last view through short detection gaps, and glide the zoom
                if fs.get("fol_cow") != cow:
                    fs.fol_cow, fs.fol_cam, fs.fol_ctr, fs.fol_miss = cow, None, None, 0
                prev = fs.get("fol_cam")
                areas = (mine.assign(a=mine.w * mine.h).groupby("cam").a.max()
                         if len(mine) else pd.Series(dtype=float))
                if prev is not None and prev in areas.index and areas[prev] >= 0.4 * areas.max():
                    cam_, fs.fol_miss = prev, 0                       # keep the same camera
                elif prev is not None and prev not in areas.index and fs.get("fol_miss", 0) < 8:
                    cam_, fs.fol_miss = prev, fs.get("fol_miss", 0) + 1   # brief gap: hold
                elif len(areas):
                    cam_, fs.fol_miss = int(areas.idxmax()), 0
                if cam_ != prev:
                    fs.fol_ctr = None                                 # new camera: no glide
                fs.fol_cam = cam_
            elif view.startswith("Cam "):
                cam_ = int(view[-1])
            if cam_:
                ox, oy = (cam_ - 1) % 2 * tw, (cam_ - 1) // 2 * th
                box = (ox, oy, ox + tw, oy + th)
                if (st.session_state.get("cam_zoom", True) and view == "🎯 Follow her"
                        and (cam_ in circ or fs.get("fol_ctr"))):  # zoom in around her
                    if cam_ in circ:
                        cx, cy, rad = circ[cam_]
                        zw = min(tw, max(tw * 0.5, rad * 2 * 1.8))
                        pc = fs.get("fol_ctr")
                        if pc:                                        # smooth: 80 % old view
                            cx, cy = 0.8 * pc[0] + 0.2 * cx, 0.8 * pc[1] + 0.2 * cy
                            zw = 0.85 * pc[2] + 0.15 * zw
                        fs.fol_ctr = (cx, cy, zw)
                    else:
                        cx, cy, zw = fs.fol_ctr
                    zh = zw * th / tw
                    zx = min(max(cx - zw / 2, ox), ox + tw - zw)
                    zy = min(max(cy - zh / 2, oy), oy + th - zh)
                    box = (zx, zy, zx + zw, zy + zh)
                im = im.crop(tuple(int(v) for v in box)).resize((tw, th))
            img_ph.image(im, use_column_width=True)
            where = (f"camera {cam_}" if cam_ else "all 4 cameras")
            if cow != HERD:
                msg = (f"Cow {cow[1:]} seen on camera {', '.join(map(str, cams))} · showing "
                       f"{where}" if cams else
                       f"Cow {cow[1:]} not in view right now · showing {where}") + " · " + msg
            else:
                msg = f"Showing {where} · " + msg
        note_ph.markdown(f"<div class='note'>📹 {r.time} · {msg}</div>", unsafe_allow_html=True)

    if cam_ok:
        n_fr = len(rp)
        ss = st.session_state
        ss.setdefault("cam_k", 0)
        ss.setdefault("playing", False)
        if day == CAMERA_DAY and ss.get("cam_hour") != hour:   # time moved -> jump there
            hrs = pd.to_datetime(rp.time, format="%H:%M:%S").dt.hour.values
            if (hrs == hour).any():
                ss.cam_k = int(np.flatnonzero(hrs == hour)[0])
            ss.cam_hour = hour

        def seek(k):
            ss.cam_k, ss.playing = int(min(max(k, 0), n_fr - 1)), False

        show_frame(ss.cam_k)
        b = st.columns([1, 1.6, 1])
        b[0].button("⏪", help="Back 5 min", on_click=lambda: seek(ss.cam_k - 20),
                    use_container_width=True, key="pcam_back")
        b[1].button("⏸ Pause" if ss.playing else "▶ Play", use_container_width=True,
                    key="pcam_play", type="primary",
                    on_click=lambda: ss.update(playing=not ss.playing,
                                               cam_k=0 if ss.cam_k >= n_fr - 1 else ss.cam_k))
        b[2].button("⏩", help="Forward 5 min", on_click=lambda: seek(ss.cam_k + 20),
                    use_container_width=True, key="pcam_fwd")
        if ss.pop("cam_autoplay", False) and not ss.playing:
            # the page is drawn first (old screen cleared); then ▶ is pressed in a new run
            import streamlit.components.v1 as components
            components.html("<script>setTimeout(function(){var d=window.parent.document;"
                            "var b=Array.from(d.querySelectorAll('button')).find(function(x){"
                            "return x.innerText.trim()==='▶ Play';});if(b)b.click();},600);"
                            "</script>", height=0)
        times = rp.time.tolist()
        ss.scrub = times[ss.cam_k]                # keep the scrub bar in sync
        st.select_slider("scrub", options=times, key="scrub", label_visibility="collapsed",
                         on_change=lambda: seek(times.index(ss.scrub)))
    else:
        img_ph.markdown("<div class='card' style='min-height:300px;display:flex;align-items:center;"
                        "justify-content:center;text-align:center'><div>📹<br>Camera replay is "
                        "available for <b>Tue 25 Jul, 12:00–15:00</b>.<br><span class='label'>"
                        "On other days alerts come from the cow sensors.</span></div></div>",
                        unsafe_allow_html=True)
        n_cow = len(need)
        note_ph.markdown(f"<div class='note'>"
                         f"{'No cow alerts so far today' if n_cow == 0 else f'{n_cow} cow alert(s) so far today'}"
                         f"</div>", unsafe_allow_html=True)

if panel == "🏠 Home":
    with right:
        home_panel()
elif panel == "🐄 Cows":
    with right:
        cows_panel()
elif panel == "📋 Plan":
    with right:
        plan_panel(n_todo)
elif panel == "✅ To-do":
    with right:
        action_center()
elif panel == "💬 Ask":
    with right:
        ask_panel()
elif panel == "💲 Market":
    with right:
        market_panel()
elif panel == "📞 Contacts":
    with right:
        contacts_panel()
elif panel == "🩺 Vet view":
    with right:
        vet_view_page()
elif panel == "🏘️ Rooms":
    with right:
        rooms_panel()
elif panel == "👷 Team":
    with right:
        team_panel()
elif panel == "🛡️ Insurance":
    with right:
        insurance_panel()
elif panel == "ℹ️ About":
    with right:
        about_panel()
elif panel == "💕 Breeding":
    with right:
        breeding_panel()
# ------------------------------------------------------------------ row 3: hourly
# ------------------------------------------------------------------ camera playback loop
# (runs last so the rest of the page is already drawn; any click interrupts it)
if cam_ok and st.session_state.get("playing"):
    step = {"1×": 1, "2×": 2, "4×": 4}[st.session_state.get("speed", "1×")]
    for k in range(st.session_state.cam_k + step, len(rp), step):
        show_frame(k)
        st.session_state.cam_k = k
        time.sleep(0.15)
    st.session_state.playing = False
    st.rerun()   # reached 15:00 - redraw so the button shows "Play" again
