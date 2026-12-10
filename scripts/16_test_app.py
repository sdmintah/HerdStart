#!/usr/bin/env python3
"""16 test - open the HerdStart phone app headlessly in every tab and data setup; report errors.

Runs the real app (scripts/16_app.py) with Streamlit's AppTest - no browser, no server.
It uses a COPY of the saved settings (results/16_settings.json is never changed) and does not
click buttons, so nothing is logged to results/16_actions.csv.
Prints one line per case: OK / ERROR + the first error, and what the case showed.
  sbatch scripts/16_test_app.sh
"""
import json
import sys
import time
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent / "16_app.py")
CFG = (Path(__file__).resolve().parents[1] / "results/16_settings.json")
ALL = ["milk", "health", "barn", "bolus", "collar", "ankle", "uwb", "camera"]
SETS = {"everything": ALL, "milk only": ["milk"], "camera + weather": ["camera"],
        "camera + RFID + milk": ["camera", "rfid", "milk"],
        "camera + RFID + thermal + milk": ["camera", "rfid", "thermal", "milk"]}
PHONE = ["🏠\nHome", "📋\nPlan", "🐄\nCows", "📞\nCall", "⚡\nDo it", "🌡️\nBarn", "💕\nBreed", "💲\nMarket",
         "📹\nCam", "🩺\nVet view", "🏘️\nRooms", "👷\nTeam", "ℹ️\nAbout", "🛡️\nInsurance"]
DAY = "2023-07-25"


def run(view, sources, panel=None, ptab=None, page="🏠 Overview", ask=False):
    at = AppTest.from_file(APP, default_timeout=900)
    cfg = json.loads(CFG.read_text()) if CFG.exists() else {}
    cfg.update(sources=sources, faults={}, emerg={})
    at.session_state.cfg = cfg
    at.session_state["day"] = DAY
    at.session_state["page"] = page
    if panel:
        at.session_state["panel"] = panel
    if ptab:
        at.session_state["ptab"] = ptab
    if ask:
        at.session_state["ask_open"] = True
    if page.startswith("HOME:"):
        at.session_state["home_sec"] = page[5:]
        at.session_state["page"] = "🏠 Overview"
    if page in ("COW", "STATION"):
        at.session_state["station"] = page == "STATION"
        at.session_state["page"] = "🏠 Overview"
        at.session_state["cow_sel"] = "C04"
    t = time.time()
    at.run()
    return at, time.time() - t


def main():
    cases = []
    for name, src in SETS.items():
        for p in PHONE:
            cases.append((f"{name} · {p.replace(chr(10), ' ')}", None, src, None, p, "🏠 Overview"))
    cases += [("everything · Sensors page", None, ALL, None, "📋\nPlan", "📡 Sensors"),
              ("everything · 💬 Ask", None, ALL, None, "📋\nPlan", "ASK"),
              ("everything · Settings page", None, ALL, None, "🏠\nHome", "⚙️ Settings"),
              ("everything · Rules page", None, ALL, None, "🏠\nHome", "🤖 Rules"),
              ("everything · cow profile", None, ALL, None, "🐄\nCows", "COW"),
              ("camera-first · cow profile", None, ["camera", "barn", "milk", "health"], None,
               "🐄\nCows", "COW"),
              ("milk only · cow profile", None, ["milk"], None, "🐄\nCows", "COW"),
              ("everything · parlor card", None, ALL, None, "🐄\nCows", "STATION")]
    cases += [(f"everything · Home → {k}", None, ALL, None, "🏠\nHome", "HOME:" + k)
              for k in ["need", "watch", "auto", "gate", "check"]]
    bad = 0
    for label, view, src, panel, ptab, page in cases:
        try:
            at, dt = (run(view, src, panel, ptab, ask=True) if page == "ASK"
                      else run(view, src, panel, ptab, page))
            err = [e.message for e in at.exception]
        except Exception as e:  # the harness itself failed
            err, dt = [f"harness: {e!r}"], 0
        if err:
            bad += 1
            print(f"ERROR {label} ({dt:.0f}s): {err[0][:300]}", flush=True)
        else:
            shown = at.session_state["panel"] if "panel" in at.session_state else "-"
            print(f"OK    {label} ({dt:.0f}s) · panel shown: {shown}", flush=True)
    print(f"\n{len(cases) - bad} OK, {bad} with errors, of {len(cases)} cases")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
