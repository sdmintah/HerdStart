# HerdStart: pipeline and app

![Workflow from sensor data to farm decisions](../results/12_workflow_diagram.png)

*From sensors to decisions. This diagram was drawn before the evaluation: the next-day milk forecast
in the outputs column turned out not to beat "same as yesterday" (see [RESULTS.md](RESULTS.md)).*

**Analysis pipeline** (`scripts/`, numbered in the order they run)

| Steps | What they do |
| --- | --- |
| 00–02 | Download, unpack and inspect the sensor data |
| 03 | One table with a row per cow per minute (body temperature, lying, neck motion, location, barn THI) |
| 04 | Behaviour classifier trained on the one labelled day, tested leave-one-cow-out, then applied to all 14 days |
| 05 | Daily table per cow: time spent lying, feeding, drinking, walking; body temperature; milk |
| 06 | Heat sensitivity of each cow (slopes against THI), combined into a ranking with bootstrap intervals |
| 07 | Morning attention list: each cow against her own previous days, after removing herd-wide shifts |
| 08 | Evaluation: do the flags pick out tomorrow's milk drops? Can milk be forecast? What happens when a sensor drops out? |
| 09 | Camera vs wearables for behaviour on the labelled day |
| 10–11 | Where cows go when it is hot (spacing, water zone); heat sensitivity vs cow traits; outdoor weather as an early warning |
| 12 | Workflow diagram |
| 13 | Milk lost to heat, which alerts the farmer would actually get, and the best time of day to check |
| 14 | Camera replay of the hot afternoon of 25 July as if it were watched live |
| 17–19 | Lameness watch from behaviour, a posture pilot from camera keypoints, cow profile photos |
| 21–22 | Morning watchlist model and its test with simulated problem days |
| 23–24 | Camera-only pipeline on all days, and a test of whether cameras can stand in for wearables (the limitation behind the infrared proposal) |
| 25 | Weather forecasts that were actually issued in July 2023, so "tomorrow" is not hindsight |
| 26 | Setup for the chat assistant in the app |
| 27 | Weekly USDA dairy prices, for the milk-price view |
| 28 | Hourly numbers for the phone mockup |

**The HerdStart app** (`scripts/16_app.py`, a Streamlit app laid out for a phone)

- Home: whether anything needs doing today, herd health, and milk money.
- Cows: one card per cow with her recent days, prevention checks (lameness, heat, udder, heat
  stress, eating, calving) and a screen for the parlour or sort gate.
- Plan: breeding and pregnancy work for the next three weeks, from the herd records.
- Rules: what the barn handles on its own (fans, soakers, sort gate) and what should buzz the phone.

There is also a desktop layout (`16_app_web.py`) and a headless test that opens every screen
(`16_test_app.py`). The `demo/` folder has self-contained HTML pages, including phone mockups and
a self-playing tour of the app. [story_output.md](story_output.md) explains the product idea.
