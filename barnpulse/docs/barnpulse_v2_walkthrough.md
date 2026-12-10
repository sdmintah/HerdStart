# BarnPulse Walkthrough: 14-Day Zero-Collar Welfare Camera Distillation, Wildfire Smoke Attribution & Bilingual 4-Tab Action Board

> [!IMPORTANT]
> **Non-Diagnostic Farm Management Tool:** All outputs, stressor scores, and bilingual (`EN` / `ES`) action queues strictly prioritize physical barn management checks (*"Hoof & Mobility Comfort Check"*, *"Cud-Chewing & Bunk Check"*, *"Parlor Udder & Fore-Milk Check"*) and make **zero veterinary clinical claims**.

---

## 1. Multi-Wave Native Swarm Architecture (`Waves 1–5`)

Executed and checked across **7 audit gates** on GPU and CPU batch jobs:

```mermaid
flowchart LR
    W1A["gpu-vision-14d (#50)\n14d Multi-Cam 3D Barn-Basket\n240 Cow-Days · 5,760 Hrs"] --> W2["model-engine (#57)\nStage 2 Zero-Collar Student\nTriple-Proof + 9-Kit Router"]
    W1B["exogenous-priors (#40)\nOpen-Meteo THI + PM2.5/AQI\n+ Live 48h + USDA 840 Priors"] --> W2
    W1C["stage1-teacher (#41)\nContinuous Wearable Teacher\nC01-C10 · 6 Stressor Channels"] --> W2
    W2 --> W3["app-builder (#59)\n4-Tab Bilingual EN/ES UI\n184 Keys + Docs + Slide Deck"]
    W3 --> W4["verifier (#61)\nIndependent 7-Gate Audit\n0 Bugs · 0 Leakage"]
```

| Wave & Module | Code | Verified Deliverables & Key Guarantees |
|---|---|---|
| **Wave 1A · 14-Day Multi-Camera 3D Barn-Basket** (`#50`) | `src/camera_14day_extractor.py`<br>`scripts/run_gpu_14day.sbatch` | Extracted `16 cows × 15 dates` (`2023-07-21..2023-08-04`, `240` daily rows, `5,760` hourly rows) from `4480×2800` 4-camera streams via bipartite OpenCV `proj_mat` DLT triangulation (`79.49%` multi-view, `93.15%` active obs coverage) + strict `heldout_fold(ts)` on `Jul 25` (Lying `r = 0.9468`, Feeding `r = 0.9548`, 3-way `93.20%`) with zero wearables. |
| **Wave 1B · Exogenous Smoke/Weather & USDA 840 Priors** (`#40`) | `src/exogenous_genetic_priors.py` | Integrated Open-Meteo Archive & Live 48h Weather + Air Quality (`PM2.5` & `US AQI`, capturing the `Jul 24–25, 2023` Canadian wildfire smoke plume) + strictly causal (`<= date`) USDA `840` cohort/lifecycle priors (`DIM`, `Pregnant`, `DNB`, `Lockup`). |
| **Wave 1C · Stage 1 Continuous Sensor Teacher** (`#41`) | `src/stage1_sensor_teacher.py` | Built strictly causal (`< date`, LOCO) multi-sensor supervision (`C01–C10`: ankle, UWB, CBT, `10 Hz` neck-IMU mastication harmonics at `347.4 min/d` & `99.8%` quiet specificity) across 6 continuous stressor targets (`0–100`) + continuous rumination (`min/hr`). |
| **Wave 2 · Stage 2 Zero-Collar Student & 9-Kit Export** (`#57`) | `src/welfare_camera_student.py`<br>`src/counterfactual_model.py`<br>`src/decision_router.py`<br>`analysis/evaluate_and_export.py` | Distilled Stage 1 teachers onto zero-collar camera features (`welfare_camera_14d` & `welfare_camera_milk_14d`), verified zero wearable/teacher/outcome leakage (`_assert_zero_leakage_features`), computed Triple-Proof benchmarks, 3-way Smoke/Heat/Cow attribution, `16 cows × 48h` herd vulnerability forecast, and 9-kit ROI curves. |
| **Wave 3 & 4 · Bilingual 4-Tab App & 7-Gate Audit** (`#59`, `#61`) | `app/app.py`, `app/charts.py`<br>`app/i18n.py`, `app/ui_theme.py` | Upgraded Streamlit + Plotly dashboard (`184` matched `EN`/`ES` keys, 4 tabs, 15 unlocked dates, 6 sidebar kits) + [README.md](../README.md) & [PITCH_AND_DEMO_GUIDE.md](../PITCH_AND_DEMO_GUIDE.md); passed all 7 independent `@verifier` gates (`0` exceptions, `0` clinical claims). |

---

## 2. Verified Scientific & Economic Results

### A. Triple-Proof Zero-Collar Welfare Camera Distillation (`welfare_distillation_summary.json`)
- **Proof 1 — 5-Fold Leave-2-Cows-Out (`C01–C10`, Zero Target-Cow Leakage):**
  - **4-Block Daily Ablation (`n=150`):** `A: Raw Camera` (`0.667` Composite AUROC) → `B: + Barn-Basket Routine Shifts` (`0.774`, using `cam_markov_entropy`, `cam_slot_shift_m`, `cam_bout_fragmentation_idx`, stall perching) → `C: + Smoke/Weather & USDA 840 Priors (welfare_camera_14d)` (`0.777`, zero wearables & zero milk) → **`D: + Parlor Milk (welfare_camera_milk_14d)` (`0.801` Composite, `0.989` Milk/Vitality, `0.846` Hoof/Mobility, `0.810` Activity, `0.694` Cud-Chewing Drop)**.
  - **Hourly 5-Fold L2CO (`n = 3,303` valid hours):** Hoof/Mobility **`AUROC = 0.915`** (`r = 0.679`, `cov90 = 90.1%`), Activity Surge **`0.911`** (`r = 0.801`, `cov90 = 90.4%`), Composite Welfare **`0.837`** (`cov80/90/95 = 81.0% / 90.7% / 95.2%`), Heat Strain **`0.779`**, and Continuous Rumination **`r = 0.412`** (`MAE = 9.32 min/hr`, `cov90 = 89.8%`).
- **Proof 2 — Future-Week Temporal Split (`Train Jul 21–27 → Test Jul 28–Aug 04`, `welfare_camera_14d`, `n=80`, Zero Milk):**
  - Achieves **`0.892` Composite**, **`0.922` Hoof/Mobility** (`cov90 = 98.8%`), **`0.826` Activity**, and **`0.816` Heat Strain AUROC**.
  - Causal lifecycle safety gates enforce `student_safe_estrus_score = 0.0` on **`C08 Aug 02–03`** (`DNB` + prior RR sole fracture, routing `dnb_restless = 48.4 / 30.9` to `PEN_WALK` hoof/cud check) and **`C01 Aug 02`** (`Pregnant`), while surfacing **`C09 Jul 28–29`** (`Open`, `safe_estrus = 44.6 / 23.5`).
- **Proof 3 — Blinded Tag-Free Cows (`C11–C16`, `n=90` cow-days, `0%` Wearable Coverage):**
  - Pure camera milk-drop proxy reaches `AUROC = 0.672`; alignment with strictly held-out `<=45d` post-study farm management logs hits **`AUROC = 1.000`** across un-collared `C11–C16` (`0.817` across all `16` cows), ranking tag-free **`C12` `#1`** (`74.4` mean composite, `14` alert days, `0.43` perch ratio, `2.00 m` bunk slot shift) and catching tag-free **`C16` `#1`** on `Jul 29` (`92.0%`, `33.2 vs 40.4 kg` milk drop).

### B. Canadian Wildfire Smoke (`PM2.5` / `US AQI`) vs. Barn Heat (`THI`) Attribution
- **`Jul 24–25` Wildfire Smoke Plume:** `PM2.5 = 51.3 / 50.1 µg/m³` (`US AQI = 114 / 126`, indoor `THI = 78.7 / 81.2`) → **`26.8%–27.7%` Smoke / `46.0%–47.1%` Heat / `26.1%–26.3%` Individual Cow** (prevents false individual alarms during regional haze).
- **`Jul 27` Heat Dome (Clean Air):** `PM2.5 = 11.7 µg/m³` (`US AQI = 74`, indoor `THI = 84.2`) → **`0.0%` Smoke / `62.5%` Heat / `37.5%` Individual Cow** (`PEAK_HEAT_PROTOCOL`).
- **Live 48h Herd Vulnerability Forecast (`welfare_forecast_48h_herd.csv`):** Projects hourly environmental stressor risk across all `16 cows × 48h = 768` cow-hours using live Open-Meteo weather + air-quality forecasts.

### C. Calibrated `Jul 25` 3D Biomechanics, `10 Hz` IMU Nyquist Proof & 300-Cow ROI
- **Calibrated Physics Foundations Retained:** OpenCV `proj_mat` 3D (`71,681` frames, `0.189 m` XY error, `0.731` F1 vs `0.669` Raw 2D, `8.04 min` MAE vs `16.44 min` wearables), `5/5 = 100%` Top-5 precision (`AUROC = 0.810`) on blinded `<=100d` hoof-trim logs using 4K dorsal back-arch contours, and `1 FPS` (`0.446`) vs `15s` (`0.468`) Nyquist chewing-aliasing proof rescued via `10 Hz` IMU distillation (`0.714` AUROC).
- **Producer 300-Cow Economics (`sensor_roi_curves.csv`, Matched `10%` Normal-Day FPR):**
  - **`welfare_camera_milk_14d` (Zero-Collar Cameras + Parlor Milk, \$19.83/cow/yr):** **`+\$79.03/cow/yr` net**, **`398.4%` ROI**, **`6.3 mo` payback**, **`73.0%` milk-drop recall** (vs `37.0%` diluted `watchlist_v1`), zero collars or ankle straps.
  - **`welfare_camera_14d` (100% Sensor-Free Cameras, \$19.83/cow/yr):** **`+\$34.25/cow/yr` net**, **`172.7%` ROI**, **`11.5 mo` payback** (viable for dry pens & heifers without milk meters).
  - **`milk_thi` (\$0.10/cow/yr):** **`+\$122.16/cow/yr` net**; **`milk_thi_ankle` (\$31.90/cow/yr):** **`242.4%` ROI** (`13.1 mo` payback).

---

## 3. Benchmark & Visual Proof Gallery

![Triple-Proof 14-Day Zero-Collar Welfare Camera Distillation](../outputs/benchmarks/fig_welfare_teacher_student_14d.png)

![4-Block Barn-Basket Ablation, Wildfire Smoke vs Heat & 300-Cow Pareto Frontier](../outputs/benchmarks/fig_smoke_weather_barn_basket.png)

![Matched 10% FPR Syndrome Recall & Multi-Herd Sensor ROI](../outputs/benchmarks/fig_sensor_roi_curves.png)

![4K Dorsal Back-Arch & Calibrated 3D Mobility Comfort Check (Jul 25)](../outputs/visual_proof/cam_biomech_back_arch_0725.jpg)

![Cross-Modal 10 Hz IMU to 4-Camera Rumination Proxy & Nyquist Proof (Jul 25)](../outputs/visual_proof/cam_crossmodal_rumination_0725.jpg)

---

## 4. Launch & Deliverables

- **Launch Bilingual 4-Tab Cluster App Locally (`http://localhost:8501`):** Run [launch_cluster_app.sh](../launch_cluster_app.sh) (`./launch_cluster_app.sh` from the repository root, `60 KB` total on Mac).
- **Docs & Presentation Assets:** [README.md](../README.md), [PITCH_AND_DEMO_GUIDE.md](../PITCH_AND_DEMO_GUIDE.md), [presentation_slide_deck.md](../slides/presentation_slide_deck.md), and [BarnPulse_CDA2026_Slide_Deck.pptx](../slides/BarnPulse_CDA2026_Slide_Deck.pptx).
- **Google Docs & Slides:**
  - [Google Slides Presentation (8 Widescreen Slides + Notes)](https://docs.google.com/presentation/d/1cMv_FaTf3TdY5F_8Yx1pK9aJxsB88v4JLlDwQKnKF2c/edit)
  - [Google Doc Plain-English Guide (`t.0`)](https://docs.google.com/document/d/1anejo-0zQvmskdVFa_1JDfuCAoJBMZ4OHxiSSJjzugY/edit?tab=t.0) & [Technical Documentation (`t.u36l1cn75w0n`)](https://docs.google.com/document/d/1anejo-0zQvmskdVFa_1JDfuCAoJBMZ4OHxiSSJjzugY/edit?tab=t.u36l1cn75w0n)
