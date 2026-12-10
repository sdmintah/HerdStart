"""Bilingual (English / Español) Barn-Crew Localization Dictionary for BarnPulse v2."""
from __future__ import annotations

STRINGS: dict[str, dict[str, object]] = {
    "en": {'app_title': 'BarnPulse · Morning Herd Check v2',
     'app_subtitle': '5:30 AM Zero-Collar Welfare Camera & Microclimate Triage · Non-Diagnostic Decision Support',
     'sidebar_title': 'Morning Shift Controls',
     'lang_label': 'Barn Crew Language / Idioma',
     'field_mode': 'Glove-Friendly High-Contrast Field Mode',
     'field_mode_help': 'Larger typography, thicker borders, and higher contrast for tablet use in the barn.',
     'date_label': 'Morning Check Date',
     'quick_scenarios': 'Quick Scenario Jump',
     'scenario_0725': 'Jul 25 · Smoke AQI 126 + 4-Cam 3D Day',
     'scenario_0727': 'Jul 27 · Peak Heat (THI 80.9 / 84.2 in)',
     'scenario_0729': 'Jul 29 · C16 Milk Drop + C09 Cycling',
     'scenario_0802': 'Aug 02 · C08 DNB Guardrail',
     'time_budget': 'Morning Inspection Time Budget (min)',
     'time_budget_help': 'Slices the optimal Parlor + Pen-Walk route to fit available barn labor minutes.',
     'kit_label': 'Active Farm Sensor Kit',
     'kit_full': 'Full Research Rig (Milk + THI + Ankle + UWB + CBT + 10 Hz IMU)',
     'kit_budget': 'Budget Sweet-Spot (Milk + $50 THI + Ankle)',
     'kit_parlor': 'Parlor Minimum (Milk + $50 THI)',
     'kit_cam': 'Barn Cameras Only (Jul 25 Calibrated 3D + Biomech + Rumination)',
     'kit_blindspot_full': 'C01-C10 carry full wearables (including 10 Hz IMU cud-chewing proxy); C11-C16 rely on parlor '
                           'milk + lifecycle log (+ Jul 25 cameras).',
     'kit_blindspot_budget': 'Budget kit: hoof/activity & milk pathways active for C01-C10; thermal recovery, 10 Hz IMU '
                             'rumination & UWB spatial crowding not measured.',
     'kit_blindspot_parlor': 'Parlor minimum: relies on milk yield + $50 barn THI only; lying/standing, rumination & '
                             'body-temp shifts are blind spots.',
     'kit_blindspot_cam': 'True Calibrated 4-Camera 3D (proj_mat) + 4K Biomechanics + Cross-Modal Rumination Proxy covers '
                          'all 16 cows (C01-C16) on Jul 25; milk/CBT/10 Hz IMU absent.',
     'live_forecast_toggle': 'Show Live 48h Open-Meteo Forecast',
     'live_forecast_note': 'Live Arlington, WI forecast fetched from Open-Meteo API vs. historical Jul/Aug 2023 study '
                           'weather.',
     'tab_board': '1 · 5:30 AM Action Board',
     'tab_twin': '3 · Cow & Barn Digital Twin',
     'tab_roi': '4 · Sensor-ROI, Benchmarks & Limits',
     'pipeline_strip': 'Workflow: **Data** (4-Cam 14d Barn-Basket + Smoke PM2.5/THI + Parlor + Wearables) -> **Model** '
                       '(Teacher->Student Distillation + Circadian/THI Conformal Bands) -> **Insight** (Smoke vs. Heat vs. '
                       'Cow + DNB Guardrails) -> **Decision** (Time-Budgeted Route)',
     'microclimate_title': 'Barn Microclimate & 48h Open-Meteo Heat-Load Outlook',
     'metric_thi': 'Yesterday Indoor THI',
     'metric_thi_peak': 'Peak THI / Hrs >= 72',
     'metric_cbt_rec': 'Overnight CBT Recovery',
     'metric_herd_shift': 'Herd Weather Share',
     'metric_outlook_48h': 'Next 48h Max THI',
     'metric_time_used': 'Routed Time / Budget',
     'cooling_decision_label': 'Whole-Barn Cooling Decision',
     'parlor_col': 'Milking Parlor Checks (~1.5 min/cow)',
     'pen_col': 'Targeted Pen-Walk Route (~4.0 min/cow)',
     'empty_queue': 'No cows require extra checks inside this time budget under the selected kit.',
     'budget_cut_note': '{n} additional flagged cow(s) exceed the {budget} min time budget and are listed below.',
     'inspect_cow_btn': 'Inspect {cow} in Digital Twin',
     'lower_prio_expander': 'Lower Priority / Within Normal Uncertainty ({n} cows)',
     'score_label': 'Attention',
     'weather_share': 'Herd Weather',
     'cow_share': 'Individual Cow',
     'conf_high': 'High Confidence',
     'conf_med': 'Medium Confidence',
     'conf_low': 'Low Coverage',
     'missing_wearable_badge': 'No Wearable (Parlor/Cam Only)',
     'late_start_badge': 'Partial Sensor Start',
     'dnb_badge': 'DNB SAFETY GUARDRAIL',
     'lockup_badge': 'Barn Lockup Event',
     'dim_pill': 'DIM {dim}',
     'repro_Pregnant': 'Pregnant',
     'repro_Open': 'Open',
     'repro_DNB': 'DNB (Do Not Breed)',
     'twin_title': 'Cow & Barn Digital Twin Inspector',
     'select_cow': 'Select Cow (C01-C16)',
     'twin_no_wearable': '{cow} has no continuous wearable collar/bolus/ankle tag (parlor milk + lifecycle log on all '
                         'days; calibrated 4-camera 3D, biomechanics & rumination proxy on Jul 25).',
     'floorplan_title': '2D Barn Spatial Occupancy & Stall-Standing Map',
     'floorplan_regime': 'Barn Thermal Regime Filter (UWB)',
     'regime_all': 'All 24h',
     'regime_heat': 'Heat Hours (THI >= 72)',
     'regime_cool': 'Cool Hours (THI < 72)',
     'floorplan_source_toggle': 'Spatial Source (Jul 25)',
     'floorplan_source_uwb': 'UWB Neck-Tag Spatial Grid (1 m x 1 m)',
     'floorplan_source_proj3d': 'Calibrated 4-Cam proj_mat 3D (0.189m err)',
     'floorplan_source_cam': 'Hand-Annotated Ref 3D Fusion (Upper Bound)',
     'proj3d_accuracy_note': 'OpenCV proj_mat_cam1..4.xml DLT + ray-cast 3D localization: 0.189 m median XY error '
                             '(multicam 0.153 m), 94.58% barn-zone agreement across 71,681 frames.',
     'floorplan_unavailable': 'Spatial floorplan requires UWB (C01-C10) or Jul 25 camera localization (all 16 cows). '
                              'Select Jul 25 to view camera positions for {cow}.',
     'social_stats_title': 'Social Proximity & Feed-Bunk Competition',
     'nearest_neighbor': 'Median Nearest Neighbor',
     'social_isolation': 'Social Isolation (>4 m)',
     'bunk_crowding': 'Bunk Crowding (<1.5 m)',
     'bunk_displacements': 'Short Bunk Displacements',
     'stall_standing': 'Stall-Standing (Perching)',
     'feed_headdown': 'Head-Down Feeding',
     'feed_headup': 'Head-Up Idle at Bunk',
     'circadian_title': 'Hourly Circadian Counterfactual & 80% / 90% / 95% Conformal Bands',
     'channel_select': 'Hourly Channel',
     'ch_cbt': 'Core Body Temp (°C)',
     'ch_lying': 'Lying Time (min/h)',
     'ch_stall_stand': 'Stall-Standing (min/h)',
     'ch_feed_hd': 'Head-Down Feeding (min/h)',
     'ch_trough': 'Water Trough Visits (/h)',
     'ch_move': 'Movement (m/h)',
     'ch_neck': 'Neck Activity (ODBA)',
     'ch_rumination': '10 Hz IMU Rumination (min/hr)',
     'pathways_title': '5-Pathway Triage Breakdown (Calibrated Non-Diagnostic Signals)',
     'cam_biomech_title': '4-Camera Calibrated 3D Biomechanics & Cross-Modal Rumination (Jul 25 · All 16 Cows)',
     'cam_mobility_sub': 'Hoof & Mobility Comfort Profile (Non-Diagnostic · LOCO Out-of-Cow)',
     'cam_mobility_score': 'LOCO Mobility Priority Score',
     'cam_mobility_rank': '16-Cow Mobility Rank',
     'cam_stall_perch': 'Stall Perching',
     'cam_lying_hesitation': 'Lying Hesitation',
     'cam_walk_speed': 'Alley Walk Speed',
     'cam_back_arch': '4K Dorsal Back-Arch Index',
     'pen_median_lbl': 'Pen Med',
     'cam_rum_sub': 'Hourly Cross-Modal Camera Rumination Proxy +/- 90% Conformal CI (Jul 25)',
     'cam_rum_24h_metric': 'Est. Cud-Chewing (24h eq.)',
     'imu_rum_21h_metric': '10 Hz IMU Teacher (21h)',
     'nyquist_callout': 'Nyquist Physics Callout: 1 FPS (0.5 Hz Nyquist) and 15s (0.067 Hz) video alias 1.1-1.3 Hz jaw '
                        'chew strokes (crop-only AUROC 0.446 vs. 0.468). Distilling post-meal sternal barn-clock geometry '
                        'from the 10 Hz IMU Teacher lifts out-of-cow camera rumination AUROC to 0.714 (+/-19.6 min/hr 90% '
                        'conformal CI); >=5-10 FPS head crops are needed for direct optical chew counting.',
     'proof_title': 'Jul 25 4-Camera Isometric Visual Proof Gallery (All 12 Cards)',
     'proof_caption_note': 'Annotated overhead RGB, 4K dorsal contour, and cross-modal rumination proof cards from MmCows '
                           'Jul 25 covering un-collared cows (C11-C16) alongside wearable cows (C01-C10).',
     'proof_filter_cow': 'Filter gallery to cards highlighting {cow} only',
     'cam_vs_wearable_title': 'Jul 25 3-Tier Camera Progression vs. Wearables (Held-Out Folds)',
     'roi_title': 'Producer Sensor-ROI Simulator, Scientific Benchmarks & Limitations',
     'herd_size_slider': 'Simulated Herd Size (Milking Cows)',
     'milk_price_note': 'Economic baseline: USDA AMS class/all-milk benchmark ($21.18/cwt = $0.467/kg in 2025; Jul 2023 '
                        'Class III $13.77/cwt), Zimbelman et al. (2009) THI >= 68 milk-loss curve, St-Pierre et al. '
                        '(2003), and Cook et al. (2004).',
     'roi_chart_title': 'Detection Recall vs. Annualized Cost per Cow across 7 Sensor Tiers',
     'roi_table_title': 'Herd-Scale Annual Net Value & Payback Comparison',
     'bench_title': 'Controlled Benchmark at Matched ~10% Normal-Day False-Alarm Rate',
     'bench_subtitle': 'Side-by-side recall across syndrome patterns comparing Simple Fixed Rule, watchlist_v1, and '
                       'BarnPulse v2 (eliminating single-channel milk-drop dilution).',
     'blinded_hoof_title': 'Blinded Post-Study Hoof-Care Validation & Cross-Modal Rumination Ablation',
     'blinded_hoof_note': 'Held-out post-Aug 4 hoof-care records (<=100d window: 9 positive / 7 negative across 16 cows; 4 '
                          'pos / 2 neg un-collared) were NEVER used in model weights or thresholds — reported strictly for '
                          'non-diagnostic post-hoc validation.',
     'retro_title': 'Retrospective Alignment with Held-Out Post-Aug 4 Barn Logs (Validation Only)',
     'retro_note': 'Post-Aug 4 farm logs (hoof trims, parlor records, culling) were NEVER used as features or scores. '
                   'Alignment is shown strictly as non-diagnostic retrospective validation.',
     'limits_title': 'Transparent Constraints, Limitations & Ethics',
     'limits_items': ['**Cohort & Window:** 16 lactating Holsteins over 15 days (Jul 21–Aug 4, 2023) in one freestall pen; '
                      'multi-farm external validation is needed prior to commercial deployment.',
                      '**Honest Camera Physics & Asymmetric Sensors:** Only C01–C10 carry wearables during training; '
                      '14-day camera tracking samples every 240s (mean active coverage 93.2%, coat-ID conf 0.677), and '
                      '>=5–10 FPS head crops are needed for direct optical chew counting.',
                      '**Pure Camera vs. Camera + Parlor Milk:** Pure camera (`welfare_camera_14d`, 172.7% ROI) captures '
                      'hoof perching, restlessness, and routine shifts without milk sensors (`lethargy_head_vs_milk_drop '
                      'AUROC=0.672`); adding off-cow parlor milk (`welfare_camera_milk_14d`) lifts milk/intake recall to '
                      '73–99% and ROI to 398.4%.',
                      '**Non-Diagnostic Scope:** BarnPulse outputs behavioral/physiological stressor proxies and physical '
                      "farm check routes ('Pen Walk', 'Parlor Check', 'Barn Cooling') and never makes veterinary clinical "
                      'diagnoses.',
                      '**Strictly Causal & Zero-Leakage:** Stage 2 uses zero wearable features at inference; baselines use '
                      'strictly `< date` history, L2CO out-of-cow CV, future-week temporal splits, and blinded C11–C16 '
                      'evaluation.'],
     'col_cow': 'Cow',
     'col_score': 'Score',
     'col_route': 'Route',
     'col_conf': 'Confidence',
     'col_why': 'Why Flagged',
     'col_action': 'Recommended Check',
     'route_PARLOR_CHECK': 'Parlor Check',
     'route_PEN_WALK': 'Pen Walk',
     'route_ROUTINE_MONITOR': 'Routine Monitor',
     'route_BARN_COOLING': 'Barn Cooling',
     'scenario_0803': 'Aug 03 · C08 151m Rum + DNB',
     'cam_vs_wearable_note': 'Progressing from Raw 2D votes to OpenCV proj_mat 3D lifts macro 5-class F1 (0.669 -> 0.731 '
                             'on collared OOF, Lying 0.989, Stall-Stand 0.959; 0.660 -> 0.709 on un-collared C11-C16 where '
                             'wearables = 0%), vs. Hand-Annotated 3D Upper Bound (0.791).',
     'roi_not_estimated': 'Not est. (best case)',
     'roi_cam_note': 'Cameras + 3D row shows benchmark recall & hardware cost; net ROI is withheld because multi-camera '
                     'ground truth covers Jul 25 only and includes the hand-annotated 3D upper bound.',
     'retro_cam_col': 'Jul 25 Cam Attention',
     'tab_welfare': '2 · Zero-Collar Distillation (14d)',
     'kit_welfare_milk': 'Zero-Collar Welfare Cameras + Parlor Milk · 14-Day — 398% ROI',
     'kit_welfare_cam': 'Zero-Collar Welfare Cameras Only · 14-Day — 100% Sensor-Free',
     'kit_blindspot_welfare_milk': 'Zero on-cow collars/straps across all 16 cows & 15 days (Jul 21–Aug 04): 4-camera '
                                   'Barn-Basket routine distillation + smoke/THI + USDA 840 priors + parlor milk '
                                   '($19.83/cow/yr, 398.4% ROI).',
     'kit_blindspot_welfare_cam': '100% sensor-free & milk-free at inference across all 16 cows & 15 days (Jul 21–Aug 04): '
                                  'cameras + Barn-Basket sequences + smoke/weather + lifecycle priors only (never routes '
                                  'Parlor Check; 172.7% ROI).',
     'zero_collar_badge': 'Zero-Collar 14d Camera',
     'pregnant_no_estrus_badge': 'PREGNANT (NO BREEDING)',
     'scenario_0724_smoke': 'Jul 24 · Wildfire Smoke (PM2.5 51.3 / AQI 114)',
     'scenario_0801_c12': 'Aug 01 · Un-Collared C12 Hoof Alert (Zero-Collar)',
     'boundary_date_note': 'Wearable counterfactual baselines require >=1 prior day (Jul 22–Aug 03); clamping from {sel} '
                           'to {act}. Select a Zero-Collar 14-Day Camera kit to inspect all 15 dates (Jul 21–Aug 04).',
     'metric_smoke_aqi': 'Wildfire Smoke PM2.5 / AQI',
     'metric_smoke_heat_attr': 'Smoke / Heat / Cow Share',
     'metric_fc48_risk': 'Live 48h Herd Vulnerability',
     'smoke_banner_label': 'Canadian Wildfire Smoke Alert',
     'smoke_banner_text': 'Elevated wildfire particulate load (PM2.5 max {pm25:.1f} µg/m³, US AQI {aqi}): {smoke_pct:.1f}% '
                          'of herd stress shift attributed to smoke + {heat_pct:.1f}% to barn heat. Minimize high-exertion '
                          'pen moves and maintain cross-ventilation.',
     'smoke_forecast_expander': '15-Day Wildfire Smoke (PM2.5 / AQI) vs. Heat Attribution & Live 48h Herd Vulnerability '
                                'Outlook',
     'fc48_table_title': 'Top Vulnerable Cows Over Next 48 Hours (Arlington, WI Live Weather + Air Quality)',
     'welfare_tab_title': "Stage 2 Zero-Collar 'Barn-Basket' Welfare Camera Distillation (16 Cows × 15 Days)",
     'welfare_tab_intro': 'Stage 1 Privileged Multi-Sensor Teacher (CBT + 10 Hz Neck IMU + Ankle + UWB + Barometer on '
                          'C01–C10) supervises a 100% collar-free Stage 2 Camera Student across all 16 cows (including '
                          'tag-free C11–C16) using 4-camera 3D tracking, Barn-Basket routine-shift sequences, wildfire '
                          'smoke/weather physics, and causal USDA 840 lifecycle priors.',
     'welfare_case_jumps': 'Spotlight Distillation Cases:',
     'wcase_c08': 'C08 · Aug 03 (DNB Restless + 151m Rum)',
     'wcase_c09': 'C09 · Jul 29 (Open Cycling Surge)',
     'wcase_c12': 'C12 · Aug 01 (Un-Collared #1 Hoof 96.7%)',
     'wcase_c16': 'C16 · Jul 29 (Un-Collared Milk Drop 92.0%)',
     'welfare_head_label': 'Distilled Stressor / Welfare Target',
     'welfare_res_label': 'Temporal Resolution',
     'res_daily': 'Daily Trajectory (15 Days: Jul 21–Aug 04)',
     'res_hourly': 'Hourly Trajectory (360 Hours + 90% CI)',
     'whead_composite_welfare': 'Composite Welfare Priority (0–100)',
     'whead_lameness': 'Hoof & Stall Comfort Stressor (0–100)',
     'whead_activity_surge': 'Activity / Restlessness Surge (0–100)',
     'whead_heat_strain': 'Thermal Strain Proxy (0–100)',
     'whead_rumination_drop': 'Rumination Deficit Proxy (0–100)',
     'whead_lethargy_milk': 'Bunk Lethargy & Yield Proxy (0–100)',
     'whead_rumination_min': 'Continuous Rumination (min/d or min/hr)',
     'barn_basket_strip_title': 'Barn-Basket Routine Shifts, Camera Quality & Lifecycle Safety Gate',
     'bb_entropy': 'Zone Markov Entropy',
     'bb_slot_shift': 'Favorite-Stall Shift',
     'bb_frag': 'Bout Fragmentation',
     'bb_trend3d': '3-Day Welfare Trend',
     'bb_streak': 'Consecutive Alert Days',
     'bb_cam_qual': 'Cam Cov / Coat-ID Conf',
     'bb_safe_estrus': 'Lifecycle-Gated Cycling Score',
     'bb_dnb_restless': 'DNB / Hoof Restlessness Score',
     'triple_proof_title': 'Triple-Proof Zero-Leakage Validation & 4-Block Feature Ablation',
     'proof1_title': 'Proof 1 · Out-of-Cow CV (5-Fold L2CO on C01–C10: 150 Cow-Days & 3,303 Valid Hours)',
     'proof2_title': 'Proof 2 · Future-Week Temporal Split (Train Jul 21–27 -> Test Unseen Jul 28–Aug 04)',
     'proof3_title': 'Proof 3 · Blinded 14-Day Generalization to Tag-Free Un-Collared Cows (C11–C16, n=90)',
     'pub_figs_expander': 'Publication Benchmark Figures (14-Day Teacher-Student Trajectories & Smoke/Heat Frontier)'},
    "es": {'app_title': 'BarnPulse · Revisión Matutina del Hato v2',
     'app_subtitle': 'Priorización 5:30 AM con Cámaras Sin Collar, Humo/THI y Microclima · Apoyo No Diagnóstico',
     'sidebar_title': 'Controles del Turno Matutino',
     'lang_label': 'Idioma del Equipo / Language',
     'field_mode': 'Modo Campo Alto Contraste (Con Guantes)',
     'field_mode_help': 'Tipografía más grande, bordes gruesos y alto contraste para uso con tableta en el establo.',
     'date_label': 'Fecha de Revisión Matutina',
     'quick_scenarios': 'Acceso Rápido a Escenarios',
     'scenario_0725': '25 Jul · Humo AQI 126 + Día 4 Cámaras 3D',
     'scenario_0727': '27 Jul · Pico de Calor (THI 80.9 / 84.2 int)',
     'scenario_0729': '29 Jul · Baja Leche C16 + Celo C09',
     'scenario_0802': '02 Ago · Salvaguarda DNB C08',
     'time_budget': 'Tiempo Disponible para Inspección (min)',
     'time_budget_help': 'Recorta la ruta óptima Sala + Corral según los minutos disponibles del personal.',
     'kit_label': 'Kit de Sensores en Rancho',
     'kit_full': 'Equipo Completo Investigación (Leche + THI + Tobillo + UWB + Temp + IMU 10 Hz)',
     'kit_budget': 'Kit Económico Óptimo (Leche + THI $50 + Tobillo)',
     'kit_parlor': 'Mínimo en Sala (Leche + THI $50)',
     'kit_cam': 'Solo Cámaras de Establo (25 Jul 3D Calibrado + Biomecánica + Rumia)',
     'kit_blindspot_full': 'C01-C10 llevan sensores completos (incluye proxy de rumia IMU 10 Hz); C11-C16 dependen de '
                           'leche en sala + historial (+ cámaras 25 Jul).',
     'kit_blindspot_budget': 'Kit económico: vías de pezuña/actividad y leche activas en C01-C10; sin medición directa de '
                             'temperatura interna, rumia IMU ni posición UWB.',
     'kit_blindspot_parlor': 'Mínimo en sala: depende solo de producción de leche + THI de $50; descanso, rumia y '
                             'temperatura interna son puntos ciegos.',
     'kit_blindspot_cam': '4 Cámaras 3D Calibradas (proj_mat) + Biomecánica 4K + Proxy Multimodal de Rumia cubre las 16 '
                          'vacas (C01-C16) el 25 Jul; sin leche/Temp/IMU 10 Hz.',
     'live_forecast_toggle': 'Mostrar Pronóstico en Vivo 48h (Open-Meteo)',
     'live_forecast_note': 'Pronóstico en vivo para Arlington, WI (API Open-Meteo) frente al clima histórico del estudio '
                           'Jul/Ago 2023.',
     'tab_board': '1 · Tablero 5:30 AM',
     'tab_twin': '3 · Gemelo Digital Vaca y Establo',
     'tab_roi': '4 · ROI Sensores, Métricas y Límites',
     'pipeline_strip': 'Flujo: **Datos** (4 Cámaras 14d Barn-Basket + Humo PM2.5/THI + Sala + Sensores) -> **Modelo** '
                       '(Destilación Maestro->Estudiante + Bandas Conformales) -> **Hallazgo** (Humo vs. Calor vs. Vaca + '
                       'Salvaguardas DNB) -> **Decisión** (Ruta con Presupuesto)',
     'microclimate_title': 'Microclima del Establo y Pronóstico de Carga Térmica 48h (Open-Meteo)',
     'metric_thi': 'THI Interior Ayer',
     'metric_thi_peak': 'THI Máx / Hrs >= 72',
     'metric_cbt_rec': 'Recuperación Temp. Nocturna',
     'metric_herd_shift': 'Peso del Clima del Hato',
     'metric_outlook_48h': 'THI Máx Próx. 48h',
     'metric_time_used': 'Tiempo Asignado / Límite',
     'cooling_decision_label': 'Decisión de Enfriamiento del Establo',
     'parlor_col': 'Revisiones en Sala de Ordeño (~1.5 min/vaca)',
     'pen_col': 'Recorrido Dirigido en Corral (~4.0 min/vaca)',
     'empty_queue': 'Ninguna vaca requiere revisión adicional dentro de este presupuesto de tiempo y kit.',
     'budget_cut_note': '{n} vaca(s) adicional(es) superan el límite de {budget} min y se listan abajo.',
     'inspect_cow_btn': 'Ver {cow} en Gemelo Digital',
     'lower_prio_expander': 'Menor Prioridad / Dentro de Variación Normal ({n} vacas)',
     'score_label': 'Atención',
     'weather_share': 'Clima del Hato',
     'cow_share': 'Vaca Individual',
     'conf_high': 'Confianza Alta',
     'conf_med': 'Confianza Media',
     'conf_low': 'Cobertura Baja',
     'missing_wearable_badge': 'Sin Sensor Corporal (Solo Sala/Cám)',
     'late_start_badge': 'Inicio Parcial de Sensor',
     'dnb_badge': 'SALVAGUARDA NO INSEMINAR (DNB)',
     'lockup_badge': 'Evento de Manejo / Trampa',
     'dim_pill': 'DEL {dim}',
     'repro_Pregnant': 'Gestante',
     'repro_Open': 'Vacía (Open)',
     'repro_DNB': 'DNB (No Inseminar)',
     'twin_title': 'Inspector de Gemelo Digital: Vaca y Establo',
     'select_cow': 'Seleccionar Vaca (C01-C16)',
     'twin_no_wearable': '{cow} no lleva collar/bolo/podómetro continuo (cuenta con leche en sala e historial todos los '
                         'días; 3D calibrado con 4 cámaras, biomecánica y proxy de rumia el 25 Jul).',
     'floorplan_title': 'Mapa Espacial 2D del Establo y Permanencia de Pie en Cubículo',
     'floorplan_regime': 'Filtro Térmico del Establo (UWB)',
     'regime_all': 'Las 24 horas',
     'regime_heat': 'Horas de Calor (THI >= 72)',
     'regime_cool': 'Horas Frescas (THI < 72)',
     'floorplan_source_toggle': 'Fuente Espacial (25 Jul)',
     'floorplan_source_uwb': 'Cuadrícula Espacial UWB de Collar (1 m x 1 m)',
     'floorplan_source_proj3d': '4 Cámaras proj_mat 3D Calibrado (error 0.189m)',
     'floorplan_source_cam': 'Fusión 3D Anotada de Referencia (Límite Sup.)',
     'proj3d_accuracy_note': 'Localización 3D OpenCV proj_mat_cam1..4.xml (DLT + trazado de rayos): error mediano XY 0.189 '
                             'm (multicámara 0.153 m), 94.58% acuerdo de zona en 71,681 cuadros.',
     'floorplan_unavailable': 'El mapa espacial requiere UWB (C01-C10) o cámaras del 25 Jul (16 vacas). Seleccione 25 Jul '
                              'para ver posiciones de cámara de {cow}.',
     'social_stats_title': 'Proximidad Social y Competencia en Comedero',
     'nearest_neighbor': 'Vecina Más Cercana (Mediana)',
     'social_isolation': 'Aislamiento Social (>4 m)',
     'bunk_crowding': 'Aglomeración en Comedero (<1.5 m)',
     'bunk_displacements': 'Desplazamientos Cortos en Comedero',
     'stall_standing': 'De Pie en Cubículo (Perching)',
     'feed_headdown': 'Alimentación Cabeza Abajo',
     'feed_headup': 'Inactiva Cabeza Arriba en Comedero',
     'circadian_title': 'Contrafactual Circadiano por Hora y Bandas Conformales 80% / 90% / 95%',
     'channel_select': 'Variable Horaria',
     'ch_cbt': 'Temperatura Corporal Interna (°C)',
     'ch_lying': 'Tiempo Echada (min/h)',
     'ch_stall_stand': 'De Pie en Cubículo (min/h)',
     'ch_feed_hd': 'Comiendo Cabeza Abajo (min/h)',
     'ch_trough': 'Visitas al Bebedero (/h)',
     'ch_move': 'Movimiento (m/h)',
     'ch_neck': 'Actividad de Cuello (ODBA)',
     'ch_rumination': 'Rumia IMU 10 Hz (min/h)',
     'pathways_title': 'Desglose por 5 Vías de Priorización (Señales No Diagnósticas Calibradas)',
     'cam_biomech_title': 'Biomecánica 3D Calibrada 4 Cámaras y Rumia Multimodal (25 Jul · 16 Vacas)',
     'cam_mobility_sub': 'Perfil de Confort Podal y Movilidad (No Diagnóstico · LOCO Fuera de Muestra)',
     'cam_mobility_score': 'Puntaje Prioridad Movilidad LOCO',
     'cam_mobility_rank': 'Rango Movilidad (16 Vacas)',
     'cam_stall_perch': 'De Pie Cubículo',
     'cam_lying_hesitation': 'Latencia al Echarse',
     'cam_walk_speed': 'Velocidad en Pasillo',
     'cam_back_arch': 'Índice Curvatura Dorsal 4K',
     'pen_median_lbl': 'Med. Hato',
     'cam_rum_sub': 'Proxy Horario de Rumia por Cámaras +/- IC Conformal 90% (25 Jul)',
     'cam_rum_24h_metric': 'Rumia Est. por Cámara (24h eq.)',
     'imu_rum_21h_metric': 'Maestro IMU 10 Hz (21h)',
     'nyquist_callout': 'Física de Nyquist: El video a 1 FPS (Nyquist 0.5 Hz) y 15s (0.067 Hz) produce aliasing del '
                        'masticado a 1.1-1.3 Hz (AUROC solo recorte 0.446 vs. 0.468). Destilar postura esternal y reloj '
                        'posprandial desde el IMU de 10 Hz eleva el AUROC visual a 0.714 (IC 90% +/-19.6 min/h); se '
                        'requieren >=5-10 FPS para conteo óptico directo.',
     'proof_title': 'Galería Visual de 4 Cámaras (25 Jul · Las 12 Tarjetas)',
     'proof_caption_note': 'Capturas RGB anotadas, contorno dorsal 4K y tarjetas de destilación de rumia del 25 Jul '
                           'cubriendo vacas sin collar (C11-C16) y con sensores (C01-C10).',
     'proof_filter_cow': 'Filtrar galería solo a tarjetas con {cow}',
     'cam_vs_wearable_title': 'Progresión Cámaras 3 Niveles vs. Sensores Corporales (25 Jul)',
     'roi_title': 'Simulador de ROI de Sensores, Validación Científica y Limitaciones',
     'herd_size_slider': 'Tamaño Simulado del Hato (Vacas en Ordeño)',
     'milk_price_note': 'Referencia económica: precio leche USDA AMS ($21.18/cwt = $0.467/kg en 2025; Clase III Jul 2023 '
                        '$13.77/cwt), curva de pérdida THI >= 68 de Zimbelman et al. (2009), St-Pierre et al. (2003) y '
                        'Cook et al. (2004).',
     'roi_chart_title': 'Sensibilidad de Detección vs. Costo Anualizado por Vaca en 7 Kits',
     'roi_table_title': 'Comparación de Valor Neto Anual y Retorno por Tamaño de Hato',
     'bench_title': 'Evaluación Controlada con Tasa Fija (~10%) de Falsas Alarmas en Días Normales',
     'bench_subtitle': 'Sensibilidad comparativa entre Regla Fija Simple, watchlist_v1 y BarnPulse v2 (eliminando la '
                       'dilución al perder leche de un solo canal).',
     'blinded_hoof_title': 'Validación Cegada Post-Estudio de Confort Podal y Ablación Nyquist de Rumia',
     'blinded_hoof_note': 'Los registros de recorte podal posteriores al 4 Ago (ventana <=100d: 9 positivos / 7 negativos '
                          'en 16 vacas; 4 pos / 2 neg sin collar) NUNCA se usaron en pesos ni umbrales — solo validación '
                          'retrospectiva no diagnóstica.',
     'retro_title': 'Concordancia Retrospectiva con Registros Posteriores al 4 Ago (Solo Validación)',
     'retro_note': 'Los registros posteriores al 4 Ago (recortes de pezuña, notas de sala, desechos) NUNCA se usaron como '
                   'variables. Se muestran solo como validación retrospectiva no diagnóstica.',
     'limits_title': 'Restricciones Transparentes, Limitaciones y Ética',
     'limits_items': ['**Cohorte y Ventana:** 16 vacas Holstein durante 15 días (21 Jul–4 Ago 2023) en un establo; '
                      'requiere validación comercial multi-rancho.',
                      '**Física Honesta de Cámaras y Cobertura:** Solo C01–C10 llevan sensores en entrenamiento; el '
                      'seguimiento 14d muestrea cada 240s (cobertura activa 93.2%, conf. ID 0.677) y el conteo óptico '
                      'directo requiere >=5–10 FPS.',
                      '**Solo Cámaras vs. Cámaras + Leche en Sala:** Solo cámaras (`welfare_camera_14d`, 172.7% ROI) capta '
                      'confort podal, inquietud y cambios de rutina sin medidor de leche (`AUROC=0.672` vs caídas de '
                      'leche); sumar leche en sala (`welfare_camera_milk_14d`) eleva el ROI a 398.4%.',
                      '**Alcance No Diagnóstico:** BarnPulse genera proxies conductuales de bienestar y rutas físicas de '
                      "inspección ('Recorrido Corral', 'Sala', 'Enfriamiento') y nunca emite diagnósticos clínicos "
                      'veterinarios.',
                      '**Estrictamente Causal y Cero Fuga:** La Etapa 2 usa cero sensores corporales en inferencia; todas '
                      'las métricas usan días previos (`< fecha`), CV fuera de vaca (L2CO), corte temporal y validación '
                      'cegada en C11–C16.'],
     'col_cow': 'Vaca',
     'col_score': 'Puntaje',
     'col_route': 'Ruta',
     'col_conf': 'Confianza',
     'col_why': 'Motivo de Aviso',
     'col_action': 'Revisión Sugerida',
     'route_PARLOR_CHECK': 'Sala de Ordeño',
     'route_PEN_WALK': 'Recorrido Corral',
     'route_ROUTINE_MONITOR': 'Monitorear',
     'route_BARN_COOLING': 'Enfriamiento Establo',
     'scenario_0803': '03 Ago · C08 Rumia 151m + DNB',
     'cam_vs_wearable_note': 'Pasar de votos 2D crudos a calibración 3D OpenCV proj_mat eleva el F1 macro de 5 clases '
                             '(0.669 -> 0.731 en vacas con collar, Echada 0.989, De Pie Cubículo 0.959; 0.660 -> 0.709 en '
                             'C11-C16 sin collar donde sensores = 0%), frente al límite superior 3D anotado (0.791).',
     'roi_not_estimated': 'No est. (mejor caso)',
     'roi_cam_note': 'La fila Cámaras + 3D muestra sensibilidad y costo de referencia; el ROI neto no se estima porque la '
                     'referencia visual cubre solo el 25 Jul e incluye el límite superior anotado.',
     'retro_cam_col': 'Atención Cám 25 Jul',
     'tab_welfare': '2 · Destilación Sin Collar (14d)',
     'kit_welfare_milk': 'Cámaras de Bienestar Sin Collar + Leche en Sala · 14 Días — 398% ROI',
     'kit_welfare_cam': 'Solo Cámaras de Bienestar Sin Collar · 14 Días — 100% Libre de Sensores',
     'kit_blindspot_welfare_milk': 'Cero collares/correas en las 16 vacas durante los 15 días (21 Jul–04 Ago): destilación '
                                   'visual Barn-Basket + humo/THI + historial USDA 840 + leche en sala ($19.83/vaca/año, '
                                   '398.4% ROI).',
     'kit_blindspot_welfare_cam': '100% sin sensores corporales ni leche en inferencia (16 vacas, 21 Jul–04 Ago): cámaras '
                                  '+ rutinas Barn-Basket + humo/clima + ciclo productivo (nunca asigna Sala; 172.7% ROI).',
     'zero_collar_badge': 'Cámara 14d Sin Collar',
     'pregnant_no_estrus_badge': 'GESTANTE (NO INSEMINAR)',
     'scenario_0724_smoke': '24 Jul · Humo Incendios (PM2.5 51.3 / AQI 114)',
     'scenario_0801_c12': '01 Ago · Alerta Podal C12 Sin Collar',
     'boundary_date_note': 'Los kits con sensores requieren >=1 día previo (22 Jul–03 Ago); ajustando de {sel} a {act}. '
                           'Elija un kit de Cámaras Sin Collar 14d para explorar los 15 días (21 Jul–04 Ago).',
     'metric_smoke_aqi': 'Humo PM2.5 / US AQI',
     'metric_smoke_heat_attr': 'Humo / Calor / Vaca',
     'metric_fc48_risk': 'Riesgo Hato 48h en Vivo',
     'smoke_banner_label': 'Alerta de Humo por Incendios Forestales',
     'smoke_banner_text': 'Carga elevada de partículas de humo (PM2.5 máx {pm25:.1f} µg/m³, US AQI {aqi}): '
                          '{smoke_pct:.1f}% del cambio atribuido a humo + {heat_pct:.1f}% a calor. Minimizar traslados '
                          'exigentes y sostener ventilación cruzada.',
     'smoke_forecast_expander': 'Atribución de 15 Días Humo (PM2.5 / AQI) vs. Calor y Pronóstico de Vulnerabilidad 48h en '
                                'Vivo',
     'fc48_table_title': 'Vacas Más Vulnerables en las Próximas 48 Horas (Clima y Aire en Vivo · Arlington, WI)',
     'welfare_tab_title': "Destilación Etapa 2 por Cámaras Sin Collar 'Barn-Basket' (16 Vacas × 15 Días)",
     'welfare_tab_intro': 'El Maestro Etapa 1 con sensores completos (T° interna + IMU 10 Hz + Tobillo + UWB + Barómetro '
                          'en C01–C10) entrena un Estudiante Etapa 2 por cámaras 100% sin collares para las 16 vacas '
                          '(incluidas C11–C16) usando seguimiento 3D, secuencias Barn-Basket, humo/clima y priors '
                          'genéticos/ciclo USDA 840.',
     'welfare_case_jumps': 'Casos Destacados de Destilación:',
     'wcase_c08': 'C08 · 03 Ago (Inquietud DNB + Rumia 151m)',
     'wcase_c09': 'C09 · 29 Jul (Actividad / Celo Vacía)',
     'wcase_c12': 'C12 · 01 Ago (#1 Confort Podal Sin Collar 96.7%)',
     'wcase_c16': 'C16 · 29 Jul (Baja Leche Sin Collar 92.0%)',
     'welfare_head_label': 'Indicador de Bienestar / Estrés Destilado',
     'welfare_res_label': 'Resolución Temporal',
     'res_daily': 'Trayectoria Diaria (15 Días: 21 Jul–04 Ago)',
     'res_hourly': 'Trayectoria Horaria (360 Horas + IC 90%)',
     'whead_composite_welfare': 'Prioridad Compuesta de Bienestar (0–100)',
     'whead_lameness': 'Estrés de Confort Podal y Cubículo (0–100)',
     'whead_activity_surge': 'Aumento de Actividad / Inquietud (0–100)',
     'whead_heat_strain': 'Proxy de Carga Térmica (0–100)',
     'whead_rumination_drop': 'Proxy de Déficit de Rumia (0–100)',
     'whead_lethargy_milk': 'Proxy de Letargo en Comedero y Leche (0–100)',
     'whead_rumination_min': 'Rumia Continua (min/d o min/h)',
     'barn_basket_strip_title': 'Cambios de Rutina Barn-Basket, Calidad Visual y Salvaguarda Reproductiva',
     'bb_entropy': 'Entropía Markov de Zonas',
     'bb_slot_shift': 'Cambio de Cubículo Favorito',
     'bb_frag': 'Fragmentación de Episodios',
     'bb_trend3d': 'Tendencia 3 Días',
     'bb_streak': 'Días Seguidos en Alerta',
     'bb_cam_qual': 'Cob. Cám / Conf. Pelaje',
     'bb_safe_estrus': 'Puntaje Celo Seguro (Ciclo)',
     'bb_dnb_restless': 'Inquietud DNB / Pezuña',
     'triple_proof_title': 'Validación Triple Cero-Fuga y Ablación Incremental de 4 Bloques',
     'proof1_title': 'Prueba 1 · Validación Fuera de Vaca (5-Fold L2CO en C01–C10: 150 Vaca-Días y 3,303 Horas)',
     'proof2_title': 'Prueba 2 · Corte Temporal Semana Futura (Entrena 21–27 Jul -> Prueba 28 Jul–04 Ago)',
     'proof3_title': 'Prueba 3 · Generalización Cegada 14 Días en Vacas Sin Collar (C11–C16, n=90)',
     'pub_figs_expander': 'Figuras Científicas de Referencia (Trayectorias 14 Días Maestro-Estudiante y Frontera Humo/ROI)'},
}


def t(lang: str, key: str, **kwargs) -> str:
    """Look up localized UI text and safely format optional placeholders."""
    bucket = STRINGS.get(lang, STRINGS["en"])
    val = bucket.get(key, STRINGS["en"].get(key, key))
    if isinstance(val, str) and kwargs:
        return val.format(**kwargs)
    return val
