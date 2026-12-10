"""Build all enriched multimodal features & print comprehensive audit."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from multimodal_features import build_all_enriched_features  # noqa: E402


def main() -> None:
    t0 = time.time()
    summary = build_all_enriched_features(max_workers=4)
    dt = time.time() - t0
    print(f"=== BUILD COMPLETE in {dt:.1f}s ===")

    print("\n--- OUTPUT FILES & SHAPES ---")
    for name, path in summary["outputs"].items():
        shape = summary["shapes"].get(name)
        print(f"{name}: {path} | shape={shape}")

    print("\n--- COLUMNS ---")
    for name, cols in summary["columns"].items():
        print(f"{name} ({len(cols)}): {cols}")

    print("\n--- CBT & THI AUDIT ---")
    print("C09 raw CBT glitches outside [35, 42] filtered:", summary["cbt_c09_glitches_filtered"])
    print("THI stats & max(|thi_nrc - thi|):", summary["thi_and_table_stats"])

    print("\n--- JUL 25 VALIDATION: STALL STANDING ---")
    print(json.dumps(summary["jul25_validation"]["stall_standing_jul25"], indent=2))

    print("\n--- JUL 25 VALIDATION: FEED HEAD-DOWN (4) vs HEAD-UP (3) ---")
    print(json.dumps(summary["jul25_validation"]["feed_headdown_jul25"], indent=2))
    print("Weights:", json.dumps(summary["jul25_validation"]["learned_feed_posture_weights"], indent=2))

    print("\n--- SOCIAL & BUNK DISPLACEMENT AUDIT ---")
    print(json.dumps(summary["social_proximity_audit"], indent=2))

    print("\n--- ESTIMATED CUD-CHEWING / IMU RUMINATION PROXY AUDIT ---")
    ira = summary["imu_rumination_audit"]
    print(
        f"Hourly matched rows: {ira['hourly_matched_rows']} | "
        f"Daily wearable rows non-null: {ira['daily_wearable_rows_nonnull']} | "
        f"Full days (cov >= 0.85): {ira['full_day_count_cov_ge_085']}"
    )
    print(
        f"Full-day daily rumination proxy range: {ira['full_day_daily_min_range']} min/d | "
        f"mean={ira['full_day_mean_min']} min/d, median={ira['full_day_median_min']} min/d"
    )
    print("Jul 25 specificity & leakage audit:", json.dumps(ira["jul25_modal_leakage_audit"], indent=2))
    print("Teacher validation JSON summary:", json.dumps(ira["teacher_validation_json"], indent=2))
    print("Heat-wave afternoon rumination proxy stats:", json.dumps(ira["heat_wave_afternoon_audit"], indent=2))
    print("\nC01 Late-Jul / Early-Aug Rumination Proxy & Yield Shift (Jul 26 - Aug 03, non-diagnostic monitoring):")
    print(pd.DataFrame(ira["c01_late_july_early_aug_rumination_trajectory"]).to_string(index=False))
    print("\nLowest 5 full cow-days (Estimated Cud-Chewing / Rumination Proxy):")
    print(pd.DataFrame(ira["lowest_full_days"]).to_string(index=False))

    print("\n--- LIFECYCLE CONTEXT VERIFICATION ---")
    lc = pd.read_csv(summary["outputs"]["lifecycle_context"])
    for cow in ["C08", "C09", "C12", "C15", "C16"]:
        sub = lc[lc["cow"] == cow]
        print(f"Cow {cow}:")
        print(
            sub[
                [
                    "date", "dim", "milk_dim", "dim_matches_milk_flag", "repro_status",
                    "dnb_flag", "days_since_last_bred", "prior_lame_count",
                    "prior_sole_fracture_flag", "prior_mastitis_count",
                    "prior_ketosis_flag", "lockup_event_today",
                ]
            ].iloc[[0, 3, 10, 14]].to_string(index=False)
        )

    print("\n--- LOCKUP EVENTS IN STUDY ---")
    print(lc[lc["lockup_flag_today"] == 1][["cow", "date", "lockup_event_today"]].to_string(index=False))

    print("\n--- POST-STUDY VALIDATION OUTCOMES CHECK ---")
    po = pd.read_csv(summary["outputs"]["post_study_outcomes"])
    assert (po["event_date"] > "2023-08-04").all(), "Post-study outcome date leakage!"
    assert (po["VALIDATION_ONLY_DO_NOT_USE_AS_FEATURE"] == True).all(), "Missing validation guard flag!"
    print("All post_study_outcomes rows verified > 2023-08-04 with VALIDATION_ONLY_DO_NOT_USE_AS_FEATURE=True")
    print(po[po["outcome_category"].isin(["hoof_trim", "cull", "mastitis", "lameness"])].to_string(index=False))


if __name__ == "__main__":
    main()
