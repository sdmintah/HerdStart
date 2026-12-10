"""Build 16-cow Jul 25 vision benchmark, 4-camera proof strip, and external weather/econ outputs.

Usage:
  1. External public data (needs outbound HTTPS to Open-Meteo):
     python analysis/build_vision_and_external.py --external   (needs internet access)
  2. Heavy 16-cow vision + image rendering (run as a batch job):
     python analysis/build_vision_and_external.py --vision
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import camera_lameness_rumination as clr  # noqa: E402
import external_context as ec  # noqa: E402
import vision_benchmark as vb  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--external", action="store_true", help="Fetch Open-Meteo and build external weather/econ JSON+CSV")
    parser.add_argument("--vision", action="store_true", help="Run Jul 25 16-cow 3-tier vision benchmark and render merged proof strip")
    parser.add_argument("--biomech", action="store_true", help="Also re-run full 4K camera lameness biomechanics & cross-modal rumination pipeline")
    args = parser.parse_args()
    if not args.external and not args.vision and not args.biomech:
        args.external = True
        args.vision = True

    raw_root = ROOT / "data" / "raw" / "mmcows"
    proc_dir = ROOT / "data" / "processed"
    proc_ve = proc_dir / "vision_external"
    app_dir = ROOT / "data" / "app"

    if args.external:
        print("[external] Fetching Open-Meteo Archive & Live 48h Forecast + literature/USDA econ...")
        weather_df, payload = ec.run_external_pipeline(
            thi_csv_path=raw_root / "sensor_data" / "main_data" / "thi" / "average.csv",
            app_data_dir=app_dir,
            processed_dir=proc_ve,
        )
        print(f"[external] weather_hourly_archive_and_forecast.csv: {len(weather_df)} rows")
        print("[external] Weather validation:", json.dumps(payload["weather_validation"], indent=2))

    if args.biomech:
        print("[biomech] Running 4K camera lameness biomechanics & cross-modal rumination pipeline...")
        clr.build_camera_lameness_and_rumination(raw_root=raw_root, proc_dir=proc_dir, app_dir=app_dir)

    if args.vision:
        print("[vision] Running 16-cow Jul 25 3-tier benchmark (Camera Raw -> Calibrated Proj3D -> 3D Fusion vs Wearable)...")
        res = vb.run_vision_benchmark(
            raw_root=raw_root,
            out_proc_dir=proc_ve,
            out_app_dir=app_dir,
        )
        bench = res["bench_df"]
        print("\n=== Jul 25 Vision vs Wearable Benchmark (macro & key classes) ===")
        show = bench[bench["behavior"].isin(["lying", "standing", "stall_standing", "feeding", "feeding_head_up", "feeding_head_down", "drinking", "walking", "macro_avg_5class"])]
        print(show[["fold", "modality", "behavior", "precision", "recall", "f1", "daily_mae_min", "coverage_pct"]].to_string(index=False))

        print("\n[vision] Rendering 4-camera visual proof strip (< 120 KB JPEGs)...")
        manifest = vb.render_visual_proof_strip(
            raw_root=raw_root,
            app_data_dir=app_dir,
            df_frames=res["df_frames"],
            thi_csv_path=raw_root / "sensor_data" / "main_data" / "thi" / "average.csv",
        )
        print(f"[vision] Rendered {len(manifest)} proof cards in {app_dir / 'visual_proof'}:")
        for c in manifest:
            print(f"  - {c['filename']} ({c['size_kb']} KB) | cows={c['cows_detected_count']} | uncollared={c['uncollared_detected']}")


if __name__ == "__main__":
    main()
