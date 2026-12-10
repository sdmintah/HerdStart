# BarnPulse v2: camera-first welfare model

Built by our team as part of the HerdStart entry (CDA Precision & Digital Agriculture
Hackathon 2026). The full walkthrough is in
[docs/barnpulse_v2_walkthrough.md](docs/barnpulse_v2_walkthrough.md).

The idea: on the cows that wear sensors, a **teacher** model scores welfare from the full sensor
set (`src/stage1_sensor_teacher.py`). A camera-only **student** then learns to reproduce that score
(`src/welfare_camera_student.py`), using cow positions from the overhead cameras
(`src/camera_14day_extractor.py`, `src/camera_lameness_rumination.py`) plus weather, smoke and herd
context (`src/external_context.py`, `src/exogenous_genetic_priors.py`).

## Status

The student learns the sensor score well (AUROC about 0.80–0.92 when whole cows or the later
week are held out). On its own it still catches only 10–27% of simulated problem days at a 10%
false-alarm rate. Ordinary cameras can't see body temperature, which is why we propose infrared
cameras as the next step. The numbers are in `outputs/benchmarks/`.

## Running it

```bash
pip install -r requirements.txt          # plus ultralytics for the camera step
# MmCows data goes in data/raw/mmcows/ (inside this folder)
# The dataset's trained camera weights go in work/camera_models/trained_models/

# Wave 1A: camera features, one SLURM job per day (submit from this folder)
sbatch scripts/run_gpu_14day.sbatch
# Wave 1B: weather, smoke and herd priors (--fetch needs internet)
python src/exogenous_genetic_priors.py --fetch
python src/exogenous_genetic_priors.py --process
# Wave 1C: sensor teacher
python src/stage1_sensor_teacher.py
# Wave 2: camera student, benchmarks and app data
python src/welfare_camera_student.py
python analysis/evaluate_and_export.py
# App
streamlit run app/app.py
```

The order follows the waves in the walkthrough. Intermediate files are written to `work/` and
aren't included in the repo. This copy hasn't been re-run since the paths were made relative, so
check each script's `--help` first.
