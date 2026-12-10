# HerdStart

*HerdStart gives you a head start: precision care for the herd.*

> 🥈 **2nd place, Livestock & Animal Systems track**, CDA Precision & Digital Agriculture Hackathon 2026

[![HerdStart on a phone and a tablet](docs/img/mockup.png)](demo/phone_mockup.html)

*The HerdStart app on a phone and a tablet, using real MmCows values for 27 July 2023.*

**HerdStart** is a dairy-herd monitoring system built at the Center for Digital Agriculture's
Precision & Digital Agriculture Hackathon (University of Illinois, 13–15 November 2026). It takes raw
data from wearables, barn cameras and milk meters on 16 cows and turns it into a short morning list
of which cows need a look and why, plus a herd-level warning when heat is about to cost milk.
It's delivered as a phone app for the farmer.

## My role

This was a four-person team project. I built:

- **The analysis pipeline** (`scripts/`, steps 00–28): ingesting about 14 days of multi-sensor data
  (neck motion and location, ankle lying sensor, rumen body temperature, barn climate, milk,
  overhead video), building per-minute and per-cow-day tables, the behaviour classifier, the heat
  models, the evaluations and the camera-vs-wearable comparison. The steps run as SLURM job arrays,
  with GPU jobs for the vision steps.
- **The HerdStart app** (`scripts/16_app.py`): a phone-first Streamlit app with the morning cow
  list, cow cards, heat and milk-money views, a breeding plan and an AI chat assistant. It has a
  desktop layout and a headless test that opens every screen.

The watchlist model (`scripts/lib/`) and the camera-first welfare model (`barnpulse/`) were built
together by the team, and I wired the watchlist into the pipeline.

**Tools:** Python (pandas, NumPy, scikit-learn, SciPy, statsmodels), PyTorch, YOLOv8
(ultralytics), ViTPose (transformers), Streamlit, Plotly, the Anthropic API, and SLURM on an HPC
cluster.

## Key results

From 16 cows over 14 days, so a pilot, not a field trial. Plots and sources are in
[docs/RESULTS.md](docs/RESULTS.md).

| Question | Result |
| --- | --- |
| Can behaviour be read from wearables? | **96% accuracy** on cows the model never saw (macro F1 0.78; always guessing the commonest behaviour gets 51%) |
| Does heat cost milk? | **About 0.095 kg less milk per cow the next day per point of barn THI** (95% CI 0.037–0.153) |
| Does the morning watchlist catch problems? | Caught **all** simulated illness-like and oestrus-like days at a 10% false-alarm rate, but only 15% of lameness-like days |
| Can cameras replace wearables? | **Not yet.** Without body temperature, cameras caught 51% of illness-like days vs 100% with wearables, which is why we propose infrared cameras |
| Can single-cow milk drops be predicted? | **No.** Cow-level flags were near chance (AUC 0.54), and the next-day milk forecast didn't beat "same as yesterday", so milk loss is handled as a herd-level heat problem |

The behaviour classifier was tested on cows it never saw, and the watchlist and forecasts use only
earlier days, so nothing is scored on the data it learned from.

## Why cameras

Most proposals for better herd monitoring add another wearable. Each one has to be bought, fitted,
charged and replaced, and few farms will put them on every cow. Our pitch was the opposite: use
the cameras the barn already has, let the wearables teach a camera model once, and add infrared
cameras to cover body temperature, the one thing ordinary cameras can't see.

## Running it

Run everything from the repo folder, with the conda environment active. The scripts find their
files relative to the repo, and the SLURM jobs write their logs to `logs/`. Put the MmCows data
in `mmcows/` inside the repo (step 00a does this).

```bash
bash to_share.sh && conda activate herdstat   # create and activate the environment (environment.yml)
mkdir -p logs
sbatch scripts/00a_download_core.sh           # get the dataset (needs internet)
sbatch scripts/01_unzip_core.sh
bash scripts/15_submit_pipeline.sh            # submits steps 03-14 as SLURM job arrays
sbatch scripts/21_watchlist.sh                # watchlist (steps 21-22)
bash scripts/16_run_app.sh                    # start the phone app at http://localhost:8501
```

Steps 17–19 and 23–28 have their own `.sh` launchers. Steps 18 and 23 need a GPU and the
`herdstat-gpu` environment (`environment_gpu.yml`). Downloads (00a, 00b, 25, 27) need internet
access. The `#SBATCH` lines ask only for cores, memory and time, so add your cluster's partition or
account options if it needs them. To use a Python other than the active one, set `PYTHON=/path/to/python`.
The chat assistant in the app needs an `ANTHROPIC_API_KEY`. Everything else works without it.

## Layout

```text
scripts/        numbered analysis steps, launchers, and the app
scripts/lib/    shared watchlist and data-loading code used by steps 21-22
barnpulse/      camera-first welfare model (BarnPulse v2), with its own README and requirements
results/        outputs and figures, each named after the step that made it (NN_*)
demo/           phone mockups and the demo film (open in a browser)
docs/           full results with plots (RESULTS.md) and product notes
```

Large intermediate tables (`.parquet`), camera frames, trained models and logs are not included.

## Team and credits

- Team: Mauro Martinez, John Enriquez, Emine Senkardesler and Samuel Mintah
  ([sdmintah](https://github.com/sdmintah)).
- MmCows dataset: Vu et al., NeurIPS 2024 Datasets and Benchmarks Track,
  <https://huggingface.co/datasets/neis-lab/mmcows> (CC BY-NC-SA 4.0). The data isn't included here.
