# HerdStart

*HerdStart gives you a head start: precision care for the herd.*

> 🥈 **2nd place, Livestock & Animal Systems track**, CDA Precision & Digital Agriculture Hackathon 2026

[![HerdStart on a phone and a tablet](docs/img/mockup.png)](demo/phone_mockup.html)

*The HerdStart app on a phone and a tablet, using real MmCows values for 27 July 2023.*

HerdStart is our team's entry to the Livestock track of the 2026 Precision & Digital Agriculture
Hackathon, run by the Center for Digital Agriculture at the University of Illinois (13–15 November
2026, Champaign). This repo has the analysis code, the small result tables and figures, and the
prototype phone app.

## Team

- Mauro Martinez
- John Enriquez
- Emine Senkardesler
- Samuel Mintah ([sdmintah](https://github.com/sdmintah))

## The hackathon and the challenge

The Livestock & Animal Systems track had two challenges. We took Challenge 1: *turn multimodal
dairy-cow data into actionable monitoring*. The rules were that the challenge dataset had to be the
main input, every model needed a defensible baseline and an honest estimate of uncertainty,
train/test splits had to be by animal and by time so nothing leaks, and no clinical diagnoses could
be claimed. Projects were judged on agricultural impact, technical work, feasibility, usability,
creativity and the demo.

## The data

The challenge used [MmCows](https://huggingface.co/datasets/neis-lab/mmcows) (Vu et al., NeurIPS
2024 Datasets and Benchmarks, CC BY-NC-SA 4.0). It follows 16 dairy cows in one pen for 14 days
(21 July – 4 August 2023):

- wearables on cows 1–10 only: a neck collar with a motion sensor and UWB location tag, an ankle
  sensor that records lying, and a rumen bolus for core body temperature;
- barn temperature and humidity (from which the temperature-humidity index, THI, is computed) and
  outdoor weather;
- daily milk yield and health records for all 16 cows;
- four overhead cameras, plus one day (25 July) with cow identity and behaviour labelled by hand.

The dataset is not in this repo. Please get it from the link above and respect its licence.

## The problem we went after

A dairy farmer's two questions are "is anything wrong with my cows?" and "is the heat costing me
milk?". Wearable systems answer the first question with a lot of alerts, each sensor in its own app,
and the farmer still ends up walking the barn. With one labelled day and 14 days of data, we also
wanted to be careful about what the data can and cannot support.

So the work does three things:

1. Turn the raw sensors into a minute-by-minute record of what each cow was doing, then a daily
   summary per cow.
2. Measure how heat affects body temperature, behaviour and milk, for the herd and for each cow.
3. Turn that into a short daily list of cows worth a look, with a plain reason for each, and test
   whether the list is any better than simple baselines.

## What we built

![Workflow from sensor data to farm decisions](results/12_workflow_diagram.png)

*From sensors to decisions. This diagram was drawn before the evaluation: the next-day milk forecast
in the outputs column turned out not to beat "same as yesterday" (see the findings below).*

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
| 23–24 | Camera-only pipeline on all days, and a test of whether cameras can stand in for wearables |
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
the 2-minute demo film. `docs/story_output.md` explains the product idea.

## What we found

The short version (16 cows, 14 days, so a pilot, not a field trial). The plots and sources are in
[docs/RESULTS.md](docs/RESULTS.md).

- **Heat costs milk.** Each extra point of daily barn THI went with about 0.095 kg less milk per cow
  the next day (95% CI 0.037–0.153 kg).
- **Some cows feel the heat more.** C04, C05 and C09 came out as the most heat-sensitive, though the
  ranking is uncertain.
- **Cow alerts are for welfare, not for predicting milk drops.** Cow-level flags didn't predict which
  cow's milk would drop, so milk loss is handled as a herd-level heat problem.
- **The watchlist is strong on illness and heats, weak on lameness.** In simulated tests it caught
  all moderate illness-like and oestrus-like days but only 15% of lameness-like days.
- **Cameras are close but not a replacement yet.** They read lying and feeding well, but without body
  temperature they caught about half of the illness-like days (51%, against 100% with wearables).

## Limitations

- 16 cows, one pen, one summer fortnight, and only 10 cows with wearables. None of these results
  have been checked on another farm.
- Behaviour labels exist for a single day, so the behaviour model has only been checked on that day.
- The problem scenarios in steps 22 and 24 are simulated changes with effect sizes we assumed.
- The money figures in the app are estimates built on stated assumptions, and the 1,000-cow
  figures scale up per-cow numbers.
- Nothing here diagnoses disease. A flag means "worth a look".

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
results/        outputs and figures, each named after the step that made it (NN_*)
demo/           phone mockups and the demo film (open in a browser)
docs/           product notes
```

Large intermediate tables (`.parquet`), camera frames, trained models and logs are not included.

## Credits

- MmCows dataset: Vu et al., NeurIPS 2024 Datasets and Benchmarks Track,
  <https://huggingface.co/datasets/neis-lab/mmcows> (CC BY-NC-SA 4.0).
- The watchlist model in `scripts/lib/` was written by Emine Senkardesler.
