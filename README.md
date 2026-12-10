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

## The problem: one more sensor

<img src="docs/img/sensor_cow.png" alt="A dairy cow fitted with several wearable sensors" width="480">

*Where wearables are heading: a cow carrying several devices at once.*

Most answers to "how do we monitor cows better?" add another device: a collar, an ankle tag, a
bolus, an ear tag. In MmCows, ten of the cows already wear three each. Every one has to be bought, fitted,
charged, cleaned and replaced when it breaks or falls off, each one sends its own alerts, and most
farms will not put them on every cow. Keep going and the photo above is the cow in a few years.

A dairy farmer's two questions are "is anything wrong with my cows?" and "is the heat costing me
milk?". Piling on wearables answers the first question with a flood of alerts, and the farmer still
ends up walking the barn. With one labelled day and 14 days of data, we also wanted to be careful
about what the data can and cannot support.

## Our approach: let the cameras do the work

The barn already has cameras, and a camera sees every cow without anything being put on her. So we
asked how much of the wearables' job cameras could take over. The idea is to use the wearables
once, as a teacher, and then let the cameras carry on:

1. **Teacher.** On the collared cows, a model scores daily and hourly welfare (lameness-like and
   activity changes) from the full sensor set.
2. **Student.** A camera-only model learns to reproduce that score from what the cameras see:
   cows found with the dataset's own YOLOv8 detector, placed in the barn in 3D from the camera
   calibration, and turned into routine features (where each cow spends her time, perching, bunk
   and water visits). Milk records, barn THI, outdoor weather and wildfire smoke are added as
   context.
3. **Later.** Once trained, the student only needs the cameras, so it can cover cows that never wore
   a sensor.

We built this camera-first model as a team and called it BarnPulse v2. The code is in
[`barnpulse/`](barnpulse/), and [the walkthrough](barnpulse/docs/barnpulse_v2_walkthrough.md) has
the details.

**Where it stands.** The camera student does learn the sensor score: AUROC about 0.80–0.92 in
the tests that held out whole cows or the later week, and lower on the six cows that never wore
sensors (`barnpulse/outputs/benchmarks/`). Spotting a specific problem from cameras alone is still
weak. In the simulated tests (moderate severity, 10% false-alarm rate) it caught only 10–27% of
problem days, depending on the problem. The high catch rates in our slides (49–100%) came from the
full research rig, wearables plus cameras, not from cameras alone. Our own test (steps 23–24) gives
the same answer: cameras read lying and feeding well, but they can't see body temperature, which is
what gives away an illness.

**What we propose.** Swap the wearables for cameras, and use infrared (thermal) cameras so the
camera also measures body temperature, the gap that limited the test above.

## What HerdStart does

The analysis pipeline does three things:

1. Turn the raw sensors into a minute-by-minute record of what each cow was doing, then a daily
   summary per cow.
2. Measure how heat affects body temperature, behaviour and milk, for the herd and for each cow.
3. Turn that into a short daily list of cows worth a look, with a plain reason for each, and test
   whether the list is any better than simple baselines.

The step-by-step scripts and the app are described in [docs/PIPELINE.md](docs/PIPELINE.md).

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
  This was a test, and its limitation is why we propose infrared cameras.

## Limitations

- 16 cows, one pen, one summer fortnight, and only 10 cows with wearables. None of these results
  have been checked on another farm.
- Behaviour labels exist for a single day, so the behaviour model has only been checked on that day.
- The problem scenarios in steps 22 and 24 (and in `barnpulse/`) are simulated changes with effect
  sizes we assumed.
- Ordinary cameras can't measure body temperature, so a camera-only system misses most
  illness-like days. Infrared cameras are our proposed fix, and we haven't tested them.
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
barnpulse/      camera-first welfare model (BarnPulse v2), with its own README and requirements
results/        outputs and figures, each named after the step that made it (NN_*)
demo/           phone mockups and the demo film (open in a browser)
docs/           step-by-step pipeline and app (PIPELINE.md), full results (RESULTS.md), product notes
```

Large intermediate tables (`.parquet`), camera frames, trained models and logs are not included.

## Credits

- MmCows dataset: Vu et al., NeurIPS 2024 Datasets and Benchmarks Track,
  <https://huggingface.co/datasets/neis-lab/mmcows> (CC BY-NC-SA 4.0).
- The watchlist model (`scripts/lib/`) and BarnPulse v2 (`barnpulse/`) were built by the whole team.
