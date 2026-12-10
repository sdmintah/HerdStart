# HerdStart: full results

Back to the [README](../README.md). Every number here comes from a file in `results/`. With 16 cows and 14 days, treat these as a pilot, not a field trial.

## The study period

The fortnight had several hot spells. Barn THI rose well above 72 most afternoons and dropped back at
night, and the cows' body temperatures followed the same daily rhythm.

![Barn THI and core body temperature over the study](../results/06_fig_thi_cbt.png)

*Top: barn THI, with reference lines at 68 and 72. Bottom: core body temperature of cows C01–C10.*

## Heat costs milk the next day

Each extra point of daily mean barn THI went with about 0.095 kg less milk per cow the next day
(95% CI 0.037–0.153 kg, p = 0.001; each cow compared with herself, 208 cow-days, all 16 cows).
Source: `results/13_milk_heat_model.csv`.

On hot days (THI ≥ 72) the barn stayed hotter all day and night, and the cows' body temperature
peaked in the early evening.

![Barn THI, body temperature and lying by hour on hot and cooler days](../results/13_fig_timing.png)

*Hour-by-hour averages on hot days (red) and cooler days (blue).*

Outdoor weather tracked barn THI closely (hourly r = 0.99), so an outdoor forecast can warn of a
hot barn a day ahead.

![Barn vs outdoor THI and a day-ahead heat rule](../results/11_fig_weather.png)

## Cows differ in how they handle heat

C04, C05 and C09 ranked as the most heat-sensitive, but the bootstrap intervals on the ranks overlap
a lot, so this is a shortlist, not a firm order. Source: `results/06_hsi_ranking.csv`.

![Heat Sensitivity Index per cow with rank ranges](../results/06_fig_hsi.png)

![Per-cow response to THI for each measure](../results/06_fig_slopes.png)

*Each cow's slope against THI for body temperature, night body temperature, lying, feeding and
milk, with 90% day-bootstrap intervals.*

When it was hot, cows spent more time near the water troughs: about 2.7 more minutes a day per point
of THI (90% CI 1.6–3.5). We expected them to bunch together as well, but the distance between
neighbours rose slightly with THI instead, and that interval includes zero.

![Pen map, cow spacing and water-zone time against THI](../results/10_fig_location_heat.png)

## Behaviour can be read from the wearables

Trained on one labelled day and tested on cows it had not seen, the classifier using all sensors
reached 96% accuracy (macro F1 0.78). Location alone already gave 93%. A model that always guesses
the most common behaviour gets 51%. Source: `results/04_sensor_set_comparison.csv`.

## Cow flags are for welfare, not for predicting milk drops

Cow-level sensor flags did not predict which cow's milk would drop. The AUC was 0.54 for raw
next-day drops, close to chance, while barn THI alone did better (0.66). So the app treats milk loss
as a herd-level heat problem and uses cow alerts for welfare and heat strain.
Source: `results/08_early_warning_eval.csv`.

![Cow-specific flags after removing herd-wide changes](../results/07_fig_priority_heatmap.png)

*Flags per cow per day, after removing what the whole herd did. Orange columns mark herd-wide
events.*

Milk forecasts did not beat "same as yesterday" either. Every model we tried had a slightly larger
error than simply carrying yesterday's milk forward. Source: `results/08_milk_forecast_eval.csv`.

![Next-day milk forecast error by model](../results/08_fig_forecast.png)

## The watchlist catches some problems well, lameness poorly

At the same false-alarm rate (10% of normal cow-days), the all-sensor watchlist caught 100% of
simulated moderate illness-like days and 100% of oestrus-like days, but only 15% of lameness-like
days. These are simulated changes added to real data, not real cases.
Source: `results/22_watchlist_eval_report.txt`.

![Problem days caught by each sensor set at the same false-alarm rate](../results/22_fig_detection_by_sensor_set.png)

A separate lameness score from behaviour (step 17) looks for longer lying, fewer bouts and less
walking. It hasn't been checked against real lameness, since the dataset has no lameness scores.

![Daily lameness-like behaviour score per cow](../results/17_fig_lameness.png)

## Cameras are close, but not yet a replacement

On the labelled day the dataset's own camera model got 90% behaviour accuracy, against 96% for the
wearables. Cameras did well on lying and feeding but poorly on drinking and walking.

![Camera vs wearables, F1 by behaviour](../results/09_fig_camera_vs_wearable.png)

Over the full study, camera measures tracked the wearables only moderately: for lying time,
r = 0.58 day to day within a cow. In the simulated tests, cameras plus milk records caught far fewer
illness-like days than wearables did (51% vs 100%), because they have no body temperature.

This was a test, and its limitation is the point: cameras can't see body temperature. That is why we
propose infrared (thermal) cameras rather than more wearables. The camera-first model in
[`barnpulse/`](../barnpulse/) shows the same pattern. It learns the sensor welfare score well
(AUROC about 0.80–0.92), but on its own it catches only 10–27% of simulated problem days (moderate severity; the full rig with wearables catches 49–100%) at a 10%
false-alarm rate.
Sources: `results/09_camera_vs_wearable.csv`, `results/24_camera_only_report.txt`.
