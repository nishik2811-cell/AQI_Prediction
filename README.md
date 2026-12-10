# Delhi AQI Prediction

A machine-learning pipeline that **forecasts Delhi's official Air Quality Index (AQI) 1, 2 and 3 days ahead** from ten years of hourly PM2.5 and PM10 readings from Delhi's government monitoring stations, the weather, and satellite-detected crop fires, paired with a static, data-driven dashboard that walks through the cleaning, the patterns in the data, and the model results.

![Dashboard overview](images/dashboard_hero.png)


## What's in here

| File | Purpose |
|---|---|
| `main_changes.py` | **The pipeline to run**: cleaning, citywide series, features, AQI, forecast model, dashboard data. |
| `aqi_utils.py` | AQI formulas (CPCB), AQI categories, and the AQI, weather and crop-fire feature helpers used by the pipeline. |
| `download_data.py` | Downloads all raw data again (stations, weather, fires). Not needed to run the pipeline: the data is included. |
| `delhi_stations_hourly.csv.gz` | Raw hourly PM2.5 and PM10 from 37 Delhi monitoring stations, one column per station and pollutant (UTC). |
| `delhi_stations.csv` | The stations: name, OpenAQ id(s), whether the CPCB 2022 and 2023–2025 files were used, location. |
| `delhi_cams.csv` | CAMS forecast of PM2.5, PM10 and dust over Delhi, Aug 2022 to 4 days ahead (Copernicus, via Open-Meteo). |
| `delhi_weather_forecast.csv` | Open-Meteo weather forecast (last 14 days, next 4), written by `python download_data.py live`. Used for the hours after `delhi_weather.csv` ends. |
| `delhi_weather.csv` | Hourly Delhi weather (temperature, humidity, wind, rain, pressure, cloud cover, sunlight, boundary-layer height) from ERA5 via Open-Meteo. |
| `delhi_fires.csv` | Hourly count and power of satellite fire detections over Punjab, Haryana and Delhi (NASA FIRMS, MODIS). |
| `delhi_grap_stages.csv` | Dated GRAP stage changes (Oct 2022 – Nov 2026) with sources. Tested as an input, not used (see below). |
| `delhi_aqi_final.csv` | Output: the cleaned citywide hourly PM2.5 / PM10 series (median across stations). |
| `index.html` | Static dashboard presenting the pipeline stages, data patterns, and model performance. |
| `images/` | Model charts and dashboard screenshots used in this README. |
| `requirements.txt` | Python packages (`pip install -r requirements.txt`). |
| `.github/workflows/update-forecast.yml` | Scheduled GitHub Action that refreshes the forecasts every 3 hours (see Automatic updates). |
| `data.js` | Numbers for `index.html` (cleaning counts, AQI patterns, model results), rewritten every time `main_changes.py` runs. |

## Pipeline stages (`main_changes.py`)

1. **Load & checks** — every station on a strict one-row-per-hour grid (UTC); duplicate timestamps checked.
2. **Impossible readings** — zero or negative values, values above 1,000 (PM2.5) / 1,500 µg/m³ (PM10), and hours where a station reports more PM2.5 than PM10 (PM2.5 is part of PM10, so one sensor is wrong) are removed.
3. **Stuck sensors** — runs of 6+ identical hourly values are removed.
4. **One-hour spikes** — a value 3× both neighbouring hours and 200+ µg/m³ above them is removed.
5. **Citywide series** — the median across all stations reporting each hour (at least 2), so one faulty station can't drag the city value around. Gaps of up to 3 hours are interpolated; longer outages are left empty rather than invented.
6. **Verification** — ranges, longest identical run, PM2.5 ~ PM10 correlation; saves `delhi_aqi_final.csv`.
7. **Feature engineering** — hour of day and day of week, lag (1h, 24h) and rolling (3h, 24h) PM features, using only hours up to "now".
8. **Official AQI** — CPCB method: sub-indices from the **24-hour average** PM2.5 and PM10 (at least 16 valid hours), the higher of the two, capped at **500**. AQI 1, 24, 48 hours and one week earlier are inputs too.
9. **Forecast target** — the AQI 24 hours later. Inputs are what is known now plus the **weather expected over the next 24 hours** (averages over the whole day and over each half of it, the lowest mixing height and its hours of low mixing, and how the coming day differs from the last one), **crop fires over the last 24 hours**, and the **CAMS pollution forecast** for the target day (the Copernicus atmosphere model's PM2.5, PM10 and dust, and the change it expects from the last 24 hours).
10. **Model training** — the average of three gradient-boosted tree forecasts (`AQIForecaster` in `aqi_utils.py`): one forecasts the AQI directly; the other two forecast **tomorrow's 24-hour average PM2.5 and PM10** (as the change from the last 24 hours' averages) and turn them into AQI with the CPCB formula — exactly how the real AQI is made. Trained on a chronological 80/20 split and compared with a "no change" baseline (AQI tomorrow = AQI now). Recent years get more weight (half-life 2 years), because Delhi's air has changed over the decade. The method, settings, inputs and weighting were chosen by 4-fold time-series cross-validation inside the training data, never the test set.
11. **2 and 3 days ahead** — the same method is trained and tested separately for 48 and 72 hours ahead (see the results below).
12. **Live forecast** — retrains every horizon on all hours, saves the models to `aqi_forecast_model.joblib`, and prints the forecasts for 1, 2 and 3 days after the newest reading (when the weather for those days is available).
13. **Dashboard update** — writes everything the dashboard shows into `data.js`.

Running the script also produces `feature_importance.png` (top 15 inputs) and `actual_vs_predicted.png` (forecast vs. actual AQI on the held-out set).

## Results

The model forecasts the AQI **24 hours ahead** and is tested on the most recent 20% of hours (May 2025 – Dec 2026), which it never saw during training.

| Metric | Value |
|---|---|
| MAE | 20.0 AQI points |
| R² | 0.917 |
| "No change" baseline MAE / R² | 29.2 / 0.848 |
| Improvement over baseline | 32% smaller error |
| Right AQI category (Good … Severe) | 77.3% of hours (baseline 65.4%) |
| Within one category | 99.3% of hours |
| Train / test split | 46,649 / 11,663 hours |

The most important inputs (share of the total permutation importance) are the PM2.5 average over the last 24 hours (44%), the PM10 average over the last 24 hours (22%), the current AQI (11%), the current PM2.5 (3%), the hours of low mixing expected over the next 24 hours (3%), when a low boundary layer traps smoke near the ground, and how the coming day's temperature differs from the last 24 hours (3%). The change in PM2.5 that CAMS expects is next among the forecast inputs (1%). The last-24-hour averages lead because the PM-average part of the model forecasts tomorrow's averages as a change from them.

### 1, 2 and 3 days ahead

The same method, trained separately for each horizon and tested on the same period:

| Forecast | MAE | "No change" MAE | Smaller error | Right AQI category (baseline) | Within one category |
|---|---|---|---|---|---|
| Tomorrow (24h) | 20.0 | 29.2 | 32% | 77.3% (65.4%) | 99.3% |
| In 2 days (48h) | 24.4 | 37.7 | 35% | 72.7% (59.9%) | 98.9% |
| In 3 days (72h) | 25.6 | 41.5 | 38% | 70.6% (54.9%) | 98.8% |

For 2 and 3 days the model also gets each coming day's weather on its own (the target day in two halves) and the last 3 and 7 days' average PM2.5 and PM10 and the AQI 3 days ago. Each lowered the cross-validation error (48h: 34.42 → 34.37 → 33.98; 72h: 37.85 → 36.99 → 36.48).

**About the weather and CAMS inputs:** when training on history, the observed weather stands in for a weather forecast, and CAMS's past values are its first-day forecasts, so these scores are a best case. Real weather forecasts for the next 24 hours are usually close, but they get less accurate further ahead, so the 2- and 3-day scores are more optimistic than the next-day one.

### Why the data changed

The first versions used two years (Nov 2020 – Jan 2023) of pollution values for a single point in Delhi. The pipeline now uses the **measurements of Delhi's official monitoring stations** (CPCB, DPCC, IMD, IITM) from 2016 to 2026, from the [OpenAQ](https://openaq.org/) archive and CPCB's own data repository. More history means the model has seen many winters, Diwalis and crop-burning seasons instead of two.

Before the gap below was filled, a test on Nov 2025 – Dec 2026 showed what the longer history is worth: training on 2016–2025 instead of only Nov 2020 – Oct 2022 cut the next-day error from 32.5 to 27.4 AQI points. The error numbers are lower than the old 41.0 partly because station medians are smoother than single-point values; the "no change" baseline also dropped, from 66.4 to 30.9, so compare each to its own baseline.

**Filling the gap:** OpenAQ has no Delhi data from November 2022 to February 2025. That hole is filled from CPCB's own [data repository](https://airquality.cpcb.gov.in/ccr/#/repository/data). The site needs a captcha (and does not answer outside India), so the files come from two public GitHub copies of it:

- **2022:** 15-minute readings of 37 Delhi stations from the [Vonter/india-cpcb-aqi](https://github.com/Vonter/india-cpcb-aqi) archive (ODbL licence). `download_data.py` reads only the Delhi part of its 490 MB Parquet file (about 11 MB). Its timestamps are labelled UTC but are really Delhi time: moved back 5½ hours, its hourly averages are identical to OpenAQ's on the hours both have (median difference 0.0 µg/m³). Besides November–December 2022, it also fills OpenAQ's outages earlier in 2022.
- **2023–2025:** hourly files of 12 stations from [Riyan-Aggarwal/delhi_pollution_level](https://github.com/Riyan-Aggarwal/delhi_pollution_level), which downloaded them by hand. Checked against OpenAQ on the hours both have (2025): once CPCB's timestamps are moved 5 hours back, the two agree almost exactly (correlation 0.99+, a few µg/m³ apart).

Two of those 2023–2025 files (CPCB sites 107 and 109, named "Pusa IITM" and "Lodhi Road" there) are the IMD monitors at Pusa and Lodhi Road that OpenAQ also has. They used to be stored as two extra stations, so from 2025 on those two monitors counted twice in the city median; they are now merged into the OpenAQ stations. Only shorter outages in 2018–2021 remain.

Filling the 2023–2025 gap helped a little (next-day error 25.1 → 24.4 on Jul 2025 – Dec 2026). Filling 2022 did not change the error on those test hours (24.37 → 24.41), but it adds about 7,000 training hours and makes the history complete.

A modelled 2023–2025 series (CAMS via Open-Meteo) was also checked as a filler, but it disagreed badly with the stations (AQI correlation 0.28, off by 111 points on average, double the stations' AQI in summer and far too low in winter), so it is not used to fill gaps. As a model input, next to the real measurements, it does help (see below): the model learns how far to trust it.

### Why the AQI changed

Earlier versions calculated the AQI from **single-hour** PM readings with no upper limit, so about 19% of hours had "AQI" values above 500 (up to 842), which the Indian scale does not allow. The AQI now follows the official CPCB method (24-hour averages, capped at 500).

Because a 24-hour average changes slowly, a 1-hour-ahead forecast is almost trivial (error about 1 point), so the pipeline forecasts the next day instead.

### How the accuracy was improved

Every change was judged by 4-fold time-series cross-validation on the training years only (lower = better); the test period was never used to choose. Starting from the previous model (cross-validation error 30.4):

| Change | Cross-validation error |
|---|---|
| Previous model | 30.4 |
| + weather over each half of the next day, lowest mixing height, hours of low mixing | 29.7 |
| + how the coming day's weather differs from the last 24 hours | 29.4 |
| Train the direct AQI model on absolute error (the error we score) | 29.0 |
| Forecast tomorrow's 24-hour PM2.5 and PM10 averages, then apply the CPCB formula | 28.0 |
| Average of the direct AQI model and the two PM-average models | 27.4 |
| Larger trees (15 leaves, learning rate 0.05) | **26.3** |

On the held-out test period the next-day error fell from 24.1 to 20.6 AQI points ("no change": 29.4), and the right AQI category went from 72% to 77% of hours.

**Then the CAMS pollution forecast.** CAMS (the Copernicus atmosphere model) forecasts PM2.5 and PM10 from emissions, smoke and dust transport and chemistry. It underestimates Delhi by about a quarter, but the *changes* it forecasts follow the real ones (correlation 0.39 for the next day, 0.48 for 3 days). Its history starts in August 2022, so it was judged by cross-validation on 2023 to mid-2025 (four blocks, each trained on everything before it):

| | Without CAMS | With CAMS | Test, without → with |
|---|---|---|---|
| Tomorrow | 22.79 | **22.60** | 20.4 → 20.0 |
| In 2 days | 29.44 | **28.99** | 25.2 → 24.4 |
| In 3 days | 30.99 | **30.32** | 27.4 → 25.6 |

The gain grows with the horizon: CAMS knows about smoke and dust on their way, which Delhi's own readings cannot show yet.

Tried and not kept: the gap between the north-west stations and the city median and how much stations disagree (gain under 0.1), PM trends over 3–12 hours, days to Diwali (much worse: only ten Diwalis to learn from), 72-hour and one-week fire totals, fires × north-west wind, and predicting the change in AQI.

### What else was tried

Crop-fire counts improve the error only slightly (about 1%): burning has dropped sharply since 2024, so recent seasons carry less smoke from Punjab and Haryana. The 72-hour and one-week fire totals and a smoke-toward-Delhi wind feature did not help in cross-validation. Earlier experiments on the old data also found no gain from predicting the change in AQI, a ventilation index, Extra Trees or Random Forest.

The model beats "no change" in every full month of the test period except November 2026: forecasts there were about 29 points too high on average (error 43 vs 38 for "no change"), as the model expected the smoke of earlier Novembers. November 2025 was fine (32 vs 35). `main_changes.py` prints this month-by-month table.

Why November 2026: it had the calmest weather of all eleven Novembers (wind 1.1 m/s against 1.6–2.4 before, mixing height 256 m, the lowest), plus more crop fires than 2025. In every earlier year that kind of weather meant heavy smoke, but the AQI stayed lower (309 on average, against 375–388 in 2024–2025), probably because of emission controls the model has no data on. Tree models cannot extrapolate beyond the weather they have seen. Retraining every month (what live use does) and correcting by the last week's known error were tested: together they lower that month's error from 43 to 38, only level with "no change", and barely change the rest, so they are not part of the pipeline.

**GRAP emission controls.** Delhi's Graded Response Action Plan restricts construction, trucks and some vehicles in stages I–IV when the air gets bad. `delhi_grap_stages.csv` lists every change of stage from the revised plan's start in October 2022 to November 2026 (80 CAQM orders; the October–November 2026 ones from news reports). A change counts from the day after its order, so the model never sees a stage before it was known. As an input (the stage in force now, with or without the days since it last changed) it made no difference in cross-validation: next day 26.54 → 26.52–26.54, 3 days 36.67 → 36.67–36.71. The stages are switched on *because* the AQI is already high, so they mostly repeat what the current AQI says, and they exist for only 2½ of the ten training years. They are not used; the file stays for reference.

### Model charts

| Next-day forecast vs. actual AQI (held-out hours) | Top 15 inputs |
|---|---|
| ![Actual vs predicted AQI](images/actual_vs_predicted.png) | ![Feature importance](images/feature_importance.png) |

## Dashboard screenshots

Open `index.html` to explore these interactively.

**Pipeline stages**

![Pipeline stages](images/dashboard_pipeline.png)

**Cleaning summary**

![Cleaning summary](images/dashboard_cleaning.png)

**Daily and seasonal AQI patterns**

![AQI patterns](images/dashboard_patterns.png)

**Model performance**

![Model performance](images/dashboard_model.png)

## Running it locally

```bash
pip install -r requirements.txt
python main_changes.py
```

This reads the station, weather and fire files, runs the full pipeline, prints diagnostics for each cleaning step, writes `delhi_aqi_final.csv`, `feature_importance.png`, `actual_vs_predicted.png` and `aqi_forecast_model.joblib`, prints the latest next-day forecast, and updates `data.js`. Copy the two charts into `images/` to refresh the README.

To view the dashboard, just open `index.html` in a browser — it reads its numbers from `data.js`, so no server is required.

## Data

- **Air quality:** hourly averages of PM2.5 and PM10 from 37 Delhi monitoring stations run by CPCB, DPCC, IMD and IITM, Feb 2016 – Dec 2026 (about 2.9 million station-hours): from the [OpenAQ](https://openaq.org/) public archive, and from the [CPCB data repository](https://airquality.cpcb.gov.in/ccr/#/repository/data) through [Vonter/india-cpcb-aqi](https://github.com/Vonter/india-cpcb-aqi) (2022, ODbL) and [Riyan-Aggarwal/delhi_pollution_level](https://github.com/Riyan-Aggarwal/delhi_pollution_level) (2023–2025). Government of India public data.
- **Weather:** ERA5 reanalysis via [Open-Meteo](https://open-meteo.com/) (CC BY 4.0).
- **Pollution forecast:** [CAMS](https://atmosphere.copernicus.eu/) global atmospheric composition forecasts (Copernicus Atmosphere Monitoring Service, ECMWF) via the [Open-Meteo air-quality API](https://open-meteo.com/en/docs/air-quality-api), from August 2022.
- **Crop fires:** [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/) MODIS active-fire detections over Punjab, Haryana and Delhi.

All timestamps are UTC; the dashboard shows Delhi time (IST).

To download everything again (about 40 minutes; NASA's request limit makes the fire download alone take ~25). The station download also needs `pyarrow`, to read the 2022 CPCB archive:

```bash
pip install pyarrow
export FIRMS_MAP_KEY=your_free_nasa_key
python download_data.py
```

### Forecasting live

The archives run a few days behind, so `download_data.py live` tops the data up to the current hour (about 3 minutes):

- the newest station hours from the OpenAQ API: 15-minute readings averaged into hours exactly as for the archive, so the values are identical on the hours both have. It needs a free OpenAQ key ([register here](https://explore.openaq.org/register));
- the last 10 days of crop fires from NASA FIRMS (near-real-time);
- the Open-Meteo weather forecast for the next 4 days, with the same variables as the ERA5 history, saved to `delhi_weather_forecast.csv` (no key). The pipeline uses it for the hours after the history ends;
- the CAMS pollution forecast for the next 4 days (`delhi_cams.csv`, no key).

```bash
export OPENAQ_API_KEY=your_free_openaq_key
export FIRMS_MAP_KEY=your_free_nasa_key
python download_data.py live
python main_changes.py
```

The forecasts for tomorrow, in 2 days and in 3 days are printed near the end of the output and shown at the top of the dashboard. Here the weather inputs are a real forecast, which has errors of its own, so live forecasts, especially 2–3 days ahead, can be somewhat less accurate than the test scores.

`python main_changes.py --forecast-only` skips the training: it loads the models saved by the last full run, makes new forecasts and updates only the forecast cards in `data.js` (a few seconds).

### Automatic updates (GitHub Actions)

`.github/workflows/update-forecast.yml` keeps the dashboard current without a computer running:

- **every 3 hours:** downloads the newest data (`download_data.py live`) and makes new forecasts with the saved models (a few minutes);
- **every Sunday night** (and the first time, when there are no saved models yet): also refreshes the weather history and retrains everything (about 10 minutes on GitHub's machines).

The topped-up data and the models are kept in the Actions cache, and only `data.js` is committed, so the repository stays small. To switch it on:

1. Repository **Settings → Secrets and variables → Actions → New repository secret**: add `OPENAQ_API_KEY` and `FIRMS_MAP_KEY`.
2. **Settings → Pages**: deploy from the `main` branch, folder `/ (root)`. The dashboard is then at `https://<user>.github.io/<repo>/`.
3. **Actions → Update forecast → Run workflow** once (tick "Retrain") to start it; after that it runs on its own.

The workflow commits `data.js` several times a day, so run `git pull` before pushing your own changes.
