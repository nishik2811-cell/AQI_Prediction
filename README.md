# Delhi AQI Prediction

This project **forecasts Delhi’s particulate-based Air Quality Index one hour and 24 hours ahead**. A gradient boosting model uses recent pollutant trends for the next hour. A kernel ridge model uses the day’s pollutant levels and a weather forecast for the next day. The dashboard shows the one-hour results.

![Dashboard overview](images/dashboard_hero.png)


## What's in here

| File | Purpose |
|---|---|
| `main_changes.py` | **The pipeline to run.** See [Bugs fixed along the way](#bugs-fixed-along-the-way) below. |
| `forecast.py` | Builds the same model inputs at training and prediction time and runs a saved model. |
| `weather_forecast.py` | Replays day-ahead weather forecasts using only earlier hourly weather. |
| `delhi_weather_hourly.csv` | NASA POWER hourly Delhi weather in UTC. |
| `aqi-1h.joblib`, `aqi-24h-weather.joblib` | Trained one-hour and weather-assisted day-ahead models. |
| `delhi_aqi.csv` | Raw hourly pollutant readings. |
| `delhi_aqi_final.csv` | Output after anomaly fixing / cleaning. |
| `delhi_aqi_feature_engineered.csv` | Output after feature engineering on the cleaned history. |
| `index.html` | Static dashboard presenting the pipeline stages, data patterns, and model performance. |
| `images/` | Model charts and dashboard screenshots used in this README. |
| `data.js` | Precomputed stats (row counts, MAE, R², hourly/monthly AQI patterns, feature importances) consumed by `index.html`. The model results in it are rewritten by the one-hour training run. |

## Bugs fixed along the way

`main_changes.py` fixes three bugs found in earlier versions of the pipeline:

1. **Sensor freeze detection undercounted run lengths.** The earlier `value == shift(1)` check never flags the first value in a frozen run, so it was never replaced. `main_changes.py` groups consecutive equal values directly, capturing the full run.
2. **Rolling-window features leaked the current hour.** Pandas' `.rolling()` is trailing-inclusive by default, so `pm2_5_rolling3` / `pm10_rolling3` etc. included the very row the AQI target was computed from. Fixed by shifting one step before rolling, so windows only look at strictly past hours.
3. **AQI was computed from scaled/engineered values instead of raw µg/m³ readings.** The CPCB sub-index formulas (e.g. `x <= 30`, `x <= 60`) assume real-world units, so raw `pm2_5`/`pm10` are preserved separately and used for the AQI target.

The pipeline also uses a **chronological train/test split** (`shuffle=False`) rather than a random split, since lag and rolling features make neighboring hours look artificially similar — a random split would leak information from the test set into training.

## Pipeline stages (`main_changes.py`)

1. **Load & sanity checks** — missing values, duplicate timestamps, negative readings.
2. **Time-gap filling** — reindexes to a continuous hourly range and interpolates.
3. **Outlier capping** — IQR-based capping, then a wider 2.5× IQR ceiling pass.
4. **Sensor freeze correction** — replaces runs of ≥5 identical consecutive values (stuck sensors) with interpolated values, run on `no` and `o3`.
5. **Nighttime O₃ correction** — ozone should fall after dark (it forms from sunlight); implausibly high overnight O₃ readings are interpolated and hard-capped.
6. **Plateau smoothing** — smooths interior points of flat runs sitting at the outlier ceiling.
7. **Feature engineering** — calendar features (hour, month, day of week, season, weekend flag), cyclical sin/cos encodings, and lag (1h, 24h) + rolling (3h, 24h) pollutant features.
8. **AQI target** — the project uses the larger PM2.5/PM10 sub-index from the cleaned readings as an hourly AQI proxy.
9. **Forecast inputs** — training and inference construct features from 25 consecutive raw hourly readings. Incomplete windows and targets without a PM observation are excluded. The raw CSV has no timezone metadata. This project interprets its timestamps as UTC for weather alignment.
10. **Training and evaluation** — each model trains on the earlier 80% of eligible hours. The one-hour model uses the change and acceleration in PM2.5 and PM10 over the three most recent readings. The 24-hour model combines log pollutant concentrations, trailing averages, daily and annual cycles, and optional weather using an approximate radial-basis kernel. Training labels must predate the first test forecast. The saved model is the same fitted model used for evaluation.
11. **Dashboard update** — the one-hour run refreshes the model results in `data.js` and produces the two model charts.

## Results

Both saved models reduced mean absolute error (MAE) on the same held-out hours as the previous Random Forests. MAE is the average forecast miss in AQI points.

| Forecast | Test hours | Previous MAE | New MAE | Error reduction | Previous → new R² |
|---|---:|---:|---:|---:|---:|
| One hour | 3,721 | 22.35 | **18.80** | 15.9% | 0.968 → 0.976 |
| 24 hours, replayed weather forecast | 3,516 | 115.19 | **110.94** | 3.7% | 0.462 → 0.499 |

Model selection used three expanding chronological validation splits within the first 80% of each dataset. Each split trained through 43%, 55% or 67% of eligible hours and validated through 55%, 67% or 80%, respectively. Training targets were required to precede each validation period. The final comparison covers August 2022 through January 2023. One-hour MAE improved in each calendar month in that period. The 24-hour model improved in five of the six months and missed by 1.39 points more on average in November.

Carrying forward the AQI from the latest raw PM reading gave 64.55 MAE at one hour and 150.41 at 24 hours on the respective test hours. The reference target comes from cleaned PM readings, so sensor anomalies affect this comparison.

### Day-ahead weather experiment

Each row compares two day-ahead kernel ridge models on identical hours within that experiment. Lower mean absolute error (MAE) is better.

| Weather available to the AQI model | Test hours | Pollutants only, MAE / R² | With weather, MAE / R² |
|---|---:|---:|---:|
| Day-ahead weather estimated from past observations | 3,516 | 111.07 / 0.498 | **110.94 / 0.499** |
| Weather that actually occurred at the target hour | 3,688 | 108.88 / 0.533 | **95.09 / 0.630** |

The first experiment replays a local weather forecast. Every month, a ridge regression learns to predict tomorrow’s temperature, humidity, wind and rain using earlier weather outcomes, recent conditions and calendar features. Its first month of training history accounts for the different test windows. This replay assumes contemporaneous observations with the same quality as the retrospective weather archive. Accuracy with a live provider’s issued forecasts remains unmeasured.

The second experiment measures sensitivity to perfect target-hour weather. Replacing that input at prediction time with the weather at the forecast origin raised MAE to 114.23.

### Model charts

| 1-hour-ahead forecast vs. actual AQI (held-out hours) | Top 15 feature importances |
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
python -m pip install pandas numpy scikit-learn==1.9.0 matplotlib joblib
python forecast.py aqi-1h.joblib delhi_aqi.csv
```

The command uses the latest 25 hours in the sample file. For a current prediction, replace it with fresh hourly readings using the same columns and units (µg/m³). The output identifies the last reading, the forecast time in UTC and the predicted AQI. Use trusted model files. The saved models were built with scikit-learn 1.9.0.

To replay the day-ahead forecast for the dataset’s last reading:

```bash
python weather_forecast.py delhi_weather_hourly.csv > weather_forecasts.csv
python forecast.py aqi-24h-weather.joblib delhi_aqi.csv --weather-forecasts weather_forecasts.csv
```

For live use, supply a CSV with **issued_at**, **valid_at**, **T2M** (°C), **RH2M** (%), **WS10M** (m/s) and **PRECTOTCORR** (mm/hour). Use UTC or include an explicit UTC offset. The predictor selects the latest weather forecast available by the last pollutant reading and valid exactly 24 hours later. Supply weather from your provider or run the local weather model on updated hourly history.

To retrain either saved model or reproduce the perfect-weather experiment:

```bash
python main_changes.py
python main_changes.py --horizon 24 --weather-forecasts weather_forecasts.csv
python main_changes.py --horizon 24 --weather-history delhi_weather_hourly.csv
```

The first two commands write `aqi-1h.joblib` and `aqi-24h-weather.joblib`. The last writes a separate `aqi-24h-perfect-weather.joblib`. Omitting both weather options trains a pollutant-only model for the selected horizon. Open `index.html` to view the one-hour dashboard.

## Data

Hourly pollutant data (CO, NO, NO₂, SO₂, O₃, PM2.5, PM10, NH₃) from Delhi monitoring stations, spanning November 2020 to January 2023 (~18.8K raw hourly rows before gap-filling).

The weather archive contains 18,968 hourly records for Delhi (28.614° N, 77.209° E), aligned to the pollutant file from 2020-11-25 01:00 to 2023-01-24 08:00 UTC. It uses NASA POWER's MERRA-2-derived meteorology. [Download the source data](https://power.larc.nasa.gov/api/temporal/hourly/point?parameters=T2M,RH2M,WS10M,PRECTOTCORR&community=RE&longitude=77.209&latitude=28.614&start=20201125&end=20230124&time-standard=UTC&format=CSV) · [NASA POWER hourly API](https://power.larc.nasa.gov/docs/services/api/temporal/hourly/)
