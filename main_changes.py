"""
Delhi AQI pipeline
1. Clean hourly PM2.5 / PM10 from Delhi's monitoring stations
2. Combine the stations into one citywide series
3. Feature engineering
4. Official (CPCB) AQI + next-day AQI forecast model
5. Dashboard data (data.js)

Input files come from download_data.py (already included in the repo).

    python main_changes.py                  # everything: clean, train, test, forecast (~20 min)
    python main_changes.py --forecast-only  # new forecasts from the saved models (~1 min);
                                            # updates only the forecast cards in data.js
"""

import json
import os
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from aqi_utils import (
    AQI_BANDS,
    AQIForecaster,
    add_aqi_now,
    add_fire_features,
    add_target_window_weather,
    aqi_band,
    get_pm10_subindex,
    get_pm25_subindex,
    load_weather,
    add_cams_features,
)

# ============================================================
# CONSTANTS
# ============================================================
STATION_HOURLY_FILE = "delhi_stations_hourly.csv.gz"
STATIONS_FILE = "delhi_stations.csv"
WEATHER_FILE = "delhi_weather.csv"
WEATHER_FORECAST_FILE = "delhi_weather_forecast.csv"  # from `python download_data.py live`
FIRES_FILE = "delhi_fires.csv"
CAMS_FILE = "delhi_cams.csv"  # CAMS pollution forecast, from `python download_data.py cams`
CITY_FILE = "delhi_aqi_final.csv"
MODEL_FILE = "aqi_forecast_model.joblib"

POLLUTANTS = ["pm2_5", "pm10"]
# Hourly values above these are sensor errors, not air (µg/m³).
MAX_PLAUSIBLE = {"pm2_5": 1000, "pm10": 1500}
MIN_FREEZE_RUN = 6  # identical value for 6+ hours = stuck sensor
SPIKE_FACTOR = 3  # one-hour spike: 3x both neighbours ...
SPIKE_MIN_JUMP = 200  # ... and at least 200 µg/m³ above them
MIN_STATIONS = 2  # citywide value needs at least this many stations
MAX_GAP_FILL = 3  # interpolate across gaps of up to 3 hours only

# Forecast the AQI this many hours ahead. CPCB's AQI is a 24-hour average,
# so it moves slowly: 1h ahead is nearly trivial, 24h (next day) is the
# forecast that matters.
FORECAST_HORIZON = 24  # the main (next-day) forecast: charts, importance, monthly table
FORECAST_HORIZONS = (24, 48, 72)  # also trained and tested: 2 and 3 days ahead

# Use the weather expected over the forecast window (ERA5 via Open-Meteo,
# incl. boundary-layer height) and crop fires over the last 24 hours.
USE_WEATHER_FORECAST = True
USE_FIRES = True
# Use the CAMS pollution forecast (Copernicus atmosphere model) for the target
# day. Lowered the error at every horizon in cross-validation on 2023-2025.
USE_CAMS = True

# Delhi's air has changed over the decade (far less crop burning since 2024),
# so recent years count more in training: a reading's weight halves for every
# year it is older than the newest training hour. Chosen by time-series
# cross-validation on the training data (half-lives of 1, 2, 3 years, none).
RECENT_HALF_LIFE_YEARS = 2

IST_OFFSET = pd.Timedelta(hours=5, minutes=30)  # timestamps in the data are UTC


def make_model():
    """Blend of a direct AQI forecast and a PM-average forecast (see
    AQIForecaster). The method and these tree settings won a 4-fold
    time-series cross-validation on the training data only (never the test set)."""
    return AQIForecaster(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=100,
        l2_regularization=1.0,
    )


def recency_weights(row_dates):
    """Weight 1 for the newest hour, halving every RECENT_HALF_LIFE_YEARS."""
    age_years = (row_dates.max() - row_dates).dt.days / 365.25
    return 0.5 ** (age_years / RECENT_HALF_LIFE_YEARS)


def stuck_mask(series, min_run):
    """True for every hour in a run of >= min_run identical readings."""
    run_id = (series != series.shift()).cumsum()
    run_length = series.groupby(run_id).transform("size")
    return series.notna() & (run_length >= min_run)


# ============================================================
# STEP 1 — LOAD STATION DATA + BASIC CHECKS
# ============================================================
raw = pd.read_csv(STATION_HOURLY_FILE, parse_dates=["date"]).set_index("date")
print(f"Duplicate timestamps: {raw.index.duplicated().sum()}")
# Strict one-row-per-hour grid, so "consecutive rows" means consecutive hours.
full_range = pd.date_range(raw.index.min(), raw.index.max(), freq="1h")
raw = raw.reindex(full_range)
raw.index.name = "date"
stations = pd.read_csv(STATIONS_FILE)
sites = stations["site"].tolist()
print(f"Stations: {len(sites)}  |  hours: {len(raw)}  "
      f"({raw.index.min():%Y-%m-%d} to {raw.index.max():%Y-%m-%d}, UTC)")

raw_readings = int(raw.notna().sum().sum())
print(f"Station readings (hourly averages): {raw_readings:,}")

df = raw.copy()
removed = {}


def count_and_remove(name, mask):
    removed[name] = int(mask.sum().sum())
    df[mask] = np.nan
    print(f"  {name}: {removed[name]:,} readings removed")


# ============================================================
# STEP 2 — IMPOSSIBLE READINGS
# ============================================================
print("\nFix 1 — Impossible readings:")
count_and_remove("zero_or_negative", df <= 0)
too_high = pd.DataFrame(False, index=df.index, columns=df.columns)
for col in df.columns:
    pollutant = "pm2_5" if col.endswith("pm2_5") else "pm10"
    too_high[col] = df[col] > MAX_PLAUSIBLE[pollutant]
count_and_remove("above_plausible_max", too_high)

# PM2.5 is part of PM10, so PM2.5 > PM10 at the same station means one of
# the two sensors is wrong. We can't tell which: drop both.
inverted = pd.DataFrame(False, index=df.index, columns=df.columns)
for site in sites:
    a, b = f"{site}_pm2_5", f"{site}_pm10"
    if a in df and b in df:
        bad = df[a] > df[b]
        inverted[a] = inverted[b] = bad
count_and_remove("pm25_above_pm10", inverted)


# ============================================================
# STEP 3 — STUCK SENSORS
# ============================================================
print(f"\nFix 2 — Stuck sensors (same value {MIN_FREEZE_RUN}+ hours in a row):")
stuck = pd.DataFrame({col: stuck_mask(df[col], MIN_FREEZE_RUN) for col in df.columns})
count_and_remove("stuck_sensor", stuck)


# ============================================================
# STEP 4 — ONE-HOUR SPIKES
# ============================================================
print("\nFix 3 — One-hour spikes:")
before, after = df.shift(1), df.shift(-1)
spikes = (
    (df > SPIKE_FACTOR * before)
    & (df > SPIKE_FACTOR * after)
    & (df - np.fmax(before, after) > SPIKE_MIN_JUMP)
)
count_and_remove("one_hour_spike", spikes)
clean_readings = int(df.notna().sum().sum())


# ============================================================
# STEP 5 — CITYWIDE SERIES
# ============================================================
# The median across stations: one broken station can't drag it around, and
# it is close to the city AQI CPCB publishes (an average over stations).
print("\nCitywide series (median across stations):")
city = pd.DataFrame(index=full_range)
city.index.name = "date"
for pollutant in POLLUTANTS:
    cols = [c for c in df.columns if c.endswith("_" + pollutant)]
    values = df[cols]
    n = values.notna().sum(axis=1)
    city[pollutant] = values.median(axis=1).where(n >= MIN_STATIONS)
city["n_stations"] = df[[c for c in df.columns if c.endswith("_pm2_5")]].notna().sum(axis=1)

missing_before = int(city["pm2_5"].isna().sum())
for pollutant in POLLUTANTS:
    city[pollutant] = city[pollutant].interpolate(limit=MAX_GAP_FILL, limit_area="inside")
gaps_filled = missing_before - int(city["pm2_5"].isna().sum())
city_hours = int(city["pm2_5"].notna().sum())
print(f"  hours with a citywide value: {city_hours:,} of {len(city):,}")
print(f"  short gaps (<= {MAX_GAP_FILL}h) filled: {gaps_filled}")
print("  hours covered per year:")
print((city["pm2_5"].notna().groupby(city.index.year).mean() * 100).round(0).to_string())


# ============================================================
# STEP 6 — VERIFICATION
# ============================================================
print("\nVERIFICATION")
for pollutant in POLLUTANTS:
    s = city[pollutant]
    max_run = int(s.groupby((s != s.shift()).cumsum()).transform("size")[s.notna()].max())
    print(f"  {pollutant}: min {s.min():.1f}  max {s.max():.1f}  longest identical run {max_run}h")
print(f"  pm2_5 ~ pm10 corr: {city['pm2_5'].corr(city['pm10']):.3f}  (expect > 0.8)")
print(f"  pm2_5 > pm10 hours: {(city['pm2_5'] > city['pm10']).sum()}")

city.dropna(subset=POLLUTANTS).round(1).to_csv(CITY_FILE)
print(f"Saved → {CITY_FILE}")


# ============================================================
# STEP 7 — FEATURE ENGINEERING
# ============================================================
# Every feature uses only hour t and earlier. Gaps stay as gaps: lags that
# reach into a missing stretch are NaN and those rows are dropped later.
df = city[POLLUTANTS].reset_index()
date = df["date"]

# No month / day-of-year inputs: they made cross-validation worse. The
# season reaches the model through the weather and crop-fire inputs, which
# also capture years that don't follow the usual calendar.
df["hour_sin"] = np.sin(2 * np.pi * date.dt.hour / 24)
df["hour_cos"] = np.cos(2 * np.pi * date.dt.hour / 24)
df["day_of_week"] = date.dt.day_of_week

for col in POLLUTANTS:
    df[f"{col}_lag1"] = df[col].shift(1)
    df[f"{col}_lag24"] = df[col].shift(24)
    df[f"{col}_rolling3"] = df[col].shift(1).rolling(window=3, min_periods=1).mean()
    df[f"{col}_rolling24"] = df[col].shift(1).rolling(window=24, min_periods=1).mean()

df["pm2_5_raw"] = df["pm2_5"]
df["pm10_raw"] = df["pm10"]

# Same 0–500 formula on single-hour readings: not the official AQI, but it
# shows the daily rhythm that the 24-hour average smooths away (dashboard).
hourly_index = np.fmax(
    df["pm2_5_raw"].apply(get_pm25_subindex), df["pm10_raw"].apply(get_pm10_subindex)
)

# ============================================================
# STEP 8 — OFFICIAL AQI + FORECAST MODELS (1, 2 AND 3 DAYS AHEAD)
# ============================================================
# Official CPCB AQI: from 24-hour average PM2.5 / PM10, capped at 500.
features_now = df  # everything known at hour t that does not depend on the horizon
# ERA5 history, then the weather forecast for the hours after it (live use)
weather = load_weather(WEATHER_FILE, WEATHER_FORECAST_FILE)
aqi_history = (add_aqi_now(features_now, FORECAST_HORIZON)[["date", "aqi_now"]]
               .assign(hourly_index=hourly_index).dropna())

band_names = [name for _, name in AQI_BANDS]
band_index = lambda values: np.array([band_names.index(aqi_band(v)) for v in values])


weather_columns = {}  # horizon -> the weather and CAMS forecast inputs


def forecast_dataset(horizon):
    """Inputs and targets for forecasting the AQI `horizon` hours ahead."""
    d = add_aqi_now(features_now, horizon)
    d["aqi_lag48"] = d["aqi_now"].shift(48)
    d["aqi_lag168"] = d["aqi_now"].shift(168)  # same hour last week
    if horizon > 24:
        # 2-3 days ahead, the slower history helps too (lowered the
        # cross-validation error at both 48h and 72h): the last 3 and 7 days.
        for col in POLLUTANTS:
            d[f"{col}_rolling72"] = d[col].shift(1).rolling(72, min_periods=48).mean()
            d[f"{col}_rolling168"] = d[col].shift(1).rolling(168, min_periods=96).mean()
        d["aqi_lag72"] = d["aqi_now"].shift(72)
    before = set(d.columns)
    if USE_WEATHER_FORECAST:
        d = add_target_window_weather(d, weather, horizon)
    if USE_CAMS:
        d = add_cams_features(d, CAMS_FILE, horizon)
    weather_columns[horizon] = [c for c in d.columns if c not in before]
    if USE_FIRES:
        d = add_fire_features(d, FIRES_FILE)

    # Each row describes "now" (hour t); the target is the AQI at hour
    # t + horizon, which is not yet known at time t ...
    target = f"aqi_t_plus_{horizon}h"
    d[target] = d["aqi_now"].shift(-horizon)
    # ... and its ingredients: average PM2.5 / PM10 of hours t+horizon-23 .. t+horizon.
    # Part of the model forecasts these and applies the CPCB formula.
    pm_cols = {p: f"{p}_avg_t_plus_{horizon}h" for p in POLLUTANTS}
    for pollutant, column in pm_cols.items():
        d[column] = d[pollutant].rolling(24, min_periods=16).mean().shift(-horizon)

    # The newest hour with data has no target yet: it is what we forecast live.
    latest = d[d["aqi_now"].notna()].iloc[[-1]].drop(columns=[target, *pm_cols.values()])
    d = d.dropna().reset_index(drop=True)
    row_dates = d.pop("date")
    pm = pd.DataFrame({p: d.pop(c) for p, c in pm_cols.items()})
    return d.drop(columns=[target]), d[target], pm, row_dates, latest


def train_and_test(horizon):
    """Train on the first 80% of hours, test on the last 20%, then retrain on
    everything for live use. Returns the scores and the pieces for the charts."""
    X, y, pm, row_dates, latest = forecast_dataset(horizon)
    # Chronological split (no shuffling) — the test set is a genuine block of
    # "future" rows the model has never seen, which matters because lag/rolling
    # features make neighboring rows look very similar.
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    n = len(X_train)
    model = make_model()
    model.fit(X_train, y_train, pm.iloc[:n], sample_weight=recency_weights(row_dates.iloc[:n]))
    predictions = np.clip(model.predict(X_test), 0, 500)

    # Persistence baseline: "AQI in N hours will equal AQI now".
    # A forecast is only useful if it beats this.
    r = dict(
        horizon=horizon, X=X, X_train=X_train, X_test=X_test, y_test=y_test, model=model,
        predictions=predictions, dates=row_dates, test_dates=row_dates.iloc[n:],
        mae=mean_absolute_error(y_test, predictions), r2=r2_score(y_test, predictions),
        baseline_mae=mean_absolute_error(y_test, X_test["aqi_now"]),
        baseline_r2=r2_score(y_test, X_test["aqi_now"]),
    )
    # How often the forecast lands in the right CPCB category (Good, Poor, ...).
    actual_bands = band_index(y_test)
    forecast_bands = band_index(predictions)
    r["category_accuracy"] = (forecast_bands == actual_bands).mean()
    r["category_within_one"] = (abs(forecast_bands - actual_bands) <= 1).mean()
    r["baseline_category_accuracy"] = (band_index(X_test["aqi_now"]) == actual_bands).mean()

    print(f"\n--- {horizon} hours ahead ---")
    print(f"Features: {X.shape[1]}  |  usable hours: {len(X):,}")
    print(f"Train: {row_dates.iloc[0]:%Y-%m-%d} to {row_dates.iloc[n - 1]:%Y-%m-%d}  |  "
          f"test: {r['test_dates'].iloc[0]:%Y-%m-%d} to {r['test_dates'].iloc[-1]:%Y-%m-%d}")
    print(f"Weather / fires / CAMS: {USE_WEATHER_FORECAST} / {USE_FIRES} / {USE_CAMS}")
    print(f"Train / test rows     : {n} / {len(X_test)}")
    print(f"Model    MAE / R2     : {r['mae']:.2f} / {r['r2']:.3f}")
    print(f"Baseline MAE / R2     : {r['baseline_mae']:.2f} / {r['baseline_r2']:.3f}  (AQI stays the same)")
    print(f"MAE improvement       : {100 * (1 - r['mae'] / r['baseline_mae']):.1f}% better than baseline")
    print(f"Right AQI category    : {100 * r['category_accuracy']:.1f}% of hours "
          f"(baseline {100 * r['baseline_category_accuracy']:.1f}%), "
          f"within one category: {100 * r['category_within_one']:.1f}%")

    # The scores above come from the 80/20 split. For live use, retrain on
    # every hour we have, so the model has seen the most recent behaviour.
    r["final_model"] = make_model().fit(X, y, pm, sample_weight=recency_weights(row_dates))
    r.update(forecast_latest(horizon, r["final_model"], list(X.columns), latest))
    return r


def forecast_latest(horizon, model, columns, latest):
    """Forecast from the newest hour with data (skipped if the weather
    forecast for that window is missing)."""
    latest_features = latest[columns]
    target_time_ist = latest["date"].iloc[0] + pd.Timedelta(hours=horizon) + IST_OFFSET
    missing = [c for c in columns if latest_features[c].isna().any()]
    if any(c in weather_columns[horizon] for c in missing):
        forecast = None
        print(f"Latest {horizon}h forecast : skipped (weather or CAMS forecast for the window is missing: "
              "run `python download_data.py live`)")
    else:
        # Other gaps (e.g. a station outage 3 days ago) the trees can work around.
        forecast = float(np.clip(model.predict(latest_features)[0], 0, 500))
        print(f"Latest {horizon}h forecast : AQI {forecast:.0f} ({aqi_band(forecast)}) "
              f"for {target_time_ist:%Y-%m-%d %H:%M} IST"
              + (f"  (missing inputs: {', '.join(missing)})" if missing else ""))
    return {
        "latest_forecast": forecast,
        "latest_target_time_ist": f"{target_time_ist:%Y-%m-%d %H:%M}",
        "latest_time_ist": f"{latest['date'].iloc[0] + IST_OFFSET:%Y-%m-%d %H:%M}",
        "latest_aqi_now": float(latest["aqi_now"].iloc[0]),
    }


def live_section(results):
    """The dashboard's forecast cards (null where the weather forecast for that
    window is missing: run `python download_data.py live` first)."""
    first = results[min(results)]
    return {
        "data_until_ist": first["latest_time_ist"],
        "aqi_now": round(first["latest_aqi_now"]),
        "band_now": aqi_band(first["latest_aqi_now"]),
        "forecasts": [
            {
                "hours": h,
                "target_time_ist": r["latest_target_time_ist"],
                "aqi": None if r["latest_forecast"] is None else round(r["latest_forecast"]),
                "band": None if r["latest_forecast"] is None else aqi_band(r["latest_forecast"]),
                "typical_error": round(r["mae"]),
            }
            for h, r in sorted(results.items())
        ],
    }


# Quick mode (used by the scheduled GitHub Action): reuse the saved models and
# their test scores, only make new forecasts and update the forecast cards.
if "--forecast-only" in sys.argv:
    if not (os.path.exists(MODEL_FILE) and os.path.exists("data.js")):
        sys.exit(f"--forecast-only needs {MODEL_FILE} and data.js: run the full pipeline first")
    saved = joblib.load(MODEL_FILE)
    with open("data.js", encoding="utf-8") as f:
        dashboard = json.loads(f.read().strip().removeprefix("const DATA = ").removesuffix(";"))
    test_mae = {row["hours"]: row["mae"] for row in dashboard["horizons"]}
    live = {}
    for h, saved_model in saved["models"].items():
        *_, latest = forecast_dataset(h)
        if missing := set(saved_model["features"]) - set(latest.columns):
            sys.exit(f"The saved {h}h model needs inputs this code no longer makes ({sorted(missing)[:3]}...): "
                     "run the full pipeline")
        live[h] = {"mae": test_mae[h], **forecast_latest(h, saved_model["model"], saved_model["features"], latest)}
    dashboard["live"] = live_section(live)
    with open("data.js", "w", encoding="utf-8") as f:
        f.write("const DATA = " + json.dumps(dashboard, ensure_ascii=False) + ";\n")
    print("Forecast cards updated → data.js")
    sys.exit(0)


results = {h: train_and_test(h) for h in FORECAST_HORIZONS}

# ------------------------------------------------------------
# SAVE THE MODELS FOR LIVE FORECASTS
# ------------------------------------------------------------
joblib.dump(
    {
        "models": {h: {"model": r["final_model"], "features": list(r["X"].columns)}
                   for h, r in results.items()},
        "use_weather_forecast": USE_WEATHER_FORECAST,
        "use_fires": USE_FIRES,
        "recent_half_life_years": RECENT_HALF_LIFE_YEARS,
    },
    MODEL_FILE,
)
print(f"\nModels saved → {MODEL_FILE} (horizons {', '.join(f'{h}h' for h in results)})")

# The charts, importance and monthly table below are for the next-day forecast.
main = results[FORECAST_HORIZON]
X, X_test, y_test, model = main["X"], main["X_test"], main["y_test"], main["model"]
predictions, test_dates, dates = main["predictions"], main["test_dates"], main["dates"]
mae, r2, baseline_mae, baseline_r2 = main["mae"], main["r2"], main["baseline_mae"], main["baseline_r2"]
category_accuracy = main["category_accuracy"]
category_within_one = main["category_within_one"]
baseline_category_accuracy = main["baseline_category_accuracy"]
target_col = f"aqi_t_plus_{FORECAST_HORIZON}h"

# Error by month of the test period (forecast month = the hour forecast, in UTC).
by_month = pd.DataFrame({
    "month": (test_dates + pd.Timedelta(hours=FORECAST_HORIZON)).dt.to_period("M").astype(str).to_numpy(),
    "model": np.abs(predictions - y_test.values),
    "no_change": np.abs(X_test["aqi_now"].values - y_test.values),
    "bias": predictions - y_test.values,
}).groupby("month").mean().round(1)
print(f"\nNext-day test error by month (AQI points; bias > 0 = forecast too high):")
print(by_month.to_string())

# Which inputs matter: how much worse the test error gets when each one
# is shuffled (gradient boosting has no built-in importance scores).
perm = permutation_importance(
    model, X_test, y_test, n_repeats=5, random_state=42,
    scoring="neg_mean_absolute_error", n_jobs=-1,
)
importance_df = pd.DataFrame(
    {"Feature": X.columns, "Importance": perm.importances_mean.clip(min=0)}
)

# --- Feature importance plot ---
top15 = importance_df.sort_values(by="Importance", ascending=True).tail(15)
plt.figure(figsize=(10, 8))
plt.barh(top15["Feature"], top15["Importance"], color="steelblue")
plt.xlabel("Increase in test MAE when the feature is shuffled (AQI points)")
plt.ylabel("Features")
plt.title(f"Top 15 Features ({FORECAST_HORIZON}h-ahead forecast)")
plt.tight_layout()
plt.savefig("feature_importance.png")
print("Chart successfully saved as feature_importance.png!")

# ============================================================
# Actual vs Predicted AQI
# ============================================================
plt.figure(figsize=(8, 8))
plt.scatter(
    y_test, predictions, color="steelblue", alpha=0.4,
    edgecolors="black", linewidths=0.3, s=14, label="Forecasts",
)
plt.plot([0, 500], [0, 500], color="red", linestyle="--", linewidth=2,
         label="Perfect forecast")
plt.xlim(0, 500)
plt.ylim(0, 500)
plt.xlabel(f"Actual AQI ({FORECAST_HORIZON}h later)")
plt.ylabel(f"Forecast AQI ({FORECAST_HORIZON}h ahead)")
plt.title(f"Actual vs Forecast AQI, {FORECAST_HORIZON}h ahead "
          f"({test_dates.iloc[0]:%b %Y} – {test_dates.iloc[-1]:%b %Y})")
plt.text(
    0.05, 0.95,
    f"MAE = {mae:.2f}\nR² = {r2:.3f}\nBaseline MAE = {baseline_mae:.2f}",
    transform=plt.gca().transAxes, fontsize=11, verticalalignment="top",
    bbox=dict(facecolor="white", edgecolor="gray"),
)
plt.grid(True, alpha=0.3)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=300)
print("Chart successfully saved as actual_vs_predicted.png!")


# ============================================================
# STEP 9 — DASHBOARD DATA (data.js)
# ============================================================
# Writes this run's numbers into data.js so index.html always matches it.
aqi_ist = aqi_history.assign(date=aqi_history["date"] + IST_OFFSET)
month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
hourly = aqi_ist.groupby(aqi_ist["date"].dt.hour)["hourly_index"].mean()
monthly = aqi_ist.groupby(aqi_ist["date"].dt.month)["aqi_now"].mean()
daily = aqi_ist.groupby(aqi_ist["date"].dt.date)["aqi_now"].mean()
bands = aqi_ist["aqi_now"].apply(aqi_band).value_counts()

top_features = importance_df.sort_values("Importance", ascending=False).head(15)
total_importance = importance_df["Importance"].sum()
y_test_list = y_test.reset_index(drop=True)

dashboard = {
    "period_start": f"{aqi_ist['date'].min():%Y-%m-%d}",
    "period_end": f"{aqi_ist['date'].max():%Y-%m-%d}",
    "n_stations": len(sites),
    "station_readings_raw": raw_readings,
    "station_readings_clean": clean_readings,
    "removed": removed,
    "city_hours": city_hours,
    "gaps_filled": gaps_filled,
    "features_engineered": X.shape[1],
    "target": target_col,
    "horizon_hours": FORECAST_HORIZON,
    "uses_weather_forecast": USE_WEATHER_FORECAST,
    "uses_fires": USE_FIRES,
    "uses_cams": USE_CAMS,
    "mae": round(mae, 2),
    "r2": round(r2, 3),
    "baseline_mae": round(baseline_mae, 2),
    "baseline_r2": round(baseline_r2, 3),
    "category_accuracy": round(float(category_accuracy), 3),
    "category_within_one": round(float(category_within_one), 3),
    "baseline_category_accuracy": round(float(baseline_category_accuracy), 3),
    "n_train": len(main["X_train"]),
    "n_test": len(X_test),
    # 1, 2 and 3 days ahead, each tested the same way
    "horizons": [
        {
            "hours": h,
            "mae": round(r["mae"], 2),
            "r2": round(r["r2"], 3),
            "baseline_mae": round(r["baseline_mae"], 2),
            "category_accuracy": round(float(r["category_accuracy"]), 3),
            "baseline_category_accuracy": round(float(r["baseline_category_accuracy"]), 3),
            "category_within_one": round(float(r["category_within_one"]), 3),
        }
        for h, r in results.items()
    ],
    # live forecasts from the newest hour
    "live": live_section(results),
    "train_start": f"{dates.iloc[0]:%Y-%m-%d}",
    "test_start": f"{test_dates.iloc[0]:%Y-%m-%d}",
    "test_end": f"{test_dates.iloc[-1]:%Y-%m-%d}",
    "bucket_counts": {name: int(bands.get(name, 0)) for _, name in AQI_BANDS},
    "hourly_avg_aqi": {str(h): round(v, 1) for h, v in hourly.items()},
    "monthly_avg_aqi": {month_names[m - 1]: round(v, 1) for m, v in monthly.items()},
    "daily_avg_aqi": [{"date": str(d), "aqi": round(v, 1)} for d, v in daily.items()],
    # every 6th test hour keeps the dashboard scatter light
    "scatter": [
        {"actual": float(a), "predicted": round(float(p), 2)}
        for a, p in zip(y_test_list.iloc[::6], predictions[::6])
    ],
    # share of the total importance, so the dashboard can show percentages
    "feature_importance": [
        {"feature": f, "importance": round(float(i / total_importance), 4)}
        for f, i in zip(top_features["Feature"], top_features["Importance"])
    ],
}

with open("data.js", "w", encoding="utf-8") as f:
    f.write("const DATA = " + json.dumps(dashboard, ensure_ascii=False) + ";\n")
print("Dashboard data updated → data.js")
